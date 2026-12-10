#include "settle/settle_kernel.cuh"

namespace som {

// Settles a batch of placements and summarizes each, one thread per placement.
//
// The map, the robot and the settings are small structs, copied to every thread. The heights
// themselves are not copied: map.h points at the one shared copy in device memory.
__global__ void settle_kernel(HeightMap map, Robot robot, SettleSettings settings,
                              const Placement* placements, SettleSummary* results, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  // Threads come in whole blocks, so the last block can have more threads than there is work
  if (i >= n) return;

  results[i] = summarize_settle(settle(map, robot, placements[i], settings), robot);
}

// --- 1. Buffers ---------------------------------------------------------------------------------

bool settle_buffers_allocate(SettleBuffers& buffers, int max_cells, int capacity) {
  // Start from null pointers, so that a failure partway can free whatever was allocated
  buffers = {nullptr, nullptr, nullptr, max_cells, capacity};

  // && stops at the first allocation that fails
  bool ok = cudaMalloc(&buffers.heights, (size_t)max_cells * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&buffers.placements, (size_t)capacity * sizeof(Placement)) == cudaSuccess &&
            cudaMalloc(&buffers.results, (size_t)capacity * sizeof(SettleSummary)) == cudaSuccess;
  if (!ok) {
    settle_buffers_free(buffers);
  }
  return ok;
}

void settle_buffers_free(SettleBuffers& buffers) {
  // cudaFree does nothing for a null pointer
  cudaFree(buffers.heights);
  cudaFree(buffers.placements);
  cudaFree(buffers.results);
  buffers = {nullptr, nullptr, nullptr, 0, 0};
}

// --- 2. Transfers -------------------------------------------------------------------------------
//
// cudaMemcpy takes the destination first and counts in bytes. Nothing checks the sizes for us:
// a copy larger than the buffer would write past its end, so each function checks first.

bool settle_upload_map(const SettleBuffers& buffers, const HeightMap& map, HeightMap& device_map) {
  int n_cells = map.nx * map.ny;
  if (n_cells > buffers.max_cells) {
    return false;
  }

  // Same grid size, corner and cell size, but the heights are the copy on the device
  device_map = map;
  device_map.h = buffers.heights;

  return cudaMemcpy(buffers.heights, map.h, (size_t)n_cells * sizeof(float),
                    cudaMemcpyHostToDevice) == cudaSuccess;
}

bool settle_upload_placements(const SettleBuffers& buffers, const Placement* placements, int n) {
  if (n > buffers.capacity) {
    return false;
  }
  return cudaMemcpy(buffers.placements, placements, (size_t)n * sizeof(Placement),
                    cudaMemcpyHostToDevice) == cudaSuccess;
}

bool settle_download_results(const SettleBuffers& buffers, SettleSummary* results, int n) {
  if (n > buffers.capacity) {
    return false;
  }
  return cudaMemcpy(results, buffers.results, (size_t)n * sizeof(SettleSummary),
                    cudaMemcpyDeviceToHost) == cudaSuccess;
}

// --- 3. Launch ----------------------------------------------------------------------------------

void settle_launch(HeightMap device_map, Robot robot, SettleSettings settings,
                   const Placement* device_placements, SettleSummary* device_results, int n,
                   cudaStream_t stream) {
  // A launch with zero blocks is an error, and there is nothing to do anyway
  if (n <= 0) return;

  // Enough blocks to cover n threads, rounded up
  const int block_size = 256;
  int n_blocks = (n + block_size - 1) / block_size;

  settle_kernel<<<n_blocks, block_size, 0, stream>>>(device_map, robot, settings, device_placements,
                                                     device_results, n);
}

// --- All in one ---------------------------------------------------------------------------------

bool settle_batch_cuda(const HeightMap& map, const Robot& robot, const SettleSettings& settings,
                       const Placement* placements, SettleSummary* results, int n) {
  SettleBuffers buffers;
  HeightMap device_map;

  // The buffers live for this call only, so they are exactly as large as this map and this batch
  bool ok = settle_buffers_allocate(buffers, map.nx * map.ny, n) &&
            settle_upload_map(buffers, map, device_map) &&
            settle_upload_placements(buffers, placements, n);
  if (ok) {
    const cudaStream_t default_stream = 0;
    settle_launch(device_map, robot, settings, buffers.placements, buffers.results, n,
                  default_stream);

    // Wait for the kernel, and learn whether it ran without error, before reading the results
    ok = cudaDeviceSynchronize() == cudaSuccess && settle_download_results(buffers, results, n);
  }

  settle_buffers_free(buffers);
  return ok;
}

}  // namespace som
