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

}  // namespace som
