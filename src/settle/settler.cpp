#include "settle/settler.hpp"

#include <cstring>
#include <new>

#include "settle/settle_check.hpp"
#include "settle/settle_cpu.hpp"
#ifdef __CUDACC__
#include "settle/settle_kernel.cuh"
#endif

namespace som {

Settler::Settler(const Robot& robot, const SettleSettings& settings, int max_cells,
                 int max_placements, Backend backend)
    : robot_(robot),
      settings_(settings),
      backend_(backend),
      max_cells_(max_cells),
      max_placements_(max_placements) {
  problem_ = robot_problem(robot);
  if (problem_ == nullptr) problem_ = settings_problem(settings);
  if ((problem_ == nullptr) && (max_cells <= 0 || max_placements <= 0)) {
    problem_ = "max_cells and max_placements must be positive";
  }
  if (problem_ != nullptr) return;

  if (backend_ == Backend::Cpu) {
    heights_ = new (std::nothrow) float[max_cells];
    placements_ = new (std::nothrow) Placement[max_placements];
    results_ = new (std::nothrow) SettleSummary[max_placements];
    if (heights_ == nullptr || placements_ == nullptr || results_ == nullptr) {
      problem_ = "not enough host memory for the buffers";
    }
  } else {
#ifdef __CUDACC__
    // && stops at the first allocation that fails; the destructor frees whatever was allocated
    bool ok = cudaMalloc(&heights_, (size_t)max_cells * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&placements_, (size_t)max_placements * sizeof(Placement)) == cudaSuccess &&
              cudaMalloc(&results_, (size_t)max_placements * sizeof(SettleSummary)) == cudaSuccess;
    if (!ok) problem_ = "could not allocate the device memory for the buffers";
#else
    problem_ = "this build has no CUDA; use Backend::Cpu";
#endif
  }
}

Settler::~Settler() {
  if (backend_ == Backend::Cpu) {
    delete[] heights_;
    delete[] placements_;
    delete[] results_;
  } else {
#ifdef __CUDACC__
    // cudaFree does nothing for a null pointer
    cudaFree(heights_);
    cudaFree(placements_);
    cudaFree(results_);
#endif
  }
}

bool Settler::set_map(const HeightMap& map) {
  if (problem_ != nullptr) return false;
  if (map.h == nullptr || map.nx <= 0 || map.ny <= 0 || !(map.cell > 0.0f)) return false;
  if (map.nx > max_cells_ / map.ny) return false;  // nx * ny could overflow an int

  size_t n_bytes = (size_t)map.nx * map.ny * sizeof(float);
  if (backend_ == Backend::Cpu) {
    std::memcpy(heights_, map.h, n_bytes);
  } else {
#ifdef __CUDACC__
    if (cudaMemcpy(heights_, map.h, n_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return false;
#endif
  }

  // The same grid, with the heights pointing at the settler's own copy
  map_ = map;
  map_.h = heights_;
  has_map_ = true;
  return true;
}

bool Settler::settle_in_place(int n) {
  if (problem_ != nullptr || !has_map_) return false;
  if (n < 0 || n > max_placements_) return false;

  if (backend_ == Backend::Cpu) {
    settle_batch_cpu(map_, robot_, settings_, placements_, results_, n);
    return true;
  } else {
#ifdef __CUDACC__
    settle_launch(map_, robot_, settings_, placements_, results_, n, 0);
    return cudaStreamSynchronize(0) == cudaSuccess;
#else
    return false;
#endif
  }
}

bool Settler::settle(const Placement* placements, int n, SettleSummary* results) {
  if (problem_ != nullptr || !has_map_) return false;
  if (n < 0 || n > max_placements_) return false;
  if (n == 0) return true;
  if (placements == nullptr || results == nullptr) return false;

  if (backend_ == Backend::Cpu) {
    settle_batch_cpu(map_, robot_, settings_, placements, results, n);
    return true;
  } else {
#ifdef __CUDACC__
    // cudaMemcpy takes the destination first and counts in bytes
    return cudaMemcpy(placements_, placements, (size_t)n * sizeof(Placement),
                      cudaMemcpyHostToDevice) == cudaSuccess &&
           settle_in_place(n) &&
           cudaMemcpy(results, results_, (size_t)n * sizeof(SettleSummary),
                      cudaMemcpyDeviceToHost) == cudaSuccess;
#else
    return false;
#endif
  }
}

}  // namespace som
