#pragma once

#include "settle/settle_summary.cuh"

namespace som {

enum class Backend { Cpu, Gpu };

class Settler {
 public:
  Settler(const Robot& robot, const SettleSettings& settings, int max_cells, int max_placements,
          Backend backend);
  ~Settler();

  // The object owns memory, so it cannot be copied
  Settler(const Settler&) = delete;
  Settler& operator=(const Settler&) = delete;

  // nullptr if the settler can be used; otherwise one sentence saying why not
  const char* problem() const { return problem_; }

  // copies the heights; the caller's array may change afterwards
  [[nodiscard]] bool set_map(const HeightMap& map);

  // Host memory in, host memory out. The contents of the two buffers below are unspecified
  // afterwards.
  [[nodiscard]] bool settle(const Placement* placements, int n, SettleSummary* results);

  // The settler's own buffers: host memory on the CPU backend, device memory on the GPU
  // backend. A planner on the same backend writes placements here and reads results there.
  // Both are nullptr if the settler has a problem.
  Placement* placements_buffer() { return placements_; }
  const SettleSummary* results_buffer() const { return results_; }

  // Settles the first n placements of placements_buffer() into results_buffer(), and waits
  [[nodiscard]] bool settle_in_place(int n);

 private:
  Robot robot_;
  SettleSettings settings_;
  Backend backend_;
  int max_cells_, max_placements_;
  const char* problem_ = nullptr;

  HeightMap map_ = {};  // the grid of the last set_map; map_.h points at heights_
  bool has_map_ = false;

  // Host or device memory, depending on the backend
  float* heights_ = nullptr;
  Placement* placements_ = nullptr;
  SettleSummary* results_ = nullptr;
};
}  // namespace som
