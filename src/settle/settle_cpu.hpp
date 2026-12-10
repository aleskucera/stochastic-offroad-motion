#pragma once

#include "settle/settle.cuh"

namespace som {

// Settles n placements on the CPU, split across the cores when the build has OpenMP and one after
// another when it does not. The same math as the GPU kernel, with a loop in place of the threads.
inline void settle_batch_cpu(const HeightMap& map, const Robot& robot,
                             const SettleSettings& settings, const Placement* placements,
                             Settle* results, int n) {
#pragma omp parallel for schedule(dynamic, 64)
  for (int i = 0; i < n; ++i) {
    results[i] = settle(map, robot, placements[i], settings);
  }
}

}  // namespace som
