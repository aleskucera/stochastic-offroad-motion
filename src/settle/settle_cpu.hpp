#pragma once

#include "settle/settle.cuh"

namespace som {

// Settles n placements one after another on the CPU. The same math as the GPU kernel, with a
// loop in place of the threads.
inline void settle_batch_cpu(const HeightMap& map, const Robot& robot,
                             const SettleSettings& settings, const Placement* placements,
                             Settle* results, int n) {
  for (int i = 0; i < n; ++i) {
    results[i] = settle(map, robot, placements[i], settings);
  }
}

}  // namespace som
