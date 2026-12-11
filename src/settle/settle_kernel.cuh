#pragma once

#include "settle/settle_summary.cuh"

namespace som {

// The settle on the GPU: the kernel, and the one function that starts it. The Settler in
// settler.hpp owns the device memory and is what a caller normally uses; settle_launch is for a
// caller that brings its own device memory or its own stream, for example inside a CUDA graph.
//
// The result of each placement is its SettleSummary; the rests behind it stay on the device and
// are not returned.

// Starts the settle of n placements on `stream` and returns without waiting, so the results are
// not there yet. The caller waits for the stream before reading them.
//
// Every pointer, and device_map.h, must be device memory that stays valid until the kernel has
// finished. Does nothing if n is 0.
void settle_launch(HeightMap device_map, Robot robot, SettleSettings settings,
                   const Placement* device_placements, SettleSummary* device_results, int n,
                   cudaStream_t stream);

}  // namespace som
