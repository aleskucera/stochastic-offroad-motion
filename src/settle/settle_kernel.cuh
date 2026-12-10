#pragma once

#include "settle/settle_summary.cuh"

namespace som {

// The settle on the GPU, in layers. The result of each placement is its SettleSummary; the rests
// behind it stay on the device and are not returned.
// A caller that settles repeatedly keeps the buffers and uses
// the layers directly; settle_batch_cuda at the end does everything in one call.
//
//   1. buffers    allocate device memory once
//   2. transfers  copy the map and the placements in, and the results out
//   3. launch     start the kernel; no allocation and no waiting, so it can go into a CUDA graph

// --- 1. Buffers ---------------------------------------------------------------------------------

// Device memory for settling up to `capacity` placements on a map of up to `max_cells` cells.
// Allocated once and reused; the addresses stay the same until the buffers are freed.
struct SettleBuffers {
  float* heights;          // device memory, max_cells floats
  Placement* placements;   // device memory, capacity placements
  SettleSummary* results;  // device memory, capacity results
  int max_cells;           // largest map that fits [cells]
  int capacity;            // largest batch that fits [placements]
};

// Returns false if the device memory could not be allocated; the buffers are then empty.
bool settle_buffers_allocate(SettleBuffers& buffers, int max_cells, int capacity);

// Safe to call on buffers that are empty or were already freed.
void settle_buffers_free(SettleBuffers& buffers);

// --- 2. Transfers -------------------------------------------------------------------------------
//
// Each one copies between host memory and the buffers, and waits until the copy is done. Each
// returns false, and copies nothing, if the data does not fit in the buffers.

// Copies the heights of `map` into the buffers. `device_map` is an output: the same grid, with
// its heights pointing at the copy on the device. It is the map to pass to settle_launch.
bool settle_upload_map(const SettleBuffers& buffers, const HeightMap& map, HeightMap& device_map);

bool settle_upload_placements(const SettleBuffers& buffers, const Placement* placements, int n);

// The kernel must have finished before this is called; see settle_launch.
bool settle_download_results(const SettleBuffers& buffers, SettleSummary* results, int n);

// --- 3. Launch ----------------------------------------------------------------------------------

// Starts the settle of n placements on `stream` and returns without waiting, so the results are
// not there yet. The caller waits for the stream before reading them.
//
// Every pointer, and device_map.h, must be device memory that stays valid until the kernel has
// finished. Does nothing if n is 0.
void settle_launch(HeightMap device_map, Robot robot, SettleSettings settings,
                   const Placement* device_placements, SettleSummary* device_results, int n,
                   cudaStream_t stream);

// --- All in one ---------------------------------------------------------------------------------

// Settles n placements on the GPU and waits for the results, with all device memory allocated
// and freed inside. For tests and single calls; it pays for an allocation on every call, so
// repeated use should keep SettleBuffers and use the layers above.
//
// `map`, `placements` and `results` are host memory. Returns false if any step failed; the
// results are then not valid.
bool settle_batch_cuda(const HeightMap& map, const Robot& robot, const SettleSettings& settings,
                       const Placement* placements, SettleSummary* results, int n);

}  // namespace som
