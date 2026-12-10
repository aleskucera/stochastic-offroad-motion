// Tests that the settle on the GPU gives the same answer as the settle on the CPU.
//
// Both run the same source, so this is not a test of the math (test_settle.cpp is). It tests what
// is different on the GPU: the kernel and its thread index, the copies in and out, the buffers
// and their reuse, and the size checks.
//
// What is compared is the SettleSummary of each placement, which is all the GPU returns. "The
// same" means within a small tolerance, not bit for bit: sinf, cosf and asinf on the GPU can
// differ from the CPU's in the last bit.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "settle/settle_cpu.hpp"
#include "settle/settle_kernel.cuh"
#include "test_helpers.hpp"

using namespace som;

// Not square and not at the world origin, so a swapped axis or a forgotten x_min shows up.
// The map covers x from -1 to 7 and y from 2 to 8.
const int NX = 160;
const int NY = 120;
const float CELL = 0.05f;   // [m]
const float X_MIN = -1.0f;  // [m]
const float Y_MIN = 2.0f;   // [m]

// What a planner would use, not the fine settings of test_settle.cpp
const SettleSettings SETTINGS = {70.0f * PI / 180.0f, 16, 6};

const int N_PLACEMENTS = 4000;

int failures = 0;

float center_x(int ix) { return X_MIN + (ix + 0.5f) * CELL; }
float center_y(int iy) { return Y_MIN + (iy + 0.5f) * CELL; }

template <typename Terrain>
std::vector<float> make_heights(Terrain terrain) {
  std::vector<float> heights(NX * NY);
  for (int iy = 0; iy < NY; ++iy) {
    for (int ix = 0; ix < NX; ++ix) {
      heights[iy * NX + ix] = terrain(center_x(ix), center_y(iy));
    }
  }
  return heights;
}

// The bumps one meter higher, so that every result differs from the one on the bumps.
float raised_bumps(float x, float y) { return bumps(x, y) + 1.0f; }

// Repeatable random numbers in [0, 1), the same on every machine
unsigned int random_state = 1;
float random_unit() {
  random_state = random_state * 1664525u + 1013904223u;
  return (random_state >> 8) / 16777216.0f;
}
float random_between(float low, float high) { return low + (high - low) * random_unit(); }

// Placements all over the map, with any heading and steering up to about 30 degrees on every
// wheel. The body origin is always on the map, but near an edge some wheels are not.
std::vector<Placement> random_placements(int n) {
  std::vector<Placement> placements(n);
  for (Placement& placement : placements) {
    placement.x = random_between(X_MIN, X_MIN + NX * CELL);
    placement.y = random_between(Y_MIN, Y_MIN + NY * CELL);
    placement.yaw = random_between(-PI, PI);
    for (int w = 0; w < MAX_WHEELS; ++w) {
      placement.steer[w] = random_between(-0.5f, 0.5f);
    }
  }
  return placements;
}

void check_flag(const char* name, bool got, bool want) {
  bool ok = got == want;
  if (!ok) {
    ++failures;
  }
  printf("  %-44s %d (want %d)  %s\n", name, got, want, ok ? "ok" : "FAIL");
}

void check_count(const char* name, int got, int want) {
  bool ok = got == want;
  if (!ok) {
    ++failures;
  }
  printf("  %-44s %d (want %d)  %s\n", name, got, want, ok ? "ok" : "FAIL");
}

void check_at_least(const char* name, int got, int want) {
  bool ok = got >= want;
  if (!ok) {
    ++failures;
  }
  printf("  %-44s %d (want at least %d)  %s\n", name, got, want, ok ? "ok" : "FAIL");
}

// ---------------------------------------------------------------------------------------------
// Comparing two results
// ---------------------------------------------------------------------------------------------

// How far the CPU and the GPU may be apart [m] and [rad]. The two differ by rounding only, about
// 5e-7 m in a position on this map, but steep ground magnifies that: a wheel that touches the
// wall of the plateau (3 m over one 0.05 m cell, a slope of 60) turns it into 3e-5 m of height.
const float TOLERANCE_GENTLE = 1e-5f;
const float TOLERANCE_WALL = 1e-4f;

float tolerance = TOLERANCE_GENTLE;  // the one in use; set by each test

// Equal, or closer than the tolerance. The equality comes first because a value can be infinite,
// and infinity minus infinity is not a number.
bool close(float a, float b) { return a == b || fabsf(a - b) < tolerance; }

// The summary does not depend on the order of the rests, so two summaries can be compared field
// by field even when the CPU and the GPU ranked two equal rests differently.
bool same(const SettleSummary& a, const SettleSummary& b) {
  return close(a.z_min, b.z_min) && close(a.z_max, b.z_max) && close(a.roll_min, b.roll_min) &&
         close(a.roll_max, b.roll_max) && close(a.pitch_min, b.pitch_min) &&
         close(a.pitch_max, b.pitch_max) && close(a.clearance, b.clearance) &&
         close(a.rocking_gap, b.rocking_gap) && close(a.last_step, b.last_step) &&
         a.valid == b.valid && a.in_bounds == b.in_bounds && a.feasible == b.feasible;
}

struct Tally {
  int different = 0;
  int valid = 0;
  int feasible = 0;
  int in_bounds = 0;
  int unsettled = 0;  // last_step above 1 mm
};

Tally compare_all(const std::vector<SettleSummary>& cpu, const std::vector<SettleSummary>& gpu) {
  Tally tally;
  for (size_t i = 0; i < cpu.size(); ++i) {
    tally.different += !same(cpu[i], gpu[i]);
    tally.valid += cpu[i].valid;
    tally.feasible += cpu[i].feasible;
    tally.in_bounds += cpu[i].in_bounds;
    tally.unsettled += cpu[i].valid && cpu[i].last_step > 1e-3f;
  }
  return tally;
}

// Limits tight enough that the bumps break them at some placements and not at others, so that
// `feasible` takes both values in every batch.
const Limits TEST_LIMITS = {-0.12f, 0.12f, -0.12f, 0.12f, 0.10f};

// ---------------------------------------------------------------------------------------------
// The tests
// ---------------------------------------------------------------------------------------------

// TEST 1: the comparison itself, on summaries made by hand. A comparison that accepts everything
// would make every test below pass.
void test_compare() {
  printf("TEST 1: the comparison tells equal from different\n");
  tolerance = TOLERANCE_GENTLE;

  SettleSummary a;
  a.z_min = 1.0f;
  a.z_max = 1.2f;
  a.roll_min = -0.1f;
  a.roll_max = 0.3f;
  a.pitch_min = -0.4f;
  a.pitch_max = 0.2f;
  a.clearance = 0.07f;
  a.rocking_gap = 0.05f;
  a.last_step = 1e-6f;
  a.valid = 1;
  a.in_bounds = 1;
  a.feasible = 1;

  check_flag("a summary and itself", same(a, a), true);

  SettleSummary b = a;
  b.z_min += 2e-6f;
  check_flag("a difference below the tolerance", same(a, b), true);

  // Each float field in turn, off by a millimeter or a milliradian
  float SettleSummary::* const floats[] = {
      &SettleSummary::z_min,     &SettleSummary::z_max,       &SettleSummary::roll_min,
      &SettleSummary::roll_max,  &SettleSummary::pitch_min,   &SettleSummary::pitch_max,
      &SettleSummary::clearance, &SettleSummary::rocking_gap, &SettleSummary::last_step,
  };
  int float_fields_noticed = 0;
  for (float SettleSummary::* field : floats) {
    b = a;
    b.*field += 1e-3f;
    float_fields_noticed += !same(a, b);
  }
  check_count("float fields whose change is noticed", float_fields_noticed, 9);

  int SettleSummary::* const flags[] = {&SettleSummary::valid, &SettleSummary::in_bounds,
                                        &SettleSummary::feasible};
  int flags_noticed = 0;
  for (int SettleSummary::* field : flags) {
    b = a;
    b.*field = 0;
    flags_noticed += !same(a, b);
  }
  check_count("flags whose change is noticed", flags_noticed, 3);

  // Infinite values, as an invalid placement has
  a.clearance = -INFINITY;
  a.last_step = INFINITY;
  check_flag("infinite values and themselves", same(a, a), true);
  b = a;
  b.clearance = 0.0f;
  check_flag("infinite against finite", same(a, b), false);
}

// TEST 2: settle_batch_cuda against settle_batch_cpu, for every robot on two terrains.
void test_one_shot(const char* robot_name, const Robot& robot, const char* terrain_name,
                   const HeightMap& map, bool has_wall) {
  printf("  %s, %s\n", robot_name, terrain_name);
  tolerance = has_wall ? TOLERANCE_WALL : TOLERANCE_GENTLE;
  std::vector<Placement> placements = random_placements(N_PLACEMENTS);
  std::vector<SettleSummary> cpu(N_PLACEMENTS);
  std::vector<SettleSummary> gpu(N_PLACEMENTS);

  settle_batch_cpu(map, robot, SETTINGS, placements.data(), cpu.data(), N_PLACEMENTS);
  bool ok = settle_batch_cuda(map, robot, SETTINGS, placements.data(), gpu.data(), N_PLACEMENTS);
  check_flag("    the GPU call succeeded", ok, true);

  Tally tally = compare_all(cpu, gpu);
  printf("    of %d: valid %d, feasible %d, in bounds %d, unsettled %d\n", N_PLACEMENTS,
         tally.valid, tally.feasible, tally.in_bounds, tally.unsettled);
  check_count("    placements that differ", tally.different, 0);

  // The comparison is only worth something if the batch reaches both values of every flag
  check_at_least("    placements in bounds", tally.in_bounds, 1000);
  check_at_least("    placements not in bounds", N_PLACEMENTS - tally.in_bounds, 200);
  check_at_least("    feasible placements", tally.feasible, 200);
  check_at_least("    valid but not feasible", tally.valid - tally.feasible, 200);
  if (has_wall) {
    check_at_least("    invalid placements", N_PLACEMENTS - tally.valid, 50);
  }
}

// Settles one batch through buffers that already exist, and checks it against the CPU.
void check_run(const char* name, const SettleBuffers& buffers, const Robot& robot,
               const HeightMap& map, int n) {
  std::vector<Placement> placements = random_placements(n);
  std::vector<SettleSummary> cpu(n);
  std::vector<SettleSummary> gpu(n);
  settle_batch_cpu(map, robot, SETTINGS, placements.data(), cpu.data(), n);

  HeightMap device_map;
  bool ok = settle_upload_map(buffers, map, device_map) &&
            settle_upload_placements(buffers, placements.data(), n);
  settle_launch(device_map, robot, SETTINGS, buffers.placements, buffers.results, n, 0);
  ok = ok && cudaDeviceSynchronize() == cudaSuccess &&
       settle_download_results(buffers, gpu.data(), n);

  printf("  %s: %d placements\n", name, n);
  check_flag("    every step succeeded", ok, true);
  check_flag("    the device map points at the buffer", device_map.h == buffers.heights, true);
  check_count("    placements that differ", compare_all(cpu, gpu).different, 0);
}

// TEST 3: the layers used the way a planner would: allocate once, then several maps and batches
// of different sizes through the same buffers.
void test_reused_buffers(const Robot& robot, const HeightMap& gentle, const HeightMap& raised,
                         const HeightMap& plateau) {
  printf("TEST 3: one set of buffers, reused\n");
  tolerance = TOLERANCE_WALL;
  const int capacity = 3000;
  const int small = 700;  // not a multiple of the kernel's block size

  SettleBuffers buffers;
  check_flag("allocate", settle_buffers_allocate(buffers, NX * NY, capacity), true);

  check_run("a full batch", buffers, robot, gentle, capacity);
  std::vector<SettleSummary> before(capacity);
  settle_download_results(buffers, before.data(), capacity);

  // A smaller batch on a map that is higher everywhere. The kernel's threads come in whole
  // blocks, so there are more threads than placements; none of them may write a result past the
  // end of the batch. The results of the full batch must still be there, bit for bit.
  check_run("a small batch", buffers, robot, raised, small);
  std::vector<SettleSummary> after(capacity);
  settle_download_results(buffers, after.data(), capacity);
  bool untouched =
      memcmp(&before[small], &after[small], (capacity - small) * sizeof(SettleSummary)) == 0;
  check_flag("    results past the batch are untouched", untouched, true);
  bool replaced = memcmp(&before[0], &after[0], small * sizeof(SettleSummary)) != 0;
  check_flag("    results of the batch are new", replaced, true);

  check_run("a single placement", buffers, robot, plateau, 1);

  settle_buffers_free(buffers);
  check_flag("freed buffers are empty", buffers.heights == nullptr && buffers.capacity == 0, true);
  settle_buffers_free(buffers);  // a second free must be harmless
}

// TEST 4: data that does not fit is refused, and an empty batch is not an error.
void test_sizes(const Robot& robot, const HeightMap& map) {
  printf("TEST 4: size checks and the empty batch\n");
  const int capacity = 10;

  SettleBuffers buffers;
  settle_buffers_allocate(buffers, NX * NY, capacity);
  std::vector<Placement> placements = random_placements(capacity + 1);
  std::vector<SettleSummary> results(capacity + 1);
  HeightMap device_map;

  check_flag("a map that fits exactly", settle_upload_map(buffers, map, device_map), true);
  check_flag("a full batch of placements",
             settle_upload_placements(buffers, placements.data(), capacity), true);
  check_flag("one placement too many",
             settle_upload_placements(buffers, placements.data(), capacity + 1), false);
  check_flag("one result too many", settle_download_results(buffers, results.data(), capacity + 1),
             false);
  settle_buffers_free(buffers);

  // One cell too few for the map
  settle_buffers_allocate(buffers, NX * NY - 1, capacity);
  check_flag("a map one cell too large", settle_upload_map(buffers, map, device_map), false);
  settle_buffers_free(buffers);

  check_flag("an empty batch",
             settle_batch_cuda(map, robot, SETTINGS, placements.data(), results.data(), 0), true);
  check_flag("no CUDA error left behind", cudaGetLastError() == cudaSuccess, true);
}

int main() {
  std::vector<float> gentle_heights = make_heights(bumps);
  std::vector<float> raised_heights = make_heights(raised_bumps);
  std::vector<float> plateau_heights = make_heights(bumps_and_plateau);
  const HeightMap gentle = {gentle_heights.data(), NX, NY, X_MIN, Y_MIN, CELL};
  const HeightMap raised = {raised_heights.data(), NX, NY, X_MIN, Y_MIN, CELL};
  const HeightMap plateau = {plateau_heights.data(), NX, NY, X_MIN, Y_MIN, CELL};

  // With bellies and limits, so that the clearance and `feasible` are computed in the kernel
  const Robot helhest = with_limits(with_belly(HELHEST, HELHEST_BELLY), TEST_LIMITS);
  const Robot taros = with_limits(with_belly(TAROS, TAROS_BELLY), TEST_LIMITS);
  const Robot six = with_limits(with_belly(SIX, TAROS_BELLY), TEST_LIMITS);

  test_compare();

  printf("TEST 2: the GPU agrees with the CPU\n");
  test_one_shot("Helhest", helhest, "bumps", gentle, false);
  test_one_shot("Taros", taros, "bumps", gentle, false);
  test_one_shot("six wheels", six, "bumps", gentle, false);
  test_one_shot("Helhest", helhest, "bumps and plateau", plateau, true);
  test_one_shot("Taros", taros, "bumps and plateau", plateau, true);
  test_one_shot("six wheels", six, "bumps and plateau", plateau, true);

  test_reused_buffers(taros, gentle, raised, plateau);
  test_sizes(taros, gentle);

  printf(failures == 0 ? "\nall checks passed\n" : "\n%d checks FAILED\n", failures);
  return failures == 0 ? 0 : 1;
}
