// Tests that the settle on the GPU gives the same answer as the settle on the CPU.
//
// Both run the same source, so this is not a test of the math (test_settle.cpp is). It tests what
// is different on the GPU: the kernel and its thread index, the copies in and out, the buffers
// and their reuse, and the size checks.
//
// "The same" means within a small tolerance, not bit for bit: sinf, cosf and asinf on the GPU can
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

// Equal, or closer than the tolerance. The equality comes first because a gap can be infinite,
// and infinity minus infinity is not a number.
bool close(float a, float b) { return a == b || fabsf(a - b) < tolerance; }

bool same_rest(const TripleRest& a, const TripleRest& b) {
  return a.in_bounds == b.in_bounds && a.rest.valid == b.rest.valid && close(a.rest.z, b.rest.z) &&
         close(a.rest.roll, b.rest.roll) && close(a.rest.pitch, b.rest.pitch) &&
         close(a.last_step, b.last_step);
}

enum Agreement {
  SAME,          // every slot holds the same rest and the same gap
  SAME_SWAPPED,  // the same rests and gaps, but two rests with equal gaps came in another order
  DIFFERENT
};

// The rests are ranked by their gap. When two rests have gaps equal within rounding, the CPU and
// the GPU may rank them either way, and both orders are right. So: the gaps must agree slot by
// slot, and every rest of `a` must be found among the rests of `b` that have the same gap.
Agreement compare(const Settle& a, const Settle& b) {
  if (a.n_rests != b.n_rests) {
    return DIFFERENT;
  }
  for (int slot = 0; slot < a.n_rests; ++slot) {
    if (!close(a.gap[slot], b.gap[slot])) {
      return DIFFERENT;
    }
  }

  bool in_order = true;
  for (int slot = 0; slot < a.n_rests; ++slot) {
    in_order = in_order && same_rest(a.rest[slot], b.rest[slot]) &&
               close(a.clearance[slot], b.clearance[slot]);
  }
  if (in_order) {
    return SAME;
  }

  bool used[MAX_RESTS] = {};
  for (int slot = 0; slot < a.n_rests; ++slot) {
    bool found = false;
    for (int other = 0; other < b.n_rests && !found; ++other) {
      if (!used[other] && close(a.gap[slot], b.gap[other]) &&
          same_rest(a.rest[slot], b.rest[other]) && close(a.clearance[slot], b.clearance[other])) {
        used[other] = true;
        found = true;
      }
    }
    if (!found) {
      return DIFFERENT;
    }
  }
  return SAME_SWAPPED;
}

struct Tally {
  int same = 0;
  int swapped = 0;
  int different = 0;
  int valid_rests = 0;
  int invalid_rests = 0;
  int out_of_bounds = 0;  // placements with a rest not marked in bounds; an empty slot counts
};

Tally compare_all(const std::vector<Settle>& cpu, const std::vector<Settle>& gpu) {
  Tally tally;
  for (size_t i = 0; i < cpu.size(); ++i) {
    Agreement agreement = compare(cpu[i], gpu[i]);
    tally.same += agreement == SAME;
    tally.swapped += agreement == SAME_SWAPPED;
    tally.different += agreement == DIFFERENT;

    bool out = false;
    for (int slot = 0; slot < cpu[i].n_rests; ++slot) {
      tally.valid_rests += cpu[i].rest[slot].rest.valid;
      tally.invalid_rests += !cpu[i].rest[slot].rest.valid;
      out = out || !cpu[i].rest[slot].in_bounds;
    }
    tally.out_of_bounds += out;
  }
  return tally;
}

// ---------------------------------------------------------------------------------------------
// The tests
// ---------------------------------------------------------------------------------------------

// TEST 1: the comparison itself, on results made by hand. A comparison that accepts everything
// would make every test below pass.
void test_compare() {
  printf("TEST 1: the comparison tells equal from different\n");
  tolerance = TOLERANCE_GENTLE;

  Settle a;
  a.n_rests = 2;
  a.rest[0] = {{1.0f, 0.1f, 0.2f, true}, true, 0.0f};
  a.rest[1] = {{1.0f, -0.1f, 0.3f, true}, true, 0.0f};
  a.gap[0] = 0.05f;
  a.gap[1] = 0.05f;
  a.clearance[0] = 0.2f;
  a.clearance[1] = 0.1f;

  check_count("a result and itself", compare(a, a), SAME);

  Settle b = a;
  b.rest[0].rest.z += 2e-6f;
  check_count("a difference below the tolerance", compare(a, b), SAME);

  b = a;
  b.rest[1].rest.roll += 1e-3f;
  check_count("a different roll", compare(a, b), DIFFERENT);

  b = a;
  b.rest[1].last_step = 0.3f;
  check_count("a different last step", compare(a, b), DIFFERENT);

  b = a;
  b.rest[0].rest.valid = false;
  check_count("a different valid flag", compare(a, b), DIFFERENT);

  b = a;
  b.rest[1].in_bounds = false;
  check_count("a different in_bounds flag", compare(a, b), DIFFERENT);

  b = a;
  b.clearance[1] = 0.15f;
  check_count("a different clearance", compare(a, b), DIFFERENT);

  b = a;
  b.gap[1] = 0.04f;
  check_count("a different gap", compare(a, b), DIFFERENT);

  b = a;
  b.n_rests = 1;
  check_count("a different number of rests", compare(a, b), DIFFERENT);

  // Equal gaps: the two rests may come in either order
  b = a;
  b.rest[0] = a.rest[1];
  b.rest[1] = a.rest[0];
  b.clearance[0] = a.clearance[1];
  b.clearance[1] = a.clearance[0];
  check_count("equal gaps, rests swapped", compare(a, b), SAME_SWAPPED);

  // A clearance must travel with its rest
  b.clearance[0] = a.clearance[0];
  b.clearance[1] = a.clearance[1];
  check_count("rests swapped, clearances not", compare(a, b), DIFFERENT);

  // Different gaps: the order is decided, so a swap is an error
  Settle c = a;
  c.gap[1] = 0.01f;
  b = c;
  b.rest[0] = c.rest[1];
  b.rest[1] = c.rest[0];
  check_count("different gaps, rests swapped", compare(c, b), DIFFERENT);

  // The same rest twice in one result must not stand in for two different rests of the other
  b = a;
  b.rest[1] = a.rest[0];
  check_count("one rest twice against two rests", compare(a, b), DIFFERENT);

  // Infinite gaps, as a robot with three wheels has
  a.n_rests = 1;
  a.gap[0] = INFINITY;
  check_count("infinite gap and itself", compare(a, a), SAME);
}

// TEST 2: settle_batch_cuda against settle_batch_cpu, for every robot on two terrains.
void test_one_shot(const char* robot_name, const Robot& robot, const char* terrain_name,
                   const HeightMap& map, bool has_wall) {
  printf("  %s, %s\n", robot_name, terrain_name);
  tolerance = has_wall ? TOLERANCE_WALL : TOLERANCE_GENTLE;
  std::vector<Placement> placements = random_placements(N_PLACEMENTS);
  std::vector<Settle> cpu(N_PLACEMENTS);
  std::vector<Settle> gpu(N_PLACEMENTS);

  settle_batch_cpu(map, robot, SETTINGS, placements.data(), cpu.data(), N_PLACEMENTS);
  bool ok = settle_batch_cuda(map, robot, SETTINGS, placements.data(), gpu.data(), N_PLACEMENTS);
  check_flag("    the GPU call succeeded", ok, true);

  Tally tally = compare_all(cpu, gpu);
  printf(
      "    same %d, same but swapped %d; rests valid %d, invalid %d; placements not fully in "
      "bounds %d\n",
      tally.same, tally.swapped, tally.valid_rests, tally.invalid_rests, tally.out_of_bounds);
  check_count("    placements that differ", tally.different, 0);

  // The comparison is only worth something if the batch reaches the interesting cases
  check_at_least("    placements fully in bounds", N_PLACEMENTS - tally.out_of_bounds, 1000);
  check_at_least("    placements not fully in bounds", tally.out_of_bounds, 200);
  if (has_wall) {
    check_at_least("    invalid rests", tally.invalid_rests, 50);
  }
}

// Settles one batch through buffers that already exist, and checks it against the CPU.
void check_run(const char* name, const SettleBuffers& buffers, const HeightMap& map, int n) {
  std::vector<Placement> placements = random_placements(n);
  std::vector<Settle> cpu(n);
  std::vector<Settle> gpu(n);
  settle_batch_cpu(map, TAROS, SETTINGS, placements.data(), cpu.data(), n);

  HeightMap device_map;
  bool ok = settle_upload_map(buffers, map, device_map) &&
            settle_upload_placements(buffers, placements.data(), n);
  settle_launch(device_map, TAROS, SETTINGS, buffers.placements, buffers.results, n, 0);
  ok = ok && cudaDeviceSynchronize() == cudaSuccess &&
       settle_download_results(buffers, gpu.data(), n);

  printf("  %s: %d placements\n", name, n);
  check_flag("    every step succeeded", ok, true);
  check_flag("    the device map points at the buffer", device_map.h == buffers.heights, true);
  check_count("    placements that differ", compare_all(cpu, gpu).different, 0);
}

// TEST 3: the layers used the way a planner would: allocate once, then several maps and batches
// of different sizes through the same buffers.
void test_reused_buffers(const HeightMap& gentle, const HeightMap& raised,
                         const HeightMap& plateau) {
  printf("TEST 3: one set of buffers, reused\n");
  tolerance = TOLERANCE_WALL;
  const int capacity = 3000;
  const int small = 700;  // not a multiple of the kernel's block size

  SettleBuffers buffers;
  check_flag("allocate", settle_buffers_allocate(buffers, NX * NY, capacity), true);

  check_run("a full batch", buffers, gentle, capacity);
  std::vector<Settle> before(capacity);
  settle_download_results(buffers, before.data(), capacity);

  // A smaller batch on a map that is higher everywhere. The kernel's threads come in whole
  // blocks, so there are more threads than placements; none of them may write a result past the
  // end of the batch. The results of the full batch must still be there, bit for bit.
  check_run("a small batch", buffers, raised, small);
  std::vector<Settle> after(capacity);
  settle_download_results(buffers, after.data(), capacity);
  bool untouched = memcmp(&before[small], &after[small], (capacity - small) * sizeof(Settle)) == 0;
  check_flag("    results past the batch are untouched", untouched, true);
  bool replaced = memcmp(&before[0], &after[0], small * sizeof(Settle)) != 0;
  check_flag("    results of the batch are new", replaced, true);

  check_run("a single placement", buffers, plateau, 1);

  settle_buffers_free(buffers);
  check_flag("freed buffers are empty", buffers.heights == nullptr && buffers.capacity == 0, true);
  settle_buffers_free(buffers);  // a second free must be harmless
}

// TEST 4: data that does not fit is refused, and an empty batch is not an error.
void test_sizes(const HeightMap& map) {
  printf("TEST 4: size checks and the empty batch\n");
  const int capacity = 10;

  SettleBuffers buffers;
  settle_buffers_allocate(buffers, NX * NY, capacity);
  std::vector<Placement> placements = random_placements(capacity + 1);
  std::vector<Settle> results(capacity + 1);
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
             settle_batch_cuda(map, TAROS, SETTINGS, placements.data(), results.data(), 0), true);
  check_flag("no CUDA error left behind", cudaGetLastError() == cudaSuccess, true);
}

int main() {
  std::vector<float> gentle_heights = make_heights(bumps);
  std::vector<float> plateau_heights = make_heights(bumps_and_plateau);
  const HeightMap gentle = {gentle_heights.data(), NX, NY, X_MIN, Y_MIN, CELL};
  std::vector<float> raised_heights = make_heights(raised_bumps);
  const HeightMap raised = {raised_heights.data(), NX, NY, X_MIN, Y_MIN, CELL};
  const HeightMap plateau = {plateau_heights.data(), NX, NY, X_MIN, Y_MIN, CELL};

  test_compare();

  printf("TEST 2: the GPU agrees with the CPU\n");
  // With bellies, so that the clearance is computed in the kernel too
  const Robot helhest = with_belly(HELHEST, HELHEST_BELLY);
  const Robot taros = with_belly(TAROS, TAROS_BELLY);
  const Robot six = with_belly(SIX, TAROS_BELLY);
  test_one_shot("Helhest", helhest, "bumps", gentle, false);
  test_one_shot("Taros", taros, "bumps", gentle, false);
  test_one_shot("six wheels", six, "bumps", gentle, false);
  test_one_shot("Helhest", helhest, "bumps and plateau", plateau, true);
  test_one_shot("Taros", taros, "bumps and plateau", plateau, true);
  test_one_shot("six wheels", six, "bumps and plateau", plateau, true);

  test_reused_buffers(gentle, raised, plateau);
  test_sizes(gentle);

  printf(failures == 0 ? "\nall checks passed\n" : "\n%d checks FAILED\n", failures);
  return failures == 0 ? 0 : 1;
}
