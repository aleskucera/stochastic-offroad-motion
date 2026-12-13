// Tests for the Settler: the object that owns the map and the buffers and settles batches on the
// CPU or on the GPU.
//
// The math is tested in test_settle.cpp and test_settle_summary.cpp. This file tests what the
// object adds: that both backends give the answer of settle_batch_cpu, the copy of the map, the
// reuse of one settler for many maps and batches, the settler's own buffers, the size checks,
// and what a settler with a problem does.
//
// "The answer of settle_batch_cpu" means bit for bit on the CPU backend. On the GPU it means
// within a small tolerance: sinf, cosf and asinf there can differ from the CPU's in the last bit.
//
// A build with CUDA compiles this file with nvcc and tests both backends. A build without tests
// the CPU backend, and that the GPU backend says it is not there.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "settle/settle_check.hpp"
#include "settle/settle_cpu.hpp"
#include "settle/settler.hpp"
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
const SettleSettings SETTINGS = {70.0f * PI / 180.0f, 16, 6, 1};

const int N_PLACEMENTS = 4000;

int failures = 0;

const char* name_of(Backend backend) { return backend == Backend::Cpu ? "CPU" : "GPU"; }

#ifdef __CUDACC__
const bool HAS_CUDA = true;
#else
const bool HAS_CUDA = false;
#endif

template <typename Terrain>
std::vector<float> make_heights(Terrain terrain, int nx, int ny, float x_min, float y_min,
                                float cell) {
  std::vector<float> heights(nx * ny);
  for (int iy = 0; iy < ny; ++iy) {
    for (int ix = 0; ix < nx; ++ix) {
      heights[iy * nx + ix] = terrain(x_min + (ix + 0.5f) * cell, y_min + (iy + 0.5f) * cell);
    }
  }
  return heights;
}

template <typename Terrain>
std::vector<float> make_heights(Terrain terrain) {
  return make_heights(terrain, NX, NY, X_MIN, Y_MIN, CELL);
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

// Placements all over `map`, with any heading and steering up to about 30 degrees on every
// wheel. The body origin is always on the map, but near an edge some wheels are not.
std::vector<Placement> random_placements(const HeightMap& map, int n) {
  std::vector<Placement> placements(n);
  for (Placement& placement : placements) {
    placement.x = random_between(map.x_min, map.x_min + map.nx * map.cell);
    placement.y = random_between(map.y_min, map.y_min + map.ny * map.cell);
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
  printf("  %-52s %d (want %d)  %s\n", name, got, want, ok ? "ok" : "FAIL");
}

void check_count(const char* name, int got, int want) {
  bool ok = got == want;
  if (!ok) {
    ++failures;
  }
  printf("  %-52s %d (want %d)  %s\n", name, got, want, ok ? "ok" : "FAIL");
}

void check_at_least(const char* name, int got, int want) {
  bool ok = got >= want;
  if (!ok) {
    ++failures;
  }
  printf("  %-52s %d (want at least %d)  %s\n", name, got, want, ok ? "ok" : "FAIL");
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

// SettleSummary is floats and ints with no padding between them, so equal bytes is equal values
bool identical(const SettleSummary& a, const SettleSummary& b) {
  return memcmp(&a, &b, sizeof(SettleSummary)) == 0;
}

// How many of `got` are not the result in `want`: bit for bit on the CPU, within the tolerance
// on the GPU.
int count_different(Backend backend, const std::vector<SettleSummary>& want,
                    const std::vector<SettleSummary>& got) {
  int different = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    different += backend == Backend::Cpu ? !identical(want[i], got[i]) : !same(want[i], got[i]);
  }
  return different;
}

int count_not_identical(const std::vector<SettleSummary>& a, const std::vector<SettleSummary>& b,
                        int first, int last) {
  int different = 0;
  for (int i = first; i < last; ++i) {
    different += !identical(a[i], b[i]);
  }
  return different;
}

std::vector<SettleSummary> reference(const HeightMap& map, const Robot& robot,
                                     const std::vector<Placement>& placements) {
  std::vector<SettleSummary> results(placements.size());
  settle_batch_cpu(map, robot, SETTINGS, placements.data(), results.data(), (int)placements.size());
  return results;
}

// A result no settle produces, to see which results a call wrote
SettleSummary marker() {
  SettleSummary summary;
  summary.z_min = summary.z_max = -777.0f;
  summary.roll_min = summary.roll_max = summary.pitch_min = summary.pitch_max = -777.0f;
  summary.clearance = summary.rocking_gap = summary.last_step = -777.0f;
  summary.valid = summary.in_bounds = summary.feasible = -7;
  return summary;
}

// ---------------------------------------------------------------------------------------------
// The settler's own buffers, which are device memory on the GPU backend
// ---------------------------------------------------------------------------------------------

void write_placements(Settler& settler, Backend backend, const std::vector<Placement>& from) {
  size_t n_bytes = from.size() * sizeof(Placement);
  if (backend == Backend::Cpu) {
    memcpy(settler.placements_buffer(), from.data(), n_bytes);
  } else {
#ifdef __CUDACC__
    cudaMemcpy(settler.placements_buffer(), from.data(), n_bytes, cudaMemcpyHostToDevice);
#endif
  }
}

std::vector<SettleSummary> read_results(const Settler& settler, Backend backend, int n) {
  std::vector<SettleSummary> results(n, marker());
  size_t n_bytes = n * sizeof(SettleSummary);
  if (backend == Backend::Cpu) {
    memcpy(results.data(), settler.results_buffer(), n_bytes);
  } else {
#ifdef __CUDACC__
    cudaMemcpy(results.data(), settler.results_buffer(), n_bytes, cudaMemcpyDeviceToHost);
#endif
  }
  return results;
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
  check_flag("a summary and itself, bit for bit", identical(a, a), true);

  SettleSummary b = a;
  b.z_min += 2e-6f;
  check_flag("a difference below the tolerance", same(a, b), true);
  check_flag("the same difference, bit for bit", identical(a, b), false);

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
    float_fields_noticed += !same(a, b) && !identical(a, b);
  }
  check_count("float fields whose change is noticed", float_fields_noticed, 9);

  int SettleSummary::* const flags[] = {&SettleSummary::valid, &SettleSummary::in_bounds,
                                        &SettleSummary::feasible};
  int flags_noticed = 0;
  for (int SettleSummary::* field : flags) {
    b = a;
    b.*field = 0;
    flags_noticed += !same(a, b) && !identical(a, b);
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

// TEST 2: a settler against settle_batch_cpu, for every robot on two terrains.
void test_agrees(Backend backend, const char* robot_name, const Robot& robot,
                 const char* terrain_name, const HeightMap& map, bool has_wall) {
  printf("  %s: %s, %s\n", name_of(backend), robot_name, terrain_name);
  tolerance = has_wall ? TOLERANCE_WALL : TOLERANCE_GENTLE;
  std::vector<Placement> placements = random_placements(map, N_PLACEMENTS);
  std::vector<SettleSummary> want = reference(map, robot, placements);
  std::vector<SettleSummary> got(N_PLACEMENTS, marker());

  Settler settler(robot, SETTINGS, NX * NY, N_PLACEMENTS, backend);
  check_flag("    no problem", settler.problem() == nullptr, true);
  check_flag("    set_map", settler.set_map(map), true);
  check_flag("    settle", settler.settle(placements.data(), N_PLACEMENTS, got.data()), true);
  check_count("    placements that differ", count_different(backend, want, got), 0);

  // The comparison is only worth something if the batch reaches both values of every flag
  int valid = 0, feasible = 0, in_bounds = 0;
  for (const SettleSummary& summary : want) {
    valid += summary.valid;
    feasible += summary.feasible;
    in_bounds += summary.in_bounds;
  }
  check_at_least("    placements in bounds", in_bounds, 1000);
  check_at_least("    placements not in bounds", N_PLACEMENTS - in_bounds, 200);
  check_at_least("    feasible placements", feasible, 200);
  check_at_least("    valid but not feasible", valid - feasible, 200);
  if (has_wall) {
    check_at_least("    invalid placements", N_PLACEMENTS - valid, 50);
  }
}

// TEST 3: one settler used the way a planner would: several maps and batches of different sizes.
void test_reuse(Backend backend, const Robot& robot, const HeightMap& gentle,
                const HeightMap& raised, const HeightMap& plateau) {
  printf("TEST 3 on the %s: one settler, many maps and batches\n", name_of(backend));
  tolerance = TOLERANCE_WALL;
  const int capacity = 3000;
  const int small = 700;  // not a multiple of the GPU kernel's block size

  Settler settler(robot, SETTINGS, NX * NY, capacity, backend);

  // A full batch through the settler's own buffers
  std::vector<Placement> placements = random_placements(gentle, capacity);
  write_placements(settler, backend, placements);
  check_flag("a full batch: set_map", settler.set_map(gentle), true);
  check_flag("a full batch: settle_in_place", settler.settle_in_place(capacity), true);
  std::vector<SettleSummary> before = read_results(settler, backend, capacity);
  check_count("a full batch: placements that differ",
              count_different(backend, reference(gentle, robot, placements), before), 0);

  // The first `small` of the same placements, on a map that is higher everywhere. On the GPU
  // the kernel's threads come in whole blocks, so there are more threads than placements; none
  // of them may write a result past the end of the batch. The results of the full batch must
  // still be there, bit for bit.
  check_flag("a small batch: set_map", settler.set_map(raised), true);
  check_flag("a small batch: settle_in_place", settler.settle_in_place(small), true);
  std::vector<SettleSummary> after = read_results(settler, backend, capacity);
  std::vector<Placement> first(placements.begin(), placements.begin() + small);
  std::vector<SettleSummary> after_first(after.begin(), after.begin() + small);
  check_count("a small batch: placements that differ",
              count_different(backend, reference(raised, robot, first), after_first), 0);
  check_count("    results past the batch that changed",
              count_not_identical(before, after, small, capacity), 0);
  check_count("    results of the batch that are new", count_not_identical(before, after, 0, small),
              small);

  // settle gives what settle_in_place gave for the same placements, bit for bit
  std::vector<SettleSummary> through_settle(small, marker());
  check_flag("the same batch through settle",
             settler.settle(first.data(), small, through_settle.data()), true);
  check_count("    results that differ from settle_in_place",
              count_not_identical(after_first, through_settle, 0, small), 0);

  // A single placement
  std::vector<Placement> one = random_placements(plateau, 1);
  std::vector<SettleSummary> got_one(1, marker());
  check_flag("a single placement: set_map", settler.set_map(plateau), true);
  check_flag("a single placement: settle", settler.settle(one.data(), 1, got_one.data()), true);
  check_count("a single placement: placements that differ",
              count_different(backend, reference(plateau, robot, one), got_one), 0);

  // A map of another size, corner and cell size
  const int nx = 90, ny = 70;
  const float cell = 0.08f, x_min = 3.0f, y_min = -4.0f;
  std::vector<float> other_heights = make_heights(bumps, nx, ny, x_min, y_min, cell);
  const HeightMap other = {other_heights.data(), nx, ny, x_min, y_min, cell};
  std::vector<Placement> on_other = random_placements(other, capacity);
  std::vector<SettleSummary> got_other(capacity, marker());
  tolerance = TOLERANCE_GENTLE;
  check_flag("a map of another size: set_map", settler.set_map(other), true);
  check_flag("a map of another size: settle",
             settler.settle(on_other.data(), capacity, got_other.data()), true);
  check_count("a map of another size: placements that differ",
              count_different(backend, reference(other, robot, on_other), got_other), 0);
}

// TEST 4: the settler keeps its own copy of the heights, and two settlers do not share anything.
void test_own_copy(Backend backend, const Robot& robot) {
  printf("TEST 4 on the %s: the map is copied\n", name_of(backend));
  tolerance = TOLERANCE_GENTLE;
  const int n = 1500;

  std::vector<float> heights = make_heights(bumps);
  const HeightMap map = {heights.data(), NX, NY, X_MIN, Y_MIN, CELL};
  std::vector<Placement> placements = random_placements(map, n);
  std::vector<SettleSummary> want = reference(map, robot, placements);

  Settler settler(robot, SETTINGS, NX * NY, n, backend);
  check_flag("set_map", settler.set_map(map), true);

  // A second settler with a higher map, alive at the same time
  std::vector<float> raised_heights = make_heights(raised_bumps);
  const HeightMap raised = {raised_heights.data(), NX, NY, X_MIN, Y_MIN, CELL};
  Settler second(robot, SETTINGS, NX * NY, n, backend);
  check_flag("set_map of a second settler", second.set_map(raised), true);

  // The caller reuses its array for something else
  for (float& height : heights) {
    height = 50.0f;
  }
  std::vector<SettleSummary> got(n, marker());
  check_flag("settle after the caller changed its heights",
             settler.settle(placements.data(), n, got.data()), true);
  check_count("    placements that differ from the map as it was",
              count_different(backend, want, got), 0);

  std::vector<SettleSummary> got_second(n, marker());
  check_flag("settle of the second settler", second.settle(placements.data(), n, got_second.data()),
             true);
  check_count("    placements that differ from its own map",
              count_different(backend, reference(raised, robot, placements), got_second), 0);
}

// TEST 5: what does not fit or makes no sense is refused, and changes nothing.
void test_refusals(Backend backend, const Robot& robot) {
  printf("TEST 5 on the %s: refusals\n", name_of(backend));
  tolerance = TOLERANCE_GENTLE;
  const int capacity = 10;

  std::vector<float> heights = make_heights(bumps);
  const HeightMap map = {heights.data(), NX, NY, X_MIN, Y_MIN, CELL};
  std::vector<Placement> placements = random_placements(map, capacity + 1);
  std::vector<SettleSummary> results(capacity + 1, marker());
  std::vector<SettleSummary> untouched = results;
  auto unwritten = [&] { return count_not_identical(results, untouched, 0, capacity + 1) == 0; };

  {
    Settler settler(robot, SETTINGS, NX * NY, capacity, backend);
    check_flag("no problem", settler.problem() == nullptr, true);
    check_flag("the buffers are there",
               settler.placements_buffer() != nullptr && settler.results_buffer() != nullptr, true);

    check_flag("settle before any map", settler.settle(placements.data(), capacity, results.data()),
               false);
    check_flag("settle_in_place before any map", settler.settle_in_place(capacity), false);
    check_flag("    no result was written", unwritten(), true);

    HeightMap bad = map;
    bad.h = nullptr;
    check_flag("a map without heights", settler.set_map(bad), false);
    bad = map;
    bad.nx = 0;
    check_flag("a map with nx 0", settler.set_map(bad), false);
    bad = map;
    bad.ny = -3;
    check_flag("a map with ny -3", settler.set_map(bad), false);
    bad = map;
    bad.cell = 0.0f;
    check_flag("a map with cell 0", settler.set_map(bad), false);
    bad = map;
    bad.cell = NAN;
    check_flag("a map with cell not a number", settler.set_map(bad), false);
    // nx * ny does not fit in an int: as an int it would be 0. The heights are never read.
    bad = map;
    bad.nx = 65536;
    bad.ny = 65536;
    check_flag("a map of 65536 x 65536", settler.set_map(bad), false);
    check_flag("settle after only refused maps",
               settler.settle(placements.data(), capacity, results.data()), false);

    check_flag("a map that fits exactly", settler.set_map(map), true);
    check_flag("one placement too many",
               settler.settle(placements.data(), capacity + 1, results.data()), false);
    check_flag("one placement too many, in place", settler.settle_in_place(capacity + 1), false);
    check_flag("a negative count", settler.settle(placements.data(), -1, results.data()), false);
    check_flag("a negative count, in place", settler.settle_in_place(-1), false);
    check_flag("no placements", settler.settle(nullptr, capacity, results.data()), false);
    check_flag("nowhere to put the results", settler.settle(placements.data(), capacity, nullptr),
               false);
    check_flag("    no result was written", unwritten(), true);

    check_flag("an empty batch", settler.settle(placements.data(), 0, results.data()), true);
    check_flag("an empty batch, in place", settler.settle_in_place(0), true);
    check_flag("    no result was written", unwritten(), true);

    // A refused map leaves the last good one in use, its grid too
    bad = map;
    bad.h = nullptr;
    bad.x_min += 1.0f;
    bad.cell = 0.07f;
    check_flag("a refused map after a good one", settler.set_map(bad), false);
    check_flag("a full batch", settler.settle(placements.data(), capacity, results.data()), true);
    std::vector<Placement> full(placements.begin(), placements.begin() + capacity);
    std::vector<SettleSummary> got(results.begin(), results.begin() + capacity);
    check_count("    placements that differ from the good map",
                count_different(backend, reference(map, robot, full), got), 0);
    check_flag("    the result past the batch is untouched",
               identical(results[capacity], untouched[capacity]), true);
  }

  // One cell too few for the map
  Settler small(robot, SETTINGS, NX * NY - 1, capacity, backend);
  check_flag("a map one cell too large", small.set_map(map), false);
  check_flag("    and no settle on it", small.settle(placements.data(), 1, results.data()), false);

#ifdef __CUDACC__
  check_flag("no CUDA error left behind", cudaGetLastError() == cudaSuccess, true);
#endif
}

// A settler that could not be made says why, refuses every call, and has no buffers.
void check_broken(const char* name, Settler& settler, const char* want_problem,
                  const HeightMap& map) {
  printf("  %s\n", name);
  Placement placement = {1.0f, 4.0f, 0.0f, {}};
  SettleSummary result = marker();
  check_flag("    it has a problem", settler.problem() != nullptr, true);
  if (want_problem != nullptr && settler.problem() != nullptr) {
    check_flag("    the problem is the expected sentence",
               strcmp(settler.problem(), want_problem) == 0, true);
  }
  check_flag("    no buffers",
             settler.placements_buffer() == nullptr && settler.results_buffer() == nullptr, true);
  check_flag("    set_map", settler.set_map(map), false);
  check_flag("    settle", settler.settle(&placement, 1, &result), false);
  check_flag("    settle_in_place", settler.settle_in_place(1), false);
  check_flag("    an empty batch", settler.settle(&placement, 0, &result), false);
  check_flag("    no result was written", identical(result, marker()), true);
}

// TEST 6: a bad robot, bad settings or bad sizes give a settler with a problem.
void test_problems(Backend backend, const Robot& robot, const HeightMap& map) {
  printf("TEST 6 on the %s: settlers with a problem\n", name_of(backend));

  Robot no_wheels = robot;
  no_wheels.n_wheels = 2;
  SettleSettings no_rounds = SETTINGS;
  no_rounds.n_rounds = 0;
  check_flag("the robot and the settings used here are bad",
             robot_problem(no_wheels) != nullptr && settings_problem(no_rounds) != nullptr, true);

  {
    Settler settler(no_wheels, SETTINGS, NX * NY, 10, backend);
    check_broken("a robot with two wheels", settler, robot_problem(no_wheels), map);
  }
  {
    Settler settler(robot, no_rounds, NX * NY, 10, backend);
    check_broken("settings with no rounds", settler, settings_problem(no_rounds), map);
  }
  {
    // The robot is checked first
    Settler settler(no_wheels, no_rounds, NX * NY, 10, backend);
    check_broken("both", settler, robot_problem(no_wheels), map);
  }
  {
    Settler settler(robot, SETTINGS, 0, 10, backend);
    check_broken("max_cells 0", settler, nullptr, map);
  }
  {
    Settler settler(robot, SETTINGS, NX * NY, 0, backend);
    check_broken("max_placements 0", settler, nullptr, map);
  }
  {
    Settler settler(robot, SETTINGS, -5, -5, backend);
    check_broken("negative sizes", settler, nullptr, map);
  }
}

int main() {
  std::vector<float> gentle_heights = make_heights(bumps);
  std::vector<float> raised_heights = make_heights(raised_bumps);
  std::vector<float> plateau_heights = make_heights(bumps_and_plateau);
  const HeightMap gentle = {gentle_heights.data(), NX, NY, X_MIN, Y_MIN, CELL};
  const HeightMap raised = {raised_heights.data(), NX, NY, X_MIN, Y_MIN, CELL};
  const HeightMap plateau = {plateau_heights.data(), NX, NY, X_MIN, Y_MIN, CELL};

  // With bellies and limits, so that the clearance and `feasible` are computed too
  const Robot helhest = with_limits(with_belly(HELHEST, HELHEST_BELLY), TEST_LIMITS);
  const Robot taros = with_limits(with_belly(TAROS, TAROS_BELLY), TEST_LIMITS);
  const Robot six = with_limits(with_belly(SIX, TAROS_BELLY), TEST_LIMITS);

  test_compare();

  std::vector<Backend> backends = {Backend::Cpu};
  if (HAS_CUDA) {
    backends.push_back(Backend::Gpu);
  }

  printf("TEST 2: a settler agrees with settle_batch_cpu\n");
  for (Backend backend : backends) {
    test_agrees(backend, "Helhest", helhest, "bumps", gentle, false);
    test_agrees(backend, "Taros", taros, "bumps", gentle, false);
    test_agrees(backend, "six wheels", six, "bumps", gentle, false);
    test_agrees(backend, "Helhest", helhest, "bumps and plateau", plateau, true);
    test_agrees(backend, "Taros", taros, "bumps and plateau", plateau, true);
    test_agrees(backend, "six wheels", six, "bumps and plateau", plateau, true);
  }
  for (Backend backend : backends) {
    test_reuse(backend, taros, gentle, raised, plateau);
  }
  for (Backend backend : backends) {
    test_own_copy(backend, taros);
  }
  for (Backend backend : backends) {
    test_refusals(backend, taros);
  }
  for (Backend backend : backends) {
    test_problems(backend, taros, gentle);
  }

  if (!HAS_CUDA) {
    printf("TEST 7: this build has no CUDA, and the GPU backend says so\n");
    Settler settler(taros, SETTINGS, NX * NY, 10, Backend::Gpu);
    check_broken("a settler on the GPU", settler, nullptr, gentle);
  }

  printf(failures == 0 ? "\nall checks passed\n" : "\n%d checks FAILED\n", failures);
  return failures == 0 ? 0 : 1;
}
