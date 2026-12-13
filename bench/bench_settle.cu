// Measures how fast the settle runs, on the CPU and on the GPU, in placements per second.
//
// Not a test: it checks nothing and is not run by ctest. Run it by hand:
//
//   ./build/bench_settle
//
// The GPU is timed three ways, because they answer different questions:
//
//   one shot   everything: make a Settler (which allocates), set the map, settle, free
//   cycle      what a planner pays each cycle once the Settler exists and has its map:
//              settle, which uploads the placements, runs, and downloads the results
//   kernel     settle_in_place: the run alone, on placements already on the device
//
// The CPU is timed on one thread and on every thread OpenMP gives it, built with -O3. In a build
// without OpenMP there is only the one-thread row.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "robot/robots.hpp"
#include "settle/settle_cpu.hpp"
#include "settle/settler.hpp"
#include "test_helpers.hpp"

using namespace som;

// A 20 m by 20 m map, about what a local planner works on
const int NX = 400;
const int NY = 400;
const float CELL = 0.05f;  // [m]
const float X_MIN = 0.0f;  // [m]
const float Y_MIN = 0.0f;  // [m]

// The same settings as test_settler.cpp
const SettleSettings SETTINGS = {70.0f * PI / 180.0f, 16, 6, 1};

const int REPEATS = 7;

// Repeatable random numbers in [0, 1)
unsigned int random_state = 1;
float random_unit() {
  random_state = random_state * 1664525u + 1013904223u;
  return (random_state >> 8) / 16777216.0f;
}
float random_between(float low, float high) { return low + (high - low) * random_unit(); }

// Runs `work` several times and returns the median time of one run [s]. The median ignores a
// run that was slow because something else used the machine.
template <typename Work>
double median_seconds(Work work) {
  std::vector<double> seconds;
  for (int repeat = 0; repeat < REPEATS; ++repeat) {
    auto start = std::chrono::steady_clock::now();
    work();
    auto stop = std::chrono::steady_clock::now();
    seconds.push_back(std::chrono::duration<double>(stop - start).count());
  }
  std::sort(seconds.begin(), seconds.end());
  return seconds[REPEATS / 2];
}

void print_row(const char* what, int n, double seconds) {
  printf("    %-15s %9.3f ms  %12.0f placements/s\n", what, seconds * 1e3, n / seconds);
}

void bench(const char* robot_name, const Robot& robot, const SettleSettings& settings,
           const HeightMap& map, int n) {
  printf("  %s, %d placements\n", robot_name, n);

  // Away from the edges, so that every wheel is on the map
  std::vector<Placement> placements(n);
  for (Placement& placement : placements) {
    placement.x = random_between(X_MIN + 2.0f, X_MIN + NX * CELL - 2.0f);
    placement.y = random_between(Y_MIN + 2.0f, Y_MIN + NY * CELL - 2.0f);
    placement.yaw = random_between(-PI, PI);
    for (int w = 0; w < MAX_WHEELS; ++w) {
      placement.steer[w] = random_between(-0.5f, 0.5f);
    }
  }
  std::vector<SettleSummary> results(n);

  auto settle_on_cpu = [&] {
    settle_batch_cpu(map, robot, settings, placements.data(), results.data(), n);
  };
#ifdef _OPENMP
  const int all_threads = omp_get_max_threads();
  omp_set_num_threads(1);
  print_row("CPU, 1 thread", n, median_seconds(settle_on_cpu));
  omp_set_num_threads(all_threads);
  char name[32];
  snprintf(name, sizeof(name), "CPU, %d threads", all_threads);
  print_row(name, n, median_seconds(settle_on_cpu));
#else
  print_row("CPU, 1 thread", n, median_seconds(settle_on_cpu));
#endif

  print_row(
      "GPU, one shot", n, median_seconds([&] {
        Settler one_shot(robot, settings, NX * NY, n, Backend::Gpu);
        if (!one_shot.set_map(map) || !one_shot.settle(placements.data(), n, results.data())) {
          printf("    the one shot failed\n");
        }
      }));

  Settler settler(robot, settings, NX * NY, n, Backend::Gpu);
  if (settler.problem() != nullptr || !settler.set_map(map)) {
    printf("    could not make the settler\n");
    return;
  }

  print_row("GPU, cycle", n, median_seconds([&] {
              if (!settler.settle(placements.data(), n, results.data())) {
                printf("    the cycle failed\n");
              }
            }));

  // The cycle above left the placements in the settler's buffer
  print_row("GPU, kernel", n, median_seconds([&] {
              if (!settler.settle_in_place(n)) {
                printf("    the kernel failed\n");
              }
            }));
}

int main() {
  std::vector<float> heights(NX * NY);
  for (int iy = 0; iy < NY; ++iy) {
    for (int ix = 0; ix < NX; ++ix) {
      heights[iy * NX + ix] = bumps(X_MIN + (ix + 0.5f) * CELL, Y_MIN + (iy + 0.5f) * CELL);
    }
  }
  const HeightMap map = {heights.data(), NX, NY, X_MIN, Y_MIN, CELL};

  // The first GPU call of a program sets up the device and is far slower than the rest
  Placement warm_up = {10.0f, 10.0f, 0.0f, {}};
  SettleSummary unused;
  Settler warm_up_settler(with_limits(TAROS, {-1.0f, 1.0f, -1.0f, 1.0f, 0.0f}), SETTINGS, NX * NY,
                          1, Backend::Gpu);
  if (!warm_up_settler.set_map(map) || !warm_up_settler.settle(&warm_up, 1, &unused)) {
    printf("the GPU is not usable: %s\n",
           warm_up_settler.problem() ? warm_up_settler.problem() : "the settle failed");
    return 1;
  }

  printf("settle: %d x %d map, %d rim samples per side, %d rounds, median of %d runs\n", NX, NY,
         SETTINGS.n_side, SETTINGS.n_rounds, REPEATS);
  // The Settler refuses a robot without limits. These are wide: nothing on this map breaks them.
  const Limits limits = {-1.0f, 1.0f, -1.0f, 1.0f, 0.0f};
  const Robot helhest = with_limits(HELHEST, limits);
  const Robot taros = with_limits(TAROS, limits);
  const Robot six = with_limits(SIX, limits);

  for (int n : {1000, 10000, 100000}) {
    bench("Helhest", helhest, SETTINGS, map, n);
    bench("Taros", taros, SETTINGS, map, n);
    bench("six wheels", six, SETTINGS, map, n);
  }

  // The robots above are the test robots: thin-disc wheels and no belly. These are the measured
  // ones, with a wheel width and a belly, for 1, 3 and 5 lines of rim samples across the tread.
  for (int n_across : {1, 3, 5}) {
    SettleSettings settings = SETTINGS;
    settings.n_across = n_across;
    printf("n_across %d\n", n_across);
    bench("helhest()", som::helhest(), settings, map, 10000);
    bench("pyros()", som::pyros(), settings, map, 10000);
  }
  return 0;
}
