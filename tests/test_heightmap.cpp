// Tests for sample_height. Every expected value comes from geometry, not from another
// implementation: a plane (which bilinear interpolation reproduces exactly) and a single
// raised cell (which shows where each interpolation weight goes).
//
// Runs on the CPU: sample_height is __host__ __device__, so the same code runs in a kernel.

#include <cmath>
#include <cstdio>

#include "terrain/heightmap.cuh"

using namespace som;

// A deliberately awkward map: not square, and not at the world origin, so a swapped axis
// or a forgotten x_min cannot cancel out.
const int NX = 7;
const int NY = 4;
const float CELL = 0.1f;  // [m]
const float X_MIN = -0.2f;  // [m]
const float Y_MIN = 0.5f;  // [m]

const float TOLERANCE = 1e-5f;  // [m]

int failures = 0;

void check(const char* name, HeightSample got, float want_height, bool want_in_bounds) {
  bool ok = fabsf(got.height - want_height) < TOLERANCE && got.in_bounds == want_in_bounds;
  if (!ok) {
    ++failures;
  }
  printf("  %-34s height %9.6f (want %9.6f)  in_bounds %d (want %d)  %s\n", name, got.height,
         want_height, got.in_bounds, want_in_bounds, ok ? "ok" : "FAIL");
}

// World position of the center of cell (ix, iy): where that cell's height sits.
float center_x(int ix) { return X_MIN + (ix + 0.5f) * CELL; }
float center_y(int iy) { return Y_MIN + (iy + 0.5f) * CELL; }

// TEST 1: a plane z = a*x + b*y + c.
// Inside the span of the cell centers the sample must equal the plane exactly. Beyond the
// outermost centers the height is held flat (clamped), so the expected value is the plane at
// the position clamped to that span.
void test_plane() {
  printf("plane\n");
  const float a = 0.3f;  // slope along x; different from b so the axes cannot be confused
  const float b = -0.7f;  // slope along y
  const float c = 1.0f;

  float heights[NX * NY];
  for (int iy = 0; iy < NY; ++iy) {
    for (int ix = 0; ix < NX; ++ix) {
      heights[iy * NX + ix] = a * center_x(ix) + b * center_y(iy) + c;
    }
  }
  HeightMap map = {heights, NX, NY, X_MIN, Y_MIN, CELL};

  // The plane at (x, y) clamped to the span of the cell centers.
  auto expected = [&](float x, float y) {
    float clamped_x = fminf(fmaxf(x, center_x(0)), center_x(NX - 1));
    float clamped_y = fminf(fmaxf(y, center_y(0)), center_y(NY - 1));
    return a * clamped_x + b * clamped_y + c;
  };
  auto check_at = [&](const char* name, float x, float y, bool want_in_bounds) {
    check(name, sample_height(map, x, y), expected(x, y), want_in_bounds);
  };

  // Interior
  check_at("cell center", center_x(2), center_y(1), true);
  check_at("midpoint between two centers", center_x(2) + 0.5f * CELL, center_y(1), true);
  check_at("arbitrary point", 0.1234f, 0.6789f, true);

  // Inside the map but outside the span of the centers: the outer half-cell band
  check_at("outer band, low x", X_MIN + 0.2f * CELL, center_y(1), true);
  check_at("outer band, low y", center_x(3), Y_MIN + 0.2f * CELL, true);

  // Near the far edges, where the last cell has no upper neighbor. A hair inside the edge,
  // not exactly on it: X_MIN + NX * CELL rounds differently in the test and in the function,
  // so "exactly on the edge" would test float rounding instead of the sampler.
  const float x_far = X_MIN + (NX - 0.001f) * CELL;
  const float y_far = Y_MIN + (NY - 0.001f) * CELL;
  check_at("far edge in x", x_far, center_y(2), true);
  check_at("far edge in y", center_x(3), y_far, true);
  check_at("far corner", x_far, y_far, true);

  // Outside the map: flagged, and the height is that of the nearest edge
  check_at("outside, below x", X_MIN - 1.0f, center_y(2), false);
  check_at("outside, above x", X_MIN + NX * CELL + 1.0f, center_y(2), false);
  check_at("outside, below y", center_x(2), Y_MIN - 1.0f, false);
  check_at("outside, above y", center_x(2), Y_MIN + NY * CELL + 1.0f, false);
}

// TEST 2: one raised cell, every other cell zero.
// A plane cannot show WHICH corner each weight goes to; a single spike can. Its height must
// appear in full at its own center, fade linearly to the neighboring centers, and be absent
// one full cell away. Each expected value is spike height times the product of two weights.
void test_single_raised_cell() {
  printf("single raised cell\n");
  const int spike_ix = 4;
  const int spike_iy = 1;
  const float spike = 2.0f;  // [m]

  float heights[NX * NY] = {0.0f};
  heights[spike_iy * NX + spike_ix] = spike;
  HeightMap map = {heights, NX, NY, X_MIN, Y_MIN, CELL};

  float x = center_x(spike_ix);
  float y = center_y(spike_iy);

  check("at the spike's center", sample_height(map, x, y), spike, true);

  // Halfway to each of the four neighbors: half the spike
  check("half a cell toward +x", sample_height(map, x + 0.5f * CELL, y), 0.5f * spike, true);
  check("half a cell toward -x", sample_height(map, x - 0.5f * CELL, y), 0.5f * spike, true);
  check("half a cell toward +y", sample_height(map, x, y + 0.5f * CELL), 0.5f * spike, true);
  check("half a cell toward -y", sample_height(map, x, y - 0.5f * CELL), 0.5f * spike, true);

  // Unequal fractions on the two axes, so swapped weights would give a different number:
  // 0.25 of a cell along x leaves weight 0.75, 0.5 along y leaves 0.5.
  check("quarter in x, half in y", sample_height(map, x + 0.25f * CELL, y + 0.5f * CELL),
        0.75f * 0.5f * spike, true);

  // One full cell away the spike must not be felt at all
  check("one cell toward +x", sample_height(map, x + CELL, y), 0.0f, true);
  check("one cell toward -x", sample_height(map, x - CELL, y), 0.0f, true);
  check("one cell toward +y", sample_height(map, x, y + CELL), 0.0f, true);
  check("one cell toward -y", sample_height(map, x, y - CELL), 0.0f, true);
  check("one cell diagonally", sample_height(map, x + CELL, y + CELL), 0.0f, true);
}

int main() {
  test_plane();
  test_single_raised_cell();

  if (failures == 0) {
    printf("test_heightmap: all checks passed\n");
    return 0;
  }
  printf("test_heightmap: %d check(s) FAILED\n", failures);
  return 1;  // a non-zero exit code is how ctest sees a failure
}
