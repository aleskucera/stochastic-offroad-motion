#pragma once

#include <cmath>

struct HeightMap {
  const float* h;      // nx * ny heights; the cell at (ix, iy) is h[iy * nx + ix]
  int nx, ny;          // number of cells along x and along y
  float x_min, y_min;  // world position of the map's min corner [m]
  float cell;          // cell size [m]
};

struct HeightSample {
  float height;
  bool in_bounds;
};

__host__ __device__ inline float clampf(float value, float low, float high) {
  return fminf(fmaxf(value, low), high);
}

__host__ __device__ inline bool in_bounds(float value, float low, float high) {
  return (value >= low) && (value <= high);
}

__host__ __device__ inline HeightSample sample_height(const HeightMap& m, float x, float y) {
  bool x_in_bounds = in_bounds(x, m.x_min, m.x_min + m.nx * m.cell);
  bool y_in_bounds = in_bounds(y, m.y_min, m.y_min + m.ny * m.cell);

  bool in_bounds = x_in_bounds && y_in_bounds;

  // Position in cell units, measured from the first cell center (heights sit at cell centers)
  float grid_x = clampf(((x - m.x_min) / m.cell - 0.5f), 0.0f, (float)(m.nx - 1));
  float grid_y = clampf(((y - m.y_min) / m.cell - 0.5f), 0.0f, (float)(m.ny - 1));

  // The two neighboring cells along each axis, and the fraction between them (0 at lo, 1 at hi)
  int ix_lo = (int)floorf(grid_x);
  int ix_hi = (ix_lo + 1 < m.nx) ? ix_lo + 1 : m.nx - 1;  // the last cell has no upper neighbor
  float tx = grid_x - ix_lo;

  int iy_lo = (int)floorf(grid_y);
  int iy_hi = (iy_lo + 1 < m.ny) ? iy_lo + 1 : m.ny - 1;
  float ty = grid_y - iy_lo;

  // Interpolate along x on the lower and the upper row, then along y between the two
  float lin_interp_iy_lo = (1.0f - tx) * m.h[iy_lo * m.nx + ix_lo] + tx * m.h[iy_lo * m.nx + ix_hi];
  float lin_interp_iy_hi = (1.0f - tx) * m.h[iy_hi * m.nx + ix_lo] + tx * m.h[iy_hi * m.nx + ix_hi];

  float height = (1.0f - ty) * lin_interp_iy_lo + ty * lin_interp_iy_hi;

  return {height, in_bounds};
}

__global__ void sample_height_kernel(HeightMap map, const float* x, const float* y,
                                     HeightSample* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;  // the last block usually has more threads than remaining points
  out[i] = sample_height(map, x[i], y[i]);
}
