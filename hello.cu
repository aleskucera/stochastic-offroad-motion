#include <cstdio>
#include <cuda_runtime.h>
#include "heightmap.cuh"

int main() {
    const int n = 1000;  // deliberately not a multiple of 256
                         //
    const int nx = 100;
    const int ny = 100;
    const float x_min = 0.1f;
    const float y_min = -0.2f;
    const float cell = 0.1f;

    float h[nx * ny];
    for (int iy = 0; iy < ny; ++iy) {
      for (int ix = 0; ix < nx; ++ix) {
        h[iy * nx + ix] = 0.1f * ix * ix - 0.3f * iy + 0.05f * ix * iy;
      }
    }

    // 1. Build everything on the CPU: h[] (nx * ny heights), x[] and y[] (n points each).
    //    Let some points fall outside the map.
    HeightMap map = {h, nx, ny, x_min, y_min, cell};

    // 2. Allocate on the GPU and copy the inputs over
    float *d_h, *d_x, *d_y;
    HeightSample* d_out;
    cudaMalloc(&d_h, nx * ny * sizeof(float));
    cudaMalloc(&d_x, n * sizeof(float));
    cudaMalloc(&d_y, n * sizeof(float));
    cudaMalloc(&d_out, n * sizeof(HeightSample));
    cudaMemcpy(d_h, h, nx * ny * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_y, y, n * sizeof(float), cudaMemcpyHostToDevice);

    // 3. The GPU needs its own copy of the struct, pointing at the GPU heights
    HeightMap d_map = map;
    d_map.h = d_h;

    // 4. Launch, wait, copy the results back
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;  // rounds up
    sample_height_kernel<<<blocks, threads>>>(d_map, d_x, d_y, d_out, n);
    cudaDeviceSynchronize();
    cudaMemcpy(out, d_out, n * sizeof(HeightSample), cudaMemcpyDeviceToHost);

    // 5. Compare with the CPU, point by point
    int failures = 0;
    for (int i = 0; i < n; ++i) {
      HeightSample want = sample_height(map, x[i], y[i]);
      if (out[i].height != want.height || out[i].in_bounds != want.in_bounds) ++failures;
    }

    cudaFree(d_h); cudaFree(d_x); cudaFree(d_y); cudaFree(d_out);
    return failures == 0 ? 0 : 1;
  }
