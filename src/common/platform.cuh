#pragma once

// The shared headers mark every function __host__ __device__, so that one copy of the math
// runs both on the CPU and inside a CUDA kernel. A plain C++ compiler does not know these two
// keywords; for it they are defined as nothing. Code that needs CUDA itself (kernels, device
// memory) does not belong in a shared header.
#ifndef __CUDACC__
#define __host__
#define __device__
#endif
