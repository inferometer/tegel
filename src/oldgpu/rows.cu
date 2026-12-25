// src/oldgpu/rows.cu - see rows.hpp.
#include "oldgpu/rows.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::oldgpu {
namespace {

constexpr int kThreads = 256;

__global__ void move_rows_kernel(const float* __restrict__ from, float* __restrict__ to, const int32_t* __restrict__ dst, int width) {
    const size_t r = blockIdx.x, d = dst ? dst[r] : r;
    for (int c = threadIdx.x; c < width; c += kThreads) to[d * width + c] = from[r * width + c];
}

}  // namespace

void move_rows(const float* from, float* to, const int32_t* dst, int rows, int width, void* stream) {
    if (rows <= 0) return;
    move_rows_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(from, to, dst, width);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("move_rows: ") + cudaGetErrorString(e));
}

}  // namespace basalt::oldgpu
