// src/oldgpu/rows.cu - see rows.hpp.
#include "oldgpu/rows.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::oldgpu {
namespace {

constexpr int kThreads = 256;

__global__ void move_rows_kernel(const float* __restrict__ from, float* __restrict__ to, const int32_t* __restrict__ dst, int width) {
    const size_t r = blockIdx.x, d = dst ? dst[r] : r;
    for (int c = threadIdx.x; c < width; c += kThreads) to[d * width + c] = from[r * width + c];
}

constexpr int kLandBlocks = 24, kLandThreads = 192;

__global__ void land_rows_kernel(const float4* __restrict__ host, float4* __restrict__ to, const int32_t* __restrict__ dst, int rows, int fours) {
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        const size_t d = dst[r];
        for (int c = threadIdx.x; c < fours; c += kLandThreads) to[d * fours + c] = host[static_cast<size_t>(r) * fours + c];
    }
}

__global__ void fetch_kernel(const uint32_t* __restrict__ host, uint32_t* __restrict__ card, size_t words) {
    const size_t i = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (i < words) card[i] = host[i];
}

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

void move_rows(const float* from, float* to, const int32_t* dst, int rows, int width, void* stream) {
    if (rows <= 0) return;
    move_rows_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(from, to, dst, width);
    check("move_rows");
}

void land_rows(const float* host, float* to, const int32_t* dst, int rows, int width, void* stream) {
    if (rows <= 0) return;
    if (width % 4 != 0) throw std::runtime_error("land_rows: unsupported width");
    land_rows_kernel<<<std::min(rows, kLandBlocks), kLandThreads, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const float4*>(host), reinterpret_cast<float4*>(to), dst, rows, width / 4);
    check("land_rows");
}

void fetch(const void* host, void* card, size_t bytes, void* stream) {
    if (bytes == 0) return;
    if (bytes % 4 != 0) throw std::runtime_error("fetch: not whole words");
    const size_t words = bytes / 4;
    fetch_kernel<<<static_cast<unsigned>((words + kThreads - 1) / kThreads), kThreads, 0, (cudaStream_t) stream>>>(
        static_cast<const uint32_t*>(host), static_cast<uint32_t*>(card), words);
    check("fetch");
}

}  // namespace basalt::oldgpu
