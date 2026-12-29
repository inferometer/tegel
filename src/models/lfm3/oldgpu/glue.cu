// src/models/lfm3/oldgpu/glue.cu - see kernels.hpp.
#include "models/lfm3/oldgpu/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::models::lfm3::oldgpu {
namespace {

constexpr int kThreads = 256, kHeld = 32;   ///< values of a row a thread holds at most

void launched(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("lfm3 ") + what + ": " + cudaGetErrorString(e));
}

/// The sum over the block, its warps in their order; `sums` is shared memory, one value a warp.
__device__ __forceinline__ float block_sum(float v, float* sums) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) sums[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < kThreads / 32; ++i) s += sums[i];
    __syncthreads();
    return s;
}

/// A block a row. `join`: the row's own input goes to `kept`, where no row of this call reads what it overwrites.
__global__ void conv_kernel(ShortConv c, int width, bool join) {
    const int64_t r = blockIdx.x, pos = c.pos0 + r;
    const float* row = c.bcx + r * 3 * width;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        const float* w = c.w + static_cast<size_t>(i) * kTaps;
        float sum = 0.0f, own = 0.0f;
#pragma unroll
        for (int k = 0; k < kTaps; ++k) {
            const int back = kTaps - 1 - k;
            if (pos < back) continue;
            float u;
            if (r >= back) {
                const float* from = row - static_cast<int64_t>(back) * 3 * width;
                u = from[i] * from[2 * width + i];
            } else {
                u = c.kept[static_cast<size_t>((pos - back) % kKept) * width + i];
            }
            if (back == 0) own = u;
            sum = fmaf(w[k], u, sum);
        }
        c.out[r * width + i] = row[width + i] * sum;
        if (join) c.kept[static_cast<size_t>(pos % kKept) * width + i] = own;
    }
}

/// Row `first` + block of a call into `kept`.
__global__ void keep_kernel(ShortConv c, int first, int width) {
    const int64_t r = first + static_cast<int64_t>(blockIdx.x);
    const float* row = c.bcx + r * 3 * width;
    float* to = c.kept + static_cast<size_t>((c.pos0 + r) % kKept) * width;
    for (int i = threadIdx.x; i < width; i += kThreads) to[i] = row[i] * row[2 * width + i];
}

__global__ void gate_kernel(float* __restrict__ x, const float* __restrict__ gate, int64_t ld, int heads, int dim) {
    const size_t r = blockIdx.x;
    float* row = x + r * heads * dim;
    for (int i = threadIdx.x; i < heads * dim; i += kThreads) row[i] /= 1.0f + expf(-gate[r * ld + i / dim]);
}

__global__ void end_kernel(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ post, const float* __restrict__ next, int width, float eps,
                           float* __restrict__ xn) {
    __shared__ float sums[kThreads / 32];
    const int t = threadIdx.x, n = width / kThreads;
    const size_t at = static_cast<size_t>(blockIdx.x) * width + t;
    float v[kHeld], s = 0.0f;
#pragma unroll
    for (int j = 0; j < kHeld; ++j)
        if (j < n) v[j] = y[at + j * kThreads], s = fmaf(v[j], v[j], s);
    const float a = 1.0f / sqrtf(block_sum(s, sums) / static_cast<float>(width) + eps);
    s = 0.0f;
#pragma unroll
    for (int j = 0; j < kHeld; ++j)
        if (j < n) {
            v[j] = fmaf(v[j] * a, post[t + j * kThreads], x[at + j * kThreads]);
            x[at + j * kThreads] = v[j];
            s = fmaf(v[j], v[j], s);
        }
    const float b = 1.0f / sqrtf(block_sum(s, sums) / static_cast<float>(width) + eps);
#pragma unroll
    for (int j = 0; j < kHeld; ++j)
        if (j < n) xn[at + j * kThreads] = v[j] * b * next[t + j * kThreads];
}

}  // namespace

void short_conv(const ShortConv& c, int rows, int width, void* stream) {
    if (rows <= 0) return;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const bool join = rows + kTaps - 1 <= kKept;
    conv_kernel<<<static_cast<unsigned>(rows), kThreads, 0, s>>>(c, width, join);
    if (!join) {
        const int n = std::min(rows, kKept);
        keep_kernel<<<static_cast<unsigned>(n), kThreads, 0, s>>>(c, rows - n, width);
    }
    launched("short_conv");
}

void gate_heads(float* x, const float* gate, int64_t ld, int rows, int heads, int dim, void* stream) {
    if (rows <= 0) return;
    gate_kernel<<<static_cast<unsigned>(rows), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(x, gate, ld, heads, dim);
    launched("gate_heads");
}

void end_sublayer(float* x, const float* y, const float* post, const float* next, int rows, int width, float eps, float* xn, void* stream) {
    if (rows <= 0) return;
    if (width % kThreads != 0 || width > kHeld * kThreads) throw std::invalid_argument("lfm3 end_sublayer: a width without a kernel");
    end_kernel<<<static_cast<unsigned>(rows), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(x, y, post, next, width, eps, xn);
    launched("end_sublayer");
}

}  // namespace basalt::models::lfm3::oldgpu
