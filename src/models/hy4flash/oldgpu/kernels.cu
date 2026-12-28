// src/models/hy4flash/oldgpu/kernels.cu - see kernels.hpp.
#include "models/hy4flash/oldgpu/kernels.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::hy4flash::oldgpu {
namespace {

constexpr int kThreads = 256;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_tree(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
/// The sum of every thread's v: lanes by a tree, the warps in order.
__device__ __forceinline__ float block_sum(float v, float* red) {
    v = warp_tree(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = 0.0f;
#pragma unroll
    for (int i = 0; i < kThreads / 32; ++i) r += red[i];
    __syncthreads();
    return r;
}

// A block per stream (x) and row (y).
__global__ void __launch_bounds__(kThreads) engram_kernel(const float* __restrict__ kv, const float* __restrict__ kv_b, const float* __restrict__ gate_w,
                                                          const float* __restrict__ pre_gamma, const float* __restrict__ hc_scale,
                                                          const float* __restrict__ valid_rows, int n, float eps, float* __restrict__ x) {
    __shared__ float red[kThreads / 32];
    const int i = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
    const float valid = valid_rows[r];
    float* xi = x + (static_cast<size_t>(r) * 4 + i) * n;
    const float* row = kv + static_cast<size_t>(r) * 5 * n;
    const float *key = row + static_cast<size_t>(i) * n, *kb = kv_b + static_cast<size_t>(i) * n;
    const float *val = row + static_cast<size_t>(4) * n, *vb = kv_b + static_cast<size_t>(4) * n;
    const float *gw = gate_w + static_cast<size_t>(i) * n, *hs = hc_scale + static_cast<size_t>(i) * n;
    float ssx = 0.0f, ssk = 0.0f, ssv = 0.0f;
    for (int j = t; j < n; j += kThreads) {
        const float k = key[j] + kb[j], v = val[j] + vb[j];
        ssx = fmaf(xi[j], xi[j], ssx), ssk = fmaf(k, k, ssk), ssv = fmaf(v, v, ssv);
    }
    ssx = block_sum(ssx, red), ssk = block_sum(ssk, red), ssv = block_sum(ssv, red);
    const float fn = static_cast<float>(n);
    const float rx = 1.0f / sqrtf(ssx / fn + eps), rk = 1.0f / sqrtf(ssk / fn + eps), rv = 1.0f / sqrtf(ssv / fn + eps);
    float dot = 0.0f;
    for (int j = t; j < n; j += kThreads) dot = fmaf((xi[j] * rx) * ((key[j] + kb[j]) * rk), gw[j], dot);
    dot = block_sum(dot, red) * (1.0f / sqrtf(fn));
    const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    const float gate = 1.0f / (1.0f + expf(dot < 0.0f ? mag : -mag));
    for (int j = t; j < n; j += kThreads) {
        const float signal = ((val[j] + vb[j]) * rv) * pre_gamma[j];
        xi[j] += signal * (gate + hs[j]) * valid;
    }
}

__global__ void gate_kernel(const float* __restrict__ g, float* __restrict__ x, int64_t count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) x[i] *= 1.0f / (1.0f + expf(-g[i]));
}

// A block per row; a thread an output, and those 256 further.
__global__ void __launch_bounds__(kThreads) f32_kernel(const float* __restrict__ w, int n_out, int n_in, float scale, const float* __restrict__ x,
                                                       float* __restrict__ y, int64_t ld_y) {
    const float* xr = x + static_cast<size_t>(blockIdx.x) * n_in;
    for (int o = threadIdx.x; o < n_out; o += kThreads) {
        const float* wr = w + static_cast<size_t>(o) * n_in;
        float acc = 0.0f;
        for (int c = 0; c < n_in; ++c) acc = fmaf(wr[c], xr[c], acc);
        y[static_cast<size_t>(blockIdx.x) * ld_y + o] = acc * scale;
    }
}

}  // namespace

void engram_apply(const float* kv, const float* kv_b, const float* gate_w, const float* pre_gamma, const float* hc_scale, const float* valid, int rows, int n,
                  float eps, float* x, void* stream) {
    if (rows <= 0) return;
    if (n < kThreads || n % kThreads != 0) throw std::invalid_argument("engram_apply: a width in whole 256s");
    engram_kernel<<<dim3(4, rows), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(kv, kv_b, gate_w, pre_gamma, hc_scale, valid, n, eps, x);
    check("engram_apply");
}

void gate_sigmoid(const float* g, float* x, int64_t count, void* stream) {
    if (count <= 0) return;
    gate_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(g, x, count);
    check("gate_sigmoid");
}

void f32_rows(const float* w, int n_out, int n_in, float scale, const float* x, int rows, float* y, int64_t ld_y, void* stream) {
    if (rows <= 0 || n_out <= 0) return;
    f32_kernel<<<rows, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(w, n_out, n_in, scale, x, y, ld_y > 0 ? ld_y : n_out);
    check("f32_rows");
}

}  // namespace basalt::models::hy4flash::oldgpu
