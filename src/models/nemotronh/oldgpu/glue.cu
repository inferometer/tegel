// src/models/nemotronh/oldgpu/glue.cu - the steps between the matrix products; see kernels.hpp.
#include "models/nemotronh/oldgpu/kernels.hpp"

#include "models/nemotronh/oldgpu/launch.hpp"

#include <cuda_runtime.h>

#include <algorithm>

namespace basalt::models::nemotronh::oldgpu {
namespace {

constexpr int kThreads = 256;

/// With `a` x takes a and b (which may be null) first, as add_kernel gives them to it.
__global__ void rms_norm_kernel(float* __restrict__ x, const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ w, int width, float eps,
                                float* __restrict__ out, float* __restrict__ host) {
    constexpr int kMax = 8;   // fours a thread holds
    const size_t r = blockIdx.x;
    float4* const xr = reinterpret_cast<float4*>(x + r * width);
    const float4 *ar = reinterpret_cast<const float4*>(a + r * width), *br = reinterpret_cast<const float4*>(b + r * width), *wr = reinterpret_cast<const float4*>(w);
    const int fours = width / 4;
    float4 v[kMax];
    float square = 0.0f;
#pragma unroll
    for (int i = 0; i < kMax; ++i)
        if (const int c = threadIdx.x + i * kThreads; c < fours) {
            v[i] = xr[c];
            if (a != nullptr) {
                float4 y = ar[c];
                if (b != nullptr) {
                    const float4 z = br[c];
                    y.x += z.x, y.y += z.y, y.z += z.z, y.w += z.w;
                }
                v[i].x += y.x, v[i].y += y.y, v[i].z += y.z, v[i].w += y.w;
                xr[c] = v[i];
            }
            square = fmaf(v[i].w, v[i].w, fmaf(v[i].z, v[i].z, fmaf(v[i].y, v[i].y, fmaf(v[i].x, v[i].x, square))));
        }
    __shared__ float sums[kThreads / 32];
    const float inv = 1.0f / sqrtf(block_sum(square, sums) / static_cast<float>(width) + eps);
#pragma unroll
    for (int i = 0; i < kMax; ++i)
        if (const int c = threadIdx.x + i * kThreads; c < fours) {
            const float4 n = wr[c];
            const float4 y = make_float4(v[i].x * inv * n.x, v[i].y * inv * n.y, v[i].z * inv * n.z, v[i].w * inv * n.w);
            reinterpret_cast<float4*>(out + r * width)[c] = y;
            if (host != nullptr) reinterpret_cast<float4*>(host + r * width)[c] = y;
        }
}

__global__ void relu2_kernel(float* x, int64_t n) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; i < n; i += static_cast<int64_t>(gridDim.x) * kThreads) {
        const float v = fmaxf(x[i], 0.0f);
        x[i] = v * v;
    }
}

__global__ void add_kernel(float* __restrict__ x, const float* __restrict__ a, const float* __restrict__ b, int64_t n) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; i < n; i += static_cast<int64_t>(gridDim.x) * kThreads)
        x[i] += b ? a[i] + b[i] : a[i];
}

/// A warp O outputs of J rows, so that they share their reads; lane l takes the neighbours 4l..4l + 3 of every 128 values.
template <int O, int J>
__global__ void f32_kernel(const float* __restrict__ w, int n_out, int n_in, const float* __restrict__ x, int first, float* __restrict__ out) {
    const int o0 = (blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5)) * O, lane = threadIdx.x & 31;
    if (o0 >= n_out) return;
    const size_t r0 = static_cast<size_t>(first) + static_cast<size_t>(blockIdx.y) * J;
    const float4* const wr = reinterpret_cast<const float4*>(w + static_cast<size_t>(o0) * n_in) + lane;
    const float4* const xr = reinterpret_cast<const float4*>(x + r0 * n_in) + lane;
    float acc[O][J];
#pragma unroll
    for (int o = 0; o < O; ++o)
#pragma unroll
        for (int j = 0; j < J; ++j) acc[o][j] = 0.0f;
    const int row = n_in / 4;
    for (int b = 0; b < row; b += 32) {
        float4 v[J];
#pragma unroll
        for (int j = 0; j < J; ++j) v[j] = xr[j * row + b];
#pragma unroll
        for (int o = 0; o < O; ++o) {
            const float4 a = wr[o * row + b];
#pragma unroll
            for (int j = 0; j < J; ++j) acc[o][j] = fmaf(a.w, v[j].w, fmaf(a.z, v[j].z, fmaf(a.y, v[j].y, fmaf(a.x, v[j].x, acc[o][j]))));
        }
    }
#pragma unroll
    for (int o = 0; o < O; ++o)
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const float s = warp_sum(acc[o][j]);
            if (lane == 0) out[(r0 + j) * n_out + o0 + o] = s;
        }
}

unsigned value_blocks(int64_t n) { return static_cast<unsigned>(std::min<int64_t>((n + kThreads - 1) / kThreads, 65535)); }

}  // namespace

void rms_norm(const float* x, const float* w, int rows, int width, float eps, float* out, void* stream, float* host) {
    if (rows <= 0) return;
    if (width % 4 != 0 || width > 32 * kThreads) throw std::runtime_error("nemotronh rms_norm: unsupported width");
    rms_norm_kernel<<<rows, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(const_cast<float*>(x), nullptr, nullptr, w, width, eps, out, host);   // without `a` x is only read
    launched("rms_norm");
}

void add_norm(float* x, const float* a, const float* b, const float* w, int rows, int width, float eps, float* out, void* stream, float* host) {
    if (a == nullptr) return rms_norm(x, w, rows, width, eps, out, stream, host);
    if (rows <= 0) return;
    if (width % 4 != 0 || width > 32 * kThreads) throw std::runtime_error("nemotronh add_norm: unsupported width");
    rms_norm_kernel<<<rows, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(x, a, b, w, width, eps, out, host);
    launched("add_norm");
}

void relu2(float* x, int64_t n, void* stream) {
    if (n <= 0) return;
    relu2_kernel<<<value_blocks(n), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(x, n);
    launched("relu2");
}

void add(float* x, const float* a, const float* b, int64_t n, void* stream) {
    if (n <= 0) return;
    add_kernel<<<value_blocks(n), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(x, a, b, n);
    launched("add");
}

void f32_rows(const float* w, int n_out, int n_in, const float* x, int rows, float* out, void* stream) {
    if (rows <= 0) return;
    if (n_in % 128 != 0) throw std::runtime_error("nemotronh f32_rows: unsupported width");
    constexpr int O = 4, J = 8;
    if (n_out % O != 0) throw std::runtime_error("nemotronh f32_rows: unsupported number of outputs");
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto blocks = [&](int o) { return static_cast<unsigned>((n_out / o + kThreads / 32 - 1) / (kThreads / 32)); };
    const int groups = rows / J, rest = rows % J;
    if (groups > 0) f32_kernel<O, J><<<dim3(blocks(O), static_cast<unsigned>(groups)), kThreads, 0, s>>>(w, n_out, n_in, x, 0, out);
    if (rest > 0) f32_kernel<1, 1><<<dim3(blocks(1), static_cast<unsigned>(rest)), kThreads, 0, s>>>(w, n_out, n_in, x, groups * J, out);
    launched("f32_rows");
}

}  // namespace basalt::models::nemotronh::oldgpu
