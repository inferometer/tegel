// src/oldgpu/hyper.cu - see hyper.hpp. Plain FP32 for every family: no cp.async, no tensor cores. One block a row; a
// projection's element i goes to thread i % 256 with one FMA, a block's sum is hyper_host.cpp's block_sum. The
// identity form's mixes read a row's streams once for all projections; the Sinkhorn form's, with 24 of them, once for each.
// A few rows of the identity form give each of the 8 warps a block of its own.
#include "oldgpu/hyper.hpp"
#include "oldgpu/hyper_math.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <type_traits>

namespace basalt::oldgpu::hyper {
namespace {

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__global__ void __launch_bounds__(kLanes) sinkhorn_mixes_kernel(const float* __restrict__ x, const float* __restrict__ fn, const float* __restrict__ scale,
                                                                 const float* __restrict__ base, int flat, int mixes, float rms_eps, float eps, int sinkhorn,
                                                                 float magnitude, int stride, float* __restrict__ coef) {
    __shared__ float red[kWarps], part[kCoef + 1];
    const size_t r = blockIdx.x;
    const int t = threadIdx.x;
    const float* xr = x + r * static_cast<size_t>(flat);
    for (int m = 0; m <= mixes; ++m) {
        const float* w = m < mixes ? fn + static_cast<size_t>(m) * flat : xr;
        float v = 0.0f;
        for (int i = t; i < flat; i += kLanes) v = fmaf(xr[i], w[i], v);
#pragma unroll
        for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if ((t & 31) == 0) red[t >> 5] = v;
        __syncthreads();
        if (t == 0) {
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < kWarps; ++i) sum += red[i];
            part[m] = sum;
        }
        __syncthreads();
    }
    if (t == 0) coefficients(part, mixes, flat, rms_eps, eps, sinkhorn, magnitude, scale, base, coef + r * static_cast<size_t>(stride));
}

// One thread's part of M projections of a row's streams and of their norm, side by side: element i, i + kLanes, .. to v[m],
// kAhead values at a time.
template <int M>
__device__ __forceinline__ void project(const float* __restrict__ xr, const float* __restrict__ fn, int flat, int i, float (&v)[M + 1]) {
    constexpr int kAhead = 8;
#pragma unroll
    for (int m = 0; m <= M; ++m) v[m] = 0.0f;
    const auto add = [&](float xi, const float (&w)[M]) {
#pragma unroll
        for (int m = 0; m < M; ++m) v[m] = fmaf(xi, w[m], v[m]);
        v[M] = fmaf(xi, xi, v[M]);
    };
    for (; i + (kAhead - 1) * kLanes < flat; i += kAhead * kLanes) {
        float xv[kAhead], w[kAhead][M];
#pragma unroll
        for (int k = 0; k < kAhead; ++k) {
            xv[k] = xr[i + k * kLanes];
#pragma unroll
            for (int m = 0; m < M; ++m) w[k][m] = fn[static_cast<size_t>(m) * flat + i + k * kLanes];
        }
#pragma unroll
        for (int k = 0; k < kAhead; ++k) add(xv[k], w[k]);
    }
    for (; i < flat; i += kLanes) {
        float w[M];
#pragma unroll
        for (int m = 0; m < M; ++m) w[m] = fn[static_cast<size_t>(m) * flat + i];
        add(xr[i], w);
    }
#pragma unroll
    for (int m = 0; m <= M; ++m) {
#pragma unroll
        for (int o = 16; o; o >>= 1) v[m] += __shfl_down_sync(0xffffffffu, v[m], o);
    }
}
/// The warps' sums [kWarps][M + 1] in order, and the row's coefficients.
template <int M>
__device__ __forceinline__ void finish(const float* red, int flat, float rms_eps, float eps, float magnitude, const float* scale, const float* base, float* coef) {
    float part[M + 1];
#pragma unroll
    for (int m = 0; m <= M; ++m) {
        part[m] = 0.0f;
#pragma unroll
        for (int i = 0; i < kWarps; ++i) part[m] += red[i * (M + 1) + m];
    }
    coefficients(part, M, flat, rms_eps, eps, 0, magnitude, scale, base, coef);
}

template <int M>
__global__ void __launch_bounds__(kLanes) mixes_kernel(const float* __restrict__ x, const float* __restrict__ fn, const float* __restrict__ scale,
                                                        const float* __restrict__ base, int flat, float rms_eps, float eps, float magnitude, int stride,
                                                        float* __restrict__ coef) {
    __shared__ float red[kWarps * (M + 1)];
    const size_t r = blockIdx.x;
    float v[M + 1];
    project<M>(x + r * static_cast<size_t>(flat), fn, flat, threadIdx.x, v);
    if ((threadIdx.x & 31) == 0)
#pragma unroll
        for (int m = 0; m <= M; ++m) red[(threadIdx.x >> 5) * (M + 1) + m] = v[m];
    __syncthreads();
    if (threadIdx.x == 0) finish<M>(red, flat, rms_eps, eps, magnitude, scale, base, coef + r * static_cast<size_t>(stride));
}
// A few rows: a block a warp of the kernel above (x) and row (y), so that a row's reads come from eight multiprocessors; then a thread a row.
template <int M>
__global__ void __launch_bounds__(32) few_mixes_kernel(const float* __restrict__ x, const float* __restrict__ fn, int flat, float* __restrict__ work) {
    float v[M + 1];
    project<M>(x + static_cast<size_t>(blockIdx.y) * flat, fn, flat, blockIdx.x * 32 + threadIdx.x, v);
    if (threadIdx.x != 0) return;
    float* red = work + (static_cast<size_t>(blockIdx.y) * kWarps + blockIdx.x) * (M + 1);
#pragma unroll
    for (int m = 0; m <= M; ++m) red[m] = v[m];
}
template <int M>
__global__ void __launch_bounds__(32) few_coefficients_kernel(const float* __restrict__ work, const float* __restrict__ scale, const float* __restrict__ base, int flat,
                                                              float rms_eps, float eps, float magnitude, int stride, float* __restrict__ coef, int rows) {
    const int r = threadIdx.x;
    if (r < rows) finish<M>(work + static_cast<size_t>(r) * kWarps * (M + 1), flat, rms_eps, eps, magnitude, scale, base, coef + static_cast<size_t>(r) * stride);
}

__global__ void collapse_kernel(const float* __restrict__ x, const float* __restrict__ coef, int stride, int n, float* __restrict__ out) {
    const size_t r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* pre = coef + r * static_cast<size_t>(stride);
    const float* xr = x + r * kStreams * static_cast<size_t>(n);
    float acc = xr[i] * pre[0];
#pragma unroll
    for (int s = 1; s < kStreams; ++s) acc = fmaf(xr[static_cast<size_t>(s) * n + i], pre[s], acc);
    out[r * n + i] = acc;
}

__global__ void expand_kernel(const float* __restrict__ f, const float* x, const float* __restrict__ coef, int n, float* out) {
    const size_t r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* c = coef + r * kCoef;
    const float* xr = x + r * kStreams * static_cast<size_t>(n);
    float old[kStreams], now[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) old[s] = xr[static_cast<size_t>(s) * n + i];
    const float fv = f[r * n + i];
#pragma unroll
    for (int d = 0; d < kStreams; ++d) {
        float v = fv * c[4 + d];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) v = fmaf(old[s], c[8 + s * 4 + d], v);
        now[d] = v;
    }
#pragma unroll
    for (int d = 0; d < kStreams; ++d) out[r * kStreams * static_cast<size_t>(n) + static_cast<size_t>(d) * n + i] = now[d];
}

__global__ void spread_kernel(const float* __restrict__ row, int n, float* __restrict__ x) {
    const size_t r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = row[r * n + i];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) x[r * kStreams * static_cast<size_t>(n) + static_cast<size_t>(s) * n + i] = v;
}

constexpr int kThreads = 128;
static_assert(kFewRows <= 32 && kFewFloats == kFewRows * kWarps * 9);
constexpr int kMostRows = 65535;   // a launch's blocks in y

template <class Launch>
void by_rows(int rows, Launch&& launch) {
    for (int at = 0; at < rows; at += kMostRows) launch(at, rows - at < kMostRows ? rows - at : kMostRows);
}

}  // namespace

void mixes(const Shape& s, const float* x, const float* fn, const float* scale, const float* base, int rows, float* coef, void* stream, float* few) {
    if (rows <= 0) return;
    const bool plain = s.sinkhorn == 0;
    if (s.n < 4 || s.n % 4 != 0 || s.sinkhorn < 0 || (plain ? s.mixes != 8 && s.mixes != 4 : s.mixes != kCoef))
        throw std::invalid_argument("hyper: a width that is a multiple of 4, and 24 mixes with Sinkhorn or 8 or 4 without");
    const auto st = static_cast<cudaStream_t>(stream);
    const int flat = kStreams * s.n, stride = coef_stride(s);
    if (!plain) sinkhorn_mixes_kernel<<<rows, kLanes, 0, st>>>(x, fn, scale, base, flat, s.mixes, s.rms_eps, s.eps, s.sinkhorn, s.magnitude, stride, coef);
    else {
        const auto launch = [&](auto form) {
            constexpr int M = decltype(form)::value;
            if (few != nullptr && rows <= kFewRows) {
                few_mixes_kernel<M><<<dim3(kWarps, rows), 32, 0, st>>>(x, fn, flat, few);
                few_coefficients_kernel<M><<<1, 32, 0, st>>>(few, scale, base, flat, s.rms_eps, s.eps, s.magnitude, stride, coef, rows);
            } else {
                mixes_kernel<M><<<rows, kLanes, 0, st>>>(x, fn, scale, base, flat, s.rms_eps, s.eps, s.magnitude, stride, coef);
            }
        };
        if (s.mixes == 8) launch(std::integral_constant<int, 8>{});
        else launch(std::integral_constant<int, 4>{});
    }
    check("hyper::mixes");
}

void collapse(const float* x, const float* coef, int stride, int rows, int n, float* out, void* stream) {
    by_rows(rows, [&](int at, int count) {
        collapse_kernel<<<dim3((n + kThreads - 1) / kThreads, count), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            x + static_cast<size_t>(at) * kStreams * n, coef + static_cast<size_t>(at) * stride, stride, n, out + static_cast<size_t>(at) * n);
        check("hyper::collapse");
    });
}

void expand(const float* f, const float* x, const float* coef, int rows, int n, float* x_out, void* stream) {
    by_rows(rows, [&](int at, int count) {
        const size_t first = static_cast<size_t>(at) * kStreams * n;
        expand_kernel<<<dim3((n + kThreads - 1) / kThreads, count), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(f + static_cast<size_t>(at) * n, x + first,
                                                                                                                    coef + static_cast<size_t>(at) * kCoef, n, x_out + first);
        check("hyper::expand");
    });
}

void spread(const float* row, int rows, int n, float* x, void* stream) {
    by_rows(rows, [&](int at, int count) {
        spread_kernel<<<dim3((n + kThreads - 1) / kThreads, count), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(row + static_cast<size_t>(at) * n, n,
                                                                                                                    x + static_cast<size_t>(at) * kStreams * n);
        check("hyper::spread");
    });
}

}  // namespace basalt::oldgpu::hyper
