// src/oldgpu/row_window.cuh - row_product.cuh's products for a window of 5 to 16 activation rows, which would decode the
// weights once for every four of them.  A block stages the window's current 256 columns in shared memory, where all its
// weight rows read them.  The bits are dot()'s.
#pragma once

#include "oldgpu/row_product.hpp"
#include "oldgpu/row_tile.cuh"

namespace basalt::oldgpu::row {

/// Block (b, r) of T threads: T / 8 * M weight rows with the activation rows V r to V r + V - 1, those past `rows` left out;
/// out is `by` times the sums for a type of row_product_scales.
template <QuantFormat F, int M, int V, int T>
__global__ void window_kernel(const uint8_t* __restrict__ w, int64_t row_bytes, int n_out, int n_in, const float* __restrict__ x,
                              float* __restrict__ out, int64_t ld_out, int rows, float by) {
    constexpr int kFours = kSpan / 4, kMine = V * kFours / T;
    __shared__ float4 held[2][V][kFours];
    const int t = threadIdx.x % kRowThreads, o = (blockIdx.x * (T / kRowThreads) + threadIdx.x / kRowThreads) * M, first = blockIdx.y * V;
    using S = Span<F, 8>;
    const uint8_t* wm[M];
#pragma unroll
    for (int m = 0; m < M; ++m) wm[m] = w + min(o + m, n_out - 1) * row_bytes;
    float a[M][V][4];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int k = 0; k < V; ++k)
#pragma unroll
            for (int i = 0; i < 4; ++i) a[m][k][i] = 0.0f;
    S s[M];
    float4 next[kMine];
    const auto read = [&](int span) {
#pragma unroll
        for (int i = 0; i < kMine; ++i) {
            const int at = i * T + threadIdx.x;
            next[i] = reinterpret_cast<const float4*>(x + static_cast<int64_t>(min(first + at / kFours, rows - 1)) * n_in + span * kSpan)[at % kFours];
        }
    };
    const int spans = n_in / kSpan;
    read(0);
    for (int span = 0; span < spans; ++span) {
        float4 (&now)[V][kFours] = held[span & 1];
#pragma unroll
        for (int i = 0; i < kMine; ++i) now[(i * T + threadIdx.x) / kFours][(i * T + threadIdx.x) % kFours] = next[i];
#pragma unroll
        for (int m = 0; m < M; ++m) s[m].read(wm[m] + static_cast<int64_t>(span) * S::kBytes, t);
        if (span + 1 < spans) read(span + 1);
        __syncthreads();
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            float v[M][4];
#pragma unroll
            for (int m = 0; m < M; ++m) s[m].at(g, v[m]);
#pragma unroll
            for (int k = 0; k < V; ++k) {
                const float4 xk = now[k][8 * g + t];
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    a[m][k][0] = fmaf(v[m][0], xk.x, a[m][k][0]);
                    a[m][k][1] = fmaf(v[m][1], xk.y, a[m][k][1]);
                    a[m][k][2] = fmaf(v[m][2], xk.z, a[m][k][2]);
                    a[m][k][3] = fmaf(v[m][3], xk.w, a[m][k][3]);
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int k = 0; k < V; ++k) {
            float (&l)[4] = a[m][k];
#pragma unroll
            for (int off = 4; off > 0; off >>= 1)
#pragma unroll
                for (int i = 0; i < 4; ++i) l[i] += __shfl_down_sync(0xFFFFFFFFu, l[i], off);
            l[0] += l[2], l[1] += l[3];
            if (t == 0 && o + m < n_out && first + k < rows) out[(first + k) * ld_out + o + m] = kRowScaled<F> ? (l[0] + l[1]) * by : l[0] + l[1];
        }
}

/// The groups of V rows, the last one short; returns the first row not taken: fewer than `Least` are cheaper by fours.
template <QuantFormat F, int M, int V, int T, int Least = 5>
int launch_window(const RowCall& c) {
    const int groups = c.rows / V + (c.rows % V >= Least ? 1 : 0);
    if (groups == 0 || c.n_in % kSpan != 0) return 0;
    constexpr int kRows = T / kRowThreads * M;
    window_kernel<F, M, V, T><<<dim3(static_cast<unsigned>((c.n_out + kRows - 1) / kRows), static_cast<unsigned>(groups)), T, 0, c.stream>>>(
        c.w, c.row_bytes, c.n_out, c.n_in, c.x, c.out, c.ld_out, c.rows, c.by);
    return min(groups * V, c.rows);
}

}  // namespace basalt::oldgpu::row
