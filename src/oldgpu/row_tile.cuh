// src/oldgpu/row_tile.cuh - row_dot.cuh's dot products for several weight rows on the same eight threads, so that one
// read of the activations serves them all.  The bits are dot()'s.
#pragma once

#include "oldgpu/row_dot.cuh"

namespace basalt::oldgpu::row {

/// a[k] += group g of the span times xk[k][h], in lane order.
template <typename S, int V, int H>
ROW_FN void add(const S& s, int g, const float4 (&xk)[V][H], int h, float (&a)[V][4]) {
    float v[4];
    s.at(g, v);
#pragma unroll
    for (int k = 0; k < V; ++k) {
        a[k][0] = fmaf(v[0], xk[k][h].x, a[k][0]);
        a[k][1] = fmaf(v[1], xk[k][h].y, a[k][1]);
        a[k][2] = fmaf(v[2], xk[k][h].z, a[k][2]);
        a[k][3] = fmaf(v[3], xk[k][h].w, a[k][3]);
    }
}

/// The groups of activations held at once: fewer with more activation rows, for the registers.
template <int V> constexpr int kHeld = V == 1 ? 8 : V == 2 ? 2 : 1;

/// a[m][k] += the span's elements of weight row m times x[k], in lane order.
template <typename S, int G, int M, int V>
ROW_FN void accumulate_tile(const S (&s)[M], const float* const (&x)[V], int at, int t, float (&a)[M][V][4]) {
    constexpr int kStep = kHeld<V> < G ? kHeld<V> : G;
#pragma unroll
    for (int from = 0; from < G; from += kStep) {
        float4 xk[V][kStep];
#pragma unroll
        for (int k = 0; k < V; ++k)
#pragma unroll
            for (int g = 0; g < kStep; ++g) xk[k][g] = reinterpret_cast<const float4*>(x[k] + at)[8 * (from + g) + t];
#pragma unroll
        for (int g = 0; g < kStep; ++g)
#pragma unroll
            for (int m = 0; m < M; ++m) add(s[m], from + g, xk, g, a[m]);
    }
}

/// a += the spans of G groups from value `at` to `to`, whose bytes begin at p in each weight row; returns the bytes read.
template <QuantFormat F, int G, int M, int V>
ROW_FN int64_t sum_spans(const uint8_t* const (&w)[M], int64_t p, const float* const (&x)[V], int at, int to, int t, float (&a)[M][V][4]) {
    using S = Span<F, G>;
    const int64_t from = p;
    for (; at < to; at += 32 * G, p += S::kBytes) {
        S s[M];
#pragma unroll
        for (int m = 0; m < M; ++m) s[m].read(w[m] + p, t);
        accumulate_tile<S, G>(s, x, at, t, a);
    }
    return p - from;
}

/// sum[m][k] = w[m] . x[k], on thread 0 of each group of eight; cols as dot()'s.
template <QuantFormat F, int M, int V>
ROW_FN void dot_tile(const uint8_t* const (&w)[M], const float* const (&x)[V], int cols, float (&sum)[M][V]) {
    const int t = threadIdx.x & (kRowThreads - 1), whole = cols - cols % kSpan;
    float a[M][V][4];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int k = 0; k < V; ++k)
#pragma unroll
            for (int i = 0; i < 4; ++i) a[m][k][i] = 0.0f;
    const int64_t p = sum_spans<F, kSpan / 32>(w, 0, x, 0, whole, t, a);
    if constexpr (kBlockElems<F> < kSpan) sum_spans<F, (kBlockElems<F> <= 32 ? 1 : kBlockElems<F> / 32)>(w, p, x, whole, cols, t, a);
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
            sum[m][k] = l[0] + l[1];
        }
}

}  // namespace basalt::oldgpu::row
