// src/oldgpu/dense_rows.cuh - the kernel behind dense_rows.hpp, for one weight type.
//
// Eight threads own a weight row, four lanes each. A thread takes `Share` weight rows against `V` activation rows: weights are
// decoded once for the V, activations read once for the Share.
#pragma once

#include "models/qwen4exp/backend_ext_row.cuh"
#include "oldgpu/dense.hpp"
#include "oldgpu/dense_rows.hpp"

#include <type_traits>

namespace basalt::oldgpu::rows {

namespace row = models::qwen4exp::backend_ext::cuda::row;
using backend::QuantFormat;

constexpr int kThreads = 128;
constexpr int kSpan = 256;   ///< elements read ahead
constexpr int kGroups = kSpan / 32;

/// The same view of a type through the scalar decoder.
template <QuantFormat F>
struct PlainSpan {
    static constexpr int kElems = backend::lowbit::block_elems(F), kBlockBytes = backend::lowbit::block_bytes(F);
    static constexpr int kBytes = kSpan / kElems * kBlockBytes;
    const uint8_t* p;
    int first;
    ROW_FN void read(const uint8_t* at, int t) { p = at, first = 4 * t; }
    ROW_FN void at(int g, float (&v)[4]) const {
        const int k = 32 * g + first;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = backend::lowbit::decode_elem(F, p + k / kElems * kBlockBytes, k % kElems + i);
    }
};
template <class T, class = void>
struct Defined : std::false_type {};
template <class T>
struct Defined<T, std::void_t<decltype(sizeof(T))>> : std::true_type {};
template <QuantFormat F>
using SpanOf = std::conditional_t<Defined<row::Span<F, kGroups>>::value, row::Span<F, kGroups>, PlainSpan<F>>;

template <QuantFormat F, int V, int Share>
__global__ void rows_kernel(const uint8_t* __restrict__ w, int64_t row_bytes, int cols, int n_out, const float* __restrict__ x,
                            float* __restrict__ out, int64_t ld_out) {
    using S = SpanOf<F>;
    const int t = threadIdx.x & 7;
    const int first = (static_cast<int>(blockIdx.x) * (kThreads / 8) + static_cast<int>(threadIdx.x >> 3)) * Share;
    const float* xv[V];
#pragma unroll
    for (int v = 0; v < V; ++v) xv[v] = x + (static_cast<int64_t>(blockIdx.y) * V + v) * cols;
    const uint8_t* p[Share];
    float a[Share][V][4];
    S s[Share];
#pragma unroll
    for (int m = 0; m < Share; ++m) {
        p[m] = w + min(first + m, n_out - 1) * row_bytes;
        s[m].read(p[m], t);
#pragma unroll
        for (int v = 0; v < V; ++v) a[m][v][0] = a[m][v][1] = a[m][v][2] = a[m][v][3] = 0.0f;
    }
    for (int at = 0; at < cols; at += kSpan) {
        float4 xk[V][kGroups];
#pragma unroll
        for (int v = 0; v < V; ++v)
#pragma unroll
            for (int g = 0; g < kGroups; ++g) xk[v][g] = reinterpret_cast<const float4*>(xv[v] + at)[8 * g + t];
        const bool more = at + kSpan < cols;
#pragma unroll
        for (int m = 0; m < Share; ++m) {
            const S now = s[m];
            p[m] += S::kBytes;
            if (more) s[m].read(p[m], t);   // the next span's reads are under way while this one is added
#pragma unroll
            for (int g = 0; g < kGroups; ++g) {
                float c[4];
                now.at(g, c);
#pragma unroll
                for (int v = 0; v < V; ++v) {
                    a[m][v][0] = fmaf(c[0], xk[v][g].x, a[m][v][0]);
                    a[m][v][1] = fmaf(c[1], xk[v][g].y, a[m][v][1]);
                    a[m][v][2] = fmaf(c[2], xk[v][g].z, a[m][v][2]);
                    a[m][v][3] = fmaf(c[3], xk[v][g].w, a[m][v][3]);
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < Share; ++m)
#pragma unroll
        for (int v = 0; v < V; ++v) {
            float (&l)[4] = a[m][v];
#pragma unroll
            for (int off = 4; off > 0; off >>= 1)
#pragma unroll
                for (int i = 0; i < 4; ++i) l[i] += __shfl_down_sync(0xFFFFFFFFu, l[i], off);
            const float sum = (l[0] + l[2]) + (l[1] + l[3]);
            if (t == 0 && first + m < n_out) out[(static_cast<int64_t>(blockIdx.y) * V + v) * ld_out + first + m] = sum;
        }
}

template <QuantFormat F, int V, int Share>
void launch(cudaStream_t s, const Matrix& m, const float* x, float* out, int64_t ld_out, int groups) {
    constexpr int kRows = kThreads / 8 * Share;
    rows_kernel<F, V, Share><<<dim3(static_cast<unsigned>((m.n_out + kRows - 1) / kRows), static_cast<unsigned>(groups)), kThreads, 0, s>>>(
        m.w, static_cast<int64_t>(rows_bytes(m.type, m.n_in)), m.n_in, m.n_out, x, out, ld_out);
}

/// `One`, `Few`: the weight rows a thread takes against one activation row, and against two to four.
template <QuantFormat F, int One, int Few>
bool launch_rows(cudaStream_t s, const Matrix& m, const float* x, float* out, int64_t ld_out, int rows) {
    int r = 0;
    const auto from = [&](int n) { r += n; };
    const auto in = [&] { return x + static_cast<int64_t>(r) * m.n_in; };
    const auto to = [&] { return out + static_cast<int64_t>(r) * ld_out; };
    if (rows >= 4) launch<F, 4, Few>(s, m, in(), to(), ld_out, rows / 4), from(rows / 4 * 4);
    if (rows - r == 3) launch<F, 3, Few>(s, m, in(), to(), ld_out, 1), from(3);
    if (rows - r == 2) launch<F, 2, Few>(s, m, in(), to(), ld_out, 1), from(2);
    if (rows - r == 1) launch<F, 1, One>(s, m, in(), to(), ld_out, 1), from(1);
    return true;
}

}  // namespace basalt::oldgpu::rows
