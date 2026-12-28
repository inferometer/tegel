// src/oldgpu/row_tile.cuh - dot products with the spans of row_dot.cuh: `dot` of one weight row on eight threads, and
// `dot_tile` of several, so that one read of the activations serves them all.  Both give the same bits.
#pragma once

#include "oldgpu/row_dot.cuh"

#include <type_traits>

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

/// Groups `from` to from + H - 1 of the span's activations that thread t holds, four each.
template <int H, int V>
ROW_FN void load_x(const float* const (&x)[V], int at, int from, int t, float4 (&xk)[V][H]) {
#pragma unroll
    for (int k = 0; k < V; ++k)
#pragma unroll
        for (int g = 0; g < H; ++g) xk[k][g] = reinterpret_cast<const float4*>(x[k] + at)[8 * (from + g) + t];
}
/// a[m][k] += groups `from` to from + H - 1 of weight row m times xk[k], in lane order.
template <int H, typename S, int M, int V>
ROW_FN void add_groups(const S (&s)[M], const float4 (&xk)[V][H], int from, float (&a)[M][V][4]) {
#pragma unroll
    for (int g = 0; g < H; ++g)
#pragma unroll
        for (int m = 0; m < M; ++m) add(s[m], from + g, xk, g, a[m]);
}

/// The loads of a span, and what its `read` does after them.
template <typename S>
ROW_FN void load_span(S& s, const uint8_t* p, int t) {
    if constexpr (requires { s.load(p, t); }) s.load(p, t);
    else s.read(p, t);
}
template <typename S>
ROW_FN void share_span(S& s, int t) {
    if constexpr (requires { s.share(t); }) s.share(t);
}

/// sum[m][k] = w[m] . x[k], on thread 0 of each group of eight; cols as dot()'s.
template <QuantFormat F, int M, int V, bool Round = false>
ROW_FN void dot_tile(const uint8_t* const (&w)[M], const float* const (&x)[V], int cols, float (&sum)[M][V]) {
    const int t = threadIdx.x & (kRowThreads - 1), spans = cols / kSpan;
    float a[M][V][4];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int k = 0; k < V; ++k)
#pragma unroll
            for (int i = 0; i < 4; ++i) a[m][k][i] = 0.0f;
    using S = Span<F, kSpan / 32, Round>;
    // The loads for a turn are issued at the end of the one before.  In its own turn the compiler puts each load just before
    // its use, to save registers, and the thread waits for every load in turn instead of once for all.
    constexpr int kGroups = kSpan / 32, kHeld = V <= 2 ? kGroups : V <= 4 ? kGroups / 2 : kGroups / 4;
    S s[M];
    float4 xk[V][kHeld];
    const auto load = [&](int span) {
#pragma unroll
        for (int m = 0; m < M; ++m) load_span(s[m], w[m] + static_cast<int64_t>(span) * S::kBytes, t);
        load_x<kHeld>(x, span * kSpan, 0, t, xk);
    };
    const auto add_span = [&](int span) {
#pragma unroll
        for (int m = 0; m < M; ++m) share_span(s[m], t);
        add_groups<kHeld>(s, xk, 0, a);
#pragma unroll
        for (int g = kHeld; g < kGroups; g += kHeld) {
            load_x<kHeld>(x, span * kSpan, g, t, xk);
            add_groups<kHeld>(s, xk, g, a);
        }
    };
    if (spans > 0) {
        load(0);
        for (int span = 0; span + 1 < spans; ++span) add_span(span), load(span + 1);
        add_span(spans - 1);
    }
    if constexpr (kBlockElems<F> < kSpan) {
        constexpr int G = kBlockElems<F> <= 32 ? 1 : kBlockElems<F> / 32;
        using T = Span<F, G, Round>;
        int64_t p = static_cast<int64_t>(spans) * S::kBytes;
        for (int at = spans * kSpan; at < cols; at += 32 * G, p += T::kBytes) {
            T one[M];
            float4 xg[V][G];
#pragma unroll
            for (int m = 0; m < M; ++m) one[m].read(w[m] + p, t);
            load_x<G>(x, at, 0, t, xg);
            add_groups<G>(one, xg, 0, a);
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
            sum[m][k] = l[0] + l[1];
        }
}

/// dot() that reads the activations of a span when it sums it.
template <QuantFormat F, bool Ahead, bool Round, int V>
ROW_FN void dot_spans(const uint8_t* w, const float* const (&x)[V], int cols, float (&sum)[V]) {
    const int t = threadIdx.x & (kRowThreads - 1);
    float a[V][4] = {};
    int at = 0;
    using S = Span<F, 8, Round>;
    if constexpr (Ahead) {
        if (cols >= kSpan) {
            S s, next;
            s.read(w, t);
            for (w += S::kBytes; cols - at >= 2 * kSpan; at += kSpan, w += S::kBytes) {
                next.read(w, t);
                accumulate<S, 8>(s, x, at, t, a);
                s = next;
            }
            accumulate<S, 8>(s, x, at, t, a);
            at += kSpan;
        }
    } else {
        for (; cols - at >= kSpan; at += kSpan, w += S::kBytes) {
            S s;
            s.read(w, t);
            accumulate<S, 8>(s, x, at, t, a);
        }
    }
    if constexpr (kBlockElems<F> < kSpan) {
        constexpr int G = kBlockElems<F> <= 32 ? 1 : kBlockElems<F> / 32;
        using T = Span<F, G, Round>;
        for (; at < cols; at += 32 * G, w += T::kBytes) {
            T s;
            s.read(w, t);
            accumulate<T, G>(s, x, at, t, a);
        }
    }
#pragma unroll
    for (int k = 0; k < V; ++k) {
#pragma unroll
        for (int off = 4; off > 0; off >>= 1)
#pragma unroll
            for (int i = 0; i < 4; ++i) a[k][i] += __shfl_down_sync(0xFFFFFFFFu, a[k][i], off);
        a[k][0] += a[k][2], a[k][1] += a[k][3];
        sum[k] = a[k][0] + a[k][1];
    }
}

/// Whether dot() reads the activations ahead too.  Not for the grid types, whose lookups wait for the codes anyway, nor before
/// sm_70 for one activation row where the weights take most of the reads or of the decoding.
template <QuantFormat F, int V>
constexpr bool kAsTile = !std::is_base_of_v<SpanGrid, Span<F, kSpan / 32>> &&
                         !(kBeforeSm70 && V == 1 && (kBlockElems<F> == 1 || F == QuantFormat::IQ4_XS || F == QuantFormat::Q5_K ||
                                                     F == QuantFormat::Q6_K));

/// sum[k] = w . x[k] over `cols` elements, a multiple of 32 and of the format's block, on thread 0 of each group of eight.
/// The weights are read and decoded once.  `Ahead`: a span loads while the span before it is summed, which long rows gain
/// from.  Every thread of the warp calls it; the groups may differ in w and x.
template <QuantFormat F, bool Ahead, bool Round = false, int V>
ROW_FN void dot(const uint8_t* w, const float* const (&x)[V], int cols, float (&sum)[V]) {
    if constexpr (Ahead && kAsTile<F, V>) {
        const uint8_t* const one[1] = {w};
        dot_tile<F, 1, V, Round>(one, x, cols, reinterpret_cast<float (&)[1][V]>(sum));
    } else {
        dot_spans<F, Ahead, Round>(w, x, cols, sum);
    }
}

}  // namespace basalt::oldgpu::row
