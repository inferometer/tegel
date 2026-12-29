// src/oldgpu/row_block.cuh - dot products of packed rows that a warp reads through shared memory, with activations.
//
// The memory answers whole consecutive lines fastest and a cache looks up about one line a clock, so a warp copies one
// block of each of its rows with wide loads while the blocks before are summed, and the threads read their few bytes of it
// from shared memory, as they do a type's table.  A thread holds eight lanes for each of its M rows; four threads are a
// row.  The lanes and their sums are those of backend/common/expert_math.hpp.
#pragma once

#include "oldgpu/row_product.hpp"
#include "oldgpu/row_spans_k.cuh"

namespace basalt::oldgpu::row {

constexpr int kBlockGroups = 8;   ///< of four threads, in a warp

/// prmt with all four bits of a selector's nibbles: the highest spreads the selected byte's top bit, which __byte_perm drops.
ROW_FN uint32_t permuted(uint32_t low, uint32_t high, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(low), "r"(high), "r"(sel));
    return r;
}
/// Bit i of a byte (what lies above is ignored) at bit 4 i + Bit, for Bit 2 or 3.
template <int Bit>
ROW_FN uint32_t spread(uint32_t s) {
    s = (s * 0x1001u) & 0x000F000Fu, s = (s * 0x41u) & 0x03030303u;
    return (s * (9u << Bit)) & (0x11111111u << Bit);
}
/// v[i] = s * (byte i of the two words - 64), under a set top bit.  Bytes are 1 to 127 and s times 192 is exact.
ROW_FN void scaled_bytes(uint32_t lo, uint32_t hi, float s, float (&v)[8]) {
    const float a = 128.0f * s, b = -192.0f * s;
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = fmaf(a, unit(lo, i), b), v[4 + i] = fmaf(a, unit(hi, i), b);
}
/// d * (2 f + 1) for the four bits of f at bit 19.
ROW_FN float odd_multiple(float d, uint32_t f19) { return d * fmaf(32.0f, __uint_as_float((f19 & 0x00780000u) | 0x3F800000u), -31.0f); }

/// How a type's rows are read.  256 values take kBytes, values 32 g + first(l) + (0 to 3) and those kStep further are v of
/// thread l of four: at(b, d, table, g, l, v) with the 256 values' bytes at b, an even address in shared memory (with
/// kWords, b + 2 lies on a word's), d = unit_of(b), and the kEntries of the type's table, entry(i) for each.
/// kStep is 4, 8 or 16.  kAhead is the number of spans a row is read ahead: types that are decoded fast wait for the memory.
template <QuantFormat F>
struct Packed;
/// Of its table: 16 bits, or its Entry.
template <typename P>
struct EntryOf {
    using Is = uint16_t;
};
template <typename P>
    requires requires { typename P::Entry; }
struct EntryOf<P> {
    using Is = typename P::Entry;
};

/// How a warp copies a span of each of its 8 M rows to shared memory, kWide 16-byte words a row: here as they lie, with
/// wide consecutive loads.  A type whose blocks lie on odd addresses brings its own.
template <QuantFormat F, int M>
struct Copy {
    using Type = Packed<F>;
    static constexpr int kRows = kBlockGroups * M;
    static constexpr int kWide = (Type::kBytes + 14 + 15) / 16;   // a span at any even address
    static constexpr int kStride = kWide | 1;                     // so that eight neighbouring rows begin in eight banks
    static constexpr int kWords = kRows * kWide, kLoads = (kWords + 31) / 32;   // a warp's, a thread's
    using Room = uint4[kRows][kStride];
    struct Words {
        uint4 q[kLoads];
    };
    const uint8_t* from[kLoads];
    int word[kLoads];

    template <typename At>
    ROW_FN Copy(const At& at, int lane) {
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int j = min(lane + 32 * i, kWords - 1);
            from[i] = at(j / kWide), word[i] = j % kWide;
        }
    }
    /// The span `off` bytes into the rows, of which `here` are the rows'.
    ROW_FN void load(Words& w, int off, int here) const {
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const uintptr_t p = reinterpret_cast<uintptr_t>(from[i]) + off;
            w.q[i] = *reinterpret_cast<const uint4*>(min((p & ~uintptr_t{15}) + 16 * word[i], (p + here - 1) & ~uintptr_t{15}));
        }
    }
    ROW_FN void store(const Words& w, int off, int lane, Room& room) const {
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int j = lane + 32 * i;
            uint4 v = w.q[i];
            if constexpr (Type::kWords) {   // two bytes later where the block's words would lie across the memory's
                const uint32_t last = lane == 31 && i > 0 ? w.q[i > 0 ? i - 1 : 0].w : v.w, before = __shfl_sync(0xFFFFFFFFu, last, (lane + 31) & 31);
                if (((reinterpret_cast<uintptr_t>(from[i]) + off) & 2) == 0)
                    v = make_uint4(__funnelshift_lc(before, v.x, 16), __funnelshift_lc(v.x, v.y, 16), __funnelshift_lc(v.y, v.z, 16), __funnelshift_lc(v.z, v.w, 16));
            }
            if (j < kWords) room[j / kWide][word[i]] = v;
        }
    }
    /// Where the span lies in a row's words; `p` is its address.
    ROW_FN static int begin(uint32_t p) {
        const int at = static_cast<int>(p & 15u);
        return Type::kWords && (at & 2) == 0 ? at + 2 : at;
    }
};

/// The shared memory of a block of T threads that sum M rows each; fill() before a __syncthreads().
template <QuantFormat F, int M, int T>
struct BlockRoom {
    typename EntryOf<Packed<F>>::Is table[Packed<F>::kEntries];
    alignas(16) typename Copy<F, M>::Room rows[T / 32];
    ROW_FN void fill() {
        for (int i = threadIdx.x; i < Packed<F>::kEntries; i += T) table[i] = Packed<F>::entry(i);
    }
};

/// sum[m][k] = row g + 8 m of the warp times x[k], on every thread of the warp's group g of four.  `at(i)` is where the
/// warp's row i lies, for i to 8 M - 1; n_in is a multiple of the type's block.
template <QuantFormat F, int M, int V, int T, typename At>
ROW_FN void block_tile(BlockRoom<F, M, T>& room, const At& at, const float* const (&x)[V], int n_in, float (&sum)[M][V]) {
    using Type = Packed<F>;
    constexpr int kBlock = kBlockElems<F>;   // a row of smaller blocks than 256 values may end within a span
    const int bytes = kBlock < kSpan ? n_in / kBlock * (Type::kBytes / (kSpan / kBlock)) : 0;
    const int lane = threadIdx.x & 31, l = lane & 3;
    typename Copy<F, M>::Room& mine = room.rows[threadIdx.x >> 5];
    const Copy<F, M> copy(at, lane);
    const auto load = [&](typename Copy<F, M>::Words& w, int off) { copy.load(w, off, kBlock < kSpan ? min(static_cast<int>(Type::kBytes), bytes - off) : Type::kBytes); };

    float a[M][V][8] = {};
    uint32_t start[M];   // of the thread's rows, the address's low bits
#pragma unroll
    for (int m = 0; m < M; ++m) start[m] = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(at(kBlockGroups * m + (lane >> 2))));
    // the words of the next spans, which are on their way or wait to be stored
    constexpr int kAhead = Type::kAhead;
    typename Copy<F, M>::Words next[kAhead];
#pragma unroll
    for (int n = 0; n < kAhead; ++n)
        if (n * kSpan < n_in) load(next[n], n * Type::kBytes);
    // All warps want the same activations at the same time, so without reading them ahead each new span of them is a wait
    // for the memory.  A warp reads a value of every 32 bytes two spans early; `seen` keeps the compiler from dropping it.
    uint32_t early[V], seen = 0;
    const auto touch = [&](int k, int from) { return from < n_in ? __float_as_uint(x[k][min(from + 8 * lane, n_in - 1)]) : 0u; };
#pragma unroll
    for (int k = 0; k < V; ++k) early[k] = touch(k, kSpan);
    const auto sum_span = [&](typename Copy<F, M>::Words& w, int s, int off) {
        copy.store(w, off, lane, mine);
        __syncwarp();
        if (s + kAhead * kSpan < n_in) load(w, off + kAhead * Type::kBytes);
#pragma unroll
        for (int k = 0; k < V; ++k) seen ^= early[k], early[k] = touch(k, s + 2 * kSpan);
        const uint8_t* b[M];
        float d[M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            b[m] = reinterpret_cast<const uint8_t*>(mine[kBlockGroups * m + (lane >> 2)]) + Copy<F, M>::begin(start[m] + off);
            d[m] = Type::unit_of(b[m]);
        }
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            if (kBlock < kSpan && 32 * g % kBlock == 0 && s + 32 * g >= n_in) break;
            float4 x0[V], x1[V];
#pragma unroll
            for (int k = 0; k < V; ++k) {
                const float* xs = x[k] + s + 32 * g + Type::first(l);
                x0[k] = *reinterpret_cast<const float4*>(xs), x1[k] = *reinterpret_cast<const float4*>(xs + Type::kStep);
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float v[8];
                Type::at(b[m], d[m], room.table, g, l, v);
#pragma unroll
                for (int k = 0; k < V; ++k) {
                    float (&c)[8] = a[m][k];
                    c[0] = fmaf(v[0], x0[k].x, c[0]), c[1] = fmaf(v[1], x0[k].y, c[1]), c[2] = fmaf(v[2], x0[k].z, c[2]), c[3] = fmaf(v[3], x0[k].w, c[3]);
                    c[4] = fmaf(v[4], x1[k].x, c[4]), c[5] = fmaf(v[5], x1[k].y, c[5]), c[6] = fmaf(v[6], x1[k].z, c[6]), c[7] = fmaf(v[7], x1[k].w, c[7]);
                }
            }
        }
        __syncwarp();   // the blocks are read before the next are stored
    };
    for (int s = 0, off = 0; s < n_in;)
#pragma unroll
        for (int n = 0; n < kAhead && s < n_in; ++n, s += kSpan, off += Type::kBytes) sum_span(next[n], s, off);
    reinterpret_cast<volatile uint32_t*>(&mine)[lane] = seen;
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int k = 0; k < V; ++k) {
            float (&c)[8] = a[m][k];
            const auto between = [&](int bit, int n) {   // two threads
#pragma unroll
                for (int i = 0; i < n; ++i) c[i] += __shfl_xor_sync(0xFFFFFFFFu, c[i], bit);
            };
            // the lanes at distance 16, 8 and 4: one of them lies within the thread
            if constexpr (Type::kStep < 16) between(2, 8);
            if constexpr (Type::kStep < 8) between(1, 8);
#pragma unroll
            for (int i = 0; i < 4; ++i) c[i] += c[4 + i];
            if constexpr (Type::kStep == 16) between(2, 4);
            if constexpr (Type::kStep > 4) between(1, 4);
            c[0] += c[2], c[1] += c[3], c[0] += c[1];
            sum[m][k] = c[0];
        }
}

/// Block (b, r) of T threads: T / 4 * M weight rows with the activation rows V r to V r + V - 1; out is `by` times the sums
/// for a type of row_product_scales.
template <QuantFormat F, int M, int V, int T>
__global__ void __launch_bounds__(T) block_kernel(const uint8_t* __restrict__ w, int64_t row_bytes, int n_out, int n_in,
                                                 const float* __restrict__ x, float* __restrict__ out, int64_t ld_out, float by) {
    __shared__ BlockRoom<F, M, T> room;
    room.fill();
    __syncthreads();
    const int first = (blockIdx.x * (T / 32) + (threadIdx.x >> 5)) * kBlockGroups * M, g = (threadIdx.x & 31) >> 2;
    if (first >= n_out) return;
    const float* xk[V];
#pragma unroll
    for (int k = 0; k < V; ++k) xk[k] = x + (static_cast<int64_t>(blockIdx.y) * V + k) * n_in;
    float sum[M][V];
    block_tile<F, M, V, T>(room, [=](int i) { return w + min(first + i, n_out - 1) * row_bytes; }, xk, n_in, sum);
    if (threadIdx.x % 4 != 0) return;
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int k = 0; k < V; ++k) {
            const int o = first + kBlockGroups * m + g;
            if (o < n_out) out[(static_cast<int64_t>(blockIdx.y) * V + k) * ld_out + o] = kRowScaled<F> ? sum[m][k] * by : sum[m][k];
        }
}

}  // namespace basalt::oldgpu::row
