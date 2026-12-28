// src/models/qwen4exp/backend_ext_hc_read.cuh - what the kernels that take a hyper-connection read in one launch share: how their
// blocks wait for each other, and how they hold a share of the weights in registers before the values to go with them are there.
#pragma once

#include "basalt/backend/device.hpp"
#include "basalt/models/qwen4exp/backend_ext.hpp"
#include "models/qwen4exp/backend_ext_math.cuh"
#include "oldgpu/row_dot.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace basalt::models::qwen4exp::backend_ext::cuda {
namespace row = basalt::oldgpu::row;
namespace hc_read {

using backend::QuantFormat;

constexpr int kThreads = 256, kWarps = 8, kStreams = 4;
constexpr int kPerSm = 2;   ///< blocks on an SM
constexpr int kAhead = 8;   ///< groups of 32 elements of a down row read at once

__device__ __forceinline__ void signal(unsigned* count) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(count, 1u);
}
__device__ __forceinline__ void wait_for(const unsigned* count, unsigned n) {
    if (threadIdx.x == 0) {
        while (*static_cast<const volatile unsigned*>(count) != n) {}
        __threadfence();
    }
    __syncthreads();
}

/// The next part of the work, for lane 0, unless they go by number.  A block asks for it while it is at the one before.
template <bool ByNumber>
__device__ __forceinline__ unsigned take(RowHcReadCounts* counts) {
    return !ByNumber && threadIdx.x == 0 ? atomicAdd(&counts->taken, 1u) : 0u;
}

/// Keeps the work on v where it is written: the compiler would move it to its use, behind the wait it is meant to fill.
__device__ __forceinline__ uint32_t pinned(uint32_t v) {
    asm volatile("mov.b32 %0, %0;" : "+r"(v));
    return v;
}
__device__ __forceinline__ float pinned(float v) { return __uint_as_float(pinned(__float_as_uint(v))); }
/// The same for an address: what is read from it is read after the work pinned before.
template <typename T>
__device__ __forceinline__ const T* pinned(const T* p) {
    asm volatile("mov.b64 %0, %0;" : "+l"(p));
    return p;
}
/// Two BF16 values in a word.
__device__ __forceinline__ uint32_t pack(float lo, float hi) { return pinned((__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u)); }
__device__ __forceinline__ float half_of(uint32_t w, int i) { return __uint_as_float((i & 1) != 0 ? w & 0xffff0000u : w << 16); }

/// A lane's elements of G groups of 32 in a row: as stored, then two a word as BF16.
template <QuantFormat F, int G>
struct LaneWeights;
template <int G>
struct LaneWeights<QuantFormat::Q8_0, G> {
    uint32_t d[G];
    int q[G];
    __device__ __forceinline__ void read(const uint8_t* p, int lane) {
#pragma unroll
        for (int g = 0; g < G; ++g) d[g] = row::u16(p + 34 * g), q[g] = reinterpret_cast<const int8_t*>(p)[34 * g + 2 + lane];
    }
    __device__ __forceinline__ uint32_t pair(int g) const {
        return pack(math::round_bf16(row::half(d[g]) * static_cast<float>(q[g])), math::round_bf16(row::half(d[g + 1]) * static_cast<float>(q[g + 1])));
    }
};
template <int G>
struct LaneWeights<QuantFormat::BF16, G> {
    uint32_t w[G];
    __device__ __forceinline__ void read(const uint8_t* p, int lane) {
#pragma unroll
        for (int g = 0; g < G; ++g) w[g] = row::u16(p + 64 * g + 2 * lane);
    }
    __device__ __forceinline__ uint32_t pair(int g) const { return pinned(w[g] | (w[g + 1] << 16)); }
};

/// Warp w's share, elements [w, w + 1) * 32 * G, of rows first to first + Rows - 1 of the down matrix, then of inject, read
/// Ahead groups of 32 at once.
template <QuantFormat F, int G, int Rows, int Ahead = kAhead>
__device__ __forceinline__ void down_weights(const RowProduct& down, const RowProduct& inject, int first, int end, uint32_t (&v)[Rows][G / 2]) {
    constexpr int kReads = Rows * G / Ahead;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, base = down.rows;
    LaneWeights<F, Ahead> now, next;
    const auto read = [&](LaneWeights<F, Ahead>& to, int n) {
        const int k = n * Ahead / G, i = first + k < end ? first + k : first;
        const RowProduct& p = i < base ? down : inject;
        to.read(static_cast<const uint8_t*>(p.data) + static_cast<int64_t>(i < base ? i : i - base) * p.row_bytes + (warp * G + n * Ahead % G) * row::Span<F, 1>::kBytes, lane);
    };
    read(now, 0);
#pragma unroll
    for (int n = 0; n < kReads; ++n) {
        if (n + 1 < kReads) read(next, n + 1);
#pragma unroll
        for (int g = 0; g < Ahead; g += 2) v[n * Ahead / G][(n * Ahead % G + g) / 2] = now.pair(g);
        now = next;
    }
}

/// The rows of the up matrix of elements first + kWarps * k + warp of the mix, k < Rows, of the lane's stream: two weights a word.
template <QuantFormat F, int Rank, int Rows>
__device__ __forceinline__ void up_weights(const RowProduct& up, const int (&at)[Rows], uint32_t (&v)[Rows][Rank / 32][2]) {
    using S = std::conditional_t<F == QuantFormat::BF16, row::SpanHalf<Rank / 32, true>, row::Span<F, 8, true>>;
    static_assert(F == QuantFormat::BF16 || Rank == 256);
    S stored[Rows];
#pragma unroll
    for (int k = 0; k < Rows; ++k) stored[k].read(static_cast<const uint8_t*>(up.data) + static_cast<int64_t>(at[k]) * up.row_bytes, threadIdx.x & 7);
#pragma unroll
    for (int k = 0; k < Rows; ++k)
#pragma unroll
        for (int g = 0; g < Rank / 32; ++g) {
            float f[4];
            stored[k].at(g, f);
            v[k][g][0] = pack(f[0], f[1]), v[k][g][1] = pack(f[2], f[3]);
        }
}

/// The shapes of the released files: BF16 weights rounded from Q8_0, with the up matrix in Q6_K (the UD files) or Q8_0 (the GSQ-RCO
/// files), and stored as BF16.
enum class HcReadShape { None, Q8_0_Q6_K, Q8_0_Q8_0, Bf16_2560 };
/// The shape of a read whose products read and write its tokens in order, or None: such a read takes the launches of its steps.
inline HcReadShape hc_read_shape(const RowHcReadArgs& a) {
    const auto shape = [&](const RowProduct& p, QuantFormat f, int cols) {
        bool ok = p.fmt == f && p.cols == cols && p.row_bytes == math::row_bytes(f, cols) && reinterpret_cast<uintptr_t>(p.data) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(p.x) % 16 == 0 && p.x_stride % 4 == 0;
        for (int k = 0; k < a.tokens; ++k) ok = ok && p.token[k] == k;
        return ok;
    };
    const auto fits = [&](QuantFormat down, QuantFormat up, int cols, int rank) {
        return shape(a.down, down, cols) && a.down.rows == rank && (a.inject.rows == 0 || (shape(a.inject, down, cols) && a.inject.x == a.down.x)) && shape(a.up, up, rank);
    };
    if (a.open->hc != kStreams || a.open->xn == nullptr || a.up.rows != a.open->hc * a.open->n_embd) return HcReadShape::None;
    if (a.down.as_bf16 && a.up.as_bf16) {
        if (fits(QuantFormat::Q8_0, QuantFormat::Q6_K, 8192, 256)) return HcReadShape::Q8_0_Q6_K;
        if (fits(QuantFormat::Q8_0, QuantFormat::Q8_0, 8192, 256)) return HcReadShape::Q8_0_Q8_0;
    }
    return fits(QuantFormat::BF16, QuantFormat::BF16, 10240, 320) ? HcReadShape::Bf16_2560 : HcReadShape::None;
}

/// backend_ext_hc_read_rows.cu: a read as one launch on `card`, if its shape has one for so many tokens.
backend::Result hc_read_rows(const backend::DeviceCaps& card, const RowHcReadArgs& a, bool& launched);
bool hc_read_rows_in_one(const backend::DeviceCaps& card, const RowHcReadArgs& a);
/// Whether every SM of the card holds kPerSm blocks of the kernel.
bool all_start(const void* kernel, int card);

}  // namespace hc_read
}  // namespace basalt::models::qwen4exp::backend_ext::cuda
