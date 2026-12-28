// src/models/qwen4exp/backend_ext_hc_read_rows.cu - a hyper-connection read of one to kRowTokens tokens as one launch, in the way
// of backend_ext_hc_read.cu: its three steps wait for each other inside the launch, and the weights of a share are in registers
// when the step before it ends.  A share of the weights is read once for all tokens.  The bits are those of row_hc_open and
// row_products.
//
// A share takes one pass over the registers.  By number or from the counter, a block's shares come in the order of the steps, so
// it waits only for work that a running block has.
#include "basalt/models/qwen4exp/backend_ext.hpp"

#include "basalt/backend/device.hpp"
#include "models/qwen4exp/backend_ext_hc_open.cuh"
#include "models/qwen4exp/backend_ext_hc_read.cuh"
#include "models/qwen4exp/backend_ext_internal.hpp"
#include "models/qwen4exp/backend_ext_math.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>

namespace basalt::models::qwen4exp::backend_ext::cuda {
namespace hc_read {
namespace {

struct HcReadRowsArgs {
    RowHcOpenArgs open[kRowTokens];
    RowProduct down, inject, up;   ///< inject.rows may be 0
    RowHcReadCounts *counts, *next;   ///< of this launch, and of the stream's next one
    int tokens, sums, mixes;          ///< shares of the down product and of the mix
};
static_assert(sizeof(HcReadRowsArgs) <= 4096, "a launch's arguments");

/// Rows first to first + Rows - 1 of the down matrix, then of inject, for every token.  Warp w goes on with the lane sums of
/// the warp before it, one token a turn.
template <bool ByNumber, QuantFormat F, int Cols, int Rows>
__device__ __forceinline__ void down_share(const HcReadRowsArgs& a, int first, int end, unsigned& mine) {
    constexpr int G = Cols / (32 * kWarps), kStep = 8;   // groups of 32 activations held at once, and as many on their way
    static_assert(G % kStep == 0);
    __shared__ float carry[2][kWarps][Rows][32], total[kRowTokens][Rows][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, base = a.down.rows, tokens = a.tokens;
    uint32_t v[Rows][G / 2];
    down_weights<F, G, Rows>(a.down, a.inject, first, end, v);
    wait_for(&a.counts->opened, static_cast<unsigned>(kStreams * tokens)), mine = take<ByNumber>(a.counts);
    const float* x = a.down.x + 32 * warp * G + lane;
    float now[kStep], next[kStep];
    const auto load = [&](float (&to)[kStep], const float* from) {
#pragma unroll
        for (int g = 0; g < kStep; ++g) to[g] = from[32 * g];
    };
    load(next, x);
#pragma unroll 1
    for (int turn = 0; turn < kWarps + tokens - 1; ++turn) {
        if (const int k = turn - warp; k >= 0 && k < tokens) {
            const float (&in)[Rows][32] = carry[(turn & 1) ^ 1][warp > 0 ? warp - 1 : 0];
            float s[Rows];
#pragma unroll
            for (int r = 0; r < Rows; ++r) s[r] = warp > 0 ? in[r][lane] : 0.0f;
#pragma unroll
            for (int g = 0; g < G; g += kStep) {
#pragma unroll
                for (int h = 0; h < kStep; ++h) now[h] = next[h];
                if (g + kStep < G) load(next, pinned(x) + 32 * (g + kStep));
                else x += a.down.x_stride;
#pragma unroll
                for (int h = 0; h < kStep; ++h)
#pragma unroll
                    for (int r = 0; r < Rows; ++r) s[r] = fmaf(half_of(v[r][(g + h) / 2], g + h), now[h], s[r]);
                s[0] = pinned(s[0]);   // the loads stay in this order: all at once they do not fit beside the weights
            }
            if (k + 1 < tokens) load(next, x);
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                if (warp == kWarps - 1) total[k][r][lane] = s[r];
                else carry[turn & 1][warp][r][lane] = s[r];
            }
        }
        __syncthreads();
    }
#pragma unroll 1
    for (int j = warp; j < tokens * Rows; j += kWarps) {
        const int k = j / Rows, i = first + j % Rows;
        float s = total[k][j % Rows][lane];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
        if (lane != 0 || i >= end) continue;
        if (i < base) a.down.out[static_cast<int64_t>(k) * a.down.out_stride + i] = math::silu(s * a.down.scale);
        else a.inject.out[static_cast<int64_t>(k) * a.inject.out_stride + i - base] = s;
    }
    __syncthreads();
}

/// u[k] of the eight threads of a group summed as by shuffles down of 4, 2 and 1, N / 2 at a time: a thread adds the half of the
/// values that goes with the bit `off` of its number, and its partner adds the others.
template <int N>
__device__ __forceinline__ void sum_half(float (&u)[N], int off, int count) {
    const bool upper = (threadIdx.x & off) != 0;
#pragma unroll
    for (int k = 0; k < N / 2; ++k) {
        if (k >= count) break;
        const float mine = upper ? u[k + count] : u[k], other = upper ? u[k] : u[k + count];
        u[k] = mine + __shfl_xor_sync(0xFFFFFFFFu, other, off);
    }
}

/// Elements first to first + kWarps * Rows - 1 of every token's mix.  The four rows of an element go to the four groups of a warp.
template <bool ByNumber, QuantFormat F, int Rank, int Rows>
__device__ __forceinline__ void up_share(const HcReadRowsArgs& a, int first, int end, unsigned& mine) {
    constexpr int G = Rank / 32;
    static_assert(Rows == 4 || Rows == 2);
    const int warp = threadIdx.x >> 5, t = threadIdx.x & 7, c = (threadIdx.x & 31) >> 3, N = a.up.rows / kStreams, tokens = a.tokens;
    int at[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) { const int d = first + kWarps * r + warp; at[r] = c * N + (d < end ? d : first); }
    uint32_t v[Rows][G][2];
    up_weights<F, Rank, Rows>(a.up, at, v);
    const int row = Rows == 4 ? t >> 1 : t >> 2;   // of the block's rows the one whose sum this thread gets
    const int d = first + kWarps * row + warp, from = c * N + (d < end ? d : first);
    wait_for(&a.counts->summed, static_cast<unsigned>(a.sums)), mine = take<ByNumber>(a.counts);
#pragma unroll 1
    for (int k = 0; k < tokens; ++k) {
        const float4* in = reinterpret_cast<const float4*>(a.up.x + static_cast<int64_t>(k) * a.up.x_stride) + t;
        const float aux = a.up.aux[static_cast<int64_t>(k) * a.up.aux_stride + from];
        float s[Rows * 4] = {};   // the sums of row r and lane i, in the order in which sum_half() divides them
        const auto at_sum = [](int r, int i) { return Rows == 4 ? r * 4 + (i & 1) * 2 + (i >> 1) : r * 4 + i; };
        float4 now = in[0], next;
#pragma unroll
        for (int g = 0; g < G; ++g) {
            if (g + 1 < G) next = pinned(in)[8 * (g + 1)];
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                s[at_sum(r, 0)] = fmaf(half_of(v[r][g][0], 0), now.x, s[at_sum(r, 0)]);
                s[at_sum(r, 1)] = fmaf(half_of(v[r][g][0], 1), now.y, s[at_sum(r, 1)]);
                s[at_sum(r, 2)] = fmaf(half_of(v[r][g][1], 0), now.z, s[at_sum(r, 2)]);
                s[at_sum(r, 3)] = fmaf(half_of(v[r][g][1], 1), now.w, s[at_sum(r, 3)]);
            }
            now = next, s[0] = pinned(s[0]);   // the loads stay in this order: all at once they do not fit beside the weights
        }
        sum_half(s, 4, Rows * 2), sum_half(s, 2, Rows), sum_half(s, 1, Rows / 2);
        // (lane 0 + lane 2) + (lane 1 + lane 3)
        const float two = Rows == 4 ? s[0] + s[1] : s[0] + __shfl_xor_sync(0xFFFFFFFFu, s[0], 2);
        const float gate = math::sigmoid(two + __shfl_xor_sync(0xFFFFFFFFu, two, 1));
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < kStreams; ++j) sum = fmaf(__shfl_sync(0xFFFFFFFFu, aux, 8 * j + t), __shfl_sync(0xFFFFFFFFu, gate, 8 * j + t), sum);
        if (c == 0 && (t & (Rows == 4 ? 1 : 3)) == 0 && d < end) a.up.out[static_cast<int64_t>(k) * a.up.out_stride + d] = sum * a.up.scale;
    }
}

/// The parts: every token's streams to open, the shares of the down product, the shares of the mix.
template <bool ByNumber, QuantFormat Down, QuantFormat Up, int Cols, int Rank, int Rows>
__global__ void __launch_bounds__(kThreads, kPerSm) hc_read_rows_kernel(HcReadRowsArgs a) {
    const int opens = kStreams * a.tokens, rows = a.down.rows + a.inject.rows, N = a.up.rows / kStreams;
    if (blockIdx.x == 0 && threadIdx.x == 0) *a.next = {};
    unsigned mine = take<ByNumber>(a.counts);
    for (int part = blockIdx.x;; part += gridDim.x) {
        if constexpr (!ByNumber) {
            __shared__ unsigned taken;
            __syncthreads();
            if (threadIdx.x == 0) taken = mine;
            __syncthreads();
            part = static_cast<int>(taken);
        }
        if (part >= opens + a.sums + a.mixes) return;
        if (part < opens) {
            hc_open_stream(a.open[part / kStreams], part % kStreams);
            signal(&a.counts->opened);
            mine = take<ByNumber>(a.counts);
        } else if (const int s = part - opens; s < a.sums) {
            down_share<ByNumber, Down, Cols, Rows>(a, s * Rows, min((s + 1) * Rows, rows), mine);
            signal(&a.counts->summed);
        } else {
            const int d = (s - a.sums) * kWarps * Rows;
            up_share<ByNumber, Up, Rank, Rows>(a, d, min(d + kWarps * Rows, N), mine);
        }
    }
}

struct HcReadRows {
    void (*kernel)(HcReadRowsArgs) = nullptr;   ///< null: the read takes the launches of its steps
    int rows = 0;                               ///< of a share
};

template <bool ByNumber>
HcReadRows rows_in_one(HcReadShape shape) {
    switch (shape) {
        case HcReadShape::Q8_0_Q6_K: return {hc_read_rows_kernel<ByNumber, QuantFormat::Q8_0, QuantFormat::Q6_K, 8192, 256, 4>, 4};
        case HcReadShape::Q8_0_Q8_0: return {hc_read_rows_kernel<ByNumber, QuantFormat::Q8_0, QuantFormat::Q8_0, 8192, 256, 4>, 4};
        case HcReadShape::Bf16_2560: return {hc_read_rows_kernel<ByNumber, QuantFormat::BF16, QuantFormat::BF16, 10240, 320, 2>, 2};
        case HcReadShape::None: break;
    }
    return {};
}

HcReadRows rows_launch(const backend::DeviceCaps& card, const RowHcReadArgs& a) {
    if (a.turns == nullptr || card.cc_major < 7) return {};
    const HcReadShape shape = hc_read_shape(a);
    // On an RTX A4000 fewer tokens of the larger matrices are read sooner in other ways: two and three by the steps (54.6 and 60.1 us
    // against 55.8 and 62.3), one by the kernel of backend_ext_hc_read.cu (46.3 against 52.6).
    if (shape == HcReadShape::Bf16_2560 && a.tokens < 4) return {};
    const HcReadRows by_number = a.turns->alone ? rows_in_one<true>(shape) : HcReadRows{};
    return by_number.kernel != nullptr && all_start(reinterpret_cast<const void*>(by_number.kernel), card.device_index) ? by_number : rows_in_one<false>(shape);
}

}  // namespace

bool hc_read_rows_in_one(const backend::DeviceCaps& card, const RowHcReadArgs& a) { return rows_launch(card, a).kernel != nullptr; }

backend::Result hc_read_rows(const backend::DeviceCaps& card, const RowHcReadArgs& a, bool& launched) {
    const HcReadRows it = rows_launch(card, a);
    launched = it.kernel != nullptr;
    if (!launched) return {};
    HcReadRowsArgs k{};
    std::copy_n(a.open, a.tokens, k.open);
    k.down = a.down, k.inject = a.inject, k.up = a.up;
    k.counts = a.turns->card + a.turns->now, k.next = a.turns->card + (1 - a.turns->now);
    k.tokens = a.tokens;
    k.sums = (a.down.rows + a.inject.rows + it.rows - 1) / it.rows;
    k.mixes = (a.open->n_embd + kWarps * it.rows - 1) / (kWarps * it.rows);
    it.kernel<<<static_cast<unsigned>(card.sms * kPerSm), kThreads, 0, static_cast<cudaStream_t>(a.open->stream.handle)>>>(k);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return backend::error(std::string("qwen4exp extension: row_hc_read of several tokens: ") + cudaGetErrorString(e));
    a.turns->now = 1 - a.turns->now;
    return {};
}

}  // namespace hc_read
}  // namespace basalt::models::qwen4exp::backend_ext::cuda
