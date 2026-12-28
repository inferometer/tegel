// src/models/qwen4exp/backend_ext_hc_read.cu - a hyper-connection read of one token as one launch.  Its three steps (the open,
// the down product, the up product) depend on each other, so the blocks of the launch wait for each other between them, and
// the weights of a step are read while the step before it runs.  The bits are those of row_hc_open and row_products.
//
// Launches of several streams may share the card in any mixture of blocks, if at most one stream has its work given out by block
// number.  The others take it from a counter, in the order of the steps, so that a block waits only for work of an earlier step,
// which a running block took before.  Such a launch ends whatever the card runs beside it, for up to 1 us more.  By number
// a block may wait for one that has not started: that one finds a place once all else on the card has ended, as all_start
// checks that every block of a launch fits on the card at once.
#include "basalt/models/qwen4exp/backend_ext.hpp"

#include "basalt/backend/device.hpp"
#include "models/qwen4exp/backend_ext_hc_open.cuh"
#include "models/qwen4exp/backend_ext_internal.hpp"
#include "models/qwen4exp/backend_ext_math.cuh"
#include "models/qwen4exp/backend_ext_reduce.cuh"
#include "oldgpu/row_dot.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>

namespace basalt::models::qwen4exp::backend_ext::cuda {
namespace row = basalt::oldgpu::row;
namespace {

using backend::QuantFormat;
using backend::Result;

Result err(const std::string& msg) { return backend::error("qwen4exp extension: " + msg); }

constexpr int kThreads = 256, kWarps = 8, kStreams = 4;
constexpr int kPerSm = 2;   ///< blocks on an SM
constexpr int kAhead = 8;   ///< groups of 32 elements of a down row read at once

struct HcReadKernelArgs {
    RowHcOpenArgs open;
    RowProduct down, inject, up;   ///< inject.rows may be 0
    RowHcReadCounts *counts, *next;   ///< of this launch, and of the stream's next one
};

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
__device__ __forceinline__ unsigned take(const HcReadKernelArgs& a) {
    return !ByNumber && threadIdx.x == 0 ? atomicAdd(&a.counts->taken, 1u) : 0u;
}

/// Keeps the work on v where it is written: the compiler would move it to its use, behind the wait it is meant to fill.
__device__ __forceinline__ uint32_t pinned(uint32_t v) {
    asm volatile("mov.b32 %0, %0;" : "+r"(v));
    return v;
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

/// Rows first to first + Rows - 1 of the down matrix, then of inject.  Warp w has elements [w, w + 1) * Cols / kWarps
/// and goes on with the lane sums of the warp before it: a pair of rows a turn, the pairs one behind the other.
template <bool ByNumber, QuantFormat F, int Cols, int Rows>
__device__ __forceinline__ void down_pass(const HcReadKernelArgs& a, int first, int end, bool wait, unsigned& mine) {
    constexpr int G = Cols / (32 * kWarps), kPairs = Rows / 2, kReads = Rows * G / kAhead;
    __shared__ float carry[Rows][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, base = a.down.rows;
    uint32_t v[Rows][G / 2];
    LaneWeights<F, kAhead> now, next;
    const auto read = [&](LaneWeights<F, kAhead>& to, int n) {
        const int k = n * kAhead / G, i = first + k < end ? first + k : first;
        const RowProduct& p = i < base ? a.down : a.inject;
        to.read(static_cast<const uint8_t*>(p.data) + static_cast<int64_t>(i < base ? i : i - base) * p.row_bytes + (warp * G + n * kAhead % G) * row::Span<F, 1>::kBytes, lane);
    };
    read(now, 0);
#pragma unroll
    for (int n = 0; n < kReads; ++n) {
        if (n + 1 < kReads) read(next, n + 1);
#pragma unroll
        for (int g = 0; g < kAhead; g += 2) v[n * kAhead / G][(n * kAhead % G + g) / 2] = now.pair(g);
        now = next;
    }
    if (wait) wait_for(&a.counts->opened, kStreams), mine = take<ByNumber>(a);
    float x[G];
#pragma unroll
    for (int g = 0; g < G; ++g) x[g] = a.down.x[32 * (warp * G + g) + lane];
    const auto sum_pair = [&]<int P>() {
        asm volatile("// pair %0" :: "n"(P));   // code of its own: joined with the other pair's it would index the weights in memory
        float s0 = warp > 0 ? carry[2 * P][lane] : 0.0f, s1 = warp > 0 ? carry[2 * P + 1][lane] : 0.0f;
#pragma unroll
        for (int g = 0; g < G; ++g) s0 = fmaf(half_of(v[2 * P][g / 2], g), x[g], s0), s1 = fmaf(half_of(v[2 * P + 1][g / 2], g), x[g], s1);
        carry[2 * P][lane] = s0, carry[2 * P + 1][lane] = s1;
    };
    static_assert(kPairs <= 2 && G % kAhead == 0);
#pragma unroll 1
    for (int turn = 0; turn < kWarps + kPairs - 1; ++turn) {
        if (turn == warp) sum_pair.template operator()<0>();
        if constexpr (kPairs > 1)
            if (turn == warp + 1) sum_pair.template operator()<1>();
        __syncthreads();
    }
    if (warp < Rows) {
        float s = carry[warp][lane];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
        const int i = first + warp;
        if (lane == 0 && i < end) {
            if (i < base) a.down.out[i] = math::silu(s * a.down.scale);
            else a.inject.out[i - base] = s;
        }
    }
    __syncthreads();
}

/// Elements first to first + kWarps * Rows - 1 of the mix.  The four rows of an element go to the four groups of a warp.
template <bool ByNumber, QuantFormat F, int Rank, int Rows>
__device__ __forceinline__ void up_pass(const HcReadKernelArgs& a, int first, int end, bool wait, unsigned sums, unsigned& mine) {
    constexpr int G = Rank / 32;
    using S = std::conditional_t<F == QuantFormat::Q6_K, row::Span<QuantFormat::Q6_K, 8, true>, row::SpanHalf<G, true>>;
    const int warp = threadIdx.x >> 5, t = threadIdx.x & 7, c = (threadIdx.x & 31) >> 3, N = a.up.rows / kStreams;
    const auto at = [&](int k) { const int d = first + kWarps * k + warp; return c * N + (d < end ? d : first); };
    S stored[Rows];
    uint32_t v[Rows][G][2];
#pragma unroll
    for (int k = 0; k < Rows; ++k) stored[k].read(static_cast<const uint8_t*>(a.up.data) + static_cast<int64_t>(at(k)) * a.up.row_bytes, t);
#pragma unroll
    for (int k = 0; k < Rows; ++k)
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float f[4];
            stored[k].at(g, f);
            v[k][g][0] = pack(f[0], f[1]), v[k][g][1] = pack(f[2], f[3]);
        }
    if (wait) wait_for(&a.counts->summed, sums), mine = take<ByNumber>(a);
    float4 x[G];
    float aux[Rows];
#pragma unroll
    for (int g = 0; g < G; ++g) x[g] = reinterpret_cast<const float4*>(a.up.x)[8 * g + t];
#pragma unroll
    for (int k = 0; k < Rows; ++k) aux[k] = a.up.aux[at(k)];
#pragma unroll
    for (int k = 0; k < Rows; ++k) {
        float s[4] = {};
#pragma unroll
        for (int g = 0; g < G; ++g) {
            s[0] = fmaf(half_of(v[k][g][0], 0), x[g].x, s[0]);
            s[1] = fmaf(half_of(v[k][g][0], 1), x[g].y, s[1]);
            s[2] = fmaf(half_of(v[k][g][1], 0), x[g].z, s[2]);
            s[3] = fmaf(half_of(v[k][g][1], 1), x[g].w, s[3]);
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1)
#pragma unroll
            for (int i = 0; i < 4; ++i) s[i] += __shfl_down_sync(0xFFFFFFFFu, s[i], off);
        s[0] += s[2], s[1] += s[3];
        const float gate = math::sigmoid(s[0] + s[1]);
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < kStreams; ++j)
            sum = fmaf(__shfl_down_sync(0xFFFFFFFFu, aux[k], 8 * j), __shfl_down_sync(0xFFFFFFFFu, gate, 8 * j), sum);
        const int d = first + kWarps * k + warp;
        if ((threadIdx.x & 31) == 0 && d < end) a.up.out[d] = sum * a.up.scale;
    }
}

/// The parts: kStreams streams to open, then blocks - kStreams shares of the rows of the down product, then a share of the mix
/// for every block.  A block asks for its next part only when the step before is over, or its stream open: by then the others
/// have started and have a part of this step.  Rows: what a pass takes, as many as the registers of kPerSm blocks hold.
template <bool ByNumber, QuantFormat Down, QuantFormat Up, int Cols, int Rank, int Rows>
__global__ void __launch_bounds__(kThreads, kPerSm) hc_read_kernel(HcReadKernelArgs a) {
    const int blocks = gridDim.x, sums = blocks - kStreams, rows = a.down.rows + a.inject.rows, N = a.up.rows / kStreams;
    if (blockIdx.x == 0 && threadIdx.x == 0) *a.next = {};
    unsigned mine = take<ByNumber>(a);
    for (int turn = 0;; ++turn) {
        int part = turn * blocks + static_cast<int>(blockIdx.x);
        if constexpr (!ByNumber) {
            __shared__ unsigned taken;
            __syncthreads();
            if (threadIdx.x == 0) taken = mine;
            __syncthreads();
            part = static_cast<int>(taken);
        }
        if (part >= 2 * blocks) return;
        bool wait = true;
        if (part < kStreams) {
            hc_open_stream(a.open, part);
            signal(&a.counts->opened);
            mine = take<ByNumber>(a);
        } else if (const int s = part - kStreams; s < sums) {
            const int end = rows * (s + 1) / sums;
            for (int r = rows * s / sums; r < end; r += Rows, wait = false) down_pass<ByNumber, Down, Cols, Rows>(a, r, end, wait, mine);
            signal(&a.counts->summed);
            if (wait) mine = take<ByNumber>(a);
        } else {
            const int u = s - sums, end = N * (u + 1) / blocks;
            for (int d = N * u / blocks; d < end; d += kWarps * Rows, wait = false) up_pass<ByNumber, Up, Rank, Rows>(a, d, end, wait, sums, mine);
            if (wait) mine = take<ByNumber>(a);
        }
    }
}

using HcReadKernel = void (*)(HcReadKernelArgs);

/// Whether every SM of the card holds kPerSm blocks of the kernel.
bool all_start(HcReadKernel kernel, int card) {
    static std::mutex mutex;
    static std::map<std::pair<HcReadKernel, int>, bool> known;
    const std::lock_guard lock(mutex);
    const auto [at, asks] = known.try_emplace({kernel, card}, false);
    int fit = 0;
    if (asks) at->second = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&fit, kernel, kThreads, 0) == cudaSuccess && fit >= kPerSm;
    return at->second;
}

/// The kernel for this read, null when it takes the launches of its steps.
template <bool ByNumber>
HcReadKernel read_in_one(const RowHcReadArgs& a) {
    const auto shape = [](const RowProduct& p, QuantFormat f, int cols) {
        return p.fmt == f && p.cols == cols && p.row_bytes == math::row_bytes(f, cols) && reinterpret_cast<uintptr_t>(p.data) % 16 == 0 &&
               reinterpret_cast<uintptr_t>(p.x) % 16 == 0 && p.token[0] == 0;
    };
    const auto fits = [&](QuantFormat down, QuantFormat up, int cols, int rank) {
        return shape(a.down, down, cols) && a.down.rows == rank && (a.inject.rows == 0 || (shape(a.inject, down, cols) && a.inject.x == a.down.x)) && shape(a.up, up, rank);
    };
    if (a.tokens != 1 || a.open->hc != kStreams || a.open->xn == nullptr || a.up.rows != a.open->hc * a.open->n_embd) return nullptr;
    if (a.down.as_bf16 && a.up.as_bf16 && fits(QuantFormat::Q8_0, QuantFormat::Q6_K, 8192, 256))
        return hc_read_kernel<ByNumber, QuantFormat::Q8_0, QuantFormat::Q6_K, 8192, 256, 4>;
    if (fits(QuantFormat::BF16, QuantFormat::BF16, 10240, 320)) return hc_read_kernel<ByNumber, QuantFormat::BF16, QuantFormat::BF16, 10240, 320, 2>;
    return nullptr;
}

/// read_in_one() where the card can run it.
HcReadKernel one_launch(const backend::DeviceCaps& card, const RowHcReadArgs& a) {
    if (a.turns == nullptr || card.cc_major < 7 || card.sms * kPerSm <= kStreams) return nullptr;
    const HcReadKernel by_number = a.turns->alone ? read_in_one<true>(a) : nullptr;
    return by_number != nullptr && all_start(by_number, card.device_index) ? by_number : read_in_one<false>(a);
}

}  // namespace

bool row_hc_read_in_one(backend::Device& device, const RowHcReadArgs& a) { return one_launch(device.caps(), a) != nullptr; }

Result row_hc_read_op(backend::Device& device, const RowHcReadArgs& a) {
    if (a.open == nullptr || a.tokens < 1 || a.tokens > kRowTokens) return err("row_hc_read: invalid token count");
    if (Result r = check_hc_open(*a.open, *a.open); !r.ok()) return r;
    const backend::DeviceCaps& card = device.caps();
    if (const HcReadKernel kernel = one_launch(card, a); kernel != nullptr) {
        kernel<<<static_cast<unsigned>(card.sms * kPerSm), kThreads, 0, static_cast<cudaStream_t>(a.open->stream.handle)>>>(
            {*a.open, a.down, a.inject, a.up, a.turns->card + a.turns->now, a.turns->card + (1 - a.turns->now)});
        const cudaError_t e = cudaGetLastError();
        if (e == cudaSuccess) a.turns->now = 1 - a.turns->now;
        return e == cudaSuccess ? Result{} : err(std::string("row_hc_read: ") + cudaGetErrorString(e));
    }
    if (Result r = row_hc_open_op(device, a.open, a.tokens); !r.ok()) return r;
    const RowProduct in[2] = {a.down, a.inject};
    if (Result r = row_products_op(device, {in, a.inject.rows > 0 ? 2 : 1, a.open->stream}); !r.ok()) return r;
    return row_products_op(device, {&a.up, 1, a.open->stream});
}

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
