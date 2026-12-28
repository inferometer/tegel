// src/oldgpu/row_steps.cuh - the kernels of row_experts.hpp. A type's instances stand in row_experts.cu or, those of NVFP4,
// MXFP4 and MXFP8, in row_experts_fp.cu: a kernel gets slower with the size of its module.
#pragma once

#include "oldgpu/row_experts.hpp"

#include "backend/common/expert_math.hpp"
#include "oldgpu/row_formats.cuh"
#include "oldgpu/row_grid.cuh"

#include <algorithm>
#include <type_traits>
#include <utility>

namespace basalt::oldgpu {

namespace mx = backend::mx;

/// One matrix of every expert of a launch.
struct ExpertStep {
    const mx::Item* many;         ///< the items on the card, or null: they are in few
    mx::Item few[kItemsInLaunch];
    int first;                    ///< item of the launch's first run
    size_t at, up_from_gate;      ///< the matrix in an expert; a gated one's up rows after its gate rows, else 0
    int64_t row_bytes;
    int cols, n_out;
    const float* x;
    float* out;
    bool down;                    ///< x by item and out by the item's dst; else x by the item's row and out, activated, by item
    ExpertActivation act;
    size_t scales;                ///< an NVFP4 expert's scale tail in it
    __device__ __forceinline__ mx::Item item(int i) const { return many != nullptr ? many[i] : few[i]; }
};

/// One of a gated expert's first two matrices, whose types differ: the gate rows' values go to `out`, then the up rows' step
/// makes them the activated ones.
struct ApartStep : ExpertStep {
    bool up;
};
/// Launches it in any type but NVFP4, which false is for.
bool launch_apart(backend::QuantFormat f, cudaStream_t s, const ApartStep& p, const mx::Runs& r);

/// Launches the step in NVFP4, MXFP4 or MXFP8; false for another type.
bool launch_fp(backend::QuantFormat f, cudaStream_t s, const ExpertStep& p, const mx::Runs& r);

namespace {

namespace em = backend::expert_math;
using backend::QuantFormat;
using Step = ExpertStep;

/// p.row_bytes of rows in this type; false for a width they do not have.
bool sized(QuantFormat f, ExpertStep& p) {
    const bool plain = f == QuantFormat::F32 || f == QuantFormat::F16 || f == QuantFormat::BF16;
    const int elems = plain ? 1 : backend::lowbit::block_elems(f), bytes = f == QuantFormat::F32 ? 4 : plain ? 2 : backend::lowbit::block_bytes(f);
    if (elems == 0 || p.cols % std::max(elems, 32) != 0) return false;
    p.row_bytes = static_cast<int64_t>(p.cols / elems) * bytes;
    return true;
}

constexpr int kThreads = 128, kRows = kThreads / row::kRowThreads;   ///< of a block

__device__ __forceinline__ float activated(float v, const ExpertActivation& a) {
    if (a.up_softcap > 0.0f) return em::relu2_capped(v, a.up_softcap);
    const float r = v > 0.0f ? v : 0.0f;
    return r * r;
}
__device__ __forceinline__ float activated(float g, float u, const ExpertActivation& a) {
    if (a.gelu) return em::gelu_tanh(g) * u;
    if (a.gate_max > 0.0f) return em::swiglu_clamped(g, u, a.gate_max, a.up_limit);
    return a.gate_softcap > 0.0f ? em::swiglu_softcapped(g, u, a.gate_softcap, a.up_softcap) : em::silu(g) * u;
}

/// An expert's with a scale tail k: of the gate, the up and the down rows. No product may join an FMA of what follows.
__device__ __forceinline__ float activated(float g, float u, const ExpertActivation& a, const float* k) {
    return __fmul_rn(activated(__fmul_rn(g, k[0]), __fmul_rn(u, k[1]), a), k[2]);
}

/// J rows of one expert. Eight threads own a matrix row; a gated expert's gate row and its up row are neighbours.
template <QuantFormat F, int J, class S>
__global__ void step_kernel(S s) {
    const int t = threadIdx.x, group = static_cast<int>(blockIdx.x) * kRows + t / row::kRowThreads, i = s.first + static_cast<int>(blockIdx.y) * J;
    const bool gated = s.up_from_gate != 0, up = gated && (group & 1);
    const int r = gated ? group >> 1 : group;
    const bool live = r < s.n_out;
    mx::Item item[J];
    const float* x[J];
#pragma unroll
    for (int j = 0; j < J; ++j) item[j] = s.item(i + j), x[j] = s.x + static_cast<size_t>(s.down ? i + j : item[j].row) * s.cols;
    const uint8_t* w = item[0].blob + s.at + (up ? s.up_from_gate : 0) + (live ? r : 0) * s.row_bytes;
    if constexpr (row::kBeforeSm70) __builtin_assume(__isGlobal(w));   // a pointer from memory could be to any memory, which is slower to read there
    float v[J];
    row::dot<F, true>(w, x, s.cols, v);
    const bool lead = live && t % row::kRowThreads == 0 && !up;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const float other = __shfl_down_sync(0xffffffffu, v[j], row::kRowThreads);
        if (!lead) continue;
        const size_t to = s.down ? item[j].dst : i + j;
        if constexpr (std::is_same_v<S, ApartStep>) s.out[to * s.n_out + r] = s.up ? activated(s.out[to * s.n_out + r], v[j], s.act) : v[j];
        else s.out[to * s.n_out + r] = s.down ? v[j] : gated ? activated(v[j], other, s.act) : activated(v[j], s.act);
    }
}

/// step_kernel for a type that is read through shared memory. Four threads own a row, with M = 2 a gate row and its up row.
template <QuantFormat F, int M, int J, class S>
__global__ void __launch_bounds__(kThreads) grid_step_kernel(S s) {
    __shared__ row::BlockRoom<F, M, kThreads> room;
    room.fill();
    __syncthreads();
    constexpr int kGroups = row::kBlockGroups;
    const int t = threadIdx.x, first = (static_cast<int>(blockIdx.x) * (kThreads / 32) + (t >> 5)) * kGroups, r = first + ((t & 31) >> 2);
    const int i = s.first + static_cast<int>(blockIdx.y) * J;
    if (first >= s.n_out) return;
    mx::Item item[J];
    const float* x[J];
#pragma unroll
    for (int j = 0; j < J; ++j) item[j] = s.item(i + j), x[j] = s.x + static_cast<size_t>(s.down ? i + j : item[j].row) * s.cols;
    const uint8_t* matrix = item[0].blob + s.at;
    const auto at = [=](int k) {
        return matrix + (k < kGroups ? 0 : s.up_from_gate) + min(first + k % kGroups, s.n_out - 1) * s.row_bytes;
    };
    float v[M][J];
    row::block_tile<F, M, J, kThreads>(room, at, x, s.cols, v);
    if (t % 4 != 0 || r >= s.n_out) return;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const size_t to = s.down ? item[j].dst : i + j;
        if constexpr (std::is_same_v<S, ApartStep>) s.out[to * s.n_out + r] = s.up ? activated(s.out[to * s.n_out + r], v[0][j], s.act) : v[0][j];
        else if constexpr (M == 2 && F == QuantFormat::NVFP4) s.out[to * s.n_out + r] = activated(v[0][j], v[1][j], s.act, reinterpret_cast<const float*>(item[0].blob + s.scales));
        else s.out[to * s.n_out + r] = s.down ? v[0][j] : M == 2 ? activated(v[0][j], v[M - 1][j], s.act) : activated(v[0][j], s.act);
    }
}

template <QuantFormat F, class S>
void launch(cudaStream_t s, S p, const mx::Runs& r) {
    constexpr bool kApart = std::is_same_v<S, ApartStep>;
    const auto runs = [&]<int J>(int n) {
        const auto blocks = [&](int rows, int of) { return dim3(static_cast<unsigned>((rows + of - 1) / of), static_cast<unsigned>(n)); };
        if (n <= 0) return;
        if constexpr (requires { row::Packed<F>::kEntries; }) {
            constexpr int kOf = kThreads / 4;
            if constexpr (!kApart)
                if (p.up_from_gate) grid_step_kernel<F, 2, J, S><<<blocks(p.n_out, kOf), kThreads, 0, s>>>(p);
            if (kApart || !p.up_from_gate) grid_step_kernel<F, 1, J, S><<<blocks(p.n_out, kOf), kThreads, 0, s>>>(p);
        } else {
            step_kernel<F, J, S><<<blocks(p.n_out * (p.up_from_gate ? 2 : 1), kRows), kThreads, 0, s>>>(p);
        }
        p.first += J * n;
    };
    runs.template operator()<4>(r.n4);
    runs.template operator()<2>(r.n2);
    runs.template operator()<1>(r.n1);
}

}  // namespace
}  // namespace basalt::oldgpu
