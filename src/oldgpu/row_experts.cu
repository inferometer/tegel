// src/oldgpu/row_experts.cu - the products of row_experts.hpp, in the arithmetic of backend/common/expert_math.hpp.
#include "oldgpu/row_experts.hpp"

#include "backend/common/expert_math.hpp"
#include "oldgpu/row_formats.cuh"
#include "oldgpu/row_fp4.cuh"
#include "oldgpu/row_grid.cuh"

#include <algorithm>
#include <utility>

namespace basalt::oldgpu {
namespace {

namespace mx = backend::mx;
namespace em = backend::expert_math;
using backend::QuantFormat;

constexpr int kNvfp4 = static_cast<int>(QuantFormat::NVFP4);
constexpr int kThreads = 128, kRows = kThreads / row::kRowThreads;   ///< of a block

/// One matrix of every expert of a launch.
struct Step {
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

__device__ __forceinline__ float activated(float v, const ExpertActivation& a) {
    if (a.up_softcap > 0.0f) return em::relu2_capped(v, a.up_softcap);
    const float r = v > 0.0f ? v : 0.0f;
    return r * r;
}
__device__ __forceinline__ float activated(float g, float u, const ExpertActivation& a) {
    return a.gate_softcap > 0.0f ? em::swiglu_softcapped(g, u, a.gate_softcap, a.up_softcap) : em::silu(g) * u;
}

/// An expert's with a scale tail k: of the gate, the up and the down rows. No product may join an FMA of what follows.
__device__ __forceinline__ float activated(float g, float u, const ExpertActivation& a, const float* k) {
    return __fmul_rn(activated(__fmul_rn(g, k[0]), __fmul_rn(u, k[1]), a), k[2]);
}

/// J rows of one expert. Eight threads own a matrix row; a gated expert's gate row and its up row are neighbours.
template <QuantFormat F, int J>
__global__ void step_kernel(Step s) {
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
        s.out[to * s.n_out + r] = s.down ? v[j] : gated ? activated(v[j], other, s.act) : activated(v[j], s.act);
    }
}

/// step_kernel for a type that is read through shared memory. Four threads own a row, with M = 2 a gate row and its up row.
template <QuantFormat F, int M, int J>
__global__ void __launch_bounds__(kThreads) grid_step_kernel(Step s) {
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
        float& o = s.out[to * s.n_out + r];
        if constexpr (M == 1) o = s.down ? v[0][j] : activated(v[0][j], s.act);
        else if constexpr (F == QuantFormat::NVFP4) o = activated(v[0][j], v[1][j], s.act, reinterpret_cast<const float*>(item[0].blob + s.scales));
        else o = activated(v[0][j], v[1][j], s.act);
    }
}

template <QuantFormat F>
void launch(cudaStream_t s, Step p, const mx::Runs& r) {
    const auto runs = [&]<int J>(int n) {
        const auto blocks = [&](int rows, int of) { return dim3(static_cast<unsigned>((rows + of - 1) / of), static_cast<unsigned>(n)); };
        if (n <= 0) return;
        if constexpr (requires { row::Packed<F>::kEntries; }) {
            constexpr int kOf = kThreads / 4;
            if (p.up_from_gate) grid_step_kernel<F, 2, J><<<blocks(p.n_out, kOf), kThreads, 0, s>>>(p);
            else grid_step_kernel<F, 1, J><<<blocks(p.n_out, kOf), kThreads, 0, s>>>(p);
        } else {
            step_kernel<F, J><<<blocks(p.n_out * (p.up_from_gate ? 2 : 1), kRows), kThreads, 0, s>>>(p);
        }
        p.first += J * n;
    };
    runs.template operator()<4>(r.n4);
    runs.template operator()<2>(r.n2);
    runs.template operator()<1>(r.n1);
}

/// Values and bytes of a row's smallest part.
std::pair<int, int> block_of(QuantFormat f) {
    if (f == QuantFormat::F32) return {1, 4};
    if (f == QuantFormat::F16 || f == QuantFormat::BF16) return {1, 2};
    return {backend::lowbit::block_elems(f), backend::lowbit::block_bytes(f)};
}

bool launch(int type, cudaStream_t s, Step p, const mx::Runs& r) {
    const auto f = backend::quant_format_from_type(static_cast<uint16_t>(type));
    const auto [elems, bytes] = block_of(f);
    if (elems == 0 || p.cols % std::max(elems, 32) != 0) return false;
    p.row_bytes = static_cast<int64_t>(p.cols / elems) * bytes;
    switch (f) {
#define LAUNCH(F) \
    case QuantFormat::F: return launch<QuantFormat::F>(s, p, r), true;
        OLDGPU_ROW_FORMATS(LAUNCH)
#undef LAUNCH
        default: return false;
    }
}

__global__ void relu2_kernel(float* x, int64_t n, float cap) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float v = fmaxf(cap > 0.0f ? cap * tanhf(x[i] / cap) : x[i], 0.0f);
        x[i] = v * v;
    }
}

bool launched(const char* what, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) err = std::string(what) + ": " + cudaGetErrorString(e);
    return e == cudaSuccess;
}

bool row_format(int type) {
    switch (backend::quant_format_from_type(static_cast<uint16_t>(type))) {
#define KNOWN(F) case QuantFormat::F:
        OLDGPU_ROW_FORMATS(KNOWN)
#undef KNOWN
        return true;
        default: return false;
    }
}

}  // namespace

bool row_formats(int up_type, int down_type, bool gated) {
    if (up_type == kNvfp4 || down_type == kNvfp4) return gated && up_type == down_type;
    return row_format(up_type) && row_format(down_type);
}

size_t scale_tail(int up_type, int down_type) { return up_type == kNvfp4 && down_type == kNvfp4 ? 4 * sizeof(float) : 0; }

bool row_experts(cudaStream_t s, const ExpertShape& e, const ExpertLayer& l, ExpertActivation act, const mx::Item* items,
                 mx::Item* on_card, const mx::Runs& runs, const float* x, float* h, float* out, std::string& err) {
    const int n = runs.items();
    if (n <= 0) return true;
    if (!row_formats(l.up_type, l.down_type, e.gated)) return err = "experts of types " + std::to_string(l.up_type) + " and " + std::to_string(l.down_type) + " have no FP32 product", false;
    Step p{};
    p.act = act;
    if (n <= kItemsInLaunch) {
        std::copy_n(items, n, p.few);
    } else {
        if (on_card == nullptr) return err = "the experts' items: no room on the card for " + std::to_string(n), false;
        const cudaError_t e = cudaMemcpyAsync(on_card, items, static_cast<size_t>(n) * sizeof(mx::Item), cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) return err = std::string("the experts' items: ") + cudaGetErrorString(e), false;
        p.many = on_card;
    }
    p.scales = l.down_at + static_cast<size_t>(e.n_in) * (e.n_ff / backend::lowbit::block_elems(QuantFormat::NVFP4)) * backend::lowbit::block_bytes(QuantFormat::NVFP4);
    p.up_from_gate = e.gated ? l.up_at : 0, p.at = e.gated ? 0 : l.up_at, p.cols = e.n_in, p.n_out = e.n_ff, p.x = x, p.out = h;
    if (runs.n8 != 0 || !launch(l.up_type, s, p, runs)) return err = "experts of type " + std::to_string(l.up_type) + " or this width have no FP32 product", false;
    p.up_from_gate = 0, p.at = l.down_at, p.cols = e.n_ff, p.n_out = e.n_in, p.x = h, p.out = out, p.down = true;
    if (!launch(l.down_type, s, p, runs)) return err = "experts of type " + std::to_string(l.down_type) + " or this width have no FP32 product", false;
    return launched("the experts' products", err);
}

bool relu2_values(cudaStream_t s, float* x, int64_t n, float cap, std::string& err) {
    if (n > 0) relu2_kernel<<<static_cast<unsigned>(std::min<int64_t>((n + 255) / 256, 65535)), 256, 0, s>>>(x, n, cap);
    return launched("the experts' activation", err);
}

}  // namespace basalt::oldgpu
