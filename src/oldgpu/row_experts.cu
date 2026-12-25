// src/oldgpu/row_experts.cu - the products of row_experts.hpp, in the arithmetic of backend/common/expert_math.hpp.
#include "oldgpu/row_experts.hpp"

#include "backend/common/expert_math.hpp"
#include "oldgpu/row_formats.cuh"

#include <algorithm>

namespace basalt::oldgpu {
namespace {

namespace mx = backend::mx;
namespace em = backend::expert_math;
using backend::QuantFormat;

constexpr int kThreads = 128, kRows = kThreads / row::kRowThreads;   ///< of a block

/// One matrix of every expert of a launch.
struct Step {
    const mx::Item* items;
    int first;                    ///< item of the launch's first run
    size_t at, up_from_gate;      ///< the matrix in an expert; a gated one's up rows after its gate rows, else 0
    int64_t row_bytes;
    int cols, n_out;
    const float* x;
    float* out;
    bool down;                    ///< x by item and out by the item's dst; else x by the item's row and out, activated, by item
    ExpertActivation act;
};

__device__ __forceinline__ float activated(float v, const ExpertActivation& a) {
    if (a.up_softcap > 0.0f) return em::relu2_capped(v, a.up_softcap);
    const float r = v > 0.0f ? v : 0.0f;
    return r * r;
}
__device__ __forceinline__ float activated(float g, float u, const ExpertActivation& a) {
    return a.gate_softcap > 0.0f ? em::swiglu_softcapped(g, u, a.gate_softcap, a.up_softcap) : em::silu(g) * u;
}

/// J rows of one expert. Eight threads own a matrix row; a gated expert's gate row and its up row are neighbours.
template <QuantFormat F, int J>
__global__ void step_kernel(Step s) {
    const int t = threadIdx.x, group = static_cast<int>(blockIdx.x) * kRows + t / row::kRowThreads, i = s.first + static_cast<int>(blockIdx.y) * J;
    const bool gated = s.up_from_gate != 0, up = gated && (group & 1);
    const int r = gated ? group >> 1 : group;
    const bool live = r < s.n_out;
    const uint8_t* w = s.items[i].blob + s.at + (up ? s.up_from_gate : 0) + (live ? r : 0) * s.row_bytes;
    const float* x[J];
#pragma unroll
    for (int j = 0; j < J; ++j) x[j] = s.x + static_cast<size_t>(s.down ? i + j : s.items[i + j].row) * s.cols;
    float v[J];
    row::dot<F, true>(w, x, s.cols, v);
    const bool lead = live && t % row::kRowThreads == 0 && !up;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const float other = __shfl_down_sync(0xffffffffu, v[j], row::kRowThreads);
        if (!lead) continue;
        const size_t to = s.down ? s.items[i + j].dst : i + j;
        s.out[to * s.n_out + r] = s.down ? v[j] : gated ? activated(v[j], other, s.act) : activated(v[j], s.act);
    }
}

template <QuantFormat F>
void launch(cudaStream_t s, Step p, const mx::Runs& r) {
    const unsigned blocks = static_cast<unsigned>((p.n_out * (p.up_from_gate ? 2 : 1) + kRows - 1) / kRows);
    if (r.n4 > 0) step_kernel<F, 4><<<dim3(blocks, r.n4), kThreads, 0, s>>>(p);
    p.first += 4 * r.n4;
    if (r.n2 > 0) step_kernel<F, 2><<<dim3(blocks, r.n2), kThreads, 0, s>>>(p);
    p.first += 2 * r.n2;
    if (r.n1 > 0) step_kernel<F, 1><<<dim3(blocks, r.n1), kThreads, 0, s>>>(p);
}

bool launch(int type, cudaStream_t s, Step p, const mx::Runs& r) {
    const auto f = backend::quant_format_from_type(static_cast<uint16_t>(type));
    const int elems = backend::lowbit::block_elems(f);
    if (elems == 0 || p.cols % std::max(elems, 32) != 0) return false;
    p.row_bytes = static_cast<int64_t>(p.cols / elems) * backend::lowbit::block_bytes(f);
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

}  // namespace

bool row_format(int type) {
    switch (backend::quant_format_from_type(static_cast<uint16_t>(type))) {
#define KNOWN(F) case QuantFormat::F:
        OLDGPU_ROW_FORMATS(KNOWN)
#undef KNOWN
        return true;
        default: return false;
    }
}

bool row_experts(cudaStream_t s, const ExpertShape& e, const ExpertLayer& l, ExpertActivation act, const mx::Item* items,
                 const mx::Runs& runs, const float* x, float* h, float* out, std::string& err) {
    if (runs.items() <= 0) return true;
    Step p{};
    p.items = items, p.act = act;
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
