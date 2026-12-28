// src/oldgpu/row_experts.cu - the products of row_experts.hpp, in the arithmetic of backend/common/expert_math.hpp.
#include "oldgpu/row_steps.cuh"

namespace basalt::oldgpu {
namespace {

constexpr int kNvfp4 = static_cast<int>(QuantFormat::NVFP4);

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
        OLDGPU_PLAIN_ROW_FORMATS(LAUNCH)
#undef LAUNCH
        default: return launch_fp(f, s, p, r);
    }
}

// a row of gu: n_ff gate values, then n_ff up values
__global__ void gated_kernel(const float* __restrict__ gu, float* __restrict__ h, int64_t n, int64_t n_ff, ExpertActivation act) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float* row = gu + i / n_ff * 2 * n_ff;
        h[i] = activated(row[i % n_ff], row[n_ff + i % n_ff], act);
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

size_t scale_tail(int up_type, int down_type) { return up_type == kNvfp4 && down_type == kNvfp4 ? 4 * sizeof(float) : 0; }

namespace {

/// The first product and the activation of row_experts' items, which has some; `p` is then ready for the second.
bool hidden(cudaStream_t s, const ExpertShape& e, const ExpertLayer& l, ExpertActivation act, const mx::Item* items, mx::Item* on_card, const mx::Runs& runs,
            const float* x, float* h, Step& p, std::string& err) {
    const int n = runs.items();
    if (err = experts_refused(l.up_type, l.down_type, e.gated); !err.empty()) return false;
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
    return true;
}

}  // namespace

bool row_hidden(cudaStream_t s, const ExpertShape& e, const ExpertLayer& l, ExpertActivation act, const mx::Item* items, mx::Item* on_card, const mx::Runs& runs,
                const float* x, float* h, std::string& err) {
    Step p{};
    return runs.items() <= 0 || (hidden(s, e, l, act, items, on_card, runs, x, h, p, err) && launched("the experts' first products", err));
}

bool row_experts(cudaStream_t s, const ExpertShape& e, const ExpertLayer& l, ExpertActivation act, const mx::Item* items,
                 mx::Item* on_card, const mx::Runs& runs, const float* x, float* h, float* out, std::string& err) {
    if (runs.items() <= 0) return true;
    Step p{};
    if (!hidden(s, e, l, act, items, on_card, runs, x, h, p, err)) return false;
    p.up_from_gate = 0, p.at = l.down_at, p.cols = e.n_ff, p.n_out = e.n_in, p.x = h, p.out = out, p.down = true;
    if (!launch(l.down_type, s, p, runs)) return err = "experts of type " + std::to_string(l.down_type) + " or this width have no FP32 product", false;
    return launched("the experts' products", err);
}

bool gated_values(cudaStream_t s, const float* gu, float* h, int64_t rows, int64_t n_ff, ExpertActivation act, std::string& err) {
    const int64_t n = rows * n_ff;
    if (n > 0) gated_kernel<<<static_cast<unsigned>(std::min<int64_t>((n + 255) / 256, 65535)), 256, 0, s>>>(gu, h, n, n_ff, act);
    return launched("the experts' activation", err);
}

bool relu2_values(cudaStream_t s, float* x, int64_t n, float cap, std::string& err) {
    if (n > 0) relu2_kernel<<<static_cast<unsigned>(std::min<int64_t>((n + 255) / 256, 65535)), 256, 0, s>>>(x, n, cap);
    return launched("the experts' activation", err);
}

}  // namespace basalt::oldgpu
