// src/models/mistral5/oldgpu/prompt_experts.cpp - see prompt_experts.hpp.
#include "models/mistral5/oldgpu/prompt_experts.hpp"

#include "backend/common/mx_gemm.hpp"
#include "backend/common/weight_memory.hpp"

#include <algorithm>

namespace basalt::models::mistral5::oldgpu {
namespace mmq = prefill::mmq;

namespace {
constexpr int kMxfp4 = 39;
}

PromptExperts::~PromptExperts() {
    auto& mem = backend::WeightMemory::instance();
    for (void* p : {rounded_, static_cast<void*>(same_), static_cast<void*>(tables_d_)})
        if (p != nullptr) mem.free(p);
    cudaFreeHost(tables_h_);
}

bool PromptExperts::covers(const Geometry& g) {
    int device = 0, major = 0, minor = 0;
    if (cudaGetDevice(&device) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess)
        return false;
    return mmq::built() && 10 * major + minor >= mmq::kLeastCc && mmq::read_past_bytes(kMxfp4, g.n_latent) == 0 &&
           mmq::read_past_bytes(kMxfp4, g.n_ff_exp) == 0 && mmq::fits(kMxfp4, g.n_ff_exp) && mmq::fits(kMxfp4, g.n_latent);
}

bool PromptExperts::open(const Geometry& g, int most, int total, std::string& err) {
    n_in_ = g.n_latent, n_ff_ = g.n_ff_exp, k_ = g.n_used, cap_ = g.clamp;
    // a launch's tables: two pointers and a bound an expert and one more bound, two rows a pair
    const size_t bytes = static_cast<size_t>(total) * 8 + static_cast<size_t>(g.n_expert) * (20 + 4 + 8);
    auto& mem = backend::WeightMemory::instance();
    cudaError_t e = mem.alloc(&rounded_, mmq::q8_bytes(most, std::max(n_in_, n_ff_)));
    if (e == cudaSuccess) e = mem.alloc(reinterpret_cast<void**>(&same_), static_cast<size_t>(most) * 4);
    if (e == cudaSuccess) e = mem.alloc(reinterpret_cast<void**>(&tables_d_), bytes);
    if (e == cudaSuccess) e = cudaHostAlloc(reinterpret_cast<void**>(&tables_h_), bytes, cudaHostAllocDefault);
    if (e != cudaSuccess) return err = std::string("the int8 experts' buffers: ") + cudaGetErrorString(e), false;
    mmq::iota(same_, most, nullptr);
    mmq::load(kMxfp4, n_ff_, true);
    mmq::load(kMxfp4, n_in_, true);
    products_ = std::make_unique<mmq::Context>();
    return true;
}

bool PromptExperts::run(cudaStream_t s, const std::vector<Work>& work, const float* x, float* hidden, float* out, std::string& err) {
    if (work.empty()) return true;
    const size_t n = work.size();
    size_t pairs = 0, longest = 0;
    for (const Work& w : work) pairs += w.pairs->size(), longest = std::max(longest, w.pairs->size());
    used_ = (used_ + 7) / 8 * 8;
    const size_t at = used_, bytes = n * 16 + (n + 1) * 4 + pairs * 8;
    used_ += bytes;
    auto** up = reinterpret_cast<const void**>(tables_h_ + at);
    const void** down = up + n;
    auto* bounds = reinterpret_cast<int32_t*>(down + n);
    int32_t *from = bounds + n + 1, *to = from + pairs;
    const size_t up_bytes = static_cast<size_t>(n_ff_) * backend::mx::mxfp4_row_bytes(n_in_);
    int32_t i = 0;
    for (size_t e = 0; e < n; ++e) {
        up[e] = work[e].blob;
        down[e] = work[e].blob + up_bytes;
        bounds[e] = i;
        for (const int32_t p : *work[e].pairs) from[i] = p / k_, to[i++] = p;
    }
    bounds[n] = i;
    if (const cudaError_t e = cudaMemcpyAsync(tables_d_ + at, tables_h_ + at, bytes, cudaMemcpyHostToDevice, s); e != cudaSuccess)
        return err = std::string("the int8 experts' tables: ") + cudaGetErrorString(e), false;
    const auto card = [&](const auto* host) { return reinterpret_cast<decltype(host)>(tables_d_ + (reinterpret_cast<const uint8_t*>(host) - tables_h_)); };

    mmq::Product m;
    m.type = kMxfp4;
    m.n = static_cast<int>(n);
    m.xq = rounded_;
    m.bounds = card(static_cast<const int32_t*>(bounds));
    m.total_rows = static_cast<int64_t>(pairs), m.max_rows = static_cast<int64_t>(longest);
    mmq::quantize(x, card(static_cast<const int32_t*>(from)), rounded_, kMxfp4, n_in_, n_in_, m.total_rows, s);
    m.w_rows = n_ff_, m.w_cols = n_in_, m.expert_bytes = up_bytes;
    m.w_ptrs = card(static_cast<const void* const*>(up));
    m.ids = same_, m.dst = hidden, m.ld_dst = n_ff_;
    products_->run(m, s);
    relu2(hidden, hidden, m.total_rows * n_ff_, cap_, s);
    mmq::quantize(hidden, nullptr, rounded_, kMxfp4, n_ff_, n_ff_, m.total_rows, s);
    m.w_rows = n_in_, m.w_cols = n_ff_, m.expert_bytes = static_cast<size_t>(n_in_) * backend::mx::mxfp4_row_bytes(n_ff_);
    m.w_ptrs = card(static_cast<const void* const*>(down));
    m.ids = card(static_cast<const int32_t*>(to)), m.dst = out, m.ld_dst = n_in_;
    products_->run(m, s);
    return true;
}

}  // namespace basalt::models::mistral5::oldgpu
