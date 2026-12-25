// src/models/mistral5/oldgpu/expert_products.cpp - see expert_products.hpp.
#include "models/mistral5/oldgpu/expert_products.hpp"

#include "backend/common/mx_gemm.hpp"
#include "backend/common/weight_memory.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <algorithm>

namespace basalt::models::mistral5::oldgpu {
namespace mmq = prefill::mmq;
namespace mx = backend::mx;
using basalt::oldgpu::ExpertProduct, basalt::oldgpu::ExpertShape;

namespace {

constexpr int kMxfp4 = 39;

class Products final : public ExpertProduct {
public:
    Products(const ExpertShape& s, float cap) : s_(s), cap_(cap) {}
    ~Products() override {
        auto& mem = backend::WeightMemory::instance();
        for (void* p : {static_cast<void*>(items_d_), static_cast<void*>(hidden_), rounded_, static_cast<void*>(same_)})
            if (p != nullptr) mem.free(p);
        cudaFreeHost(items_h_);
        cudaFreeHost(tables_);
    }

    bool open(int most, int total, bool rounded, std::string& err) {
        auto& mem = backend::WeightMemory::instance();
        const size_t n = static_cast<size_t>(total) * sizeof(mx::Item);
        cudaError_t e = cudaHostAlloc(reinterpret_cast<void**>(&items_h_), n, cudaHostAllocDefault);
        if (e == cudaSuccess) e = mem.alloc(reinterpret_cast<void**>(&items_d_), n);
        if (e == cudaSuccess) e = mem.alloc(reinterpret_cast<void**>(&hidden_), static_cast<size_t>(most) * s_.n_ff * 4);
        if (e == cudaSuccess && rounded) {
            // a launch's tables: two pointers and a bound an expert and one more bound, two rows a pair
            const size_t bytes = static_cast<size_t>(total) * 8 + static_cast<size_t>(s_.n_expert) * (20 + 4 + 8);
            e = mem.alloc(&rounded_, mmq::q8_bytes(most, std::max(s_.n_in, s_.n_ff)));
            if (e == cudaSuccess) e = mem.alloc(reinterpret_cast<void**>(&same_), static_cast<size_t>(most) * 4);
            if (e == cudaSuccess) e = cudaHostAlloc(reinterpret_cast<void**>(&tables_), bytes, cudaHostAllocMapped);
        }
        if (e != cudaSuccess) return err = std::string("the experts' buffers: ") + cudaGetErrorString(e), false;
        if (!rounded) return true;
        mmq::iota(same_, most, nullptr);
        mmq::load(kMxfp4, s_.n_ff, true);
        mmq::load(kMxfp4, s_.n_in, true);
        products_ = std::make_unique<mmq::Context>();
        return true;
    }

    void begin() override { n_items_ = 0, used_ = 0; }

    bool exact(cudaStream_t s, const Launch& l, std::string& err) override {
        const std::vector<Work>& work = *l.work;
        std::vector<size_t> done(work.size(), 0);
        std::vector<int32_t> base(work.size(), 0);   // the expert's first pair among the work's
        for (size_t i = 1; i < work.size(); ++i) base[i] = base[i - 1] + static_cast<int32_t>(work[i - 1].pairs->size());
        const int first = n_items_;
        mx::Runs runs;
        for (const int len : {8, 4, 2, 1}) {
            int n = 0;
            for (size_t i = 0; i < work.size(); ++i) {
                const std::vector<int32_t>& p = *work[i].pairs;
                for (; p.size() - done[i] >= static_cast<size_t>(len); done[i] += static_cast<size_t>(len), ++n)
                    for (size_t j = done[i]; j < done[i] + static_cast<size_t>(len); ++j)
                        items_h_[n_items_++] = {work[i].blob, p[j] / s_.n_used, l.packed ? base[i] + static_cast<int32_t>(j) : p[j]};
            }
            (len == 8 ? runs.n8 : len == 4 ? runs.n4 : len == 2 ? runs.n2 : runs.n1) = n;
        }
        const cudaError_t e = cudaMemcpyAsync(items_d_ + first, items_h_ + first, static_cast<size_t>(n_items_ - first) * sizeof(mx::Item), cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) return err = std::string("the experts' items: ") + cudaGetErrorString(e), false;
        return mx::mxfp4_experts(s, items_d_ + first, runs, s_.n_in, s_.n_ff, cap_, l.x, hidden_, l.out, err);
    }

    bool rounded(cudaStream_t s, const Launch& l, std::string&) override {
        const std::vector<Work>& work = *l.work;
        if (work.empty()) return true;
        const size_t n = work.size();
        size_t pairs = 0, longest = 0;
        for (const Work& w : work) pairs += w.pairs->size(), longest = std::max(longest, w.pairs->size());
        used_ = (used_ + 7) / 8 * 8;
        auto** up = reinterpret_cast<const void**>(tables_ + used_);
        used_ += n * 16 + (n + 1) * 4 + pairs * 8;
        const void** down = up + n;
        auto* bounds = reinterpret_cast<int32_t*>(down + n);
        int32_t *from = bounds + n + 1, *to = from + pairs;
        const basalt::oldgpu::ExpertLayer& at = s_.layers[static_cast<size_t>(l.layer)];
        int32_t i = 0;
        for (size_t e = 0; e < n; ++e) {
            up[e] = work[e].blob + at.up_at;
            down[e] = work[e].blob + at.down_at;
            bounds[e] = i;
            for (const int32_t p : *work[e].pairs) from[i] = p / s_.n_used, to[i] = l.packed ? i : p, ++i;
        }
        bounds[n] = i;

        mmq::Product m;
        m.type = kMxfp4;
        m.n = static_cast<int>(n);
        m.xq = rounded_;
        m.bounds = bounds;
        m.total_rows = static_cast<int64_t>(pairs), m.max_rows = static_cast<int64_t>(longest);
        mmq::quantize(l.x, from, rounded_, kMxfp4, s_.n_in, s_.n_in, m.total_rows, s);
        m.w_rows = s_.n_ff, m.w_cols = s_.n_in, m.expert_bytes = at.down_at - at.up_at;
        m.w_ptrs = up;
        m.ids = same_, m.dst = hidden_, m.ld_dst = s_.n_ff;
        products_->run(m, s);
        relu2(hidden_, hidden_, m.total_rows * s_.n_ff, cap_, s);
        mmq::quantize(hidden_, nullptr, rounded_, kMxfp4, s_.n_ff, s_.n_ff, m.total_rows, s);
        m.w_rows = s_.n_in, m.w_cols = s_.n_ff, m.expert_bytes = at.bytes - at.down_at;
        m.w_ptrs = down;
        m.ids = to, m.dst = l.out, m.ld_dst = s_.n_in;
        products_->run(m, s);
        return true;
    }

private:
    const ExpertShape& s_;
    float cap_ = 0.0f;
    mx::Item *items_h_ = nullptr, *items_d_ = nullptr;
    int n_items_ = 0;
    float* hidden_ = nullptr;
    std::unique_ptr<mmq::Context> products_;
    void* rounded_ = nullptr;
    int32_t* same_ = nullptr;     ///< i at i
    uint8_t* tables_ = nullptr;   ///< page-locked; the card reads them in place: a copy would wait behind the experts on their way up
    size_t used_ = 0;
};

}  // namespace

Mxfp4Experts::Mxfp4Experts(const Geometry& g, const ExpertLayer* layers, int n) : cap_(g.clamp) {
    shape_.n_in = g.n_latent, shape_.n_ff = g.n_ff_exp, shape_.n_expert = g.n_expert, shape_.n_used = g.n_used;
    const size_t up = static_cast<size_t>(g.n_ff_exp) * mx::mxfp4_row_bytes(g.n_latent), down = static_cast<size_t>(g.n_latent) * mx::mxfp4_row_bytes(g.n_ff_exp);
    for (int i = 0; i < n; ++i) shape_.layers.push_back({kMxfp4, kMxfp4, layers[i].offset, std::max<size_t>(layers[i].blob_bytes, up + down), 0, up, 0});
}

bool Mxfp4Experts::rounds() const {
    int device = 0, major = 0, minor = 0;
    if (cudaGetDevice(&device) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess)
        return false;
    return mmq::built() && 10 * major + minor >= mmq::kLeastCc && mmq::read_past_bytes(kMxfp4, shape_.n_in) == 0 &&
           mmq::read_past_bytes(kMxfp4, shape_.n_ff) == 0 && mmq::fits(kMxfp4, shape_.n_ff) && mmq::fits(kMxfp4, shape_.n_in);
}

uint64_t Mxfp4Experts::bytes(int most, int total, bool rounded) const {
    const uint64_t n = static_cast<uint64_t>(most);
    return static_cast<uint64_t>(total) * sizeof(mx::Item) + n * static_cast<uint64_t>(shape_.n_ff) * 4 +
           (rounded ? mmq::q8_bytes(most, std::max(shape_.n_in, shape_.n_ff)) + n * 4 : 0);
}

std::unique_ptr<ExpertProduct> Mxfp4Experts::make(int most, int total, bool rounded, std::string& err) const {
    auto p = std::make_unique<Products>(shape_, cap_);
    return p->open(most, total, rounded, err) ? std::move(p) : nullptr;
}

bool Mxfp4Experts::on_cpu(const Host& h, std::string& err) const { return run_cpu(h, backend::ActivationKind::ReLU2, cap_, "mistral5", err); }

}  // namespace basalt::models::mistral5::oldgpu
