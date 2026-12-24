// src/models/mistral5/oldgpu/expert_side.cpp - see expert_side.hpp.
#include "models/mistral5/oldgpu/expert_side.hpp"

#include "backend/common/weight_memory.hpp"
#include "basalt/core/on_device.hpp"
#include "models/mistral5/oldgpu/kernels.hpp"

#include <algorithm>
#include <utility>

namespace basalt::models::mistral5::oldgpu {
namespace mx = backend::mx;

namespace {

bool good(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

}  // namespace

ExpertSide::~ExpertSide() {
    const core::OnDevice on(s_.device);
    if (s_.stream != nullptr) cudaStreamSynchronize(s_.stream);
    card.close();
    int8_.reset();
    cudaFreeHost(items_h_);
    cudaFreeHost(pair_of_);
    for (void* p : {static_cast<void*>(items_d_), static_cast<void*>(hidden_), static_cast<void*>(x_), static_cast<void*>(out_)})
        if (p != nullptr) backend::WeightMemory::instance().free(p);
    if (back_ev_ != nullptr) cudaEventDestroy(back_ev_);
    if (s_.helper && s_.stream != nullptr) cudaStreamDestroy(s_.stream);
}

uint64_t ExpertSide::bytes(const Setup& s) {
    const uint64_t rows = static_cast<uint64_t>(s.max_rows), pairs = rows * static_cast<uint64_t>(s.geo->n_used), most = static_cast<uint64_t>(most_items(s));
    const uint64_t in = static_cast<uint64_t>(s.geo->n_latent), ff = static_cast<uint64_t>(s.geo->n_ff_exp);
    return static_cast<uint64_t>(s.parts) * core::ExpertCard::part_bytes(s.blob_bytes) + pairs * sizeof(mx::Item) + most * ff * 4 +
           (s.helper ? (rows + most) * in * 4 : 0) + (s.int8 ? PromptExperts::bytes(*s.geo, most_items(s)) : 0);
}

bool ExpertSide::open(const Setup& s, std::string& err) {
    s_ = s;
    n_in_ = s.geo->n_latent, n_ff_ = s.geo->n_ff_exp, k_ = s.geo->n_used;
    const core::OnDevice on(s.device);
    if (s.helper) {
        s_.stream = nullptr;
        if (!good(cudaStreamCreateWithFlags(&s_.stream, cudaStreamNonBlocking), "the helper's stream", err)) return false;
    }
    auto& mem = backend::WeightMemory::instance();
    const size_t pairs = static_cast<size_t>(s.max_rows) * k_, most = static_cast<size_t>(most_items(s));
    const auto take = [&](auto*& p, size_t n, const char* what) { return good(mem.alloc(reinterpret_cast<void**>(&p), n * sizeof(*p)), what, err); };
    if (!card.open({s.device, s_.stream, s.blob_bytes, s.parts}, err) ||
        !good(cudaHostAlloc(reinterpret_cast<void**>(&items_h_), pairs * sizeof(mx::Item), cudaHostAllocDefault), "the experts' items", err) ||
        !take(items_d_, pairs, "the experts' items") || !take(hidden_, most * n_ff_, "the experts' hidden rows"))
        return false;
    if (s.helper && (!take(x_, static_cast<size_t>(s.max_rows) * n_in_, "the helper's rows") || !take(out_, most * n_in_, "the helper's results") ||
                     !good(cudaHostAlloc(reinterpret_cast<void**>(&pair_of_), pairs * sizeof(int32_t), cudaHostAllocMapped), "the helper's pairs", err) ||
                     !good(cudaEventCreateWithFlags(&back_ev_, cudaEventDisableTiming), "an event", err)))
        return false;
    if (!s.int8) return true;
    int8_ = std::make_unique<PromptExperts>();
    return int8_->open(*s.geo, static_cast<int>(most), static_cast<int>(pairs), err);
}

void ExpertSide::begin() {
    n_items_ = n_back_ = 0;
    has_x_ = false;
    if (int8_) int8_->begin();
}

mx::Runs ExpertSide::append(const std::vector<Group>& g, size_t from, size_t to, const std::vector<const uint8_t*>& blobs) {
    mx::Runs runs;
    std::vector<size_t> done(to - from, 0);
    const int first = n_items_;
    for (const int len : {8, 4, 2, 1}) {
        int n = 0;
        for (size_t i = from; i < to; ++i) {
            const std::vector<int32_t>& p = g[i].pairs;
            size_t& at = done[i - from];
            for (; p.size() - at >= static_cast<size_t>(len); at += static_cast<size_t>(len), ++n)
                for (int j = 0; j < len; ++j) {
                    const int32_t pair = p[at + static_cast<size_t>(j)];
                    if (s_.helper) pair_of_[n_back_ + n_items_ - first] = pair;
                    items_h_[n_items_] = {blobs[i], pair / k_, s_.helper ? n_items_ - first : pair};
                    ++n_items_;
                }
        }
        (len == 8 ? runs.n8 : len == 4 ? runs.n4 : len == 2 ? runs.n2 : runs.n1) = n;
    }
    return runs;
}

bool ExpertSide::launch(const Rows& r, const std::vector<Group>& g, const std::vector<const uint8_t*>& blobs, std::string& err) {
    if (g.empty()) return true;
    const core::OnDevice on(s_.device);
    const float* x = s_.helper ? x_ : r.x;
    float* out = s_.helper ? out_ : r.out;
    if (s_.helper && !std::exchange(has_x_, true)) move_rows(r.host_x, x_, nullptr, r.rows, n_in_, s_.stream);
    for (size_t from = 0; from < g.size();) {
        size_t to = from, pairs = 0;
        while (to < g.size() && (to == from || pairs + g[to].pairs.size() <= static_cast<size_t>(most_items(s_)))) pairs += g[to++].pairs.size();
        if (r.rounded) {
            std::vector<PromptExperts::Work> work;
            int at = n_back_;
            for (; from < to; ++from) {
                work.push_back({blobs[from], &g[from].pairs});
                if (s_.helper)
                    for (const int32_t p : g[from].pairs) pair_of_[at++] = p;
            }
            if (!int8_->run(s_.stream, work, x, hidden_, out, s_.helper, err)) return false;
        } else {
            const int first = n_items_;
            const mx::Runs runs = append(g, from, to, blobs);
            if (!good(cudaMemcpyAsync(items_d_ + first, items_h_ + first, pairs * sizeof(mx::Item), cudaMemcpyHostToDevice, s_.stream), "the experts' items", err) ||
                !mx::mxfp4_experts(s_.stream, items_d_ + first, runs, n_in_, n_ff_, s_.geo->clamp, x, hidden_, out, err))
                return false;
            from = to;
        }
        if (!s_.helper) continue;
        move_rows(out_, r.host_out, pair_of_ + n_back_, static_cast<int>(pairs), n_in_, s_.stream);
        n_back_ += static_cast<int>(pairs);
    }
    return true;
}

bool ExpertSide::returned(cudaStream_t reader, std::string& err) {
    return n_back_ == 0 || (good(cudaEventRecord(back_ev_, s_.stream), "the helper's results", err) &&
                            good(cudaStreamWaitEvent(reader, back_ev_, 0), "the helper's results", err));
}

}  // namespace basalt::models::mistral5::oldgpu
