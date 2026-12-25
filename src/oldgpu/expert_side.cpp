// src/oldgpu/expert_side.cpp - see expert_side.hpp.
#include "oldgpu/expert_side.hpp"

#include "backend/common/weight_memory.hpp"
#include "basalt/core/on_device.hpp"
#include "oldgpu/rows.hpp"

#include <algorithm>
#include <utility>

namespace basalt::oldgpu {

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
    product_.reset();
    cudaFreeHost(pair_of_);
    for (void* p : {static_cast<void*>(x_), static_cast<void*>(out_)})
        if (p != nullptr) backend::WeightMemory::instance().free(p);
    if (back_ev_ != nullptr) cudaEventDestroy(back_ev_);
    if (s_.helper && s_.stream != nullptr) cudaStreamDestroy(s_.stream);
}

size_t ExpertSide::part(const Setup& s) {
    std::vector<size_t> n;
    for (const ExpertLayer& l : s.model->shape().layers) n.push_back(core::ExpertCard::stride({l.bytes, l.tail}));
    std::nth_element(n.begin(), n.begin() + std::ssize(n) / 2, n.end());
    return std::max(core::ExpertCard::kPartExperts * n[n.size() / 2], room(s));
}

uint64_t ExpertSide::bytes(const Setup& s) {
    const ExpertShape& e = s.model->shape();
    const uint64_t rows = static_cast<uint64_t>(s.max_rows), most = static_cast<uint64_t>(most_pairs(s));
    return core::ExpertCard::ring_bytes(s.parts, part(s)) + 2 * scratch(s) + s.model->bytes(most_pairs(s), s.max_rows * e.n_used, s.rounds) +
           (s.helper ? (rows + most) * static_cast<uint64_t>(e.n_in) * 4 : 0);
}

bool ExpertSide::open(const Setup& s, std::string& err) {
    s_ = s;
    n_in_ = s.model->shape().n_in;
    const core::OnDevice on(s.device);
    if (s.helper) {
        s_.stream = nullptr;
        if (!good(cudaStreamCreateWithFlags(&s_.stream, cudaStreamNonBlocking), "the helper's stream", err)) return false;
    }
    auto& mem = backend::WeightMemory::instance();
    const size_t pairs = static_cast<size_t>(s.max_rows) * static_cast<size_t>(s.model->shape().n_used), most = static_cast<size_t>(most_pairs(s));
    const auto take = [&](auto*& p, size_t n, const char* what) { return good(mem.alloc(reinterpret_cast<void**>(&p), n * sizeof(*p)), what, err); };
    if (!card.open({s.device, s_.stream, room(s), s.parts, part(s), scratch(s)}, err)) return false;
    if (s.helper && (!take(x_, static_cast<size_t>(s.max_rows) * n_in_, "the helper's rows") || !take(out_, most * n_in_, "the helper's results") ||
                     !good(cudaHostAlloc(reinterpret_cast<void**>(&pair_of_), pairs * sizeof(int32_t), cudaHostAllocMapped), "the helper's pairs", err) ||
                     !good(cudaEventCreateWithFlags(&back_ev_, cudaEventDisableTiming), "an event", err)))
        return false;
    product_ = s.model->make(static_cast<int>(most), static_cast<int>(pairs), s.rounds, err);
    return product_ != nullptr;
}

void ExpertSide::begin() {
    n_back_ = 0;
    has_x_ = false;
    product_->begin();
}

bool ExpertSide::launch(const Rows& r, const std::vector<Group>& g, const std::vector<const uint8_t*>& blobs, std::string& err) {
    if (g.empty()) return true;
    const core::OnDevice on(s_.device);
    if (s_.helper && !std::exchange(has_x_, true)) move_rows(r.host_x, x_, nullptr, r.rows, n_in_, s_.stream);
    const size_t most = static_cast<size_t>(most_pairs(s_));
    std::vector<ExpertProduct::Work> work;
    ExpertProduct::Launch l;
    l.layer = r.layer, l.work = &work, l.packed = s_.helper, l.ram_form = card.ram_form();
    l.x = s_.helper ? x_ : r.x, l.out = s_.helper ? out_ : r.out;
    for (size_t at = 0; at < g.size();) {
        size_t pairs = 0;
        for (work.clear(); at < g.size() && (work.empty() || pairs + g[at].pairs.size() <= most); ++at) {
            work.push_back({blobs[at], &g[at].pairs});
            if (s_.helper) std::copy(g[at].pairs.begin(), g[at].pairs.end(), pair_of_ + static_cast<size_t>(n_back_) + pairs);
            pairs += g[at].pairs.size();
        }
        if (!(r.rounded ? product_->rounded(s_.stream, l, err) : product_->exact(s_.stream, l, err))) return false;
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

}  // namespace basalt::oldgpu
