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
    for (cudaStream_t s : {s_.stream, back_stream_, landing_stream_})
        if (s != nullptr) cudaStreamSynchronize(s);
    card.close();
    product_.reset();
    cudaFreeHost(pair_of_);
    for (void* p : {static_cast<void*>(x_), static_cast<void*>(outs_[0].rows), static_cast<void*>(outs_[1].rows)})
        if (p != nullptr) backend::WeightMemory::instance().free(p);
    for (cudaEvent_t e : {outs_[0].full, outs_[0].left, outs_[1].full, outs_[1].left, back_ev_, landed_ev_})
        if (e != nullptr) cudaEventDestroy(e);
    for (cudaStream_t s : {s_.helper ? s_.stream : nullptr, back_stream_, landing_stream_})
        if (s != nullptr) cudaStreamDestroy(s);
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
           (s.helper ? (rows + kOuts * most) * static_cast<uint64_t>(e.n_in) * 4 : 0);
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
    if (s.helper) {
        const auto event = [&](cudaEvent_t& e) { return good(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "an event", err); };
        const auto stream = [&](cudaStream_t& c) { return good(cudaStreamCreateWithFlags(&c, cudaStreamNonBlocking), "a stream", err); };
        for (Out& o : outs_)
            if (!take(o.rows, most * n_in_, "the helper's results") || !event(o.full) || !event(o.left)) return false;
        if (!take(x_, static_cast<size_t>(s.max_rows) * n_in_, "the helper's rows") || !event(back_ev_) || !stream(back_stream_) ||
            !good(cudaHostAlloc(reinterpret_cast<void**>(&pair_of_), pairs * sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable), "the helper's pairs", err))
            return false;
        const core::OnDevice reader(s.reader);
        if (!event(landed_ev_) || !stream(landing_stream_)) return false;
    }
    product_ = s.model->make(static_cast<int>(most), static_cast<int>(pairs), s.rounds, err);
    return product_ != nullptr;
}

void ExpertSide::begin() {
    n_back_ = 0;
    has_x_ = landing_ = false;
    product_->begin();
}

bool ExpertSide::launch(const Rows& r, const std::vector<Group>& g, const std::vector<const uint8_t*>& blobs, std::string& err) {
    if (g.empty()) return true;
    const core::OnDevice on(s_.device);
    if (s_.helper && !std::exchange(has_x_, true)) move_rows(r.host_x, x_, nullptr, r.rows, n_in_, s_.stream);
    const bool lands = s_.helper && r.alone;
    const size_t most = static_cast<size_t>(most_pairs(s_));
    std::vector<ExpertProduct::Work> work;
    ExpertProduct::Launch l;
    l.layer = r.layer, l.work = &work, l.packed = s_.helper, l.ram_form = card.ram_form();
    l.x = s_.helper ? x_ : r.x;
    for (size_t at = 0; at < g.size();) {
        Out& o = outs_[lands ? next_out_++ % kOuts : 0];
        l.out = s_.helper ? o.rows : r.out;
        if (lands && !good(cudaStreamWaitEvent(s_.stream, o.left, 0), "the helper's results", err)) return false;
        size_t pairs = 0;
        for (work.clear(); at < g.size() && (work.empty() || pairs + g[at].pairs.size() <= most); ++at) {
            work.push_back({blobs[at], &g[at].pairs});
            if (s_.helper) std::copy(g[at].pairs.begin(), g[at].pairs.end(), pair_of_ + static_cast<size_t>(n_back_) + pairs);
            pairs += g[at].pairs.size();
        }
        if (!(r.rounded ? product_->rounded(s_.stream, l, err) : product_->exact(s_.stream, l, err))) return false;
        if (!s_.helper) continue;
        if (!lands) move_rows(o.rows, r.host_out, pair_of_ + n_back_, static_cast<int>(pairs), n_in_, s_.stream);
        else if (!send_back(r, o, static_cast<int>(pairs), err)) return false;
        n_back_ += static_cast<int>(pairs);
    }
    return true;
}

bool ExpertSide::beside_begin(const Rows& r, const std::vector<Group>& g, const std::vector<const uint8_t*>& blobs, std::string& err) {
    const core::OnDevice on(s_.device);
    std::vector<ExpertProduct::Work> work;
    for (size_t i = 0; i < g.size(); ++i) work.push_back({blobs[i], &g[i].pairs});
    ExpertProduct::Launch l;
    l.layer = r.layer, l.work = &work, l.x = r.x, l.out = r.out;
    l.ram_form = s_.model->ram_form(r.layer) != nullptr;   // as RAM holds them
    return product_->beside_begin(s_.stream, l, err);
}

bool ExpertSide::beside_end(double& cpu_us, double& steps_us, std::string& err) {
    const core::OnDevice on(s_.device);
    return product_->beside_end(s_.stream, cpu_us, steps_us, err);
}

bool ExpertSide::send_back(const Rows& r, Out& o, int pairs, std::string& err) {
    const char* what = "the helper's results";
    float* host = r.host_out + static_cast<size_t>(n_back_) * n_in_;
    if (!good(cudaEventRecord(o.full, s_.stream), what, err) || !good(cudaStreamWaitEvent(back_stream_, o.full, 0), what, err) ||
        !good(cudaMemcpyAsync(host, o.rows, static_cast<size_t>(pairs) * n_in_ * 4, cudaMemcpyDeviceToHost, back_stream_), what, err) ||
        !good(cudaEventRecord(o.left, back_stream_), what, err) || !good(cudaStreamWaitEvent(landing_stream_, o.left, 0), what, err))
        return false;
    const core::OnDevice reader(s_.reader);
    land_rows(host, r.out, pair_of_ + n_back_, pairs, n_in_, landing_stream_);
    return landing_ = true;
}

bool ExpertSide::returned(cudaStream_t reader, std::string& err) {
    if (n_back_ == 0) return true;
    const cudaEvent_t e = landing_ ? landed_ev_ : back_ev_;
    return good(cudaEventRecord(e, landing_ ? landing_stream_ : s_.stream), "the helper's results", err) &&
           good(cudaStreamWaitEvent(reader, e, 0), "the helper's results", err);
}

}  // namespace basalt::oldgpu
