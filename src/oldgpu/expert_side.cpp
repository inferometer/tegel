// src/oldgpu/expert_side.cpp - see expert_side.hpp.
#include "oldgpu/expert_side.hpp"

#include "backend/common/weight_memory.hpp"
#include "basalt/core/device.hpp"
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
    clock.close();
    own_.product.reset(), lent_.product.reset();
    cudaFreeHost(pair_of_);
    if (helper_mem_ != nullptr) backend::WeightMemory::instance().free(helper_mem_);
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

uint64_t ExpertSide::buffer_bytes(const Setup& s, int rows) {
    return s.model->bytes(most_pairs(s, rows), rows * s.model->shape().n_used, s.rounds) + (s.helper ? (helper_floats(s, rows) * 4 + 255) / 256 * 256 : 0);
}
uint64_t ExpertSide::bytes(const Setup& s) { return core::ExpertCard::ring_bytes(own_parts(s), part(s)) + 4 * scratch(s) + buffer_bytes(s, s.own_rows); }
uint64_t ExpertSide::lent_bytes(const Setup& s) {
    return s.own_rows < s.max_rows ? buffer_bytes(s, s.max_rows) + static_cast<uint64_t>(more_parts(s)) * part(s) + core::ExpertCache::kReadPast : 0;
}

/// Buffers for chunks of up to `rows` rows, at `at` or in memory of their own.
bool ExpertSide::make(Buffers& b, int rows, uint8_t* at, std::string& err) {
    b.most = most_pairs(s_, rows);
    if (s_.helper) {
        const size_t floats = static_cast<size_t>(helper_floats(s_, rows)), most = static_cast<size_t>(b.most) * n_in_;
        if (at == nullptr) {
            if (!good(backend::WeightMemory::instance().alloc(reinterpret_cast<void**>(&helper_mem_), floats * 4), "the helper's rows and results", err)) return false;
            b.x = helper_mem_;
        } else {
            b.x = reinterpret_cast<float*>(at);
            at += (floats * 4 + 255) / 256 * 256;
        }
        for (int i = 0; i < kOuts; ++i) b.out[i] = b.x + static_cast<size_t>(rows) * n_in_ + static_cast<size_t>(i) * most;
    }
    b.product = s_.model->make(b.most, rows * s_.model->shape().n_used, s_.rounds, at, err);
    return b.product != nullptr;
}

bool ExpertSide::lend(uint8_t* at, std::string& err) {
    const core::OnDevice on(s_.device);
    // the ring's parts first, the last in memory first in the ring: a shorter chunk has fewer of them, and what it borrows
    // is the end of the memory
    for (int i = more_parts(s_) - 1; i >= 0; --i)
        if (!card.more_parts(at + static_cast<size_t>(i) * part(s_), 1, err)) return false;
    return make(lent_, s_.max_rows, at + static_cast<size_t>(more_parts(s_)) * part(s_), err);
}

ExpertSide::Loan ExpertSide::loan(const Setup& s, uint64_t owner_most, uint64_t owner_bytes, int parts) {
    const int more = more_parts(s);
    Loan l;
    l.parts = parts < 0 ? more : std::min(parts, more);
    l.ring = owner_most + static_cast<uint64_t>(more - l.parts) * part(s);
    l.begin = l.ring - std::min(owner_bytes, owner_most);
    l.buffers = owner_most + static_cast<uint64_t>(more) * part(s);
    return l;
}

bool ExpertSide::use_lent(int parts, std::string& err) {
    const core::OnDevice on(s_.device);
    for (cudaStream_t s : {s_.stream, back_stream_, landing_stream_})
        if (s != nullptr && !good(cudaStreamSynchronize(s), "the experts' work", err)) return false;
    now_ = parts >= 0 ? &lent_ : &own_;
    return card.use_more(std::max(parts, 0), err);
}

bool ExpertSide::open(const Setup& s, std::string& err) {
    s_ = s;
    n_in_ = s.model->shape().n_in;
    const core::OnDevice on(s.device);
    if (s.helper) {
        s_.stream = nullptr;
        if (!good(cudaStreamCreateWithFlags(&s_.stream, cudaStreamNonBlocking), "the helper's stream", err)) return false;
    }
    const size_t pairs = static_cast<size_t>(s.max_rows) * static_cast<size_t>(s.model->shape().n_used);
    // An arrival in the other form than its part's: a card without tensor cores turns it on its way in, the others behind
    // its copy.  Measured, the reason not separated: a GTX 1080 (x8 link) read 8,000 tokens of a squared-ReLU model in
    // 11.4 s on the way in and 12.3 s behind; an RTX 3070 with an RTX 2070 SUPER as helper read 2,000 new tokens of a
    // larger one in 1.68 s on the way in and 1.62 s behind, and on the way in a split of the two read 3,000 tokens 3 %
    // slower than without a form per place.
    if (!card.open({s.device, s_.stream, room(s), own_parts(s), part(s), scratch(s), !core::device_tensor_cores(s.device), s.model->ram_form_on_card()}, err)) return false;
    if (s.helper) {
        const auto event = [&](cudaEvent_t& e) { return good(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "an event", err); };
        const auto stream = [&](cudaStream_t& c) { return good(cudaStreamCreateWithFlags(&c, cudaStreamNonBlocking), "a stream", err); };
        for (Out& o : outs_)
            if (!event(o.full) || !event(o.left)) return false;
        if (!event(back_ev_) || !stream(back_stream_) ||
            !good(cudaHostAlloc(reinterpret_cast<void**>(&pair_of_), pairs * sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable), "the helper's pairs", err))
            return false;
        const core::OnDevice reader(s.reader);
        if (!event(landed_ev_) || !stream(landing_stream_)) return false;
    }
    return make(own_, s.own_rows, nullptr, err);
}

void ExpertSide::begin() {
    n_back_ = 0;
    has_x_ = landing_ = false;
    now_->product->begin();
}

bool ExpertSide::launch(const Rows& r, const std::vector<Group>& g, const std::vector<const uint8_t*>& blobs, bool ram_form, std::string& err) {
    if (g.empty()) return true;
    const core::OnDevice on(s_.device);
    if (s_.helper && !std::exchange(has_x_, true)) move_rows(r.host_x, now_->x, nullptr, r.rows, n_in_, s_.stream);
    const bool lands = s_.helper && r.alone;
    const size_t most = static_cast<size_t>(now_->most);
    std::vector<ExpertProduct::Work> work;
    ExpertProduct::Launch l;
    l.layer = r.layer, l.work = &work, l.packed = s_.helper, l.ram_form = ram_form;
    l.x = s_.helper ? now_->x : r.x;
    size_t all = 0;
    for (const Group& group : g) all += group.pairs.size();
    // rounding a row costs about as much as copying it rounded twice: once for all pays from two pairs a row on
    if (r.rounded && all >= 2 * static_cast<size_t>(r.rows)) l.rows = r.rows;
    for (size_t at = 0; at < g.size();) {
        const unsigned o = lands ? next_out_++ % kOuts : 0;
        l.out = s_.helper ? now_->out[o] : r.out;
        if (lands && !good(cudaStreamWaitEvent(s_.stream, outs_[o].left, 0), "the helper's results", err)) return false;
        size_t pairs = 0;
        for (work.clear(); at < g.size() && (work.empty() || pairs + g[at].pairs.size() <= most); ++at) {
            work.push_back({blobs[at], &g[at].pairs});
            if (s_.helper) std::copy(g[at].pairs.begin(), g[at].pairs.end(), pair_of_ + static_cast<size_t>(n_back_) + pairs);
            pairs += g[at].pairs.size();
        }
        if (!(r.rounded ? now_->product->rounded(s_.stream, l, err) : now_->product->exact(s_.stream, l, err))) return false;
        if (!s_.helper) continue;
        if (!lands) move_rows(now_->out[o], r.host_out, pair_of_ + n_back_, static_cast<int>(pairs), n_in_, s_.stream);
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
    return now_->product->beside_begin(s_.stream, l, err);
}

bool ExpertSide::beside_end(double& cpu_us, double& steps_us, std::string& err) {
    const core::OnDevice on(s_.device);
    return now_->product->beside_end(s_.stream, cpu_us, steps_us, err);
}

bool ExpertSide::send_back(const Rows& r, unsigned out, int pairs, std::string& err) {
    const Out& o = outs_[out];
    const char* what = "the helper's results";
    float* host = r.host_out + static_cast<size_t>(n_back_) * n_in_;
    if (!good(cudaEventRecord(o.full, s_.stream), what, err) || !good(cudaStreamWaitEvent(back_stream_, o.full, 0), what, err) ||
        !good(cudaMemcpyAsync(host, now_->out[out], static_cast<size_t>(pairs) * n_in_ * 4, cudaMemcpyDeviceToHost, back_stream_), what, err) ||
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
