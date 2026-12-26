// src/core/expert_card.cpp - see expert_card.hpp.
#include "basalt/core/expert_card.hpp"

#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <chrono>
#include <utility>

namespace basalt::core {

namespace {

bool good(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

}  // namespace

bool ExpertCard::open(const Setup& s, std::string& err) {
    s_ = s;
    if (!good(cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking), "the experts' copy stream", err) ||
        !good(cudaStreamCreateWithFlags(&stay_, cudaStreamNonBlocking), "the experts' copy stream", err) ||
        !good(cudaStreamCreateWithFlags(&turn_, cudaStreamNonBlocking), "the experts' copy stream", err) ||
        !good(cudaMalloc(reinterpret_cast<void**>(&ring_mem_), ring_bytes(s.parts, s.part_bytes)), "the experts' upload buffer", err) ||
        (s.scratch_bytes > 0 && !(good(cudaMalloc(reinterpret_cast<void**>(&scratch_), s.scratch_bytes), "the experts' upload buffer", err) &&
                                  good(cudaMalloc(reinterpret_cast<void**>(&own_scratch_), s.scratch_bytes), "the experts' upload buffer", err) &&
                                  good(cudaMalloc(reinterpret_cast<void**>(&arrive_), s.scratch_bytes), "the experts' upload buffer", err) &&
                                  good(cudaEventCreateWithFlags(&arrived_, cudaEventDisableTiming), "an event", err) &&
                                  good(cudaEventCreateWithFlags(&turned_, cudaEventDisableTiming), "an event", err))))
        return false;
    if (!more_parts(ring_mem_, s.parts, err)) return false;
    parts_ = s.parts;
    for (HostPart& h : host_)
        if (!good(cudaHostAlloc(reinterpret_cast<void**>(&h.mem), s.part_bytes, cudaHostAllocDefault), "the experts' staging memory", err) ||
            !good(cudaEventCreateWithFlags(&h.copied, cudaEventDisableTiming), "an event", err))
            return false;
    crew_.open(kCopyHelpers);
    return true;
}

bool ExpertCard::more_parts(uint8_t* at, int parts, std::string& err) {
    for (int i = 0; i < parts; ++i) {
        Part& p = ring_.emplace_back();
        p.dev = at + static_cast<size_t>(i) * s_.part_bytes;
        if (!good(cudaEventCreateWithFlags(&p.copied, cudaEventDisableTiming), "an event", err) ||
            !good(cudaEventCreateWithFlags(&p.read, cudaEventDisableTiming), "an event", err))
            return false;
    }
    return true;
}

bool ExpertCard::use_more(bool yes, std::string& err) {
    if (!good(cudaStreamSynchronize(copy_), "the experts' copies", err) || !settled(err)) return false;
    parts_ = yes ? static_cast<int>(ring_.size()) : s_.parts;
    next_ = 0, ahead_ = 0;
    return true;
}

void ExpertCard::close() {
    uploads_.close();
    crew_.close();
    for (cudaStream_t c : {copy_, stay_})
        if (c != nullptr) cudaStreamSynchronize(c);
    for (Part& p : ring_) {
        if (p.copied != nullptr) cudaEventDestroy(p.copied);
        if (p.read != nullptr) cudaEventDestroy(p.read);
    }
    ring_.clear(), parts_ = 0;
    for (cudaEvent_t* e : {&arrived_, &turned_})
        if (*e != nullptr) cudaEventDestroy(std::exchange(*e, nullptr));
    for (uint8_t** m : {&ring_mem_, &scratch_, &own_scratch_, &arrive_})
        if (*m != nullptr) cudaFree(std::exchange(*m, nullptr));
    for (HostPart& h : host_) {
        cudaFreeHost(h.mem);
        if (h.copied != nullptr) cudaEventDestroy(h.copied);
        h = {};
    }
    for (cudaStream_t* c : {&copy_, &stay_, &turn_})
        if (*c != nullptr) cudaStreamDestroy(std::exchange(*c, nullptr));
    cache_.close();
}

bool ExpertCard::ready(HostPart& h, std::string& err) { return good(cudaEventSynchronize(h.copied), "an expert copy", err); }

bool ExpertCard::fill(const std::vector<Resident>& from, int64_t n_layers, int64_t n_expert, std::string& err) {
    const int64_t n = static_cast<int64_t>(from.size());
    if (n == 0) return true;
    std::vector<int64_t> places;
    for (const Resident& e : from) places.push_back(static_cast<int64_t>(e.size.bytes + e.size.zeros));
    if (!cache_.open_sized(places, n_layers, n_expert, err, copy_)) return false;   // zeroed before what follows on that stream
    in_ram_form_.assign(from.size(), 0);
    constexpr size_t kReadAhead = 64;   // experts of the file on their way to memory, so the drive has a full queue
    for (size_t at = 0, asked = 0; at < from.size();) {
        for (; asked < std::min(from.size(), at + kReadAhead); ++asked) platform::advise_willneed(from[asked].from, from[asked].size.bytes);
        HostPart& h = host_[next_host_++ % kHostParts];
        std::vector<CopyCrew::Piece> pieces;
        for (size_t used = 0; at + pieces.size() < from.size() && used + stride(from[at + pieces.size()].size) <= s_.part_bytes;) {
            const Resident& e = from[at + pieces.size()];
            pieces.push_back({h.mem + used, e.from, e.size.bytes});
            used += stride(e.size);
        }
        if (pieces.empty()) return err = "an expert larger than its room in the upload buffer", false;
        if (!ready(h, err)) return false;
        crew_.copy(pieces);
        for (const CopyCrew::Piece& p : pieces)
            if (!cache_.fill_slot(static_cast<int32_t>(at++), static_cast<const uint8_t*>(p.to), copy_, err, static_cast<int64_t>(p.bytes))) return false;
        if (!good(cudaEventRecord(h.copied, copy_), "an expert copy", err)) return false;
    }
    return good(cudaStreamSynchronize(copy_), "loading the experts", err) && uploads_.open(s_.device, s_.blob_bytes, kUploads, n, err, s_.scratch_bytes);
}

bool ExpertCard::time_link(double& speed, std::string& err) {
    constexpr int kTimes = 4;
    const size_t n = s_.part_bytes;
    if (!good(cudaStreamSynchronize(copy_), "timing the link", err)) return false;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kTimes; ++i)
        if (!good(cudaMemcpyAsync(ring_[0].dev, host_[0].mem, n, cudaMemcpyHostToDevice, copy_), "timing the link", err)) return false;
    if (!good(cudaStreamSynchronize(copy_), "timing the link", err)) return false;
    speed = kTimes * static_cast<double>(n) / std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool ExpertCard::send(const std::vector<Source>& experts, Size size, std::string& err, bool ram_form) {
    if (ahead_ >= parts()) return err = "the experts' upload buffer is full", false;
    if (size.bytes + size.zeros > s_.blob_bytes || experts.size() > static_cast<size_t>(fit(size))) return err = "more experts than a part of the upload buffer holds", false;
    Part& p = ring_[(next_ + static_cast<unsigned>(ahead_)) % static_cast<unsigned>(parts_)];
    p.experts.clear();
    p.size = size;
    p.ram_form = size.form != nullptr && ram_form;
    p.stride = stride(size);
    std::vector<const uint8_t*> from;
    std::vector<CopyCrew::Piece> pieces;
    HostPart& h = host_[next_host_ % kHostParts];
    for (size_t i = 0; i < experts.size(); ++i) {
        p.experts.push_back(experts[i].expert);
        from.push_back(experts[i].from);
        if (experts[i].pinned) continue;
        from.back() = h.mem + i * p.stride;
        pieces.push_back({h.mem + i * p.stride, experts[i].from, size.bytes});
    }
    if (!pieces.empty()) {
        ++next_host_;
        if (!ready(h, err)) return false;
        crew_.copy(pieces);
    }
    if (!good(cudaStreamWaitEvent(copy_, p.read, 0), "an expert copy", err)) return false;
    // what a form turns goes to arrive_ and is turned from there into the part, a batch at a time: the link brings the next
    // batch's other bytes meanwhile
    const ExpertForm::Range tr = size.form != nullptr && arrive_ != nullptr ? size.form->turned() : ExpertForm::Range{};
    const size_t most = s_.straight && tr.bytes > 0 ? std::min<size_t>(ExpertForm::kBatch, s_.scratch_bytes / tr.bytes) : 0;   // arrive_ holds so many
    const auto straight = [&](size_t i) { return most > 0 && experts[i].pinned != p.ram_form; };
    const auto bring = [&](size_t i, size_t at, size_t n) {
        return n == 0 || good(cudaMemcpyAsync(p.dev + i * p.stride + at, from[i] + at, n, cudaMemcpyHostToDevice, copy_), "an expert copy", err);
    };
    for (size_t i = 0, n; i < from.size(); i += n) {
        for (n = 0; i + n < from.size() && n < most && straight(i + n);) ++n;
        for (size_t j = i; j < i + std::max<size_t>(n, 1); ++j)
            if (!(n == 0 ? bring(j, 0, size.bytes) : bring(j, 0, tr.at) && bring(j, tr.at + tr.bytes, size.bytes - tr.at - tr.bytes)) ||
                (size.zeros > 0 && !good(cudaMemsetAsync(p.dev + j * p.stride + size.bytes, 0, size.zeros, copy_), "an expert copy", err)))
                return false;
        if (n == 0) {
            n = 1;
            continue;
        }
        if (!good(cudaStreamWaitEvent(copy_, turned_, 0), "an expert copy", err)) return false;
        for (size_t j = 0; j < n; ++j)
            if (!good(cudaMemcpyAsync(arrive_ + j * tr.bytes, from[i + j] + tr.at, tr.bytes, cudaMemcpyHostToDevice, copy_), "an expert copy", err)) return false;
        if (!good(cudaEventRecord(arrived_, copy_), "an expert copy", err) || !good(cudaStreamWaitEvent(turn_, arrived_, 0), "an expert copy", err) ||
            !good(size.form->turn_from(turn_, arrive_, tr.bytes, p.dev + i * p.stride, p.stride, static_cast<int>(n), p.ram_form), "an expert's form", err) ||
            !good(cudaEventRecord(turned_, turn_), "an expert copy", err))
            return false;
    }
    if (!pieces.empty() && !good(cudaEventRecord(h.copied, copy_), "an expert copy", err)) return false;
    ++ahead_;
    if (!good(cudaEventRecord(p.copied, copy_), "an expert copy", err)) return false;
    if (size.form == nullptr || std::all_of(experts.begin(), experts.end(), [&](const Source& e) { return e.pinned == ram_form; })) return true;
    // beside the link and the owner's stream; turn_'s work on the part comes first
    const cudaStream_t behind = most > 0 ? turn_ : stay_;
    if (!good(cudaStreamWaitEvent(behind, p.copied, 0), "an expert copy", err)) return false;
    for (size_t i = 0, n; i < experts.size(); i += std::max<size_t>(n, 1)) {
        for (n = 0; most == 0 && i + n < experts.size() && n < ExpertForm::kBatch && experts[i + n].pinned != ram_form;) ++n;
        if (n > 0 && !good(size.form->turn(stay_, p.dev + i * p.stride, p.stride, static_cast<int>(n), ram_form, scratch_), "an expert's form", err)) return false;
    }
    // the next fill waits for the turn too, in case nothing reads the part
    return good(cudaEventRecord(p.copied, behind), "an expert copy", err) && good(cudaEventRecord(p.read, behind), "an expert copy", err);
}

int ExpertCard::on_way() const {
    int n = 0;
    for (int i = ahead_ - 1; i >= 0; --i) {   // the copies run in order: with a part, those before it are there
        const Part& p = ring_[(next_ + static_cast<unsigned>(i)) % static_cast<unsigned>(parts_)];
        if (cudaEventQuery(p.copied) == cudaSuccess) break;
        n += static_cast<int>(p.experts.size());
    }
    return n;
}

ExpertCard::Part& ExpertCard::take() {
    --ahead_;
    return ring_[next_++ % static_cast<unsigned>(parts_)];
}
bool ExpertCard::wait(const Part& p, std::string& err) { return good(cudaStreamWaitEvent(s_.stream, p.copied, 0), "an expert copy", err); }
bool ExpertCard::done(const Part& p, std::string& err) { return good(cudaEventRecord(p.read, s_.stream), "the experts' kernels", err); }
bool ExpertCard::done(const Part& p, const std::vector<Stay>& stay, std::string& err) {
    if (!done(p, err)) return false;
    if (stay.empty()) return true;
    if (!good(cudaStreamWaitEvent(stay_, p.read, 0), "an expert's place", err)) return false;
    for (const Stay& e : stay) {
        if ((e.keep != nullptr && !good(e.keep_size.to_ram(stay_, place(e.place), ram_form(e.place), e.keep, scratch_), "an expert's way back", err)) ||
            !good(cudaMemcpyAsync(place(e.place), p.blob(e.at), p.size.bytes + p.size.zeros, cudaMemcpyDeviceToDevice, stay_), "an expert's place", err))
            return false;
        in_ram_form_[static_cast<size_t>(e.place)] = p.size.form != nullptr && p.ram_form;
    }
    return good(cudaEventRecord(p.read, stay_), "an expert's place", err);
}
bool ExpertCard::turn(const std::vector<int32_t>& places, const Size& size, bool ram_form, std::string& err) {
    if (size.form == nullptr) return true;
    for (const int32_t p : places) {
        uint8_t& lies = in_ram_form_[static_cast<size_t>(p)];
        if ((lies != 0) == ram_form) continue;
        if (!good(size.form->turn(s_.stream, place(p), size.bytes, 1, ram_form, own_scratch_), "an expert's form", err)) return false;
        lies = ram_form;
    }
    return true;
}
void ExpertCard::upload(int32_t p, const uint8_t* blob, const Size& size, bool blob_ram_form, const LeavingExpert& leaving) {
    uploads_.start(p, place(p), blob, size, leaving, ram_form(p));
    in_ram_form_[static_cast<size_t>(p)] = size.form != nullptr && blob_ram_form;
}
bool ExpertCard::settled(std::string& err) { return good(cudaStreamSynchronize(stay_), "the experts' places", err); }

}  // namespace basalt::core
