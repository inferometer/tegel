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
        !good(cudaMalloc(reinterpret_cast<void**>(&ring_mem_), ring_bytes(s.parts, s.part_bytes)), "the experts' upload buffer", err) ||
        (s.scratch_bytes > 0 && !good(cudaMalloc(reinterpret_cast<void**>(&scratch_), s.scratch_bytes), "the experts' upload buffer", err)))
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
    for (uint8_t** m : {&ring_mem_, &scratch_})
        if (*m != nullptr) cudaFree(std::exchange(*m, nullptr));
    for (HostPart& h : host_) {
        cudaFreeHost(h.mem);
        if (h.copied != nullptr) cudaEventDestroy(h.copied);
        h = {};
    }
    for (cudaStream_t* c : {&copy_, &stay_})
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

bool ExpertCard::send(const std::vector<Source>& experts, Size size, std::string& err) {
    if (ahead_ >= parts()) return err = "the experts' upload buffer is full", false;
    if (size.bytes + size.zeros > s_.blob_bytes || experts.size() > static_cast<size_t>(fit(size))) return err = "more experts than a part of the upload buffer holds", false;
    Part& p = ring_[(next_ + static_cast<unsigned>(ahead_)) % static_cast<unsigned>(parts_)];
    p.experts.clear();
    p.size = size;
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
    for (size_t i = 0; i < from.size(); ++i)
        if (!good(cudaMemcpyAsync(p.dev + i * p.stride, from[i], size.bytes, cudaMemcpyHostToDevice, copy_), "an expert copy", err) ||
            (size.zeros > 0 && !good(cudaMemsetAsync(p.dev + i * p.stride + size.bytes, 0, size.zeros, copy_), "an expert copy", err)))
            return false;
    if (!pieces.empty() && !good(cudaEventRecord(h.copied, copy_), "an expert copy", err)) return false;
    ++ahead_;
    if (!good(cudaEventRecord(p.copied, copy_), "an expert copy", err)) return false;
    if (size.form == nullptr || std::all_of(experts.begin(), experts.end(), [&](const Source& e) { return e.pinned == ram_form_; })) return true;
    // beside the link and the owner's stream
    if (!good(cudaStreamWaitEvent(stay_, p.copied, 0), "an expert copy", err)) return false;
    for (size_t i = 0, n; i < experts.size(); i += std::max<size_t>(n, 1)) {
        for (n = 0; i + n < experts.size() && n < ExpertForm::kBatch && experts[i + n].pinned != ram_form_;) ++n;
        if (n > 0 && !good(size.form->turn(stay_, p.dev + i * p.stride, p.stride, static_cast<int>(n), ram_form_, scratch_), "an expert's form", err)) return false;
    }
    // the next fill waits for the turn too, in case nothing reads the part
    return good(cudaEventRecord(p.copied, stay_), "an expert copy", err) && good(cudaEventRecord(p.read, stay_), "an expert copy", err);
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
    for (const Stay& e : stay)
        if ((e.keep != nullptr && !good(e.keep_size.to_ram(stay_, place(e.place), ram_form_, e.keep, scratch_), "an expert's way back", err)) ||
            !good(cudaMemcpyAsync(place(e.place), p.blob(e.at), p.size.bytes + p.size.zeros, cudaMemcpyDeviceToDevice, stay_), "an expert's place", err))
            return false;
    return good(cudaEventRecord(p.read, stay_), "an expert's place", err);
}
bool ExpertCard::turn(const std::vector<Size>& sizes, bool ram_form, std::string& err) {
    if (ram_form == ram_form_) return true;
    ram_form_ = ram_form;
    uploads_.places_in_ram_form(ram_form);
    for (size_t i = 0, n; i < sizes.size(); i += n) {
        uint8_t* first = place(static_cast<int32_t>(i));
        const ExpertForm* form = sizes[i].form;
        const std::ptrdiff_t stride = i + 1 < sizes.size() ? place(static_cast<int32_t>(i + 1)) - first : 0;
        for (n = 1; n < ExpertForm::kBatch && i + n < sizes.size() && sizes[i + n].form == form && place(static_cast<int32_t>(i + n)) - first == static_cast<std::ptrdiff_t>(n) * stride;) ++n;
        if (stride <= 0) n = 1;
        const size_t step = n > 1 ? static_cast<size_t>(stride) : sizes[i].bytes;
        if (form != nullptr && !good(form->turn(stay_, first, step, static_cast<int>(n), ram_form, scratch_), "the experts' form", err)) return false;
    }
    return true;
}
bool ExpertCard::settled(std::string& err) { return good(cudaStreamSynchronize(stay_), "the experts' places", err); }

}  // namespace basalt::core
