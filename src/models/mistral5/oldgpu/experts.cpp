// src/models/mistral5/oldgpu/experts.cpp - see experts.hpp.
#include "models/mistral5/oldgpu/experts.hpp"

#include "backend/common/cpu_expert_run.hpp"
#include "backend/common/weight_memory.hpp"

#include <algorithm>
#include <cstring>
#include <thread>

namespace basalt::models::mistral5::oldgpu {
namespace mx = backend::mx;

namespace {

bool good(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

int cpu_threads() {
    static const int n = std::max(1, static_cast<int>(std::thread::hardware_concurrency()) / 2);   // a core's second thread adds none
    return n;
}

}  // namespace

RoutedExperts::~RoutedExperts() {
    uploads_.close();
    for (Stage& b : stage_) {
        cudaFreeHost(b.host);
        if (b.dev) backend::WeightMemory::instance().free(b.dev);
        if (b.copied) cudaEventDestroy(b.copied);
        if (b.used) cudaEventDestroy(b.used);
    }
    cudaFreeHost(items_h_);
    if (items_d_) backend::WeightMemory::instance().free(items_d_);
    if (hidden_) backend::WeightMemory::instance().free(hidden_);
    if (copy_) cudaStreamDestroy(copy_);
}

bool RoutedExperts::open(const Setup& s, std::string& err) {
    s_ = s;
    n_in_ = s.geo->n_latent, n_ff_ = s.geo->n_ff_exp, k_ = s.geo->n_used;
    if (s.n_layers == 0) return true;
    blob_bytes_ = s.layers[0].blob_bytes;
    const size_t pairs = static_cast<size_t>(s.max_rows) * k_;
    auto& mem = backend::WeightMemory::instance();
    if (!good(cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking), "the experts' copy stream", err)) return false;
    for (Stage& b : stage_)
        if (!good(cudaHostAlloc(reinterpret_cast<void**>(&b.host), kStageBlobs * blob_bytes_, cudaHostAllocDefault), "the experts' staging memory", err) ||
            !good(mem.alloc(reinterpret_cast<void**>(&b.dev), kStageBlobs * blob_bytes_), "the experts' staging buffers", err) ||
            !good(cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming), "an event", err) ||
            !good(cudaEventCreateWithFlags(&b.used, cudaEventDisableTiming), "an event", err))
            return false;
    if (!good(cudaHostAlloc(reinterpret_cast<void**>(&items_h_), pairs * sizeof(mx::Item), cudaHostAllocDefault), "the experts' items", err) ||
        !good(mem.alloc(reinterpret_cast<void**>(&items_d_), pairs * sizeof(mx::Item)), "the experts' items", err) ||
        !good(mem.alloc(reinterpret_cast<void**>(&hidden_), static_cast<size_t>(std::min<size_t>(kMaxItems, pairs)) * n_ff_ * sizeof(float)), "the experts' hidden rows", err))
        return false;
    crew_.open(kCopyHelpers);
    ones_.assign(static_cast<size_t>(kCpuRows) * k_, 1.0f);
    unused_.resize(static_cast<size_t>(kCpuRows) * n_in_);
    return true;
}

bool RoutedExperts::fill(uint64_t keep_free, std::string& err) {
    if (s_.n_layers == 0) return true;
    size_t room = 0, total = 0;
    if (!good(cudaMemGetInfo(&room, &total), "free memory", err)) return false;
    const int64_t every = static_cast<int64_t>(s_.n_layers) * s_.geo->n_expert;
    int64_t slots = room > keep_free + core::ExpertCache::kReadPast
                        ? static_cast<int64_t>((room - keep_free - core::ExpertCache::kReadPast) / blob_bytes_) : 0;
    slots = std::min(slots, every);
    heat_.open(s_.n_layers, s_.geo->n_expert, slots, s_.ranked);
    if (slots == 0) return true;
    if (!cache_.open(slots, s_.n_layers, s_.geo->n_expert, static_cast<int64_t>(blob_bytes_), err, s_.stream)) return false;
    for (int64_t at = 0; at < slots; at += kStageBlobs) {
        Stage& b = stage_[next_stage_++ % kStages];
        const int64_t n = std::min<int64_t>(kStageBlobs, slots - at);
        std::vector<core::CopyCrew::Piece> pieces;
        for (int64_t i = 0; i < n; ++i) {
            const auto [layer, e] = s_.ranked[static_cast<size_t>(at + i)];
            pieces.push_back({b.host + static_cast<size_t>(i) * blob_bytes_, blob(layer, e), blob_bytes_});
        }
        cudaEventSynchronize(b.copied);
        crew_.copy(pieces);
        for (int64_t i = 0; i < n; ++i)
            if (!cache_.fill_slot(static_cast<int32_t>(at + i), b.host + static_cast<size_t>(i) * blob_bytes_, copy_, err)) return false;
        cudaEventRecord(b.copied, copy_);
    }
    return good(cudaStreamSynchronize(copy_), "loading the experts", err) && uploads_.open(s_.device, blob_bytes_, kUploads, slots, err);
}

bool RoutedExperts::begin(bool prompt, std::string& err) {
    if (cache_.slots() == 0) return true;
    if (!uploads_.collect(prompt, err)) return false;
    std::sort(missed_.begin(), missed_.end(), [&](const auto& a, const auto& b) {
        const double x = heat_.heat(a.first, a.second), y = heat_.heat(b.first, b.second);
        return x != y ? x > y : a < b;
    });
    for (size_t i = 0; !prompt && i < missed_.size() && uploads_.room() > 0; ++i) {
        const auto [layer, e] = missed_[i];
        if (const int32_t slot = heat_.take(layer, e); slot != core::ExpertHeat::kNone)
            uploads_.start(slot, cache_.device_slot(slot), blob(layer, e), blob_bytes_);
    }
    missed_.clear();
    return true;
}

template <class BlobOf>
mx::Runs RoutedExperts::append(const std::vector<Group>& g, size_t from, size_t to, BlobOf blob_of) {
    mx::Runs runs;
    std::vector<size_t> done(to - from, 0);
    for (const int len : {8, 4, 2, 1}) {
        int n = 0;
        for (size_t i = from; i < to; ++i) {
            const std::vector<int32_t>& p = g[i].pairs;
            size_t& at = done[i - from];
            for (; p.size() - at >= static_cast<size_t>(len); at += static_cast<size_t>(len), ++n)
                for (int j = 0; j < len; ++j) items_h_[n_items_++] = {blob_of(i), p[at + j] / k_, p[at + j]};
        }
        (len == 8 ? runs.n8 : len == 4 ? runs.n4 : len == 2 ? runs.n2 : runs.n1) = n;
    }
    return runs;
}

bool RoutedExperts::launch(const Call& c, const std::vector<Group>& g, const std::vector<const uint8_t*>& blobs, std::string& err) {
    for (size_t from = 0; from < g.size();) {
        size_t to = from, pairs = 0;
        while (to < g.size() && (to == from || pairs + g[to].pairs.size() <= kMaxItems)) pairs += g[to++].pairs.size();
        const int first = n_items_;
        const mx::Runs runs = append(g, from, to, [&](size_t i) { return blobs[i]; });
        if (!good(cudaMemcpyAsync(items_d_ + first, items_h_ + first, pairs * sizeof(mx::Item), cudaMemcpyHostToDevice, s_.stream), "the experts' items", err) ||
            !mx::mxfp4_experts(s_.stream, items_d_ + first, runs, n_in_, n_ff_, s_.geo->clamp, c.x, hidden_, c.out, err))
            return false;
        from = to;
    }
    return true;
}

bool RoutedExperts::stream_missing(const Call& c, const std::vector<Group>& g, std::string& err) {
    for (size_t at = 0; at < g.size(); at += kStageBlobs) {
        const std::vector<Group> part(g.begin() + static_cast<std::ptrdiff_t>(at),
                                      g.begin() + static_cast<std::ptrdiff_t>(std::min(g.size(), at + kStageBlobs)));
        Stage& b = stage_[next_stage_++ % kStages];
        std::vector<const uint8_t*> dev;
        std::vector<core::CopyCrew::Piece> pieces;
        for (const Group& e : part) {
            const size_t off = dev.size() * blob_bytes_;
            dev.push_back(b.dev + off);
            pieces.push_back({b.host + off, blob(c.layer, e.expert), blob_bytes_});
        }
        if (!good(cudaEventSynchronize(b.copied), "an expert copy", err)) return false;
        crew_.copy(pieces);
        cudaStreamWaitEvent(copy_, b.used, 0);
        if (!good(cudaMemcpyAsync(b.dev, b.host, dev.size() * blob_bytes_, cudaMemcpyHostToDevice, copy_), "an expert copy", err)) return false;
        cudaEventRecord(b.copied, copy_);
        cudaStreamWaitEvent(s_.stream, b.copied, 0);
        if (!launch(c, part, dev, err)) return false;
        for (size_t i = 0; i < part.size(); ++i)   // on the stream, after every kernel that reads the place
            if (const int32_t slot = heat_.take(c.layer, part[i].expert); slot != core::ExpertHeat::kNone &&
                !good(cudaMemcpyAsync(cache_.device_slot(slot), dev[i], blob_bytes_, cudaMemcpyDeviceToDevice, s_.stream), "an expert's place", err))
                return false;
        cudaEventRecord(b.used, s_.stream);
    }
    return true;
}

bool RoutedExperts::on_cpu(const Call& c, std::string& err) {
    const ExpertLayer& l = s_.layers[c.layer];
    backend::CpuExpertPlan p;
    p.n_embd = n_in_, p.n_ff = n_ff_, p.n_expert = s_.geo->n_expert;
    p.gate_up_fmt = p.down_fmt = backend::QuantFormat::MXFP4;
    p.up_weights = s_.blobs + l.offset;
    p.down_weights = s_.blobs + l.offset + static_cast<size_t>(n_ff_) * mx::mxfp4_row_bytes(n_in_);
    p.up_expert_stride = p.down_expert_stride = static_cast<int64_t>(l.blob_bytes);
    p.gated = false, p.flags = static_cast<uint32_t>(backend::ActivationKind::ReLU2), p.relu2_cap = s_.geo->clamp;
    for (int r = 0; r < c.rows; r += kCpuRows) {
        const size_t at = static_cast<size_t>(r) * k_;
        backend::CpuExpertArgs a;
        a.plan = &p;
        a.rows = std::min(kCpuRows, c.rows - r);
        if (std::all_of(c.off + at, c.off + at + static_cast<size_t>(a.rows) * k_, [](uint8_t o) { return o == 0; })) continue;
        a.x = c.host_x + static_cast<size_t>(r) * n_in_;
        a.out = unused_.data();
        a.slot_out = c.host_out + at * n_in_;
        a.ids = cpu_ids_.data() + at;
        a.weights = ones_.data();
        a.top_k = k_;
        a.n_threads = cpu_threads();
        if (const backend::Result res = backend::common::run_cpu_expert(a, "mistral5"); !res.ok()) {
            err = "the CPU's experts: " + res.message;
            return false;
        }
    }
    return true;
}

bool RoutedExperts::run(const Call& c, std::string& err) {
    const int pairs = c.rows * k_, n_expert = s_.geo->n_expert;
    std::vector<int> group_of(static_cast<size_t>(n_expert), -1);
    std::vector<Group> all;
    for (int p = 0; p < pairs; ++p) {
        int& g = group_of[static_cast<size_t>(c.ids[p])];
        if (g < 0) g = static_cast<int>(all.size()), all.push_back({c.ids[p], {}});
        all[static_cast<size_t>(g)].pairs.push_back(p);
    }
    std::vector<Group> here, coming;
    std::vector<const uint8_t*> places;
    cpu_ids_.assign(static_cast<size_t>(pairs), -1);
    std::memset(c.off, 0, static_cast<size_t>(pairs));
    bool cpu = false;
    lookups_ += pairs;
    for (int r = 0; r < c.rows; ++r) {
        const double w = heat_.use_weight(r);
        for (int j = 0; j < k_; ++j) heat_.use(c.layer, c.ids[r * k_ + j], w);
    }
    for (Group& g : all) {
        const int32_t slot = heat_.slot_of(c.layer, g.expert);
        if (slot != core::ExpertHeat::kNone && uploads_.holds(slot)) {
            hits_ += static_cast<int64_t>(g.pairs.size());
            places.push_back(cache_.device_slot(slot));
            here.push_back(std::move(g));
        } else if (c.prompt && static_cast<int>(g.pairs.size()) >= kStreamPairs) {
            coming.push_back(std::move(g));
        } else {
            if (!c.prompt) missed_.emplace_back(c.layer, g.expert);
            for (const int32_t p : g.pairs) c.off[p] = 1, cpu_ids_[static_cast<size_t>(p)] = g.expert;
            cpu = true;
        }
    }
    n_items_ = 0;
    return launch(c, here, places, err) && stream_missing(c, coming, err) && (!cpu || on_cpu(c, err));
}

}  // namespace basalt::models::mistral5::oldgpu
