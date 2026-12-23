// src/models/mistral5/oldgpu/experts.cpp - see experts.hpp.
#include "models/mistral5/oldgpu/experts.hpp"

#include "backend/common/cpu_expert_run.hpp"
#include "backend/common/weight_memory.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::models::mistral5::oldgpu {
namespace mx = backend::mx;

namespace {

bool good(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

}  // namespace

RoutedExperts::~RoutedExperts() {
    card_.close();
    cudaFreeHost(items_h_);
    if (items_d_) backend::WeightMemory::instance().free(items_d_);
    if (hidden_) backend::WeightMemory::instance().free(hidden_);
    drop_ram();
}

bool RoutedExperts::open(const Setup& s, std::string& err) {
    s_ = s;
    n_in_ = s.geo->n_latent, n_ff_ = s.geo->n_ff_exp, k_ = s.geo->n_used;
    if (s.n_layers == 0) return true;
    blob_bytes_ = s.layers[0].blob_bytes;
    const size_t pairs = static_cast<size_t>(s.max_rows) * k_;
    auto& mem = backend::WeightMemory::instance();
    if (!card_.open({s.device, s.stream, blob_bytes_, kParts}, err)) return false;
    if (!good(cudaHostAlloc(reinterpret_cast<void**>(&items_h_), pairs * sizeof(mx::Item), cudaHostAllocDefault), "the experts' items", err) ||
        !good(mem.alloc(reinterpret_cast<void**>(&items_d_), pairs * sizeof(mx::Item)), "the experts' items", err) ||
        !good(mem.alloc(reinterpret_cast<void**>(&hidden_), static_cast<size_t>(std::min<size_t>(kMaxItems, pairs)) * n_ff_ * sizeof(float)), "the experts' hidden rows", err))
        return false;
    if (s.max_rows > kSharedRows && PromptExperts::covers(*s.geo)) {
        int8_ = std::make_unique<PromptExperts>();
        if (!int8_->open(*s.geo, static_cast<int>(std::min<size_t>(kMaxItems, pairs)), static_cast<int>(pairs), err)) return false;
    }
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
    place_.assign(static_cast<size_t>(every), -1);
    in_file_ = every - slots;
    for (int64_t i = 0; i < slots; ++i) owner_.push_back(key(s_.ranked[static_cast<size_t>(i)].first, s_.ranked[static_cast<size_t>(i)].second));
    if (slots == 0) return true;
    std::vector<const uint8_t*> from;
    for (int64_t i = 0; i < slots; ++i) from.push_back(blob(s_.ranked[static_cast<size_t>(i)].first, s_.ranked[static_cast<size_t>(i)].second));
    return card_.fill(from, s_.n_layers, s_.geo->n_expert, err);
}

void RoutedExperts::drop_ram() {
    if (ram_.data() != nullptr && !ram_.allocation_pinned()) core::unpin_ram(ram_.data(), ram_pin_);
    ram_.reset();
    ram_pin_ = {};
}

bool RoutedExperts::hold(std::string& err) {
    if (in_file_ == 0) return true;
    const uint64_t want = static_cast<uint64_t>(in_file_ + core::ExpertCard::kUploads) * blob_bytes_, reserve = core::plan_reserve(platform::ram_reserve());
    platform::HostMemory hm;
    uint64_t room = platform::host_available_memory(hm) ? core::ram_tier_room(hm, reserve, true) : 0;
    if (room < want) {
        const uint64_t keep = core::file_cache_keep(hm.available, reserve, true, want, {static_cast<uint64_t>(s_.geo->n_expert) * blob_bytes_, 0});
        room = core::ram_tier_room(hm, reserve, true, keep);
    }
    const int64_t places = static_cast<int64_t>(std::min(room, want) / blob_bytes_), n = places - core::ExpertCard::kUploads;
    const uint64_t bytes = static_cast<uint64_t>(places) * blob_bytes_;
    const auto mapped = [&](const std::string& why) {
        drop_ram();
        basalt::log::warn("basalt mistral5", "%lld experts are read from the mapped file: %s", static_cast<long long>(in_file_), why.c_str());
        return true;
    };
    if (n <= 0) return mapped("not enough free RAM to hold them");
    if (!ram_.allocate(bytes, true, true, false)) return mapped("their RAM was refused");
    std::vector<std::pair<int32_t, int32_t>> held(s_.ranked.begin() + card_.places(), s_.ranked.begin() + card_.places() + n);
    std::sort(held.begin(), held.end());   // neighbours in the file are read together
    core::LoadPlan plan;
    const int file = plan.file(s_.file.path);
    for (int64_t i = 0; i < n; ++i) {
        const auto [layer, e] = held[static_cast<size_t>(i)];
        core::LoadItem item;
        item.file = file;
        item.off = s_.file.offset + s_.layers[layer].offset + static_cast<uint64_t>(e) * blob_bytes_;
        item.bytes = blob_bytes_;
        item.host = place(static_cast<int32_t>(i));
        plan.add(item);
    }
    if (!core::Loader().run(plan, err)) return false;
    if (!ram_.allocation_pinned()) {
        ram_pin_ = core::pin_ram(ram_, {}, false);
        if (ram_pin_.registered_bytes < bytes) return mapped("the driver refused to pin their RAM " + ram_pin_.refused);
    }
    for (int64_t i = 0; i < n; ++i) place_[key(held[static_cast<size_t>(i)].first, held[static_cast<size_t>(i)].second)] = static_cast<int32_t>(i);
    for (int64_t p = n; p < places; ++p) spare_.push_back(static_cast<int32_t>(p));
    arriving_.assign(static_cast<size_t>(places), 0);
    places_ = places;
    in_file_ -= n;
    if (in_file_ > 0) basalt::log::warn("basalt mistral5", "%lld experts are read from the mapped file: the RAM holds no more", static_cast<long long>(in_file_));
    return true;
}

bool RoutedExperts::bring_back(int32_t slot, size_t expert, int32_t p, std::string& err) {
    place_[expert] = p;
    arriving_[static_cast<size_t>(p)] = 1;
    return good(cudaMemcpyAsync(place(p), card_.place(slot), blob_bytes_, cudaMemcpyDeviceToHost, s_.stream), "an expert's way back", err);
}

bool RoutedExperts::begin(bool prompt, std::string& err) {
    if (card_.places() == 0) return true;
    std::fill(arriving_.begin(), arriving_.end(), uint8_t{0});
    if (!card_.uploads().collect(prompt, err)) return false;
    std::erase_if(landing_, [&](const auto& l) {
        if (!card_.holds(l.first)) return false;
        int32_t& p = place_[l.second];
        if (owner_[static_cast<size_t>(l.first)] == l.second && p >= 0) spare_.push_back(std::exchange(p, -1));
        return true;
    });
    std::sort(missed_.begin(), missed_.end(), [&](const auto& a, const auto& b) {
        const double x = heat_.heat(a.first, a.second), y = heat_.heat(b.first, b.second);
        return x != y ? x > y : a < b;
    });
    struct Start {
        int32_t slot;
        const uint8_t* from;
    };
    std::vector<Start> starts;
    bool back = false;
    for (const auto& [layer, e] : missed_) {
        if (prompt || static_cast<int>(starts.size()) >= card_.uploads().room() || (places_ > 0 && spare_.empty())) break;
        const int32_t slot = heat_.take(layer, e);
        if (slot == core::ExpertHeat::kNone) continue;
        const size_t in = key(layer, e), out = std::exchange(owner_[static_cast<size_t>(slot)], in);
        if (place_[in] >= 0) {
            if (place_[out] < 0) {
                if (!bring_back(slot, out, spare_.back(), err)) return false;
                spare_.pop_back();
                back = true;
            }
            landing_.emplace_back(slot, in);
        }
        starts.push_back({slot, blob(layer, e)});
    }
    missed_.clear();
    if (back) {
        if (!good(cudaStreamSynchronize(s_.stream), "an expert's way back", err)) return false;
        std::fill(arriving_.begin(), arriving_.end(), uint8_t{0});
    }
    for (const Start& s : starts) card_.uploads().start(s.slot, card_.place(s.slot), s.from, blob_bytes_);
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
    const bool rounded = int8_ && c.prompt && c.rows > kSharedRows;
    for (size_t from = 0; from < g.size();) {
        size_t to = from, pairs = 0;
        while (to < g.size() && (to == from || pairs + g[to].pairs.size() <= kMaxItems)) pairs += g[to++].pairs.size();
        if (rounded) {
            std::vector<PromptExperts::Work> work;
            for (; from < to; ++from) work.push_back({blobs[from], &g[from].pairs});
            if (!int8_->run(s_.stream, work, c.x, hidden_, c.out, err)) return false;
            continue;
        }
        const int first = n_items_;
        const mx::Runs runs = append(g, from, to, [&](size_t i) { return blobs[i]; });
        if (!good(cudaMemcpyAsync(items_d_ + first, items_h_ + first, pairs * sizeof(mx::Item), cudaMemcpyHostToDevice, s_.stream), "the experts' items", err) ||
            !mx::mxfp4_experts(s_.stream, items_d_ + first, runs, n_in_, n_ff_, s_.geo->clamp, c.x, hidden_, c.out, err))
            return false;
        from = to;
    }
    return true;
}

bool RoutedExperts::read_ahead(int layer, int rows, std::string& err) {
    card_.forget_ahead();
    if (rows < kAheadRows) return true;
    std::vector<int32_t> e;   // an expert in the file would hold up the host, and one still on its way to RAM is not there yet
    for (int32_t i = 0; i < s_.geo->n_expert; ++i) {
        const int32_t slot = heat_.slot_of(layer, i), p = place_[key(layer, i)];
        if ((slot == core::ExpertHeat::kNone || !card_.holds(slot)) && p >= 0 && arriving_[static_cast<size_t>(p)] == 0) e.push_back(i);
    }
    const size_t n = std::min<size_t>(e.size(), kParts * core::ExpertCard::kPartExperts);
    std::partial_sort(e.begin(), e.begin() + static_cast<std::ptrdiff_t>(n), e.end(), [&](int32_t a, int32_t b) {
        const double x = heat_.heat(layer, a), y = heat_.heat(layer, b);
        return x != y ? x > y : a < b;
    });
    for (size_t at = 0; at < n; at += core::ExpertCard::kPartExperts) {
        std::vector<core::ExpertCard::Source> part;
        for (size_t i = at; i < std::min(n, at + core::ExpertCard::kPartExperts); ++i) part.push_back(source(layer, e[i]));
        if (!card_.send(part, err)) return false;
    }
    return true;
}

bool RoutedExperts::stream_missing(const Call& c, std::vector<Group>& g, std::string& err) {
    std::vector<int> group_of(static_cast<size_t>(s_.geo->n_expert), -1);
    for (size_t i = 0; i < g.size(); ++i) group_of[static_cast<size_t>(g[i].expert)] = static_cast<int>(i);
    const auto run = [&](core::ExpertCard::Part& b) {
        std::vector<Group> part;
        std::vector<const uint8_t*> dev;
        for (size_t i = 0; i < b.experts.size(); ++i) {
            const int at = std::exchange(group_of[static_cast<size_t>(b.experts[i])], -1);
            if (at < 0) continue;
            part.push_back(std::move(g[static_cast<size_t>(at)]));
            dev.push_back(b.blob(i));
        }
        return part.empty() || (card_.wait(b, err) && launch(c, part, dev, err) && admit(c.layer, part, dev, err) && card_.done(b, err));
    };
    while (card_.ahead() > 0)
        if (!run(card_.take())) return false;
    std::vector<core::ExpertCard::Source> rest;   // what read_ahead did not bring
    for (const Group& e : g)
        if (group_of[static_cast<size_t>(e.expert)] >= 0) rest.push_back(source(c.layer, e.expert));
    for (size_t at = 0; at < rest.size(); at += core::ExpertCard::kPartExperts) {
        const auto first = rest.begin() + static_cast<std::ptrdiff_t>(at);
        if (!card_.send({first, first + static_cast<std::ptrdiff_t>(std::min<size_t>(core::ExpertCard::kPartExperts, rest.size() - at))}, err) || !run(card_.take())) return false;
    }
    return true;
}

/// The uploaded experts now used more than residents take their places, on the stream behind every kernel that reads those.
bool RoutedExperts::admit(int layer, const std::vector<Group>& g, const std::vector<const uint8_t*>& dev, std::string& err) {
    for (size_t i = 0; i < g.size(); ++i) {
        const int32_t slot = heat_.take(layer, g[i].expert);
        if (slot == core::ExpertHeat::kNone) continue;
        const size_t in = key(layer, g[i].expert), out = std::exchange(owner_[static_cast<size_t>(slot)], in);
        if (const int32_t p = std::exchange(place_[in], -1); p >= 0) {
            if (place_[out] >= 0) spare_.push_back(p);
            else if (!bring_back(slot, out, p, err)) return false;
        }
        if (!good(cudaMemcpyAsync(card_.place(slot), dev[i], blob_bytes_, cudaMemcpyDeviceToDevice, s_.stream), "an expert's place", err)) return false;
    }
    return true;
}

bool RoutedExperts::on_cpu(const Call& c, const uint8_t* base, int n, const std::vector<int32_t>& ids, std::string& err) {
    backend::CpuExpertPlan p;
    p.n_embd = n_in_, p.n_ff = n_ff_, p.n_expert = n;
    p.gate_up_fmt = p.down_fmt = backend::QuantFormat::MXFP4;
    p.up_weights = base;
    p.down_weights = base + static_cast<size_t>(n_ff_) * mx::mxfp4_row_bytes(n_in_);
    p.up_expert_stride = p.down_expert_stride = static_cast<int64_t>(blob_bytes_);
    p.gated = false, p.flags = static_cast<uint32_t>(backend::ActivationKind::ReLU2), p.relu2_cap = s_.geo->clamp;
    for (int r = 0; r < c.rows; r += kCpuRows) {
        const size_t at = static_cast<size_t>(r) * k_;
        backend::CpuExpertArgs a;
        a.plan = &p;
        a.rows = std::min(kCpuRows, c.rows - r);
        a.ids = ids.data() + at;
        if (std::all_of(a.ids, a.ids + static_cast<size_t>(a.rows) * k_, [](int32_t i) { return i < 0; })) continue;
        a.x = c.host_x + static_cast<size_t>(r) * n_in_;
        a.out = unused_.data();
        a.slot_out = c.host_out + at * n_in_;
        a.weights = ones_.data();
        a.top_k = k_;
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
    ram_ids_.assign(static_cast<size_t>(pairs), -1);
    file_ids_.assign(static_cast<size_t>(pairs), -1);
    std::memset(c.off, 0, static_cast<size_t>(pairs));
    bool ram = false, file = false, wait = false;
    lookups_ += pairs;
    for (int r = 0; r < c.rows; ++r) {
        const double w = heat_.use_weight(r);
        for (int j = 0; j < k_; ++j) heat_.use(c.layer, c.ids[r * k_ + j], w);
    }
    for (Group& g : all) {
        const int32_t slot = heat_.slot_of(c.layer, g.expert);
        if (slot != core::ExpertHeat::kNone && card_.holds(slot)) {
            hits_ += static_cast<int64_t>(g.pairs.size());
            places.push_back(card_.place(slot));
            here.push_back(std::move(g));
            continue;
        }
        if (c.prompt && (c.rows > kSharedRows || static_cast<int>(g.pairs.size()) >= kStreamPairs)) {
            coming.push_back(g);
        } else {
            if (!c.prompt) missed_.emplace_back(c.layer, g.expert);
            const int32_t at = place_[key(c.layer, g.expert)];
            (at >= 0 ? ram : file) = true;
            for (const int32_t p : g.pairs) {
                c.off[p] = 1;
                (at >= 0 ? ram_ids_ : file_ids_)[static_cast<size_t>(p)] = at >= 0 ? at : g.expert;
            }
        }
        if (slot == core::ExpertHeat::kNone)
            if (const int32_t at = place_[key(c.layer, g.expert)]; at >= 0) wait |= arriving_[static_cast<size_t>(at)] != 0;
    }
    if (wait) {
        if (!good(cudaStreamSynchronize(s_.stream), "an expert's way back", err)) return false;
        std::fill(arriving_.begin(), arriving_.end(), uint8_t{0});
    }
    n_items_ = 0;
    if (int8_) int8_->begin();
    return launch(c, here, places, err) && stream_missing(c, coming, err) &&
           (!ram || on_cpu(c, ram_.data(), static_cast<int>(places_), ram_ids_, err)) &&
           (!file || on_cpu(c, in_file(c.layer, 0), n_expert, file_ids_, err));
}

}  // namespace basalt::models::mistral5::oldgpu
