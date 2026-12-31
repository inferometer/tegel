// src/oldgpu/experts.cpp - see experts.hpp.
#include "oldgpu/experts.hpp"

#include "backend/common/cpu_expert_run.hpp"
#include "basalt/core/invalid_number.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/kernels/cpu/cpu_quota.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"
#include "oldgpu/card_rates.hpp"
#include "oldgpu/expert_room.hpp"
#include "oldgpu/growing_kv.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <iterator>
#include <thread>

namespace basalt::oldgpu {
using core::ExpertCard;

namespace {

bool good(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

}  // namespace

void RoutedExperts::close() {
    sides_.clear();   // waits for their work
    for (const auto& [device, p] : apart_) {
        const core::OnDevice on(device);
        cudaFree(p);
    }
    apart_.clear(), lent_at_ = nullptr, loan_ = Loan::None, lent_now_ = 0, ring_now_ = -1, lent_begin_ = 0, picture_at_ = nullptr, picture_room_ = 0;
    ram_.close();
    slots_ = taken_ = taken_most_ = n_layers_ = 0, held_bytes_ = 0;
    owner_.clear(), landing_.clear(), missed_.clear(), blobs_.clear(), arriving_.clear(), share_.clear();
    moved_ = false, timed_rows_ = 0;
    heat_ = {};
}

std::vector<ExpertSide::Setup> RoutedExperts::sides_of(const Setup& s) {
    std::vector<ExpertSide::Setup> sides;
    if (s.model == nullptr) return sides;
    std::vector<int> cards = {s.device};
    if (s.helper >= 0) cards.push_back(s.helper);
    ExpertSide::Setup e;
    e.model = s.model, e.max_rows = s.max_rows, e.stream = s.stream;
    e.own_rows = s.own_rows > 0 ? std::min(s.own_rows, s.max_rows) : s.max_rows;
    // every card computes a long chunk alike
    e.rounds = s.rounds && s.max_rows > kSharedRows && std::all_of(cards.begin(), cards.end(), [&](int d) {
        const core::OnDevice on(d);
        return s.model->rounds();
    });
    for (const int d : cards) {
        e.device = d, e.reader = s.device, e.helper = !sides.empty();
        // full chunks keep the main card's experts waiting for the layer's other work, so its link runs further ahead
        e.parts = e.helper || !s.full_chunks ? kRing : cards.size() > 1 ? kLongRing : s.long_ring > 0 ? s.long_ring : kRing;
        if (s.ring > 0 && !e.helper) e.parts = std::min(e.parts, s.ring);
        sides.push_back(e);
    }
    return sides;
}

/// A place is as large as the expert it starts with and takes others of that size.
static int64_t place_bytes(const ExpertLayer& l) { return static_cast<int64_t>((l.bytes + l.tail + 255) / 256 * 256); }
static int64_t largest_place(const RoutedExperts::Setup& s) {
    int64_t n = 0;
    if (s.model != nullptr)
        for (const ExpertLayer& l : s.model->shape().layers) n = std::max(n, place_bytes(l));
    return n;
}

uint64_t RoutedExperts::bytes(const Setup& s, size_t i) {
    const std::vector<ExpertSide::Setup> sides = sides_of(s);
    // what fill() asks for; the model counts the K/V, which grows into the main card's places
    const int64_t lent = static_cast<int64_t>(borrowed(s, i)), spare = s.model != nullptr && (i == 0 || lent > 0) ? kPlacesSpare + largest_place(s) : 0;
    return (i < sides.size() ? ExpertSide::bytes(sides[i]) : 0) + static_cast<uint64_t>(lent + spare);
}

uint64_t RoutedExperts::borrowed(const Setup& s, size_t i) {
    const std::vector<ExpertSide::Setup> sides = sides_of(s);
    const uint64_t n = (i == 0 ? s.lent_bytes : 0) + (i < sides.size() ? ExpertSide::lent_bytes(sides[i]) : 0);
    return n > 0 ? n + kLentGap : 0;
}

uint64_t RoutedExperts::lent_on(size_t i) const {
    const uint64_t n = (i == 0 ? s_.lent_bytes : 0) + (i < sides_.size() ? sides_[i]->lent_bytes() : 0);
    return n > 0 ? n + kLentGap : 0;
}

bool RoutedExperts::open(const Setup& s, std::string& err) {
    s_ = s;
    if (s.model == nullptr) return true;
    const ExpertShape& shape = s.model->shape();
    n_layers_ = static_cast<int>(shape.layers.size()), n_expert_ = shape.n_expert, k_ = shape.n_used;
    blobs_.resize(static_cast<size_t>(total())), arriving_.assign(blobs_.size(), 0);
    for (int l = 0; l < n_layers_; ++l)
        for (int e = 0; e < n_expert_; ++e) blobs_[key(l, e)] = in_file(l, e);
    for (const ExpertSide::Setup& e : sides_of(s)) {
        rounds_ = e.rounds;
        sides_.push_back(std::make_unique<ExpertSide>());
        if (!sides_.back()->open(e, err)) return false;
    }
    sent_.assign(static_cast<size_t>(n_expert_), -1);
    host_share_.open(backend::common::cpu_task_threads(0), s.cpu_share);
    return true;
}

/// Device memory on card `device` for long chunks, which no expert has.
uint8_t* RoutedExperts::set_apart(int device, uint64_t bytes, std::string& err) {
    const core::OnDevice on(device);
    void* p = nullptr;
    if (!good(cudaMalloc(&p, bytes), "a long prompt's buffers", err)) return nullptr;
    apart_.emplace_back(device, p);
    return static_cast<uint8_t*>(p);
}

void RoutedExperts::places(const Setup& s, int64_t first, int64_t room, int64_t& n, uint64_t& bytes) {
    n = 0, bytes = 0;
    if (s.model == nullptr) return;
    const auto& layers = s.model->shape().layers;
    for (int64_t taken = 0; first + n < static_cast<int64_t>(s.ranked.size()); ++n) {
        taken += place_bytes(layers[static_cast<size_t>(s.ranked[static_cast<size_t>(first + n)].first)]);
        if (taken > room) break;
        bytes = static_cast<uint64_t>(taken);
    }
}

bool RoutedExperts::fill(uint64_t keep_free, std::string& err) {
    const auto whole_kv = [&] {   // the K/V of the whole context, where no expert's place will give way for it
        bool refused = false;
        const core::OnDevice on(s_.device);
        if (s_.kv == nullptr) return true;
        for (core::PooledKv* more : s_.more_kv)
            if (!more->back(s_.kv_positions, *s_.kv_pool, s_.stream, refused, err)) return false;
        return s_.kv->back(s_.kv_positions, *s_.kv_pool, s_.stream, refused, err);
    };
    if (n_layers_ == 0) return whole_kv() && (borrowed(s_, 0) == 0 || (lent_at_ = set_apart(s_.device, borrowed(s_, 0), err)) != nullptr);
    // experts take places of their own size, and of layers that a token passes as often
    const auto kind = [&](int l) { return std::pair(place_bytes(layout(l)), s_.passes.empty() ? 1 : s_.passes[static_cast<size_t>(l)]); };
    std::vector<std::pair<int64_t, int>> kinds;
    for (int l = 0; l < n_layers_; ++l) kinds.push_back(kind(l));
    std::sort(kinds.begin(), kinds.end());
    kinds.erase(std::unique(kinds.begin(), kinds.end()), kinds.end());
    std::vector<int32_t> layer_kind;
    for (int l = 0; l < n_layers_; ++l) layer_kind.push_back(static_cast<int32_t>(std::lower_bound(kinds.begin(), kinds.end(), kind(l)) - kinds.begin()));
    // the places from `first` on that `bytes` hold: the one behind them, and what they take
    const auto places_of = [&](int64_t first, int64_t bytes) {
        int64_t n = 0;
        uint64_t held = 0;
        places(s_, first, bytes, n, held);
        return std::pair(first + n, static_cast<int64_t>(held));
    };
    const auto left_on = [&](size_t i, int64_t& left) {
        const core::OnDevice on(sides_[i]->device());
        size_t room = 0, all = 0;
        const uint64_t kept = keep_free + core::ExpertCache::kReadPast + (i == 0 ? s_.later_bytes : s_.helper_later_bytes);
        if (!good(cudaMemGetInfo(&room, &all), "free memory", err)) return false;
        left = room > kept ? static_cast<int64_t>(room - kept) : 0;
        return true;
    };
    int64_t later = 0;         // what the K/V takes from the main card's places as it grows
    std::vector<bool> apart;   // by side: long chunks have memory of their own there
    for (size_t i = 0; i < sides_.size(); ++i) {
        ExpertSide& side = *sides_[i];
        const int64_t first = slots_;
        side.first = static_cast<int32_t>(first);
        RoomAsk ask;
        if (!left_on(i, ask.left)) return false;
        ask.reserve = static_cast<int64_t>(keep_free);
        ask.experts = places_of(first, INT64_MAX).second, ask.place = largest_place(s_);
        if (i == 0 && s_.kv != nullptr) {
            ask.growth = ask.every = static_cast<int64_t>(s_.kv->growth(s_.kv_positions));
            for (const core::PooledKv* more : s_.more_kv) ask.every += static_cast<int64_t>(more->growth(s_.kv_positions));
        }
        ask.lent = static_cast<int64_t>(lent_on(i)), ask.part = static_cast<int64_t>(side.ring_part());
        ask.ring = side.ring(), ask.least_ring = std::min(ask.ring, kLeastRing);
        const Room room = deal_room(ask);
        const auto in_mib = [](int64_t bytes) { return static_cast<long long>((bytes + (1 << 20) - 1) >> 20); };
        if (room.reserve > 0 && !s_.more_kv.empty() && i == 0 && ask.growth + room.lent > ask.left)
            return err = "card " + std::to_string(s_.device) + " lacks " + std::to_string(in_mib(room.reserve)) + " MiB for the K/V of " + std::to_string(1 + s_.more_kv.size()) +
                         " conversations and a long prompt's buffers: fewer conversations or a shorter context fit", false;
        if (room.ring < ask.ring)
            basalt::log::info(s_.log, "card %d lacks %lld MiB for the K/V of the whole context, a long prompt's buffers and an upload ring of %d parts: the ring gets %d", side.device(),
                              in_mib(room.missing), ask.ring, room.ring);
        if (room.reserve > 0)
            basalt::log::warn(s_.log, "card %d lacks %lld MiB for the K/V of the whole context and a long prompt's buffers, and takes them of the VRAM reserve: a shorter context leaves it whole",
                              side.device(), in_mib(room.reserve));
        side.shorten(room.ring);
        if (i == 0) later = room.growth;
        if (i == 0 && later == 0 && !whole_kv()) return false;
        apart.push_back(room.apart);
        slots_ = places_of(first, room.places).first;
    }
    heat_.open(n_layers_, n_expert_, slots_, s_.ranked, layer_kind, s_.half_life, sides_.size() > 1 ? sides_[1]->first : core::ExpertHeat::kNone, true);
    for (int64_t i = 0; i < slots_; ++i) owner_.push_back(key(s_.ranked[static_cast<size_t>(i)].first, s_.ranked[static_cast<size_t>(i)].second));
    std::vector<uint64_t> expert_bytes;
    for (int l = 0; l < n_layers_; ++l) expert_bytes.push_back(size(l).bytes);
    double links = 0.0;
    for (size_t i = 0; i < sides_.size(); ++i) {
        ExpertSide& side = *sides_[i];
        const core::OnDevice on(side.device());
        std::vector<ExpertCard::Resident> from;
        for (int64_t p = side.first, end = i + 1 < sides_.size() ? sides_[i + 1]->first : slots_; p < end; ++p) {
            const auto [layer, e] = s_.ranked[static_cast<size_t>(p)];
            from.push_back({blob(layer, e), size(layer)});
        }
        // before the experts take the card's memory; a model that cut its layers by the links has them already
        side.link = s_.link[i] > 0.0 ? s_.link[i] : link_rate(nullptr);
        if (!(side.link > 0.0)) return err = "timing the link of card " + std::to_string(side.device()) + " failed", false;
        const int64_t tail = i == 0 ? later : 0;
        if (tail > 0 && !s_.kv_pool->hold_floor(s_.kv_pool->reservoir.owned_bytes(), err)) return false;   // what the K/V has stays the program's
        if (!side.card.fill(from, n_layers_, n_expert_, err, tail)) return false;
        const int32_t end = static_cast<int32_t>(tail > 0 ? places_in(side.card.cache(), side.card.cache().mapped_bytes() - tail) : side.card.places());
        if (tail > 0) taken_most_ = side.card.places() - end, side.lent_from = side.lent_to = side.first + end;
        if (const int64_t need = static_cast<int64_t>(lent_on(i)); need > 0) {
            uint8_t* at = nullptr;
            if (apart[i]) {
                if ((at = set_apart(side.device(), static_cast<uint64_t>(need), err)) == nullptr) return false;
            } else {
                int32_t p = end;
                while (p > 0 && side.card.cache().bytes_of(end) - side.card.cache().bytes_of(p) < need) --p;
                if (side.card.cache().bytes_of(end) - side.card.cache().bytes_of(p) < need) return err = "a long prompt's buffers have too few experts' places on card " + std::to_string(side.device()), false;
                at = side.card.place(p), side.lent_from = side.first + p, side.lent_to = side.first + end;
            }
            at += kLentGap;
            if (i == 0) lent_at_ = at, at += s_.lent_bytes;
            if (!side.lend(at, err)) return false;
        }
        if (i == 0 && s_.picture_bytes > 0) {
            // the encoder's places end where a long chunk's do and begin no later: as many as it asks for, or all there are
            // (picture_room() says how much that is)
            const core::ExpertCache& places = side.card.cache();
            const int64_t want = static_cast<int64_t>(s_.picture_bytes + kLentGap);
            int32_t p = side.lent_from < side.first + end ? side.lent_from - side.first : end;
            while (p > 0 && places.bytes_of(end) - places.bytes_of(p) < want) --p;
            if (places.bytes_of(end) - places.bytes_of(p) > static_cast<int64_t>(kLentGap)) {
                side.picture_from = side.first + p, side.lent_to = side.first + end;
                picture_at_ = side.card.place(p) + kLentGap, picture_room_ = static_cast<uint64_t>(places.bytes_of(end) - places.bytes_of(p)) - kLentGap;
            }
        }
        share_.emplace_back().open(expert_bytes, side.link * 1e-6);
        links += side.link;
    }
    for (const auto& side : sides_) side->link /= links;
    return true;
}

int64_t RoutedExperts::lendable() const {
    int64_t n = 0;
    for (const auto& side : sides_) n += std::max(0, side->lent_to - side->lent_from);
    return n;
}

bool RoutedExperts::ready(int rows, uint64_t bytes, std::string& err, int ring) {
    const uint64_t need = s_.own_rows > 0 && rows > s_.own_rows ? std::min(bytes, s_.lent_bytes) : 0;
    return lend(need > 0 ? Loan::Chunk : Loan::None, need, need > 0 ? ring : -1, err);
}

uint8_t* RoutedExperts::lend_pictures(uint64_t bytes, std::string& err) {
    if (picture_at_ == nullptr || bytes > picture_room_) return nullptr;
    return lend(Loan::Pictures, 0, -1, err) ? picture_at_ : nullptr;
}

bool RoutedExperts::lend(Loan to, uint64_t need, int ring, std::string& err) {
    if (to == loan_ && need == lent_now_ && ring == ring_now_) return true;
    // nothing may be on its way into a place or out of one, nor into a part of the ring
    if (!settle_arrivals(err) || !land(true, err)) return false;
    // one loan's places are the experts' again before another takes its own
    if (to != Loan::None && loan_ != Loan::None && to != loan_ && !lend(Loan::None, 0, -1, err)) return false;
    for (size_t i = 0; i < sides_.size(); ++i) {
        ExpertSide& side = *sides_[i];
        const ExpertSide::Loan chunk = side.loan(i == 0 ? s_.lent_bytes : 0, i == 0 ? need : 0, ring);
        if (!side.use_lent(to == Loan::Chunk ? chunk.parts : -1, err)) return false;
        const int64_t all = side.lent_from, end = side.lent_to;
        const core::ExpertCache& places = side.card.cache();
        const auto at = [&](int64_t p) { return places.bytes_of(static_cast<int32_t>(p - side.first)); };
        // the first place taken: a picture's are fixed; a chunk's buffers begin as much later as they are smaller, the owner's
        // on the main card and the ring's parts on every card
        int64_t from = end;
        if (to == Loan::Pictures) from = std::min<int64_t>(side.picture_from, end);
        if (to == Loan::Chunk && all < end) {
            from = all;
            while (from + 1 < end && at(from + 1) - at(all) <= static_cast<int64_t>(chunk.begin)) ++from;
        }
        if (i == 0 && to == Loan::Chunk) lent_begin_ = chunk.begin;
        const int64_t was = loan_ == Loan::None ? end : std::min<int64_t>(side.lent_now, end);
        if (from == was) continue;
        const core::OnDevice on(side.device());
        if (from < was) {
            heat_.lend(from, was);
            std::fill(owner_.begin() + from, owner_.begin() + was, kNobody);
        }
        // what lies behind an expert is read, too: the last loads of its products multiply it by zero
        if ((from > was && !good(cudaMemsetAsync(on_card(static_cast<int32_t>(was)), 0, static_cast<size_t>(at(from) - at(was)), side.stream()), "clearing the lent places", err)) ||
            (from < end && !good(cudaMemsetAsync(on_card(static_cast<int32_t>(from)), 0, kLentGap, side.stream()), "clearing the lent places", err)) ||
            !good(cudaStreamSynchronize(side.stream()), "clearing the lent places", err))
            return false;
        if (from > was) heat_.reclaim(was, from);
        side.lent_now = static_cast<int32_t>(from);
    }
    loan_ = to, lent_now_ = need, ring_now_ = ring;
    return true;
}

bool RoutedExperts::moves_kv(int64_t positions, bool give_back, const core::PooledKv* kv, bool left) const {
    if (kv == nullptr) kv = s_.kv;
    if (s_.kv == nullptr || sides_.empty()) return false;
    const core::ExpertCache& tier = sides_[0]->card.cache();
    const int64_t want = kv_step(positions, s_.kv_positions);
    return kv_moves(*kv, tier, want, give_back) || (left && give_back && tier.segmented() && kv->backed() > want);
}

bool RoutedExperts::hold_kv(int64_t positions, bool give_back, bool& refused, std::string& err, core::PooledKv* kv, bool left) {
    refused = false;
    if (kv == nullptr) kv = s_.kv;
    if (!moves_kv(positions, give_back, kv, left)) return true;
    ExpertSide& side = *sides_[0];
    core::ExpertCache& places = side.card.cache();
    // with several K/Vs the places below those one whole context's K/V takes never leave: a long chunk's buffers lie there
    if (const int64_t want = kv_step(positions, s_.kv_positions); !s_.more_kv.empty() && want > kv->backed() &&
        end_of(0) - places_in(places, places.mapped_bytes() - static_cast<int64_t>(kv->growth(want))) > taken_most_) {
        refused = true;
        return err = "the conversations' K/V together would pass one whole context's room on the card", false;
    }
    const core::OnDevice on(side.device());
    // nothing may be on its way into a place or out of one; a long chunk's buffers lie before the places that move
    if (!good(cudaStreamSynchronize(side.stream()), "the experts' work", err) || !settle_arrivals(err) || !land(true, err)) return false;
    const int64_t all = end_of(0);
    int64_t from = all - taken_;   // the first place without an expert afterwards
    KvMove m;
    m.want = kv_step(positions, s_.kv_positions), m.stream = side.stream(), m.log = s_.log;
    m.lend = [&](int64_t at) {
        from = at;
        heat_.lend(at, all);
        std::fill(owner_.begin() + at, owner_.begin() + all, kNobody);
    };
    const bool ok = move_kv(*kv, *s_.kv_pool, places, m, err);
    refused = m.refused;
    const int64_t live = places_in(places, places.mapped_bytes());
    taken_ = all - live;
    if (live <= from) return ok;
    // as in ready(): what lies behind an expert is read, too
    const size_t bytes = static_cast<size_t>(places.mapped_bytes() - places.bytes_of(from));
    heat_.reclaim(from, live);
    return good(cudaMemsetAsync(places.device_slot(static_cast<int32_t>(from)), 0, bytes, side.stream()), "clearing the experts' places", err) &&
           good(cudaStreamSynchronize(side.stream()), "clearing the experts' places", err) && ok;
}

void RoutedExperts::to_ram_forms() {
    std::atomic<size_t> next{0};
    const auto work = [&] {
        std::vector<uint8_t> room;
        for (size_t i; (i = next++) < s_.ranked.size();) {
            const auto [layer, e] = s_.ranked[i];
            uint8_t* const at = ram_.find(layer, e);
            if (const core::ExpertForm* f = size(layer).form; f != nullptr && at != nullptr) f->from_file(at, room);
        }
    };
    std::vector<std::jthread> crew;
    for (int t = kernels::cpu::threads_in_quota(static_cast<int>(std::thread::hardware_concurrency())); t > 1; --t) crew.emplace_back(work);   // and this one
    work();
}

bool RoutedExperts::hold(std::string& err) {
    RamExperts::Setup r;
    r.file = s_.file, r.n_expert = n_expert_, r.spares = ExpertCard::kLeaving * static_cast<int>(sides_.size());
    for (int l = 0; l < n_layers_; ++l) r.at.push_back(layout(l).file_at), r.bytes.push_back(layout(l).bytes);
    // the experts in places that may be lent and those off the cards, then copies of the other residents, those that will leave first before the rest
    uint64_t want = 0, residents = 0;
    for (size_t p = 0; p < s_.ranked.size(); ++p) {
        const bool stays = static_cast<int64_t>(p) < slots_ && !lendable(static_cast<int32_t>(p));
        (stays ? residents : want) += layout(s_.ranked[p].first).bytes;
        if (!stays) r.order.push_back(s_.ranked[p]);
    }
    for (int64_t p = slots_; p-- > 0;)
        if (!lendable(static_cast<int32_t>(p))) r.order.push_back(s_.ranked[static_cast<size_t>(p)]);
    if (want == 0) return true;
    const uint64_t largest = s_.model->shape().largest(false), reserve = core::plan_reserve(platform::ram_reserve());
    want += RamPlaces::spare_bytes(r.bytes, r.spares);
    platform::HostMemory hm;
    uint64_t room = platform::host_available_memory(hm) ? core::ram_tier_room(hm, reserve, true) : 0;
    if (room < want) {
        const uint64_t keep = core::file_cache_keep(hm.available, reserve, true, want, {static_cast<uint64_t>(n_expert_) * largest, 0});
        room = core::ram_tier_room(hm, reserve, true, keep);
    }
    room = std::min(room, s_.most_ram);
    r.room = std::min(room, want);
    // copies of residents, unless another stage has yet to load its experts: from half of the RAM still free, and none that
    // takes the available memory under the floor
    if (room > want && hm.available > want + kFreeBesideCopies && s_.all_layers)
        r.room += std::min({residents, (room - want) / 2, hm.available - want - kFreeBesideCopies});
    if (!ram_.open(r, err)) return false;
    to_ram_forms();
    held_bytes_ = 0;
    for (const auto& [layer, e] : s_.ranked)
        if (const uint8_t* at = ram_.find(layer, e)) blobs_[key(layer, e)] = at, held_bytes_ += layout(layer).bytes;
    if (const uint64_t rest = in_file_bytes(); rest > 0)
        basalt::log::warn(s_.log, "RAM holds %.1f GiB of the experts off the card, and %.1f GiB are read from the SSD when a token needs them (%s): more free RAM or a second card makes it faster",
                          static_cast<double>(held_bytes_) / 0x1p30, static_cast<double>(rest) / 0x1p30,
                          ram_.refused().empty() ? "it has no room for more" : ("the driver locks no more of it: " + ram_.refused()).c_str());
    return true;
}

uint64_t RoutedExperts::in_file_bytes() const {
    uint64_t n = 0;
    for (size_t k = 0; k < blobs_.size(); ++k)
        if (!in_ram(k) && heat_.slot_of(named(k).first, named(k).second) == core::ExpertHeat::kNone) n += size_of(k).bytes;
    return n;
}

void RoutedExperts::leave_ram(size_t key) {
    const auto [layer, e] = named(key);
    ram_.leave(layer, e);
    blobs_[key] = in_file(layer, e);
}

bool RoutedExperts::settle_arrivals(std::string& err) {
    for (const auto& side : sides_)
        if (!side->card.settled(err)) return false;
    for (uint8_t& a : arriving_)
        if (a == kByStream) a = 0;
    moved_ = false;
    return true;
}

bool RoutedExperts::land(bool wait, std::string& err) {
    for (const auto& side : sides_) {
        const core::OnDevice on(side->device());
        if (side->card.places() > 0 && !side->card.uploads().collect(wait, err)) return false;
    }
    std::erase_if(landing_, [&](const Landing& l) {
        if (!holds(l.slot)) return false;
        if (l.out != kNobody) arriving_[l.out] = 0;
        if (owner_[static_cast<size_t>(l.slot)] == l.in) leave_ram(l.in);
        return true;
    });
    return true;
}

bool RoutedExperts::begin(bool prompt, bool rounded, std::string& err) {
    if (n_layers_ == 0) return true;
    feed_ram_form_ = s_.model->ram_form_on_card() && !(rounded && rounds_);
    if (slots_ == 0) return missed_.clear(), true;
    if (moved_ && !settle_arrivals(err)) return false;
    if (!land(prompt, err)) return false;
    std::sort(missed_.begin(), missed_.end(), [&](const auto& a, const auto& b) {
        const double x = heat_.heat(a.first, a.second), y = heat_.heat(b.first, b.second);
        return x != y ? x > y : a < b;
    });
    for (const auto& [layer, e] : missed_) {
        if (prompt || (ram_.bytes() > 0 && ram_.empty() == 0)) break;
        const size_t in = key(layer, e);
        const auto takes = [&](size_t i) { return i < sides_.size() && sides_[i]->card.places() > 0; };
        const auto full = [&](size_t i) { return takes(i) && sides_[i]->card.uploads().room() == 0; };   // the coldest place may be on any card
        const bool first = takes(0), second = takes(1);
        if (!(first || second) || full(0) || full(1)) continue;
        const core::ExpertHeat::Card card = first == second ? core::ExpertHeat::Card::Any : second ? core::ExpertHeat::Card::Second : core::ExpertHeat::Card::First;
        if (arriving_[in] != 0 || heat_.slot_of(layer, e) != core::ExpertHeat::kNone) continue;   // or its layer sent it, and it stayed
        const int32_t slot = heat_.place_for(layer, e, {}, card);
        if (slot == core::ExpertHeat::kNone) continue;
        const size_t out = owner_[static_cast<size_t>(slot)];
        const core::ExpertSize leaving = size_in(slot);
        uint8_t* keep = nullptr;
        // an expert whose own upload has yet to land is not in the place, and is still where that upload reads it
        const bool swaps = !lendable(slot);   // else both keep their places in RAM
        if (swaps && !in_ram(out) && in_ram(in) && holds(slot)) {
            if ((keep = ram_.enter(named(out).first, named(out).second)) == nullptr) continue;   // it would be left to the file for good
            blobs_[out] = keep, arriving_[out] = kByUpload;
            landing_.push_back({slot, in, out});
        } else if (swaps && in_ram(in) && !holds(slot)) {
            landing_.push_back({slot, in, kNobody});   // `out` keeps its place in RAM, so this one gives its own back
        }
        heat_.take(layer, e, {}, card);
        owner_[static_cast<size_t>(slot)] = in;
        ExpertSide& side = side_of(slot);
        const core::OnDevice on(side.device());
        side.card.upload(slot - side.first, blob(layer, e), size(layer), in_ram(in), {keep, leaving});
        ++arrivals_;
    }
    missed_.clear();
    return true;
}

bool RoutedExperts::read_ahead(int layer, int rows, std::string& err) {
    for (const auto& side : sides_) side->card.forget_ahead();
    std::fill(sent_.begin(), sent_.end(), int8_t{-1});
    if (rows < kAheadRows) return true;
    std::vector<int32_t> e;   // an expert in the file would hold up the host, and one still on its way to RAM is not there yet
    for (int32_t i = 0; i < n_expert_; ++i) {
        const int32_t slot = heat_.slot_of(layer, i);
        if (slot != core::ExpertHeat::kNone && holds(slot)) continue;
        const size_t k = key(layer, i);
        if (!in_ram(k)) platform::advise_willneed(blobs_[k], size(layer).bytes);
        else if (arriving_[k] == 0) e.push_back(i);
    }
    // as many as the links took of the last layer's when the CPU had its share (beside()): what is sent now cannot go to the
    // CPU any more, and an expert the layer does not use is sent for nothing
    const size_t fit = static_cast<size_t>(sides_[0]->card.fit(size(layer)));
    size_t rings = 0;
    for (const auto& side : sides_) rings += static_cast<size_t>(side->card.parts());
    const size_t n = std::min({e.size(), rings * fit, ahead_rows_ == rows ? static_cast<size_t>(ahead_) : e.size()});
    std::partial_sort(e.begin(), e.begin() + static_cast<std::ptrdiff_t>(n), e.end(), [&](int32_t a, int32_t b) {
        const double x = heat_.heat(layer, a), y = heat_.heat(layer, b);
        return x != y ? x > y : a < b;
    });
    // each side gets the parts its link brings in the same time, the helper the hottest: it has the places for them, and
    // spare time to compute them
    std::vector<int> parts(sides_.size(), 0);
    for (size_t at = 0; at < n; at += fit) {
        size_t to = sides_.size();
        double least = 0.0;
        for (size_t i = 0; i < sides_.size(); ++i) {
            const double t = (parts[i] + 1 + beside_uploads(i, layer, rows) / static_cast<double>(fit)) / sides_[i]->link;
            if (parts[i] < sides_[i]->card.parts() && (to == sides_.size() || t < least)) to = i, least = t;
        }
        if (to == sides_.size()) break;
        ++parts[to];
    }
    size_t at = 0;
    for (size_t to = sides_.size(); to-- > 0;) {
        const core::OnDevice on(sides_[to]->device());
        for (int k = 0; k < parts[to]; ++k) {
            std::vector<ExpertCard::Source> part;
            for (const size_t end = std::min(n, at + fit); at < end; ++at) {
                part.push_back(source(layer, e[at]));
                sent_[static_cast<size_t>(e[at])] = static_cast<int8_t>(to);
            }
            if (!sides_[to]->card.send(part, size(layer), err, feed_ram_form_)) return false;
        }
    }
    return true;
}

std::vector<std::vector<RoutedExperts::Group>> RoutedExperts::deal(std::vector<Group> coming, int layer, int rows) const {
    std::vector<std::vector<Group>> of(sides_.size());
    if (sides_.size() == 1) return of[0] = std::move(coming), of;
    std::vector<Group> rest;
    for (Group& g : coming) {
        const int8_t to = sent_[static_cast<size_t>(g.expert)];
        (to < 0 ? rest : of[static_cast<size_t>(to)]).push_back(std::move(g));
    }
    // the experts with the most rows on the helper: the main card has the rest of the model to run
    std::stable_sort(rest.begin(), rest.end(), [](const Group& a, const Group& b) { return a.pairs.size() > b.pairs.size(); });
    const auto here = std::count(sent_.begin(), sent_.end(), int8_t{0}), there = std::count(sent_.begin(), sent_.end(), int8_t{1});
    const double uploads = static_cast<double>(here + there) + static_cast<double>(rest.size());
    const double back = beside_uploads(0, layer, rows), over = beside_uploads(1, layer, rows);
    const auto mine = std::clamp<std::ptrdiff_t>(static_cast<std::ptrdiff_t>((uploads + back + over) * sides_[0]->link - back + 0.5) - here, 0, std::ssize(rest));
    for (std::ptrdiff_t i = 0; i < std::ssize(rest); ++i) of[i < std::ssize(rest) - mine ? 1 : 0].push_back(std::move(rest[static_cast<size_t>(i)]));
    return of;
}

void RoutedExperts::time_cards() {
    if (timed_rows_ == 0) return;
    HostShare& share = host_share_.of(timed_rows_);
    bool known = true;
    double most = 0.0, all = 0.0;   // two cards compute at once: the layer waits for the later one
    for (const auto& side : sides_) {
        const core::OnDevice on(side->device());
        const double us = side->clock.read([&](int64_t experts, int64_t rows, double t) { share.card_took(experts, rows, t); });
        known &= us >= 0.0;
        most = std::max(most, us), all += us;
    }
    if (known && all > 0.0) share.card_part(most / all);
    timed_rows_ = 0;
}

std::vector<RoutedExperts::Group> RoutedExperts::beside(std::vector<Group>& coming, int layer, int chunk_rows, int64_t experts) {
    std::vector<Group> cpu;
    ahead_ = -1;
    time_cards();
    const int most = sides_[0]->beside_pairs(layer);
    if (most == 0 || coming.empty() || share_.empty()) return cpu;
    double rate = 0.0;   // experts a microsecond over every link
    for (const MissShare& m : share_)
        if (m.link()) rate += 1.0 / m.link_us()[static_cast<size_t>(layer)];
    if (rate <= 0.0) return cpu;
    if (host_share_.measured() && clocked_++ % CardClock::kEvery == 0) timed_rows_ = chunk_rows;
    HostShare& share = host_share_.of(chunk_rows);
    HostShare::Layer l{size(layer).bytes, 1.0 / rate, 0.0, experts, static_cast<int64_t>(chunk_rows) * k_, most, static_cast<int>(coming.size())};
    int on_way = 0;
    for (const auto& side : sides_) on_way += side->card.on_way();
    bool refused = false;
    {   // the links' part of the layer had nothing been sent ahead: the next layer's read_ahead
        std::vector<int32_t> rows;
        for (const Group& g : coming)
            if (in_ram(key(layer, g.expert))) rows.push_back(static_cast<int32_t>(g.pairs.size()));
        std::sort(rows.begin(), rows.end(), std::greater<>());
        const int n = static_cast<int>(rows.size());
        l.busy_us = static_cast<double>(std::ssize(coming) - n) / rate;
        ahead_ = share.to_link(rows.data(), n, l);
        refused = ahead_ == n;
        if (refused && share.due(rows.data(), n, l)) ahead_ = std::max(0, n - share.threads());   // some stay for the CPU
    }
    // the CPU reads an expert where RAM holds it; one already on its way up stays with its card
    const auto mine = std::stable_partition(coming.begin(), coming.end(), [&](const Group& g) { return !in_ram(key(layer, g.expert)) || sent_[static_cast<size_t>(g.expert)] >= 0; });
    std::stable_sort(mine, coming.end(), [](const Group& a, const Group& b) { return a.pairs.size() > b.pairs.size(); });
    std::vector<int32_t> rows;
    for (auto g = mine; g != coming.end(); ++g) rows.push_back(static_cast<int32_t>(g->pairs.size()));
    const int n = static_cast<int>(rows.size());
    const auto sent = std::count_if(coming.begin(), mine, [&](const Group& g) { return sent_[static_cast<size_t>(g.expert)] >= 0; });
    l.busy_us = static_cast<double>(mine - coming.begin() - sent + on_way) / rate;
    int to_link = share.to_link(rows.data(), n, l);
    if (to_link == n) {
        if (!refused) (void) share.due(rows.data(), n, l);
        to_link -= share.again(rows.data(), n, l);
    }
    if (to_link == n) return cpu;
    cpu.assign(std::make_move_iterator(mine + to_link), std::make_move_iterator(coming.end()));
    coming.erase(mine + to_link, coming.end());
    return cpu;
}

std::vector<std::vector<RoutedExperts::Group>> RoutedExperts::share(int layer, std::vector<Group>& missed) {
    std::vector<std::vector<Group>> of(sides_.size());
    // the hottest to the cards, where they may stay; an expert in the file would hold up the host
    const auto end = std::partition(missed.begin(), missed.end(), [&](const Group& g) { return in_ram(key(layer, g.expert)); });
    std::sort(missed.begin(), end, [&](const Group& a, const Group& b) {
        const double x = heat_.heat(layer, a.expert), y = heat_.heat(layer, b.expert);
        return x != y ? x > y : a.expert < b.expert;
    });
    const std::ptrdiff_t in_ram = end - missed.begin();
    std::ptrdiff_t at = 0;
    for (size_t i = 0; i < sides_.size() && at < in_ram; ++i) {
        const std::ptrdiff_t left = std::ssize(missed) - at;
        const double busy = uploads_us(i, layer);
        std::ptrdiff_t n = share_[i].to_card(layer, static_cast<int>(left), busy);
        const bool look = n == left && in_ram == std::ssize(missed) && share_[i].again(layer, static_cast<int>(left), busy);
        if (look) --n;
        for (n = std::min(n, in_ram - at); n > 0; --n) of[i].push_back(std::move(missed[static_cast<size_t>(at++)]));
        if (look) break;   // the last one is the CPU's
    }
    missed.erase(missed.begin(), missed.begin() + at);
    return of;
}

bool RoutedExperts::launch_held(ExpertSide& side, const ExpertSide::Rows& rows, bool prompt, std::vector<Group>& g, const std::vector<const uint8_t*>& blobs,
                                const std::vector<int32_t>& places, std::string& err) {
    if (g.empty()) return true;
    const core::OnDevice on(side.device());
    // an expert that came out of RAM beside the tokens lies as it did there
    if (!s_.model->ram_form_on_card()) return side.card.turn(places, size(rows.layer), false, err) && launch(side, rows, g, blobs, false, err);
    // rounded products read the file's form; a token's read RAM's, and a place is turned when a token first uses it; a short
    // prompt's exact products read each place as it lies
    if ((rows.rounded || !prompt) && !side.card.turn(places, size(rows.layer), !rows.rounded, err)) return false;
    std::vector<Group> of[2];
    std::vector<const uint8_t*> at[2];
    for (size_t i = 0; i < g.size(); ++i) {
        const size_t f = side.card.ram_form(places[i]) ? 1 : 0;
        of[f].push_back(std::move(g[i])), at[f].push_back(blobs[i]);
    }
    return launch(side, rows, of[0], at[0], false, err) && launch(side, rows, of[1], at[1], true, err);
}

bool RoutedExperts::launch(ExpertSide& side, const ExpertSide::Rows& r, const std::vector<Group>& g, const std::vector<const uint8_t*>& blobs, bool ram_form,
                           std::string& err) {
    if (timed_rows_ == 0 || g.empty()) return side.launch(r, g, blobs, ram_form, err);
    const core::OnDevice on(side.device());
    int64_t pairs = 0;
    for (const Group& x : g) pairs += std::ssize(x.pairs);
    return good(side.clock.begin(side.stream()), "the products' time", err) && side.launch(r, g, blobs, ram_form, err) &&
           good(side.clock.end(side.stream(), std::ssize(g), pairs), "the products' time", err);
}

bool RoutedExperts::stream_missing(ExpertSide& side, const Call& c, const ExpertSide::Rows& rows, std::vector<Group>& g, std::string& err) {
    const core::OnDevice on(side.device());
    ExpertCard& card = side.card;
    std::vector<int> group_of(static_cast<size_t>(n_expert_), -1);
    for (size_t i = 0; i < g.size(); ++i) group_of[static_cast<size_t>(g[i].expert)] = static_cast<int>(i);
    const auto run = [&](ExpertCard::Part& b) {
        std::vector<Group> part;
        std::vector<const uint8_t*> dev;
        std::vector<size_t> at_part;
        for (size_t i = 0; i < b.experts.size(); ++i) {
            const int at = std::exchange(group_of[static_cast<size_t>(b.experts[i])], -1);
            if (at < 0) continue;
            part.push_back(std::move(g[static_cast<size_t>(at)]));
            dev.push_back(b.blob(i));
            at_part.push_back(i);
        }
        return part.empty() || (card.wait(b, err) && launch(side, rows, part, dev, b.ram_form, err) && card.done(b, stay(side, c.layer, part, at_part), err));
    };
    while (card.ahead() > 0)
        if (!run(card.take())) return false;
    std::vector<ExpertCard::Source> rest;   // what read_ahead did not bring
    for (const Group& e : g)
        if (group_of[static_cast<size_t>(e.expert)] >= 0) rest.push_back(source(c.layer, e.expert));
    const size_t fit = static_cast<size_t>(card.fit(size(c.layer)));
    for (size_t at = 0; at < rest.size(); at += fit) {
        const auto first = rest.begin() + static_cast<std::ptrdiff_t>(at);
        if (!card.send({first, first + static_cast<std::ptrdiff_t>(std::min(fit, rest.size() - at))}, size(c.layer), err, feed_ram_form_) || !run(card.take())) return false;
    }
    return true;
}

/// The uploaded experts now used more than the card's residents, which give them their places.
std::vector<ExpertCard::Stay> RoutedExperts::stay(const ExpertSide& side, int layer, const std::vector<Group>& g, const std::vector<size_t>& at) {
    std::vector<ExpertCard::Stay> v;
    for (size_t i = 0; i < g.size(); ++i) {
        const core::ExpertHeat::Card on = side.helper() ? core::ExpertHeat::Card::Second : core::ExpertHeat::Card::First;
        const int32_t slot = heat_.place_for(layer, g[i].expert, {layer}, on);
        if (slot == core::ExpertHeat::kNone || !holds(slot)) continue;   // not into a place with an upload on its way
        const size_t in = key(layer, g[i].expert), out = owner_[static_cast<size_t>(slot)];
        ExpertCard::Stay e{at[i], slot - side.first, nullptr, size_in(slot)};
        if (!lendable(slot) && !in_ram(out) && in_ram(in)) {   // into the place its successor's upload has read; a smaller one leaves it to the file for good
            if ((e.keep = ram_.hand_over(named(in), named(out))) == nullptr) continue;
            blobs_[in] = in_file(layer, g[i].expert);
            blobs_[out] = e.keep, arriving_[out] = kByStream;
        }
        heat_.take(layer, g[i].expert, {layer}, on);
        owner_[static_cast<size_t>(slot)] = in;
        v.push_back(e);
    }
    moved_ |= !v.empty();
    arrivals_ += static_cast<int64_t>(v.size());
    return v;
}

bool RoutedExperts::run(const Call& c, std::string& err) {
    core::progress_beat();   // a layer's routing is here: a long chunk from slow RAM or a slow drive is no stall
    const int pairs = c.rows * k_;
    std::vector<int> group_of(static_cast<size_t>(n_expert_), -1);
    std::vector<Group> all;
    for (int p = 0; p < pairs; ++p) {
        if (c.ids[p] < 0) return err = core::invalid_number("the router of expert layer " + std::to_string(c.layer) + ", row " + std::to_string(p / k_) + " of " + std::to_string(c.rows)), false;
        int& g = group_of[static_cast<size_t>(c.ids[p])];
        if (g < 0) g = static_cast<int>(all.size()), all.push_back({c.ids[p], {}});
        all[static_cast<size_t>(g)].pairs.push_back(p);
    }
    const auto arriving = [&](const Group& g) { return arriving_[key(c.layer, g.expert)] != 0; };
    if (std::any_of(all.begin(), all.end(), arriving) && !(settle_arrivals(err) && land(true, err))) return false;
    // the uploads that have landed since the last layer hold up no link, and their experts are in their places
    if (!c.prompt && std::any_of(sides_.begin(), sides_.end(), [](const auto& s) { return s->card.uploads().under_way() > 0; }) && !land(false, err)) return false;
    std::vector<std::vector<Group>> here(sides_.size());
    std::vector<std::vector<const uint8_t*>> places(sides_.size());
    std::vector<std::vector<int32_t>> held(sides_.size());   // the same experts' places, counted on their card
    std::vector<Group> coming, missed;
    const std::ptrdiff_t experts = std::ssize(all);
    ram_ids_.assign(static_cast<size_t>(pairs), -1);
    file_ids_.assign(static_cast<size_t>(pairs), -1);
    std::memset(c.off, 0, static_cast<size_t>(pairs));
    const bool counted = !uncounted_;
    if (counted) lookups_ += pairs;
    for (int r = 0; counted && r < c.rows; ++r) {
        const double w = heat_.use_weight(r, c.rows) * (c.prompt ? s_.prompt_use : 1.0);
        for (int j = 0; j < k_; ++j) heat_.use(c.layer, c.ids[r * k_ + j], w);
    }
    for (Group& g : all) {
        const int32_t slot = heat_.slot_of(c.layer, g.expert);
        if (slot != core::ExpertHeat::kNone && holds(slot)) {
            if (counted) hits_ += static_cast<int64_t>(g.pairs.size());
            const size_t on = side_of(slot).helper() ? 1 : 0;
            places[on].push_back(on_card(slot));
            held[on].push_back(slot - side_of(slot).first);
            here[on].push_back(std::move(g));
            continue;
        }
        if (!c.prompt && counted) missed_.emplace_back(c.layer, g.expert);
        if (const size_t k = key(c.layer, g.expert); c.rows < kAheadRows && !in_ram(k)) platform::advise_willneed(blobs_[k], size(c.layer).bytes);
        (c.prompt && (c.rounded || static_cast<int>(g.pairs.size()) >= kStreamPairs) ? coming : missed).push_back(std::move(g));
    }
    ahead_rows_ = -1;
    std::vector<Group> cpu = c.prompt && c.rounded && rounds_ ? beside(coming, c.layer, c.rows, experts) : std::vector<Group>{};
    if (ahead_ >= 0) ahead_rows_ = c.rows;
    std::vector<std::vector<Group>> up = c.prompt ? deal(std::move(coming), c.layer, c.rows) : share(c.layer, missed);
    bool ram = false, file = false;
    const bool alike = s_.model->ram_form(c.layer) == nullptr;   // then one call computes both
    for (const Group& g : missed) {   // the CPU's
        const bool in = in_ram(key(c.layer, g.expert));
        (in ? ram : file) = true;
        for (const int32_t p : g.pairs) c.off[p] = 1, (in || alike ? ram_ids_ : file_ids_)[static_cast<size_t>(p)] = g.expert;
    }
    ExpertSide::Rows rows;
    rows.layer = c.layer, rows.rows = c.rows, rows.alone = c.prompt && c.rows > kSharedRows, rows.rounded = rounds_ && c.rounded;
    rows.x = c.x, rows.host_x = c.host_x, rows.out = c.out, rows.host_out = c.host_out;
    if (rows.alone && sides_.size() > 1) {
        landed_ = 0;
        for (const std::vector<Group>* gs : {&here[1], &up[1]})
            for (const Group& g : *gs) landed_ += g.pairs.size();
    }
    if (!cpu.empty()) {   // behind the rows, before the layer's uploads
        std::vector<const uint8_t*> in_host;
        for (const Group& g : cpu) in_host.push_back(blob(c.layer, g.expert));
        if (!sides_[0]->beside_begin(rows, cpu, in_host, err)) return false;
    }
    for (size_t i = sides_.size(); i-- > 0;) {   // the helper first: the main card still has the mixer
        ExpertSide& side = *sides_[i];
        side.begin();
        if (side.helper() && !rows.alone)
            for (const std::vector<Group>* gs : {&here[i], &up[i]})
                for (const Group& g : *gs)
                    for (const int32_t p : g.pairs) c.off[p] = 1;
        if (!launch_held(side, rows, c.prompt, here[i], places[i], held[i], err) || !stream_missing(side, c, rows, up[i], err)) return false;
    }
    ExpertModel::Host h;
    h.layer = c.layer, h.x = c.host_x, h.out = c.host_out, h.rows = c.rows;
    h.blobs = &blobs_[key(c.layer, 0)], h.ids = ram_ids_.data(), h.ram_form = true;
    const auto t0 = std::chrono::steady_clock::now();
    if ((ram || (file && alike)) && !s_.model->on_cpu(h, err)) return false;
    if (ram && !file && !c.prompt)
        for (MissShare& m : share_)
            m.cpu_took(c.layer, static_cast<int>(missed.size()), std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    h.ids = file_ids_.data(), h.ram_form = false;
    if (file && !alike && !s_.model->on_cpu(h, err)) return false;
    if (!cpu.empty()) {
        double cpu_us = 0.0, steps_us = 0.0;
        int64_t pairs_cpu = 0, most = 0;
        for (const Group& g : cpu) pairs_cpu += std::ssize(g.pairs), most = std::max<int64_t>(most, std::ssize(g.pairs));
        if (!sides_[0]->beside_end(cpu_us, steps_us, err)) return false;
        host_share_.of(c.rows).took(static_cast<int>(cpu.size()), pairs_cpu, static_cast<int32_t>(most), size(c.layer).bytes, cpu_us, steps_us);
    }
    return sides_.size() == 1 || sides_[1]->returned(s_.stream, err);
}

}  // namespace basalt::oldgpu
