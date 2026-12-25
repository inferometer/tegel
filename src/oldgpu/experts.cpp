// src/oldgpu/experts.cpp - see experts.hpp.
#include "oldgpu/experts.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstring>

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
    drop_ram();
}

std::vector<ExpertSide::Setup> RoutedExperts::sides_of(const Setup& s) {
    std::vector<ExpertSide::Setup> sides;
    if (s.model == nullptr) return sides;
    std::vector<int> cards = {s.device};
    if (s.helper >= 0) cards.push_back(s.helper);
    ExpertSide::Setup e;
    e.model = s.model, e.max_rows = s.max_rows, e.stream = s.stream;
    // every card computes a long chunk alike
    e.rounds = s.rounds && s.max_rows > kSharedRows && std::all_of(cards.begin(), cards.end(), [&](int d) {
        const core::OnDevice on(d);
        return s.model->rounds();
    });
    for (const int d : cards) {
        e.device = d, e.reader = s.device, e.helper = !sides.empty();
        // full chunks keep the main card's experts waiting for the layer's other work, so its link runs further ahead
        e.parts = s.full_chunks && cards.size() > 1 && !e.helper ? kLongRing : kRing;
        sides.push_back(e);
    }
    return sides;
}

uint64_t RoutedExperts::bytes(const Setup& s, size_t i) {
    const std::vector<ExpertSide::Setup> sides = sides_of(s);
    return i < sides.size() ? ExpertSide::bytes(sides[i]) : 0;
}

bool RoutedExperts::open(const Setup& s, std::string& err) {
    s_ = s;
    if (s.model == nullptr) return true;
    const ExpertShape& shape = s.model->shape();
    n_layers_ = static_cast<int>(shape.layers.size()), n_expert_ = shape.n_expert, k_ = shape.n_used;
    place_bytes_ = shape.largest(false);
    for (const ExpertSide::Setup& e : sides_of(s)) {
        rounds_ = e.rounds;
        sides_.push_back(std::make_unique<ExpertSide>());
        if (!sides_.back()->open(e, err)) return false;
    }
    sent_.assign(static_cast<size_t>(n_expert_), -1);
    return true;
}

bool RoutedExperts::fill(uint64_t keep_free, std::string& err) {
    if (n_layers_ == 0) return true;
    const int64_t every = total();
    // a place is as large as the expert it starts with; the size classes, smallest first, say which others it takes
    const auto place = [&](int layer) { return static_cast<int64_t>((size(layer).bytes + size(layer).zeros + 255) / 256 * 256); };
    std::vector<int64_t> sizes;
    for (int l = 0; l < n_layers_; ++l) sizes.push_back(place(l));
    std::sort(sizes.begin(), sizes.end());
    sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
    std::vector<int32_t> layer_size;
    for (int l = 0; l < n_layers_; ++l) layer_size.push_back(static_cast<int32_t>(std::lower_bound(sizes.begin(), sizes.end(), place(l)) - sizes.begin()));
    for (const auto& side : sides_) {
        const core::OnDevice on(side->device());
        size_t room = 0, all = 0;
        if (!good(cudaMemGetInfo(&room, &all), "free memory", err)) return false;
        const uint64_t kept = keep_free + core::ExpertCache::kReadPast;
        int64_t left = room > kept ? static_cast<int64_t>(room - kept) : 0;
        side->first = static_cast<int32_t>(slots_);
        while (slots_ < every && (left -= place(s_.ranked[static_cast<size_t>(slots_)].first)) >= 0) ++slots_;
    }
    heat_.open(n_layers_, n_expert_, slots_, s_.ranked, layer_size, core::ExpertHeat::kHalfLife, sides_.size() > 1 ? sides_[1]->first : core::ExpertHeat::kNone);
    place_.assign(static_cast<size_t>(every), -1);
    in_file_ = every - slots_;
    for (int64_t i = 0; i < slots_; ++i) owner_.push_back(key(s_.ranked[static_cast<size_t>(i)].first, s_.ranked[static_cast<size_t>(i)].second));
    double links = 0.0;
    for (size_t i = 0; i < sides_.size(); ++i) {
        ExpertSide& side = *sides_[i];
        const core::OnDevice on(side.device());
        std::vector<ExpertCard::Resident> from;
        for (int64_t p = side.first, end = i + 1 < sides_.size() ? sides_[i + 1]->first : slots_; p < end; ++p) {
            const auto [layer, e] = s_.ranked[static_cast<size_t>(p)];
            from.push_back({blob(layer, e), size(layer)});
        }
        if (!side.card.fill(from, n_layers_, n_expert_, err) || (sides_.size() > 1 && !side.card.time_link(side.link, err))) return false;
        links += side.link;
    }
    for (const auto& side : sides_) side->link /= links;
    return true;
}

void RoutedExperts::drop_ram() {
    if (ram_.data() != nullptr && !ram_.allocation_pinned()) core::unpin_ram(ram_.data(), ram_pin_);
    ram_.reset();
    ram_pin_ = {};
}

bool RoutedExperts::hold(std::string& err) {
    if (in_file_ == 0) return true;
    const int64_t spare = ExpertCard::kUploads * static_cast<int64_t>(sides_.size());
    const uint64_t want = static_cast<uint64_t>(in_file_ + spare) * place_bytes_, reserve = core::plan_reserve(platform::ram_reserve());
    platform::HostMemory hm;
    uint64_t room = platform::host_available_memory(hm) ? core::ram_tier_room(hm, reserve, true) : 0;
    if (room < want) {
        const uint64_t keep = core::file_cache_keep(hm.available, reserve, true, want, {static_cast<uint64_t>(n_expert_) * place_bytes_, 0});
        room = core::ram_tier_room(hm, reserve, true, keep);
    }
    room = std::min(room, s_.most_ram);
    int64_t places = static_cast<int64_t>(std::min(room, want) / place_bytes_);
    // copies of residents, unless another stage has yet to load its experts: from half of the RAM still free, and none that
    // takes the available memory under the floor
    if (room > want + 2 * place_bytes_ && hm.available > want + kFreeBesideCopies && s_.all_layers)
        places += std::min({slots_, static_cast<int64_t>((room - want) / 2 / place_bytes_), static_cast<int64_t>((hm.available - want - kFreeBesideCopies) / place_bytes_)});
    const int64_t n = places - spare;
    const uint64_t bytes = static_cast<uint64_t>(places) * place_bytes_;
    const auto mapped = [&](const std::string& why) {
        drop_ram();
        basalt::log::warn(s_.log, "%lld experts are read from the mapped file: %s", static_cast<long long>(in_file_), why.c_str());
        return true;
    };
    if (n <= 0) return mapped("not enough free RAM to hold them");
    if (!ram_.allocate(bytes, true, true, false)) return mapped("their RAM was refused");
    // the experts off the cards, then copies of the residents that will leave first
    const int64_t off = std::min(n, in_file_);
    std::vector<std::pair<int32_t, int32_t>> held(s_.ranked.begin() + slots_ - (n - off), s_.ranked.begin() + slots_ + off);
    std::sort(held.begin(), held.end());   // neighbours in the file are read together
    core::LoadPlan plan;
    const int file = plan.file(s_.file.path);
    for (int64_t i = 0; i < n; ++i) {
        const auto [layer, e] = held[static_cast<size_t>(i)];
        core::LoadItem item;
        item.file = file;
        item.off = s_.file.offset + layout(layer).file_at + static_cast<uint64_t>(e) * layout(layer).bytes;
        item.bytes = layout(layer).bytes;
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
    in_file_ -= off;
    if (in_file_ > 0) basalt::log::warn(s_.log, "%lld experts are read from the mapped file: the RAM holds no more", static_cast<long long>(in_file_));
    return true;
}

bool RoutedExperts::bring_back(int32_t slot, size_t expert, int32_t p, std::string& err) {
    const ExpertSide& side = side_of(slot);
    const core::OnDevice on(side.device());
    place_[expert] = p;
    arriving_[static_cast<size_t>(p)] = 1;
    moved_ = true;
    return good(cudaMemcpyAsync(place(p), on_card(slot), bytes_of(expert), cudaMemcpyDeviceToHost, side.stream()), "an expert's way back", err);
}

bool RoutedExperts::settle_arrivals(std::string& err) {
    for (const auto& side : sides_)
        if (!good(cudaStreamSynchronize(side->stream()), "an expert's way back", err) || !side->card.settled(err)) return false;
    std::fill(arriving_.begin(), arriving_.end(), uint8_t{0});
    moved_ = false;
    return true;
}

bool RoutedExperts::begin(bool prompt, std::string& err) {
    if (slots_ == 0) return true;
    if (moved_ && !settle_arrivals(err)) return false;
    for (const auto& side : sides_) {
        const core::OnDevice on(side->device());
        if (side->card.places() > 0 && !side->card.uploads().collect(prompt, err)) return false;
    }
    std::erase_if(landing_, [&](const auto& l) {
        if (!holds(l.first)) return false;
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
        ExpertCard::Size size;
    };
    std::vector<Start> starts;
    const auto room = [&] {   // the coldest place may be on any card
        return std::all_of(sides_.begin(), sides_.end(), [&](const auto& side) {
            return side->card.places() == 0 || std::count_if(starts.begin(), starts.end(), [&](const Start& s) { return &side_of(s.slot) == side.get(); }) < side->card.uploads().room();
        });
    };
    bool back = false;
    for (const auto& [layer, e] : missed_) {
        if (prompt || !room() || (places_ > 0 && spare_.empty())) break;
        const int32_t slot = heat_.take(layer, e);
        if (slot == core::ExpertHeat::kNone) continue;
        const size_t in = key(layer, e), out = std::exchange(owner_[static_cast<size_t>(slot)], in);
        // an expert whose own upload has yet to land is not in the place, and is still where that upload reads it
        if (place_[out] < 0 && place_[in] >= 0 && holds(slot)) {
            if (!bring_back(slot, out, spare_.back(), err)) return false;
            spare_.pop_back();
            back = true;
            landing_.emplace_back(slot, in);
        }
        starts.push_back({slot, blob(layer, e), size(layer)});
    }
    missed_.clear();
    if (back && !settle_arrivals(err)) return false;
    for (const Start& s : starts) {
        ExpertSide& side = side_of(s.slot);
        const core::OnDevice on(side.device());
        side.card.uploads().start(s.slot - side.first, on_card(s.slot), s.from, s.size.bytes, s.size.zeros);
    }
    return true;
}

bool RoutedExperts::read_ahead(int layer, int rows, std::string& err) {
    for (const auto& side : sides_) side->card.forget_ahead();
    std::fill(sent_.begin(), sent_.end(), int8_t{-1});
    if (rows < kAheadRows) return true;
    std::vector<int32_t> e;   // an expert in the file would hold up the host, and one still on its way to RAM is not there yet
    for (int32_t i = 0; i < n_expert_; ++i) {
        const int32_t slot = heat_.slot_of(layer, i), p = place_[key(layer, i)];
        if ((slot == core::ExpertHeat::kNone || !holds(slot)) && p >= 0 && arriving_[static_cast<size_t>(p)] == 0) e.push_back(i);
    }
    const size_t n = std::min<size_t>(e.size(), sides_.size() * kLongRing * ExpertCard::kPartExperts);
    std::partial_sort(e.begin(), e.begin() + static_cast<std::ptrdiff_t>(n), e.end(), [&](int32_t a, int32_t b) {
        const double x = heat_.heat(layer, a), y = heat_.heat(layer, b);
        return x != y ? x > y : a < b;
    });
    // each side gets the parts its link brings in the same time, the helper the hottest: it has the places for them, and
    // spare time to compute them
    std::vector<int> parts(sides_.size(), 0);
    for (size_t at = 0; at < n; at += ExpertCard::kPartExperts) {
        size_t to = sides_.size();
        double least = 0.0;
        for (size_t i = 0; i < sides_.size(); ++i) {
            const double t = (parts[i] + 1 + beside_uploads(i, rows) / ExpertCard::kPartExperts) / sides_[i]->link;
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
            for (const size_t end = std::min(n, at + ExpertCard::kPartExperts); at < end; ++at) {
                part.push_back(source(layer, e[at]));
                sent_[static_cast<size_t>(e[at])] = static_cast<int8_t>(to);
            }
            if (!sides_[to]->card.send(part, size(layer), err)) return false;
        }
    }
    return true;
}

std::vector<std::vector<RoutedExperts::Group>> RoutedExperts::deal(std::vector<Group> coming, int rows) const {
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
    const double back = beside_uploads(0, rows), over = beside_uploads(1, rows);
    const auto mine = std::clamp<std::ptrdiff_t>(static_cast<std::ptrdiff_t>((uploads + back + over) * sides_[0]->link - back + 0.5) - here, 0, std::ssize(rest));
    for (std::ptrdiff_t i = 0; i < std::ssize(rest); ++i) of[i < std::ssize(rest) - mine ? 1 : 0].push_back(std::move(rest[static_cast<size_t>(i)]));
    return of;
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
        return part.empty() || (card.wait(b, err) && side.launch(rows, part, dev, err) && card.done(b, stay(side, c.layer, part, at_part), err));
    };
    while (card.ahead() > 0)
        if (!run(card.take())) return false;
    std::vector<ExpertCard::Source> rest;   // what read_ahead did not bring
    for (const Group& e : g)
        if (group_of[static_cast<size_t>(e.expert)] >= 0) rest.push_back(source(c.layer, e.expert));
    for (size_t at = 0; at < rest.size(); at += ExpertCard::kPartExperts) {
        const auto first = rest.begin() + static_cast<std::ptrdiff_t>(at);
        if (!card.send({first, first + static_cast<std::ptrdiff_t>(std::min<size_t>(ExpertCard::kPartExperts, rest.size() - at))}, size(c.layer), err) || !run(card.take())) return false;
    }
    return true;
}

/// The uploaded experts now used more than the card's residents, which give them their places.
std::vector<ExpertCard::Stay> RoutedExperts::stay(const ExpertSide& side, int layer, const std::vector<Group>& g, const std::vector<size_t>& at) {
    std::vector<ExpertCard::Stay> v;
    for (size_t i = 0; i < g.size(); ++i) {
        const int32_t slot = heat_.take(layer, g[i].expert, {layer}, side.helper() ? core::ExpertHeat::Card::Second : core::ExpertHeat::Card::First);
        if (slot == core::ExpertHeat::kNone) continue;
        const size_t in = key(layer, g[i].expert), out = std::exchange(owner_[static_cast<size_t>(slot)], in);
        ExpertCard::Stay e{at[i], slot - side.first, nullptr, bytes_of(out)};
        if (place_[out] < 0 && place_[in] >= 0) {
            const int32_t p = place_[out] = std::exchange(place_[in], -1);
            arriving_[static_cast<size_t>(p)] = 1;
            e.keep = place(p);
        }
        v.push_back(e);
    }
    moved_ |= !v.empty();
    return v;
}

bool RoutedExperts::run(const Call& c, std::string& err) {
    const int pairs = c.rows * k_;
    std::vector<int> group_of(static_cast<size_t>(n_expert_), -1);
    std::vector<Group> all;
    for (int p = 0; p < pairs; ++p) {
        int& g = group_of[static_cast<size_t>(c.ids[p])];
        if (g < 0) g = static_cast<int>(all.size()), all.push_back({c.ids[p], {}});
        all[static_cast<size_t>(g)].pairs.push_back(p);
    }
    std::vector<std::vector<Group>> here(sides_.size());
    std::vector<std::vector<const uint8_t*>> places(sides_.size());
    std::vector<Group> coming;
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
        if (slot != core::ExpertHeat::kNone && holds(slot)) {
            hits_ += static_cast<int64_t>(g.pairs.size());
            const size_t on = side_of(slot).helper() ? 1 : 0;
            places[on].push_back(on_card(slot));
            here[on].push_back(std::move(g));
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
    if (wait && !settle_arrivals(err)) return false;
    ExpertSide::Rows rows;
    rows.layer = c.layer, rows.rows = c.rows, rows.alone = c.prompt && c.rows > kSharedRows, rows.rounded = rounds_ && rows.alone;
    rows.x = c.x, rows.host_x = c.host_x, rows.out = c.out, rows.host_out = c.host_out;
    std::vector<std::vector<Group>> up = deal(std::move(coming), c.rows);
    if (rows.alone && sides_.size() > 1) {
        landed_ = 0;
        for (const std::vector<Group>* gs : {&here[1], &up[1]})
            for (const Group& g : *gs) landed_ += g.pairs.size();
    }
    for (size_t i = sides_.size(); i-- > 0;) {   // the helper first: the main card still has the mixer
        ExpertSide& side = *sides_[i];
        side.begin();
        if (side.helper() && !rows.alone)
            for (const std::vector<Group>* gs : {&here[i], &up[i]})
                for (const Group& g : *gs)
                    for (const int32_t p : g.pairs) c.off[p] = 1;
        if (!side.launch(rows, here[i], places[i], err) || !stream_missing(side, c, rows, up[i], err)) return false;
    }
    ExpertModel::Host h;
    h.layer = c.layer, h.x = c.host_x, h.out = c.host_out, h.rows = c.rows;
    h.base = ram_.data(), h.stride = place_bytes_, h.count = static_cast<int>(places_), h.place = ram_ids_.data();
    if (ram && !s_.model->on_cpu(h, err)) return false;
    h.base = in_file(c.layer, 0), h.stride = layout(c.layer).bytes, h.count = n_expert_, h.place = file_ids_.data();
    if (file && !s_.model->on_cpu(h, err)) return false;
    return sides_.size() == 1 || sides_[1]->returned(s_.stream, err);
}

}  // namespace basalt::oldgpu
