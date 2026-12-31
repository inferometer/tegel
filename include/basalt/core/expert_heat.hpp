// include/basalt/core/expert_heat.hpp - which experts a tier holds, by recent use: free of CUDA, so a CPU test drives it.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

namespace basalt::core {

/// The same (layer, expert) in the same order, but of the first n, for any n, no more than `share` are of the layers `held` names
/// while there are others: a few places then do not nearly all start with the layers of the most uses.
template <class Held>
std::vector<std::pair<int32_t, int32_t>> at_most(const std::vector<std::pair<int32_t, int32_t>>& ranked, double share, const Held& held) {
    std::vector<size_t> of[2];
    for (size_t i = 0; i < ranked.size(); ++i) of[held(ranked[i].first) ? 1 : 0].push_back(i);
    std::vector<std::pair<int32_t, int32_t>> order;
    size_t at[2] = {0, 0};
    while (order.size() < ranked.size()) {
        const bool others = at[0] < of[0].size(), any = at[1] < of[1].size();
        const bool fits = static_cast<double>(at[1] + 1) <= share * static_cast<double>(order.size() + 1);
        const size_t k = !others || (any && fits && of[1][at[1]] < of[0][at[0]]) ? 1 : 0;
        order.push_back(ranked[of[k][at[k]++]]);
    }
    return order;
}

/// Residency of `slots` places.  Every use of an expert adds to its heat, and heat halves every `half_life` tokens; an
/// expert takes the coldest place that is large enough for it (or of its own size) once it is hotter than the one there by
/// `kMargin`.
class ExpertHeat {
public:
    static constexpr double kHalfLife = 300.0;
    static constexpr double kMargin = 1.5;
    static constexpr double kFarLives = 768.0;   ///< half-lives: 2^768 beside a weight of 1e60 and all of a chunk's uses stays finite
    static constexpr int32_t kNone = -1;
    enum class Card { First, Second, Any };
    /// The last expert that has run: a layer after it gives up no place, nor does its own while a later expert is the coldest.
    struct Ran {
        int64_t layer = std::numeric_limits<int64_t>::max();
        int64_t expert = std::numeric_limits<int64_t>::max();
    };

    /// `ranked`: (layer, expert), hottest first.  The first `slots` start resident, pair i in place i, and the order
    /// breaks ties until experts have been used.  `layer_size`: the size class of each layer's experts, 0 the smallest
    /// (empty: all alike); a place has the class of the expert it starts with.  `second_card`: the places from it on are
    /// another card's (kNone: one card has them all).  `own_size`: an expert takes places of its class alone, for a tier
    /// that keeps the experts off the cards in RAM: what leaves a place then fits the room of what enters. The classes may then
    /// tell more than sizes apart.
    void open(int64_t n_layers, int64_t n_expert, int64_t slots, const std::vector<std::pair<int32_t, int32_t>>& ranked,
              std::vector<int32_t> layer_size = {}, double half_life = kHalfLife, int32_t second_card = kNone, bool own_size = false) {
        second_card_ = second_card;
        own_size_ = own_size;
        n_expert_ = n_expert;
        half_life_ = half_life;
        weight_ = 1.0;
        kept_ = 0;
        const size_t n = static_cast<size_t>(n_layers * n_expert);
        heat_.assign(n, 0.0);
        slot_.assign(n, kNone);
        owner_.assign(static_cast<size_t>(slots), 0);
        empty_ = {};
        lent_.assign(owner_.size(), 0);
        layer_size_ = std::move(layer_size);
        if (layer_size_.empty()) layer_size_.assign(static_cast<size_t>(n_layers), 0);
        size_.assign(static_cast<size_t>(slots), 0);
        sizes_ = static_cast<size_t>(*std::max_element(layer_size_.begin(), layer_size_.end())) + 1;
        coldest_.assign(static_cast<size_t>(n_layers) * sizes_ * cards(), {});
        for (size_t i = 0; i < ranked.size(); ++i) {
            const size_t k = key(ranked[i].first, ranked[i].second);
            heat_[k] = 1e-3 * (1.0 - static_cast<double>(i) / static_cast<double>(n));
            if (i >= owner_.size()) continue;
            slot_[k] = static_cast<int32_t>(i);
            owner_[i] = k;
            size_[i] = layer_size_[static_cast<size_t>(ranked[i].first)];
            places_of(i).push({heat_[k], static_cast<int32_t>(i)});
        }
    }

    int32_t slot_of(int64_t layer, int64_t expert) const { return slot_.empty() ? kNone : slot_[key(layer, expert)]; }
    /// Whether an expert has this place, or is on its way there.
    bool taken(int64_t place) const { return owner_[static_cast<size_t>(place)] != kNobody; }
    double heat(int64_t layer, int64_t expert) const { return heat_[key(layer, expert)] / weight_; }

    /// What one use by row `row` of a forward's `rows` adds, which advance(rows) ends. A row counts 2^(row / half_life) of the
    /// first, and a double ends at 2^1024: of a longer chunk the rows up to kFarLives before its end count as its first.
    double use_weight(int64_t row, int64_t rows) const {
        const double far = std::max(0.0, static_cast<double>(rows) - kFarLives * half_life_);
        return weight_ * std::exp2(std::max(0.0, static_cast<double>(row) - far) / half_life_);
    }
    void use(int64_t layer, int64_t expert, double weight) { heat_[key(layer, expert)] += weight; }

    void advance(int64_t tokens) {
        weight_ = use_weight(tokens, tokens);
        if (weight_ < 1e60) return;
        for (double& h : heat_) h /= weight_;
        weight_ = 1.0;
        for (Places& p : coldest_) p = {};
        queue_all();
    }

    /// The first `places` places keep the experts they have: nothing else has a copy of those.
    void keep(int64_t places) {
        kept_ = static_cast<size_t>(places);
        for (Places& p : coldest_) p = {};
        queue_all();
    }

    /// The places [from, to) serve something else until reclaim(): their experts are resident no more.
    void lend(int64_t from, int64_t to = std::numeric_limits<int64_t>::max()) {
        for (size_t s = static_cast<size_t>(from), end = std::min(owner_.size(), static_cast<size_t>(to)); s < end; ++s) {
            lent_[s] = 1;
            if (owner_[s] == kNobody) continue;
            slot_[owner_[s]] = kNone;
            owner_[s] = kNobody;
        }
        std::erase_if(empty_, [&](int32_t s) { return lent_[static_cast<size_t>(s)] != 0; });
        for (Places& p : coldest_) p = {};
        queue_all();
    }
    /// The lent ones of the places [from, to) are back, empty: take() gives them out first.
    void reclaim(int64_t from = 0, int64_t to = std::numeric_limits<int64_t>::max()) {
        const size_t end = std::min(lent_.size(), static_cast<size_t>(to));
        for (size_t s = static_cast<size_t>(from); s < end; ++s)
            if (std::exchange(lent_[s], uint8_t{0}) != 0) empty_.push_back(static_cast<int32_t>(s));
    }

    /// The place (layer, expert) takes over from the coldest resident, or kNone when it is resident or not hot enough.
    /// `ran`: within a long chunk later layers have yet to add their uses, so their experts look cold just before they are
    /// needed.  `card`: only its places.
    int32_t take(int64_t layer, int64_t expert) { return take(layer, expert, Ran{}); }
    int32_t take(int64_t layer, int64_t expert, const Ran& ran, Card card = Card::Any) {
        const size_t k = key(layer, expert);
        const Next next = find(layer, expert, ran, card);
        if (next.place == kNone) return kNone;
        const int32_t s = next.place;
        if (next.from == nullptr) {
            std::erase(empty_, s);
        } else {
            next.from->pop();
            slot_[owner_[static_cast<size_t>(s)]] = kNone;
        }
        settle(k, s);
        return s;
    }
    /// The place that take() would give it.
    int32_t place_for(int64_t layer, int64_t expert, const Ran& ran, Card card = Card::Any) { return find(layer, expert, ran, card).place; }

private:
    static constexpr size_t kNobody = std::numeric_limits<size_t>::max();
    void settle(size_t k, int32_t s) {
        slot_[k] = s;
        owner_[static_cast<size_t>(s)] = k;
        places_of(static_cast<size_t>(s)).push({heat_[k], s});
    }
    void queue_all() {
        for (size_t s = kept_; s < owner_.size(); ++s)
            if (owner_[s] != kNobody) places_of(s).push({heat_[owner_[s]], static_cast<int32_t>(s)});
    }
    size_t key(int64_t layer, int64_t expert) const { return static_cast<size_t>(layer * n_expert_ + expert); }

    using Entry = std::pair<double, int32_t>;   // (heat when queued, place), one per place
    int64_t n_expert_ = 0;
    double half_life_ = kHalfLife;
    double weight_ = 1.0;
    std::vector<double> heat_;
    std::vector<int32_t> slot_;
    std::vector<size_t> owner_;
    using Places = std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>>;
    std::vector<int32_t> layer_size_;   // by layer
    std::vector<int32_t> size_;         // by place
    std::vector<int32_t> empty_;        // places without an expert, not lent
    std::vector<uint8_t> lent_;         // by place
    size_t kept_ = 0;                   // the first places, never given out
    size_t sizes_ = 1;
    std::vector<Places> coldest_;       // by the resident's layer, then the place's size, then its card
    int32_t second_card_ = kNone;
    bool own_size_ = false;
    bool takes(int32_t place, int32_t expert) const { return own_size_ ? place == expert : place >= expert; }
    size_t cards() const { return second_card_ == kNone ? 1 : 2; }
    struct Next {
        int32_t place = kNone;
        Places* from = nullptr;   ///< the queue with the place on top; null for an empty one
    };
    Next find(int64_t layer, int64_t expert, const Ran& ran, Card card) {
        const size_t k = key(layer, expert);
        if (owner_.empty() || slot_[k] != kNone) return {};
        const int32_t size = layer_size_[static_cast<size_t>(layer)];
        const auto wanted = [&](size_t of) { return card == Card::Any || of == (card == Card::Second ? 1u : 0u); };
        int32_t fits = kNone;   // the smallest empty place that is large enough
        for (const int32_t s : empty_) {
            const size_t place = static_cast<size_t>(s);
            if (wanted(card_of(place)) && takes(size_[place], size) && (fits == kNone || size_[place] < size_[static_cast<size_t>(fits)])) fits = s;
        }
        if (fits != kNone) return {fits, nullptr};
        Places* from = nullptr;
        const size_t end = static_cast<size_t>(std::min(ran.layer, static_cast<int64_t>(layer_size_.size()) - 1) + 1) * sizes_ * cards();
        for (size_t c = 0; c < end; ++c) {
            Places& p = coldest_[c];
            if (p.empty() || !takes(static_cast<int32_t>(c / cards() % sizes_), size) || !wanted(c % cards())) continue;
            // heat only grows between rescales, so an entry is a lower bound: refresh the top until it is current
            while (p.top().first != heat_[owner_[static_cast<size_t>(p.top().second)]]) {
                const int32_t s = p.top().second;
                p.pop();
                p.push({heat_[owner_[static_cast<size_t>(s)]], s});
            }
            const size_t coldest = owner_[static_cast<size_t>(p.top().second)];
            if (static_cast<int64_t>(c / cards() / sizes_) == ran.layer && static_cast<int64_t>(coldest) - ran.layer * n_expert_ > ran.expert) continue;
            if (from == nullptr || p.top() < from->top()) from = &p;
        }
        if (from == nullptr || heat_[k] <= from->top().first * kMargin) return {};
        return {from->top().second, from};
    }
    size_t card_of(size_t place) const { return second_card_ != kNone && place >= static_cast<size_t>(second_card_) ? 1 : 0; }
    Places& places_of(size_t place) {
        return coldest_[(owner_[place] / static_cast<size_t>(n_expert_) * sizes_ + static_cast<size_t>(size_[place])) * cards() + card_of(place)];
    }
};

}  // namespace basalt::core
