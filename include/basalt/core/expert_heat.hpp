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

/// Residency of `slots` places.  Every use of an expert adds to its heat, and heat halves every `half_life` tokens; an
/// expert takes the coldest place that is large enough for it once it is hotter than the one there by `kMargin`.
class ExpertHeat {
public:
    static constexpr double kHalfLife = 300.0;
    static constexpr double kMargin = 1.5;
    static constexpr int32_t kNone = -1;

    /// `ranked`: (layer, expert), hottest first.  The first `slots` start resident, pair i in place i, and the order
    /// breaks ties until experts have been used.  `layer_size`: the size class of each layer's experts, 0 the smallest
    /// (empty: all alike); a place has the class of the expert it starts with.  `second_card`: the places from it on are
    /// another card's (kNone: one card has them all).
    void open(int64_t n_layers, int64_t n_expert, int64_t slots, const std::vector<std::pair<int32_t, int32_t>>& ranked,
              std::vector<int32_t> layer_size = {}, double half_life = kHalfLife, int32_t second_card = kNone) {
        second_card_ = second_card;
        n_expert_ = n_expert;
        half_life_ = half_life;
        weight_ = 1.0;
        const size_t n = static_cast<size_t>(n_layers * n_expert);
        heat_.assign(n, 0.0);
        slot_.assign(n, kNone);
        owner_.assign(static_cast<size_t>(slots), 0);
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
    double heat(int64_t layer, int64_t expert) const { return heat_[key(layer, expert)] / weight_; }

    /// What one use by the token `ahead` places after the last `advance` adds.
    double use_weight(int64_t ahead) const { return weight_ * std::exp2(static_cast<double>(ahead) / half_life_); }
    void use(int64_t layer, int64_t expert, double weight) { heat_[key(layer, expert)] += weight; }

    void advance(int64_t tokens) {
        weight_ = use_weight(tokens);
        if (weight_ < 1e200) return;
        for (double& h : heat_) h /= weight_;
        weight_ = 1.0;
        for (Places& p : coldest_) p = {};
        for (size_t s = 0; s < owner_.size(); ++s)
            places_of(s).push({heat_[owner_[s]], static_cast<int32_t>(s)});
    }

    /// The place (layer, expert) takes over from the coldest resident, or kNone when it is resident or not hot enough.
    /// `last_layer`: only the layers up to it give up places.  Within a long chunk the later ones have yet to add their
    /// uses, so their experts look cold just before they are needed.  `card`: only its places, 0 or 1 (kNone: any).
    int32_t take(int64_t layer, int64_t expert, int64_t last_layer = std::numeric_limits<int64_t>::max(), int card = kNone) {
        Places* from = coldest(layer, expert, last_layer, card);
        if (from == nullptr) return kNone;
        const size_t k = key(layer, expert);
        const int32_t s = from->top().second;
        from->pop();
        slot_[owner_[static_cast<size_t>(s)]] = kNone;
        slot_[k] = s;
        owner_[static_cast<size_t>(s)] = k;
        places_of(static_cast<size_t>(s)).push({heat_[k], s});
        return s;
    }
    /// The place take() would give it.
    int32_t place_for(int64_t layer, int64_t expert, int64_t last_layer = std::numeric_limits<int64_t>::max(), int card = kNone) {
        Places* from = coldest(layer, expert, last_layer, card);
        return from == nullptr ? kNone : from->top().second;
    }

private:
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
    size_t sizes_ = 1;
    std::vector<Places> coldest_;       // by the resident's layer, then the place's size, then its card
    int32_t second_card_ = kNone;
    size_t cards() const { return second_card_ == kNone ? 1 : 2; }
    /// The queue with the place take() gives on top, or null.
    Places* coldest(int64_t layer, int64_t expert, int64_t last_layer, int card) {
        const size_t k = key(layer, expert);
        if (owner_.empty() || slot_[k] != kNone) return nullptr;
        Places* from = nullptr;
        const size_t end = static_cast<size_t>(std::min(last_layer, static_cast<int64_t>(layer_size_.size()) - 1) + 1) * sizes_ * cards();
        for (size_t c = 0; c < end; ++c) {
            Places& p = coldest_[c];
            if (p.empty() || c / cards() % sizes_ < static_cast<size_t>(layer_size_[static_cast<size_t>(layer)]) ||
                (card != kNone && c % cards() != static_cast<size_t>(card)))
                continue;
            // heat only grows between rescales, so an entry is a lower bound: refresh the top until it is current
            while (p.top().first != heat_[owner_[static_cast<size_t>(p.top().second)]]) {
                const int32_t s = p.top().second;
                p.pop();
                p.push({heat_[owner_[static_cast<size_t>(s)]], s});
            }
            if (from == nullptr || p.top() < from->top()) from = &p;
        }
        return from != nullptr && heat_[k] > from->top().first * kMargin ? from : nullptr;
    }
    Places& places_of(size_t place) {
        const size_t card = second_card_ != kNone && place >= static_cast<size_t>(second_card_) ? 1 : 0;
        return coldest_[(owner_[place] / static_cast<size_t>(n_expert_) * sizes_ + static_cast<size_t>(size_[place])) * cards() + card];
    }
};

}  // namespace basalt::core
