// include/basalt/core/expert_heat.hpp - which experts a tier holds, by recent use: free of CUDA, so a CPU test drives it.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <queue>
#include <utility>
#include <vector>

namespace basalt::core {

/// Residency of `slots` equal places.  Every use of an expert adds to its heat, and heat halves every `kHalfLife` tokens;
/// an expert takes the coldest place once it is hotter than the one there by `kMargin`.
class ExpertHeat {
public:
    static constexpr double kHalfLife = 300.0;
    static constexpr double kMargin = 1.5;
    static constexpr int32_t kNone = -1;

    /// `ranked`: (layer, expert), hottest first.  The first `slots` start resident, pair i in place i, and the order
    /// breaks ties until experts have been used.
    void open(int64_t n_layers, int64_t n_expert, int64_t slots, const std::vector<std::pair<int32_t, int32_t>>& ranked) {
        n_expert_ = n_expert;
        weight_ = 1.0;
        const size_t n = static_cast<size_t>(n_layers * n_expert);
        heat_.assign(n, 0.0);
        slot_.assign(n, kNone);
        owner_.assign(static_cast<size_t>(slots), 0);
        coldest_ = {};
        for (size_t i = 0; i < ranked.size(); ++i) {
            const size_t k = key(ranked[i].first, ranked[i].second);
            heat_[k] = 1e-3 * (1.0 - static_cast<double>(i) / static_cast<double>(n));
            if (i >= owner_.size()) continue;
            slot_[k] = static_cast<int32_t>(i);
            owner_[i] = k;
            coldest_.push({heat_[k], static_cast<int32_t>(i)});
        }
    }

    int32_t slot_of(int64_t layer, int64_t expert) const { return slot_.empty() ? kNone : slot_[key(layer, expert)]; }
    double heat(int64_t layer, int64_t expert) const { return heat_[key(layer, expert)] / weight_; }

    /// What one use by the token `ahead` places after the last `advance` adds.
    double use_weight(int64_t ahead) const { return weight_ * std::exp2(static_cast<double>(ahead) / kHalfLife); }
    void use(int64_t layer, int64_t expert, double weight) { heat_[key(layer, expert)] += weight; }

    void advance(int64_t tokens) {
        weight_ = use_weight(tokens);
        if (weight_ < 1e200) return;
        for (double& h : heat_) h /= weight_;
        weight_ = 1.0;
        coldest_ = {};
        for (size_t s = 0; s < owner_.size(); ++s) coldest_.push({heat_[owner_[s]], static_cast<int32_t>(s)});
    }

    /// The place (layer, expert) takes over from the coldest resident, or kNone when it is resident or not hot enough.
    int32_t take(int64_t layer, int64_t expert) {
        const size_t k = key(layer, expert);
        if (coldest_.empty() || slot_[k] != kNone) return kNone;
        // heat only grows between rescales, so an entry is a lower bound: refresh the top until it is current
        while (coldest_.top().first != heat_[owner_[static_cast<size_t>(coldest_.top().second)]]) {
            const int32_t s = coldest_.top().second;
            coldest_.pop();
            coldest_.push({heat_[owner_[static_cast<size_t>(s)]], s});
        }
        const auto [cold, s] = coldest_.top();
        if (heat_[k] <= cold * kMargin) return kNone;
        coldest_.pop();
        slot_[owner_[static_cast<size_t>(s)]] = kNone;
        slot_[k] = s;
        owner_[static_cast<size_t>(s)] = k;
        coldest_.push({heat_[k], s});
        return s;
    }

private:
    size_t key(int64_t layer, int64_t expert) const { return static_cast<size_t>(layer * n_expert_ + expert); }

    using Entry = std::pair<double, int32_t>;   // (heat when queued, place), one per place
    int64_t n_expert_ = 0;
    double weight_ = 1.0;
    std::vector<double> heat_;
    std::vector<int32_t> slot_;
    std::vector<size_t> owner_;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> coldest_;
};

}  // namespace basalt::core
