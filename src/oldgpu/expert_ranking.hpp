// src/oldgpu/expert_ranking.hpp - the order in which a model's routed experts take places on a card at the start.
#pragma once

#include "basalt/core/expert_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::oldgpu {

/// Every (MoE layer, expert): the profile's order first, if there is one, then expert by expert through the layers.
inline bool rank_experts(const std::string& profile, int64_t layers, int64_t experts, std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err) {
    std::vector<std::pair<int32_t, int32_t>> listed;
    int64_t slots = 0;
    if (!profile.empty() && !core::read_expert_profile(core::FileRange(profile), layers, experts, listed, slots, err)) return false;
    std::vector<uint8_t> seen(static_cast<size_t>(layers * experts), 0);
    const auto add = [&](int32_t l, int32_t e) {
        uint8_t& s = seen[static_cast<size_t>(l * experts + e)];
        if (s == 0) ranked.emplace_back(l, e);
        s = 1;
    };
    for (const auto& [l, e] : listed) add(l, e);
    for (int32_t e = 0; e < experts; ++e)
        for (int32_t l = 0; l < layers; ++l) add(l, e);
    return true;
}

}  // namespace basalt::oldgpu
