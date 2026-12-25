// src/models/qwen4exp/oldgpu_history_rule.hpp - when a long context's K/V belongs in RAM: the VRAM it leaves holds more experts,
// and the blocks that a token picks come over the link when the card lacks them.
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace basalt::models::qwen4exp::oldgpu {

/// One card's part of the choice, in bytes.
struct HistoryCard {
    double room = 0;      ///< of VRAM for the K/V and the experts
    double kv = 0;        ///< the whole context's
    double kept = 0;      ///< of the K/V, what the card keeps when the history lies in RAM
    double picked = 0;    ///< K/V that a token's attention reads
    double experts = 0;   ///< all of its layers'
    double used = 0;      ///< of them, what a token uses
    double link = 0;      ///< a second, from the host
};

/// Expert bytes that a token uses and the card lacks, when it holds `held` bytes of them. The busiest come first, so the
/// need falls off steeply with the share that is held.
inline double lacking(const HistoryCard& c, double held) { return 0.75 * c.used * std::exp(-7.0 * std::clamp(held / c.experts, 0.0, 1.0)); }

/// Whether the K/V goes to RAM: when a card cannot hold it, or when the experts gained save more time than the history costs
/// even if every picked block has to be fetched, with a quarter to spare, since both are estimates.
inline bool history_belongs_in_ram(const std::vector<HistoryCard>& cards) {
    constexpr double kCpu = 21e9;       // bytes of lacking experts that the CPU computes in a second
    constexpr double kLinkUse = 0.83;   // of the link's rate, what copies reach
    double saved = 0, spent = 0;
    for (const HistoryCard& c : cards) {
        if (c.kv > c.room) return true;
        saved += (lacking(c, c.room - c.kv) - lacking(c, c.room - c.kept)) / kCpu;
        spent += c.link > 0 ? c.picked / (kLinkUse * c.link) : INFINITY;
    }
    return saved > 1.25 * spent;
}

}  // namespace basalt::models::qwen4exp::oldgpu
