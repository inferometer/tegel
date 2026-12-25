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

/// The two sides of the choice, in seconds a token.
struct HistoryChoice {
    bool fits = true;   ///< every card can hold its K/V
    double saved = 0;   ///< by the experts gained when it goes to RAM
    double spent = 0;   ///< there, if every picked block has to be fetched
    /// The K/V goes to RAM: with a quarter of the time to spare, since both sides are estimates.
    bool ram() const { return !fits || saved > 1.25 * spent; }
};

inline HistoryChoice weigh_history(const std::vector<HistoryCard>& cards) {
    constexpr double kCpu = 21e9;       // bytes of lacking experts that the CPU computes in a second
    constexpr double kLinkUse = 0.83;   // of the link's rate, what copies reach
    HistoryChoice h;
    for (const HistoryCard& c : cards) {
        h.fits = h.fits && c.kv <= c.room;
        h.saved += (lacking(c, c.room - c.kv) - lacking(c, c.room - c.kept)) / kCpu;
        h.spent += c.picked <= 0 ? 0 : c.link > 0 ? c.picked / (kLinkUse * c.link) : INFINITY;
    }
    return h;
}

}  // namespace basalt::models::qwen4exp::oldgpu
