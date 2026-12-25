// src/models/qwen4exp/oldgpu_history_rule.hpp - when a long context's K/V belongs in RAM: the VRAM it leaves holds more experts,
// and the blocks that a token picks come over the link when the card lacks them.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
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

/// The share of a token's expert bytes that come from the file, when it holds `share` of the experts: the least used are there.
inline double file_share(double share) { return std::pow(std::clamp(share, 0.0, 1.0), 1.6); }

/// The model's part of the choice, in bytes.
struct HistoryRam {
    double kv = 0;        ///< all cards'
    double room = 0;      ///< RAM there is for it
    double experts = 0;   ///< all of the model's; 0: RAM holds them wherever the K/V lies
    double beside = 0;    ///< RAM there is for them when the K/V lies there too
    double alone = 0;     ///< when it does not
    double file = 0;      ///< read for a token when every expert comes from the file
};

/// The two sides of the choice, in seconds a token.
struct HistoryChoice {
    bool fits = true;   ///< every card can hold its K/V
    double saved = 0;   ///< by the experts gained when it goes to RAM
    double spent = 0;   ///< there, if every picked block has to be fetched
    double file = 0;    ///< there, for the experts that RAM then lacks
    /// The K/V goes to RAM: with a quarter of the time to spare, since both sides are estimates.
    bool ram() const { return !fits || saved > 1.25 * (spent + file); }
};

/// An expert that a token uses is on a card, or the CPU computes it from RAM, or it comes from the file first.
inline HistoryChoice weigh_history(const std::vector<HistoryCard>& cards, const HistoryRam& ram = {}) {
    constexpr double kCpu = 21e9;       // bytes of lacking experts that the CPU computes in a second
    constexpr double kLinkUse = 0.83;   // of the link's rate, what copies reach
    constexpr double kFile = 1e9;       // bytes a second from the file: an NVMe drive gave 1.0 to 1.6 around the page cache
    HistoryChoice h;
    double held = 0, held_there = 0;    // expert bytes on the cards with the K/V beside them, and with it in RAM
    for (const HistoryCard& c : cards) {
        h.fits = h.fits && c.kv <= c.room;
        h.saved += (lacking(c, c.room - c.kv) - lacking(c, c.room - c.kept)) / kCpu;
        h.spent += c.picked <= 0 ? 0 : c.link > 0 ? c.picked / (kLinkUse * c.link) : INFINITY;
        held += std::clamp(c.room - c.kv, 0.0, c.experts);
        held_there += std::clamp(c.room - c.kept, 0.0, c.experts);
    }
    if (ram.experts > 0)
        h.file = ram.file * (file_share((ram.experts - held_there - ram.beside) / ram.experts) - file_share((ram.experts - held - ram.alone) / ram.experts)) / kFile;
    return h;
}

struct HistoryPlace {
    bool in_ram = false;
    bool warn = false;       ///< the note is a warning
    bool needs_ram = false;  ///< the card cannot hold it: without RAM for it the start fails
    long long most = 0;      ///< then the longest context whose K/V the card holds
    std::string note;        ///< the choice and why, for the start log
};

/// Where the K/V of `context` tokens goes when --kv-resident does not say it: to RAM where a token takes less time then, or where a
/// card cannot hold its part. `tested`: the model's output with it in RAM was compared.
inline HistoryPlace choose_history(const std::vector<HistoryCard>& cards, const HistoryRam& ram, long long context, long long kept, bool tested) {
    const HistoryChoice h = weigh_history(cards, ram);
    HistoryPlace p;
    p.in_ram = h.ram() && tested && ram.kv <= ram.room;
    char text[240];
    if (h.fits) {
        char file[64] = "";
        if (h.file > 5e-5) std::snprintf(file, sizeof file, ", %.1f of it for experts from the SSD", 1e3 * h.file);
        std::snprintf(text, sizeof text, "K/V of %lld tokens to %s: in RAM it saves about %.1f ms a token and costs up to %.1f%s (--kv-resident sets it)", context,
                      p.in_ram ? "RAM" : "VRAM", 1e3 * h.saved, 1e3 * (h.spent + h.file), file);
    } else if (p.in_ram) {
        std::snprintf(text, sizeof text, "K/V of %lld tokens to RAM: VRAM does not hold it", context);
    } else if (tested) {
        std::snprintf(text, sizeof text, "VRAM may not hold the K/V of %lld tokens, and RAM has no room for it: a lower --max-context or --kv int8 takes less", context);
    } else {
        std::snprintf(text, sizeof text, "VRAM may not hold the K/V of %lld tokens: --kv-resident %lld keeps it in RAM, untested for this model", context, kept);
    }
    p.warn = !h.fits && !p.in_ram;
    p.note = text;
    return p;
}

}  // namespace basalt::models::qwen4exp::oldgpu
