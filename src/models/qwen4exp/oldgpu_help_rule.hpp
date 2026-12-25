// src/models/qwen4exp/oldgpu_help_rule.hpp - which of a layer's experts the idle card of a split takes.
#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace basalt::models::qwen4exp {

/// Why the cards of a split read a short prompt in turns; null when each helps the other.  `tensor_cores`: both have them
/// (core::devices_tensor_cores()); `formats`: some layer's experts are of formats whose products have the same bits on both; `pinned`:
/// both cards' experts lie in page-locked RAM; `links`: the start measured both links.
inline const char* works_in_turns(bool tensor_cores, bool formats, bool pinned, bool links) {
    if (!tensor_cores) return "one of them has no tensor cores";
    if (!formats) return "the experts' formats are not computed alike on both";
    if (!pinned) return "the experts are read from the file";
    if (!links) return "a link's speed is not known";
    return nullptr;
}

/// A card's link: microseconds until it is free, and for one expert more.
struct HelpLink {
    double busy = 0.0;
    double expert = 0.0;
};

struct Help {
    int parts = 0;     ///< how many of the parts sent ahead to the helper it runs, the first ones; the owner sends the others' experts itself
    size_t from = 0;   ///< of the experts still to be sent, those from here on go to the helper
};

/// The division that ends a layer first.  `ahead`: the rows of each routed expert in every part that was sent to the helper before the
/// routes were known, in the order sent, `on_way` parts still under way with `part` experts each.  `rest`: the rows of the experts still to
/// be sent.  A row the helper computes costs `row` on its way back, a layer it helps with `fixed`; it must save `gain` to be used at all.
inline Help share_experts(const HelpLink& owner, const HelpLink& helper, const std::vector<std::vector<int>>& ahead, int on_way, int part,
                          const std::vector<int>& rest, double row, double fixed, double gain) {
    const int parts = static_cast<int>(ahead.size());
    size_t routed = 0;
    for (const auto& p : ahead) routed += p.size();
    Help best{0, rest.size()};
    double least = owner.busy + static_cast<double>(routed + rest.size()) * owner.expert - gain;
    size_t kept = 0;
    double ahead_rows = 0.0;
    for (int k = 0; k <= parts; ++k) {
        if (k > 0) {
            kept += ahead[static_cast<size_t>(k - 1)].size();
            for (const int r : ahead[static_cast<size_t>(k - 1)]) ahead_rows += r;
        }
        const double arrived = std::max(0, k - (parts - on_way)) * part * helper.expert;   // the last part that counts
        double rows = ahead_rows;
        for (size_t n = 0; n <= rest.size(); ++n) {   // the last n of the rest go to the helper
            if (n > 0) rows += rest[rest.size() - n];
            if (kept + n == 0) continue;
            const double there = (n > 0 ? helper.busy + static_cast<double>(n) * helper.expert : arrived) + fixed + rows * row;
            const double here = owner.busy + static_cast<double>(routed - kept + rest.size() - n) * owner.expert + rows * row;
            if (std::max(there, here) < least) least = std::max(there, here), best = {k, rest.size() - n};
        }
    }
    return best;
}

}  // namespace basalt::models::qwen4exp
