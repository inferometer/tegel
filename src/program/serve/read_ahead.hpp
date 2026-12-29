// src/program/serve/read_ahead.hpp - the start of the next prompt, read while no request is there. A client that sends a reply back
// without its thinking makes the engine read that reply again; the server says how that prompt will begin, and the idle
// engine reads it. What stood on the card is put aside first: a request that begins as foreseen goes on from what was read, and
// before anything else touches the conversation it is put back, every bit.
#pragma once

#include "basalt/core/conversation_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::program::serve {

/// Tokens [from, to) of the next prompt are read ahead (none when they are equal). `from`: the checkpoint that prompt goes on from today.
struct AheadPlan {
    size_t checkpoint = 0;
    int64_t from = 0, to = 0;
};

/// `next`: how the next prompt begins; `live`: what the card holds, with its checkpoints. Up to `exact` tokens after the checkpoint
/// may still be computed exactly, by a short next message, and are left alone. The read ends at a whole number of `block`s from
/// where it begins, where its kernels may be divided, and inside the cells that the conversation has.
inline AheadPlan plan_ahead(const std::vector<int32_t>& next, const std::vector<int32_t>& live,
                            const std::vector<core::ConversationCheckpoint>& checks, int64_t block, int64_t exact) {
    const auto alike = [&](const std::vector<int32_t>& ids) {
        return std::mismatch(next.begin(), next.begin() + (std::ptrdiff_t) std::min(next.size(), ids.size()), ids.begin()).first - next.begin();
    };
    AheadPlan p;
    const int64_t common = alike(live), end = std::min((int64_t) next.size(), (int64_t) live.size());
    if (common >= end) return p;   // it goes on from the live end
    for (size_t i = 0; i < checks.size(); ++i) {
        const int64_t at = (int64_t) checks[i].ids.size();
        if (at > p.from && at <= common && checks[i].imgs.empty() && !checks[i].state_a.empty() && alike(checks[i].ids) == at) p.checkpoint = i, p.from = at;
    }
    p.to = p.from > 0 && (int64_t) next.size() - p.from > exact ? p.from + (end - p.from) / block * block : p.from;
    return p;
}

struct ReadAhead {
    std::vector<int32_t> next;   ///< asked for and not read yet
    bool held = false;           ///< the card holds [0, to) of the next prompt, and here is what it held before
    std::vector<int32_t> asked;  ///< the start that was asked for: a save between requests asks for it again
    std::vector<int32_t> live;
    std::vector<core::ConversationCheckpoint> later;   ///< its checkpoints past `from`
    core::CheckpointBytes state;
    int64_t from = 0, to = 0;    ///< of the last one that a request took over, too
    /// Where the piece of a prompt began that is read on from `at` (PromptPieces::from).
    int64_t piece_from(int64_t at) const { return at == to && to > 0 ? from : at; }
};

}  // namespace basalt::program::serve
