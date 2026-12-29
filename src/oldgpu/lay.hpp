// src/oldgpu/lay.hpp - how a model's layers lie on one card or two before anything is loaded: the longest prompt chunk each
// card has room for, a helper card (all layers on the first card, the second computes experts) or a split of the layers,
// and the sentences a start prints or refuses with. Host arithmetic over the model's own Stage::Setup; the model says
// whether a setup fits. The rules were measured in the first runtime with a helper card (docs/oldgpu/TECHNIQUES.md).
#pragma once

#include "oldgpu/fit.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace basalt::oldgpu {

struct LayAsk {
    enum class Mode { automatic, peer, split };
    int chunk = 4096;              ///< rows of a prompt at a time, where the card has the room
    int least_chunk = 512;         ///< a card too small for this many is refused
    /// The shortest chunk with which `automatic` still takes a helper card: below it a cold prompt costs more than the helper
    /// gives a turn. 1,024 was measured for NemoChonk on an RTX 3070 with an RTX 2070 SUPER; a model measures its own.
    int helper_chunk = 1024;
    int enough = 0;                ///< rows from which a chunk shorter than `chunk` is no loss worth a warning; 0: `chunk`
    int64_t context = 0;
    int64_t context_step = 1024;   ///< a context named in a message is a multiple of it
    bool two = false;              ///< a second card is there
    int helper_device = -1;        ///< its device
    Mode mode = Mode::automatic;
    bool share_given = false;      ///< --gpu-share names the split's shares
    bool helper_first = true;      ///< automatic tries the helper before the split
    /// A helper was measured to read follow-up turns faster than the split, which the lines then say. Not known where a card
    /// holds every expert of its layers.
    bool turns_faster = false;
    /// For `automatic`, asked once the helper fits, the first stage having its chunk and its helper: `why` is set when the helper
    /// would compute nothing, the main card having room for every expert. The pair then runs at one card's speed, and
    /// `automatic` divides the layers instead. False with `err` when the question failed. Empty: not asked. A model sets it
    /// when it has measured the split to be the faster there (docs/oldgpu/TECHNIQUES.md); a forced helper is not asked.
    std::function<bool(std::string& why, std::string& err)> helper_idle;
};

struct Laid {
    enum class Cards { one, peer, split } cards = Cards::one;
    int chunk = 0;                         ///< every stage's
    std::string refusal;                   ///< not empty: nothing fits, and why, with what would
    std::vector<std::string> told, warned; ///< lines for the log
};

/// `Setup` has `chunk`, `context` and `helper` (the helper card's device, -1: none).
/// fit_chunk(stages, chunk, least, why, err): gives the stages the longest prompt chunk with which each fits its card, `chunk`
/// or less down to `least`; false with `err` when the question failed, else `why` stays empty when there is one.
/// cut(first, later): divides the layers between the two setups for a split and names the later one's card.
/// On return `first` (and `later` for a split) have their chunk, and first.helper is the helper's device for Cards::peer.
template <class Setup, class FitChunk, class Cut>
bool lay_chunks(const LayAsk& ask, Setup& first, Setup& later, FitChunk&& fit_chunk, Cut&& cut, Laid& out, std::string& err) {
    using Cards = Laid::Cards;
    const int enough = ask.enough > 0 ? std::min(ask.enough, ask.chunk) : ask.chunk;
    const auto holds = [&](std::vector<Setup> stages, int64_t context, int rows) {
        std::string why;
        std::vector<Setup*> v;
        for (Setup& s : stages) s.context = context, v.push_back(&s);
        return fit_chunk(v, rows, ask.least_chunk, why, err) && why.empty() && v.front()->chunk == rows;
    };
    const auto longest = [&](const std::vector<Setup>& stages, int rows) {
        return largest_to_fit(ask.context_step, ask.context, [&](int64_t c) { return holds(stages, c, rows); });
    };
    const std::string ctx = std::to_string(ask.context);
    out = {};
    first.context = ask.context;
    bool helper = ask.two && (ask.mode == LayAsk::Mode::peer || (ask.mode == LayAsk::Mode::automatic && !ask.share_given && ask.helper_first));
    if (helper) {
        if (ask.share_given) return out.refusal = "--gpu-share divides a split's layers; a helper card takes the experts its link brings", true;
        first.helper = ask.helper_device;
        std::string why;
        // on its own a card that would need chunks shorter than helper_chunk is better off sharing the layers
        if (!fit_chunk({&first}, ask.chunk, ask.mode == LayAsk::Mode::peer ? ask.least_chunk : ask.helper_chunk, why, err)) return false;
        if (!why.empty() && ask.mode == LayAsk::Mode::peer)
            return out.refusal = "--gpu-mode peer: " + why + "; use --gpu-mode split or a smaller --max-context", true;
        helper = why.empty();
        bool idle = false;
        if (helper && ask.mode == LayAsk::Mode::automatic && ask.helper_idle) {
            if (!ask.helper_idle(why, err)) return false;
            idle = !why.empty(), helper = !idle;
        }
        if (ask.mode == LayAsk::Mode::automatic) {
            const int64_t shorter = helper || idle ? 0 : shorter_context(ask.context_step, ask.context, [&](int64_t c) { return holds({first}, c, enough); });
            out.told.push_back("gpu-mode auto: " + (helper ? std::string("peer") : "split, " + why) +
                               (shorter > 0 ? "; --max-context " + std::to_string(shorter) + " or less leaves room for the second card as a helper" + std::string(ask.turns_faster ? ", which reads follow-up turns faster" : "") : ""));
        }
        if (helper && first.chunk < ask.chunk)
            (first.chunk <= ask.helper_chunk ? out.warned : out.told)
                .push_back("a context of " + ctx + " tokens leaves the main card VRAM for " + std::to_string(first.chunk) + " tokens of a prompt at a time, not " +
                           std::to_string(ask.chunk) + (first.chunk > ask.helper_chunk ? "" : ": a long new prompt is read in short chunks and takes longer; --gpu-mode split reads it faster" + std::string(ask.turns_faster ? ", and follow-up turns slower" : "")));
        if (!helper) first.helper = -1;
    }
    const bool split = ask.two && !helper;
    if (!helper) {
        std::vector<Setup*> stages = {&first};
        if (split) {
            later = first;
            cut(first, later);
            later.context = ask.context;
            stages.push_back(&later);
        }
        std::string why;
        if (!fit_chunk(stages, ask.chunk, ask.least_chunk, why, err)) return false;
        std::vector<Setup> setups = {first};
        if (split) setups.push_back(later);
        if (!why.empty()) {
            const int64_t most = longest(setups, ask.least_chunk), quick = longest(setups, ask.chunk);
            const std::string slow = quick > 0 && quick < most ? " (above " + std::to_string(quick) + " long prompts are read in shorter chunks and take longer)" : "";
            out.refusal = why + (most > 0 ? ": --max-context " + std::to_string(most) + " is the most that fits" + slow : ": no context fits") +
                          ", or free some of the card's memory" + (ask.two ? "" : ", or add a card with --gpu 0,1");
            return true;
        }
        if (first.chunk < enough) {
            const int64_t keeps = longest(setups, ask.chunk);
            out.warned.push_back("a context of " + ctx + " tokens leaves VRAM for " + std::to_string(first.chunk) + " tokens of a prompt at a time, not " + std::to_string(ask.chunk) +
                                 ": a longer prompt can take several times as long" +
                                 (keeps > 0 ? "; --max-context " + std::to_string(keeps) + " gives up the longer context and keeps the speed" : ""));
        }
    }
    out.cards = split ? Cards::split : helper ? Cards::peer : Cards::one;
    out.chunk = first.chunk;
    return true;
}

/// lay_chunks() with halves of a chunk. fits(setup, why, err): false with `err` when the question failed; else `why` stays empty
/// when the card holds the stage, and its helper, if it names one, enough experts to be worth it.
template <class Setup, class Fits, class Cut>
bool lay(const LayAsk& ask, Setup& first, Setup& later, Fits&& fits, Cut&& cut, Laid& out, std::string& err) {
    const auto fit_chunk = [&](const std::vector<Setup*>& stages, int chunk, int least, std::string& why, std::string& e) {
        bool read = true;
        (void) halve_to_fit(chunk, least, [&](int rows) {
            why.clear();
            for (Setup* s : stages) {
                s->chunk = rows;
                read = read && fits(*s, why, e);
                if (!read || !why.empty()) break;
            }
            return !read || why.empty();
        });
        return read;
    };
    return lay_chunks(ask, first, later, fit_chunk, cut, out, err);
}

}  // namespace basalt::oldgpu
