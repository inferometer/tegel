// include/basalt/core/layer_cut.hpp - where a two-card split cuts a model's layers: free of CUDA, so a CPU test drives it.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace basalt::core {

struct CutLayer {
    double dense = 0.0;     ///< bytes that must lie on the layer's card
    double experts = 0.0;   ///< bytes it holds as far as there is room; a prompt's chunk has the rest uploaded
    double work = 1.0;      ///< what one pass of the layer costs a card, in the unit of CutCard::speed
    double passes = 1.0;    ///< how often a chunk passes the layer: it computes and uploads that often
    double grows = 0.0;     ///< bytes that come to lie on its card in the experts' places as a conversation grows: the K/V of the longest one
};
struct CutCard {
    double room = 0.0;      ///< bytes for its layers
    double speed = 0.0;     ///< work a second it computes for a chunk (layers, where every work is 1); 0 where it is not known
    double link = 0.0;      ///< bytes a second from the host; 0 where it is not known or nothing is uploaded
    double lent = 0.0;      ///< bytes of its experts' places that a chunk's buffers take: those experts are uploaded like the ones without a place
    bool ahead = true;      ///< its uploads run beside its kernels, the slower of the two sets its time; false: its kernels wait for them, the times add
    double keeps = 0.0;     ///< bytes it needs beside its layers when all that grows has grown: buffers and the reserve
};

/// Layers [a, b) on one card: the share of their experts its room holds, and a chunk's times there.
struct CutPart {
    double share = 0.0, computing = 0.0, uploading = 0.0;
    bool ahead = true;   ///< CutCard::ahead
    double time() const { return ahead ? std::max(computing, uploading) : computing + std::max(uploading, 0.0); }
};

struct LayerCut {
    int first = 0;            ///< the second card's first layer
    double computing = 0.0;   ///< time the slower card's layers take for a chunk
    double uploading = 0.0;   ///< time a chunk's experts take to reach the card that waits longest for them
    double share = 0.0;       ///< of its layers' experts, what the card with the smaller part holds; below 0: a card lacks room for its layers
    double pace = 0.0;        ///< time the slower card takes for a chunk, computing and uploading as CutCard::ahead says
    int other = 0;            ///< the best of the other cuts, for a start to report; 0: there is none, or no speeds
    double other_pace = 0.0;
    double time() const { return pace; }
    CutPart here{}, there{};  ///< the first card's part of a chunk and the second's; no times where a speed is not known
};

/// A card's room goes to its layers as their experts times their passes weigh, as a usage profile deals it: what a layer
/// lacks is uploaded on every pass.
inline CutPart cut_part(const std::vector<CutLayer>& layers, int a, int b, const CutCard& card) {
    double room = card.room, experts = 0.0, work = 0.0, passed = 0.0;
    for (int l = a; l < b; ++l) {
        const CutLayer& layer = layers[static_cast<size_t>(l)];
        room -= layer.dense;
        experts += layer.experts;
        work += layer.work * layer.passes;
        passed += layer.experts * layer.passes;
    }
    // the bytes that are on the card when a pass asks for them, summed over the passes: a layer holds at most its own
    double held = 0.0, left = std::max(room - card.lent, 0.0);
    std::vector<char> full(static_cast<size_t>(b - a), 0);
    for (bool again = true; again && left < experts;) {
        double weight = 0.0;
        for (int l = a; l < b; ++l)
            if (!full[static_cast<size_t>(l - a)]) weight += layers[static_cast<size_t>(l)].experts * layers[static_cast<size_t>(l)].passes;
        again = false;
        for (int l = a; l < b && weight > 0.0; ++l) {
            const CutLayer& layer = layers[static_cast<size_t>(l)];
            if (full[static_cast<size_t>(l - a)] || left * layer.passes < weight) continue;   // its part, left * experts * passes / weight, is under its size
            full[static_cast<size_t>(l - a)] = 1, again = true;
            held += layer.experts * layer.passes, left -= layer.experts;
            break;
        }
        if (again) continue;
        double squares = 0.0;
        for (int l = a; l < b; ++l)
            if (!full[static_cast<size_t>(l - a)])
                squares += layers[static_cast<size_t>(l)].experts * layers[static_cast<size_t>(l)].passes * layers[static_cast<size_t>(l)].passes;
        if (weight > 0.0) held += left * (squares / weight);
    }
    const double lacking = left >= experts ? experts - left : passed - held;   // room to spare: nothing is uploaded
    constexpr double kAll = std::numeric_limits<double>::infinity();
    return {experts > 0.0 ? room / experts : room < 0.0 ? -kAll : kAll, work / card.speed, card.link > 0.0 ? lacking / card.link : 0.0, card.ahead};
}

/// The least part of the experts a card gives up for speed: a cut that costs more of them slows down decoding.
inline constexpr double kCutKeeps = 0.75;

/// Times of two cuts nearer than this are not told apart by rates timed at the start: warm cards' rates came within 1 % from
/// start to start (oldgpu/card_rates.hpp), and a time has two of them.
inline constexpr double kCutNear = 0.02;

/// Where to cut, between layers `from` and `to` - 1.  The cards work on a prompt's chunks at the same time, so the
/// slower one sets the pace: the cut where it takes the least time, computing and uploading, among those that leave both
/// cards room for nearly the share of their experts the most even cut gives them.  Without both speeds it is that one.
/// `near`: the next cuts up whose time is within this part of the least count as equal to it, and the highest of them is
/// taken, so that rates which differ a little from start to start give the same cut (the first card keeps the larger part).
/// Where layers grow (CutLayer::grows), a cut that leaves both cards the room for it goes before one that does not: a card
/// without that room has to set it aside at the start, and then holds no expert at all.
inline LayerCut layer_cut(const std::vector<CutLayer>& layers, const CutCard& first, const CutCard& second, int from, int to, double near = 0.0) {
    using Part = CutPart;
    const int n = static_cast<int>(layers.size());
    const auto part = [&](int a, int b, const CutCard& card) { return cut_part(layers, a, b, card); };
    struct Both {
        double share, computing, uploading, pace;
        double time() const { return pace; }
    };
    const auto both = [&](int cut) {
        const Part a = part(0, cut, first), b = part(cut, n, second);
        return Both{std::min(a.share, b.share), std::max(a.computing, b.computing), std::max(a.uploading, b.uploading), std::max(a.time(), b.time())};
    };
    const auto grown = [&](int a, int b, const CutCard& card) {
        double room = card.room - card.keeps;
        for (int l = a; l < b; ++l) room -= layers[static_cast<size_t>(l)].dense + layers[static_cast<size_t>(l)].grows;
        return room >= 0.0;
    };
    // the room on the first card falls with the cut and that on the second grows: the cuts that leave both enough are neighbours
    if (std::any_of(layers.begin(), layers.end(), [](const CutLayer& l) { return l.grows > 0.0; })) {
        const auto fits = [&](int cut) { return grown(0, cut, first) && grown(cut, n, second); };
        int a = from, b = to;
        while (a < b && !fits(a)) ++a;
        while (b > a && !fits(b - 1)) --b;
        if (a < b) from = a, to = b;
    }
    int best = from;
    for (int cut = from + 1; cut < to; ++cut)
        if (both(cut).share > both(best).share) best = cut;
    const double even = both(best).share;
    if (!(first.speed > 0.0) || !(second.speed > 0.0) || even <= 0.0) return {best, 0.0, 0.0, even, 0.0, {}, {}};
    const double enough = even >= 1.0 ? 1.0 : kCutKeeps * even;
    for (int cut = from; cut < to; ++cut)
        if (const Both p = both(cut); p.share >= enough && p.time() < both(best).time()) best = cut;
    for (const double least = both(best).time(); near > 0.0 && best + 1 < to; ++best)
        if (const Both p = both(best + 1); p.share < enough || p.time() > (1.0 + near) * least) break;
    LayerCut c{best, both(best).computing, both(best).uploading, both(best).share, both(best).pace};
    for (int cut = from; cut < to; ++cut)
        if (const Both p = both(cut); cut != best && p.share >= enough && (c.other == 0 || p.time() < c.other_pace)) c.other = cut, c.other_pace = p.time();
    c.here = part(0, best, first), c.there = part(best, n, second);
    return c;
}

/// How a prompt is cut into chunks: of `rows` each, and what is left over joins the last one or is a chunk of its own.
struct ChunkPlan {
    int64_t rows = 0;
    bool joins = false;
    double seconds = 0.0;   ///< what the prompt takes by the times it was made from
    /// Rows of the next chunk when `left` tokens are still to be read.
    int64_t next(int64_t left) const { return left <= rows || (joins && left < 2 * rows) ? left : rows; }
};

/// The chunks that read `tokens` soonest.  A chunk passes the first card's layers, then the second's, while the next one is
/// on the first card: every chunk uploads its experts again, so long ones save uploads; but one card waits through the first
/// chunk and the other through the last, the longer the more rows these have.  `first` and `second` give the seconds a chunk
/// of so many rows takes on each card (on one card `second` is 0).  Sizes go from `least` to `most` in steps of `piece`.
template <class First, class Second>
ChunkPlan chunk_plan(int64_t tokens, int64_t piece, int64_t least, int64_t most, const First& first, const Second& second) {
    const auto seconds = [&](const ChunkPlan& plan) {
        double here = 0.0, there = 0.0;   // when each card is done with the chunks so far
        for (int64_t left = tokens; left > 0;) {
            const int64_t rows = plan.next(left);
            here += first(rows);
            there = std::max(here, there) + second(rows);
            left -= rows;
        }
        return there;
    };
    ChunkPlan best;
    for (int64_t rows = least; rows <= most; rows += piece) {
        const int64_t rest = tokens % rows;
        for (const bool joins : {false, true}) {
            if (joins && (tokens < rows || rows + rest > most)) continue;
            ChunkPlan plan{rows, joins};
            plan.seconds = seconds(plan);
            if (best.rows == 0 || plan.seconds < best.seconds) best = plan;
        }
        if (rows >= tokens) break;
    }
    return best;
}

}  // namespace basalt::core
