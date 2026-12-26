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
};
struct CutCard {
    double room = 0.0;      ///< bytes for its layers
    double speed = 0.0;     ///< work a second it computes for a chunk (layers, where every work is 1); 0 where it is not known
    double link = 0.0;      ///< bytes a second from the host; 0 where it is not known or nothing is uploaded
    double lent = 0.0;      ///< bytes of its experts' places that a chunk's buffers take: those experts are uploaded like the ones without a place
    bool ahead = true;      ///< its uploads run beside its kernels, the slower of the two sets its time; false: its kernels wait for them, the times add
};

struct LayerCut {
    int first = 0;            ///< the second card's first layer
    double computing = 0.0;   ///< time the slower card's layers take for a chunk
    double uploading = 0.0;   ///< time a chunk's experts take to reach the card that waits longest for them
    double share = 0.0;       ///< of its layers' experts, what the card with the smaller part holds; below 0: a card lacks room for its layers
    double pace = 0.0;        ///< time the slower card takes for a chunk, computing and uploading as CutCard::ahead says
    double time() const { return pace; }
};

/// Layers [a, b) on one card: the share of their experts its room holds, and a chunk's times there.
struct CutPart {
    double share = 0.0, computing = 0.0, uploading = 0.0;
    bool ahead = true;   ///< CutCard::ahead
    double time() const { return ahead ? std::max(computing, uploading) : computing + std::max(uploading, 0.0); }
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
/// `keeps`: kCutKeeps, or less for a runtime whose decoding does not follow the smaller card's share.
inline LayerCut layer_cut(const std::vector<CutLayer>& layers, const CutCard& first, const CutCard& second, int from, int to, double near = 0.0,
                          double keeps = kCutKeeps) {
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
    int best = from;
    for (int cut = from + 1; cut < to; ++cut)
        if (both(cut).share > both(best).share) best = cut;
    const double even = both(best).share;
    if (!(first.speed > 0.0) || !(second.speed > 0.0) || even <= 0.0) return {best, 0.0, 0.0, even, 0.0};
    const double enough = even >= 1.0 ? 1.0 : keeps * even;
    for (int cut = from; cut < to; ++cut)
        if (const Both p = both(cut); p.share >= enough && p.time() < both(best).time()) best = cut;
    for (const double least = both(best).time(); near > 0.0 && best + 1 < to; ++best)
        if (const Both p = both(best + 1); p.share < enough || p.time() > (1.0 + near) * least) break;
    return {best, both(best).computing, both(best).uploading, both(best).share, both(best).pace};
}

/// Chunks a prompt of `tokens` makes at `rows` each, when up to `spare` more rows join the last one.
inline int64_t chunk_count(int64_t tokens, int64_t rows, int64_t spare) {
    return tokens <= rows + spare ? 1 : (tokens - spare + rows - 1) / rows;
}

/// Whether two cards read a prompt of `tokens` sooner in chunks of `longer` rows than of `rows`, by the times `cut` gives
/// a chunk of `rows`.  Every chunk uploads its experts again, so longer chunks save uploads; but one card waits through
/// the first chunk and the other through the last, the longer the more rows these have.  The times are start-up estimates
/// that prompts on one card have shown low by up to two times, so the uploads saved must be worth twice that wait.
inline bool longer_chunks_pay(const LayerCut& cut, int64_t tokens, int64_t rows, int64_t longer, int64_t spare) {
    if (longer <= rows) return false;
    constexpr double kMargin = 2.0;
    const double saved = static_cast<double>(chunk_count(tokens, rows, spare) - chunk_count(tokens, longer, spare));
    return saved * cut.uploading > kMargin * cut.computing * static_cast<double>(longer - rows) / static_cast<double>(rows);
}

}  // namespace basalt::core
