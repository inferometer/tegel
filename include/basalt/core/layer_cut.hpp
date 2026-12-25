// include/basalt/core/layer_cut.hpp - where a two-card split cuts a model's layers: free of CUDA, so a CPU test drives it.
#pragma once

#include <algorithm>
#include <limits>
#include <vector>

namespace basalt::core {

struct CutLayer {
    double dense = 0.0;     ///< bytes that must lie on the layer's card
    double experts = 0.0;   ///< bytes it holds as far as there is room; a prompt's chunk has the rest uploaded
};
struct CutCard {
    double room = 0.0;      ///< bytes for its layers
    double speed = 0.0;     ///< layers a second it computes for a chunk; 0 where it is not known
    double link = 0.0;      ///< bytes a second from the host; 0 where it is not known or nothing is uploaded
};

/// The least part of the experts a card gives up for speed: a cut that costs more of them slows down decoding.
inline constexpr double kCutKeeps = 0.75;

/// The second card's first layer, one of `from` to `to` - 1.  The cards work on a prompt's chunks at the same time, so the
/// slower one sets the pace: the cut where it takes the least time, computing or uploading, among those that leave both
/// cards room for nearly the share of their experts the most even cut gives them.  Without both speeds it is that one.
inline int layer_cut(const std::vector<CutLayer>& layers, const CutCard& first, const CutCard& second, int from, int to) {
    struct Part {
        double share, time;
    };
    const int n = static_cast<int>(layers.size());
    const auto part = [&](int a, int b, const CutCard& card) {
        double room = card.room, experts = 0.0;
        for (int l = a; l < b; ++l) {
            room -= layers[static_cast<size_t>(l)].dense;
            experts += layers[static_cast<size_t>(l)].experts;
        }
        constexpr double kAll = std::numeric_limits<double>::infinity();
        return Part{experts > 0.0 ? room / experts : room < 0.0 ? -kAll : kAll,
                    std::max((b - a) / card.speed, card.link > 0.0 ? (experts - std::max(room, 0.0)) / card.link : 0.0)};
    };
    const auto both = [&](int cut) {
        const Part a = part(0, cut, first), b = part(cut, n, second);
        return Part{std::min(a.share, b.share), std::max(a.time, b.time)};
    };
    int best = from;
    for (int cut = from + 1; cut < to; ++cut)
        if (both(cut).share > both(best).share) best = cut;
    const double even = both(best).share;
    if (!(first.speed > 0.0) || !(second.speed > 0.0) || even <= 0.0) return best;
    const double enough = even >= 1.0 ? 1.0 : kCutKeeps * even;
    for (int cut = from; cut < to; ++cut)
        if (const Part p = both(cut); p.share >= enough && p.time < both(best).time) best = cut;
    return best;
}

}  // namespace basalt::core
