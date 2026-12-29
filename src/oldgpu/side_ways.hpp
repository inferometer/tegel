// src/oldgpu/side_ways.hpp - which way of running a few rows' launches is the fastest on the cards a model has opened: timed there, not known by the
// kind of card (--side-queues auto). No card and no model in here: side_queues.hpp, which has the queues, includes it.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace basalt::oldgpu {

/// What time_side_ways() measured: for each way a step's median and its 90th percentile, in ms, its gain on way 0, and the way to take.
struct SideTimes {
    std::vector<double> ms, slow_ms;
    std::vector<double> gain;   ///< the median over the steps of (way 0's time - this way's time of the same step), as a share of way 0's median; 0 for way 0
    int best = 0;
    int steps = 0;              ///< the steps that counted: all of them, or the first half where that was clear
    double took_ms = 0.0;       ///< the whole timing, the warm steps included
};

/// Times `ways` ways of running one step (a written row, a window of rows) and chooses. Way 0 is the plain one, everything in one queue; another
/// way is taken only if it gains the share `gain` on way 0, and of several the one that gains most.
///
/// `step(way, i)` runs step i in that way and comes back when the cards have computed it; false ends the timing with the caller's error. Step i
/// is the same work in every way: the same tokens at the same positions behind the same context, different from step to step as a text's are (a
/// caller's fixed list of ordinary tokens, i-th of it at position i), so that the experts off the cards and the context are in it as in real
/// tokens. A way changes no bits, so a way that writes a step's position again leaves the context as it was. The steps must leave no trace in
/// what the model learns from its tokens (RoutedExperts::uncounted), and the caller empties what they wrote afterwards. Nothing is kept here.
///
/// Every step runs in all ways before the next one, in the order 0 .. n-1 for an even step and n-1 .. 0 for an odd one (with two ways: one,
/// beside, beside, one), so that no way always finds the CPU's caches warm from the other, and a clock that rises or a card that warms up meets
/// every way alike. The first `warm` steps do not count; `steps` more do. A way's gain is the median of the differences to way 0 step by step,
/// not the difference of two medians: a step's own length, which its tokens and the context's depth make, is in both of a pair and leaves it.
///
/// `clear` (a share, 0 = never) ends the timing after half the steps, where the answer is plain: when a way's gain is over `clear`, or every
/// other way's is under -`clear`. A result inside `clear` runs all the steps.
///
/// The caller runs it once the model is open and before the first request, a card of a pair by itself where each has its own way.
///
/// Its limit: a way that is faster in the median and now and then much slower is not seen by the choice. The 90th percentile is in the result
/// and in side_line() so that a start line shows it; a model that knows such a card overrules the result itself.
template <class Step, class Clock = std::chrono::steady_clock>
bool time_side_ways(int ways, int warm, int steps, double gain, double clear, Step&& step, SideTimes& out) {
    out = {};
    if (ways < 1 || steps < 2) return true;
    const auto begun = Clock::now();
    std::vector<std::vector<double>> times(static_cast<size_t>(ways));
    const auto median = [](std::vector<double> t) {
        std::sort(t.begin(), t.end());
        return t.size() % 2 == 1 ? t[t.size() / 2] : (t[t.size() / 2 - 1] + t[t.size() / 2]) / 2.0;
    };
    const auto gains = [&] {
        std::vector<double> g(static_cast<size_t>(ways), 0.0);
        const double plain = median(times[0]);
        for (size_t w = 1; w < g.size() && plain > 0.0; ++w) {
            std::vector<double> d(times[0].size());
            for (size_t i = 0; i < d.size(); ++i) d[i] = times[0][i] - times[w][i];
            g[w] = median(std::move(d)) / plain;
        }
        return g;
    };
    const int half = steps / 2 - steps / 2 % 2;   // whole pairs of an even and an odd step: every way as often first as last
    for (int i = 0; i < warm + steps; ++i) {
        for (int n = 0; n < ways; ++n) {
            const int w = i % 2 == 0 ? n : ways - 1 - n;
            const auto from = Clock::now();
            if (!step(w, i)) return false;
            if (i >= warm) times[static_cast<size_t>(w)].push_back(std::chrono::duration<double, std::milli>(Clock::now() - from).count());
        }
        if (clear > 0.0 && ways > 1 && half > 0 && i + 1 == warm + half) {
            const std::vector<double> g = gains();
            if (*std::max_element(g.begin() + 1, g.end()) > clear || *std::max_element(g.begin() + 1, g.end()) < -clear) break;
        }
    }
    out.steps = static_cast<int>(times[0].size());
    out.gain = gains();
    for (std::vector<double>& t : times) {
        out.ms.push_back(median(t));
        std::sort(t.begin(), t.end());
        out.slow_ms.push_back(t[std::min(t.size() - 1, t.size() * 9 / 10)]);
    }
    for (int w = 1; w < ways; ++w)
        if (out.gain[static_cast<size_t>(w)] > out.gain[static_cast<size_t>(out.best)]) out.best = w;
    if (out.gain[static_cast<size_t>(out.best)] < gain) out.best = 0;
    out.took_ms = std::chrono::duration<double, std::milli>(Clock::now() - begun).count();
    return true;
}

/// The start line of a timing, the same for every model: `what` is the step ("a single row"), `names` the ways in their order.
inline std::string side_line(std::string_view what, std::span<const std::string_view> names, const SideTimes& t) {
    std::string line = "--side-queues auto: ";
    line.append(what).append(": ");
    if (t.ms.size() != names.size() || names.empty()) return line + "not timed";
    line.append(names[static_cast<size_t>(t.best)]).append("; ms a step, median and 90th percentile of ").append(std::to_string(t.steps)).append(":");
    for (size_t w = 0; w < names.size(); ++w) {
        char figures[96];
        if (w == 0) std::snprintf(figures, sizeof figures, " %.2f %.2f", t.ms[w], t.slow_ms[w]);
        else std::snprintf(figures, sizeof figures, " %.2f %.2f, step by step %+.1f %%", t.ms[w], t.slow_ms[w], 100.0 * t.gain[w]);
        line.append(w > 0 ? ", " : " ").append(names[w]).append(figures);
    }
    char took[48];
    std::snprintf(took, sizeof took, "; timed in %.2f s", t.took_ms / 1000.0);
    return line + took;
}

/// The start line of a choice that was not timed: `what` is the step, `way` the way taken, `why` what the choice rests on.
inline std::string side_line_untimed(std::string_view what, std::string_view way, std::string_view why) {
    return std::string("--side-queues auto: ").append(what).append(": ").append(way).append(", not timed: ").append(why).append("; --side-queues on or off tries the other way");
}

}  // namespace basalt::oldgpu
