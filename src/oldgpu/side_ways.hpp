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

/// What time_side_ways() measured: for each way a step's median and its 90th percentile, in ms, and the way to take.
struct SideTimes {
    std::vector<double> ms, slow_ms;
    int best = 0;
};

/// Times `ways` ways of running one step (a written row, a window of rows) and chooses. Way 0 is the plain one, everything in one queue; another
/// way is taken only if its median is under way 0's by the share `gain`, and of several the one with the least median.
///
/// `step(way)` runs one step in that way and comes back when the cards have computed it; false ends the timing with the caller's error. Every way
/// must run the same work (the same token again, the same experts on the cards), or the work is timed and not the way. Each way first runs `warm`
/// steps that do not count. Then the ways run there and back (0 .. n-1, n-1 .. 0), half of `steps` each time, every step timed alone: a clock that
/// rises at the start or a card that warms up meets every way alike, and the median drops a step that an interrupt lengthened.
///
/// The caller runs it once the model is open and before the first request, a card of a pair by itself where each has its own way, and empties
/// what the steps wrote afterwards. Nothing is kept here.
///
/// Its limit: a way that is faster in the median and now and then much slower is not seen by the choice. The 90th percentile is in the result
/// and in side_line() so that a start line shows it; a model that knows such a card overrules the result itself.
template <class Step, class Clock = std::chrono::steady_clock>
bool time_side_ways(int ways, int warm, int steps, double gain, Step&& step, SideTimes& out) {
    out = {};
    if (ways < 1 || steps < 2) return true;
    std::vector<std::vector<double>> times(static_cast<size_t>(ways));
    for (int w = 0; w < ways; ++w)
        for (int i = 0; i < warm; ++i)
            if (!step(w)) return false;
    const auto run = [&](int w, int n) {
        for (int i = 0; i < n; ++i) {
            const auto from = Clock::now();
            if (!step(w)) return false;
            times[static_cast<size_t>(w)].push_back(std::chrono::duration<double, std::milli>(Clock::now() - from).count());
        }
        return true;
    };
    for (int w = 0; w < ways; ++w)
        if (!run(w, steps / 2)) return false;
    for (int w = ways - 1; w >= 0; --w)
        if (!run(w, steps - steps / 2)) return false;
    for (std::vector<double>& t : times) {
        std::sort(t.begin(), t.end());
        out.ms.push_back(t[t.size() / 2]);
        out.slow_ms.push_back(t[std::min(t.size() - 1, t.size() * 9 / 10)]);
    }
    for (int w = 1; w < ways; ++w)
        if (out.ms[static_cast<size_t>(w)] < out.ms[static_cast<size_t>(out.best)]) out.best = w;
    if (out.ms[static_cast<size_t>(out.best)] >= out.ms[0] * (1.0 - gain)) out.best = 0;
    return true;
}

/// The start line of a timing, the same for every model: `what` is the step ("a single row"), `names` the ways in their order.
inline std::string side_line(std::string_view what, std::span<const std::string_view> names, const SideTimes& t, int steps) {
    std::string line = "--side-queues auto: ";
    line.append(what).append(": ");
    if (t.ms.size() != names.size() || names.empty()) return line + "not timed";
    line.append(names[static_cast<size_t>(t.best)]).append("; ms a step, median and 90th percentile of ").append(std::to_string(steps)).append(":");
    for (size_t w = 0; w < names.size(); ++w) {
        char figures[64];
        std::snprintf(figures, sizeof figures, " %.2f %.2f", t.ms[w], t.slow_ms[w]);
        line.append(w > 0 ? ", " : " ").append(names[w]).append(figures);
    }
    return line;
}

}  // namespace basalt::oldgpu
