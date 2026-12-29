// src/oldgpu/side_ways.hpp - which way of running a few rows' launches is the fastest on the cards a model has opened: timed there, not known by the
// kind of card (--side-queues auto). No card and no model in here: side_queues.hpp, which has the queues, includes it.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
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

/// Which of two ways of running a step is the faster, decided on the steps a model really runs: the written tokens of its replies. Both ways
/// give the same bits, so any step may run either way, and a trial costs no time at the start and leaves nothing to hide from the counts.
/// Way 0 is the plain one. The owner names the way it would take without a trial (`prior`: a rule from measurements of the card's
/// family); the trial keeps that way unless the steps show the other one by a margin.
///
/// The owner asks way() before a step, runs the step that way and reports its time with took(). While nothing is decided the ways take turns
/// in the order one, beside, beside, one, so that the context's growth and a card's warming meet both alike; a step's own length (its
/// tokens, its experts off the card) falls on either way by chance, and the standard error says how far that goes. Not paired.
///
/// Checked when both ways have `first` clean steps, then at twice as many, up to `most`. The steps before a decision run the ways by
/// turns whatever the prior:
///   gain = 1 - median(way 1) / median(way 0), and its standard error from the two medians' own, each taken as
///   1.2533 * 1.4826 * MAD / sqrt(n) (the standard error of a median of normal values, with the spread from the MAD; an approximation).
///   The margin is `margin` or 2 standard errors, whichever is larger.
///   Way 1 for the run: gain - margin >= `gain`. Way 0 for the run: gain + margin < `gain`.
///   Neither after `most` steps a way: the prior, and the line says that the trial stayed inside the margin.
///   Every step counts towards an end, clean or not: after 2 * `most` steps the trial closes on the clean ones it has, and with
///   fewer than `first` of them a way it keeps the prior and says that too few were clean. So a trial never runs more than `most`
///   steps the slower way, whatever a model's steps are like.
///   Way 1 is given up for way 0 in every case when its 90th percentile is more than `slow` over way 0's.
/// The margin has a floor because the standard error understates how far two starts differ: two starts on one card gave +5.4 % +- 0.3
/// and +3.7 % +- 0.4. A gain near the line therefore ends at the prior, the same from start to start.
/// The price of a trial: half of its steps run the slower way, 128 of the first 256 written tokens of a start where the gain is clear,
/// 256 of the first 512 where it is not.
/// Measured for the defaults (one model of 30 layers on an RTX 2070 with experts in RAM; docs/oldgpu/TECHNIQUES.md, entry 44): the standard error was 0.6 % of a
/// step at 64 steps a way, 0.4 % at 128 and 0.3 % at 256, and simulated trials decided as those figures say.
///
/// The state is the loaded model's: it lasts over replies and conversations. A step that did more than a token's work (experts copied
/// to a card, a K/V block grown) is reported as not clean and counts for neither way; one such step costs more than a whole gain.
class SideTrial {
public:
    struct Rule {
        int first = 128;
        int most = 256;
        double gain = 0.01;     ///< the least gain worth the second way
        double margin = 0.01;   ///< the least distance of a measured gain from that line, either side
        double slow = 0.03;
        int prior = 0;          ///< the way kept when the trial stays inside the margin
    };
    /// What the last check found.
    struct Found {
        int steps = 0;                 ///< clean steps of the way with fewer
        double ms[2] = {0.0, 0.0};     ///< medians
        double slow_ms[2] = {0.0, 0.0};   ///< 90th percentiles
        double gain = 0.0, error = 0.0;   ///< shares of way 0's median
        bool open = false;                ///< inside the margin to the end: the prior was kept
        bool few = false;                 ///< the end came with too few clean steps to check: the prior was kept
        int64_t all = 0;                  ///< steps run, clean or not
    };
    SideTrial() = default;
    explicit SideTrial(const Rule& r) : rule_(r), next_(r.first) {}

    /// The way of the next step.
    int way() const { return decided_ ? kept_ : (turn_ % 4 == 1 || turn_ % 4 == 2 ? 1 : 0); }
    bool decided() const { return decided_; }
    /// The way kept when nothing is shown (Rule::prior).
    int prior() const { return rule_.prior; }
    const Found& found() const { return found_; }
    /// The step that way() was asked for has run in `way` and took `ms`. Returns true when this step decided.
    bool took(int way, double ms, bool clean = true) {
        if (decided_) return false;
        ++turn_;
        if (clean && way >= 0 && way <= 1) times_[way].push_back(ms);
        const int have = static_cast<int>(std::min(times_[0].size(), times_[1].size()));
        const bool end = turn_ >= int64_t{2} * rule_.most;
        if (have < next_ && !end) return false;
        found_.all = turn_;
        if (have >= rule_.first) check(end);
        else decided_ = true, kept_ = rule_.prior, found_.open = found_.few = true, found_.steps = have, times_[0] = {}, times_[1] = {};
        return decided_;
    }
    /// The line of a decision: `what` is the step, `names` the two ways.
    std::string line(std::string_view what, std::span<const std::string_view> names) const {
        std::string l = "--side-queues auto: ";
        l.append(what).append(": ");
        if (!decided_ || names.size() != 2) return l + "not decided";
        if (found_.few) {
            char why[160];
            std::snprintf(why, sizeof why, ", as measured on cards of its kind: of %lld written steps only %d a way were without a copied expert or a grown K/V block, too few to tell",
                          static_cast<long long>(found_.all), found_.steps);
            return l.append(names[static_cast<size_t>(kept_)]).append(why);
        }
        char figures[224];
        std::snprintf(figures, sizeof figures, " after %d steps a way of the replies: %.*s %.2f ms, %.*s %.2f (medians; 90th percentiles %.2f and %.2f), gain %+.1f %% +- %.1f (standard error)",
                      found_.steps, static_cast<int>(names[0].size()), names[0].data(), found_.ms[0], static_cast<int>(names[1].size()), names[1].data(), found_.ms[1],
                      found_.slow_ms[0], found_.slow_ms[1], 100.0 * found_.gain, 100.0 * found_.error);
        l.append(names[static_cast<size_t>(kept_)]);
        if (found_.open) l.append(", as measured on cards of its kind, the trial staying inside the margin");
        return l.append(figures);
    }

private:
    /// `end`: the last check, which leaves nothing open.
    void check(bool end) {
        double mad[2];
        for (int w = 0; w < 2; ++w) {
            std::vector<double> t = times_[w];
            std::sort(t.begin(), t.end());
            const auto median = [](const std::vector<double>& v) { return v.size() % 2 == 1 ? v[v.size() / 2] : (v[v.size() / 2 - 1] + v[v.size() / 2]) / 2.0; };
            found_.ms[w] = median(t);
            found_.slow_ms[w] = t[std::min(t.size() - 1, t.size() * 9 / 10)];
            for (double& x : t) x = x > found_.ms[w] ? x - found_.ms[w] : found_.ms[w] - x;
            std::sort(t.begin(), t.end());
            mad[w] = median(t);
        }
        found_.steps = static_cast<int>(std::min(times_[0].size(), times_[1].size()));
        if (found_.ms[0] <= 0.0) return (void) (decided_ = true, kept_ = rule_.prior, found_.open = true);
        const auto error = [&](int w) { return 1.2533 * 1.4826 * mad[w] / std::sqrt(static_cast<double>(times_[w].size())); };
        found_.gain = 1.0 - found_.ms[1] / found_.ms[0];
        found_.error = std::sqrt(error(0) * error(0) + error(1) * error(1)) / found_.ms[0];
        const bool slow = found_.slow_ms[1] > found_.slow_ms[0] * (1.0 + rule_.slow);
        const double margin = std::max(rule_.margin, 2.0 * found_.error);
        if (found_.gain - margin >= rule_.gain) decided_ = true, kept_ = 1;
        else if (found_.gain + margin < rule_.gain) decided_ = true, kept_ = 0;
        else if (next_ >= rule_.most || end) decided_ = true, kept_ = rule_.prior, found_.open = true;
        else next_ = std::min(next_ * 2, rule_.most);
        if (decided_ && kept_ == 1 && slow) kept_ = 0, found_.open = false;
        if (decided_) times_[0] = {}, times_[1] = {};
    }

    Rule rule_;
    int next_ = Rule{}.first;
    int64_t turn_ = 0;
    std::vector<double> times_[2];
    bool decided_ = false;
    int kept_ = 0;
    Found found_;
};

/// The two trials of a model whose written steps run in two ways, one for single rows and one for windows of the full width,
/// and the step under way. The owner asks begin() before a written feed and runs the feed the way it names; end() when the
/// step's tokens are out (the first logits or shortlist asked of it, or the feed's own end where that computes them); drop()
/// when the feed failed or the conversation moved.
class SideSteps {
public:
    /// `single`, `windows`: which are tried. The priors are SideTrial::Rule::prior.
    void set(bool single, bool windows, int prior_single, int prior_windows) {
        tries_[0] = single, tries_[1] = windows;
        trial_[0] = SideTrial(SideTrial::Rule{.prior = prior_single}), trial_[1] = SideTrial(SideTrial::Rule{.prior = prior_windows});
        step_ = -1;
    }
    bool on() const { return tries_[0] || tries_[1]; }
    /// The way of a written feed of `n` rows: 0 the plain one, -1 when rows of that count are not tried and keep the way they
    /// have. A window counts at the full width `full`; a narrower one runs the windows' prior way until they are decided
    /// and their way after.
    int begin(int n, int full) {
        const int kind = n == 1 ? 0 : 1;
        if (!tries_[kind]) return -1;
        const SideTrial& t = trial_[kind];
        const bool timed = !t.decided() && (kind == 0 || n == full);
        const int way = timed || t.decided() ? t.way() : t.prior();
        if (timed) step_ = kind, step_way_ = way, step_from_ = std::chrono::steady_clock::now();
        return way;
    }
    /// A step that begin() timed is under way.
    bool timed() const { return step_ >= 0; }
    /// The step is over. `clean`: it did a token's work and no more (SideTrial), which is the owner's to say: what is unusual
    /// in a step differs from model to model. The trial that it decided, whose way begin() names from now on, or null;
    /// `window` says which.
    const SideTrial* end(bool clean, bool& window) {
        if (step_ < 0) return nullptr;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - step_from_).count();
        const int kind = step_;
        step_ = -1;
        window = kind == 1;
        return trial_[kind].took(step_way_, ms, clean) ? &trial_[kind] : nullptr;
    }
    void drop() { step_ = -1; }

private:
    bool tries_[2] = {false, false};
    SideTrial trial_[2];                 ///< single rows, windows
    int step_ = -1;                      ///< the trial whose step is under way: 0, 1, or none
    int step_way_ = 0;
    std::chrono::steady_clock::time_point step_from_{};
};

}  // namespace basalt::oldgpu
