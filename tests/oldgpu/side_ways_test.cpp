// tests/oldgpu/side_ways_test.cpp - the timed choice between ways of running a few rows' launches, on a clock the test moves.
#include "oldgpu/side_ways.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

using basalt::oldgpu::SideTimes;

static int failed = 0;
static void check(bool ok, const char* what) {
    if (!ok) std::printf("FAIL %s\n", what), ++failed;
}

// A clock that a step moves by what it "takes", in microseconds.
struct Fake {
    using duration = std::chrono::microseconds;
    using rep = duration::rep;
    using period = duration::period;
    using time_point = std::chrono::time_point<Fake>;
    static constexpr bool is_steady = true;
    static inline rep at = 0;
    static time_point now() { return time_point(duration(at)); }
};

struct Run {
    std::vector<int> us;       // what a step of each way takes
    std::vector<int> order;    // the ways as they ran
    std::vector<int> steps;    // and their steps
    int slow_way = -1, slow_every = 0;   // every slow_every-th step of slow_way takes ten times as long
    int fail_at = -1;          // the run, counted over all, that fails
    double drift = 0.0;        // every run takes this share more than the one before
    double second = 0.0;       // a way that is not the first of its step takes this share less: the caches are warm
    std::vector<double> length;   // step i takes length[i % size] times as long in every way: its tokens, its depth
    double clear = 0.0;        // time_side_ways()'s early end
    std::vector<int> count;
    bool time(int warm, int n, double gain, SideTimes& t) {
        count.assign(us.size(), 0), order.clear(), steps.clear();
        double scale = 1.0;
        auto step = [&](int w, int i) {
            if (static_cast<int>(order.size()) == fail_at) return false;
            const bool first = steps.empty() || steps.back() != i;
            order.push_back(w), steps.push_back(i);
            const bool slow = w == slow_way && slow_every > 0 && ++count[static_cast<size_t>(w)] % slow_every == 0;
            scale *= 1.0 + drift;
            const double len = length.empty() ? 1.0 : length[static_cast<size_t>(i) % length.size()];
            Fake::at += static_cast<Fake::rep>(us[static_cast<size_t>(w)] * (slow ? 10 : 1) * scale * len * (first ? 1.0 : 1.0 - second));
            return true;
        };
        return basalt::oldgpu::time_side_ways<decltype(step)&, Fake>(static_cast<int>(us.size()), warm, n, gain, clear, step, t);
    }
};

static bool near(double a, double b) { return a > b - 1e-9 && a < b + 1e-9; }

int main() {
    SideTimes t;
    Run r;
    r.us = {1000, 950};
    check(r.time(1, 4, 0.01, t) && t.best == 1, "a way 5 % faster is taken");
    check(r.order == std::vector<int>({0, 1, 1, 0, 0, 1, 1, 0, 0, 1}) && r.steps == std::vector<int>({0, 0, 1, 1, 2, 2, 3, 3, 4, 4}),
          "every step in both ways before the next: one, beside, beside, one");
    check(t.ms.size() == 2 && near(t.ms[0], 1.0) && near(t.ms[1], 0.95) && near(t.slow_ms[1], 0.95) && near(t.gain[1], 0.05) && t.gain[0] == 0.0 && t.steps == 4,
          "the medians in ms and the gain step by step");
    check(near(t.took_ms, 9.75), "the whole timing's length, warm steps included");
    r.us = {1000, 995};
    check(r.time(2, 8, 0.01, t) && t.best == 0, "half a percent is not enough");
    r.us = {1000, 1100};
    check(r.time(0, 8, 0.01, t) && t.best == 0 && near(t.gain[1], -0.1), "a slower way is not taken");
    r.us = {1000, 900, 800};
    check(r.time(1, 24, 0.01, t) && t.best == 2, "of several the one that gains most");
    check(r.order[0] == 0 && r.order[1] == 1 && r.order[2] == 2 && r.order[3] == 2 && r.order[4] == 1 && r.order[5] == 0, "several ways: up, then down");
    r.us = {1000, 800, 900};
    check(r.time(1, 24, 0.01, t) && t.best == 1, "which need not be the last");
    // a step in ten of the faster way is slow: the median does not see it, the 90th percentile says it
    r.us = {1000, 900}, r.slow_way = 1, r.slow_every = 10;
    check(r.time(0, 40, 0.01, t) && t.best == 1 && near(t.ms[1], 0.9) && near(t.slow_ms[1], 9.0) && near(t.slow_ms[0], 1.0), "a slow step now and then shows in the 90th percentile only");
    const std::string_view names[] = {"one queue", "beside"};
    check(basalt::oldgpu::side_line("a single row", names, t) ==
              "--side-queues auto: a single row: beside; ms a step, median and 90th percentile of 40: one queue 1.00 1.00, beside 0.90 9.00, step by step +10.0 %; timed in 0.11 s",
          "the start line");
    // steps of very different lengths, as tokens with experts off the card and a growing context make them: the way that is 2 % faster in
    // every step gains 2 % step by step, whatever the steps' own lengths
    r = {}, r.us = {10000, 9800}, r.length = {1.0, 3.0, 1.5, 0.7, 2.2, 1.1, 5.0};
    check(r.time(2, 24, 0.01, t) && t.best == 1 && t.gain[1] > 0.015 && t.gain[1] < 0.045, "the steps' own lengths leave the pairs");
    // the way that runs second in a step finds the caches warm and takes 6 % less: each way is second as often as first, so equal ways stay equal
    r = {}, r.us = {10000, 10000}, r.second = 0.06;
    check(r.time(2, 24, 0.01, t) && t.best == 0 && near(t.gain[1], 0.0), "warm caches for the second way of a step favour neither");
    r.us = {10000, 9800};
    check(r.time(2, 24, 0.01, t) && t.best == 1 && t.gain[1] > 0.015 && t.gain[1] < 0.025, "and a real 2 % still shows");
    // the early end: a plain answer after half the steps, a close one runs them all
    r = {}, r.us = {1000, 900}, r.clear = 0.03;
    check(r.time(2, 8, 0.01, t) && t.best == 1 && t.steps == 4 && r.order.size() == 12, "10 % faster: half the steps are enough");
    r.us = {1000, 1100};
    check(r.time(2, 8, 0.01, t) && t.best == 0 && t.steps == 4, "10 % slower: the same, for the plain way");
    r.us = {1000, 980};
    check(r.time(2, 8, 0.01, t) && t.best == 1 && t.steps == 8 && r.order.size() == 20, "2 % apart is inside the 3 %: all the steps");
    r.us = {1000, 900, 995};
    check(r.time(1, 8, 0.01, t) && t.best == 1 && t.steps == 4, "of several, one clearly faster ends it");
    r.us = {1000, 1100, 1005};
    check(r.time(1, 8, 0.01, t) && t.best == 0 && t.steps == 8, "one other way close to the plain one: all the steps");
    r.us = {1000, 900};
    check(r.time(0, 10, 0.01, t) && t.steps == 4, "the half is whole pairs of an even and an odd step");
    // a clock that falls by 0.1 % a run: the ways take turns at being first, so equal ways stay equal
    r = {}, r.us = {100000, 100000}, r.clear = 0.03, r.drift = -0.001;
    check(r.time(0, 16, 0.01, t) && t.steps == 16 && t.best == 0 && t.gain[1] > -0.001 && t.gain[1] < 0.001, "a drift does not turn equal ways");
    check(basalt::oldgpu::side_line("a single row", names, t).find("90th percentile of 16:") != std::string::npos, "the line counts the steps that ran");
    r = {}, r.us = {1000, 900}, r.fail_at = 5;
    check(!r.time(1, 8, 0.01, t), "a failed step ends the timing");
    r = {}, r.us = {1000};
    check(r.time(1, 8, 0.01, t) && t.best == 0 && t.ms.size() == 1, "one way is its own choice");
    check(r.time(1, 1, 0.01, t) && t.best == 0 && t.ms.empty() && r.order.empty(), "too few steps: nothing runs");
    const std::string_view one[] = {"one queue"};
    check(basalt::oldgpu::side_line("a single row", one, t) == "--side-queues auto: a single row: not timed", "and the line says so");
    // the trial on a model's own steps: ways by turns, noise that falls on either way by chance
    {
        using basalt::oldgpu::SideTrial;
        uint32_t seed = 7;
        const auto noise = [&] { seed = seed * 1664525u + 1013904223u; return static_cast<double>(seed >> 8) / 16777216.0; };   // 0 to 1
        // a step of way 0 takes 10 ms, of way 1 `one` times that; each +- 4 %, and one in `far` steps three times as long
        const auto run = [&](SideTrial& t, double one, int far, int most, std::vector<int>* order = nullptr, int unclean = 0) {
            int steps = 0;
            for (; steps < most && !t.decided(); ++steps) {
                const int w = t.way();
                if (order != nullptr) order->push_back(w);
                double ms = 10.0 * (w == 1 ? one : 1.0) * (0.96 + 0.08 * noise());
                if (far > 0 && steps % far == far - 1) ms *= 3.0;
                const bool clean = unclean == 0 || (unclean > 0 ? steps % unclean != 0 : steps % -unclean == 0);   // one in `unclean` is not; of -unclean, one is
                t.took(w, clean ? ms : ms * 20.0, clean);
            }
            return steps;
        };
        SideTrial a;
        std::vector<int> order;
        int n = run(a, 0.97, 0, 5000, &order);
        check(order[0] == 0 && order[1] == 1 && order[2] == 1 && order[3] == 0 && order[4] == 0 && order[5] == 1, "the trial's ways take turns: one, beside, beside, one");
        check(a.decided() && a.way() == 1 && n == 256 && a.found().steps == 128, "3 % faster is taken at the first check, 128 steps a way");
        check(a.found().gain > 0.025 && a.found().gain < 0.035 && a.found().error > 0.001 && a.found().error < 0.006, "the gain and its standard error");
        const std::string_view names[] = {"one queue", "beside"};
        check(a.line("a single row", names).rfind("--side-queues auto: a single row: beside after 128 steps a way of the replies: one queue ", 0) == 0 &&
                  a.line("a single row", names).find("(standard error)") != std::string::npos,
              "the line of a decision");
        for (int i = 0; i < 50; ++i) a.took(a.way(), 15.0);
        check(a.decided() && a.way() == 1, "a decision stays for the run");
        SideTrial b;
        seed = 7;
        n = run(b, 1.0, 0, 5000);
        check(b.decided() && b.way() == 0 && n <= 512, "equal ways: one queue");
        // a gain on the line itself: nothing is shown either way, and the prior stays
        SideTrial b1(SideTrial::Rule{.prior = 1});
        seed = 7;
        n = run(b1, 0.99, 0, 5000);
        check(b1.decided() && b1.way() == 1 && n == 512 && b1.found().open &&
                  b1.line("a single row", names).rfind("--side-queues auto: a single row: beside, as measured on cards of its kind, the trial staying inside the margin after 256 steps a way", 0) == 0,
              "a gain on the line and a prior for the second way: it is kept, and the line says why");
        SideTrial b2(SideTrial::Rule{.prior = 1});
        n = run(b2, 1.03, 0, 5000);
        check(b2.decided() && b2.way() == 0 && n == 256 && !b2.found().open, "a prior is overturned by 3 % the other way");
        SideTrial c;
        n = run(c, 1.03, 0, 5000);
        check(c.decided() && c.way() == 0 && n == 256, "a slower way is not taken");
        SideTrial d;
        seed = 7;
        n = run(d, 0.997, 0, 5000);
        check(d.decided() && d.way() == 0 && n == 512, "0.3 % stays inside the margin: the prior after the most steps");
        SideTrial d2(SideTrial::Rule{.prior = 1});
        seed = 7;
        n = run(d2, 0.985, 0, 5000);
        check(d2.decided() && d2.way() == 1 && n == 512 && d2.found().gain > 0.012 && d2.found().open, "1.5 % is less than a margin over the line: the prior stays");
        SideTrial e;
        n = run(e, 0.97, 0, 5000, nullptr, 3);
        check(e.decided() && e.way() == 1 && n > 256 && e.found().ms[0] < 11.0, "steps that are not clean count for neither way");
        SideTrial f;
        n = run(f, 0.97, 7, 5000);
        check(f.decided() && f.way() == 1, "a slow step in seven of both ways does not turn it");
        // way 1 is 3 % faster in the median, and one step in eight of it takes 30 % longer: its 90th percentile forbids it
        SideTrial g(SideTrial::Rule{.prior = 1});
        for (int i = 0; i < 5000 && !g.decided(); ++i) {
            const int w = g.way();
            g.took(w, 10.0 * (w == 1 ? (i % 16 < 2 ? 1.3 : 0.97) : 1.0) * (0.99 + 0.02 * noise()));
        }
        check(g.decided() && g.way() == 0 && g.found().gain > 0.02, "a way that is now and then much slower is not taken");
        SideTrial h(SideTrial::Rule{.first = 8, .most = 16});
        seed = 11;
        n = run(h, 1.0, 0, 5000);
        check(h.decided() && h.way() == 0 && n == 32, "the most steps of a rule end an open trial with one queue");
        // nine steps in ten are not clean: the end comes after 2 * most steps with about 25 clean ones a way
        SideTrial k(SideTrial::Rule{.prior = 1});
        n = run(k, 0.9, 0, 5000, nullptr, -10);
        check(k.decided() && k.way() == 1 && n == 512 && k.found().few && k.found().steps < 128 &&
                  k.line("a single row", names).rfind("--side-queues auto: a single row: beside, as measured on cards of its kind: of 512 written steps only ", 0) == 0 &&
                  k.line("a single row", names).find("too few to tell") != std::string::npos,
              "too few clean steps: the trial ends with the prior after twice the most steps, and the line says why");
        // one step in three is not clean and the first check finds nothing: the end closes on the clean steps there are
        SideTrial m(SideTrial::Rule{.prior = 1});
        seed = 7;
        n = run(m, 0.99, 0, 5000, nullptr, 3);
        check(m.decided() && m.way() == 1 && n == 512 && m.found().open && !m.found().few && m.found().steps >= 128 && m.found().steps < 256, "an end with enough clean steps checks them and leaves nothing open");
        check(SideTrial().line("a single row", names) == "--side-queues auto: a single row: not decided", "no line before a decision");
        // the steps of a model: single rows are not tried here, windows are, with the second way as their prior
        basalt::oldgpu::SideSteps steps;
        check(!steps.on() && steps.begin(1, 4) == -1 && !steps.timed(), "steps: nothing is tried before set()");
        steps.set(false, true, 0, 1);
        bool window = false;
        check(steps.on() && steps.begin(1, 4) == -1 && !steps.timed() && steps.end(true, window) == nullptr, "steps: rows that are not tried keep their way and time nothing");
        check(steps.begin(2, 4) == 1 && !steps.timed(), "steps: a window narrower than the full one runs the windows' prior way, untimed");
        check(steps.begin(4, 4) == 0 && steps.timed() && steps.end(true, window) == nullptr && !steps.timed(), "steps: a full window is timed, in the trial's turn");
        check(steps.begin(4, 4) == 1 && steps.timed(), "steps: the next full window takes the other way");
        steps.drop();
        check(!steps.timed() && steps.end(true, window) == nullptr && steps.begin(4, 4) == 1, "steps: a dropped step counts for nothing, and the turn stays");
    }
    std::printf(failed ? "%d failed\n" : "side ways: all passed\n", failed);
    return failed ? 1 : 0;
}
