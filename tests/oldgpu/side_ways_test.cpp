// tests/oldgpu/side_ways_test.cpp - the timed choice between ways of running a few rows' launches, on a clock the test moves.
#include "oldgpu/side_ways.hpp"

#include <chrono>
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
    int slow_way = -1, slow_every = 0;   // every slow_every-th step of slow_way takes ten times as long
    int fail_at = -1;          // the step, counted over all, that fails
    double drift = 0.0;        // every step takes this share more than the one before
    double clear = 0.0;        // time_side_ways()'s early end
    std::vector<int> count;
    bool time(int warm, int steps, double gain, SideTimes& t) {
        count.assign(us.size(), 0), order.clear();
        double scale = 1.0;
        auto step = [&](int w) {
            if (static_cast<int>(order.size()) == fail_at) return false;
            order.push_back(w);
            const bool slow = w == slow_way && slow_every > 0 && ++count[static_cast<size_t>(w)] % slow_every == 0;
            scale *= 1.0 + drift;
            Fake::at += static_cast<Fake::rep>(us[static_cast<size_t>(w)] * (slow ? 10 : 1) * scale);
            return true;
        };
        return basalt::oldgpu::time_side_ways<decltype(step)&, Fake>(static_cast<int>(us.size()), warm, steps, gain, clear, step, t);
    }
};

int main() {
    SideTimes t;
    Run r;
    r.us = {1000, 950};
    check(r.time(2, 8, 0.01, t) && t.best == 1, "a way 5 % faster is taken");
    check(r.order == std::vector<int>({0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0}), "warm steps of every way, then there and back");
    check(t.ms.size() == 2 && t.ms[0] == 1.0 && t.ms[1] == 0.95 && t.slow_ms[1] == 0.95, "the medians in ms");
    r.us = {1000, 995};
    check(r.time(2, 8, 0.01, t) && t.best == 0, "half a percent is not enough");
    r.us = {1000, 1100};
    check(r.time(0, 8, 0.01, t) && t.best == 0, "a slower way is not taken");
    r.us = {1000, 900, 800};
    check(r.time(1, 24, 0.01, t) && t.best == 2, "of several the fastest");
    r.us = {1000, 800, 900};
    check(r.time(1, 24, 0.01, t) && t.best == 1, "which need not be the last");
    // a step in ten of the faster way is slow: the median does not see it, the 90th percentile says it
    r.us = {1000, 900}, r.slow_way = 1, r.slow_every = 10;
    check(r.time(0, 40, 0.01, t) && t.best == 1 && t.ms[1] == 0.9 && t.slow_ms[1] == 9.0 && t.slow_ms[0] == 1.0, "a slow step now and then shows in the 90th percentile only");
    const std::string_view names[] = {"one queue", "beside"};
    check(basalt::oldgpu::side_line("a single row", names, t) ==
              "--side-queues auto: a single row: beside; ms a step, median and 90th percentile of 40: one queue 1.00 1.00, beside 0.90 9.00",
          "the start line");
    // the early end: a plain answer after the way there, a close one runs the way back
    r = {}, r.us = {1000, 900}, r.clear = 0.03;
    check(r.time(2, 8, 0.01, t) && t.best == 1 && t.steps == 4 && r.order == std::vector<int>({0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1}), "10 % faster: the way there is enough");
    r.us = {1000, 1100};
    check(r.time(2, 8, 0.01, t) && t.best == 0 && t.steps == 4, "10 % slower: the same, for the plain way");
    r.us = {1000, 980};
    check(r.time(2, 8, 0.01, t) && t.best == 1 && t.steps == 8 && r.order.size() == 20, "2 % apart is inside the 3 %: there and back");
    r.us = {1000, 900, 995};
    check(r.time(1, 8, 0.01, t) && t.best == 1 && t.steps == 4, "of several, one clearly faster ends it");
    r.us = {1000, 1100, 1005};
    check(r.time(1, 8, 0.01, t) && t.best == 0 && t.steps == 8, "one other way close to the plain one: there and back");
    // a clock that falls by 0.1 % a step favours the later way in the way there: under the 3 % it must not end the timing, and there
    // and back gives the equal ways equal medians within the gain
    r = {}, r.us = {100000, 100000}, r.clear = 0.03, r.drift = -0.001;
    check(r.time(0, 16, 0.01, t) && t.steps == 16 && t.best == 0, "a drift under the clear share does not turn equal ways");
    check(basalt::oldgpu::side_line("a single row", names, t).find("90th percentile of 16:") != std::string::npos, "the line counts the steps that ran");
    r = {}, r.us = {1000, 900}, r.fail_at = 5;
    check(!r.time(1, 8, 0.01, t), "a failed step ends the timing");
    r = {}, r.us = {1000};
    check(r.time(1, 8, 0.01, t) && t.best == 0 && t.ms.size() == 1, "one way is its own choice");
    check(r.time(1, 1, 0.01, t) && t.best == 0 && t.ms.empty() && r.order.empty(), "too few steps: nothing runs");
    const std::string_view one[] = {"one queue"};
    check(basalt::oldgpu::side_line("a single row", one, t) == "--side-queues auto: a single row: not timed", "and the line says so");
    std::printf(failed ? "%d failed\n" : "side ways: all passed\n", failed);
    return failed ? 1 : 0;
}
