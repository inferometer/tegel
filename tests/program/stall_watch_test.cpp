// tests/program/stall_watch_test.cpp - when the serve watchdog calls an engine stuck: a beat that stands still for the limit,
// and not the time a PC slept.
#include "stall_watch.hpp"

#include <cstdio>

using basalt::program::serve::StallWatch;
using std::chrono::seconds;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what);
    ++failures;
}

}  // namespace

int main() {
    const StallWatch::Clock::time_point t0{};
    int at = 0;
    const auto now = [&](int step) { return t0 + seconds(at += step); };
    {
        StallWatch w(seconds(60), 5, t0);
        bool early = false;
        for (int i = 0; i < 59; ++i) early |= w.look(true, 5, now(1));
        check(!early, "59 s without a beat is no stall yet");
        check(w.look(true, 5, now(1)), "60 s without a beat is one");
    }
    {
        at = 0;
        StallWatch w(seconds(60), 5, t0);
        for (int i = 0; i < 50; ++i) w.look(true, 5, now(1));
        check(!w.look(true, 6, now(1)) && w.moved(), "a beat starts the count again");
        for (int i = 0; i < 50; ++i) w.look(true, 6, now(1));
        check(!w.look(false, 6, now(1)) && w.moved(), "so does an engine without a request");
        bool stuck = false;
        for (int i = 0; i < 59; ++i) stuck |= w.look(true, 6, now(1));
        check(!stuck && !w.moved(), "the count began at the idle look");
    }
    {
        at = 0;
        StallWatch w(seconds(60), 5, t0);
        for (int i = 0; i < 30; ++i) w.look(true, 5, now(1));
        check(!w.look(true, 5, now(8 * 3600)), "eight hours of sleep are no stall");
        bool stuck = false;
        for (int i = 0; i < 29; ++i) stuck |= w.look(true, 5, now(1));
        check(!stuck, "the count goes on where it was before the sleep");
        check(w.look(true, 5, now(1)), "and an engine that is stuck after it is still found");
    }
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
