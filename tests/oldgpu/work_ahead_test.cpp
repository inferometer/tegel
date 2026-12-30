// tests/oldgpu/work_ahead_test.cpp - the widths WorkAhead chooses, on invented cards and drafts.
#include "oldgpu/work_ahead.hpp"

#include <cstdio>
#include <vector>

using basalt::oldgpu::WorkAhead;

static int failed = 0;
static void check(bool ok, const char* what) {
    if (!ok) std::printf("FAIL %s\n", what), ++failed;
}

static void measured(WorkAhead& w, double first, double second, double draft) {
    for (int i = 0; i < 20; ++i) {
        for (int r = 1; r <= 8; ++r) w.took(WorkAhead::kFirst, r, first * (4 + r)), w.took(WorkAhead::kSecond, r, second * (4 + r));
        w.drafting_took(draft);
    }
}

int main() {
    const std::vector<float> sure(15, 0.999f), poor(15, 0.05f);
    std::vector<float> doubt = sure;
    doubt[2] = 0.05f;
    {
        WorkAhead w;
        check(w.choose(sure.data(), 0, 16).window == 1 && w.choose(sure.data(), 0, 16).ahead <= 0, "no drafts: one row, none ahead");
        const auto c = w.choose(sure.data(), 15, 6);
        check(c.window <= 6 && c.window + c.ahead <= 16, "never more than asked for, nor than the block has");
        check(w.ahead(sure.data(), 3, 4, false) == 0, "nothing ahead of a window that takes the whole block");
    }
    {
        WorkAhead w;
        measured(w, 6.0, 5.0, 13.0);
        check(w.ahead(sure.data(), 15, 4, false) > 0, "sure drafts: rows ahead");
        const auto c = w.choose(poor.data(), 15, 16);
        check(c.window == 1, "poor drafts: one row");
        const auto d = w.choose(doubt.data(), 15, 16);
        check(d.window <= 3, "a window ends before the doubtful draft");
        check(w.card_ms(WorkAhead::kFirst, 8) > 71.0 && w.card_ms(WorkAhead::kFirst, 8) < 73.0, "a width's own time");
        check(w.card_ms(WorkAhead::kFirst, 12) > w.card_ms(WorkAhead::kFirst, 8), "a width not timed costs more than the widest that was");
    }
    {
        WorkAhead w;
        const double before = w.rate(0.9f);
        for (int i = 0; i < 100; ++i) w.judged(0.9f, i % 2 == 0);
        check(before > 0.89 && w.rate(0.9f) < 0.62, "stated chances give way to what drafts turned out to be worth");
        check(w.rate(0.99f) > 0.98, "each range of chances for itself");
    }
    {   // a first card far slower than the second one: work ahead would hold up the next window
        WorkAhead w;
        measured(w, 20.0, 1.0, 1.0);
        const std::vector<float> even(15, 0.4f);
        check(w.ahead(even.data(), 15, 1, false) == 0, "no rows ahead that cost more than they save");
    }
    {   // a start that reads the times kept from another one chooses as that one did
        WorkAhead w, fresh;
        measured(w, 4.0, 1.0, 2.0);
        check(fresh.times(w.times()), "the times of one are taken by another");
        bool same = true;
        for (int r = 1; r <= WorkAhead::kRows; ++r) same = same && fresh.card_ms(WorkAhead::kFirst, r) == w.card_ms(WorkAhead::kFirst, r) && fresh.card_ms(WorkAhead::kSecond, r) == w.card_ms(WorkAhead::kSecond, r);
        const auto a = w.choose(sure.data(), 15, 16), b = fresh.choose(sure.data(), 15, 16);
        check(same && a.window == b.window && a.ahead == b.ahead, "which then prices and chooses like it");
        check(!fresh.times({}) && !fresh.times({1.0, 2.0}), "a list of another length is not taken");
    }
    std::printf(failed ? "%d failed\n" : "work_ahead_test: ok\n", failed);
    return failed != 0;
}
