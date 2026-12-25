// tests/program/park_due_test.cpp - how long the serve's idle wait stays open for a conversation to ripen for
// parking: park_due_after and park_wait_ms_for (src/program/serve/park_due.hpp), where the idle loop's pipe wait and
// the candidate list meet.
//
// These are the arithmetic the runtime runs, called directly: SessionRuntime::next_park_due() is
// park_due_after(idle_slots(-1, /*any=*/true), busy_now(), kParkAfterBusy) (src/program/serve/session_park.cpp), and
// the idle loop sizes its wait with park_wait_ms_for and ends the wait the moment that returns 0
// (src/program/serve/commands.cpp). The park ladder past that point needs a loaded model, and which conversations
// idle_slots offers at all is the model hook kv_above_base()'s decision - every model that keeps it false reaches
// none of this, which is what the pull request says. CPU only.
#include "park_due.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {
using basalt::program::serve::park_due_after;
using basalt::program::serve::park_wait_ms_for;

int failures = 0;
void check(bool ok, const std::string& what, const std::string& got = "") {
    std::printf("park_due %-60s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    if (!ok) std::printf("  got: [%s]\n", got.c_str());
    failures |= !ok;
}

std::string f(double v) { return std::to_string(v); }

constexpr double kGrace = 15.0;   // Runtime::kParkAfterBusy
const std::vector<std::pair<double, int>> none;
}  // namespace

int main() {
    // Nothing idle: the wait has nothing to wait for, and the loop leaves as it always did.
    check(park_due_after(none, 100.0, kGrace) == -1.0, "an empty candidate list waits for nothing",
          f(park_due_after(none, 100.0, kGrace)));

    // One conversation 5 s into the 15 s grace: the wake is for the 10 s left on it, no more.
    check(park_due_after({{95.0, 0}}, 100.0, kGrace) == 10.0, "one candidate waits for the rest of its grace",
          f(park_due_after({{95.0, 0}}, 100.0, kGrace)));

    // Two candidates, in the order idle_slots gives them (oldest idle first, so the one that ripens first): its
    // remaining grace sizes the wait, not the whole grace and not the other conversation's.
    check(park_due_after({{92.0, 0}, {97.0, 1}}, 100.0, kGrace) == 7.0, "the first to ripen sizes the wait",
          f(park_due_after({{92.0, 0}, {97.0, 1}}, 100.0, kGrace)));

    // The same two in the other order: the answer is the earliest ripening, whichever end of the list it came in on.
    check(park_due_after({{97.0, 1}, {92.0, 0}}, 100.0, kGrace) == 7.0, "the wait ignores the candidate order",
          f(park_due_after({{97.0, 1}, {92.0, 0}}, 100.0, kGrace)));

    // Ripe and still standing there - the ladder saw it and did not take it (both tiers refused it, or its KV is no
    // more than its base). Staying open would re-ask the same refusal forever.
    check(park_due_after({{80.0, 0}}, 100.0, kGrace) == 0.0, "a ripe untaken candidate ends the wait",
          f(park_due_after({{80.0, 0}}, 100.0, kGrace)));

    // The grace boundary, matching idle_slots' `now - since >= kParkAfterBusy`: exactly at the grace is ripe.
    check(park_due_after({{85.0, 0}}, 100.0, kGrace) == 0.0, "a candidate at exactly the grace is ripe",
          f(park_due_after({{85.0, 0}}, 100.0, kGrace)));

    // One ripe and one still running out: the ripe one decides, so the wait ends rather than waking for the other.
    check(park_due_after({{80.0, 0}, {97.0, 1}}, 100.0, kGrace) == 0.0, "one ripe candidate outranks one pending",
          f(park_due_after({{80.0, 0}, {97.0, 1}}, 100.0, kGrace)));

    // The wait itself: nothing waiting and nothing untaken both close it; anything positive opens it for that long,
    // plus the wake's latency, and a ripening under 50 ms still opens it rather than rounding shut.
    check(park_wait_ms_for(-1.0) == 0, "nothing to wait for asks for no wait", f(park_wait_ms_for(-1.0)));
    check(park_wait_ms_for(0.0) == 0, "a ripe untaken candidate asks for no wait", f(park_wait_ms_for(0.0)));
    check(park_wait_ms_for(10.0) == 10050, "ten seconds of grace left wakes at the ripening", f(park_wait_ms_for(10.0)));
    check(park_wait_ms_for(0.004) == 54, "a ripening under the guard still opens the wait", f(park_wait_ms_for(0.004)));
    check(park_wait_ms_for(0.0001) > 0 && park_wait_ms_for(-0.0001) == 0, "any positive due keeps the wait open");

    // The disk tier's save: one write per pause, after the wait, however many turns came before it.
    {
        using basalt::program::serve::QuietSave;
        QuietSave s;
        int writes = 0;
        double wrote_at = 0.0, last_turn = 0.0;
        s.quiet(0.0);
        check(s.due(1000.0) < 0.0, "no request yet: nothing to save", f(s.due(1000.0)));
        for (double t = 1000.0; t < 3000.0; t += 1.0) {   // four turns a minute apart, each 20 s long, then quiet
            const bool starts = t < 1240.0 && (int) (t - 1000.0) % 60 == 0;
            const bool runs = t < 1240.0 && (int) (t - 1000.0) % 60 < 20;
            if (starts) s.request();
            if (runs) { last_turn = t + 1.0; continue; }
            s.quiet(t);
            if (s.due(t) == 0.0) { ++writes; wrote_at = t; s.saved(); }
        }
        check(writes == 1, "several turns inside the wait give one save", f(writes));
        check(wrote_at == last_turn + QuietSave::kWait, "and it comes the whole wait after the last turn's end", f(wrote_at - last_turn));
        s.request();
        s.quiet(4000.0);
        s.quiet(4200.0);   // a status line is no request
        check(s.due(4250.0) == QuietSave::kWait - 250.0, "a line that is no request does not start the wait again", f(s.due(4250.0)));
        s.request();
        check(s.due(9999.0) < 0.0, "no save while a request runs", f(s.due(9999.0)));
        s.quiet(10000.0);
        s.refused(10300.0);   // no RAM or no room on the disk just then
        check(s.due(10300.0) == 2 * QuietSave::kWait, "a refused save stays due, after a pause", f(s.due(10300.0)));
        s.refused(10900.0);
        check(s.due(10900.0) == 4 * QuietSave::kWait, "and the pauses grow", f(s.due(10900.0)));
        s.stopped(11000.0);
        check(s.due(11000.0) == 4 * QuietSave::kWait, "one that a line ended waits no longer than before", f(s.due(11000.0)));
        for (int i = 0; i < 40; ++i) s.refused(20000.0);
        check(s.due(20000.0) == QuietSave::kMost, "an hour at most", f(s.due(20000.0)));
        s.saved();
        check(s.due(99999.0) < 0.0, "a save ends it", f(s.due(99999.0)));
        s.request();
        s.quiet(100000.0);
        check(s.due(100000.0) == QuietSave::kWait, "a request starts over", f(s.due(100000.0)));
    }

    std::printf("%s\n", failures ? "FAILED" : "ok");
    return failures;
}
