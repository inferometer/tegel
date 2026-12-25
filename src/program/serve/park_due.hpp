// src/program/serve/park_due.hpp - how long the idle wait stays open for the next conversation to ripen for parking.
// The idle loop (commands.cpp) and the candidate list (session_park.cpp) meet in these two functions, so the decision
// about the wait's length is one place that a CPU test can call: the runtime's ladder needs a loaded model to reach.
#pragma once

#include <algorithm>
#include <utility>
#include <vector>

namespace basalt::program::serve {

/// Seconds until the earliest entry of `idle` (idle-since seconds on the busy clock, as `idle_slots` returns them,
/// oldest first) has been idle for `grace` seconds; <0 when the list is empty, so nothing is waiting to ripen; and 0
/// when one is ripe already - the park ladder saw that candidate and did not take it (both tiers refused it, or its
/// KV is no more than its base), which is no reason to keep the idle wait open.
inline double park_due_after(const std::vector<std::pair<double, int>>& idle, double now, double grace) {
    double due = -1.0;
    for (const auto& candidate : idle) {
        const double left = grace - (now - candidate.first);
        if (left <= 0.0) return 0.0;                    // ripe and still standing there: the wait ends here
        if (due < 0.0 || left < due) due = left;        // the earliest to ripen, not the first in the list
    }
    return due;
}

/// The pipe wait that covers a candidate ripening `due` seconds from now. 0 for a `due` that gives the loop no reason
/// to stay open - nothing waiting, or something ripe the ladder will not take. The 50 ms guard is the wake's own
/// latency, so the loop wakes at the ripening rather than a whole timeout after it.
inline int park_wait_ms_for(double due) { return due <= 0.0 ? 0 : (int) (due * 1000.0) + 50; }

/// When the disk tier saves what a crash would lose: once per pause of the user, not once per turn, since every save writes
/// the turn's checkpoint and the unfinished block again. One that was refused is tried again after twice as long, an hour at
/// most. Times are seconds on any one clock.
class QuietSave {
public:
    static constexpr double kWait = 300.0;   // longer than a user usually takes to read an answer and write the next turn
    static constexpr double kMost = 3600.0;
    /// A request came: the pause after it counts from the next quiet().
    void request() { pending_ = true, since_ = -1.0, wait_ = kWait; }
    /// The server has nothing to do.
    void quiet(double now) { if (since_ < 0.0) since_ = now; }
    /// Seconds until the save; 0: now, <0: nothing to save.
    double due(double now) const {
        if (!pending_ || since_ < 0.0) return -1.0;
        return now - since_ >= wait_ ? 0.0 : wait_ - (now - since_);
    }
    void saved() { pending_ = false; }
    void refused(double now) { since_ = now, wait_ = std::min(2.0 * wait_, kMost); }
    /// A line ended it: after another pause.
    void stopped(double now) { since_ = now; }

private:
    bool pending_ = false;
    double since_ = -1.0, wait_ = kWait;
};

}  // namespace basalt::program::serve
