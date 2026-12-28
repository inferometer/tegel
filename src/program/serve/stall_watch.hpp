// src/program/serve/stall_watch.hpp - decides from a request's heartbeat whether the engine is stuck.
#pragma once

#include <chrono>
#include <cstdint>

namespace basalt::program::serve {

/// Looked at about once a second. True from look() when a busy engine has shown the same beat for `limit`. Time between two
/// looks that is far longer than that second does not count: the process did not run then (the PC slept, or somebody stopped
/// it), and on Windows the steady clock goes on in sleep.
class StallWatch {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr std::chrono::seconds kGap{10};

    StallWatch(std::chrono::seconds limit, uint64_t beats, Clock::time_point now) : limit_(limit), beats_(beats), looked_(now) {}

    bool look(bool busy, uint64_t beats, Clock::time_point now) {
        const Clock::duration gap = now - looked_;
        looked_ = now;
        moved_ = !busy || beats != beats_;
        if (moved_) {
            beats_ = beats;
            still_ = {};
        } else if (gap <= kGap) {
            still_ += gap;
        }
        return still_ >= limit_;
    }
    /// Whether the last look saw a new beat, or no request.
    bool moved() const { return moved_; }

private:
    std::chrono::seconds limit_;
    uint64_t beats_;
    Clock::time_point looked_;
    Clock::duration still_{};
    bool moved_ = true;
};

}  // namespace basalt::program::serve
