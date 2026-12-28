// include/basalt/core/pages_ahead.hpp - threads that back fresh memory with pages ahead of the driver's lock.
//
// cudaHostRegister takes a page fault for every page of fresh memory, on one thread, and that is most of its time; it does not
// get faster with a second thread that registers. Pages that are there already are locked several times as fast.
#pragma once

#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::core {

/// Backs `ranges` (whole pages) in their order while the caller locks them in the same order. Neither waits for the other: a
/// lock that comes first takes its own faults. The bytes stay as they are. Ends with its scope, done or not.
class PagesAhead {
public:
    using Range = std::pair<void*, uint64_t>;
    explicit PagesAhead(const std::vector<Range>& ranges) {
        constexpr uint64_t kPiece = uint64_t{16} << 20;
        for (const auto& [p, bytes] : ranges)
            for (uint64_t at = 0; at < bytes; at += kPiece) pieces_.emplace_back(static_cast<uint8_t*>(p) + at, std::min(kPiece, bytes - at));
        for (unsigned t = std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u); t > 0; --t)
            crew_.emplace_back([this](const std::stop_token& stop) {
                for (size_t i; !stop.stop_requested() && (i = next_++) < pieces_.size();)
                    if (!platform::fault_in(pieces_[i].first, pieces_[i].second)) return;
            });
    }
    PagesAhead(const PagesAhead&) = delete;
    PagesAhead& operator=(const PagesAhead&) = delete;

private:
    std::vector<Range> pieces_;
    std::atomic<size_t> next_{0};
    std::vector<std::jthread> crew_;   // last: it ends before what it reads
};

}  // namespace basalt::core
