// tests/oldgpu/block_span_test.cpp - which positions a block drafter's context holds after reads, dropped rows, another text,
// gaps, a full ring and a state taken back (host only).
#include "oldgpu/block_span.hpp"

#include <cstdio>
#include <limits>

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) ++failures, std::printf("FAILED: %s\n", what);
}

}  // namespace

int main() {
    constexpr int kBlock = 16;
    constexpr int64_t kCells = 2304;
    const auto fresh = [] {
        basalt::oldgpu::BlockSpan s;
        s.open(kBlock, kCells);
        return s;
    };
    auto s = fresh();
    check(!s.drafts_at(0), "no draft without a row");
    s.follow(0, 100);
    check(s.from() == 0 && s.at() == 100 && s.drafts_at(100), "a read's rows");
    s.follow(100, 8);
    check(s.drafts_at(108) && s.drafts_at(101) && !s.drafts_at(109), "a window of which some rows were dropped, and a position not reached");
    s.follow(101, 1);
    check(s.from() == 0 && s.at() == 102, "the row after the kept one is written over a dropped one");
    s.follow(200, 4);
    check(s.from() == 200 && s.at() == 204 && !s.drafts_at(200), "rows after a gap start the context again");
    s = fresh();
    s.follow(0, 100);
    check(!s.drafts_at(100 - kBlock) && s.drafts_at(101 - kBlock), "a block writes over fewer rows than it has");

    s = fresh();
    s.follow(0, 2048);
    s.follow(2048, 2048);
    check(s.saved_from(4096) == 4096 + kBlock - kCells, "a ring forgets the oldest rows, and those under a draft's block");
    s.forget(1000);
    check(s.from() == s.at() && !s.drafts_at(1000), "a text that differs before the ring's oldest row leaves nothing");
    s = fresh();
    s.follow(0, 2048);
    s.forget(1500);
    check(s.from() == 0 && s.at() == 1500 && s.drafts_at(1500), "a text that differs later keeps the rows before");

    s.restored(5000, 3000);
    check(s.brought() && s.drafts_at(5000) && s.saved_from(5000) == 3000, "a state brings its context");
    s.follow(5000, 1);
    check(!s.brought() && s.from() == 3000, "and rows join it");
    s.restored(5000, std::numeric_limits<int64_t>::max());
    check(!s.drafts_at(5000), "a state without one");
    s.follow(5000, 1);
    check(s.drafts_at(5001) && s.from() == 5000, "the first row after it is a context again");
    check(s.saved_from(5002) == std::numeric_limits<int64_t>::max(), "a state whose last rows the drafter did not see has no context");
    std::printf("oldgpu block span: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
