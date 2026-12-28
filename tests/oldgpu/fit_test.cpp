// tests/oldgpu/fit_test.cpp - the prompt chunk and the experts' upload ring that a start takes beside a K/V, for every size of a
// card's room: the longest chunk that fits with any ring, and the longest ring beside it.
#include "oldgpu/fit.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>

using namespace basalt::oldgpu;
namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) ++failures;
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

// MiB, as a main card with a helper counts them: a part of the ring holds 16 experts of 4.9 MiB
constexpr int kPiece = 512, kChunk = 4096, kOwnParts = 3, kPart = 78;
constexpr int64_t kKv = 4368, kFixed = 1400;

int64_t rows_need(int rows) { return rows / 8; }
int64_t needs(int64_t kv, int rows, int parts) {
    const bool lends = rows > kPiece;
    return kv + kFixed + rows_need(std::min(rows, kPiece)) + (lends ? kOwnParts : parts) * kPart + (lends ? rows_need(rows) + (parts - kOwnParts) * kPart : 0);
}
ChunkFit plan(int64_t room, int rows = kChunk) {
    return chunk_to_fit(rows, kPiece, {16, 8, 4}, [&](int n, int parts) { return needs(kKv, n, parts) <= room; });
}

}  // namespace

int main() {
    // the longest chunk beside the longest ring
    const auto before = [](int64_t room) {
        int n = kChunk;
        while (n > kPiece && needs(kKv, n, 16) > room) n = (n - 1) / kPiece * kPiece;
        return needs(kKv, n, 16) <= room ? n : 0;
    };
    bool same = true, best = true, fits = true, monotone = true;
    int last = 0;
    for (int64_t room = kKv; room < kKv + 5000; ++room) {
        const ChunkFit f = plan(room);
        const int n = before(room);
        same &= f.rows >= n && (n < kChunk || (f.rows == kChunk && f.parts == 16));
        for (const int parts : {16, 8, 4})   // no longer chunk has room, and no longer ring beside this one
            for (int r = std::max(f.rows, kPiece); r <= kChunk; r += kPiece)
                best &= r == f.rows ? parts <= f.parts || needs(kKv, r, parts) > room : needs(kKv, r, parts) > room;
        fits &= f.rows == 0 ? needs(kKv, kPiece, 4) > room : needs(kKv, f.rows, f.parts) <= room;
        monotone &= f.rows >= last, last = f.rows;
    }
    expect(same, "a full chunk keeps the longest ring where both fit, and no chunk is shorter for a longer ring");
    expect(best, "no longer chunk and no longer ring beside it would have fitted");
    expect(fits, "a plan fits its room, and none is refused that the shortest chunk and ring fit");
    expect(monotone, "more room never shortens the chunk");
    // the RTX 3070 with a helper at 131,072 tokens in FP16: the shortest chunk with the longest ring lacked 135 MiB
    const int64_t pair = needs(kKv, kPiece, 16) - 135;
    const ChunkFit f = plan(pair);
    expect(before(pair) == 0 && f.parts > 0 && f.rows > kPiece, "135 MiB too few for 512 rows and 16 parts: " + std::to_string(f.rows) + " rows and " + std::to_string(f.parts) + " parts");
    expect(plan(needs(kKv, kPiece, 4) - 1).rows == 0, "less than the shortest chunk and ring need is refused");
    expect(plan(needs(kKv, kChunk, 16), 300).rows == 300 && plan(0, 300).rows == 0, "a chunk below a piece is taken whole or not at all");
    // a shorter context that keeps the faster mode: named from half of the asked one on, never when the asked one fits
    const auto names = [](int64_t asked, int64_t room) { return shorter_context(1024, asked, [&](int64_t c) { return c <= room; }); };
    expect(names(262144, 157000) == 153 * 1024 && names(262144, 262143) == 255 * 1024, "the longest whole step that fits is named");
    expect(names(262144, 131072) == 131072 && names(262144, 131071) == 0, "from half of the asked context on, not below");
    expect(names(262144, 262144) == 0 && names(262144, 0) == 0, "nothing is named when the asked context fits or none does");
    expect(names(3000, 2999) == 2048 && names(1000, 999) == 0, "a context that is no multiple of the step");
    return std::printf(failures ? "%d FAILED\n" : "all passed\n", failures), failures > 0;
}
