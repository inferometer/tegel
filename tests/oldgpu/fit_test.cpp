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

/// A card alone, in MiB: what its start printed, buffers between two chunks on a line.
struct Alone {
    int chunk;                  ///< the longest
    double needs, at;           ///< for the longest chunk that borrows, at that context
    double room;                ///< free
    double extra;               ///< borrowing needs so much more than buffers of its own
    double base, row;           ///< a chunk's buffers
    double kv_token, place;     ///< a token's K/V, an expert
    bool grows;                 ///< the K/V does: the start has its first step only
};
// RTX 2070 SUPER, NemoChonk fp16
constexpr Alone kNemo{8192, 7639, 61440, 7536, 180, 262, 0.1416, 9248.0 / (1 << 20), 3.19, true};

double needs(const Alone& a, double context, int rows, bool borrows) {
    return a.needs - (borrows ? 0 : a.extra) - (a.at - context) * a.kv_token - (a.chunk - rows) * a.row;
}
/// Experts at the start.
double experts(const Alone& a, double context, const BorrowFit& f, double room) {
    return (room - needs(a, context, f.rows, f.borrows) + (a.grows ? context * a.kv_token : 0) + (f.borrows ? a.base + a.row * f.rows : 0)) / a.place;
}
BorrowFit now(const Alone& a, double context, double room) {
    return borrow_to_fit(a.chunk, kPiece, {0}, [&](int rows, int, bool borrows) { return needs(a, context, rows, borrows) <= room; });
}
/// The rule before: the longest chunk that fits with buffers of its own, by halves or by pieces, and it borrows if there is room for that, too.
BorrowFit with_own(const Alone& a, double context, double room, bool halves) {
    const auto own = [&](int rows) { return needs(a, context, rows, false) <= room; };
    BorrowFit f;
    f.rows = halves ? halve_to_fit(a.chunk, kPiece, own) : chunk_to_fit(a.chunk, kPiece, {0}, [&](int rows, int) { return own(rows); }).rows;
    f.borrows = f.rows > kPiece && needs(a, context, f.rows, true) <= room;
    return f;
}
/// Over the contexts and a card's room 300 MiB around its own: no step of 1,024 tokens costs more experts than its K/V.
void walk(const char* who, const Alone& a, int to, bool halves) {
    double worst = 0, was = 0;
    bool near = true, starts = true, steady = true;
    for (double room = a.room - 300; room <= a.room + 300; room += 7) {
        BorrowFit last{{a.chunk, 0}, true};
        for (int c = 32768; c <= 262144; c += 1024) {
            const BorrowFit f = now(a, c, room), b = with_own(a, c, room, halves);
            starts &= (f.rows == 0) == (b.rows == 0);
            steady &= f.borrows == last.borrows ? f.rows <= last.rows : last.borrows;
            last = f;
            near &= 5 * f.rows >= 4 * b.rows && (f.borrows ? 2 * f.rows >= a.chunk : f.rows >= b.rows);
            if (c >= to) continue;
            worst = std::max(worst, experts(a, c, f, room) - experts(a, c + 1024, now(a, c + 1024, room), room));
            was = std::max(was, experts(a, c, b, room) - experts(a, c + 1024, with_own(a, c + 1024, room, halves), room));
        }
    }
    const double step = 1024 * a.kv_token / a.place + 1;
    const std::string name = std::string(who) + ", 32,768 to " + std::to_string(to) + ": ";
    expect(worst <= step, name + "1,024 tokens of context more cost " + std::to_string(static_cast<int>(worst)) + " experts at most");
    expect(was > 20 * step, name + "the rule before fails that, " + std::to_string(static_cast<int>(was)) + " experts at one length");
    expect(near, name + "no chunk has under four fifths of the rows it had, nor fewer without borrowing");
    expect(steady, name + "as the context grows a chunk only gets shorter, and it stops borrowing once");
    expect(starts, name + "every context that started still does, and no other");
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
    walk("NemoChonk on an RTX 2070 SUPER", kNemo, 65536, true);
    const BorrowFit at = now(kNemo, 61440, kNemo.room), old = with_own(kNemo, 61440, kNemo.room, true);
    expect(at.rows == 7168 && at.borrows && old.rows == 8192 && !old.borrows, "its start at 61,440 tokens: 7,168 rows that borrow, not 8,192 of its own");
    return std::printf(failures ? "%d FAILED\n" : "all passed\n", failures), failures > 0;
}
