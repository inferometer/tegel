// src/oldgpu/fit.hpp - the sizes with which a model still fits its card. Host arithmetic.
#pragma once

#include <cstdint>
#include <initializer_list>

namespace basalt::oldgpu {

/// `n` or the first of its halves down to `least` for which `fits(n)`; 0: none.
template <class Fits>
int halve_to_fit(int n, int least, Fits&& fits) {
    for (;; n /= 2) {
        if (fits(n)) return n;
        if (n / 2 < least) return 0;
    }
}

/// The largest multiple of `unit` up to `most` for which `fits(n)`, 0: none. A size that fits does so for every smaller one.
template <class Fits>
int64_t largest_to_fit(int64_t unit, int64_t most, Fits&& fits) {
    int64_t yes = 0, no = most / unit + 1;
    while (no - yes > 1) {
        const int64_t mid = (yes + no) / 2;
        (fits(mid * unit) ? yes : no) = mid;
    }
    return yes * unit;
}

/// The longest shorter context to name when the asked one rules a faster mode out: a multiple of `unit` for which `fits(n)`.
/// 0: the asked one fits, or less than half of it would, which is no replacement for it.
template <class Fits>
int64_t shorter_context(int64_t unit, int64_t asked, Fits&& fits) {
    if (fits(asked)) return 0;
    const int64_t n = largest_to_fit(unit, asked, fits);
    return n < asked - n ? 0 : n;
}

/// A prompt chunk's rows and the parts of the experts' upload ring beside it.
struct ChunkFit {
    int rows = 0, parts = 0;   ///< rows 0: none fits
};

/// The longest chunk of `rows`, or fewer by whole `piece`s, for which `fits(rows, parts)` with one of `rings`, and the first of
/// them that it fits with: every chunk uploads its experts again, so a longer one is worth more than parts of the ring. The
/// shortest chunk lends nothing, so the card owns every part beside it and it may need more than a longer one.
template <class Fits>
ChunkFit chunk_to_fit(int rows, int piece, std::initializer_list<int> rings, Fits&& fits) {
    for (int n = rows;; n = (n - 1) / piece * piece) {
        for (const int parts : rings)
            if (fits(n, parts)) return {n, parts};
        if (n <= piece) return {};
    }
}

/// chunk_to_fit(), and whether the chunk's buffers lie in memory the experts lend it.
struct BorrowFit : ChunkFit {
    bool borrows = false;
};

/// The longest chunk that borrows, `fits(rows, parts, borrows)`: buffers of the chunk's own hold their room from the start and
/// for good, at the price of hundreds of experts. They need a little less of it at the full context, so a longer chunk can have
/// them where only a shorter one can borrow. Every chunk uploads the experts off the card again, so short ones cost a long
/// prompt more than the experts bring: one that borrows has at least half of `rows`, else the longest with its own is taken.
/// NemoChonk alone on an RTX 2070 SUPER, 7,168 rows that borrow against 8,192: 12,000 tokens read 2 % slower, 16,384 in three
/// chunks for two 21 %, the next tokens written 5 to 11 % faster. 3,072 against 4,096: 24 to 45 % slower, 1 to 6 % faster.
/// So "half" rests on one card and two contexts; a model with --prefill lets its user choose.
template <class Fits>
BorrowFit borrow_to_fit(int rows, int piece, std::initializer_list<int> rings, Fits&& fits) {
    const ChunkFit lent = chunk_to_fit(rows, piece, rings, [&](int n, int parts) { return n > piece && fits(n, parts, true); });
    if (lent.rows > 0 && 2 * lent.rows >= rows) return {lent, true};
    return {chunk_to_fit(rows, piece, rings, [&](int n, int parts) { return fits(n, parts, false); }), false};
}

}  // namespace basalt::oldgpu
