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

}  // namespace basalt::oldgpu
