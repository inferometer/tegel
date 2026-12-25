// src/oldgpu/fit.hpp - the sizes with which a model still fits its card. Host arithmetic.
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::oldgpu {

/// Of `room` bytes of RAM, those to lock for experts of which `off` bytes are on no card: copies of the ones a card has take only
/// what is left beside `pages` bytes for what the model reads through the page cache.
inline uint64_t to_lock(uint64_t room, uint64_t off, uint64_t pages) {
    return std::min(room, std::max(off, room > pages ? room - pages : 0));
}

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

}  // namespace basalt::oldgpu
