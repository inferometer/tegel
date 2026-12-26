// src/oldgpu/prompt_host_avx512.hpp - what the AVX-512 files of prompt_host share. They hold no containers: the linker may keep
// such a file's copy of an inline function for code that every CPU runs.
#pragma once

#include <immintrin.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace basalt::oldgpu::prompt_host {
namespace {

constexpr int kLanes = 16;      // weight rows a pass
constexpr int kFours = 8;       // four values of each weight row: the vectors of a step
constexpr int kMostRows = 32;   // rows of the feed a pass over the weights

inline __m128i load128(const uint8_t* p) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)); }

/// Codes 4 j to 4 j + 3 of a row's step, in every lane.
inline __m512i four_codes(const uint8_t* codes, int j) {
    int v;
    std::memcpy(&v, codes + 4 * j, 4);
    return _mm512_set1_epi32(v);
}

/// The 16 bytes `at` bytes into each weight row: a[j] has bytes 4 j to 4 j + 3 of row r in lane r.
inline void load_fours(const uint8_t* const* wr, int64_t at, __m512i (&a)[4]) {
    __m512i t[4];
    for (int r = 0; r < 4; ++r) {
        a[r] = _mm512_inserti32x4(_mm512_castsi128_si512(load128(wr[r] + at)), load128(wr[r + 4] + at), 1);
        a[r] = _mm512_inserti32x4(_mm512_inserti32x4(a[r], load128(wr[r + 8] + at), 2), load128(wr[r + 12] + at), 3);
    }
    t[0] = _mm512_unpacklo_epi32(a[0], a[1]), t[1] = _mm512_unpackhi_epi32(a[0], a[1]);
    t[2] = _mm512_unpacklo_epi32(a[2], a[3]), t[3] = _mm512_unpackhi_epi32(a[2], a[3]);
    a[0] = _mm512_unpacklo_epi64(t[0], t[2]), a[1] = _mm512_unpackhi_epi64(t[0], t[2]);
    a[2] = _mm512_unpacklo_epi64(t[1], t[3]), a[3] = _mm512_unpackhi_epi64(t[1], t[3]);
}

/// Asks for the next pass' share of a matrix while this one works on block `b`: sixteen rows at once are more streams, and
/// shorter ones, than a processor follows by itself. Past the matrix' end it asks in vain.
inline void fetch_next(const uint8_t* const* wr, int64_t row_bytes, int64_t b, int64_t block) {
    const char* next = reinterpret_cast<const char*>(wr[0]) + kLanes * (row_bytes + b * block);
    for (int64_t at = 0; at < kLanes * block; at += 64) _mm_prefetch(next + at, _MM_HINT_T0);
}

/// pass(wr, at, some, sums) for every sixteen weight rows `wr` and up to kMostRows rows of the feed from `at` on, then the
/// sums to `out`. The last weight rows repeat where the matrix ends.
template <typename Pass>
inline void each_pass(const uint8_t* w, int64_t w_rows, int64_t row_bytes, int n, float* const* out, Pass pass) {
    for (int at = 0; at < n; at += kMostRows) {
        const int some = std::min(n - at, kMostRows);
        for (int64_t first = 0; first < w_rows; first += kLanes) {
            const uint8_t* wr[kLanes];
            for (int r = 0; r < kLanes; ++r) wr[r] = w + std::min<int64_t>(first + r, w_rows - 1) * row_bytes;
            __m512 sums[kMostRows];
            for (int i = 0; i < some; ++i) sums[i] = _mm512_setzero_ps();
            pass(wr, at, some, sums);
            const __mmask16 lanes = static_cast<__mmask16>((1u << std::min<int64_t>(kLanes, w_rows - first)) - 1);
            for (int i = 0; i < some; ++i) _mm512_mask_storeu_ps(out[at + i] + first, lanes, sums[i]);
        }
    }
}

/// The halves in the low (`at` 0) or high (16) parts of the lanes.
inline __m512 halves_ps(__m512i v, unsigned at) { return _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32(v, at))); }

}  // namespace
}  // namespace basalt::oldgpu::prompt_host
