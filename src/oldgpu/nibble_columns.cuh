// src/oldgpu/nibble_columns.cuh - what the turns of matrices between rows and columns share (mxfp4_columns.cu, q4_columns.cu):
// 32 rows of 32 half-byte codes, 16 bytes a row with value j in the low half of byte j and value 16 + j in the high one, to 32
// columns of the same form and back, on a card and in host memory.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#if defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace basalt::oldgpu::nibble_columns {

constexpr uint32_t kLow = 0x0f0f0f0fu;

/// Byte j of w[i] to byte i of w[j].
__device__ __forceinline__ void transpose(uint32_t (&w)[4]) {
    const uint32_t a = __byte_perm(w[0], w[1], 0x5140), b = __byte_perm(w[0], w[1], 0x7362);
    const uint32_t c = __byte_perm(w[2], w[3], 0x5140), d = __byte_perm(w[2], w[3], 0x7362);
    w[0] = __byte_perm(a, c, 0x5410), w[1] = __byte_perm(a, c, 0x7632);
    w[2] = __byte_perm(b, d, 0x5410), w[3] = __byte_perm(b, d, 0x7632);
}

/// A thread's 8 rows of a block, 16 bytes of codes each, from and to its word of each of the 32 lanes: rows 0 to 3 are the
/// low halves of the word's bytes, rows 4 to 7 the high ones.
__device__ __forceinline__ void rows_of(const uint32_t (&lane)[32], uint32_t (&row)[8][4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t a[4] = {lane[4 * i], lane[4 * i + 1], lane[4 * i + 2], lane[4 * i + 3]};
        uint32_t b[4] = {lane[16 + 4 * i], lane[17 + 4 * i], lane[18 + 4 * i], lane[19 + 4 * i]};
        transpose(a), transpose(b);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            row[r][i] = (a[r] & kLow) | ((b[r] & kLow) << 4);
            row[4 + r][i] = ((a[r] >> 4) & kLow) | (b[r] & ~kLow);
        }
    }
}
__device__ __forceinline__ void lanes_of(const uint32_t (&row)[8][4], uint32_t (&lane)[32]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t a[4], b[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            a[r] = (row[r][i] & kLow) | ((row[4 + r][i] & kLow) << 4);
            b[r] = ((row[r][i] >> 4) & kLow) | (row[4 + r][i] & ~kLow);
        }
        transpose(a), transpose(b);
#pragma unroll
        for (int l = 0; l < 4; ++l) lane[4 * i + l] = a[l], lane[16 + 4 * i + l] = b[l];
    }
}

#if defined(__SSE2__)
/// Byte j of v[i] to byte i of v[j].
inline void transpose16(__m128i (&v)[16]) {
    for (int round = 0; round < 4; ++round) {
        __m128i t[16];
        for (int i = 0; i < 8; ++i) t[2 * i] = _mm_unpacklo_epi8(v[i], v[i + 8]), t[2 * i + 1] = _mm_unpackhi_epi8(v[i], v[i + 8]);
        for (int i = 0; i < 16; ++i) v[i] = t[i];
    }
}
#endif


/// A matrix [n_out][32 blocks values] by rows, each block `head` bytes of scale and then its 16 bytes of codes, to
/// expert_math::ByColumn's order in host memory, not in place.
inline void to_columns(size_t head, size_t n_out, size_t blocks, const uint8_t* rows, uint8_t* columns) {
    const size_t row_bytes = blocks * (16 + head);
    uint8_t* codes = columns + blocks * n_out * head;
    for (size_t b = 0; b < blocks; ++b)
        for (size_t r = 0; r < n_out; r += 32) {
            const uint8_t* in = rows + r * row_bytes + b * (16 + head);
            for (size_t i = 0; i < 32; ++i)
                for (size_t k = 0; k < head; ++k) columns[(b * n_out + r + i) * head + k] = in[i * row_bytes + k];
            const auto lane = [&](size_t l) { return codes + (l * blocks + b) * (n_out / 2) + r / 2; };
#if defined(__SSE2__)
            __m128i lo[16], hi[16];   // rows r to r + 15, and the 16 after them
            for (size_t i = 0; i < 16; ++i) {
                lo[i] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + i * row_bytes + head));
                hi[i] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + (16 + i) * row_bytes + head));
            }
            transpose16(lo), transpose16(hi);
            const __m128i low = _mm_set1_epi8(0x0f);
            for (size_t l = 0; l < 16; ++l) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(lane(l)), _mm_or_si128(_mm_and_si128(lo[l], low), _mm_slli_epi16(_mm_and_si128(hi[l], low), 4)));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(lane(16 + l)), _mm_or_si128(_mm_and_si128(_mm_srli_epi16(lo[l], 4), low), _mm_andnot_si128(low, hi[l])));
            }
#else
            for (size_t l = 0; l < 32; ++l)
                for (size_t j = 0; j < 16; ++j) {
                    const auto code = [&](size_t row) { return (in[row * row_bytes + head + l % 16] >> (l < 16 ? 0 : 4)) & 15; };
                    lane(l)[j] = static_cast<uint8_t>(code(j) | (code(16 + j) << 4));
                }
#endif
        }
}

}  // namespace basalt::oldgpu::nibble_columns
