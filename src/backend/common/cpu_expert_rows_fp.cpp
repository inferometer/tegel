// src/backend/common/cpu_expert_rows_fp.cpp - AVX2 rows of NVFP4.
#if defined(__x86_64__) || defined(_M_X64)
#include "backend/common/cpu_expert_rows.hpp"

namespace basalt::backend::common {
namespace {

constexpr NibbleFloats kE2m1Doubled({0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12});

/// Half the value of every unsigned E4M3 code; the NaN code is 0.
struct HalfUe4m3 {
    float v[128];
    constexpr HalfUe4m3() : v{} {
        for (int c = 0; c < 127; ++c) {
            const int e = c >> 3, m = c & 7;
            v[c] = static_cast<float>(e == 0 ? m : (8 + m) << (e - 1)) / 1024.0f;
        }
    }
};
constexpr HalfUe4m3 kHalfUe4m3;

struct NVFP4Dec {
    static constexpr int kElems = 64, kBytes = 36;
    struct Block {
        Block(const NoTables&, const uint8_t*) {}
    };
    static inline void group(const NoTables&, const Block&, const uint8_t* blk, int i, Group& g) {
        // Two sub-blocks of eight bytes: elements 0..7 in the low nibbles, 8..15 in the high ones.
        const __m256i order = _mm256_setr_epi8(0, 1, 2, 3, 0, 1, 2, 3, 8, 9, 10, 11, 8, 9, 10, 11,
                                               4, 5, 6, 7, 4, 5, 6, 7, 12, 13, 14, 15, 12, 13, 14, 15);
        const __m256i b = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(load16(blk + 4 + 16 * i)), order);
        const __m256i codes = _mm256_blend_epi32(b, _mm256_srli_epi16(b, 4), 0xAA);
        nibble_floats(_mm256_and_si256(codes, _mm256_set1_epi8(0x0F)), kE2m1Doubled, g);
        scale_halves(_mm256_broadcast_ss(&kHalfUe4m3.v[blk[2 * i] & 127]),
                     _mm256_broadcast_ss(&kHalfUe4m3.v[blk[2 * i + 1] & 127]), g);
    }
};

}  // namespace

bool cpu_expert_rows_fp(QuantFormat fmt, const RowJob& job) {
    switch (fmt) {
        case QuantFormat::NVFP4: return rows_impl<NVFP4Dec>(NoTables{}, job);
        default: return false;
    }
}

}  // namespace basalt::backend::common
#endif
