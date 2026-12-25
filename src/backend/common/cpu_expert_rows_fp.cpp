// src/backend/common/cpu_expert_rows_fp.cpp - AVX2 rows of NVFP4 and MXFP8.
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
        // Two sub-blocks of eight bytes: elements 0..7 in the low nibbles, 8..15 in the high ones.  Bytes in this order
        // unpack to floats in element order.
        const __m256i order = _mm256_setr_epi8(0, 1, 2, 3, 0, 1, 2, 3, 8, 9, 10, 11, 8, 9, 10, 11,
                                               4, 5, 6, 7, 4, 5, 6, 7, 12, 13, 14, 15, 12, 13, 14, 15);
        const __m256i b = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(load16(blk + 4 + 16 * i)), order);
        const __m256i codes = _mm256_blend_epi32(b, _mm256_srli_epi16(b, 4), 0xAA);
        unpack_floats(_mm256_and_si256(codes, _mm256_set1_epi8(0x0F)), kE2m1Doubled, g);
        const __m256 first = _mm256_broadcast_ss(&kHalfUe4m3.v[blk[2 * i] & 127]);
        const __m256 second = _mm256_broadcast_ss(&kHalfUe4m3.v[blk[2 * i + 1] & 127]);
        four([&](int l) { g.v[l] = _mm256_mul_ps(l < 2 ? first : second, g.v[l]); });
    }
};

/// The upper two bytes of E4M3 values as floats.  A normal value moves its fields: the byte b3 comes from the high nibble
/// and b2 from the low one.  Eight subnormal values have tables.
struct E4m3Bytes {
    alignas(16) uint8_t normal3[16], small2[16], small3[16];
    constexpr E4m3Bytes() : normal3{}, small2{}, small3{} {
        for (int i = 0; i < 16; ++i) {
            normal3[i] = static_cast<uint8_t>((i & 8) << 4 | (60 + (i & 7)));
            const uint32_t u = std::bit_cast<uint32_t>(static_cast<float>(i & 7) / 512.0f);
            small2[i] = static_cast<uint8_t>(u >> 16);
            small3[i] = static_cast<uint8_t>(u >> 24);
        }
    }
};
constexpr E4m3Bytes kE4m3;

inline float ue8m0(uint8_t x) {
    return std::bit_cast<float>(x == 255 ? 0u : x == 0 ? 0x00400000u : static_cast<uint32_t>(x) << 23);
}

struct MXFP8Dec {
    static constexpr int kElems = 128, kBytes = 132;
    static constexpr bool kUnpacked = true;
    struct Block {
        Block(const NoTables&, const uint8_t*) {}
    };
    static inline void group(const NoTables&, const Block&, const uint8_t* blk, int i, Group& g) {
        const __m256i b = load32(blk + 4 + 32 * i), low = _mm256_set1_epi8(0x0F), mag = _mm256_set1_epi8(0x7F);
        const __m256i m = _mm256_and_si256(b, mag), sign = _mm256_andnot_si256(mag, b);
        __m256i b3 = _mm256_shuffle_epi8(byte_table(kE4m3.normal3), _mm256_and_si256(_mm256_srli_epi16(b, 4), low));
        __m256i b2 = _mm256_slli_epi16(_mm256_and_si256(b, low), 4);
        const __m256i small = _mm256_cmpgt_epi8(_mm256_set1_epi8(8), m);
        b3 = _mm256_blendv_epi8(b3, _mm256_or_si256(_mm256_shuffle_epi8(byte_table(kE4m3.small3), m), sign), small);
        b2 = _mm256_blendv_epi8(b2, _mm256_shuffle_epi8(byte_table(kE4m3.small2), m), small);
        const __m256i nan = _mm256_cmpeq_epi8(m, mag);
        upper_bytes_floats(_mm256_andnot_si256(nan, b2), _mm256_andnot_si256(nan, b3), g);
        scale_group(_mm256_set1_ps(ue8m0(blk[i])), g);
    }
};

}  // namespace

bool cpu_expert_rows_fp(QuantFormat fmt, const RowJob& job) {
    switch (fmt) {
        case QuantFormat::NVFP4: return rows_impl<NVFP4Dec>(NoTables{}, job);
        case QuantFormat::MXFP8: return rows_impl<MXFP8Dec>(NoTables{}, job);
        default: return false;
    }
}

}  // namespace basalt::backend::common
#endif
