// src/oldgpu/q8_fp4.cuh - q8_block.cuh's reader of NVFP4: blocks of 64 values, a scale (unsigned E4M3) each 16, then their
// E2M1 codes, values 0 to 7 in the low nibbles of eight bytes and 8 to 15 in the high ones.
#pragma once

#include "oldgpu/q8_block.cuh"

namespace basalt::oldgpu::row {

/// Twice the values of the eight E2M1 codes in q's nibbles: x the four low nibbles', y the high ones'.
ROW_FN uint2 e2m1_twice(uint32_t q) {
    const uint32_t pick = 0x32103210u | ((q & 0x88888888u) >> 1);
    uint32_t tmp[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t plus = __byte_perm(0x03020100u, 0x0C080604u, q >> (16 * i)), minus = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, q >> (16 * i));
        tmp[i] = __byte_perm(plus, minus, pick >> (16 * i));
    }
    return make_uint2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

/// A group of 32 values is half a block: two scales, m 2^(e - 10) with m the mantissa's four bits and e at least 1. The unit
/// is the smaller power of two over 2 (the codes come as twice their values), a factor its mantissa times what its power is
/// larger by. Where the powers lie further apart than kQ8Fp4Apart, the unit is the larger one over 2^kQ8Fp4Apart and the
/// smaller scale's factor loses the bits below it: under 2^-15 of the group. The widest pair counted in a published
/// file is 2^8 (docs/oldgpu/TECHNIQUES.md, 40).
inline constexpr int kQ8Fp4Apart = 12;   ///< 15 * 2^12 * (16 values * 12 * 127) stays a 32-bit sum
template <>
struct Q8Span<QuantFormat::NVFP4> {
    static constexpr bool kHalves = true, kTable = false;
    static constexpr int kBytes = 144;
    /// The power of the unit, and the two factors.
    ROW_FN static int scales(const uint8_t* b, int g, int (&f)[2]) {
        const uint32_t s = u16(b + 36 * (g >> 1) + 2 * (g & 1));
        int e[2], m[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int bits = static_cast<int>((s >> (8 * h)) & 127u);
            e[h] = max(bits >> 3, 1), m[h] = (bits & 7) | (bits >= 8 ? 8 : 0);
        }
        const int least = max(min(e[0], e[1]), max(e[0], e[1]) - kQ8Fp4Apart);
#pragma unroll
        for (int h = 0; h < 2; ++h) f[h] = e[h] >= least ? m[h] << (e[h] - least) : m[h] >> (least - e[h]);
        return least;
    }
    ROW_FN static float unit(const uint8_t* b, int g) {
        int f[2];
        return __uint_as_float(static_cast<uint32_t>(scales(b, g, f) + 116) << 23);   // 2^(e - 11)
    }
    ROW_FN static void factors(const uint8_t* b, int g, int (&f)[2]) { scales(b, g, f); }
    ROW_FN static void group(const uint8_t* b, const uint16_t*, int g, uint32_t (&w)[8], int (&f)[2]) {
        const uint8_t* q = b + 36 * (g >> 1) + 4 + 16 * (g & 1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint2 v = e2m1_twice(u32_2(q + 4 * j));
            w[4 * (j >> 1) + (j & 1)] = v.x, w[4 * (j >> 1) + 2 + (j & 1)] = v.y;
        }
        factors(b, g, f);
    }
    ROW_FN static void pair(const uint8_t* b, const uint16_t*, int g, int l, uint32_t (&w)[2], int (&f)[2]) {
        const uint8_t* q = b + 36 * (g >> 1) + 4 + 16 * (g & 1) + 4 * (l & 1);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint2 v = e2m1_twice(u32_2(q + 8 * h));
            w[h] = l < 2 ? v.x : v.y;
        }
        factors(b, g, f);
    }
};

}  // namespace basalt::oldgpu::row
