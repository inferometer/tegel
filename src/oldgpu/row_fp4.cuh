// src/oldgpu/row_fp4.cuh - row_block.cuh's NVFP4: blocks of 64 values, a scale (unsigned E4M3) for each 16 and then their
// E2M1 codes, values 0 to 7 in the low nibbles of eight bytes and 8 to 15 in the high ones.
#pragma once

#include "oldgpu/row_block.cuh"

namespace basalt::oldgpu::row {

/// The bytes 64 + 2 v under a set top bit for the four E2M1 codes v in the low half of c; `other` is c with the sign bits
/// inverted.  Each table gives ones where the other gives the value.
ROW_FN uint32_t e2m1_bytes(uint32_t c, uint32_t other) { return permuted(0xC3C2C1C0u, 0xCCC8C6C4u, c) & permuted(0xBDBEBFC0u, 0xB4B8BABCu, other); }

template <>
struct Packed<QuantFormat::NVFP4> {
    static constexpr int kBytes = 144, kEntries = 1, kStep = 8, kAhead = 2;
    static constexpr bool kWords = false;
    ROW_FN static int first(int l) { return 16 * (l >> 1) + 4 * (l & 1); }
    ROW_FN static uint16_t entry(int) { return 0; }
    ROW_FN static float unit_of(const uint8_t*) { return 0.0f; }
    /// A thread's codes are a word, so it has the low nibbles' values and the high nibbles'.
    ROW_FN static void at(const uint8_t* b, float, const uint16_t*, int g, int l, float (&v)[8]) {
        const uint8_t* block = b + 36 * (g >> 1);
        // the scale's seven bits as a half are the scale over 2^8; its NaN code does not occur
        const float s = half((block[2 * (g & 1) + (l >> 1)] & 127u) << 7);
        const uint32_t c = u32(block + 4 + 16 * (g & 1) + 4 * l), other = c ^ 0x88888888u;
        const uint32_t q[2] = {e2m1_bytes(c, other), e2m1_bytes(c >> 16, other >> 16)};
        const float a = 16384.0f * s, d = -24576.0f * s;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = fmaf(a, unit(q[i >> 1], 2 * (i & 1)), d), v[4 + i] = fmaf(a, unit(q[i >> 1], 2 * (i & 1) + 1), d);
    }
};

}  // namespace basalt::oldgpu::row
