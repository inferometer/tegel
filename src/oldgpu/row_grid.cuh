// src/oldgpu/row_grid.cuh - row_block.cuh's types whose codes are indices into a grid, IQ1_S to IQ3_S.
#pragma once

#include "oldgpu/row_block.cuh"

namespace basalt::oldgpu::row {

/// The eight values of an index are a thread's lanes.
struct GridLanes {
    static constexpr int kStep = 4, kAhead = 1;
    ROW_FN static int first(int l) { return 8 * l; }
};
/// Entries of eight levels 8, 25 or 43 under a sign: level j in bits 4 (j % 4) + 2 (j / 4).
struct GridIq2 : GridLanes {
    ROW_FN static uint16_t packed(uint64_t e) {
        uint32_t r = 0;
        for (int j = 0; j < 8; ++j) r |= (static_cast<uint32_t>(e >> (8 * j + 4)) & 3u) << (4 * (j & 3) + 2 * (j >> 2));
        return static_cast<uint16_t>(r);
    }
    ROW_FN static void values(uint32_t e, uint32_t signs, float s, float (&v)[8]) {
        // a nibble selects a level's byte, above or below 64
        const uint32_t sel = ((e | (e << 14)) & 0x33333333u) | spread<2>(signs);
        scaled_bytes(__byte_perm(0x00EBD9C8u, 0x0095A7B8u, sel), __byte_perm(0x00EBD9C8u, 0x0095A7B8u, sel >> 16), s, v);
    }
};
/// Entries of four of eight levels, a nibble each; a thread takes two.
struct GridIq3 : GridLanes {
    ROW_FN static uint16_t packed(uint32_t e, int shift) {
        uint32_t r = 0;
        for (int j = 0; j < 4; ++j) r |= ((e >> (8 * j + shift)) & 7u) << (4 * j);
        return static_cast<uint16_t>(r);
    }
    /// The bytes of positive (p) and negative (n) levels; each table gives ones where the other gives the value.
    ROW_FN static void values(uint32_t e0, uint32_t e1, uint32_t signs, uint32_t p0, uint32_t p1, uint32_t n0, uint32_t n1, float s, float (&v)[8]) {
        const uint32_t sel = e0 | (e1 << 16) | spread<3>(signs), other = sel ^ 0x88888888u;
        scaled_bytes(permuted(p0, p1, sel) & permuted(n0, n1, other), permuted(p0, p1, sel >> 16) & permuted(n0, n1, other >> 16), s, v);
    }
};
/// Entries of eight values -1, 0 or 1, plus one, in GridIq2's places.
struct GridIq1 : GridLanes {
    static_assert(IQ1S_DELTA == 0.125f && IQ1M_DELTA == 0.125f);
    static constexpr int kEntries = 2048;
    static constexpr bool kWords = false;
    ROW_FN static uint16_t entry(int i) {
        const uint32_t e = iq1s_grid_gpu[i];   // value j in nibble 2 j, from j = 4 on in nibble 2 j - 7
        uint32_t r = 0;
        for (int j = 0; j < 8; ++j) r |= ((e >> (8 * (j & 3) + 4 * (j >> 2))) & 3u) << (4 * (j & 3) + 2 * (j >> 2));
        return static_cast<uint16_t>(r);
    }
    /// All eight lie an eighth higher, or lower.
    ROW_FN static void values(uint32_t e, bool lower, float s, float (&v)[8]) {
        const uint32_t sel = (e | (e << 14)) & 0x33333333u;
        const uint32_t lo = __byte_perm(0x00C0A080u, 0u, sel), hi = __byte_perm(0x00C0A080u, 0u, sel >> 16);   // as floats 1 + code / 4
        const float a = 4.0f * s, b = s * (lower ? -5.125f : -4.875f);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = fmaf(a, unit(lo, i), b), v[4 + i] = fmaf(a, unit(hi, i), b);
    }
};

template <>
struct Packed<QuantFormat::IQ1_S> : GridIq1 {
    static constexpr int kBytes = 50;
    ROW_FN static float unit_of(const uint8_t* b) { return half(u16(b)); }
    ROW_FN static void at(const uint8_t* b, float d, const uint16_t* grid, int g, int l, float (&v)[8]) {
        const uint32_t h = u16(b + 34 + 2 * g);
        values(grid[b[2 + 4 * g + l] | (turned(h, 8 - 3 * l) & 0x700u)], (h & 0x8000u) != 0, odd_multiple(d, (h << 7) & 0x00380000u), v);
    }
};
template <>
struct Packed<QuantFormat::IQ1_M> : GridIq1 {
    static constexpr int kBytes = 56;
    ROW_FN static float unit_of(const uint8_t* b) { return half((b[49] >> 4) | (b[51] & 0xF0u) | ((b[53] & 0xF0u) << 4) | ((b[55] & 0xF0u) << 8)); }
    ROW_FN static void at(const uint8_t* b, float d, const uint16_t* grid, int g, int l, float (&v)[8]) {
        const uint32_t h = static_cast<uint32_t>(b[32 + 2 * g + (l >> 1)]) >> (4 * (l & 1));
        const uint32_t s = u16(b + 48 + 2 * (g >> 1)) >> (6 * (g & 1) + 3 * (l >> 1));
        values(grid[b[4 * g + l] | ((h & 7u) << 8)], (h & 8u) != 0, odd_multiple(d, (s & 7u) << 19), v);
    }
};
template <>
struct Packed<QuantFormat::IQ2_XXS> : GridIq2 {
    static constexpr int kBytes = 66, kEntries = 256;
    static constexpr bool kWords = true;
    ROW_FN static uint16_t entry(int i) { return packed(iq2xxs_grid[i]); }
    ROW_FN static float unit_of(const uint8_t* b) { return half(u16(b)) * 0.125f; }
    ROW_FN static void at(const uint8_t* b, float d, const uint16_t* grid, int g, int l, float (&v)[8]) {
        const uint32_t aux = u32(b + 6 + 8 * g), s = (aux >> (7 * l)) & 127u;
        values(grid[b[2 + 8 * g + l]], s | (__popc(s) << 7), odd_multiple(d, aux >> 9), v);   // the eighth sign is the others' parity
    }
};
template <>
struct Packed<QuantFormat::IQ2_XS> : GridIq2 {
    static constexpr int kBytes = 74, kEntries = 512;
    static constexpr bool kWords = false;
    ROW_FN static uint16_t entry(int i) { return packed(iq2xs_grid[i]); }
    ROW_FN static float unit_of(const uint8_t* b) { return half(u16(b)) * 0.125f; }
    ROW_FN static void at(const uint8_t* b, float d, const uint16_t* grid, int g, int l, float (&v)[8]) {
        const uint32_t q = u16(b + 2 + 8 * g + 2 * l), s = q >> 9;
        values(grid[q & 511u], s | (__popc(s) << 7), odd_multiple(d, (static_cast<uint32_t>(b[66 + g]) >> (4 * (l >> 1))) << 19), v);
    }
};
template <>
struct Packed<QuantFormat::IQ2_S> : GridIq2 {
    static constexpr int kBytes = 82, kEntries = 1024;
    static constexpr bool kWords = false;
    ROW_FN static uint16_t entry(int i) { return packed(iq2s_grid[i]); }
    ROW_FN static float unit_of(const uint8_t* b) { return half(u16(b)) * 0.125f; }
    ROW_FN static void at(const uint8_t* b, float d, const uint16_t* grid, int g, int l, float (&v)[8]) {
        const uint32_t i = b[2 + 4 * g + l] | ((static_cast<uint32_t>(b[66 + g]) << (8 - 2 * l)) & 0x300u);
        values(grid[i], b[34 + 4 * g + l], odd_multiple(d, (static_cast<uint32_t>(b[74 + g]) >> (4 * (l >> 1))) << 19), v);
    }
};
template <>
struct Packed<QuantFormat::IQ3_XXS> : GridIq3 {
    static constexpr int kBytes = 98, kEntries = 256;
    static constexpr bool kWords = true;
    ROW_FN static uint16_t entry(int i) { return packed(iq3xxs_grid[i], 3); }
    ROW_FN static float unit_of(const uint8_t* b) { return half(u16(b)) * 0.25f; }
    ROW_FN static void at(const uint8_t* b, float d, const uint16_t* grid, int g, int l, float (&v)[8]) {
        const uint32_t aux = u32(b + 66 + 4 * g), s = (aux >> (7 * l)) & 127u, q = u16(b + 2 + 8 * g + 2 * l);
        // levels 4, 12 to 52, 62
        values(grid[q & 255u], grid[q >> 8], s | (__popc(s) << 7), 0xDCD4CCC4u, 0xFEF4ECE4u, 0xA4ACB4BCu, 0x828C949Cu, odd_multiple(d, aux >> 9), v);
    }
};
template <>
struct Packed<QuantFormat::IQ3_S> : GridLanes {
    static constexpr int kBytes = 110, kEntries = 512;
    static constexpr bool kWords = false;
    using Entry = uint32_t;
    /// Four bytes 64 + k, below a set top bit, for the levels 2 k + 1; with its other bits turned over a byte is the negative level's.
    ROW_FN static uint32_t entry(int i) { return ((iq3s_grid[i] >> 1) & 0x07070707u) | 0xC0C0C0C0u; }
    ROW_FN static uint32_t turned_over(uint32_t e, uint32_t signs) { return e ^ (((signs * 0x00204081u) & 0x01010101u) * 0x7Fu); }
    /// 1 + ((byte i & 127) + 1 / 2) / 128
    ROW_FN static float middle(uint32_t w, int i) { return __uint_as_float(__byte_perm(w, 0x003F8000u, 0x6054u | (static_cast<uint32_t>(i) << 8))); }
    ROW_FN static float unit_of(const uint8_t* b) { return half(u16(b)); }
    ROW_FN static void at(const uint8_t* b, float d, const uint32_t* grid, int g, int l, float (&v)[8]) {
        const uint32_t q = u16(b + 2 + 8 * g + 2 * l), high = static_cast<uint32_t>(b[66 + g]) << (8 - 2 * l), signs = b[74 + 4 * g + l];
        const uint32_t lo = turned_over(grid[(q & 255u) | (high & 256u)], signs & 15u), hi = turned_over(grid[(q >> 8) | ((high >> 1) & 256u)], signs >> 4);
        const float s = odd_multiple(d, (static_cast<uint32_t>(b[106 + (g >> 1)]) >> (4 * (g & 1))) << 19), a = 256.0f * s, c = -384.0f * s;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = fmaf(a, middle(lo, i), c), v[4 + i] = fmaf(a, middle(hi, i), c);
    }
};

}  // namespace basalt::oldgpu::row
