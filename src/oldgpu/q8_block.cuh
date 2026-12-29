// src/oldgpu/q8_block.cuh - the kernels of q8_rows.hpp and their readers of the packed types. For up to 8 rows nothing is
// staged: weights and codes are read where they lie, a block of 128 threads on one weight row, as llama.cpp's mul_mat_vec_q does
// (ggml-cuda/mmvq.cu and vecdotq.cuh, commit 237d04487; Copyright (c) 2023-2026 The ggml authors, MIT licence: see
// THIRD_PARTY_LICENSES). From 8 or 9 rows on a tile stages a span in shared memory for the int8 tensor cores.
#pragma once

#include "basalt/kernels/dp4a.hpp"
#include "oldgpu/q16_rows.hpp"
#include "oldgpu/q8_rows.hpp"
#include "oldgpu/row_grid.cuh"

#include <type_traits>

namespace basalt::oldgpu::row {

inline constexpr int kGroup = 32;   ///< values with one scale

/// d * (2 f + 1) for the float forms, 2 f + 1 here.
ROW_FN int odd(uint32_t f) { return static_cast<int>(2 * (f & 15u) + 1); }

/// at(b, grid, g, l, v, f): the values 32 g + 8 l to 32 g + 8 l + 7 of the span at b are v's signed bytes times f, in steps of
/// unit(b): the types IQ1_S and IQ1_M, whose table has 16 bits an entry (row_grid.cuh).
template <QuantFormat F>
struct IntSpan;

template <QuantFormat F>
struct IntGrid1 {   // eight times -1, 0 or 1, and one more or less
    ROW_FN static void values(uint32_t e, bool lower, uint32_t (&v)[2]) {
        const uint32_t sel = (e | (e << 14)) & 0x33333333u, levels = lower ? 0x0007FFF7u : 0x000901F9u;
        v[0] = __byte_perm(levels, 0u, sel), v[1] = __byte_perm(levels, 0u, sel >> 16);
    }
    ROW_FN static float unit(const uint8_t* b) { return Packed<F>::unit_of(b) * 0.125f; }
};

template <>
struct IntSpan<QuantFormat::IQ1_S> : IntGrid1<QuantFormat::IQ1_S> {
    ROW_FN static void at(const uint8_t* b, const uint16_t* grid, int s, int l, uint32_t (&v)[2], int& f) {
        const uint32_t h = u16(b + 34 + 2 * s);
        values(grid[b[2 + 4 * s + l] | (turned(h, 8 - 3 * l) & 0x700u)], (h & 0x8000u) != 0, v);
        f = static_cast<int>(2 * ((h >> 12) & 7u) + 1);
    }
};
template <>
struct IntSpan<QuantFormat::IQ1_M> : IntGrid1<QuantFormat::IQ1_M> {
    ROW_FN static void at(const uint8_t* b, const uint16_t* grid, int g, int l, uint32_t (&v)[2], int& f) {
        const uint32_t h = static_cast<uint32_t>(b[32 + 2 * g + (l >> 1)]) >> (4 * (l & 1));
        const uint32_t s = u16(b + 48 + 2 * (g >> 1)) >> (6 * (g & 1) + 3 * (l >> 1));
        values(grid[b[4 * g + l] | ((h & 7u) << 8)], (h & 8u) != 0, v);
        f = static_cast<int>(2 * (s & 7u) + 1);
    }
};
/// c[row][col] = the sum over 32 bytes of a[row][] b[][col]: rows g and g + 8 of 16, columns 2 l and 2 l + 1 of 8, on thread 4 g + l.
/// a: the thread's bytes 4 l to 4 l + 3 of rows g (a[0]) and g + 8 (a[1]), and 16 further (a[2], a[3]); b: of column g, likewise.
ROW_FN void mma_bytes(int (&c)[4], const int (&a)[4], const int (&b)[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};" : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(b[0]));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};" : "+r"(c[0]), "+r"(c[1]) : "r"(a[2]), "r"(b[1]));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};" : "+r"(c[2]), "+r"(c[3]) : "r"(a[1]), "r"(b[0]));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};" : "+r"(c[2]), "+r"(c[3]) : "r"(a[3]), "r"(b[1]));
#endif
}


/// N words from an even address on, by aligned loads, none of a word past the last that holds a value; by halves if not kWhole.
template <bool kWhole, int N>
ROW_FN void words(const uint8_t* p, uint32_t (&w)[N]) {
    if constexpr (!kWhole) {
#pragma unroll
        for (int i = 0; i < N; ++i) w[i] = u32_2(p + 4 * i);
        return;
    }
    const uint32_t late = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p)) & 2u;
    const uint32_t* a = reinterpret_cast<const uint32_t*>(p - late);
    uint32_t v[N + 1];
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = a[i];
    v[N] = a[late != 0 ? N : N - 1];
#pragma unroll
    for (int i = 0; i < N; ++i) w[i] = __funnelshift_rc(v[i], v[i + 1], 8 * late);
}
/// Eight words from an address of 16 bytes' alignment on, or by halves.
template <bool kWhole>
ROW_FN void words16(const uint8_t* p, uint32_t (&w)[8]) {
    if constexpr (!kWhole) return words<false>(p, w);
    const uint4 a = reinterpret_cast<const uint4*>(p)[0], b = reinterpret_cast<const uint4*>(p)[1];
    w[0] = a.x, w[1] = a.y, w[2] = a.z, w[3] = a.w, w[4] = b.x, w[5] = b.y, w[6] = b.z, w[7] = b.w;
}

/// group(b, table, g, w, f): the values 32 g to 32 g + 31 of the span at b, an even address in device memory, are the signed
/// bytes of w's eight words times f[0], or the first 16 times f[0] and the others times f[1] (kHalves), in steps of unit(b).
/// The types IQ2_XXS to IQ3_S read their grids as llama.cpp's vec_dot_*_q8_1 do (ggml-cuda/vecdotq.cuh, MIT): a word of four
/// values straight from the table, signs by a byte-wise compare and subtract; the factors stay whole numbers here.
template <QuantFormat F>
struct Q8Span : IntSpan<F> {   // IQ1_S and IQ1_M: four of the readers above, with the type's table
    static constexpr bool kHalves = F == QuantFormat::IQ1_M, kTable = true;
    static constexpr int kBytes = Packed<F>::kBytes;
    ROW_FN static void group(const uint8_t* b, const uint16_t* table, int g, uint32_t (&w)[8], int (&f)[2]) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint32_t v[2];
            int one;
            IntSpan<F>::at(b, table, g, l, v, one);
            w[2 * l] = v[0], w[2 * l + 1] = v[1];
            if ((l & 1) == 0) f[l >> 1] = one;
        }
    }
};
/// Bytes of 255 where bit i of the byte s stands, for the four values from bit `from` on.
ROW_FN uint32_t signs4(uint32_t s, int from) { return __vcmpne4((s * 0x01010101u) & (from ? 0x80402010u : 0x08040201u), 0u); }
/// The eight signs of seven bits: the eighth makes their number even.
ROW_FN uint32_t signs_of7(uint32_t v) { return (v & 127u) ^ ((__popc(v & 127u) & 1u) << 7); }
ROW_FN uint32_t signed4(uint32_t grid, uint32_t mask) { return __vsub4(grid ^ mask, mask); }

template <>
struct Q8Span<QuantFormat::IQ3_S> {
    static constexpr bool kHalves = false, kTable = false;
    static constexpr int kBytes = 110;
    ROW_FN static float unit(const uint8_t* b) { return half(u16(b)); }
    template <bool kWhole>
    ROW_FN static void group(const uint8_t* b, const uint16_t*, int g, uint32_t (&w)[8], int (&f)[2]) {
        uint32_t q[2];
        words<kWhole>(b + 2 + 8 * g, q);
        const uint32_t signs = u32_2(b + 74 + 4 * g), high = b[66 + g];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t s = (signs >> (8 * (i >> 1))) & 255u;
            w[i] = signed4(iq3s_grid[((q[i >> 2] >> (8 * (i & 3))) & 255u) | ((high << (8 - i)) & 256u)], signs4(s, i & 1));
        }
        f[0] = odd(static_cast<uint32_t>(b[106 + (g >> 1)]) >> (4 * (g & 1)));
    }
    ROW_FN static void pair(const uint8_t* b, const uint16_t*, int g, int l, uint32_t (&w)[2], int (&f)[2]) {
        const uint32_t signs = u32_2(b + 74 + 4 * g), high = b[66 + g];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int i = 4 * h + l;
            w[h] = signed4(iq3s_grid[b[2 + 8 * g + i] | ((high << (8 - i)) & 256u)], signs4((signs >> (8 * (i >> 1))) & 255u, i & 1));
        }
        f[0] = odd(static_cast<uint32_t>(b[106 + (g >> 1)]) >> (4 * (g & 1)));
    }
};
template <>
struct Q8Span<QuantFormat::IQ3_XXS> {
    static constexpr bool kHalves = false, kTable = false;
    static constexpr int kBytes = 98;
    ROW_FN static float unit(const uint8_t* b) { return half(u16(b)) * 0.25f; }
    template <bool kWhole>
    ROW_FN static void group(const uint8_t* b, const uint16_t*, int g, uint32_t (&w)[8], int (&f)[2]) {
        uint32_t q[2];
        words<kWhole>(b + 2 + 8 * g, q);
        const uint32_t aux = u32_2(b + 66 + 4 * g);
#pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = signed4(iq3xxs_grid[(q[i >> 2] >> (8 * (i & 3))) & 255u], signs4(signs_of7(aux >> (7 * (i >> 1))), i & 1));
        f[0] = odd(aux >> 28);
    }
    ROW_FN static void pair(const uint8_t* b, const uint16_t*, int g, int l, uint32_t (&w)[2], int (&f)[2]) {
        const uint32_t aux = u32_2(b + 66 + 4 * g);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int i = 4 * h + l;
            w[h] = signed4(iq3xxs_grid[b[2 + 8 * g + i]], signs4(signs_of7(aux >> (7 * (i >> 1))), i & 1));
        }
        f[0] = odd(aux >> 28);
    }
};
template <>
struct Q8Span<QuantFormat::IQ2_XXS> {
    static constexpr bool kHalves = false, kTable = false;
    static constexpr int kBytes = 66;
    ROW_FN static float unit(const uint8_t* b) { return half(u16(b)) * 0.125f; }
    template <bool kWhole>
    ROW_FN static void group(const uint8_t* b, const uint16_t*, int g, uint32_t (&w)[8], int (&f)[2]) {
        uint32_t both[2];
        words<kWhole>(b + 2 + 8 * g, both);
        const uint32_t q = both[0], aux = both[1];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 grid = reinterpret_cast<const uint2*>(iq2xxs_grid)[(q >> (8 * l)) & 255u];
            const uint32_t s = signs_of7(aux >> (7 * l));
            w[2 * l] = signed4(grid.x, signs4(s, 0)), w[2 * l + 1] = signed4(grid.y, signs4(s, 1));
        }
        f[0] = odd(aux >> 28);
    }
    ROW_FN static void pair(const uint8_t* b, const uint16_t*, int g, int l, uint32_t (&w)[2], int (&f)[2]) {
        const uint32_t aux = u32_2(b + 6 + 8 * g);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int k = 4 * h + l;
            w[h] = signed4(reinterpret_cast<const uint32_t*>(iq2xxs_grid)[2 * b[2 + 8 * g + (k >> 1)] + (k & 1)], signs4(signs_of7(aux >> (7 * (k >> 1))), k & 1));
        }
        f[0] = odd(aux >> 28);
    }
};
template <>
struct Q8Span<QuantFormat::IQ2_XS> {
    static constexpr bool kHalves = true, kTable = false;
    static constexpr int kBytes = 74;
    ROW_FN static float unit(const uint8_t* b) { return half(u16(b)) * 0.125f; }
    template <bool kWhole>
    ROW_FN static void group(const uint8_t* b, const uint16_t*, int g, uint32_t (&w)[8], int (&f)[2]) {
        uint32_t q[2];
        words<kWhole>(b + 2 + 8 * g, q);
        const uint32_t scales = b[66 + g];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t one = (q[l >> 1] >> (16 * (l & 1))) & 0xffffu, s = signs_of7(one >> 9);
            const uint2 grid = reinterpret_cast<const uint2*>(iq2xs_grid)[one & 511u];
            w[2 * l] = signed4(grid.x, signs4(s, 0)), w[2 * l + 1] = signed4(grid.y, signs4(s, 1));
        }
        f[0] = odd(scales), f[1] = odd(scales >> 4);
    }
    ROW_FN static void pair(const uint8_t* b, const uint16_t*, int g, int l, uint32_t (&w)[2], int (&f)[2]) {
        const uint32_t scales = b[66 + g];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int k = 4 * h + l;
            const uint32_t one = u16(b + 2 + 8 * g + 2 * (k >> 1));
            w[h] = signed4(reinterpret_cast<const uint32_t*>(iq2xs_grid)[2 * (one & 511u) + (k & 1)], signs4(signs_of7(one >> 9), k & 1));
        }
        f[0] = odd(scales), f[1] = odd(scales >> 4);
    }
};
template <>
struct Q8Span<QuantFormat::IQ2_S> {
    static constexpr bool kHalves = true, kTable = false;
    static constexpr int kBytes = 82;
    ROW_FN static float unit(const uint8_t* b) { return half(u16(b)) * 0.125f; }
    ROW_FN static void group(const uint8_t* b, const uint16_t*, int g, uint32_t (&w)[8], int (&f)[2]) {
        const uint32_t q = u32_2(b + 2 + 4 * g), signs = u32_2(b + 34 + 4 * g), high = b[66 + g], scales = b[74 + g];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 grid = reinterpret_cast<const uint2*>(iq2s_grid)[((q >> (8 * l)) & 255u) | ((high << (8 - 2 * l)) & 0x300u)];
            const uint32_t s = (signs >> (8 * l)) & 255u;
            w[2 * l] = signed4(grid.x, signs4(s, 0)), w[2 * l + 1] = signed4(grid.y, signs4(s, 1));
        }
        f[0] = odd(scales), f[1] = odd(scales >> 4);
    }
    ROW_FN static void pair(const uint8_t* b, const uint16_t*, int g, int l, uint32_t (&w)[2], int (&f)[2]) {
        const uint32_t high = b[66 + g], scales = b[74 + g];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int k = 4 * h + l, at = k >> 1;
            w[h] = signed4(reinterpret_cast<const uint32_t*>(iq2s_grid)[2 * (b[2 + 4 * g + at] | ((high << (8 - 2 * at)) & 0x300u)) + (k & 1)], signs4(b[34 + 4 * g + at], k & 1));
        }
        f[0] = odd(scales), f[1] = odd(scales >> 4);
    }
};

/// The K types, IQ4 and Q8_0 read as llama.cpp's vec_dot_*_q8_1 do (ggml-cuda/vecdotq.cuh, MIT), a group of 32 values a thread.
/// A type with minima (kMin) also gives mins(b, g, m): the group's first 16 values lie m[0] steps of unit_min(b) lower, the
/// others m[1]. kBytes is a span of 256 values; unit(b, g) where the step belongs to the group and not to the span.

/// Four two-bit codes of a byte as four bytes.
/// The eight nibbles of q as table entries: x the four low nibbles' of its bytes, y the high ones' (llama.cpp's get_int_from_table_16).
ROW_FN uint2 table16(uint32_t q, const int8_t* table) {
    const uint32_t* t = reinterpret_cast<const uint32_t*>(table);
    const uint32_t pick = 0x32103210u | ((q & 0x88888888u) >> 1);
    uint32_t tmp[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t low = __byte_perm(t[0], t[1], q >> (16 * i)), high = __byte_perm(t[2], t[3], q >> (16 * i));
        tmp[i] = __byte_perm(low, high, pick >> (16 * i));
    }
    return make_uint2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}
/// Scale and minimum j of a Q4_K or Q5_K span, six bits each in the 12 bytes at q.
ROW_FN void scale_min6(const uint8_t* q, int j, int& scale, int& least) {
    const uint32_t a = q[j & 3], b = q[4 + (j & 3)], c = q[8 + (j & 3)];
    scale = static_cast<int>(j < 4 ? a & 63u : (c & 15u) | ((a >> 6) << 4));
    least = static_cast<int>(j < 4 ? b & 63u : (c >> 4) | ((b >> 6) << 4));
}

template <>
struct Q8Span<QuantFormat::Q3_K> {   // 32 bytes of third bits, 64 of two-bit codes, 12 of six-bit scales, the step
    static constexpr bool kHalves = true, kTable = false;
    static constexpr int kBytes = 110;
    ROW_FN static float unit(const uint8_t* b) { return half(u16(b + 108)); }
    template <bool kWhole>
    ROW_FN static void group(const uint8_t* b, const uint16_t*, int g, uint32_t (&w)[8], int (&f)[2]) {
        uint32_t low[8], third[8];   // value i of the group: bits 2 (g mod 4) of byte i of its half, and bit g of third-bit byte i
        words<kWhole>(b + 32 + 32 * (g >> 2), low), words<kWhole>(b, third);
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = __vsub4(((low[k] >> (2 * (g & 3))) & 0x03030303u) | (((third[k] >> g) & 0x01010101u) << 2), 0x04040404u);
        factors(b, g, f);
    }
    ROW_FN static void pair(const uint8_t* b, const uint16_t*, int g, int l, uint32_t (&w)[2], int (&f)[2]) {
        const uint8_t* q = b + 32 + 32 * (g >> 2);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int k = 4 * h + l;
            w[h] = __vsub4(((u32_2(q + 4 * k) >> (2 * (g & 3))) & 0x03030303u) | (((u32_2(b + 4 * k) >> g) & 0x01010101u) << 2), 0x04040404u);
        }
        factors(b, g, f);
    }
    ROW_FN static void factors(const uint8_t* b, int g, int (&f)[2]) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int j = 2 * g + h;
            const uint32_t low = j < 8 ? b[96 + j] & 15u : static_cast<uint32_t>(b[88 + j]) >> 4, high = (static_cast<uint32_t>(b[104 + (j & 3)]) >> (2 * (j >> 2))) & 3u;
            f[h] = static_cast<int>(low | (high << 4)) - 32;
        }
    }
};
template <>
struct Q8Span<QuantFormat::Q2_K> {   // 16 bytes of a scale and a minimum, 64 of two-bit codes, the two steps
    static constexpr bool kHalves = true, kTable = false, kMin = true;
    static constexpr int kBytes = 84;
    ROW_FN static float unit(const uint8_t* b) { return half(u16(b + 80)); }
    ROW_FN static float unit_min(const uint8_t* b) { return half(u16(b + 82)); }
    template <bool kWhole>
    ROW_FN static void group(const uint8_t* b, const uint16_t*, int g, uint32_t (&w)[8], int (&f)[2]) {
        words<kWhole>(b + 16 + 32 * (g >> 2), w);   // value i of the group: bits 2 (g mod 4) of byte i of its half
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = (w[k] >> (2 * (g & 3))) & 0x03030303u;
        f[0] = b[2 * g] & 15, f[1] = b[2 * g + 1] & 15;
    }
    ROW_FN static void pair(const uint8_t* b, const uint16_t*, int g, int l, uint32_t (&w)[2], int (&f)[2]) {
        const uint8_t* q = b + 16 + 32 * (g >> 2);
        w[0] = (u32_2(q + 4 * l) >> (2 * (g & 3))) & 0x03030303u, w[1] = (u32_2(q + 16 + 4 * l) >> (2 * (g & 3))) & 0x03030303u;
        f[0] = b[2 * g] & 15, f[1] = b[2 * g + 1] & 15;
    }
    ROW_FN static void mins(const uint8_t* b, int g, int (&m)[2]) { m[0] = b[2 * g] >> 4, m[1] = b[2 * g + 1] >> 4; }
};
template <bool Five>
struct Q8SpanK45 {   // the two steps, 12 bytes of six-bit scales and minima, (Q5_K: 32 bytes of fifth bits,) 128 of nibbles
    static constexpr bool kHalves = false, kTable = false, kMin = true;
    static constexpr int kBytes = Five ? 176 : 144;
    ROW_FN static float unit(const uint8_t* b) { return half(u16(b)); }
    ROW_FN static float unit_min(const uint8_t* b) { return half(u16(b + 2)); }
    template <bool kWhole>
    ROW_FN static void group(const uint8_t* b, const uint16_t*, int g, uint32_t (&w)[8], int (&f)[2]) {
        uint32_t fifth[8];   // a span is whole 16 bytes, and so a row
        words16<kWhole>(b + (Five ? 48 : 16) + 32 * (g >> 1), w);
        if constexpr (Five) words16<kWhole>(b + 16, fifth);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            w[k] = (w[k] >> (4 * (g & 1))) & 0x0F0F0F0Fu;
            if constexpr (Five) w[k] |= ((fifth[k] >> g) & 0x01010101u) << 4;
        }
        int least;
        scale_min6(b + 4, g, f[0], least);
    }
    ROW_FN static void pair(const uint8_t* b, const uint16_t*, int g, int l, uint32_t (&w)[2], int (&f)[2]) {
        const uint8_t* q = b + (Five ? 48 : 16) + 32 * (g >> 1);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int k = 4 * h + l;
            w[h] = (u32_2(q + 4 * k) >> (4 * (g & 1))) & 0x0F0F0F0Fu;
            if constexpr (Five) w[h] |= ((u32_2(b + 16 + 4 * k) >> g) & 0x01010101u) << 4;
        }
        int least;
        scale_min6(b + 4, g, f[0], least);
    }
    ROW_FN static void mins(const uint8_t* b, int g, int (&m)[2]) {
        int scale;
        scale_min6(b + 4, g, scale, m[0]), m[1] = m[0];
    }
};
template <>
struct Q8Span<QuantFormat::Q4_K> : Q8SpanK45<false> {};
template <>
struct Q8Span<QuantFormat::Q5_K> : Q8SpanK45<true> {};
template <>
struct Q8Span<QuantFormat::Q6_K> {   // 128 bytes of low nibbles, 64 of upper two bits, 16 scales, the step
    static constexpr bool kHalves = true, kTable = false;
    static constexpr int kBytes = 210;
    ROW_FN static float unit(const uint8_t* b) { return half(u16(b + 208)); }
    template <bool kWhole>
    ROW_FN static void group(const uint8_t* b, const uint16_t*, int g, uint32_t (&w)[8], int (&f)[2]) {
        const uint8_t *at_low = b + 64 * (g >> 2) + 32 * (g & 1), *at_high = b + 128 + 32 * (g >> 2);
        uint32_t low[8], high[8];
        if constexpr (kWhole) words<true>(at_low, low), words<true>(at_high, high);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if constexpr (!kWhole) low[k] = u32_2(at_low + 4 * k), high[k] = u32_2(at_high + 4 * k);   // in turn: all of one first costs an RTX 3060 8 %
            w[k] = __vsub4(((low[k] >> (4 * ((g >> 1) & 1))) & 0x0F0F0F0Fu) | (((high[k] >> (2 * (g & 3))) & 0x03030303u) << 4), 0x20202020u);
        }
        f[0] = static_cast<int8_t>(b[192 + 2 * g]), f[1] = static_cast<int8_t>(b[193 + 2 * g]);
    }
    ROW_FN static void pair(const uint8_t* b, const uint16_t*, int g, int l, uint32_t (&w)[2], int (&f)[2]) {
        const uint8_t *low = b + 64 * (g >> 2) + 32 * (g & 1), *high = b + 128 + 32 * (g >> 2);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int k = 4 * h + l;
            w[h] = __vsub4(((u32_2(low + 4 * k) >> (4 * ((g >> 1) & 1))) & 0x0F0F0F0Fu) | (((u32_2(high + 4 * k) >> (2 * (g & 3))) & 0x03030303u) << 4), 0x20202020u);
        }
        f[0] = static_cast<int8_t>(b[192 + 2 * g]), f[1] = static_cast<int8_t>(b[193 + 2 * g]);
    }
};
template <>
struct Q8Span<QuantFormat::IQ4_XS> {   // the step, the scales' upper bits, their nibbles, 128 bytes of nibbles
    static constexpr bool kHalves = false, kTable = false;
    static constexpr int kBytes = 136;
    ROW_FN static float unit(const uint8_t* b) { return half(u16(b)); }
    template <bool kWhole>
    ROW_FN static void group(const uint8_t* b, const uint16_t*, int g, uint32_t (&w)[8], int (&f)[2]) {
        uint32_t q[4];
        words<kWhole>(b + 8 + 16 * g, q);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint2 v = table16(q[j], kvalues_iq4nl);
            w[j] = v.x, w[4 + j] = v.y;
        }
        f[0] = static_cast<int>(((static_cast<uint32_t>(b[4 + (g >> 1)]) >> (4 * (g & 1))) & 15u) | (((u16(b + 2) >> (2 * g)) & 3u) << 4)) - 32;
    }
    ROW_FN static void pair(const uint8_t* b, const uint16_t*, int g, int l, uint32_t (&w)[2], int (&f)[2]) {
        const uint2 v = table16(u32_2(b + 8 + 16 * g + 4 * l), kvalues_iq4nl);
        w[0] = v.x, w[1] = v.y;
        f[0] = static_cast<int>(((static_cast<uint32_t>(b[4 + (g >> 1)]) >> (4 * (g & 1))) & 15u) | (((u16(b + 2) >> (2 * g)) & 3u) << 4)) - 32;
    }
};
template <>
struct Q8Span<QuantFormat::IQ4_NL> {   // blocks of 32 values: the step, 16 bytes of nibbles
    static constexpr bool kHalves = false, kTable = false;
    static constexpr int kBytes = 144;
    ROW_FN static float unit(const uint8_t* b, int g) { return half(u16(b + 18 * g)); }
    template <bool kWhole>
    ROW_FN static void group(const uint8_t* b, const uint16_t*, int g, uint32_t (&w)[8], int (&f)[2]) {
        uint32_t q[4];
        words<kWhole>(b + 18 * g + 2, q);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint2 v = table16(q[j], kvalues_iq4nl);
            w[j] = v.x, w[4 + j] = v.y;
        }
        f[0] = 1;
    }
    ROW_FN static void pair(const uint8_t* b, const uint16_t*, int g, int l, uint32_t (&w)[2], int (&f)[2]) {
        const uint2 v = table16(u32_2(b + 18 * g + 2 + 4 * l), kvalues_iq4nl);
        w[0] = v.x, w[1] = v.y, f[0] = 1;
    }
};
template <>
struct Q8Span<QuantFormat::Q8_0> {   // blocks of 32 values: the step, 32 bytes
    static constexpr bool kHalves = false, kTable = false;
    static constexpr int kBytes = 272;
    ROW_FN static float unit(const uint8_t* b, int g) { return half(u16(b + 34 * g)); }
    template <bool kWhole>
    ROW_FN static void group(const uint8_t* b, const uint16_t*, int g, uint32_t (&w)[8], int (&f)[2]) {
        words<kWhole>(b + 34 * g + 2, w);
        f[0] = 1;
    }
    ROW_FN static void pair(const uint8_t* b, const uint16_t*, int g, int l, uint32_t (&w)[2], int (&f)[2]) {
        w[0] = u32_2(b + 34 * g + 2 + 4 * l), w[1] = u32_2(b + 34 * g + 18 + 4 * l), f[0] = 1;
    }
};

/// A group; kWhole: read in whole words, where the type has the choice (not IQ1 and IQ2_S).
template <QuantFormat F, bool kWhole>
ROW_FN void q8_group(const uint8_t* b, const uint16_t* table, int g, uint32_t (&w)[8], int (&f)[2]) {
    if constexpr (requires { Q8Span<F>::template group<kWhole>(b, table, g, w, f); }) Q8Span<F>::template group<kWhole>(b, table, g, w, f);
    else Q8Span<F>::group(b, table, g, w, f);
}

/// The words l and 4 + l of a group and its factors: what a thread of the tile needs. A reader without pair() gives its group.
template <QuantFormat F>
ROW_FN void q8_pair(const uint8_t* b, const uint16_t* table, int g, int l, uint32_t (&w)[2], int (&f)[2]) {
    if constexpr (requires { Q8Span<F>::pair(b, table, g, l, w, f); }) Q8Span<F>::pair(b, table, g, l, w, f);
    else {
        uint32_t all[8];
        q8_group<F, true>(b, table, g, all, f);
        w[0] = all[l], w[1] = all[4 + l];
    }
}

template <QuantFormat F>
inline constexpr int kQ8Bytes = Q8Span<F>::kBytes;
template <QuantFormat F>
inline constexpr bool kQ8Min = requires { Q8Span<F>::kMin; };
template <QuantFormat F>
ROW_FN float q8_unit(const uint8_t* b, int g) {
    if constexpr (requires { Q8Span<F>::unit(b, g); }) return Q8Span<F>::unit(b, g);
    else return Q8Span<F>::unit(b);
}

/// A group's exact sum with the 32 codes c0, c1.
template <QuantFormat F>
ROW_FN int q8_whole(const uint32_t (&w)[8], const int (&f)[2], const uint4& c0, const uint4& c1) {
    const auto dot = [](uint32_t a, uint32_t x, int sum) { return DP4A(static_cast<int>(a), static_cast<int>(x), sum); };
    const int first = dot(w[3], c0.w, dot(w[2], c0.z, dot(w[1], c0.y, dot(w[0], c0.x, 0))));
    if constexpr (Q8Span<F>::kHalves) return f[0] * first + f[1] * dot(w[7], c1.w, dot(w[6], c1.z, dot(w[5], c1.y, dot(w[4], c1.x, 0))));
    return f[0] * dot(w[7], c1.w, dot(w[6], c1.z, dot(w[5], c1.y, dot(w[4], c1.x, first))));
}

/// What the codes c0, c1 of a group add up to, its first 16 values times m[0] and the others times m[1].
ROW_FN int q8_sums(const int (&m)[2], const uint4& c0, const uint4& c1) {
    const auto sum = [](uint32_t x, int to) { return DP4A(0x01010101, static_cast<int>(x), to); };
    return m[0] * sum(c0.w, sum(c0.z, sum(c0.y, sum(c0.x, 0)))) + m[1] * sum(c1.w, sum(c1.z, sum(c1.y, sum(c1.x, 0))));
}

/// A group of a row's codes as a chain takes it: exact() its sum with the group's weights times their factors, lower() that of its
/// minima. A 16-bit code is 256 h + l and a sum two dot products; it stays below 2^31, but times a factor it may not, so there the
/// factors multiply floats.
struct Q8Group { uint4 c0, c1; float d; };
struct Q16Group { uint4 h[2], l[2]; float d; int sum[2]; };
template <QuantFormat F>
ROW_FN float exact(const uint32_t (&w)[8], const int (&f)[2], const Q8Group& c) { return static_cast<float>(q8_whole<F>(w, f, c.c0, c.c1)); }
ROW_FN float lower(const int (&m)[2], const Q8Group& c) { return static_cast<float>(q8_sums(m, c.c0, c.c1)); }
ROW_FN Q8Group group_at(const Q8Codes& x, int64_t r, int n_in, int g) {
    const uint4* c = reinterpret_cast<const uint4*>(x.codes + r * n_in + kGroup * g);
    return {c[0], c[1], x.d[r * (n_in / kGroup) + g]};
}
ROW_FN int half16(const uint32_t* w, const uint4& h, const uint4& l) {
    const auto dot = [](uint32_t a, uint32_t x, int sum) { return DP4A(static_cast<int>(a), static_cast<int>(x), sum); };
    const auto four = [&](const uint4& c) { return dot(w[3], c.w, dot(w[2], c.z, dot(w[1], c.y, dot(w[0], c.x, 0)))); };
    return (four(h) << 8) + four(l);
}
template <QuantFormat F>
ROW_FN float exact(const uint32_t (&w)[8], const int (&f)[2], const Q16Group& c) {
    const int s0 = half16(w, c.h[0], c.l[0]), s1 = half16(w + 4, c.h[1], c.l[1]);
    if constexpr (Q8Span<F>::kHalves) return fmaf(static_cast<float>(f[1]), static_cast<float>(s1), static_cast<float>(f[0]) * static_cast<float>(s0));
    return static_cast<float>(f[0]) * static_cast<float>(s0 + s1);
}
ROW_FN float lower(const int (&m)[2], const Q16Group& c) { return static_cast<float>(m[0] * c.sum[0] + m[1] * c.sum[1]); }
ROW_FN Q16Group group_at(const Q16Codes& x, int64_t r, int n_in, int g) {
    const uint4* c = x.groups + (r * (n_in / kGroup) + g) * Q16Codes::kWords;
    const uint4 last = c[4];
    return {{c[0], c[1]}, {c[2], c[3]}, __uint_as_float(last.x), {static_cast<int>(last.y), static_cast<int>(last.z)}};
}

/// Block (o, r) of 128 threads: weight row o with the V rows of activations from V r on, of which the first n are there; of a
/// matrix with at most 8 spans a row (kShort) the weight rows 2 o and 2 o + 1, two warps each, as only chains of the first two
/// quarters have spans then. The threads stride along the row, eight to a span and 16 spans at a time, so that a row's reads are
/// under way at once, and a thread keeps its own sum over the passes (llama.cpp's mul_mat_vec_q, MIT): thread 8 j + g is the chain
/// (j, g) of q8_rows.hpp. Whole words are the faster read of every type in short rows, and on RTX 20 cards in all; in longer ones
/// RTX 30 cards take up to 23 % longer with them, and have them where none of three such cards lost (kWordsUpTo).
inline constexpr int kShortRow = 8 * kSpan;
/// The longest row an RTX 30 card reads in whole words.
template <QuantFormat F>
inline constexpr int kWordsUpTo = F == QuantFormat::Q3_K ? 1 << 30 : F == QuantFormat::Q4_K || F == QuantFormat::Q5_K ? 32 * kSpan : kShortRow;
/// kWhole: RTX 30 cards read in whole words; a kernel with both reads was 2 % slower than one with either.
template <QuantFormat F, int V, bool kShort, bool kWhole, class Codes>
__global__ void __launch_bounds__(128) q8_chain_kernel(const uint8_t* __restrict__ w, int64_t row_bytes, int n_out, int n_in, Codes x, const uint16_t* __restrict__ table,
                                                      float* __restrict__ out, int64_t ld_out, int n) {
    using Span = Q8Span<F>;
    __shared__ float last[V][4];
    const unsigned o = kShort ? 2 * blockIdx.x + (threadIdx.x >> 6) : blockIdx.x;
    const int g = threadIdx.x & 7, spans = !kShort || o < static_cast<unsigned>(n_out) ? n_in / kSpan : 0;
    const uint8_t* row = w + o * row_bytes;
    const int64_t r0 = static_cast<int64_t>(blockIdx.y) * V;
    float acc[V] = {};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool kWords = kWhole;
#else
    constexpr bool kWords = true;
#endif
    for (int sp = kShort ? (threadIdx.x >> 3) & 7 : threadIdx.x >> 3; sp < spans; sp += 16) {
        const uint8_t* b = row + sp * kQ8Bytes<F>;
        uint32_t v[8];
        int f[2];
        [[maybe_unused]] int m[2] = {};
        q8_group<F, kWords>(b, table, g, v, f);
        const float unit = q8_unit<F>(b, g);
        [[maybe_unused]] float unit_min = 0.0f;
        if constexpr (kQ8Min<F>) Span::mins(b, g, m), unit_min = -Span::unit_min(b);
#pragma unroll
        for (int k = 0; k < V; ++k) {
            const int64_t r = r0 + min(k, n - 1);   // a row that is not there reads the last one
            const auto c = group_at(x, r, n_in, 8 * sp + g);
            acc[k] = fmaf(unit * c.d, exact<F>(v, f, c), acc[k]);
            if constexpr (kQ8Min<F>) acc[k] = fmaf(unit_min * c.d, lower(m, c), acc[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < V; ++k) {
#pragma unroll
        for (int m = 1; m < 32; m *= 2) acc[k] += __shfl_xor_sync(0xFFFFFFFFu, acc[k], m);
        if ((threadIdx.x & 31) == 0) last[k][threadIdx.x >> 5] = acc[k];
    }
    __syncthreads();
    if constexpr (kShort) {
        const int k = threadIdx.x >> 1, side = threadIdx.x & 1, to = 2 * blockIdx.x + side;
        if (k < min(V, n) && to < n_out) out[(r0 + k) * ld_out + to] = (last[k][2 * side] + last[k][2 * side + 1]) + 0.0f;   // the two empty quarters
    } else if (threadIdx.x < static_cast<unsigned>(min(V, n))) {
        out[(r0 + threadIdx.x) * ld_out + blockIdx.x] = (last[threadIdx.x][0] + last[threadIdx.x][1]) + (last[threadIdx.x][2] + last[threadIdx.x][3]);
    }
}

/// Rows of activations 0 to n - 1, at most V, through q8_chain_kernel with the read that n_in takes. rtx30: such a card; Q8_0, which has
/// nothing to decode, took an RTX A4000 4 % longer there for one row of 8-bit codes with two weight rows a block.
template <QuantFormat F, int V, class Codes>
void q8_chain_launch(cudaStream_t s, bool rtx30, const uint8_t* w, int64_t row_bytes, int n_out, int n_in, Codes x, const uint16_t* table, float* out, int64_t ld_out, int n) {
    const auto rows = [&](int of) { return dim3(static_cast<unsigned>((n_out + of - 1) / of)); };
    if (n_in <= kShortRow && !(rtx30 && F == QuantFormat::Q8_0 && V == 1)) return q8_chain_kernel<F, V, true, true, Codes><<<rows(2), 128, 0, s>>>(w, row_bytes, n_out, n_in, x, table, out, ld_out, n);
    if constexpr (kWordsUpTo<F> > kShortRow)
        if (n_in <= kWordsUpTo<F>) return q8_chain_kernel<F, V, false, true, Codes><<<rows(1), 128, 0, s>>>(w, row_bytes, n_out, n_in, x, table, out, ld_out, n);
    if constexpr (kWordsUpTo<F> != 1 << 30) q8_chain_kernel<F, V, false, false, Codes><<<rows(1), 128, 0, s>>>(w, row_bytes, n_out, n_in, x, table, out, ld_out, n);
}

inline constexpr int kQ8TileRows = 16;   ///< rows of activations the tile takes in one pass over the weights

/// Block b of 128 threads: the weight rows 32 b to 32 b + 31, eight a warp, with the first `rows` (at most 16) rows of
/// activations on the int8 tensor cores, with the bits of q8_chain_kernel. A span's weights (each warp its own), codes and
/// steps are staged in shared memory with wide loads, the next span's being under way meanwhile; a group is then one product
/// of 16 rows by 8 weight rows, of which a thread decodes its quarter of its weight row's group and keeps four places. To
/// repeat the chains' order the spans are taken as 0, 16, .. 1, 17, .. : the eight chains of a span's groups stay open over
/// the spans with the same s mod 16, then join the pass's tree of neighbours in their order.
template <QuantFormat F>
__global__ void __launch_bounds__(128) q8_tile_kernel(const uint8_t* __restrict__ w, int64_t row_bytes, int n_out, int n_in, Q8Codes x, const uint16_t* __restrict__ table,
                                                     float* __restrict__ out, int64_t ld_out, int rows) {
    using Span = Q8Span<F>;
    constexpr int V = kQ8TileRows, kBytes = kQ8Bytes<F>;
    constexpr int kWide = (kBytes + 14 + 15) / 16, kStride = kWide | 1;   // a span at any even address; eight rows begin in eight banks
    constexpr int kWords = 8 * kWide, kLoads = (kWords + 31) / 32;
    __shared__ uint4 weights[4][8][kStride];
    __shared__ uint4 codes[V][kSpan / 16];
    __shared__ float steps[V][kSpan / kGroup];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, l = lane & 3, col = lane >> 2, spans = n_in / kSpan;
    const int first = (static_cast<int>(blockIdx.x) * 4 + warp) * 8;
    const auto at = [=](int i) { return w + static_cast<int64_t>(min(first + i, n_out - 1)) * row_bytes; };
    const uint8_t* from[kLoads];
    int word[kLoads];
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
        const int j = min(lane + 32 * i, kWords - 1);
        from[i] = at(j / kWide), word[i] = j % kWide;
    }
    const uint32_t start = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(at(col)));
    const int64_t code_row[2] = {static_cast<int64_t>(min(t / 16, rows - 1)), static_cast<int64_t>(min(t / 16 + 8, rows - 1))};   // a row that is not there reads the last one
    const int64_t step_row = min(t / 8, rows - 1);
    uint4 next_w[kLoads], next_c[2];
    float next_d = 0.0f;
    const auto read = [&](int sp) {
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const uintptr_t p = reinterpret_cast<uintptr_t>(from[i]) + static_cast<uintptr_t>(sp) * kBytes;
            next_w[i] = *reinterpret_cast<const uint4*>(min((p & ~uintptr_t{15}) + 16 * word[i], (p + kBytes - 1) & ~uintptr_t{15}));
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) next_c[i] = reinterpret_cast<const uint4*>(x.codes + code_row[i] * n_in + static_cast<int64_t>(sp) * kSpan)[t % 16];
        next_d = x.d[step_row * (n_in / kGroup) + sp * (kSpan / kGroup) + t % 8];
    };
    const auto after = [=](int q, int j, int sp) {   // the span after sp of chains (q, j), or -1
        for (sp += 16; sp >= spans; sp = 4 * q + j) {
            if (++j == 4) j = 0, ++q;
            if (q == 4) return -1;
        }
        return sp;
    };
    // places: rows col (0, 1) and col + 8 (2, 3) of the window, weight rows 2 l (0, 2) and 2 l + 1 (1, 3) of the warp
    float quarter[4][4];
    read(0);
#pragma unroll 1
    for (int q = 0; q < 4; ++q) {
        float tree[6][4];   // tree[i]: the sum of 2^i chains that waits for its neighbour
        int chain = 0;
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            float acc[8][4] = {};
#pragma unroll 1
            for (int sp = 4 * q + j; sp < spans; sp += 16) {
#pragma unroll
                for (int i = 0; i < kLoads; ++i)
                    if (const int k = lane + 32 * i; k < kWords) weights[warp][k / kWide][word[i]] = next_w[i];
                codes[t / 16][t % 16] = next_c[0], codes[t / 16 + 8][t % 16] = next_c[1];
                steps[t / 8][t % 8] = next_d;
                if (const int then = after(q, j, sp); then >= 0) read(then);
                __syncthreads();
                const uint8_t* b = reinterpret_cast<const uint8_t*>(weights[warp][col]) + ((start + static_cast<uint32_t>(sp) * kBytes) & 15u);
                const int* c0 = reinterpret_cast<const int*>(codes[col]);
                const int* c1 = reinterpret_cast<const int*>(codes[col + 8]);
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    uint32_t v[2];
                    int f[2];
                    q8_pair<F>(b, table, g, l, v, f);
                    const int a[4] = {c0[8 * g + l], c1[8 * g + l], c0[8 * g + 4 + l], c1[8 * g + 4 + l]};
                    const float unit = q8_unit<F>(b, g), u0 = __shfl_sync(0xFFFFFFFFu, unit, 8 * l), u1 = __shfl_sync(0xFFFFFFFFu, unit, 8 * l + 4);
                    const float s0 = steps[col][g], s1 = steps[col + 8][g];
                    int whole[4] = {};
                    if constexpr (Span::kHalves) {   // a factor for each 16 values: two products
                        const int low[2] = {static_cast<int>(v[0]), 0}, high[2] = {0, static_cast<int>(v[1])};
                        int p0[4] = {}, p1[4] = {};
                        mma_bytes(p0, a, low), mma_bytes(p1, a, high);
                        const int f00 = __shfl_sync(0xFFFFFFFFu, f[0], 8 * l), f01 = __shfl_sync(0xFFFFFFFFu, f[1], 8 * l);
                        const int f10 = __shfl_sync(0xFFFFFFFFu, f[0], 8 * l + 4), f11 = __shfl_sync(0xFFFFFFFFu, f[1], 8 * l + 4);
#pragma unroll
                        for (int i = 0; i < 4; ++i) whole[i] = (i & 1 ? f10 : f00) * p0[i] + (i & 1 ? f11 : f01) * p1[i];
                    } else {
                        const int both[2] = {static_cast<int>(v[0]), static_cast<int>(v[1])};
                        mma_bytes(whole, a, both);
                        const int f0 = __shfl_sync(0xFFFFFFFFu, f[0], 8 * l), f1 = __shfl_sync(0xFFFFFFFFu, f[0], 8 * l + 4);
#pragma unroll
                        for (int i = 0; i < 4; ++i) whole[i] *= i & 1 ? f1 : f0;
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) acc[g][i] = fmaf((i & 1 ? u1 : u0) * (i < 2 ? s0 : s1), static_cast<float>(whole[i]), acc[g][i]);
                    if constexpr (kQ8Min<F>) {
                        int m[2];
                        Span::mins(b, g, m);
                        const float least = -Span::unit_min(b), least0 = __shfl_sync(0xFFFFFFFFu, least, 8 * l), least1 = __shfl_sync(0xFFFFFFFFu, least, 8 * l + 4);
                        const int m00 = __shfl_sync(0xFFFFFFFFu, m[0], 8 * l), m01 = __shfl_sync(0xFFFFFFFFu, m[1], 8 * l);
                        const int m10 = __shfl_sync(0xFFFFFFFFu, m[0], 8 * l + 4), m11 = __shfl_sync(0xFFFFFFFFu, m[1], 8 * l + 4);
                        int sums[4];   // of the codes: [row][first 16, last 16], the four threads of a row together
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            sums[i] = DP4A(0x01010101, a[(i >> 1) + 2 * (i & 1)], 0);
                            sums[i] += __shfl_xor_sync(0xFFFFFFFFu, sums[i], 1), sums[i] += __shfl_xor_sync(0xFFFFFFFFu, sums[i], 2);
                        }
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int lower = (i & 1 ? m10 : m00) * sums[2 * (i >> 1)] + (i & 1 ? m11 : m01) * sums[2 * (i >> 1) + 1];
                            acc[g][i] = fmaf((i & 1 ? least1 : least0) * (i < 2 ? s0 : s1), static_cast<float>(lower), acc[g][i]);
                        }
                    }
                }
                __syncthreads();   // the span is read before the next is stored
            }
#pragma unroll
            for (int g = 0; g < 8; ++g, ++chain) {   // chain 8 j + g joins: neighbours add up as soon as both are there
                bool carry = true;
#pragma unroll
                for (int level = 0; level < 6; ++level) {
                    const bool there = (chain >> level) & 1;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (carry && there) acc[g][i] = tree[level][i] + acc[g][i];
                        else if (carry) tree[level][i] = acc[g][i];
                    }
                    carry = carry && there;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) quarter[q][i] = tree[5][i];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (const int o = first + 2 * l + (i & 1), r = col + (i < 2 ? 0 : 8); o < n_out && r < rows)
            out[static_cast<int64_t>(r) * ld_out + o] = (quarter[0][i] + quarter[1][i]) + (quarter[2][i] + quarter[3][i]);
}

inline constexpr int kQ8FewRows = 16;   ///< rows of activations q8_few_kernel takes in one pass over the weights

/// 16 bytes from device memory to shared memory, not through a register; the copies since the last commit() are a group, and
/// wait_but_last() returns when every group but the last one has arrived.
ROW_FN void copy16(uint32_t to, const void* from) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(to), "l"(from) : "memory");
#endif
}
ROW_FN void commit_copies() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
ROW_FN void wait_but_last() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 1;" ::: "memory");
#endif
}

/// Block b of 128 threads: the weight rows 16 b to 16 b + 15 with the first `rows` (at most 8 G) rows of activations on the
/// int8 tensor cores, with the bits of q8_chain_kernel, for cards that copy to shared memory without a register (RTX 30). The
/// weights are the product's 16 rows and the activations its 8 columns a group of G, so a thread decodes its quarter of a
/// group of two weight rows and has their units, factors and minima itself; a type's minima are one more product, of
/// the minima as bytes with the codes. Warp q has the spans of the chains' quarter q alone (s mod 16 in 4 q to 4 q + 3, one
/// s mod 16 after the other), so no warp waits for another: it copies the next span's 16 rows into its own two places in
/// shared memory while it works on this one, as llama.cpp's mul_mat_q_few does (ggml-cuda/mmq-few.cu, b13708; Copyright (c)
/// 2023-2026 The ggml authors, MIT licence: see THIRD_PARTY_LICENSES), and reads the next span's codes (Q8Codes::quarters)
/// and steps, eight wide loads a group of rows, while this one's sums settle. A third place for the copies was slower.
/// With 16-bit codes a group is two products into one integer: that of the high bytes, times 256, then that of the low ones.
/// Three such blocks with one group of rows find registers on a processor, at 168 a thread: with 170 it held two, and Q5_K took 1.4 times
/// as long on an RTX 3060.
template <QuantFormat F, int G, class Codes>
__global__ void __launch_bounds__(128, G == 1 && std::is_same_v<Codes, Q16Codes> ? 3 : 1) q8_few_kernel(const uint8_t* __restrict__ w, int64_t row_bytes, int n_out, int n_in, Codes x, const uint16_t* __restrict__ table,
                                                    float* __restrict__ out, int64_t ld_out, int rows) {
    using Span = Q8Span<F>;
    constexpr bool kFine = std::is_same_v<Codes, Q16Codes>;
    constexpr int kParts = kFine ? 2 : 1;   // of a code: a span is 256 high bytes, then 256 low ones
    constexpr int kBytes = kQ8Bytes<F>;
    constexpr int kWide = (kBytes + 14 + 15) / 16, kStride = kWide | 1;   // a span at any even address; the rows begin in different banks
    constexpr int kCopies = 16 * kWide, kLoads = (kCopies + 31) / 32;
    __shared__ uint4 ring[4][2][16][kStride];
    __shared__ float parts[4][32][4 * G];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, l = lane & 3, col = lane >> 2, spans = n_in / kSpan;
    const int first = static_cast<int>(blockIdx.x) * 16;
    const auto at = [=](int i) { return reinterpret_cast<uintptr_t>(w) + static_cast<uintptr_t>(min(first + i, n_out - 1)) * static_cast<uintptr_t>(row_bytes); };
    const auto copy = [&](int place, int sp) {
#pragma unroll
        for (int i = 0; i < kLoads; ++i)
            if (const int c = lane + 32 * i; c < kCopies) {
                const uintptr_t p = at(c / kWide) + static_cast<uintptr_t>(sp) * kBytes;
                if (16 * (c % kWide) < static_cast<int>(p & 15u) + kBytes)
                    copy16(static_cast<uint32_t>(__cvta_generic_to_shared(&ring[warp][place][c / kWide][c % kWide])), reinterpret_cast<const void*>((p & ~uintptr_t{15}) + 16 * (c % kWide)));
            }
    };
    const uint32_t start[2] = {static_cast<uint32_t>(at(col)), static_cast<uint32_t>(at(col + 8))};   // weight rows col and col + 8 of the block are this thread's
    // the rows of activations: row `col` of group c for the product, rows 2 l and 2 l + 1 for the places; one that is not there reads the last
    const uint4* code_row[G];
    const float4* step_row[G][2];
#pragma unroll
    for (int c = 0; c < G; ++c) {
        code_row[c] = reinterpret_cast<const uint4*>(x.quarters + static_cast<int64_t>(min(8 * c + col, rows - 1)) * kParts * n_in) + 4 * l;
#pragma unroll
        for (int k = 0; k < 2; ++k) step_row[c][k] = reinterpret_cast<const float4*>(x.d + static_cast<int64_t>(min(8 * c + 2 * l + k, rows - 1)) * (n_in / kGroup));
    }
    // a span's codes and steps for this thread: eight wide loads a group of rows
    uint4 codes[G][kParts][4];
    float4 steps[G][2][2];
    const auto read = [&](int sp) {
#pragma unroll
        for (int c = 0; c < G; ++c) {
#pragma unroll
            for (int q = 0; q < kParts; ++q)
#pragma unroll
                for (int p = 0; p < 4; ++p) codes[c][q][p] = code_row[c][(sp * kParts + q) * (kSpan / 16) + p];
#pragma unroll
            for (int k = 0; k < 2; ++k)
#pragma unroll
                for (int h = 0; h < 2; ++h) steps[c][k][h] = step_row[c][k][sp * (kSpan / kGroup / 4) + h];
        }
    };
    // the warp's spans in their order: those of s mod 16 = 4 warp + j ascending, j = 0 to 3; j = 4 after the last
    const auto after = [=](int& j, int& sp) {
        sp += 16;
        while (j < 4 && sp >= spans) ++j, sp = 4 * warp + j;
    };
    int j = 0, sp = 4 * warp - 16;
    after(j, sp);
    if (j < 4) copy(0, sp), read(sp);
    commit_copies();
    int then_j = j, then = sp;   // the span after this one
    after(then_j, then);
    // places: weight rows col (0, 1) and col + 8 (2, 3), rows of activations 2 l (0, 2) and 2 l + 1 (1, 3) of the group
    float acc[8][G][4] = {}, chains[4][G][4] = {};
#pragma unroll 1
    for (int place = 0; j < 4; place ^= 1) {
        if (then_j < 4) copy(place ^ 1, then);
        commit_copies();
        wait_but_last();
        __syncwarp();
        const uint8_t* b[2];
#pragma unroll
        for (int m = 0; m < 2; ++m) b[m] = reinterpret_cast<const uint8_t*>(ring[warp][place][col + 8 * m]) + ((start[m] + static_cast<uint32_t>(sp) * kBytes) & 15u);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint32_t v[2][2];
            int f[2][2], least[2][2] = {};
            float unit[2], unit_min[2] = {};
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                q8_pair<F>(b[m], table, g, l, v[m], f[m]);
                unit[m] = q8_unit<F>(b[m], g);
                if constexpr (kQ8Min<F>) Span::mins(b[m], g, least[m]), unit_min[m] = -Span::unit_min(b[m]);
            }
            const int a[4] = {static_cast<int>(v[0][0]), static_cast<int>(v[1][0]), static_cast<int>(v[0][1]), static_cast<int>(v[1][1])};
#pragma unroll
            for (int c = 0; c < G; ++c) {
                int of[kParts][2];
#pragma unroll
                for (int q = 0; q < kParts; ++q) {
                    const uint4 pair = codes[c][q][g >> 1];
                    of[q][0] = static_cast<int>(g & 1 ? pair.z : pair.x), of[q][1] = static_cast<int>(g & 1 ? pair.w : pair.y);
                }
                const auto product = [&](int (&sum)[4], const int (&by)[4]) {
                    mma_bytes(sum, by, of[0]);
                    if constexpr (kFine) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) sum[i] <<= 8;
                        mma_bytes(sum, by, of[1]);
                    }
                };
                const float4 d0 = steps[c][0][g >> 2], d1 = steps[c][1][g >> 2];
                const float d[2] = {(g & 3) == 0 ? d0.x : (g & 3) == 1 ? d0.y : (g & 3) == 2 ? d0.z : d0.w, (g & 3) == 0 ? d1.x : (g & 3) == 1 ? d1.y : (g & 3) == 2 ? d1.z : d1.w};
                float whole[4];
                if constexpr (Span::kHalves) {   // a factor for each 16 values: two products
                    const int low[4] = {a[0], a[1], 0, 0}, high[4] = {0, 0, a[2], a[3]};
                    int p0[4] = {}, p1[4] = {};
                    product(p0, low), product(p1, high);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int f0 = f[i >> 1][0], f1 = f[i >> 1][1];
                        if constexpr (kFine) whole[i] = fmaf(static_cast<float>(f1), static_cast<float>(p1[i]), static_cast<float>(f0) * static_cast<float>(p0[i]));
                        else whole[i] = static_cast<float>(f0 * p0[i] + f1 * p1[i]);
                    }
                } else {
                    int p0[4] = {};
                    product(p0, a);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if constexpr (kFine) whole[i] = static_cast<float>(f[i >> 1][0]) * static_cast<float>(p0[i]);
                        else whole[i] = static_cast<float>(f[i >> 1][0] * p0[i]);
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[g][c][i] = fmaf(unit[i >> 1] * d[i & 1], whole[i], acc[g][c][i]);
                if constexpr (kQ8Min<F>) {
                    const int lowest[4] = {least[0][0] * 0x01010101, least[1][0] * 0x01010101, least[0][1] * 0x01010101, least[1][1] * 0x01010101};
                    int lower[4] = {};
                    product(lower, lowest);
#pragma unroll
                    for (int i = 0; i < 4; ++i) acc[g][c][i] = fmaf(unit_min[i >> 1] * d[i & 1], static_cast<float>(lower[i]), acc[g][c][i]);
                }
            }
        }
        if (then_j < 4) read(then);   // the next span's, while this one's sums settle
        __syncwarp();   // the place is read before another span is copied there
        if (then_j != j) {   // the eight chains of this s mod 16 are whole: neighbours add up
#pragma unroll
            for (int c = 0; c < G; ++c)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float sum = ((acc[0][c][i] + acc[1][c][i]) + (acc[2][c][i] + acc[3][c][i])) + ((acc[4][c][i] + acc[5][c][i]) + (acc[6][c][i] + acc[7][c][i]));
#pragma unroll
                    for (int k = 0; k < 4; ++k) chains[k][c][i] = j == k ? sum : chains[k][c][i];
#pragma unroll
                    for (int g = 0; g < 8; ++g) acc[g][c][i] = 0.0f;
                }
        }
        j = then_j, sp = then;
        after(then_j, then);
    }
#pragma unroll
    for (int c = 0; c < G; ++c)
#pragma unroll
        for (int i = 0; i < 4; ++i) parts[warp][lane][4 * c + i] = (chains[0][c][i] + chains[1][c][i]) + (chains[2][c][i] + chains[3][c][i]);
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int c = 0; c < G; ++c)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (const int o = first + col + (i < 2 ? 0 : 8), r = 8 * c + 2 * l + (i & 1); o < n_out && r < rows)
                out[static_cast<int64_t>(r) * ld_out + o] = (parts[0][lane][4 * c + i] + parts[1][lane][4 * c + i]) + (parts[2][lane][4 * c + i] + parts[3][lane][4 * c + i]);
}

/// A table's entries in device memory, for the types that read a table (IQ1_S, IQ1_M).
template <QuantFormat F>
__global__ void q8_table_kernel(uint16_t* table) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < Packed<F>::kEntries) table[i] = Packed<F>::entry(i);
}

}  // namespace basalt::oldgpu::row
