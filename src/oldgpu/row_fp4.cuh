// src/oldgpu/row_fp4.cuh - row_block.cuh's types with E2M1 codes.  NVFP4: blocks of 64 values, a scale (unsigned E4M3) for
// each 16 and then their codes, values 0 to 7 in the low nibbles of eight bytes and 8 to 15 in the high ones.  MXFP4: blocks
// of 32, a scale 2^(e - 127) and then the codes, values 0 to 15 in the low nibbles.
#pragma once

#include "oldgpu/row_block.cuh"

namespace basalt::oldgpu::row {

/// The bytes 64 + 2 v under a set top bit for the four E2M1 codes v in the low half of c; `other` is c with the sign bits
/// inverted.  Each table gives ones where the other gives the value.
ROW_FN uint32_t e2m1_bytes(uint32_t c, uint32_t other) { return permuted(0xC3C2C1C0u, 0xCCC8C6C4u, c) & permuted(0xBDBEBFC0u, 0xB4B8BABCu, other); }

struct WordOfCodes {
    static constexpr int kEntries = 1;
    static constexpr bool kWords = false;
    ROW_FN static uint16_t entry(int) { return 0; }
    ROW_FN static float unit_of(const uint8_t*) { return 0.0f; }
    /// v = `scale` times the codes in the low nibbles of c's bytes, then those in the high ones.
    ROW_FN static void values(uint32_t c, float scale, float (&v)[8]) {
        const uint32_t other = c ^ 0x88888888u, q[2] = {e2m1_bytes(c, other), e2m1_bytes(c >> 16, other >> 16)};
        const float a = 64.0f * scale, d = -96.0f * scale;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = fmaf(a, unit(q[i >> 1], 2 * (i & 1)), d), v[4 + i] = fmaf(a, unit(q[i >> 1], 2 * (i & 1) + 1), d);
    }
};

template <>
struct Packed<QuantFormat::NVFP4> : WordOfCodes {
    static constexpr int kBytes = 144, kStep = 8, kAhead = 2;
    ROW_FN static int first(int l) { return 16 * (l >> 1) + 4 * (l & 1); }
    ROW_FN static void at(const uint8_t* b, float, const uint16_t*, int g, int l, float (&v)[8]) {
        const uint8_t* block = b + 36 * (g >> 1);
        // the scale's seven bits as a half are the scale over 2^8; its NaN code does not occur
        values(u32(block + 4 + 16 * (g & 1) + 4 * l), half((block[2 * (g & 1) + (l >> 1)] & 127u) << 7) * 256.0f, v);
    }
};

template <>
struct Packed<QuantFormat::MXFP4> : WordOfCodes {
    static constexpr int kBytes = 136, kStep = 16, kAhead = 2;
    ROW_FN static int first(int l) { return 4 * l; }
    /// b: the codes of eight blocks, then their scales.
    ROW_FN static void at(const uint8_t* b, float, const uint16_t*, int g, int l, float (&v)[8]) {
        values(u32(b + 16 * g + 4 * l), *reinterpret_cast<const float*>(b + 128 + 4 * g), v);
    }
};
/// Eight threads take the blocks of a row's span, one each.
template <int M>
struct Copy<QuantFormat::MXFP4, M> {
    static constexpr int kRows = kBlockGroups * M, kStride = 11, kLoads = 2 * M;
    using Room = uint4[kRows][kStride];
    struct Words {
        uint32_t w[kLoads][8];   // the two aligned 16-byte words around a block
        uint32_t p[kLoads];
    };
    const uint8_t* from[kLoads];

    template <typename At>
    ROW_FN Copy(const At& at, int lane) {
#pragma unroll
        for (int i = 0; i < kLoads; ++i) from[i] = at(4 * i + (lane >> 3));
    }
    ROW_FN void load(Words& w, int off, int here) const {
        const int block = min(17 * static_cast<int>(threadIdx.x & 7), here - 17);
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const uintptr_t p = reinterpret_cast<uintptr_t>(from[i]) + off + block;
            const uint4 a = *reinterpret_cast<const uint4*>(p & ~uintptr_t{15}), b = *reinterpret_cast<const uint4*>((p + 16) & ~uintptr_t{15});
            const uint32_t both[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) w.w[i][j] = both[j];
            w.p[i] = static_cast<uint32_t>(p) & 15u;
        }
    }
    ROW_FN void store(const Words& w, int, int lane, Room& room) const {
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            // the block's bytes to the front: first the words, then the bytes
            const uint32_t p = w.p[i];
            uint32_t t[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) t[j] = w.w[i][j];
#pragma unroll
            for (int by = 2; by > 0; by >>= 1)
#pragma unroll
                for (int j = 0; j < 8; ++j) t[j] = (p & (4u * by)) != 0 && j + by < 8 ? t[j + by] : t[j];
#pragma unroll
            for (int j = 0; j < 5; ++j) t[j] = __funnelshift_rc(t[j], t[j + 1], 8 * (p & 3u));
            uint4 (&row)[kStride] = room[4 * i + (lane >> 3)];
            row[lane & 7] = make_uint4(__funnelshift_rc(t[0], t[1], 8), __funnelshift_rc(t[1], t[2], 8), __funnelshift_rc(t[2], t[3], 8), __funnelshift_rc(t[3], t[4], 8));
            reinterpret_cast<uint32_t*>(row + 8)[lane & 7] = (t[0] & 255u) << 23;
        }
    }
    ROW_FN static int begin(uint32_t) { return 0; }
};

}  // namespace basalt::oldgpu::row
