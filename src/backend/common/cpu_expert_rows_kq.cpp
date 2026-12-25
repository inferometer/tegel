// src/backend/common/cpu_expert_rows_kq.cpp - AVX2 rows of the K types.
#if defined(__x86_64__) || defined(_M_X64)
#include "backend/common/cpu_expert_rows.hpp"

namespace basalt::backend::common {
namespace {

constexpr NibbleFloats kQ4Unsigned({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15});

/// d * scale and dmin * minimum of Q4_K's and Q5_K's eight groups, from the 16 bytes both types begin with.
struct SixBitScales {
    alignas(32) float scale[8], minv[8];
    SixBitScales(const NoTables&, const uint8_t* blk) {
        // Six bits each: the first four in place, the last four from a nibble and the top bits of the first.
        const uint32_t a = u32(blk + 4), b = u32(blk + 8), c = u32(blk + 12);
        const auto six = [](uint32_t first, uint32_t nibbles) {
            const uint32_t last = (nibbles & 0x0F0F0F0Fu) | ((first >> 2) & 0x30303030u);
            return (first & 0x3F3F3F3Fu) | (static_cast<uint64_t>(last) << 32);
        };
        _mm256_store_ps(scale, _mm256_mul_ps(_mm256_set1_ps(half_to_f32(u16(blk))), bytes_ps(six(a, c))));
        _mm256_store_ps(minv, _mm256_mul_ps(_mm256_set1_ps(half_to_f32(u16(blk + 2))), bytes_ps(six(b, c >> 4))));
    }
    /// Codes to weights, one rounding.
    void apply(int i, Group& g) const {
        const __m256 s = _mm256_broadcast_ss(&scale[i]), m = _mm256_broadcast_ss(&minv[i]);
        four([&](int l) { g.v[l] = _mm256_fmsub_ps(s, g.v[l], m); });
    }
};

/// The four bits of group i that Q4_K and Q5_K keep in bytes shared by two groups.
inline __m256i low_nibbles(const uint8_t* q, int i) {
    __m256i raw = spread_bytes(q + static_cast<size_t>(i >> 1) * 32);
    if (i & 1) raw = _mm256_srli_epi16(raw, 4);
    return _mm256_and_si256(raw, _mm256_set1_epi8(0x0F));
}

struct Q4_KDec {
    static constexpr int kElems = 256, kBytes = 144;
    using Block = SixBitScales;
    static inline void group(const NoTables&, const Block& k, const uint8_t* blk, int i, Group& g) {
        nibble_floats(low_nibbles(blk + 16, i), kQ4Unsigned, g);
        k.apply(i, g);
    }
};

struct Q5_KDec {
    static constexpr int kElems = 256, kBytes = 176;
    struct Block : SixBitScales {
        __m256i high;   // bit i of a byte is the fifth bit of an element of group i
        Block(const NoTables& t, const uint8_t* blk) : SixBitScales(t, blk), high(spread_bytes(blk + 16)) {}
    };
    static inline void group(const NoTables&, const Block& k, const uint8_t* blk, int i, Group& g) {
        const __m256i bit = _mm256_set1_epi8(static_cast<char>(1 << i));
        const __m256i set = _mm256_cmpeq_epi8(_mm256_and_si256(k.high, bit), bit);
        const __m256i top = _mm256_and_si256(set, _mm256_set1_epi8(0x10));
        byte_floats(_mm256_or_si256(low_nibbles(blk + 48, i), top), code_offset(0), g);
        k.apply(i, g);
    }
};

}  // namespace

bool cpu_expert_rows_kq(QuantFormat fmt, const RowJob& job) {
    switch (fmt) {
        case QuantFormat::Q4_K: return rows_impl<Q4_KDec>(NoTables{}, job);
        case QuantFormat::Q5_K: return rows_impl<Q5_KDec>(NoTables{}, job);
        default: return false;
    }
}

}  // namespace basalt::backend::common
#endif
