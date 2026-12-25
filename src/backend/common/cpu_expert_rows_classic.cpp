// src/backend/common/cpu_expert_rows_classic.cpp - AVX2 rows of the types with blocks of 32 weights.
#if defined(__x86_64__) || defined(_M_X64)
#include "backend/common/cpu_expert_rows.hpp"

namespace basalt::backend::common {
namespace {

constexpr NibbleFloats kQ4Signed({-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7});
constexpr NibbleFloats kQ4Unsigned({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15});

inline __m256 i8_ps(__m128i low8) { return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(low8)); }

inline void group_i8(__m128i a, __m128i b, __m256 scale, Group& g) {
    g.v[0] = _mm256_mul_ps(i8_ps(a), scale);
    g.v[1] = _mm256_mul_ps(i8_ps(_mm_srli_si128(a, 8)), scale);
    g.v[2] = _mm256_mul_ps(i8_ps(b), scale);
    g.v[3] = _mm256_mul_ps(i8_ps(_mm_srli_si128(b, 8)), scale);
}

/// split_nibbles in fewer instructions of twice the width: faster on Zen 2 and 3, slower on Zen+.
inline __m256i blend_nibbles(const uint8_t* q) {
    const __m256i b = _mm256_broadcastsi128_si256(load16(q));
    return _mm256_and_si256(_mm256_blend_epi32(b, _mm256_srli_epi16(b, 4), 0xF0), _mm256_set1_epi8(0x0F));
}

struct Q4_0Dec {
    static constexpr int kElems = 32, kBytes = 18;
    static constexpr bool kUnpacked = true;
    using Block = BlockScale;
    static inline void group(const NoTables&, const Block& k, const uint8_t* blk, int, Group& g) {
        unpack_floats(blend_nibbles(blk + 2), kQ4Signed, g);
        scale_group(k.d, g);
    }
};

/// A block's scale and minimum: codes to weights in one rounding.
struct ScaleMin {
    __m256 d, m;
    ScaleMin(const NoTables&, const uint8_t* blk)
        : d(_mm256_set1_ps(half_to_f32(u16(blk)))), m(_mm256_set1_ps(half_to_f32(u16(blk + 2)))) {}
    void apply(Group& g) const {
        four([&](int l) { g.v[l] = _mm256_fmadd_ps(d, g.v[l], m); });
    }
};

struct Q4_1Dec {
    static constexpr int kElems = 32, kBytes = 20;
    static constexpr bool kUnpacked = true;
    using Block = ScaleMin;
    static inline void group(const NoTables&, const Block& k, const uint8_t* blk, int, Group& g) {
        unpack_floats(blend_nibbles(blk + 4), kQ4Unsigned, g);
        k.apply(g);
    }
};

/// The five-bit codes of a block: `bits` holds the fifth bits, four bytes, and then the nibbles.
inline __m256i five_bit_codes(const uint8_t* bits) {
    const __m256i order = _mm256_setr_epi64x(0, 0x0101010101010101ll, 0x0202020202020202ll, 0x0303030303030303ll);
    const __m256i bit = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ull));
    const __m256i h = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(u32(bits))), order);
    const __m256i top = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(h, bit), bit), _mm256_set1_epi8(0x10));
    return _mm256_or_si256(blend_nibbles(bits + 4), top);
}

struct Q5_0Dec {
    static constexpr int kElems = 32, kBytes = 22;
    static constexpr bool kUnpacked = true;
    using Block = BlockScale;
    static inline void group(const NoTables&, const Block& k, const uint8_t* blk, int, Group& g) {
        byte_floats(five_bit_codes(blk + 2), code_offset(16), g);
        scale_group(k.d, g);
    }
};

struct Q5_1Dec {
    static constexpr int kElems = 32, kBytes = 24;
    static constexpr bool kUnpacked = true;
    using Block = ScaleMin;
    static inline void group(const NoTables&, const Block& k, const uint8_t* blk, int, Group& g) {
        byte_floats(five_bit_codes(blk + 4), code_offset(0), g);
        k.apply(g);
    }
};

struct Q8_0Dec {
    static constexpr int kElems = 32, kBytes = 34;
    using Block = BlockScale;
    static inline void group(const NoTables&, const Block& k, const uint8_t* blk, int, Group& g) {
        group_i8(load16(blk + 2), load16(blk + 18), k.d, g);
    }
};

}  // namespace

bool cpu_expert_rows_classic(QuantFormat fmt, const RowJob& job) {
    switch (fmt) {
        case QuantFormat::Q4_0: return rows_impl<Q4_0Dec>(NoTables{}, job);
        case QuantFormat::Q4_1: return rows_impl<Q4_1Dec>(NoTables{}, job);
        case QuantFormat::Q5_0: return rows_impl<Q5_0Dec>(NoTables{}, job);
        case QuantFormat::Q5_1: return rows_impl<Q5_1Dec>(NoTables{}, job);
        case QuantFormat::Q8_0: return rows_impl<Q8_0Dec>(NoTables{}, job);
        default: return false;
    }
}

}  // namespace basalt::backend::common
#endif
