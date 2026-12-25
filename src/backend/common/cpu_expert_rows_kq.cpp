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
    __m256i raw = load32(q + static_cast<size_t>(i >> 1) * 32);
    if (i & 1) raw = _mm256_srli_epi16(raw, 4);
    return _mm256_and_si256(raw, _mm256_set1_epi8(0x0F));
}

struct Q4_KDec {
    static constexpr int kElems = 256, kBytes = 144;
    static constexpr bool kUnpacked = true;
    using Block = SixBitScales;
    static inline void group(const NoTables&, const Block& k, const uint8_t* blk, int i, Group& g) {
        unpack_floats(low_nibbles(blk + 16, i), kQ4Unsigned, g);
        k.apply(i, g);
    }
};

struct Q5_KDec {
    static constexpr int kElems = 256, kBytes = 176;
    static constexpr bool kUnpacked = true;
    struct Block : SixBitScales {
        __m256i high;   // bit i of a byte is the fifth bit of an element of group i
        Block(const NoTables& t, const uint8_t* blk) : SixBitScales(t, blk), high(load32(blk + 16)) {}
    };
    static inline void group(const NoTables&, const Block& k, const uint8_t* blk, int i, Group& g) {
        const __m256i bit = _mm256_set1_epi8(static_cast<char>(1 << i));
        const __m256i set = _mm256_cmpeq_epi8(_mm256_and_si256(k.high, bit), bit);
        const __m256i top = _mm256_and_si256(set, _mm256_set1_epi8(0x10));
        byte_floats(_mm256_or_si256(low_nibbles(blk + 48, i), top), code_offset(0), g);
        k.apply(i, g);
    }
};

/// d times 16 signed bytes.
inline void scale_bytes(float d, __m128i s, float* out) {
    const __m256 dv = _mm256_set1_ps(d);
    _mm256_store_ps(out, _mm256_mul_ps(dv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s))));
    _mm256_store_ps(out + 8, _mm256_mul_ps(dv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(s, 8)))));
}

struct Q6_KDec {
    static constexpr int kElems = 256, kBytes = 210;
    static constexpr bool kUnpacked = true;
    struct Block {
        alignas(32) float scale[16];
        Block(const NoTables&, const uint8_t* blk) { scale_bytes(half_to_f32(u16(blk + 208)), load16(blk + 192), scale); }
    };
    static inline void group(const NoTables&, const Block& k, const uint8_t* blk, int i, Group& g) {
        // Half a block is 64 bytes with the low four bits of its elements, two groups in their low nibbles and two in their
        // high ones; 32 bytes further on hold two more bits for each of the four groups.
        const size_t half = static_cast<size_t>(i >> 2);
        __m256i low = load32(blk + half * 64 + static_cast<size_t>(i & 1) * 32);
        __m256i top = load32(blk + 128 + half * 32);
        switch (i & 3) {
            case 0: top = _mm256_slli_epi16(top, 4); break;
            case 1: top = _mm256_slli_epi16(top, 2); break;
            case 2: low = _mm256_srli_epi16(low, 4); break;
            default: low = _mm256_srli_epi16(low, 4); top = _mm256_srli_epi16(top, 2); break;
        }
        low = _mm256_and_si256(low, _mm256_set1_epi8(0x0F));
        top = _mm256_and_si256(top, _mm256_set1_epi8(0x30));
        byte_floats(_mm256_or_si256(low, top), code_offset(32), g);
        scale_group(lane_scales(k.scale + 2 * i), g);
    }
};

/// The two-bit codes of group i as the low bits of 32 bytes: 32 bytes hold four groups.
inline __m256i two_bits(const uint8_t* q, int i) {
    return _mm256_srli_epi16(load32(q + static_cast<size_t>(i >> 2) * 32), 2 * (i & 3));
}

struct Q3_KDec {
    static constexpr int kElems = 256, kBytes = 110;
    static constexpr bool kUnpacked = true;
    struct Block {
        alignas(32) float scale[16];
        __m256i high;   // bit i of a byte is the third bit of an element of group i
        Block(const NoTables&, const uint8_t* blk) : high(load32(blk)) {
            // Six bits each less 32: the low nibbles of eight bytes, their high ones, then four bytes with the upper pairs.
            const __m128i low = load8(blk + 96);
            const __m128i nibbles = _mm_and_si128(_mm_unpacklo_epi64(low, _mm_srli_epi16(low, 4)), _mm_set1_epi8(0x0F));
            const __m128i pairs = _mm_srlv_epi32(_mm_set1_epi32(static_cast<int>(u32(blk + 104))), _mm_setr_epi32(0, 2, 4, 6));
            const __m128i top = _mm_slli_epi16(_mm_and_si128(pairs, _mm_set1_epi8(3)), 4);
            scale_bytes(half_to_f32(u16(blk + 108)), _mm_sub_epi8(_mm_or_si128(nibbles, top), _mm_set1_epi8(32)), scale);
        }
    };
    static inline void group(const NoTables&, const Block& k, const uint8_t* blk, int i, Group& g) {
        const __m256i bit = _mm256_set1_epi8(static_cast<char>(1 << i));
        const __m256i set = _mm256_cmpeq_epi8(_mm256_and_si256(k.high, bit), bit);
        const __m256i low = _mm256_and_si256(two_bits(blk + 32, i), _mm256_set1_epi8(3));
        byte_floats(_mm256_or_si256(low, _mm256_and_si256(set, _mm256_set1_epi8(4))), code_offset(4), g);
        scale_group(lane_scales(k.scale + 2 * i), g);
    }
};

struct Q2_KDec {
    static constexpr int kElems = 256, kBytes = 84;
    static constexpr bool kUnpacked = true;
    struct Block {
        alignas(32) float scale[16], minv[16];
        Block(const NoTables&, const uint8_t* blk) {
            const __m128i b = load16(blk), low = _mm_set1_epi8(0x0F);
            scale_bytes(half_to_f32(u16(blk + 80)), _mm_and_si128(b, low), scale);
            scale_bytes(half_to_f32(u16(blk + 82)), _mm_and_si128(_mm_srli_epi16(b, 4), low), minv);
        }
        /// The four weights of each half of group i, a half in each lane.
        __m256 weights(int i) const {
            const __m256 codes = _mm256_setr_ps(0, 1, 2, 3, 0, 1, 2, 3);
            return _mm256_fmsub_ps(lane_scales(scale + 2 * i), codes, lane_scales(minv + 2 * i));
        }
    };
    static inline void group(const NoTables&, const Block& k, const uint8_t* blk, int i, Group& g) {
        // Each element picks its weight by the two low bits of a 32-bit lane; the bits above them do not matter.
        const __m256i codes = two_bits(blk + 16, i);
        const __m256i lo = _mm256_unpacklo_epi8(codes, codes), hi = _mm256_unpackhi_epi8(codes, codes);
        const __m256 w = k.weights(i);
        g.v[0] = _mm256_permutevar_ps(w, _mm256_unpacklo_epi16(lo, lo));
        g.v[1] = _mm256_permutevar_ps(w, _mm256_unpackhi_epi16(lo, lo));
        g.v[2] = _mm256_permutevar_ps(w, _mm256_unpacklo_epi16(hi, hi));
        g.v[3] = _mm256_permutevar_ps(w, _mm256_unpackhi_epi16(hi, hi));
    }
};

}  // namespace

bool cpu_expert_rows_kq(QuantFormat fmt, const RowJob& job) {
    switch (fmt) {
        case QuantFormat::Q2_K: return rows_impl<Q2_KDec>(NoTables{}, job);
        case QuantFormat::Q3_K: return rows_impl<Q3_KDec>(NoTables{}, job);
        case QuantFormat::Q4_K: return rows_impl<Q4_KDec>(NoTables{}, job);
        case QuantFormat::Q5_K: return rows_impl<Q5_KDec>(NoTables{}, job);
        case QuantFormat::Q6_K: return rows_impl<Q6_KDec>(NoTables{}, job);
        default: return false;
    }
}

}  // namespace basalt::backend::common
#endif
