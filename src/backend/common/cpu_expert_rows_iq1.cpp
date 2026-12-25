// src/backend/common/cpu_expert_rows_iq1.cpp - AVX2 rows of IQ1_S and IQ1_M.
#include "backend/common/lowbit_decode.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include "backend/common/cpu_expert_rows.hpp"

namespace basalt::backend::common {
namespace {

/// The codebook with a byte an element, the value plus one.
struct Iq1Codes {
    uint64_t eight[2048];
    Iq1Codes() {
        static_assert(sizeof(iq1s_grid) == sizeof eight);
        for (size_t i = 0; i < 2048; ++i) {
            eight[i] = 0;
            for (uint32_t j = 0; j < 64; j += 8)
                eight[i] |= static_cast<uint64_t>(static_cast<int8_t>(iq1s_grid[i] >> j) + 1) << j;
        }
    }
};

/// Built on first use: this file runs nothing before the engine's CPU check.
inline const Iq1Codes& codes() {
    static const Iq1Codes t;
    return t;
}

/// (2 k + 1) (value + 1/8) for the codes 0, 1 and 2, in both lanes; from entry 8 on (2 k + 1) (value - 1/8).
struct Steps {
    alignas(32) float v[16][8];
    constexpr Steps() : v{} {
        static_assert(IQ1S_DELTA == 0.125f && IQ1M_DELTA == 0.125f);
        for (int k = 0; k < 16; ++k)
            for (int j = 0; j < 8; ++j)
                v[k][j] = static_cast<float>(2 * (k & 7) + 1) * (static_cast<float>((j & 3) - 1) + (k < 8 ? 0.125f : -0.125f));
    }
};
constexpr Steps kSteps;

/// The codebook indices of a block, four 16-bit ones for each group: `low` holds their low bytes and `high` the rest.
struct Indices {
    alignas(16) uint64_t of[8];
    Indices(__m256i low, __m256i high) {
        const __m256i a = _mm256_unpacklo_epi8(low, high), b = _mm256_unpackhi_epi8(low, high);
        auto* to = reinterpret_cast<__m128i*>(of);
        _mm_store_si128(to, _mm256_castsi256_si128(a));
        _mm_store_si128(to + 1, _mm256_castsi256_si128(b));
        _mm_store_si128(to + 2, _mm256_extracti128_si256(a, 1));
        _mm_store_si128(to + 3, _mm256_extracti128_si256(b, 1));
    }
};

/// Elements 8 l to 8 l + 7 of a group: each picks its weight by the low bits of a 32-bit lane.
inline __m256 pick(const Iq1Codes& t, uint64_t indices, int l, __m256 weights) {
    const uint64_t& eight = t.eight[(indices >> (16 * l)) & 0x7FFu];
    return _mm256_permutevar_ps(weights, _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(&eight))));
}

struct IQ1_SDec {
    static constexpr int kElems = 256, kBytes = 50;
    static constexpr bool kRolled = true;
    struct Block : BlockScale, Indices {
        Block(const Iq1Codes& t, const uint8_t* blk) : BlockScale(t, blk), Indices(load32(blk + 2), high(load16(blk + 34))) {}
        /// Four times three bits of each 16-bit word, one to a byte.
        static __m256i high(__m128i words) {
            __m256i x = _mm256_cvtepu16_epi32(words);
            x = _mm256_and_si256(_mm256_or_si256(x, _mm256_slli_epi32(x, 10)), _mm256_set1_epi32(0x003F003F));
            return _mm256_and_si256(_mm256_or_si256(x, _mm256_slli_epi32(x, 5)), _mm256_set1_epi32(0x07070707));
        }
    };
    static inline void group(const Iq1Codes& t, const Block& k, const uint8_t* blk, int i, Group& g) {
        const __m256 weights = _mm256_mul_ps(k.d, _mm256_load_ps(kSteps.v[blk[35 + 2 * i] >> 4]));
        four([&](int l) { g.v[l] = pick(t, k.of[i], l, weights); });
    }
};

struct IQ1_MDec {
    static constexpr int kElems = 256, kBytes = 56;
    static constexpr bool kRolled = true;
    struct Block : BlockScale, Indices {
        Block(const Iq1Codes&, const uint8_t* blk)
            : BlockScale(scale(u64(blk + 48))), Indices(load32(blk), high(load16(blk + 32))) {}
        /// The block's scale has a nibble at the top of each of the last four 16-bit words.
        static uint16_t scale(uint64_t s) {
            return static_cast<uint16_t>(((s >> 12) & 0xFu) | ((s >> 24) & 0xF0u) | ((s >> 36) & 0xF00u) | ((s >> 48) & 0xF000u));
        }
        /// The nibbles of 16 bytes: three bits of an index, then the sign of its eighth.
        static __m256i high(__m128i bytes) {
            const __m256i b = _mm256_cvtepu8_epi16(bytes);
            return _mm256_and_si256(_mm256_or_si256(b, _mm256_slli_epi16(b, 4)), _mm256_set1_epi8(0x0F));
        }
    };
    static inline void group(const Iq1Codes& t, const Block& k, const uint8_t* blk, int i, Group& g) {
        const uint32_t sc = static_cast<uint32_t>(u16(blk + 48 + 2 * (i >> 1))) >> (6 * (i & 1));
        const float* const steps[2] = {kSteps.v[sc & 7u], kSteps.v[(sc >> 3) & 7u]};
        four([&](int l) {
            const float* step = steps[l >> 1] + ((k.of[i] >> (16 * l + 5)) & 64u);   // eight entries on for the minus
            g.v[l] = pick(t, k.of[i], l, _mm256_mul_ps(k.d, _mm256_load_ps(step)));
        });
    }
};

}  // namespace

bool cpu_expert_rows_iq1(QuantFormat fmt, const RowJob& job) {
    switch (fmt) {
        case QuantFormat::IQ1_S: return rows_impl<IQ1_SDec>(codes(), job);
        case QuantFormat::IQ1_M: return rows_impl<IQ1_MDec>(codes(), job);
        default: return false;
    }
}

}  // namespace basalt::backend::common
#endif
