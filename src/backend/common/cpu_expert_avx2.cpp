// src/backend/common/cpu_expert_avx2.cpp - AVX2/AVX/F16C row kernels for the shared CPU expert engine.
//
// Built with the AVX2 ISA flags (cmake/backend_targets.cmake sets them on this source); the engine calls these only
// after its runtime probe succeeds. Every format decodes 32 weights at a time straight to FP32 and dots them against
// FP32 activations (no activation quantization) in the lane and reduction order of expert_math.hpp, so a row has the
// same bits as the scalar oracle and the cards' expert kernel. A row is decoded once and reused across up to two
// tokens; a token's output is independent of nt and of the thread count.
#include "backend/common/cpu_expert_kernels.hpp"
#include "backend/common/expert_math.hpp"
#include "backend/common/lowbit_decode.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

namespace basalt::backend::common {
namespace {

inline float half_to_f32(uint16_t h) {
    const __m128i hv = _mm_cvtsi32_si128(static_cast<int>(h));
    return _mm_cvtss_f32(_mm_cvtph_ps(hv));
}

inline __m128i load8(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, sizeof v);
    return _mm_cvtsi64_si128(static_cast<long long>(v));
}

inline __m128i load16(const uint8_t* p) {
    __m128i v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

inline uint16_t u16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

inline float hsum_ps(__m256 v) {
    __m128 res = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

/// The 32 weights of one group, in element order.
struct Group {
    __m256 v[4];
};

inline __m256 i8_ps(__m128i low8) { return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(low8)); }

inline void group_i8(__m128i a, __m128i b, __m256 scale, Group& g) {
    g.v[0] = _mm256_mul_ps(i8_ps(a), scale);
    g.v[1] = _mm256_mul_ps(i8_ps(_mm_srli_si128(a, 8)), scale);
    g.v[2] = _mm256_mul_ps(i8_ps(b), scale);
    g.v[3] = _mm256_mul_ps(i8_ps(_mm_srli_si128(b, 8)), scale);
}

/// Codebook entries and sign patterns widened to floats, so a decoder reads eight weights with one load.
struct Tables {
    alignas(32) float iq2xxs[256][8];
    alignas(32) float iq2xs[512][8];
    alignas(16) float iq3xxs[256][4];
    alignas(16) float iq3s[512][4];
    alignas(32) uint32_t sign[256][8];        // bit j of the index as the sign bit of lane j
    alignas(32) uint32_t even_sign[128][8];   // the same for the 7-bit indices of ksigns_iq2xs
    uint64_t spread1[256], spread2[256];      // the bits (pairs of bits) of the index, one per byte

    template <typename Grid, size_t N, size_t W>
    static void widen(const Grid (&grid)[N], float (&out)[N][W]) {
        for (size_t i = 0; i < N; ++i)
            for (size_t j = 0; j < W; ++j) out[i][j] = static_cast<float>((grid[i] >> (8 * j)) & 0xFFu);
    }
    Tables() {
        widen(iq2xxs_grid, iq2xxs);
        widen(iq2xs_grid, iq2xs);
        widen(iq3xxs_grid, iq3xxs);
        widen(iq3s_grid, iq3s);
        for (uint32_t i = 0; i < 256; ++i)
            for (uint32_t j = 0; j < 8; ++j) sign[i][j] = ((i >> j) & 1u) << 31;
        for (uint32_t i = 0; i < 256; ++i) {
            spread1[i] = spread2[i] = 0;
            for (uint32_t j = 0; j < 8; ++j) spread1[i] |= static_cast<uint64_t>((i >> j) & 1u) << (8 * j);
            for (uint32_t j = 0; j < 4; ++j) spread2[i] |= static_cast<uint64_t>((i >> (2 * j)) & 3u) << (8 * j);
        }
        for (uint32_t i = 0; i < 128; ++i) std::memcpy(even_sign[i], sign[ksigns_iq2xs[i]], sizeof even_sign[i]);
    }
};

/// Built on first use: this file runs nothing before the engine's CPU check.
inline const Tables& tables() {
    static const Tables t;
    return t;
}

/// A row `Bytes` long of a table, addressed by index * Bytes.
template <typename T>
inline const float* at_byte(const T* table, size_t offset) {
    return reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(table) + offset);
}

/// Sixteen small integers as the upper two bytes of their floats; the lower two are zero up to 8 significant bits.
struct NibbleFloats {
    alignas(16) uint8_t b2[16], b3[16];
    constexpr NibbleFloats(const int (&v)[16]) : b2{}, b3{} {
        for (int i = 0; i < 16; ++i) {
            const uint32_t u = std::bit_cast<uint32_t>(static_cast<float>(v[i]));
            b2[i] = static_cast<uint8_t>(u >> 16);
            b3[i] = static_cast<uint8_t>(u >> 24);
        }
    }
};
constexpr NibbleFloats kIq4Nl({-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113});
constexpr NibbleFloats kQ4Signed({-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7});
constexpr NibbleFloats kQ2Pairs({-1, 0, 1, 2, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0});
constexpr NibbleFloats kMxfp4Doubled({0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12});
constexpr NibbleFloats kQ4Unsigned({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15});

/// The floats of 32 nibble codes, one per byte in the order the unpacks below undo: four elements at a time,
/// 0 8 16 24 in the low lane and 4 12 20 28 in the high one.
inline void nibble_floats(__m256i codes, const NibbleFloats& t, Group& g) {
    const auto table = [](const uint8_t* p) {
        return _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(p)));
    };
    const __m256i b2 = _mm256_shuffle_epi8(table(t.b2), codes), b3 = _mm256_shuffle_epi8(table(t.b3), codes);
    const __m256i lo = _mm256_unpacklo_epi8(b2, b3), hi = _mm256_unpackhi_epi8(b2, b3), zero = _mm256_setzero_si256();
    g.v[0] = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, lo));
    g.v[1] = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, lo));
    g.v[2] = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, hi));
    g.v[3] = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, hi));
}

/// The codes of eight bytes that hold four elements each, two bits an element.  The upper two of a byte move down by
/// four bits; an odd one keeps its place, so it reads as 0, 4, 8 or 12.
inline __m256i pair_codes(const uint8_t* q) {
    const __m256i order = _mm256_setr_epi8(0, 0, 0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6,
                                           1, 1, 1, 1, 3, 3, 3, 3, 5, 5, 5, 5, 7, 7, 7, 7);
    const __m256i b = _mm256_shuffle_epi8(_mm256_broadcastq_epi64(load8(q)), order);
    return _mm256_and_si256(_mm256_blend_epi16(b, _mm256_srli_epi16(b, 4), 0xAA), _mm256_set1_epi16(0x0C03));
}

/// The codes of 16 bytes that hold elements 0..15 in their low nibbles and 16..31 in their high ones.
inline __m256i nibble_codes(const uint8_t* q) {
    const __m256i order = _mm256_setr_epi8(0, 1, 2, 3, 8, 9, 10, 11, 0, 1, 2, 3, 8, 9, 10, 11,
                                           4, 5, 6, 7, 12, 13, 14, 15, 4, 5, 6, 7, 12, 13, 14, 15);
    const __m256i b = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(load16(q)), order);
    return _mm256_and_si256(_mm256_blend_epi32(b, _mm256_srli_epi16(b, 4), 0xCC), _mm256_set1_epi8(0x0F));
}

inline void scale_group(__m256 scale, Group& g) {
    g.v[0] = _mm256_mul_ps(scale, g.v[0]);
    g.v[1] = _mm256_mul_ps(scale, g.v[1]);
    g.v[2] = _mm256_mul_ps(scale, g.v[2]);
    g.v[3] = _mm256_mul_ps(scale, g.v[3]);
}

inline uint32_t u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

inline uint64_t u64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

/// f(0), f(1), f(2), f(3): a loop the compiler cannot leave rolled.
template <typename F>
inline void four(F f) {
    f(0);
    f(1);
    f(2);
    f(3);
}

/// (v >> bit) & (count - 1), times `Bytes`, in one shift and one mask; count and Bytes are powers of two.
template <int Bytes, int Count>
inline size_t index_bytes(uint64_t v, int bit) {
    constexpr int up = std::countr_zero(static_cast<unsigned>(Bytes));
    const uint64_t at = bit >= up ? v >> (bit - up) : v << (up - bit);
    return static_cast<size_t>(at & (static_cast<uint64_t>(Count - 1) << up));
}

/// Eight codebook magnitudes times `scale`, with the signs of a table row.
inline __m256 signed_grid(const float* mags, const float* signs, __m256 scale) {
    return _mm256_xor_ps(_mm256_mul_ps(scale, _mm256_load_ps(mags)), _mm256_load_ps(signs));
}
inline __m256 signed_grid(const float* mags_lo, const float* mags_hi, const float* signs, __m256 scale) {
    const __m256 mags = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(mags_lo)), _mm_load_ps(mags_hi), 1);
    return _mm256_xor_ps(_mm256_mul_ps(scale, mags), _mm256_load_ps(signs));
}

/// d * (k + 1/2) * unit for the 4-bit k; exact, so the order of the products does not matter.
struct HalfSteps {
    float v[16];
};
constexpr HalfSteps half_steps(float unit) {
    HalfSteps h{};
    for (int k = 0; k < 16; ++k) h.v[k] = (0.5f + static_cast<float>(k)) * unit;
    return h;
}
constexpr HalfSteps kQuarterSteps = half_steps(0.25f), kHalvedSteps = half_steps(0.5f);
constexpr HalfSteps kDoubledSteps = half_steps(2.0f);

/// A block's fp16 scale in every lane.
struct BlockScale {
    __m256 d;
    BlockScale(const Tables&, const uint8_t* blk) : d(_mm256_set1_ps(half_to_f32(u16(blk)))) {}
    __m256 step(const HalfSteps& steps, uint32_t k) const { return _mm256_mul_ps(_mm256_broadcast_ss(&steps.v[k]), d); }
};

inline __m256 bytes_ps(uint64_t v) {
    return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(v))));
}

// One decoder per format: kElems / kBytes of a block, Block (what its groups share) and group(t, k, blk, i, g) for its
// i-th group of 32.
struct Q4_0Dec {
    static constexpr int kElems = 32, kBytes = 18;
    using Block = BlockScale;
    static inline void group(const Tables&, const Block& k, const uint8_t* blk, int, Group& g) {
        nibble_floats(nibble_codes(blk + 2), kQ4Signed, g);
        scale_group(k.d, g);
    }
};

struct MXFP4Dec {
    static constexpr int kElems = 32, kBytes = 17;
    /// Half the block's power of two: the table holds the codes' values doubled.
    struct Block {
        __m256 half;
        Block(const Tables&, const uint8_t* blk)
            : half(_mm256_set1_ps(std::bit_cast<float>(blk[0] < 2 ? 0x00200000u << blk[0] : (blk[0] - 1u) << 23))) {}
    };
    static inline void group(const Tables&, const Block& k, const uint8_t* blk, int, Group& g) {
        nibble_floats(nibble_codes(blk + 1), kMxfp4Doubled, g);
        scale_group(k.half, g);
    }
};

struct Q8_0Dec {
    static constexpr int kElems = 32, kBytes = 34;
    using Block = BlockScale;
    static inline void group(const Tables&, const Block& k, const uint8_t* blk, int, Group& g) {
        group_i8(load16(blk + 2), load16(blk + 18), k.d, g);
    }
};

struct IQ4_NLDec {
    static constexpr int kElems = 32, kBytes = 18;
    using Block = BlockScale;
    static inline void group(const Tables&, const Block& k, const uint8_t* blk, int, Group& g) {
        nibble_floats(nibble_codes(blk + 2), kIq4Nl, g);
        scale_group(k.d, g);
    }
};

struct Q2_0Dec {
    static constexpr int kElems = 64, kBytes = 18;
    using Block = BlockScale;
    static inline void group(const Tables&, const Block& k, const uint8_t* blk, int i, Group& g) {
        nibble_floats(pair_codes(blk + 2 + 8 * i), kQ2Pairs, g);
        scale_group(k.d, g);
    }
};

struct Q4_KDec {
    static constexpr int kElems = 256, kBytes = 144;
    struct Block {
        alignas(32) float scale[8], minv[8];
        Block(const Tables&, const uint8_t* blk) {
            // Six bits each: the first four in place, the last four from a nibble and the top bits of the first.
            const uint32_t a = u32(blk + 4), b = u32(blk + 8), c = u32(blk + 12);
            const auto six = [](uint32_t first, uint32_t nibbles) {
                const uint32_t last = (nibbles & 0x0F0F0F0Fu) | ((first >> 2) & 0x30303030u);
                return (first & 0x3F3F3F3Fu) | (static_cast<uint64_t>(last) << 32);
            };
            _mm256_store_ps(scale, _mm256_mul_ps(_mm256_set1_ps(half_to_f32(u16(blk))), bytes_ps(six(a, c))));
            _mm256_store_ps(minv, _mm256_mul_ps(_mm256_set1_ps(half_to_f32(u16(blk + 2))), bytes_ps(six(b, c >> 4))));
        }
    };
    static inline void group(const Tables&, const Block& k, const uint8_t* blk, int i, Group& g) {
        const __m256 scale = _mm256_broadcast_ss(&k.scale[i]), minv = _mm256_broadcast_ss(&k.minv[i]);
        const uint8_t* q = blk + 16 + static_cast<size_t>(i >> 1) * 32;
        __m256i raw = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q)),
                                                  _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7));
        if (i & 1) raw = _mm256_srli_epi16(raw, 4);
        nibble_floats(_mm256_and_si256(raw, _mm256_set1_epi8(0x0F)), kQ4Unsigned, g);
        four([&](int l) { g.v[l] = _mm256_fmsub_ps(scale, g.v[l], minv); });
    }
};

struct IQ4_XSDec {
    static constexpr int kElems = 256, kBytes = 136;
    struct Block {
        alignas(32) float scale[8];
        Block(const Tables& t, const uint8_t* blk) {
            // Six bits each: a nibble below, a pair of bits above.
            const __m128i b = _mm_cvtsi32_si128(static_cast<int>(u32(blk + 4)));
            const __m128i nib8 = _mm_unpacklo_epi8(b, _mm_srli_epi16(b, 4));
            const uint64_t nib = static_cast<uint64_t>(_mm_cvtsi128_si64(nib8)) & 0x0F0F0F0F0F0F0F0Full;
            const uint64_t top = t.spread2[blk[2]] | (t.spread2[blk[3]] << 32);
            const __m256 ls = _mm256_sub_ps(bytes_ps(nib | (top << 4)), _mm256_set1_ps(32.0f));
            _mm256_store_ps(scale, _mm256_mul_ps(_mm256_set1_ps(half_to_f32(u16(blk))), ls));
        }
    };
    static inline void group(const Tables&, const Block& k, const uint8_t* blk, int i, Group& g) {
        nibble_floats(nibble_codes(blk + 8 + static_cast<size_t>(i) * 16), kIq4Nl, g);
        scale_group(_mm256_broadcast_ss(&k.scale[i]), g);
    }
};

struct IQ2_XXSDec {
    static constexpr int kElems = 256, kBytes = 66;
    using Block = BlockScale;
    static inline void group(const Tables& t, const Block& k, const uint8_t* blk, int i, Group& g) {
        const uint64_t q = u64(blk + 2 + 8 * i);
        const __m256 s = k.step(kQuarterSteps, static_cast<uint32_t>(q >> 60));
        four([&](int l) {
            g.v[l] = signed_grid(at_byte(t.iq2xxs, index_bytes<32, 256>(q, 8 * l)),
                                 at_byte(t.even_sign, index_bytes<32, 128>(q, 32 + 7 * l)), s);
        });
    }
};

struct IQ2_XSDec {
    static constexpr int kElems = 256, kBytes = 74;
    using Block = BlockScale;
    static inline void group(const Tables& t, const Block& k, const uint8_t* blk, int i, Group& g) {
        const uint64_t q = u64(blk + 2 + 8 * i);
        const uint8_t sc = blk[66 + i];
        const __m256 lo = k.step(kQuarterSteps, sc & 15u), hi = k.step(kQuarterSteps, sc >> 4);
        four([&](int l) {
            g.v[l] = signed_grid(at_byte(t.iq2xs, index_bytes<32, 512>(q, 16 * l)),
                                 at_byte(t.even_sign, index_bytes<32, 128>(q, 16 * l + 9)), l < 2 ? lo : hi);
        });
    }
};

/// Eight codebook indices of 16 bits: low bytes from `low`, high ones from a spread table.
inline __m128i wide_indices(__m128i low, const uint64_t& high) {
    return _mm_unpacklo_epi8(low, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&high)));
}

struct IQ2_SDec {
    static constexpr int kElems = 256, kBytes = 82;
    using Block = BlockScale;
    static inline void group(const Tables& t, const Block& k, const uint8_t* blk, int i, Group& g) {
        const uint8_t sc = blk[74 + i];
        const __m256 lo = k.step(kQuarterSteps, sc & 15u), hi = k.step(kQuarterSteps, sc >> 4);
        const __m128i low = _mm_cvtsi32_si128(static_cast<int>(u32(blk + 2 + 4 * i)));
        const uint64_t q = static_cast<uint64_t>(_mm_cvtsi128_si64(wide_indices(low, t.spread2[blk[66 + i]])));
        const uint32_t signs = u32(blk + 34 + 4 * i);
        four([&](int l) {
            // This codebook is widened as it is read: as floats it would fill the first-level cache.
            const __m256 mags = bytes_ps(iq2s_grid[index_bytes<1, 1024>(q, 16 * l)]);
            g.v[l] = _mm256_xor_ps(_mm256_mul_ps(l < 2 ? lo : hi, mags),
                                   _mm256_load_ps(at_byte(t.sign, index_bytes<32, 256>(signs, 8 * l))));
        });
    }
};

struct IQ3_XXSDec {
    static constexpr int kElems = 256, kBytes = 98;
    using Block = BlockScale;
    static inline void group(const Tables& t, const Block& k, const uint8_t* blk, int i, Group& g) {
        const uint64_t aux = u32(blk + 66 + 4 * i), q = u64(blk + 2 + 8 * i);
        const __m256 s = k.step(kHalvedSteps, static_cast<uint32_t>(aux >> 28));
        four([&](int l) {
            g.v[l] = signed_grid(at_byte(t.iq3xxs, index_bytes<16, 256>(q, 16 * l)),
                                 at_byte(t.iq3xxs, index_bytes<16, 256>(q, 16 * l + 8)),
                                 at_byte(t.even_sign, index_bytes<32, 128>(aux, 7 * l)), s);
        });
    }
};

struct IQ3_SDec {
    static constexpr int kElems = 256, kBytes = 110;
    using Block = BlockScale;
    static inline void group(const Tables& t, const Block& k, const uint8_t* blk, int i, Group& g) {
        const __m256 s = k.step(kDoubledSteps, (blk[106 + (i >> 1)] >> (4 * (i & 1))) & 15u);
        const __m128i idx = wide_indices(load8(blk + 2 + 8 * i), t.spread1[blk[66 + i]]);
        const uint64_t q[2] = {static_cast<uint64_t>(_mm_cvtsi128_si64(idx)),
                               static_cast<uint64_t>(_mm_extract_epi64(idx, 1))};
        const uint32_t signs = u32(blk + 74 + 4 * i);
        four([&](int l) {
            g.v[l] = signed_grid(at_byte(t.iq3s, index_bytes<16, 512>(q[l >> 1], 32 * (l & 1))),
                                 at_byte(t.iq3s, index_bytes<16, 512>(q[l >> 1], 32 * (l & 1) + 16)),
                                 at_byte(t.sign, index_bytes<32, 256>(signs, 8 * l)), s);
        });
    }
};

/// One token's accumulators, 32 lanes.  Named members, not an array: they must live in registers at every
/// optimisation level.
struct Acc {
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    inline void add(const Group& g, const float* x) {
        a0 = _mm256_fmadd_ps(g.v[0], _mm256_loadu_ps(x), a0);
        a1 = _mm256_fmadd_ps(g.v[1], _mm256_loadu_ps(x + 8), a1);
        a2 = _mm256_fmadd_ps(g.v[2], _mm256_loadu_ps(x + 16), a2);
        a3 = _mm256_fmadd_ps(g.v[3], _mm256_loadu_ps(x + 24), a3);
    }
    /// Lanes added at distance 16, 8, 4, 2, 1.
    inline float sum() const { return hsum_ps(_mm256_add_ps(_mm256_add_ps(a0, a2), _mm256_add_ps(a1, a3))); }
};

/// Dots of one row with T tokens.  A lone token takes a row at a time as well: decoding a group takes longer than its
/// additions wait on each other, and the memory's prefetcher follows one row better than two.
template <typename Dec, int T>
inline void dot_row(const Tables& t, const uint8_t* row, int cols, const float* const* act, float* const* out, int r) {
    static_assert(T == 1 || T == 2);
    Acc s0, s1;
    const float* x0 = act[0];
    const float* x1 = act[T - 1];
    constexpr int kGroups = Dec::kElems / 32;
    for (int b = 0; b < cols / Dec::kElems; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * Dec::kBytes;
        const typename Dec::Block k(t, blk);
        for (int i = 0; i < kGroups; ++i) {
            const size_t at = static_cast<size_t>(b * kGroups + i) * 32;
            Group g;
            Dec::group(t, k, blk, i, g);
            s0.add(g, x0 + at);
            if constexpr (T == 2) s1.add(g, x1 + at);
        }
    }
    out[0][r] = s0.sum();
    if constexpr (T == 2) out[1][r] = s1.sum();
}

// Token pairs share a decoded row.
template <typename Dec>
bool rows_impl(const uint8_t* w, int64_t row_bytes, int cols, const float* const* act, int nt, float* const* out,
               int rows) {
    if (cols % Dec::kElems != 0) return false;
    const Tables& tab = tables();
    const auto row = [&](int r) { return w + static_cast<size_t>(r) * static_cast<size_t>(row_bytes); };
    if (nt > 1)
        for (int r = 0; r < rows; ++r)
            for (int t = 0; t + 1 < nt; t += 2) dot_row<Dec, 2>(tab, row(r), cols, act + t, out + t, r);
    if (nt & 1)
        for (int r = 0; r < rows; ++r) dot_row<Dec, 1>(tab, row(r), cols, act + (nt - 1), out + (nt - 1), r);
    return true;
}

/// exp(y) = scale * (1 + slope * r).
inline void exp_parts(__m256 y, __m256& slope, __m256& r, __m256& scale) {
    using namespace expert_math;
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(y, _mm256_set1_ps(kLog2e)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    r = _mm256_fmadd_ps(n, _mm256_set1_ps(-kLn2Hi), y);
    r = _mm256_fmadd_ps(n, _mm256_set1_ps(-kLn2Lo), r);
    slope = _mm256_set1_ps(kExpC[0]);
    for (int i = 1; i < 7; ++i) slope = _mm256_fmadd_ps(slope, r, _mm256_set1_ps(kExpC[i]));
    scale = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23));
}

inline __m256 one_plus_exp_neg_ps(__m256 x) {
    using namespace expert_math;
    __m256 y = _mm256_xor_ps(x, _mm256_set1_ps(-0.0f)), slope, r, scale;
    y = _mm256_min_ps(_mm256_max_ps(y, _mm256_set1_ps(kExpLo)), _mm256_set1_ps(kExpHi));
    exp_parts(y, slope, r, scale);
    const __m256 one = _mm256_set1_ps(1.0f);
    return _mm256_fmadd_ps(_mm256_fmadd_ps(slope, r, one), scale, one);
}
inline __m256 silu_ps(__m256 x) { return _mm256_div_ps(x, one_plus_exp_neg_ps(x)); }

/// x >= 0.
inline __m256 softcap_positive_ps(__m256 x, __m256 cap) {
    __m256 y = _mm256_mul_ps(_mm256_set1_ps(2.0f), _mm256_div_ps(x, cap)), slope, r, scale;
    y = _mm256_min_ps(y, _mm256_set1_ps(expert_math::kTanhHi));
    exp_parts(y, slope, r, scale);
    const __m256 m = _mm256_fmadd_ps(_mm256_mul_ps(slope, r), scale, _mm256_sub_ps(scale, _mm256_set1_ps(1.0f)));
    return _mm256_mul_ps(cap, _mm256_div_ps(m, _mm256_add_ps(m, _mm256_set1_ps(2.0f))));
}
inline __m256 relu2_capped_ps(__m256 x, __m256 cap) {
    const __m256 on = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_GT_OQ);
    const __m256 v = softcap_positive_ps(_mm256_and_ps(x, on), cap);
    return _mm256_and_ps(_mm256_mul_ps(v, v), on);
}
inline __m256 softcap_ps(__m256 x, __m256 cap) {
    const __m256 minus = _mm256_and_ps(_mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LT_OQ), _mm256_set1_ps(-0.0f));
    return _mm256_xor_ps(softcap_positive_ps(_mm256_xor_ps(x, minus), cap), minus);
}

}  // namespace

bool cpu_expert_rows_avx2(QuantFormat fmt, const uint8_t* w, int64_t row_bytes, int cols, const float* const* act,
                          int nt, float* const* out, int rows) {
    switch (fmt) {
        case QuantFormat::Q4_0: return rows_impl<Q4_0Dec>(w, row_bytes, cols, act, nt, out, rows);
        case QuantFormat::MXFP4: return rows_impl<MXFP4Dec>(w, row_bytes, cols, act, nt, out, rows);
        case QuantFormat::Q8_0: return rows_impl<Q8_0Dec>(w, row_bytes, cols, act, nt, out, rows);
        case QuantFormat::Q2_0: return rows_impl<Q2_0Dec>(w, row_bytes, cols, act, nt, out, rows);
        case QuantFormat::Q4_K: return rows_impl<Q4_KDec>(w, row_bytes, cols, act, nt, out, rows);
        case QuantFormat::IQ4_NL: return rows_impl<IQ4_NLDec>(w, row_bytes, cols, act, nt, out, rows);
        case QuantFormat::IQ4_XS: return rows_impl<IQ4_XSDec>(w, row_bytes, cols, act, nt, out, rows);
        case QuantFormat::IQ2_XXS: return rows_impl<IQ2_XXSDec>(w, row_bytes, cols, act, nt, out, rows);
        case QuantFormat::IQ2_XS: return rows_impl<IQ2_XSDec>(w, row_bytes, cols, act, nt, out, rows);
        case QuantFormat::IQ2_S: return rows_impl<IQ2_SDec>(w, row_bytes, cols, act, nt, out, rows);
        case QuantFormat::IQ3_XXS: return rows_impl<IQ3_XXSDec>(w, row_bytes, cols, act, nt, out, rows);
        case QuantFormat::IQ3_S: return rows_impl<IQ3_SDec>(w, row_bytes, cols, act, nt, out, rows);
        default: return false;
    }
}

void cpu_expert_swiglu_avx2(const float* g, const float* u, float* out, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(out + i, _mm256_mul_ps(silu_ps(_mm256_loadu_ps(g + i)), _mm256_loadu_ps(u + i)));
    if (i == n) return;
    alignas(32) float a[8] = {}, b[8] = {};
    std::memcpy(a, g + i, static_cast<size_t>(n - i) * sizeof(float));
    std::memcpy(b, u + i, static_cast<size_t>(n - i) * sizeof(float));
    _mm256_store_ps(a, _mm256_mul_ps(silu_ps(_mm256_load_ps(a)), _mm256_load_ps(b)));
    std::memcpy(out + i, a, static_cast<size_t>(n - i) * sizeof(float));
}

void cpu_expert_swiglu_softcapped_avx2(const float* g, const float* u, float* out, float gate_cap, float up_cap, int n) {
    const __m256 gc = _mm256_set1_ps(gate_cap), uc = _mm256_set1_ps(up_cap);
    const auto act = [&](__m256 a, __m256 b) { return _mm256_mul_ps(_mm256_div_ps(softcap_ps(a, gc), one_plus_exp_neg_ps(a)), softcap_ps(b, uc)); };
    int i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(out + i, act(_mm256_loadu_ps(g + i), _mm256_loadu_ps(u + i)));
    if (i == n) return;
    const size_t rest = static_cast<size_t>(n - i) * sizeof(float);
    alignas(32) float a[8] = {}, b[8] = {};
    std::memcpy(a, g + i, rest);
    std::memcpy(b, u + i, rest);
    _mm256_store_ps(a, act(_mm256_load_ps(a), _mm256_load_ps(b)));
    std::memcpy(out + i, a, rest);
}

void cpu_expert_relu2_capped_avx2(float* x, float cap, int n) {
    const __m256 c = _mm256_set1_ps(cap);
    int i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, relu2_capped_ps(_mm256_loadu_ps(x + i), c));
    if (i == n) return;
    alignas(32) float a[8] = {};
    std::memcpy(a, x + i, static_cast<size_t>(n - i) * sizeof(float));
    _mm256_store_ps(a, relu2_capped_ps(_mm256_load_ps(a), c));
    std::memcpy(x + i, a, static_cast<size_t>(n - i) * sizeof(float));
}

}  // namespace basalt::backend::common

#else

namespace basalt::backend::common {

bool cpu_expert_rows_avx2(QuantFormat, const uint8_t*, int64_t, int, const float* const*, int, float* const*, int) {
    return false;
}
void cpu_expert_swiglu_avx2(const float*, const float*, float*, int) {}
void cpu_expert_swiglu_softcapped_avx2(const float*, const float*, float*, float, float, int) {}
void cpu_expert_relu2_capped_avx2(float*, float, int) {}

}  // namespace basalt::backend::common

#endif
