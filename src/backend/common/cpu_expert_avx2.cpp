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

#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include "backend/common/cpu_expert_rows.hpp"

namespace basalt::backend::common {
namespace {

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

constexpr NibbleFloats kIq4Nl({-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113});
constexpr NibbleFloats kQ2Pairs({-1, 0, 1, 2, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0});
constexpr NibbleFloats kMxfp4Doubled({0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12});

/// The codes of eight bytes that hold four elements each, two bits an element.  The upper two of a byte move down by
/// four bits; an odd one keeps its place, so it reads as 0, 4, 8 or 12.
inline __m256i pair_codes(const uint8_t* q) {
    const __m256i order = _mm256_setr_epi8(0, 0, 0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6,
                                           1, 1, 1, 1, 3, 3, 3, 3, 5, 5, 5, 5, 7, 7, 7, 7);
    const __m256i b = _mm256_shuffle_epi8(_mm256_broadcastq_epi64(load8(q)), order);
    return _mm256_and_si256(_mm256_blend_epi16(b, _mm256_srli_epi16(b, 4), 0xAA), _mm256_set1_epi16(0x0C03));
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

constexpr HalfSteps kQuarterSteps = half_steps(0.25f), kHalvedSteps = half_steps(0.5f);
constexpr HalfSteps kDoubledSteps = half_steps(2.0f);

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
    const RowJob job{w, row_bytes, cols, act, nt, out, rows};
    switch (fmt) {
        case QuantFormat::MXFP4: return rows_impl<MXFP4Dec>(tables(), job);
        case QuantFormat::Q2_0: return rows_impl<Q2_0Dec>(tables(), job);
        case QuantFormat::IQ4_NL: return rows_impl<IQ4_NLDec>(tables(), job);
        case QuantFormat::IQ4_XS: return rows_impl<IQ4_XSDec>(tables(), job);
        case QuantFormat::IQ2_XXS: return rows_impl<IQ2_XXSDec>(tables(), job);
        case QuantFormat::IQ2_XS: return rows_impl<IQ2_XSDec>(tables(), job);
        case QuantFormat::IQ2_S: return rows_impl<IQ2_SDec>(tables(), job);
        case QuantFormat::IQ3_XXS: return rows_impl<IQ3_XXSDec>(tables(), job);
        case QuantFormat::IQ3_S: return rows_impl<IQ3_SDec>(tables(), job);
        default: return cpu_expert_rows_classic(fmt, job) || cpu_expert_rows_kq(fmt, job);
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
