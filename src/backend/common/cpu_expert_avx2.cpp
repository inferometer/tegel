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

inline void nibbles(__m128i q, __m128i& lo, __m128i& hi) {
    const __m128i mask = _mm_set1_epi8(0x0F);
    lo = _mm_and_si128(q, mask);
    hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
}

inline __m128i iq4nl_table() {
    alignas(16) static const int8_t kValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                                     1,    13,   25,  38,  53,  69,  89,  113};
    return _mm_load_si128(reinterpret_cast<const __m128i*>(kValues));
}

/// Eight grid magnitudes times `scale`, negated where `signs` has the element's bit.
inline __m256 grid_ps(__m128i mags, uint8_t signs, __m256 scale) {
    const __m256i bit = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
    const __m256i neg = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(signs), bit),
                                         _mm256_set1_epi32(static_cast<int>(0x80000000u)));
    const __m256 w = _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(mags)));
    return _mm256_xor_ps(w, _mm256_castsi256_ps(neg));
}
inline __m128i grid8(uint64_t g) { return _mm_cvtsi64_si128(static_cast<long long>(g)); }
inline __m128i grid4x2(uint32_t a, uint32_t b) { return grid8(static_cast<uint64_t>(a) | (static_cast<uint64_t>(b) << 32)); }

inline uint32_t u32(const uint8_t* p) {
    uint32_t v;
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

// One decoder per format: kElems / kBytes of a block, and group(blk, i, g) for its i-th group of 32.
struct Q4_0Dec {
    static constexpr int kElems = 32, kBytes = 18;
    static inline void group(const uint8_t* blk, int, Group& g) {
        __m128i lo, hi;
        nibbles(load16(blk + 2), lo, hi);
        const __m128i eight = _mm_set1_epi8(8);
        group_i8(_mm_sub_epi8(lo, eight), _mm_sub_epi8(hi, eight), _mm256_set1_ps(half_to_f32(u16(blk))), g);
    }
};

struct MXFP4Dec {
    static constexpr int kElems = 32, kBytes = 17;
    static inline void group(const uint8_t* blk, int, Group& g) {
        __m128i lo, hi;
        nibbles(load16(blk + 1), lo, hi);
        // the codes' values doubled, times half the block's power of two
        const __m128i t = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
        const uint32_t e = blk[0];
        const __m128i half = _mm_cvtsi32_si128(static_cast<int>(e < 2 ? 0x00200000u << e : (e - 1) << 23));
        group_i8(_mm_shuffle_epi8(t, lo), _mm_shuffle_epi8(t, hi), _mm256_broadcastss_ps(_mm_castsi128_ps(half)), g);
    }
};

struct Q8_0Dec {
    static constexpr int kElems = 32, kBytes = 34;
    static inline void group(const uint8_t* blk, int, Group& g) {
        group_i8(load16(blk + 2), load16(blk + 18), _mm256_set1_ps(half_to_f32(u16(blk))), g);
    }
};

struct IQ4_NLDec {
    static constexpr int kElems = 32, kBytes = 18;
    static inline void group(const uint8_t* blk, int, Group& g) {
        __m128i lo, hi;
        nibbles(load16(blk + 2), lo, hi);
        const __m128i t = iq4nl_table();
        group_i8(_mm_shuffle_epi8(t, lo), _mm_shuffle_epi8(t, hi), _mm256_set1_ps(half_to_f32(u16(blk))), g);
    }
};

struct Q2_0Dec {
    static constexpr int kElems = 64, kBytes = 18;
    static inline void group(const uint8_t* blk, int i, Group& g) {
        const __m256 d = _mm256_set1_ps(half_to_f32(u16(blk)));
        const __m256i shift = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        four([&](int k) {
            const __m256i code = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(u16(blk + 2 + 8 * i + 2 * k)), shift),
                                                  _mm256_set1_epi32(3));
            g.v[k] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(code, _mm256_set1_epi32(1))), d);
        });
    }
};

// Local, not the shared inline: this file's ISA flags must not reach a function the scalar path links.
inline void q4k_scale_min(int j, const uint8_t* q, int& sc, int& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

struct Q4_KDec {
    static constexpr int kElems = 256, kBytes = 144;
    static inline void group(const uint8_t* blk, int i, Group& g) {
        int sc = 0, m = 0;
        q4k_scale_min(i, blk + 4, sc, m);
        const __m256 scale = _mm256_set1_ps(half_to_f32(u16(blk)) * static_cast<float>(sc));
        const __m256 minv = _mm256_set1_ps(half_to_f32(u16(blk + 2)) * static_cast<float>(m));
        const uint8_t* q = blk + 16 + static_cast<size_t>(i >> 1) * 32;
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q));
        const __m256i nib = _mm256_and_si256((i & 1) ? _mm256_srli_epi16(raw, 4) : raw, _mm256_set1_epi8(0x0F));
        const __m128i lo = _mm256_castsi256_si128(nib), hi = _mm256_extracti128_si256(nib, 1);
        const auto w = [&](__m128i b) { return _mm256_fmsub_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b)), minv); };
        g.v[0] = w(lo);
        g.v[1] = w(_mm_srli_si128(lo, 8));
        g.v[2] = w(hi);
        g.v[3] = w(_mm_srli_si128(hi, 8));
    }
};

struct IQ4_XSDec {
    static constexpr int kElems = 256, kBytes = 136;
    static inline void group(const uint8_t* blk, int i, Group& g) {
        const int ls = ((blk[4 + i / 2] >> (4 * (i % 2))) & 0x0F) | (((u16(blk + 2) >> (2 * i)) & 3) << 4);
        const __m256 scale = _mm256_set1_ps(half_to_f32(u16(blk)) * static_cast<float>(ls - 32));
        __m128i lo, hi;
        nibbles(load16(blk + 8 + static_cast<size_t>(i) * 16), lo, hi);
        const __m128i t = iq4nl_table();
        group_i8(_mm_shuffle_epi8(t, lo), _mm_shuffle_epi8(t, hi), scale, g);
    }
};

struct IQ2_XXSDec {
    static constexpr int kElems = 256, kBytes = 66;
    static inline void group(const uint8_t* blk, int i, Group& g) {
        const uint8_t* p = blk + 2 + 8 * i;
        const uint32_t signs = u32(p + 4);
        const __m256 s = _mm256_set1_ps(half_to_f32(u16(blk)) * (0.5f + static_cast<float>(signs >> 28)) * 0.25f);
        four([&](int l) {
            g.v[l] = grid_ps(grid8(iq2xxs_grid[p[l]]), ksigns_iq2xs[(signs >> (7 * l)) & 127u], s);
        });
    }
};

/// The scales of IQ2_XS and IQ2_S: a low and a high nibble, each for 16 elements.
inline void iq2_scales(const uint8_t* blk, uint8_t sc, __m256& lo, __m256& hi) {
    const float d = half_to_f32(u16(blk));
    lo = _mm256_set1_ps(d * (0.5f + static_cast<float>(sc & 0x0F)) * 0.25f);
    hi = _mm256_set1_ps(d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f);
}

struct IQ2_XSDec {
    static constexpr int kElems = 256, kBytes = 74;
    static inline void group(const uint8_t* blk, int i, Group& g) {
        __m256 lo, hi;
        iq2_scales(blk, blk[66 + i], lo, hi);
        four([&](int l) {
            const uint16_t q = u16(blk + 2 + 8 * i + 2 * l);
            g.v[l] = grid_ps(grid8(iq2xs_grid[q & 511u]), ksigns_iq2xs[q >> 9], l < 2 ? lo : hi);
        });
    }
};

struct IQ2_SDec {
    static constexpr int kElems = 256, kBytes = 82;
    static inline void group(const uint8_t* blk, int i, Group& g) {
        __m256 lo, hi;
        iq2_scales(blk, blk[74 + i], lo, hi);
        const uint8_t* q = blk + 2 + 4 * i;
        const uint32_t qh = blk[66 + i];
        four([&](int l) {
            g.v[l] = grid_ps(grid8(iq2s_grid[q[l] | ((qh << (8 - 2 * l)) & 0x300u)]), q[32 + l], l < 2 ? lo : hi);
        });
    }
};

struct IQ3_XXSDec {
    static constexpr int kElems = 256, kBytes = 98;
    static inline void group(const uint8_t* blk, int i, Group& g) {
        const uint32_t aux = u32(blk + 66 + 4 * i);
        const __m256 s = _mm256_set1_ps(half_to_f32(u16(blk)) * (0.5f + static_cast<float>(aux >> 28)) * 0.5f);
        const uint8_t* q = blk + 2 + 8 * i;
        four([&](int l) {
            g.v[l] = grid_ps(grid4x2(iq3xxs_grid[q[2 * l]], iq3xxs_grid[q[2 * l + 1]]),
                             ksigns_iq2xs[(aux >> (7 * l)) & 127u], s);
        });
    }
};

struct IQ3_SDec {
    static constexpr int kElems = 256, kBytes = 110;
    static inline void group(const uint8_t* blk, int i, Group& g) {
        const int sc = (blk[106 + (i >> 1)] >> (4 * (i & 1))) & 0x0F;
        const __m256 s = _mm256_set1_ps(half_to_f32(u16(blk)) * static_cast<float>(1 + 2 * sc));
        const uint8_t* q = blk + 2 + 8 * i;
        const uint32_t qh = blk[66 + i];
        four([&](int l) {
            g.v[l] = grid_ps(grid4x2(iq3s_grid[q[2 * l] | ((qh << (8 - 2 * l)) & 256u)],
                                     iq3s_grid[q[2 * l + 1] | ((qh << (7 - 2 * l)) & 256u)]),
                             blk[74 + 4 * i + l], s);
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

template <typename Dec, int NT>
inline void dot_rows(const uint8_t* row, int cols, const float* const* act, float* const* out, int r) {
    Acc s0, s1;
    const float* x0 = act[0];
    const float* x1 = act[NT - 1];
    constexpr int kGroups = Dec::kElems / 32;
    for (int b = 0; b < cols / Dec::kElems; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * Dec::kBytes;
        for (int i = 0; i < kGroups; ++i) {
            Group g;
            Dec::group(blk, i, g);
            const size_t at = static_cast<size_t>(b * kGroups + i) * 32;
            s0.add(g, x0 + at);
            if constexpr (NT == 2) s1.add(g, x1 + at);
        }
    }
    out[0][r] = s0.sum();
    if constexpr (NT == 2) out[1][r] = s1.sum();
}

// Token pairs run row-major inside the row loop so one weight row stays hot while its tokens are processed.
template <typename Dec>
bool rows_impl(const uint8_t* w, int64_t row_bytes, int cols, const float* const* act, int nt, float* const* out,
               int rows) {
    if (cols % Dec::kElems != 0) return false;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = w + static_cast<size_t>(r) * static_cast<size_t>(row_bytes);
        for (int t = 0; t + 1 < nt; t += 2) dot_rows<Dec, 2>(row, cols, act + t, out + t, r);
        if (nt & 1) dot_rows<Dec, 1>(row, cols, act + (nt - 1), out + (nt - 1), r);
    }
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

inline __m256 silu_ps(__m256 x) {
    using namespace expert_math;
    __m256 y = _mm256_xor_ps(x, _mm256_set1_ps(-0.0f)), slope, r, scale;
    y = _mm256_min_ps(_mm256_max_ps(y, _mm256_set1_ps(kExpLo)), _mm256_set1_ps(kExpHi));
    exp_parts(y, slope, r, scale);
    const __m256 one = _mm256_set1_ps(1.0f);
    return _mm256_div_ps(x, _mm256_fmadd_ps(_mm256_fmadd_ps(slope, r, one), scale, one));
}

inline __m256 relu2_capped_ps(__m256 x, __m256 cap) {
    const __m256 on = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_GT_OQ);
    __m256 y = _mm256_mul_ps(_mm256_set1_ps(2.0f), _mm256_div_ps(x, cap)), slope, r, scale;
    y = _mm256_min_ps(_mm256_and_ps(y, on), _mm256_set1_ps(expert_math::kTanhHi));
    exp_parts(y, slope, r, scale);
    const __m256 m = _mm256_fmadd_ps(_mm256_mul_ps(slope, r), scale, _mm256_sub_ps(scale, _mm256_set1_ps(1.0f)));
    const __m256 v = _mm256_mul_ps(cap, _mm256_div_ps(m, _mm256_add_ps(m, _mm256_set1_ps(2.0f))));
    return _mm256_and_ps(_mm256_mul_ps(v, v), on);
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
void cpu_expert_relu2_capped_avx2(float*, float, int) {}

}  // namespace basalt::backend::common

#endif
