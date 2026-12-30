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

constexpr int kMxfp4Doubled[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

/// Codebook entries and sign patterns widened to floats, so a decoder reads eight weights with one load.
struct Tables {
    alignas(32) float iq2xxs[256][8];
    alignas(32) float iq2xs[512][8];
    alignas(16) uint16_t iq2s[1024][8];       // the upper halves of the floats: half the first-level cache, not all of it
    alignas(32) float iq3xxs[256][4];
    alignas(32) float iq3s[512][4];
    alignas(32) uint32_t sign[256][8];        // bit j of the index as the sign bit of lane j
    alignas(16) uint16_t half_sign[256][8];   // the same in upper halves
    alignas(32) uint32_t even_sign[128][8];   // the same for the 7-bit indices of ksigns_iq2xs
    uint64_t spread2[256];                    // the pairs of bits of the index, one per byte
    alignas(32) uint8_t mxfp4[256][2][16];    // per exponent byte: the 16 scaled weights as in NibbleFloats

    template <typename Grid, size_t N, size_t W>
    static void widen(const Grid (&grid)[N], float (&out)[N][W]) {
        for (size_t i = 0; i < N; ++i)
            for (size_t j = 0; j < W; ++j) out[i][j] = static_cast<float>((grid[i] >> (8 * j)) & 0xFFu);
    }
    Tables() {
        widen(iq2xxs_grid, iq2xxs);
        widen(iq2xs_grid, iq2xs);
        for (size_t i = 0; i < 1024; ++i)
            for (size_t j = 0; j < 8; ++j)
                iq2s[i][j] = static_cast<uint16_t>(std::bit_cast<uint32_t>(static_cast<float>((iq2s_grid[i] >> (8 * j)) & 0xFFu)) >> 16);
        widen(iq3xxs_grid, iq3xxs);
        widen(iq3s_grid, iq3s);
        for (uint32_t i = 0; i < 256; ++i) {
            const float half = std::bit_cast<float>(i < 2 ? 0x00200000u << i : (i - 1u) << 23);
            for (uint32_t j = 0; j < 16; ++j) {
                const uint32_t u = std::bit_cast<uint32_t>(half * static_cast<float>(kMxfp4Doubled[j]));
                mxfp4[i][0][j] = static_cast<uint8_t>(u >> 16);
                mxfp4[i][1][j] = static_cast<uint8_t>(u >> 24);
            }
            spread2[i] = 0;
            for (uint32_t j = 0; j < 4; ++j) spread2[i] |= static_cast<uint64_t>((i >> (2 * j)) & 3u) << (8 * j);
            for (uint32_t j = 0; j < 8; ++j) {
                sign[i][j] = ((i >> j) & 1u) << 31;
                half_sign[i][j] = static_cast<uint16_t>(sign[i][j] >> 16);
            }
        }
        for (uint32_t i = 0; i < 128; ++i) std::memcpy(even_sign[i], sign[ksigns_iq2xs[i]], sizeof even_sign[i]);
    }
};

/// Built on first use: this file runs nothing before the engine's CPU check.
inline const Tables& tables() {
    static const Tables t;
    return t;
}

constexpr NibbleFloats kIq4Nl({-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113});

// The low-bit decoders look their weights up.  Where indices are split over a block, the block first turns them all into the
// byte offsets of table rows, 16 bits each, with vector operations, and a group takes them out two at a time.
inline void store32(uint16_t* p, __m256i v) { _mm256_store_si256(reinterpret_cast<__m256i*>(p), v); }

/// Offsets that are read from memory from here on: GCC would keep them in vector registers, and taking them out costs more.
template <size_t N>
inline void in_memory(uint16_t (&offsets)[N]) {
#if defined(__GNUC__)
    asm("" : "+m"(offsets));
#else
    static_cast<void>(offsets);
#endif
}

/// N of them, taken out of N / 2 loads.
template <int N>
struct Offsets {
    uint32_t two[N / 2];
    explicit Offsets(const uint16_t* p) { std::memcpy(two, p, sizeof two); }
    size_t operator[](int i) const { return i & 1 ? two[i >> 1] >> 16 : two[i >> 1] & 0xFFFFu; }
};

/// The table row at a byte offset.
template <typename T>
inline const float* row_at(const T* table, size_t offset) {
    return reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(table) + offset);
}
/// Two table rows of four.
template <typename T>
inline __m256 two_rows(const T* table, size_t lo, size_t hi) {
    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(row_at(table, lo))), _mm_load_ps(row_at(table, hi)), 1);
}

/// A row of eight upper halves.
inline __m128i half_row(const uint16_t (*table)[8], size_t offset) {
    return _mm_load_si128(reinterpret_cast<const __m128i*>(row_at(table, offset)));
}
/// 32 floats in kUnpacked's order from their upper halves, eight at a time in element order.
inline void unpack_halves(__m128i a, __m128i b, __m128i c, __m128i d, Group& g) {
    const __m256i ac = _mm256_inserti128_si256(_mm256_castsi128_si256(a), c, 1), zero = _mm256_setzero_si256();
    const __m256i bd = _mm256_inserti128_si256(_mm256_castsi128_si256(b), d, 1);
    g.v[0] = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, ac));
    g.v[1] = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, ac));
    g.v[2] = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, bd));
    g.v[3] = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, bd));
}

/// Offsets of the rows, 1 << Shift bytes long, that 16 bytes name.
template <int Shift>
inline void byte_offsets(const uint8_t* bytes, uint16_t* out) {
    store32(out, _mm256_slli_epi16(_mm256_cvtepu8_epi16(load16(bytes)), Shift));
}

/// The same for 32 indices of low bytes and high ones; `high` has its 64-bit parts in the order 0 2 1 3.
template <int Shift>
inline void wide_offsets(const uint8_t* low, __m256i high, uint16_t* out) {
    const __m256i l = _mm256_permute4x64_epi64(load32(low), 0xD8);
    store32(out, _mm256_slli_epi16(_mm256_unpacklo_epi8(l, high), Shift));
    store32(out + 16, _mm256_slli_epi16(_mm256_unpackhi_epi8(l, high), Shift));
}

/// (2 k + 1) * unit for eight small k.
inline __m256 odd_steps(__m256i k, float unit) {
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(k), _mm256_set1_ps(2.0f * unit), _mm256_set1_ps(unit));
}
/// The nibbles of eight bytes, one per byte.
inline __m128i nibble_bytes(__m128i b) { return _mm_and_si128(_mm_unpacklo_epi8(b, _mm_srli_epi16(b, 4)), _mm_set1_epi8(0x0F)); }

/// The scales of 16 half groups from 16 small steps.
inline void half_scales(__m128i k, float unit, float* out) {
    _mm256_store_ps(out, odd_steps(_mm256_cvtepu8_epi32(k), unit));
    _mm256_store_ps(out + 8, odd_steps(_mm256_cvtepu8_epi32(_mm_srli_si128(k, 8)), unit));
}

/// Magnitudes times `scale`, with the signs at `signs`.
inline __m256 signed_mags(__m256 mags, const float* signs, __m256 scale) {
    return _mm256_xor_ps(_mm256_mul_ps(scale, mags), _mm256_load_ps(signs));
}

/// A block's scale is a power of two, so the table of its exponent already holds the scaled weights.
struct MXFP4Dec {
    static constexpr int kElems = 32, kBytes = 17;
    static constexpr bool kUnpacked = true;
    struct Block {
        const uint8_t (&bytes)[2][16];
        Block(const Tables& t, const uint8_t* blk) : bytes(t.mxfp4[blk[0]]) {}
    };
    static inline void group(const Tables&, const Block& k, const uint8_t* blk, int, Group& g) {
        unpack_floats(split_nibbles(blk + 1), k.bytes[0], k.bytes[1], g);
    }
};

struct IQ4_NLDec {
    static constexpr int kElems = 32, kBytes = 18;
    static constexpr bool kUnpacked = true;
    using Block = BlockScale;
    static inline void group(const Tables&, const Block& k, const uint8_t* blk, int, Group& g) {
        unpack_floats(split_nibbles(blk + 2), kIq4Nl.b2, kIq4Nl.b3, g);
        scale_group(k.d, g);
    }
};

struct Q2_0Dec {
    static constexpr int kElems = 64, kBytes = 18;
    struct Block {
        __m256 d, steps;   // the scale, and what one bit 2 j of a code is worth in lane j
        Block(const Tables&, const uint8_t* blk) : d(_mm256_set1_ps(half_to_f32(u16(blk)))) {
            steps = _mm256_mul_ps(d, _mm256_setr_ps(1.0f, 0x1p-2f, 0x1p-4f, 0x1p-6f, 0x1p-8f, 0x1p-10f, 0x1p-12f, 0x1p-14f));
        }
    };
    /// Lane j takes bits 2 j and 2 j + 1 where they lie: code * d - d, exact.
    static inline void group(const Tables&, const Block& k, const uint8_t* blk, int i, Group& g) {
        const __m256i field = _mm256_setr_epi32(3, 3 << 2, 3 << 4, 3 << 6, 3 << 8, 3 << 10, 3 << 12, 3 << 14);
        const auto weights = [&](__m256i codes) {
            return _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_and_si256(codes, field)), k.steps, k.d);
        };
        const uint8_t* q = blk + 2 + 8 * i;
        const __m256i last = _mm256_set1_epi32(static_cast<int>(u32(q + 4)));
        g.v[0] = weights(_mm256_set1_epi32(static_cast<int>(u32(q))));
        g.v[1] = weights(_mm256_set1_epi32(static_cast<int>(u32(q + 2))));
        g.v[2] = weights(last);
        g.v[3] = weights(_mm256_srli_epi32(last, 16));
    }
};

struct IQ4_XSDec {
    static constexpr int kElems = 256, kBytes = 136;
    static constexpr bool kUnpacked = true;
    struct Block {
        alignas(32) float scale[8];
        Block(const Tables& t, const uint8_t* blk) {
            // Six bits each: a nibble below, a pair of bits above.
            const __m128i low = nibble_bytes(_mm_cvtsi32_si128(static_cast<int>(u32(blk + 4))));
            const uint64_t top = t.spread2[blk[2]] | (t.spread2[blk[3]] << 32);
            const __m256 ls = _mm256_sub_ps(bytes_ps(static_cast<uint64_t>(_mm_cvtsi128_si64(low)) | (top << 4)), _mm256_set1_ps(32.0f));
            _mm256_store_ps(scale, _mm256_mul_ps(_mm256_set1_ps(half_to_f32(u16(blk))), ls));
        }
    };
    static inline void group(const Tables&, const Block& k, const uint8_t* blk, int i, Group& g) {
        unpack_floats(split_nibbles(blk + 8 + static_cast<size_t>(i) * 16), kIq4Nl.b2, kIq4Nl.b3, g);
        scale_group(_mm256_broadcast_ss(&k.scale[i]), g);
    }
};

/// (v >> bit) & (count - 1), times `Bytes`, in one shift and one mask; count and Bytes are powers of two.
template <int Bytes, int Count>
inline size_t index_bytes(uint64_t v, int bit) {
    constexpr int up = std::countr_zero(static_cast<unsigned>(Bytes));
    const uint64_t at = bit >= up ? v >> (bit - up) : v << (up - bit);
    return static_cast<size_t>(at & (static_cast<uint64_t>(Count - 1) << up));
}

constexpr HalfSteps kQuarterSteps = half_steps(0.25f), kHalvedSteps = half_steps(0.5f);

struct IQ2_XXSDec {
    static constexpr int kElems = 256, kBytes = 66;
    using Block = BlockScale;
    static inline void group(const Tables& t, const Block& k, const uint8_t* blk, int i, Group& g) {
        const uint64_t q = u64(blk + 2 + 8 * i);
        const __m256 s = k.step(kQuarterSteps, static_cast<uint32_t>(q >> 60));
        four([&](int l) {
            g.v[l] = signed_mags(_mm256_load_ps(row_at(t.iq2xxs, index_bytes<32, 256>(q, 8 * l))),
                                 row_at(t.even_sign, index_bytes<32, 128>(q, 32 + 7 * l)), s);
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
            g.v[l] = signed_mags(_mm256_load_ps(row_at(t.iq2xs, index_bytes<32, 512>(q, 16 * l))),
                                 row_at(t.even_sign, index_bytes<32, 128>(q, 16 * l + 9)), l < 2 ? lo : hi);
        });
    }
};

struct IQ2_SDec {
    static constexpr int kElems = 256, kBytes = 82;
    static constexpr bool kUnpacked = true;
    struct Block {
        alignas(32) uint16_t grid[32], sign[32];
        alignas(32) float scale[16];
        Block(const Tables&, const uint8_t* blk) {
            // Bits 8 and 9 of four indices in each of eight bytes.
            const __m256i order = _mm256_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 4, 4, 4, 4, 5, 5, 5, 5,
                                                   2, 2, 2, 2, 3, 3, 3, 3, 6, 6, 6, 6, 7, 7, 7, 7);
            const __m256i value = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, 3, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0));
            const __m256i b = _mm256_shuffle_epi8(_mm256_broadcastq_epi64(load8(blk + 66)), order);
            const __m256i pairs = _mm256_and_si256(_mm256_blend_epi16(b, _mm256_srli_epi16(b, 4), 0xAA), _mm256_set1_epi16(0x0C03));
            wide_offsets<4>(blk + 2, _mm256_shuffle_epi8(value, pairs), grid);
            byte_offsets<4>(blk + 34, sign);
            byte_offsets<4>(blk + 50, sign + 16);
            in_memory(grid), in_memory(sign);
            half_scales(pair_order(nibble_bytes(load8(blk + 74))), 0.125f * half_to_f32(u16(blk)), scale);
        }
    };
    static inline void group(const Tables& t, const Block& k, const uint8_t*, int i, Group& g) {
        const Offsets<4> grid(k.grid + 4 * i), sign(k.sign + 4 * i);
        const auto row = [&](int l) { return _mm_xor_si128(half_row(t.iq2s, grid[l]), half_row(t.half_sign, sign[l])); };
        unpack_halves(row(0), row(1), row(2), row(3), g);
        scale_group(scale_pair(k.scale, i), g);
    }
};

struct IQ3_XXSDec {
    static constexpr int kElems = 256, kBytes = 98;
    using Block = BlockScale;
    static inline void group(const Tables& t, const Block& k, const uint8_t* blk, int i, Group& g) {
        const uint64_t aux = u32(blk + 66 + 4 * i), q = u64(blk + 2 + 8 * i);
        const __m256 s = k.step(kHalvedSteps, static_cast<uint32_t>(aux >> 28));
        four([&](int l) {
            g.v[l] = signed_mags(two_rows(t.iq3xxs, index_bytes<16, 256>(q, 16 * l), index_bytes<16, 256>(q, 16 * l + 8)),
                                 row_at(t.even_sign, index_bytes<32, 128>(aux, 7 * l)), s);
        });
    }
};

struct IQ3_SDec {
    static constexpr int kElems = 256, kBytes = 110;
    struct Block {
        alignas(32) uint16_t grid[64], sign[32];
        alignas(32) float scale[8];
        Block(const Tables&, const uint8_t* blk) {
            // Bit 8 of the 64 indices.
            const __m256i order = _mm256_setr_epi64x(0, 0x0202020202020202ll, 0x0101010101010101ll, 0x0303030303030303ll);
            const __m256i bit = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ull));
            for (int h = 0; h < 2; ++h) {
                const __m256i b = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(u32(blk + 66 + 4 * h))), order);
                const __m256i ninth = _mm256_min_epu8(_mm256_and_si256(b, bit), _mm256_set1_epi8(1));
                wide_offsets<4>(blk + 2 + 32 * h, ninth, grid + 32 * h);
                byte_offsets<5>(blk + 74 + 16 * h, sign + 16 * h);
            }
            const __m128i k = nibble_bytes(_mm_cvtsi32_si128(static_cast<int>(u32(blk + 106))));
            _mm256_store_ps(scale, odd_steps(_mm256_cvtepu8_epi32(k), half_to_f32(u16(blk))));
        }
    };
    static inline void group(const Tables& t, const Block& k, const uint8_t*, int i, Group& g) {
        const Offsets<8> grid(k.grid + 8 * i);
        const Offsets<4> sign(k.sign + 4 * i);
        const __m256 s = _mm256_broadcast_ss(k.scale + i);
        four([&](int l) { g.v[l] = signed_mags(two_rows(t.iq3s, grid[2 * l], grid[2 * l + 1]), row_at(t.sign, sign[l]), s); });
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
inline __m256 gelu_tanh_ps(__m256 x) {
    const __m256 inner = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(0.044715f), _mm256_mul_ps(x, x)), x, x);
    const __m256 half = _mm256_mul_ps(_mm256_set1_ps(0.5f), x);
    const __m256 t = softcap_ps(_mm256_mul_ps(_mm256_set1_ps(0.7978845608028654f), inner), _mm256_set1_ps(1.0f));
    return _mm256_fmadd_ps(half, t, half);
}

/// out[i] = act(g[i], u[i]), eight at a time; the last ones beside zeros.
template <typename Act>
inline void gated(const float* g, const float* u, float* out, int n, Act act) {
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
        default: return cpu_expert_rows_classic(fmt, job) || cpu_expert_rows_kq(fmt, job) ||
                        cpu_expert_rows_fp(fmt, job) || cpu_expert_rows_iq1(fmt, job);
    }
}

void cpu_expert_swiglu_avx2(const float* g, const float* u, float* out, int n) {
    gated(g, u, out, n, [](__m256 a, __m256 b) { return _mm256_mul_ps(silu_ps(a), b); });
}

void cpu_expert_swiglu_softcapped_avx2(const float* g, const float* u, float* out, float gate_cap, float up_cap, int n) {
    const __m256 gc = _mm256_set1_ps(gate_cap), uc = _mm256_set1_ps(up_cap);
    gated(g, u, out, n, [=](__m256 a, __m256 b) { return _mm256_mul_ps(_mm256_div_ps(softcap_ps(a, gc), one_plus_exp_neg_ps(a)), softcap_ps(b, uc)); });
}

void cpu_expert_swiglu_clamped_avx2(const float* g, const float* u, float* out, float gate_max, float up_limit, int n) {
    // The limit comes first: these instructions return their second operand where one is NaN, as the scalar's comparisons do.
    const __m256 gm = _mm256_set1_ps(gate_max), hi = _mm256_set1_ps(up_limit), lo = _mm256_set1_ps(-up_limit);
    gated(g, u, out, n, [=](__m256 a, __m256 b) { return _mm256_mul_ps(silu_ps(_mm256_min_ps(gm, a)), _mm256_max_ps(lo, _mm256_min_ps(hi, b))); });
}

void cpu_expert_gelu_tanh_avx2(const float* g, const float* u, float* out, int n) {
    gated(g, u, out, n, [](__m256 a, __m256 b) { return _mm256_mul_ps(gelu_tanh_ps(a), b); });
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
void cpu_expert_swiglu_clamped_avx2(const float*, const float*, float*, float, float, int) {}
void cpu_expert_gelu_tanh_avx2(const float*, const float*, float*, int) {}
void cpu_expert_relu2_capped_avx2(float*, float, int) {}

}  // namespace basalt::backend::common

#endif
