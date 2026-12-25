// src/backend/common/cpu_expert_rows.hpp - what the AVX2 row kernels of the CPU expert engine share: the loop over a
// row's blocks, the order of its sums (expert_math.hpp) and the helpers of the decoders.
//
// Included only by the files built with the AVX2 flags, one per family of formats.  A decoder is a struct with kElems and
// kBytes of a block, Block (what the groups of a block share, built from the family's tables and the block) and
// group(t, k, blk, i, g): the block's i-th group of 32 weights, in element order, rounded as the scalar decoder does.
// With `static constexpr bool kUnpacked = true` group() gives them in the order in which 32 bytes unpack to 32-bit lanes:
// vector m holds elements 4 m .. 4 m + 3 and 16 + 4 m .. 16 + 4 m + 3.
#pragma once

#include "basalt/backend/types.hpp"

#include <immintrin.h>

#include <bit>
#include <cstdint>
#include <cstring>

namespace basalt::backend::common {

/// out[t][r] = row r of `w` dot act[t] for t in [0, nt), r in [0, rows).
struct RowJob {
    const uint8_t* w;
    int64_t row_bytes;
    int cols;
    const float* const* act;
    int nt;
    float* const* out;
    int rows;
};

/// The rows of one family; false, with nothing written, for a format of another one or for columns that are not whole
/// blocks.
bool cpu_expert_rows_classic(QuantFormat fmt, const RowJob& job);
bool cpu_expert_rows_kq(QuantFormat fmt, const RowJob& job);
bool cpu_expert_rows_fp(QuantFormat fmt, const RowJob& job);
bool cpu_expert_rows_iq1(QuantFormat fmt, const RowJob& job);

namespace {

/// For the decoders that read no table.
struct NoTables {};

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

/// The low half plus the high one.
inline __m128 halves_ps(__m256 v) { return _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)); }
/// Four lanes added at distance 2, then 1.
inline float hsum_ps(__m128 v) {
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    return _mm_cvtss_f32(_mm_add_ss(v, _mm_movehdup_ps(v)));
}

/// The 32 weights of one group, in element order.
struct Group {
    __m256 v[4];
};

/// Sixteen small integers as the upper two bytes of their floats; the lower two are zero up to 8 significant bits.
struct NibbleFloats {
    alignas(16) uint8_t b2[16], b3[16];
    constexpr NibbleFloats(const int (&v)[16], float unit = 1.0f) : b2{}, b3{} {
        for (int i = 0; i < 16; ++i) {
            const uint32_t u = std::bit_cast<uint32_t>(static_cast<float>(v[i]) * unit);
            b2[i] = static_cast<uint8_t>(u >> 16);
            b3[i] = static_cast<uint8_t>(u >> 24);
        }
    }
};

/// 16 table bytes in both lanes.
inline __m256i byte_table(const uint8_t* p) {
    return _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(p)));
}

/// 32 floats in kUnpacked's order from their upper two bytes, one byte of each per element in element order.
inline void upper_bytes_floats(__m256i b2, __m256i b3, Group& g) {
    const __m256i lo = _mm256_unpacklo_epi8(b2, b3), hi = _mm256_unpackhi_epi8(b2, b3), zero = _mm256_setzero_si256();
    g.v[0] = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, lo));
    g.v[1] = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, lo));
    g.v[2] = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, hi));
    g.v[3] = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, hi));
}

/// The same from nibble codes; b2 and b3 are the halves of a NibbleFloats table.
inline void unpack_floats(__m256i codes, const uint8_t* b2, const uint8_t* b3, Group& g) {
    upper_bytes_floats(_mm256_shuffle_epi8(byte_table(b2), codes), _mm256_shuffle_epi8(byte_table(b3), codes), g);
}
inline void unpack_floats(__m256i codes, const NibbleFloats& t, Group& g) { unpack_floats(codes, t.b2, t.b3, g); }

/// The same from byte codes less an integer.  A code in the low bits of the float 2^23 adds itself to it; `offset` is 2^23
/// plus the integer.
inline void byte_floats(__m256i codes, __m256 offset, Group& g) {
    const __m256i zero = _mm256_setzero_si256(), top = _mm256_set1_epi16(0x4B00);
    const __m256i lo = _mm256_unpacklo_epi8(codes, zero), hi = _mm256_unpackhi_epi8(codes, zero);
    g.v[0] = _mm256_sub_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(lo, top)), offset);
    g.v[1] = _mm256_sub_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(lo, top)), offset);
    g.v[2] = _mm256_sub_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(hi, top)), offset);
    g.v[3] = _mm256_sub_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(hi, top)), offset);
}
inline __m256 code_offset(int bias) { return _mm256_set1_ps(8388608.0f + static_cast<float>(bias)); }

inline __m256i load32(const uint8_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }

/// The low nibbles of 16 bytes, then the high ones: 32 codes in element order.
inline __m256i split_nibbles(const uint8_t* q) {
    const __m128i b = load16(q), low = _mm_set1_epi8(0x0F);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(b, low)), _mm_and_si128(_mm_srli_epi16(b, 4), low), 1);
}

inline void scale_group(__m256 scale, Group& g) {
    g.v[0] = _mm256_mul_ps(scale, g.v[0]);
    g.v[1] = _mm256_mul_ps(scale, g.v[1]);
    g.v[2] = _mm256_mul_ps(scale, g.v[2]);
    g.v[3] = _mm256_mul_ps(scale, g.v[3]);
}

/// 16 bytes in the order in which scale_pair reads the floats made of them: 0 2 4 6 1 3 5 7, and the same of the last eight.
inline __m128i pair_order(__m128i s) {
    return _mm_shuffle_epi8(s, _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15));
}
/// The scales of the two halves of group i in kUnpacked's order: scale 2 i in the low lane, 2 i + 1 in the high one.
inline __m256 scale_pair(const float* scales, int i) {
    const __m256 v = _mm256_load_ps(scales + 2 * (i & 4));
    switch (i & 3) {
        case 0: return _mm256_permute_ps(v, 0x00);
        case 1: return _mm256_permute_ps(v, 0x55);
        case 2: return _mm256_permute_ps(v, 0xAA);
        default: return _mm256_permute_ps(v, 0xFF);
    }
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

/// d * (k + 1/2) * unit for the 4-bit k; exact, so the order of the products does not matter.
struct HalfSteps {
    float v[16];
};
constexpr HalfSteps half_steps(float unit) {
    HalfSteps h{};
    for (int k = 0; k < 16; ++k) h.v[k] = (0.5f + static_cast<float>(k)) * unit;
    return h;
}

/// A block's fp16 scale in every lane.
struct BlockScale {
    __m256 d;
    explicit BlockScale(uint16_t half) : d(_mm256_set1_ps(half_to_f32(half))) {}
    template <typename Tab>
    BlockScale(const Tab&, const uint8_t* blk) : BlockScale(u16(blk)) {}
    __m256 step(const HalfSteps& steps, uint32_t k) const { return _mm256_mul_ps(_mm256_broadcast_ss(&steps.v[k]), d); }
};

inline __m256 bytes_ps(uint64_t v) {
    return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(v))));
}

/// Asks for the bytes a block of the row will need some blocks later: the processor's own prefetch stops at every page
/// and starts late in a new expert.  It keeps up with the two-bit formats.
template <typename Dec>
inline void fetch_ahead(const uint8_t* blk, int b) {
    constexpr int kAhead = 2048;
    if (Dec::kBytes * 8 < Dec::kElems * 3 || (Dec::kBytes <= 32 && (b & 1) != 0)) return;
    for (int at = 0; at < Dec::kBytes; at += 64) _mm_prefetch(reinterpret_cast<const char*>(blk + kAhead + at), _MM_HINT_T0);
}

template <typename Dec>
inline constexpr bool kUnpackedOrder = requires { requires Dec::kUnpacked; };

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
    template <bool Unpacked>
    inline float sum() const {
        if constexpr (Unpacked)
            return hsum_ps(_mm_add_ps(_mm_add_ps(halves_ps(a0), halves_ps(a2)), _mm_add_ps(halves_ps(a1), halves_ps(a3))));
        return hsum_ps(halves_ps(_mm256_add_ps(_mm256_add_ps(a0, a2), _mm256_add_ps(a1, a3))));
    }
};

/// Dots of one row with T tokens.  A lone token takes a row at a time as well: decoding a group takes longer than its
/// additions wait on each other, and the memory's prefetcher follows one row better than two.
template <typename Dec, int T, typename Tab>
inline void dot_row(const Tab& t, const uint8_t* row, int cols, const float* const* act, float* const* out, int r) {
    static_assert(T == 1 || T == 2);
    Acc s0, s1;
    const float* x0 = act[0];
    const float* x1 = act[T - 1];
    constexpr int kGroups = Dec::kElems / 32;
    for (int b = 0; b < cols / Dec::kElems; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * Dec::kBytes;
        fetch_ahead<Dec>(blk, b);
        const typename Dec::Block k(t, blk);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
        for (int i = 0; i < kGroups; ++i) {
            const size_t at = static_cast<size_t>(b * kGroups + i) * 32;
            Group g;
            Dec::group(t, k, blk, i, g);
            s0.add(g, x0 + at);
            if constexpr (T == 2) s1.add(g, x1 + at);
        }
    }
    out[0][r] = s0.template sum<kUnpackedOrder<Dec>>();
    if constexpr (T == 2) out[1][r] = s1.template sum<kUnpackedOrder<Dec>>();
}

/// Token pairs share a decoded row.
template <typename Dec, typename Tab>
inline void all_rows(const Tab& tab, const RowJob& j) {
    const auto row = [&](int r) { return j.w + static_cast<size_t>(r) * static_cast<size_t>(j.row_bytes); };
    if (j.nt > 1)
        for (int r = 0; r < j.rows; ++r)
            for (int t = 0; t + 1 < j.nt; t += 2) dot_row<Dec, 2>(tab, row(r), j.cols, j.act + t, j.out + t, r);
    if (j.nt & 1)
        for (int r = 0; r < j.rows; ++r)
            dot_row<Dec, 1>(tab, row(r), j.cols, j.act + (j.nt - 1), j.out + (j.nt - 1), r);
}

/// Room for n floats at a cache line, the thread's own and kept for its next call; null when there is none.
inline float* reorder_room(size_t n) {
    struct Room {
        void* p = nullptr;
        size_t n = 0;
        ~Room() { _mm_free(p); }
    };
    static thread_local Room room;
    if (room.n < n) {
        _mm_free(room.p);
        room.p = _mm_malloc(n * sizeof(float), 64);
        room.n = room.p == nullptr ? 0 : n;
    }
    return static_cast<float*>(room.p);
}

template <typename Dec, typename Tab>
bool rows_impl(const Tab& tab, const RowJob& j) {
    if (j.cols % Dec::kElems != 0) return false;
    if constexpr (!kUnpackedOrder<Dec>) {
        all_rows<Dec>(tab, j);
    } else {
        // Activations are reordered for an even number of tokens at a time, so that pairs share a decoded row.
        constexpr int kFloats = 16384, kTokens = 32;
        const int fit = kFloats / j.cols & ~1, most = fit < 2 ? 2 : fit < kTokens ? fit : kTokens;
        float* x = reorder_room(static_cast<size_t>(most) * static_cast<size_t>(j.cols));
        if (x == nullptr) return false;
        for (int from = 0; from < j.nt; from += most) {
            const float* act[kTokens];
            const int nt = j.nt - from < most ? j.nt - from : most;
            for (int t = 0; t < nt; ++t) {
                float* o = x + static_cast<size_t>(t) * static_cast<size_t>(j.cols);
                act[t] = o;
                for (const float *i = j.act[from + t], *end = i + j.cols; i != end; i += 32, o += 32)
                    for (int m = 0; m < 4; ++m)
                        _mm256_store_ps(o + 8 * m, _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(i + 4 * m)),
                                                                        _mm_loadu_ps(i + 4 * m + 16), 1));
            }
            all_rows<Dec>(tab, {j.w, j.row_bytes, j.cols, act, nt, j.out + from, j.rows});
        }
    }
    return true;
}

}  // namespace
}  // namespace basalt::backend::common
