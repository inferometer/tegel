// src/oldgpu/prompt_host_low_bit_avx2.cpp - products_low_bit in 256-bit lanes, eight weight rows at a time as in
// prompt_host_avx2.cpp: a vector holds four values of each row. The values are kept `kRaise` higher, so that they are the
// byte product's unsigned factor without a step for the signs, and a step's dots start at -kRaise times the sum of its
// codes. The grids' entries are set side by side from the tables; the signs of eight rows are unpacked together.
#include "oldgpu/prompt_host_isa.hpp"

#if defined(__x86_64__) || defined(_M_X64)

#include "basalt/ggml/ggml.h"
#include "oldgpu/prompt_host_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

namespace basalt::oldgpu::prompt_host {
namespace {

using Rows = const uint8_t* const (&)[kLanes];
using Step = __m256i (&)[kFours];

/// The 4 bytes `at` bytes into each row.
inline __m256i words(Rows wr, int64_t at) {
    const auto four = [&](int r) {
        const __m128i a = _mm_insert_epi32(_mm_cvtsi32_si128(load32(wr[r] + at)), load32(wr[r + 1] + at), 1);
        const __m128i b = _mm_insert_epi32(_mm_cvtsi32_si128(load32(wr[r + 2] + at)), load32(wr[r + 3] + at), 1);
        return _mm_unpacklo_epi64(a, b);
    };
    return _mm256_inserti128_si256(_mm256_castsi128_si256(four(0)), four(4), 1);
}

/// Entries of eight values, entry(r) of row r: values 0 to 3 of every row, then 4 to 7.
template <typename Entry>
inline void set_eights(Entry entry, __m256i& first, __m256i& second) {
    const auto two = [&](int r) {
        return _mm_castsi128_pd(_mm_unpacklo_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(entry(r))), _mm_loadl_epi64(reinterpret_cast<const __m128i*>(entry(r + 1)))));
    };
    const __m256 a = _mm256_castpd_ps(_mm256_insertf128_pd(_mm256_castpd128_pd256(two(0)), two(4), 1));
    const __m256 b = _mm256_castpd_ps(_mm256_insertf128_pd(_mm256_castpd128_pd256(two(2)), two(6), 1));
    first = _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0x88)), second = _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0xDD));
}
/// Entries of four values.
template <typename Entry>
inline __m256i set_fours(Entry entry) {
    const auto four = [&](int r) {
        const __m128i a = _mm_unpacklo_epi32(_mm_loadu_si32(entry(r)), _mm_loadu_si32(entry(r + 1)));
        const __m128i b = _mm_unpacklo_epi32(_mm_loadu_si32(entry(r + 2)), _mm_loadu_si32(entry(r + 3)));
        return _mm_unpacklo_epi64(a, b);
    };
    return _mm256_inserti128_si256(_mm256_castsi128_si256(four(0)), four(4), 1);
}

/// The eighth sign of every seven: a byte's top bit makes its number of set bits even.
inline __m256i even_signs(__m256i seven) {
    const __m256i odd = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0)), low = _mm256_set1_epi8(15);
    const __m256i parity = _mm256_xor_si256(_mm256_shuffle_epi8(odd, _mm256_and_si256(seven, low)), _mm256_shuffle_epi8(odd, _mm256_and_si256(_mm256_srli_epi16(seven, 4), low)));
    return _mm256_or_si256(seven, parity);
}
/// Four times seven bits of a word to its bytes.
inline __m256i sevens(__m256i v) {
    const auto at = [&](int shift, int mask) { return _mm256_and_si256(_mm256_slli_epi32(v, shift), _mm256_set1_epi32(mask)); };
    return _mm256_or_si256(_mm256_or_si256(at(0, 0x7F), at(1, 0x7F00)), _mm256_or_si256(at(2, 0x7F0000), at(3, 0x7F000000)));
}

/// The numbers of four entries of each row, for the look-ups. `low`: their low eight bits, four bytes a row. Byte `k` of a row's
/// word in `upper` has the bits above: times places[l] those of entry l lie from bit 8 on, where `mask` keeps them.
struct Numbers {
    alignas(32) uint16_t at[kLanes][4];
    Numbers(__m256i low, __m256i upper, int k, __m128i places, int mask) {
        const __m256i byte = _mm256_set1_epi8(static_cast<char>(k)), none = _mm256_setzero_si256();
        const auto wide = [&](__m256i lows, __m128i of) {   // two rows of each half
            const __m256i high = _mm256_mullo_epi16(_mm256_shuffle_epi8(upper, _mm256_add_epi8(_mm256_broadcastsi128_si256(of), byte)), _mm256_broadcastsi128_si256(places));
            return _mm256_or_si256(lows, _mm256_and_si256(high, _mm256_set1_epi16(static_cast<short>(mask))));
        };
        const __m256i a = wide(_mm256_unpacklo_epi8(low, none), _mm_set_epi32(static_cast<int>(0x80048004u), static_cast<int>(0x80048004u), static_cast<int>(0x80008000u), static_cast<int>(0x80008000u)));
        const __m256i b = wide(_mm256_unpackhi_epi8(low, none), _mm_set_epi32(static_cast<int>(0x800C800Cu), static_cast<int>(0x800C800Cu), static_cast<int>(0x80088008u), static_cast<int>(0x80088008u)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(at[0]), _mm256_permute2x128_si256(a, b, 0x20));
        _mm256_store_si256(reinterpret_cast<__m256i*>(at[4]), _mm256_permute2x128_si256(a, b, 0x31));
    }
};

/// The step's values, raised, from their sizes and 32 sign bits a row.
template <int Raise>
inline void sign_and_raise(__m256i signs, Step value) {
    for (int j = 0; j < kFours; ++j) {
        const __m256i byte = _mm256_shuffle_epi8(signs, _mm256_add_epi8(_mm256_setr_epi32(0, 0x04040404, 0x08080808, 0x0C0C0C0C, 0, 0x04040404, 0x08080808, 0x0C0C0C0C), _mm256_set1_epi8(static_cast<char>(j / 2))));
        const __m256i bits = _mm256_set1_epi32(j % 2 == 0 ? 0x08040201 : static_cast<int>(0x80402010u));
        const __m256i minus = _mm256_cmpeq_epi8(_mm256_and_si256(byte, bits), bits);   // -v is ~v + 1
        value[j] = _mm256_add_epi8(_mm256_xor_si256(value[j], minus), _mm256_sub_epi8(_mm256_set1_epi8(Raise), minus));
    }
}

/// d * (2 k + 1) * unit, exact.
inline __m256 odd_scale(__m256 d, __m256i k, float unit) {
    return _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(unit)), _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_add_epi32(k, k), _mm256_set1_epi32(1))));
}

// A type: the most a raised value can be, and a step's values and scales from the eight rows' blocks.
struct Iq2Xxs {
    static constexpr int kRaise = 43, kMost = 86;
    static void step(Rows p, int s, __m256 d, Step value, __m256 (&scale)[2]) {
        const int64_t at = 2 + 8 * s;
        for (int l = 0; l < 4; ++l) set_eights([&](int r) { return &iq2xxs_grid[p[r][at + l]]; }, value[2 * l], value[2 * l + 1]);
        const __m256i word = words(p, at + 4);
        sign_and_raise<kRaise>(even_signs(sevens(word)), value);
        scale[0] = odd_scale(d, _mm256_srli_epi32(word, 28), 0.125f);
    }
};
struct Iq2Xs {
    static constexpr int kRaise = 43, kMost = 86;
    static void step(Rows p, int s, __m256 d, Step value, __m256 (&scale)[2]) {
        const int64_t at = 2 + 8 * s;
        for (int l = 0; l < 4; ++l) set_eights([&](int r) { return &iq2xs_grid[load32(p[r] + at + 2 * l) & 511]; }, value[2 * l], value[2 * l + 1]);
        // the signs are the upper seven bits of 16
        const __m256i a = _mm256_srli_epi16(words(p, at), 9), b = _mm256_srli_epi16(words(p, at + 4), 9);
        const __m256i pack = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 2, -1, -1, 4, 6, -1, -1, 8, 10, -1, -1, 12, 14, -1, -1));
        const __m256i pack_high = _mm256_broadcastsi128_si256(_mm_setr_epi8(-1, -1, 0, 2, -1, -1, 4, 6, -1, -1, 8, 10, -1, -1, 12, 14));
        sign_and_raise<kRaise>(even_signs(_mm256_or_si256(_mm256_shuffle_epi8(a, pack), _mm256_shuffle_epi8(b, pack_high))), value);
        halves(p, 66 + s, d, scale);
    }
    /// The byte at `at`: a scale for the first 16 values, one for the others.
    static void halves(Rows p, int64_t at, __m256 d, __m256 (&scale)[2]) {
        const __m256i byte = _mm256_setr_epi32(p[0][at], p[1][at], p[2][at], p[3][at], p[4][at], p[5][at], p[6][at], p[7][at]);
        scale[0] = odd_scale(d, _mm256_and_si256(byte, _mm256_set1_epi32(15)), 0.125f), scale[1] = odd_scale(d, _mm256_srli_epi32(byte, 4), 0.125f);
    }
};
struct Iq2S {
    static constexpr int kRaise = 43, kMost = 86;
    static void step(Rows p, int s, __m256 d, Step value, __m256 (&scale)[2]) {
        const int64_t at = 2 + 4 * s;
        const Numbers n(words(p, at), words(p, 66 + s / 4 * 4), s % 4, _mm_setr_epi16(256, 64, 16, 4, 256, 64, 16, 4), 0x300);
        for (int l = 0; l < 4; ++l) set_eights([&](int r) { return &iq2s_grid[n.at[r][l]]; }, value[2 * l], value[2 * l + 1]);
        sign_and_raise<kRaise>(words(p, at + 32), value);
        Iq2Xs::halves(p, 74 + s, d, scale);
    }
};
struct Iq3Xxs {
    static constexpr int kRaise = 62, kMost = 124;
    static void step(Rows p, int s, __m256 d, Step value, __m256 (&scale)[2]) {
        for (int j = 0; j < kFours; ++j) value[j] = set_fours([&](int r) { return &iq3xxs_grid[p[r][2 + 8 * s + j]]; });
        const __m256i word = words(p, 66 + 4 * s);
        sign_and_raise<kRaise>(even_signs(sevens(word)), value);
        scale[0] = odd_scale(d, _mm256_srli_epi32(word, 28), 0.25f);
    }
};
struct Iq3S {
    static constexpr int kRaise = 15, kMost = 30;
    static void step(Rows p, int s, __m256 d, Step value, __m256 (&scale)[2]) {
        const __m256i upper = words(p, 66 + s / 4 * 4);
        const Numbers n[2] = {{words(p, 2 + 8 * s), upper, s % 4, _mm_setr_epi16(256, 128, 64, 32, 256, 128, 64, 32), 0x100},
                              {words(p, 6 + 8 * s), upper, s % 4, _mm_setr_epi16(16, 8, 4, 2, 16, 8, 4, 2), 0x100}};
        for (int j = 0; j < kFours; ++j) value[j] = set_fours([&](int r) { return &iq3s_grid[n[j / 4].at[r][j % 4]]; });
        sign_and_raise<kRaise>(words(p, 74 + 4 * s), value);
        scale[0] = odd_scale(d, _mm256_and_si256(_mm256_srli_epi32(words(p, 106), 4 * s), _mm256_set1_epi32(15)), 1.0f);
    }
};
struct Q2_0 {
    static constexpr int kRaise = 1, kMost = 3;
    static void step(Rows p, int s, __m256 d, Step value, __m256 (&scale)[2]) {
        const __m256i two = _mm256_set1_epi8(3);
        for (int h = 0; h < 2; ++h) {
            // byte k of every row of a lane side by side, its four codes a byte each, then in a word
            const __m256i v = _mm256_shuffle_epi8(words(p, 2 + 8 * s + 4 * h), _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15)));
            const __m256i a = _mm256_and_si256(v, two), b = _mm256_and_si256(_mm256_srli_epi16(v, 2), two);
            const __m256i c = _mm256_and_si256(_mm256_srli_epi16(v, 4), two), e = _mm256_and_si256(_mm256_srli_epi16(v, 6), two);
            const __m256i ab = _mm256_unpacklo_epi8(a, b), ab2 = _mm256_unpackhi_epi8(a, b), ce = _mm256_unpacklo_epi8(c, e), ce2 = _mm256_unpackhi_epi8(c, e);
            value[4 * h] = _mm256_unpacklo_epi16(ab, ce), value[4 * h + 1] = _mm256_unpackhi_epi16(ab, ce);
            value[4 * h + 2] = _mm256_unpacklo_epi16(ab2, ce2), value[4 * h + 3] = _mm256_unpackhi_epi16(ab2, ce2);
        }
        scale[0] = d;
    }
};

/// The dots of values [from, to) with the codes at `c`. As many byte products as 16 bits hold are added before they are widened.
template <int Most>
inline __m256i dots(const __m256i (&value)[kFours], int from, int to, const uint8_t* c, __m256i sum) {
    constexpr int kNarrow = std::min(32767 / (2 * 128 * Most), 4);
    for (int j = from; j < to; j += kNarrow) {
        __m256i pairs = _mm256_maddubs_epi16(value[j], _mm256_set1_epi32(load32(c + 4 * j)));
        for (int k = 1; k < kNarrow; ++k) pairs = _mm256_add_epi16(pairs, _mm256_maddubs_epi16(value[j + k], _mm256_set1_epi32(load32(c + 4 * (j + k)))));
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
    }
    return sum;
}

template <typename Type, bool Halves>
void products_of(const LowBitForm& form, const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out) {
    const int64_t blocks = cols / form.values, steps = cols / 32;
    const int in_block = form.values / 32;
    constexpr int kOf = Halves ? 16 : 32;
    const int32_t* starts = raised_starts(Type::kRaise, kOf, cols, rows, stride, n);
    for (int at = 0; at < n; at += kMostRows) {
        const int some = std::min(n - at, kMostRows);
        for (int64_t first = 0; first < w_rows; first += kLanes) {
            const uint8_t* wr[kLanes];
            group_rows(w, first, w_rows, blocks * form.bytes, wr);
            __m256 sums[kMostRows];
            for (int i = 0; i < some; ++i) sums[i] = _mm256_setzero_ps();
            for (int64_t b = 0; b < blocks; ++b) {
                const uint8_t* p[kLanes];
                for (int r = 0; r < kLanes; ++r) p[r] = wr[r] + b * form.bytes;
                const auto half = [](const uint8_t* at) { return static_cast<short>(load32(at)); };
                const __m256 d = _mm256_cvtph_ps(_mm_setr_epi16(half(p[0]), half(p[1]), half(p[2]), half(p[3]), half(p[4]), half(p[5]), half(p[6]), half(p[7])));
                for (int s = 0; s < in_block; ++s) {
                    __m256i value[kFours];
                    __m256 scale[2];
                    Type::step(p, s, d, value, scale);
                    const int64_t j = b * in_block + s;
                    for (int i = 0; i < some; ++i) {
                        const uint8_t* x = rows[at + i] + (j / 4) * stride;
                        const uint8_t* c = x + 16 + 32 * (j % 4);
                        const __m256 of_row = _mm256_broadcast_ss(reinterpret_cast<const float*>(x + 4 * (j % 4)));
                        const int32_t* start = starts + 32 / kOf * ((at + i) * steps + j);
                        if constexpr (Halves) {
                            const __m256 a = _mm256_cvtepi32_ps(dots<Type::kMost>(value, 0, 4, c, _mm256_set1_epi32(start[0])));
                            const __m256 z = _mm256_cvtepi32_ps(dots<Type::kMost>(value, 4, 8, c, _mm256_set1_epi32(start[1])));
                            sums[i] = _mm256_fmadd_ps(of_row, _mm256_fmadd_ps(a, scale[0], _mm256_mul_ps(z, scale[1])), sums[i]);
                        } else {
                            const __m256 a = _mm256_cvtepi32_ps(dots<Type::kMost>(value, 0, 8, c, _mm256_set1_epi32(start[0])));
                            sums[i] = _mm256_fmadd_ps(_mm256_mul_ps(a, scale[0]), of_row, sums[i]);
                        }
                    }
                }
            }
            for (int i = 0; i < some; ++i) store_lanes(sums[i], out[at + i], first, w_rows);
        }
    }
}

}  // namespace

void products_low_bit_avx2(backend::QuantFormat f, const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out) {
    using backend::QuantFormat;
    const LowBitForm& form = *low_bit_form(f);
    switch (f) {
        case QuantFormat::IQ2_XXS: return products_of<Iq2Xxs, false>(form, w, w_rows, cols, rows, stride, n, out);
        case QuantFormat::IQ2_XS: return products_of<Iq2Xs, true>(form, w, w_rows, cols, rows, stride, n, out);
        case QuantFormat::IQ2_S: return products_of<Iq2S, true>(form, w, w_rows, cols, rows, stride, n, out);
        case QuantFormat::IQ3_XXS: return products_of<Iq3Xxs, false>(form, w, w_rows, cols, rows, stride, n, out);
        case QuantFormat::IQ3_S: return products_of<Iq3S, false>(form, w, w_rows, cols, rows, stride, n, out);
        default: return products_of<Q2_0, false>(form, w, w_rows, cols, rows, stride, n, out);
    }
}

}  // namespace basalt::oldgpu::prompt_host

#else

namespace basalt::oldgpu::prompt_host {

void products_low_bit_avx2(backend::QuantFormat, const uint8_t*, int64_t, int64_t, const uint8_t* const*, int64_t, int, float* const*) {}

}  // namespace basalt::oldgpu::prompt_host

#endif
