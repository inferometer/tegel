// src/oldgpu/prompt_host_low_bit_avx512.cpp - products_low_bit in 512-bit lanes, sixteen weight rows at a time as in
// prompt_host_avx512.cpp. A grid lies by the bytes of its entries, so that byte k of 64 entries is looked up at once in
// registers. The entries are kept 128 higher; negated as bytes they are what 128 less the value is.
#include "oldgpu/prompt_host_isa.hpp"

#if defined(__x86_64__) || defined(_M_X64)

#include "oldgpu/prompt_host_avx512.hpp"

namespace basalt::oldgpu::prompt_host {
namespace {

constexpr int kMostWords = 28;   // 4-byte words of a block behind its scale

/// A word of every lane's bytes moved so that byte l of lane r is byte 4 l + r % 4 of lane r's quarter, or back.
inline __m512i turned(__m512i v) { return _mm512_shuffle_epi8(v, _mm512_broadcast_i32x4(_mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15))); }

/// Byte `s % 4` of word s / 4 of `words` in every byte of its lane.
inline __m512i byte_of(const __m512i* words, int s) {
    return _mm512_shuffle_epi8(words[s / 4], _mm512_add_epi8(_mm512_broadcast_i32x4(_mm_setr_epi32(0, 0x04040404, 0x08080808, 0x0C0C0C0C)), _mm512_set1_epi8(static_cast<char>(s % 4))));
}

/// Byte k of 64 entries of a grid of 2^Bits: `low` has the low eight bits of their numbers, high[] a mask for each bit above.
template <int Bits>
inline __m512i look_up(const uint8_t* plane, __m512i low, __mmask64 seventh, const __mmask64* high) {
    __m512i v[1 << (Bits - 8)];
    for (int k = 0; k < 1 << (Bits - 8); ++k) {
        const uint8_t* t = plane + 256 * k;
        const auto half = [&](int at) { return _mm512_permutex2var_epi8(_mm512_load_si512(t + at), low, _mm512_load_si512(t + at + 64)); };
        v[k] = _mm512_mask_blend_epi8(seventh, half(0), half(128));
    }
    for (int bit = 8; bit < Bits; ++bit)
        for (int k = 0; k < 1 << (Bits - 1 - bit); ++k) v[k] = _mm512_mask_blend_epi8(high[bit - 8], v[2 * k], v[2 * k + 1]);
    return v[0];
}

/// The entries whose numbers `low` and `high` hold turned: bytes 0 to 3 of entry l of every row go to value[Stride * l], and bytes
/// 4 to 7 of a grid of eights to the vector behind it.
template <int Bits, int Stride>
inline void entries(const uint8_t* planes, __m512i low, const __mmask64* high, __m512i* value) {
    const __mmask64 seventh = _mm512_movepi8_mask(low);
    for (int half = 0; half < Stride; ++half) {
        __m512i p[4];
        for (int k = 0; k < 4; ++k) p[k] = look_up<Bits>(planes + (static_cast<size_t>(4 * half + k) << Bits), low, seventh, high);
        const __m512i a = _mm512_unpacklo_epi8(p[0], p[1]), b = _mm512_unpackhi_epi8(p[0], p[1]);
        const __m512i c = _mm512_unpacklo_epi8(p[2], p[3]), e = _mm512_unpackhi_epi8(p[2], p[3]);
        value[half] = _mm512_unpacklo_epi16(a, c), value[Stride + half] = _mm512_unpackhi_epi16(a, c);
        value[2 * Stride + half] = _mm512_unpacklo_epi16(b, e), value[3 * Stride + half] = _mm512_unpackhi_epi16(b, e);
    }
}

/// Negates the values whose sign is set: 32 bits a lane.
inline void sign(__m512i signs, __m512i (&value)[kFours]) {
    for (int j = 0; j < kFours; ++j) {
        const __mmask64 minus = _mm512_test_epi8_mask(byte_of(&signs, j / 2), _mm512_set1_epi32(j % 2 == 0 ? 0x08040201 : static_cast<int>(0x80402010u)));
        value[j] = _mm512_mask_sub_epi8(value[j], minus, _mm512_setzero_si512(), value[j]);
    }
}
/// The signs of the numbers in the low seven bits of every byte.
inline __m512i signs_of(const uint8_t* table, __m512i sevens) { return _mm512_permutex2var_epi8(_mm512_load_si512(table), sevens, _mm512_load_si512(table + 64)); }
/// Bytes from bits 0, 7, 14 and 21 of every lane on.
inline __m512i sevens(__m512i word) { return _mm512_multishift_epi64_epi8(_mm512_set1_epi64(0x352E2720150E0700LL), word); }

/// d * (2 k + 1) * unit, exact; k: four bits of each lane from `at` on.
inline __m512 odd_scale(__m512 d, __m512i word, int at, float unit) {
    const __m512i k = _mm512_and_si512(_mm512_srli_epi32(word, static_cast<unsigned>(at)), _mm512_set1_epi32(15));
    return _mm512_mul_ps(_mm512_mul_ps(d, _mm512_set1_ps(unit)), _mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_add_epi32(k, k), _mm512_set1_epi32(1))));
}

// A type: how much higher its values are kept, and a step's values and scales from the words of sixteen rows' blocks.
struct Iq2Xxs {
    static constexpr int kRaise = 128;
    static void step(const LowBitGrid& g, const __m512i* q, int s, __m512 d, __m512i (&value)[kFours], __m512 (&scale)[2]) {
        const __m512i word = q[2 * s + 1];
        entries<8, 2>(g.planes, turned(q[2 * s]), nullptr, value);
        sign(signs_of(g.signs, sevens(word)), value);
        scale[0] = odd_scale(d, word, 28, 0.125f);
    }
};
struct Iq2Xs {
    static constexpr int kRaise = 128;
    static void step(const LowBitGrid& g, const __m512i* q, int s, __m512 d, __m512i (&value)[kFours], __m512 (&scale)[2]) {
        // 16 bits an entry: nine of its number and seven of its signs
        const __m512i even = _mm512_set1_epi32(0x00FF00FF), a = q[2 * s], b = q[2 * s + 1];
        const auto bytes = [&](__m512i lo, __m512i hi) {   // bytes 0 and 2 of both, in the order of the entries
            lo = _mm512_and_si512(lo, even), hi = _mm512_and_si512(hi, even);
            lo = _mm512_or_si512(lo, _mm512_srli_epi32(lo, 8)), hi = _mm512_or_si512(hi, _mm512_srli_epi32(hi, 8));
            return _mm512_mask_blend_epi16(0xAAAAAAAAu, lo, _mm512_slli_epi32(hi, 16));
        };
        const __m512i upper = bytes(_mm512_srli_epi16(a, 8), _mm512_srli_epi16(b, 8));
        const __mmask64 high = _mm512_test_epi8_mask(turned(upper), _mm512_set1_epi8(1));
        entries<9, 2>(g.planes, turned(bytes(a, b)), &high, value);
        sign(signs_of(g.signs, _mm512_srli_epi16(upper, 1)), value);
        scale[0] = odd_scale(d, q[16 + s / 4], 8 * (s % 4), 0.125f), scale[1] = odd_scale(d, q[16 + s / 4], 8 * (s % 4) + 4, 0.125f);
    }
};
struct Iq2S {
    static constexpr int kRaise = 128;
    static void step(const LowBitGrid& g, const __m512i* q, int s, __m512 d, __m512i (&value)[kFours], __m512 (&scale)[2]) {
        const __m512i bits = turned(byte_of(q + 16, s));   // two an entry
        const __mmask64 high[2] = {_mm512_test_epi8_mask(bits, _mm512_broadcast_i32x4(_mm_setr_epi32(0x01010101, 0x04040404, 0x10101010, 0x40404040))),
                                   _mm512_test_epi8_mask(bits, _mm512_broadcast_i32x4(_mm_setr_epi32(0x02020202, 0x08080808, 0x20202020, static_cast<int>(0x80808080u))))};
        entries<10, 2>(g.planes, turned(q[s]), high, value);
        sign(q[8 + s], value);
        scale[0] = odd_scale(d, q[18 + s / 4], 8 * (s % 4), 0.125f), scale[1] = odd_scale(d, q[18 + s / 4], 8 * (s % 4) + 4, 0.125f);
    }
};
struct Iq3Xxs {
    static constexpr int kRaise = 128;
    static void step(const LowBitGrid& g, const __m512i* q, int s, __m512 d, __m512i (&value)[kFours], __m512 (&scale)[2]) {
        for (int h = 0; h < 2; ++h) entries<8, 1>(g.planes, turned(q[2 * s + h]), nullptr, value + 4 * h);
        sign(signs_of(g.signs, sevens(q[16 + s])), value);
        scale[0] = odd_scale(d, q[16 + s], 28, 0.25f);
    }
};
struct Iq3S {
    static constexpr int kRaise = 128;
    static void step(const LowBitGrid& g, const __m512i* q, int s, __m512 d, __m512i (&value)[kFours], __m512 (&scale)[2]) {
        const __m512i bits = turned(byte_of(q + 16, s));   // one an entry
        const __m128i of[2] = {_mm_setr_epi32(0x01010101, 0x02020202, 0x04040404, 0x08080808), _mm_setr_epi32(0x10101010, 0x20202020, 0x40404040, static_cast<int>(0x80808080u))};
        for (int h = 0; h < 2; ++h) {
            const __mmask64 high = _mm512_test_epi8_mask(bits, _mm512_broadcast_i32x4(of[h]));
            entries<9, 1>(g.planes, turned(q[2 * s + h]), &high, value + 4 * h);
        }
        sign(q[18 + s], value);
        scale[0] = odd_scale(d, q[26], 4 * s, 1.0f);
    }
};
struct Q2_0 {
    static constexpr int kRaise = 1;
    static void step(const LowBitGrid&, const __m512i* q, int s, __m512 d, __m512i (&value)[kFours], __m512 (&scale)[2]) {
        for (int j = 0; j < kFours; ++j) {   // a byte's four codes to a byte each
            const __m512i at = _mm512_set1_epi64(0x2624222006040200LL + 0x0808080808080808LL * (j % 4));
            value[j] = _mm512_and_si512(_mm512_multishift_epi64_epi8(at, q[2 * s + j / 4]), _mm512_set1_epi8(3));
        }
        scale[0] = d;
    }
};

template <typename Type, bool Halves>
void products_of(const LowBitForm& form, const LowBitGrid& grid, const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out) {
    const int64_t blocks = cols / form.values, steps = cols / 32;
    const int in_block = form.values / 32, words = (form.bytes - 2) / 4;
    constexpr int kOf = Halves ? 16 : 32;
    const int32_t* starts = raised_starts(Type::kRaise, kOf, cols, rows, stride, n);
    each_pass(w, w_rows, blocks * form.bytes, n, out, [&](const uint8_t* const* wr, int at, int some, __m512* sums) {
        for (int64_t b = 0; b < blocks; ++b) {
            const int64_t block = b * form.bytes;
            fetch_next(wr, blocks * form.bytes, b, form.bytes);
            __m512i q[kMostWords];   // word k behind the scale, of row r in lane r; the last four end with the block
            for (int k = 0; k < words; k += 4) {
                __m512i four[4];
                const int from = std::min(k, words - 4);
                load_fours(wr, block + 2 + 4 * from, four);
                for (int m = 0; m < 4; ++m) q[from + m] = four[m];
            }
            __m512i first[4];
            load_fours(wr, block, first);
            const __m512 d = halves_ps(first[0], 0);
            for (int s = 0; s < in_block; ++s) {
                __m512i value[kFours];
                __m512 scale[2];
                Type::step(grid, q, s, d, value, scale);
                const int64_t j = b * in_block + s;
                for (int i = 0; i < some; ++i) {
                    const uint8_t* x = rows[at + i] + (j / 4) * stride;
                    const uint8_t* c = x + 16 + 32 * (j % 4);
                    float of_row;
                    std::memcpy(&of_row, x + 4 * (j % 4), 4);
                    const int32_t* start = starts + 32 / kOf * ((at + i) * steps + j);
                    __m512i dots = _mm512_set1_epi32(start[0]);
                    for (int k = 0; k < kOf / 4; ++k) dots = _mm512_dpbusd_epi32(dots, value[k], four_codes(c, k));
                    const __m512 a = _mm512_cvtepi32_ps(dots);
                    if constexpr (Halves) {
                        __m512i others = _mm512_set1_epi32(start[1]);
                        for (int k = 4; k < kFours; ++k) others = _mm512_dpbusd_epi32(others, value[k], four_codes(c, k));
                        sums[i] = _mm512_fmadd_ps(_mm512_set1_ps(of_row), _mm512_fmadd_ps(a, scale[0], _mm512_mul_ps(_mm512_cvtepi32_ps(others), scale[1])), sums[i]);
                    } else {
                        sums[i] = _mm512_fmadd_ps(_mm512_mul_ps(a, scale[0]), _mm512_set1_ps(of_row), sums[i]);
                    }
                }
            }
        }
    });
}

}  // namespace

void products_low_bit_avx512(backend::QuantFormat f, const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out) {
    using backend::QuantFormat;
    const LowBitForm& form = *low_bit_form(f);
    const LowBitGrid grid = low_bit_grid(f);
    switch (f) {
        case QuantFormat::IQ2_XXS: return products_of<Iq2Xxs, false>(form, grid, w, w_rows, cols, rows, stride, n, out);
        case QuantFormat::IQ2_XS: return products_of<Iq2Xs, true>(form, grid, w, w_rows, cols, rows, stride, n, out);
        case QuantFormat::IQ2_S: return products_of<Iq2S, true>(form, grid, w, w_rows, cols, rows, stride, n, out);
        case QuantFormat::IQ3_XXS: return products_of<Iq3Xxs, false>(form, grid, w, w_rows, cols, rows, stride, n, out);
        case QuantFormat::IQ3_S: return products_of<Iq3S, false>(form, grid, w, w_rows, cols, rows, stride, n, out);
        default: return products_of<Q2_0, false>(form, grid, w, w_rows, cols, rows, stride, n, out);
    }
}

}  // namespace basalt::oldgpu::prompt_host

#else

namespace basalt::oldgpu::prompt_host {

void products_low_bit_avx512(backend::QuantFormat, const uint8_t*, int64_t, int64_t, const uint8_t* const*, int64_t, int, float* const*) {}

}  // namespace basalt::oldgpu::prompt_host

#endif
