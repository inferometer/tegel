// src/oldgpu/prompt_host_avx512.cpp - prompt_host's products in 512-bit lanes: sixteen weight rows at a time, a lane an output
// value. As in prompt_host_avx2.cpp a vector holds four values of each weight row and meets the same four codes of a row of
// the feed, so a step's integer dots add up lane by lane, and a lane's sum takes the 32-value steps in the scalar code's
// order with its fused operations. The byte dot product wants one unsigned factor: signed weights are kept 128 higher, and
// a step's dots start at -128 times the sum of its codes. Reached behind cpu_avx512_ok().
#include "oldgpu/prompt_host_isa.hpp"

#if defined(__x86_64__) || defined(_M_X64)

#include "oldgpu/prompt_host_avx512.hpp"

#include <bit>

namespace basalt::oldgpu::prompt_host {
namespace {

/// The values of the 16 half-byte codes, 128 higher.
inline __m512i raised_table(const int8_t* values) {
    return _mm512_xor_si512(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(values))), _mm512_set1_epi8(-128));
}

/// A step's 32 weights of each row, raised: the low halves of 16 bytes, then their high halves.
inline void raised_step(const uint8_t* const* wr, int64_t at, __m512i table, __m512i (&value)[kFours]) {
    const __m512i low = _mm512_set1_epi8(15);
    __m512i a[4];
    load_fours(wr, at, a);
    for (int j = 0; j < 4; ++j) {
        value[j] = _mm512_shuffle_epi8(table, _mm512_and_si512(a[j], low));
        value[4 + j] = _mm512_shuffle_epi8(table, _mm512_and_si512(_mm512_srli_epi16(a[j], 4), low));
    }
}

/// Step j of raised weights for every row of the pass. `starts`: raised_starts of the pass' first row.
inline void add_raised_step(const __m512i (&value)[kFours], __m512 scale, int64_t j, int64_t steps, const int32_t* starts, const uint8_t* const* rows, int64_t stride, int some, __m512* sums) {
    for (int i = 0; i < some; ++i) {
        const uint8_t* x = rows[i] + (j / 4) * stride;
        const uint8_t* c = x + 16 + 32 * (j % 4);
        __m512i dots = _mm512_set1_epi32(starts[i * steps + j]);
        for (int k = 0; k < kFours; ++k) dots = _mm512_dpbusd_epi32(dots, value[k], four_codes(c, k));
        float of_row;
        std::memcpy(&of_row, x + 4 * (j % 4), 4);
        sums[i] = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(dots), scale), _mm512_set1_ps(of_row), sums[i]);
    }
}

/// ScaledForm::scale of an MXFP4 exponent byte a lane.
inline __m512 exponent_scales(__m512i byte) {
    const __m512i normal = _mm512_slli_epi32(_mm512_sub_epi32(byte, _mm512_set1_epi32(1)), 23);
    return _mm512_castsi512_ps(_mm512_mask_sllv_epi32(normal, _mm512_cmplt_epu32_mask(byte, _mm512_set1_epi32(2)), _mm512_set1_epi32(0x00200000), byte));
}

}  // namespace

void products_iq4_xs_avx512(const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out) {
    constexpr int64_t kBlock = 136;   // 256 values: scale, 8 six-bit scales (2 + 4 bytes), 128 bytes of codes
    const int64_t blocks = cols / 256, steps = cols / 32;
    const __m512i table = raised_table(scaled_form(backend::QuantFormat::IQ4_NL)->values);
    const int32_t* starts = raised_starts(128, 32, cols, rows, stride, n);
    each_pass(w, w_rows, blocks * kBlock, n, out, [&](const uint8_t* const* wr, int at, int some, __m512* sums) {
        for (int64_t b = 0; b < blocks; ++b) {
            __m512i head[4];
            load_fours(wr, b * kBlock, head);
            fetch_next(wr, blocks * kBlock, b, kBlock);
            const __m512 d = halves_ps(head[0], 0);
            for (int s = 0; s < 8; ++s) {
                // six bits: the low four from the second four bytes, the high two from the upper half of the first
                const __m512i four = _mm512_and_si512(_mm512_srli_epi32(head[1], static_cast<unsigned>(4 * s)), _mm512_set1_epi32(15));
                const __m512i two = _mm512_and_si512(_mm512_srli_epi32(head[0], static_cast<unsigned>(12 + 2 * s)), _mm512_set1_epi32(48));
                const __m512 scale = _mm512_mul_ps(d, _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_or_si512(four, two), _mm512_set1_epi32(32))));
                __m512i value[kFours];
                raised_step(wr, b * kBlock + 8 + 16 * s, table, value);
                add_raised_step(value, scale, 8 * b + s, steps, starts + at * steps, rows + at, stride, some, sums);
            }
        }
    });
}

void products_scaled_avx512(const ScaledForm& form, const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out) {
    const int64_t steps = cols / 32;
    const __m512i table = raised_table(form.values);
    const int32_t* starts = raised_starts(128, 32, cols, rows, stride, n);
    each_pass(w, w_rows, steps * form.bytes, n, out, [&](const uint8_t* const* wr, int at, int some, __m512* sums) {
        for (int64_t j = 0; j < steps; ++j) {
            __m512i head[4], value[kFours];
            load_fours(wr, j * form.bytes, head);
            fetch_next(wr, steps * form.bytes, j, form.bytes);
            const __m512 scale = form.exponent ? exponent_scales(_mm512_and_si512(head[0], _mm512_set1_epi32(255))) : halves_ps(head[0], 0);
            raised_step(wr, j * form.bytes + form.head, table, value);
            add_raised_step(value, scale, j, steps, starts + at * steps, rows + at, stride, some, sums);
        }
    });
}

void products_q4_k_avx512(const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out) {
    constexpr int64_t kBlock = 144;   // 256 values: scale, minimum, 8 six-bit scales and minima (12 bytes), 128 bytes of codes
    const int64_t blocks = cols / 256;
    // a step's scale and minimum are products of halves, rounded to a half
    const auto half_product = [](__m512 a, __m512i b) {
        return _mm512_cvtph_ps(_mm512_cvtps_ph(_mm512_mul_ps(a, _mm512_cvtepi32_ps(b)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    };
    each_pass(w, w_rows, blocks * kBlock, n, out, [&](const uint8_t* const* wr, int at, int some, __m512* sums) {
        const __m512i low = _mm512_set1_epi8(15), four = _mm512_set1_epi32(15), two = _mm512_set1_epi32(48), six = _mm512_set1_epi32(63);
        for (int64_t b = 0; b < blocks; ++b) {
            __m512i head[4];
            load_fours(wr, b * kBlock, head);
            fetch_next(wr, blocks * kBlock, b, kBlock);
            const __m512 d = halves_ps(head[0], 0), least = halves_ps(_mm512_xor_si512(head[0], _mm512_set1_epi32(INT32_MIN)), 16);
            __m512 scale[8], minimum[8];
            for (int t = 0; t < 4; ++t) {
                // the first four steps have a byte each, the others their low four bits in a half byte and the high two above the first's
                const unsigned by = static_cast<unsigned>(8 * t);
                const __m512i a = _mm512_srli_epi32(head[1], by), m = _mm512_srli_epi32(head[2], by), c = _mm512_srli_epi32(head[3], by);
                scale[t] = half_product(d, _mm512_and_si512(a, six));
                minimum[t] = half_product(least, _mm512_and_si512(m, six));
                scale[4 + t] = half_product(d, _mm512_or_si512(_mm512_and_si512(c, four), _mm512_and_si512(_mm512_srli_epi32(a, 2), two)));
                minimum[4 + t] = half_product(least, _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32(c, 4), four), _mm512_and_si512(_mm512_srli_epi32(m, 2), two)));
            }
            for (int s = 0; s < 8; s += 2) {   // two steps: the low and the high halves of 32 bytes
                __m512i first[4], second[4], value[2][kFours];
                load_fours(wr, b * kBlock + 16 + 16 * s, first), load_fours(wr, b * kBlock + 32 + 16 * s, second);
                for (int j = 0; j < 4; ++j) {
                    value[0][j] = _mm512_and_si512(first[j], low), value[1][j] = _mm512_and_si512(_mm512_srli_epi16(first[j], 4), low);
                    value[0][4 + j] = _mm512_and_si512(second[j], low), value[1][4 + j] = _mm512_and_si512(_mm512_srli_epi16(second[j], 4), low);
                }
                for (int i = 0; i < some; ++i) {
                    const uint8_t* x = rows[at + i] + (2 * b + s / 4) * stride;
                    __m512 sum = sums[i];
                    for (int h = 0; h < 2; ++h) {
                        const int t = s % 4 + h;
                        uint64_t pair = 0;   // the row's scale and its sum
                        std::memcpy(&pair, x + 4 * t, 4);
                        const __m128 of_row = _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<long long>(pair)));
                        __m512i dots = _mm512_setzero_si512();
                        for (int j = 0; j < kFours; ++j) dots = _mm512_dpbusd_epi32(dots, value[h][j], four_codes(x + 16 + 32 * t, j));
                        sum = _mm512_fmadd_ps(_mm512_mul_ps(scale[s + h], _mm512_broadcastss_ps(of_row)), _mm512_cvtepi32_ps(dots), sum);
                        sum = _mm512_fmadd_ps(minimum[s + h], _mm512_broadcastss_ps(_mm_movehdup_ps(of_row)), sum);
                    }
                    sums[i] = sum;
                }
            }
        }
    });
}

/// Four columns whose codes are not zero at a time; a step whose 32 codes are all zero is left out with its columns, as in
/// prompt_host_scaled_avx2.cpp.
void products_mxfp4_columns_avx512(const uint8_t* w, int64_t n_out, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out) {
    const int64_t steps = cols / 32, groups = n_out / 32;
    const uint8_t* lanes = w + steps * n_out;
    const __m512i table = raised_table(scaled_form(backend::QuantFormat::MXFP4)->values), low = _mm512_set1_epi8(15);
    // byte r of each of four columns to lane r
    const __m512i together = _mm512_add_epi32(_mm512_mullo_epi32(_mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0), _mm512_set1_epi32(0x01010101)),
                                              _mm512_set1_epi32(0x30201000));
    auto* dots = static_cast<__m512i*>(lanes_room(2 * n_out));   // by 16 rows: their dots, and their sums
    auto* sums = reinterpret_cast<__m512*>(dots + 2 * groups);
    for (int i = 0; i < n; ++i) {
        for (int64_t k = 0; k < 2 * groups; ++k) sums[k] = _mm512_setzero_ps();
        for (int64_t j = 0; j < steps; ++j) {
            const uint8_t* x = rows[i] + (j / 4) * stride;
            const int8_t* c = reinterpret_cast<const int8_t*>(x + 16 + 32 * (j % 4));
            const __m256i codes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c));
            uint32_t some = _mm256_test_epi8_mask(codes, codes);
            if (some == 0) continue;
            int total = 0;
            for (int l = 0; l < 32; ++l) total += c[l];
            for (int64_t k = 0; k < 2 * groups; ++k) dots[k] = _mm512_set1_epi32(-128 * total);
            while (some != 0) {
                const uint8_t* q[4];
                int8_t code[4] = {0, 0, 0, 0};
                for (int k = 0; k < 4; ++k) {   // where the columns end the first one fills up, times zero
                    q[k] = k > 0 ? q[0] : nullptr;
                    if (some == 0) continue;
                    const int l = std::countr_zero(some);
                    some &= some - 1;
                    q[k] = lanes + (l * steps + j) * (n_out / 2), code[k] = c[l];
                }
                const __m512i four = four_codes(reinterpret_cast<const uint8_t*>(code), 0);
                for (int64_t g = 0; g < groups; ++g) {   // 16 bytes a column: rows 32 g to 32 g + 15 in the low halves, the next 16 in the high ones
                    __m512i b = _mm512_inserti32x4(_mm512_castsi128_si512(load128(q[0] + 16 * g)), load128(q[1] + 16 * g), 1);
                    b = _mm512_inserti32x4(_mm512_inserti32x4(b, load128(q[2] + 16 * g), 2), load128(q[3] + 16 * g), 3);
                    b = _mm512_permutexvar_epi8(together, b);
                    __m512i* to = dots + 2 * g;
                    to[0] = _mm512_dpbusd_epi32(to[0], _mm512_shuffle_epi8(table, _mm512_and_si512(b, low)), four);
                    to[1] = _mm512_dpbusd_epi32(to[1], _mm512_shuffle_epi8(table, _mm512_and_si512(_mm512_srli_epi16(b, 4), low)), four);
                }
            }
            float of_row;
            std::memcpy(&of_row, x + 4 * (j % 4), 4);
            const uint8_t* e = w + j * n_out;   // a row's exponent byte
            for (int64_t k = 0; k < 2 * groups; ++k) {
                const __m512 scale = exponent_scales(_mm512_cvtepu8_epi32(load128(e + 16 * k)));
                sums[k] = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(dots[k]), scale), _mm512_set1_ps(of_row), sums[k]);
            }
        }
        for (int64_t k = 0; k < 2 * groups; ++k) _mm512_storeu_ps(out[i] + 16 * k, sums[k]);
    }
}

}  // namespace basalt::oldgpu::prompt_host

#else

namespace basalt::oldgpu::prompt_host {

void products_iq4_xs_avx512(const uint8_t*, int64_t, int64_t, const uint8_t* const*, int64_t, int, float* const*) {}
void products_q4_k_avx512(const uint8_t*, int64_t, int64_t, const uint8_t* const*, int64_t, int, float* const*) {}
void products_scaled_avx512(const ScaledForm&, const uint8_t*, int64_t, int64_t, const uint8_t* const*, int64_t, int, float* const*) {}
void products_mxfp4_columns_avx512(const uint8_t*, int64_t, int64_t, const uint8_t* const*, int64_t, int, float* const*) {}

}  // namespace basalt::oldgpu::prompt_host

#endif
