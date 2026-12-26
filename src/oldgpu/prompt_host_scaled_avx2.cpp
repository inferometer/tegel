// src/oldgpu/prompt_host_scaled_avx2.cpp - products_scaled in 256-bit lanes: eight weight rows at a time, a lane an output
// value. A step's 32 weights of each row are unpacked once and meet every row of the feed; the eight integer dots become
// one vector, so a lane's sum takes the steps in the scalar code's order with its fused operation.
#include "oldgpu/prompt_host_isa.hpp"

#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <vector>

namespace basalt::oldgpu::prompt_host {

void products_scaled_avx2(const ScaledForm& form, const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out) {
    constexpr int kLanes = 8, kMostRows = 32;   // weight rows a pass, and rows of the feed
    const int64_t steps = cols / 32;
    const __m256i table = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(form.values)));
    const __m128i low = _mm_set1_epi8(15);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int at = 0; at < n; at += kMostRows) {
        const int some = std::min(n - at, kMostRows);
        for (int64_t first = 0; first < w_rows; first += kLanes) {
            const uint8_t* wr[kLanes];   // the last rows repeat where the matrix ends
            for (int r = 0; r < kLanes; ++r) wr[r] = w + std::min<int64_t>(first + r, w_rows - 1) * steps * form.bytes;
            __m256 sums[kMostRows];
            for (int i = 0; i < some; ++i) sums[i] = _mm256_setzero_ps();
            for (int64_t j = 0; j < steps; ++j) {
                __m256i value[kLanes], size[kLanes];   // a weight's value and its magnitude
                alignas(32) float scale[kLanes];
                for (int r = 0; r < kLanes; ++r) {
                    const uint8_t* p = wr[r] + j * form.bytes;
                    const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + form.head));
                    const __m256i halves = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q, 4), low), _mm_and_si128(q, low));
                    value[r] = _mm256_shuffle_epi8(table, halves), size[r] = _mm256_abs_epi8(value[r]);
                    scale[r] = form.scale(p);
                }
                const __m256 scales = _mm256_load_ps(scale);
                for (int i = 0; i < some; ++i) {
                    const uint8_t* x = rows[at + i] + (j / 4) * stride;
                    const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 16 + 32 * (j % 4)));
                    __m256i m[kLanes];
                    for (int r = 0; r < kLanes; ++r) m[r] = _mm256_madd_epi16(_mm256_maddubs_epi16(size[r], _mm256_sign_epi8(c, value[r])), ones);
                    // eight sums of eight: row r's to lane r
                    const __m256i a = _mm256_hadd_epi32(_mm256_hadd_epi32(m[0], m[1]), _mm256_hadd_epi32(m[2], m[3]));
                    const __m256i b = _mm256_hadd_epi32(_mm256_hadd_epi32(m[4], m[5]), _mm256_hadd_epi32(m[6], m[7]));
                    const __m256i dots = _mm256_set_m128i(_mm_add_epi32(_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1)),
                                                          _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1)));
                    sums[i] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(dots), scales), _mm256_broadcast_ss(reinterpret_cast<const float*>(x + 4 * (j % 4))), sums[i]);
                }
            }
            for (int i = 0; i < some; ++i) {
                alignas(32) float lanes[kLanes];
                _mm256_store_ps(lanes, sums[i]);
                std::memcpy(out[at + i] + first, lanes, static_cast<size_t>(std::min<int64_t>(kLanes, w_rows - first)) * sizeof(float));
            }
        }
    }
}

/// product_columns in 256-bit lanes. A step's dots are sums of 16-bit products, widened before they can overflow
/// (a weight is at most 12 and a code 127: 21 columns fit); a step whose 32 codes are all zero adds +0 to every sum, which
/// changes none of them, and is left out with its columns.
void products_columns_avx2(const ScaledForm& form, const uint8_t* w, int64_t n_out, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out) {
    constexpr int kMostNarrow = 16;   // columns added in 16 bits
    const int64_t steps = cols / 32, groups = n_out / 32;
    const uint8_t* lanes = w + steps * n_out * form.head;
    const __m256i table = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(form.values)));
    const __m128i low = _mm_set1_epi8(15);
    std::vector<__m256i> narrow(static_cast<size_t>(2 * groups)), wide(static_cast<size_t>(4 * groups));   // by 32 rows: 2 x 16 and 4 x 8 dots
    std::vector<__m256> sums(static_cast<size_t>(4 * groups));
    for (int i = 0; i < n; ++i) {
        std::fill(sums.begin(), sums.end(), _mm256_setzero_ps());
        for (int64_t j = 0; j < steps; ++j) {
            const uint8_t* x = rows[i] + (j / 4) * stride;
            const int8_t* c = reinterpret_cast<const int8_t*>(x + 16 + 32 * (j % 4));
            uint32_t some = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c)), _mm256_setzero_si256())));
            if (some == 0) continue;
            std::fill(wide.begin(), wide.end(), _mm256_setzero_si256());
            std::fill(narrow.begin(), narrow.end(), _mm256_setzero_si256());
            const auto widen = [&] {
                for (int64_t g = 0; g < 2 * groups; ++g) {
                    __m256i& v = narrow[static_cast<size_t>(g)];
                    wide[static_cast<size_t>(2 * g)] = _mm256_add_epi32(wide[static_cast<size_t>(2 * g)], _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v)));
                    wide[static_cast<size_t>(2 * g + 1)] = _mm256_add_epi32(wide[static_cast<size_t>(2 * g + 1)], _mm256_cvtepi16_epi32(_mm256_extracti128_si256(v, 1)));
                    v = _mm256_setzero_si256();
                }
            };
            for (int added = 0; some != 0; some &= some - 1) {
                const int l = std::countr_zero(some);
                const __m256i code = _mm256_set1_epi16(c[l]);
                const uint8_t* q = lanes + (l * steps + j) * (n_out / 2);
                for (int64_t g = 0; g < groups; ++g) {   // 16 bytes: rows 32 g to 32 g + 15 in the low halves, the next 16 in the high ones
                    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 16 * g));
                    const __m256i value = _mm256_shuffle_epi8(table, _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(b, 4), low), _mm_and_si128(b, low)));
                    __m256i* to = &narrow[static_cast<size_t>(2 * g)];
                    to[0] = _mm256_add_epi16(to[0], _mm256_mullo_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(value)), code));
                    to[1] = _mm256_add_epi16(to[1], _mm256_mullo_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(value, 1)), code));
                }
                if (++added % kMostNarrow == 0) widen();
            }
            widen();
            const __m256 scale = _mm256_broadcast_ss(reinterpret_cast<const float*>(x + 4 * (j % 4)));
            const uint8_t* e = w + j * n_out * form.head;   // the rows' scales: ScaledForm::scale
            for (int64_t k = 0; k < 4 * groups; ++k) {
                __m256 of_rows;
                if (form.exponent) {
                    const __m256i byte = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(e + 8 * k)));
                    of_rows = _mm256_castsi256_ps(_mm256_blendv_epi8(_mm256_slli_epi32(_mm256_sub_epi32(byte, _mm256_set1_epi32(1)), 23),
                                                                     _mm256_sllv_epi32(_mm256_set1_epi32(0x00200000), byte), _mm256_cmpgt_epi32(_mm256_set1_epi32(2), byte)));
                } else {
                    of_rows = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(e + 16 * k)));
                }
                sums[static_cast<size_t>(k)] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(wide[static_cast<size_t>(k)]), of_rows), scale, sums[static_cast<size_t>(k)]);
            }
        }
        for (int64_t k = 0; k < 4 * groups; ++k) _mm256_storeu_ps(out[i] + 8 * k, sums[static_cast<size_t>(k)]);
    }
}

}  // namespace basalt::oldgpu::prompt_host

#else

namespace basalt::oldgpu::prompt_host {

void products_scaled_avx2(const ScaledForm&, const uint8_t*, int64_t, int64_t, const uint8_t* const*, int64_t, int, float* const*) {}
void products_columns_avx2(const ScaledForm&, const uint8_t*, int64_t, int64_t, const uint8_t* const*, int64_t, int, float* const*) {}

}  // namespace basalt::oldgpu::prompt_host

#endif
