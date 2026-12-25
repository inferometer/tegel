// src/oldgpu/prompt_host_scaled_avx2.cpp - products_scaled in 256-bit lanes: eight weight rows at a time, a lane an output
// value. A step's 32 weights of each row are unpacked once and meet every row of the feed; the eight integer dots become
// one vector, so a lane's sum takes the steps in the scalar code's order with its fused operation.
#include "oldgpu/prompt_host_isa.hpp"

#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

#include <algorithm>
#include <cstring>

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

}  // namespace basalt::oldgpu::prompt_host

#else

namespace basalt::oldgpu::prompt_host {

void products_scaled_avx2(const ScaledForm&, const uint8_t*, int64_t, int64_t, const uint8_t* const*, int64_t, int, float* const*) {}

}  // namespace basalt::oldgpu::prompt_host

#endif
