// src/oldgpu/prompt_host_avx2.cpp - prompt_host's products in 256-bit lanes: eight weight rows at a time, each row of the
// feed against them while they are unpacked. A lane is one output value, so its sum takes the 32-value steps in the
// scalar code's order with the scalar code's fused operations. Compiled for AVX2 and reached behind cpu_avx2_ok().
#include "oldgpu/prompt_host_isa.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstring>

namespace basalt::oldgpu::prompt_host {
namespace {

constexpr int kLanes = 8;    // weight rows a pass
constexpr int kSteps = 8;    // 32-value steps of a 256-value block
constexpr int kMostRows = 32;   // rows of the feed a pass over the weights

/// Lane r: the sum of a[r]'s eight numbers.
inline __m256i lane_sums(const __m256i* a) {
    const __m256i u0 = _mm256_hadd_epi32(_mm256_hadd_epi32(a[0], a[1]), _mm256_hadd_epi32(a[2], a[3]));
    const __m256i u1 = _mm256_hadd_epi32(_mm256_hadd_epi32(a[4], a[5]), _mm256_hadd_epi32(a[6], a[7]));
    return _mm256_add_epi32(_mm256_permute2x128_si256(u0, u1, 0x20), _mm256_permute2x128_si256(u0, u1, 0x31));
}

inline float half_to_float(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return _cvtsh_ss(h);
}

/// The rows of one group: the last ones repeat the group's last row where the matrix ends.
inline void group_rows(const uint8_t* w, int64_t first, int64_t w_rows, int64_t row_bytes, const uint8_t** rows) {
    for (int r = 0; r < kLanes; ++r) rows[r] = w + std::min<int64_t>(first + r, w_rows - 1) * row_bytes;
}

inline void store_lanes(__m256 sum, float* out, int64_t first, int64_t w_rows) {
    if (first + kLanes <= w_rows) return _mm256_storeu_ps(out + first, sum);
    alignas(32) float lanes[kLanes];
    _mm256_store_ps(lanes, sum);
    std::memcpy(out + first, lanes, static_cast<size_t>(w_rows - first) * sizeof(float));
}

}  // namespace

void products_iq4_xs_avx2(const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out) {
    constexpr int64_t kBlock = 136;
    const int64_t blocks = cols / 256;
    const __m256i table = _mm256_broadcastsi128_si256(_mm_setr_epi8(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113));
    const __m256i low = _mm256_set1_epi8(15), ones = _mm256_set1_epi16(1), thirty_two = _mm256_set1_epi32(32);
    for (int at = 0; at < n; at += kMostRows) {
        const int some = std::min(n - at, kMostRows);
        for (int64_t first = 0; first < w_rows; first += kLanes) {
            const uint8_t* wr[kLanes];
            group_rows(w, first, w_rows, blocks * kBlock, wr);
            __m256 sums[kMostRows];
            for (int i = 0; i < some; ++i) sums[i] = _mm256_setzero_ps();
            for (int64_t b = 0; b < blocks; ++b) {
                alignas(32) __m256i value[kSteps][kLanes], size[kSteps][kLanes];   // a weight's value and its magnitude
                alignas(32) int32_t ls[kSteps][kLanes];
                alignas(32) float d[kLanes];
                __m256 scale[kSteps];
                for (int r = 0; r < kLanes; ++r) {
                    const uint8_t* p = wr[r] + b * kBlock;
                    uint16_t high;
                    std::memcpy(&high, p + 2, 2);
                    d[r] = half_to_float(p);
                    for (int s = 0; s < kSteps; ++s) {   // 32 values: the low halves of 16 bytes, then their high halves
                        const __m256i q = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 8 + 16 * s)));
                        const __m256i v = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_blend_epi32(q, _mm256_srli_epi16(q, 4), 0xF0), low));
                        value[s][r] = v, size[s][r] = _mm256_abs_epi8(v);
                        ls[s][r] = ((p[4 + s / 2] >> (4 * (s % 2))) & 15) | (((high >> (2 * s)) & 3) << 4);
                    }
                }
                const __m256 dv = _mm256_load_ps(d);
                for (int s = 0; s < kSteps; ++s)
                    scale[s] = _mm256_mul_ps(dv, _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(ls[s])), thirty_two)));
                for (int i = 0; i < some; ++i) {
                    __m256 sum = sums[i];
                    for (int s = 0; s < kSteps; ++s) {
                        const uint8_t* x = rows[at + i] + (2 * b + s / 4) * stride;
                        const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 16 + 32 * (s % 4)));
                        __m256i dots[kLanes];
                        for (int r = 0; r < kLanes; ++r)
                            dots[r] = _mm256_madd_epi16(_mm256_maddubs_epi16(size[s][r], _mm256_sign_epi8(c, value[s][r])), ones);
                        const __m256 product = _mm256_mul_ps(_mm256_cvtepi32_ps(lane_sums(dots)), scale[s]);
                        sum = _mm256_fmadd_ps(product, _mm256_broadcast_ss(reinterpret_cast<const float*>(x + 4 * (s % 4))), sum);
                    }
                    sums[i] = sum;
                }
            }
            for (int i = 0; i < some; ++i) store_lanes(sums[i], out[at + i], first, w_rows);
        }
    }
}

void products_q4_k_avx2(const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out) {
    constexpr int64_t kBlock = 144;
    const int64_t blocks = cols / 256;
    const __m256i low = _mm256_set1_epi8(15), ones = _mm256_set1_epi16(1);
    // a step's scale and minimum are products of halves, rounded to a half
    const auto half_product = [](__m256 a, const int32_t* b) {
        const __m256 p = _mm256_mul_ps(a, _mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(b))));
        return _mm256_cvtph_ps(_mm256_cvtps_ph(p, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    };
    for (int at = 0; at < n; at += kMostRows) {
        const int some = std::min(n - at, kMostRows);
        for (int64_t first = 0; first < w_rows; first += kLanes) {
            const uint8_t* wr[kLanes];
            group_rows(w, first, w_rows, blocks * kBlock, wr);
            __m256 sums[kMostRows];
            for (int i = 0; i < some; ++i) sums[i] = _mm256_setzero_ps();
            for (int64_t b = 0; b < blocks; ++b) {
                alignas(32) __m256i value[kSteps][kLanes];
                alignas(32) int32_t scales[kSteps][kLanes], minima[kSteps][kLanes];
                alignas(32) float d[kLanes], least[kLanes];
                __m256 scale[kSteps], minimum[kSteps];
                for (int r = 0; r < kLanes; ++r) {
                    const uint8_t* p = wr[r] + b * kBlock;
                    const uint8_t* k = p + 4;
                    d[r] = half_to_float(p), least[r] = -half_to_float(p + 2);
                    for (int s = 0; s < kSteps; ++s) {   // 32 values: a half of each of 32 bytes
                        scales[s][r] = s < 4 ? k[s] & 63 : (k[s + 4] & 15) | ((k[s - 4] >> 6) << 4);
                        minima[s][r] = s < 4 ? k[s + 4] & 63 : (k[s + 4] >> 4) | ((k[s] >> 6) << 4);
                    }
                    for (int s = 0; s < kSteps; s += 2) {
                        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16 + 16 * s));
                        value[s][r] = _mm256_and_si256(q, low), value[s + 1][r] = _mm256_and_si256(_mm256_srli_epi16(q, 4), low);
                    }
                }
                const __m256 dv = _mm256_load_ps(d), lv = _mm256_load_ps(least);
                for (int s = 0; s < kSteps; ++s) scale[s] = half_product(dv, scales[s]), minimum[s] = half_product(lv, minima[s]);
                for (int i = 0; i < some; ++i) {
                    __m256 sum = sums[i];
                    for (int half = 0; half < 2; ++half) {
                        const uint8_t* x = rows[at + i] + (2 * b + half) * stride;
                        alignas(32) float of_row[8];   // per step the row's scale, then its sum
                        _mm256_store_ps(of_row, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x))));
                        for (int t = 0; t < 4; ++t) {
                            const int s = 4 * half + t;
                            const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 16 + 32 * t));
                            __m256i dots[kLanes];
                            for (int r = 0; r < kLanes; ++r) dots[r] = _mm256_madd_epi16(_mm256_maddubs_epi16(value[s][r], c), ones);
                            sum = _mm256_fmadd_ps(_mm256_mul_ps(scale[s], _mm256_broadcast_ss(of_row + 2 * t)), _mm256_cvtepi32_ps(lane_sums(dots)), sum);
                            sum = _mm256_fmadd_ps(minimum[s], _mm256_broadcast_ss(of_row + 2 * t + 1), sum);
                        }
                    }
                    sums[i] = sum;
                }
            }
            for (int i = 0; i < some; ++i) store_lanes(sums[i], out[at + i], first, w_rows);
        }
    }
}

}  // namespace basalt::oldgpu::prompt_host
