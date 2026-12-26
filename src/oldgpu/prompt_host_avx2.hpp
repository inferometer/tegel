// src/oldgpu/prompt_host_avx2.hpp - what the AVX2 files of prompt_host share; each compiles its own copy with its own flags.
#pragma once

#include <immintrin.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace basalt::oldgpu::prompt_host {
namespace {

constexpr int kLanes = 8;    // weight rows a pass
constexpr int kSteps = 8;    // 32-value steps of a 256-value block
constexpr int kFours = 8;    // four values of each weight row: the vectors of a step
constexpr int kMostRows = 32;   // rows of the feed a pass over the weights

inline float half_to_float(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

inline int load32(const uint8_t* p) {
    int v;
    std::memcpy(&v, p, 4);
    return v;
}

/// m[r] lane s becomes m[s] lane r.
inline void transpose(__m256* m) {
    __m256 t[8], u[8];
    for (int i = 0; i < 4; ++i) t[2 * i] = _mm256_unpacklo_ps(m[2 * i], m[2 * i + 1]), t[2 * i + 1] = _mm256_unpackhi_ps(m[2 * i], m[2 * i + 1]);
    for (int i = 0; i < 2; ++i) {
        u[4 * i] = _mm256_shuffle_ps(t[4 * i], t[4 * i + 2], 0x44), u[4 * i + 1] = _mm256_shuffle_ps(t[4 * i], t[4 * i + 2], 0xEE);
        u[4 * i + 2] = _mm256_shuffle_ps(t[4 * i + 1], t[4 * i + 3], 0x44), u[4 * i + 3] = _mm256_shuffle_ps(t[4 * i + 1], t[4 * i + 3], 0xEE);
    }
    for (int i = 0; i < 4; ++i) m[i] = _mm256_permute2f128_ps(u[i], u[i + 4], 0x20), m[i + 4] = _mm256_permute2f128_ps(u[i], u[i + 4], 0x31);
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

}  // namespace basalt::oldgpu::prompt_host
