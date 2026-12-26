// src/backend/common/cpu_expert_rows_by_column.cpp - AVX2 kernel of an MXFP4 or Q4_0 matrix stored by column
// (expert_math::ByColumn).
//
// Columns of zero activations are neither read nor multiplied.  The other ones are added lane by lane in the order of
// expert_math.hpp, so a row has the bits of the kernel that reads the matrix by row.
#include "backend/common/cpu_expert_kernels.hpp"
#include "backend/common/expert_math.hpp"

#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include "backend/common/cpu_expert_rows.hpp"

namespace basalt::backend::common {
namespace {

using expert_math::ByColumn;
using expert_math::kLanes;

constexpr int kMostRows = 128, kMostBlocks = 256;
constexpr int kGroupRows = 32;

/// A type: its codes as floats and the scales of 32 rows, which lie one after another, in kUnpacked's order.
struct Mxfp4 {
    static constexpr int kScaleBytes = 1;
    static constexpr NibbleFloats kCodes{{0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}, 0.5f};
    /// 2^(e - 127) of the exponent bytes.
    static inline void scales(const uint8_t* e, Group& s) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(e)), zero = _mm256_setzero_si256();
        const __m256i least = _mm256_set1_epi16(0x0040);   // 2^-127 has no exponent bit
        const __m256i lo = _mm256_max_epi16(_mm256_srli_epi16(_mm256_unpacklo_epi8(zero, v), 1), least);
        const __m256i hi = _mm256_max_epi16(_mm256_srli_epi16(_mm256_unpackhi_epi8(zero, v), 1), least);
        s.v[0] = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, lo));
        s.v[1] = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, lo));
        s.v[2] = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, hi));
        s.v[3] = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, hi));
    }
};
struct Q4_0 {
    static constexpr int kScaleBytes = 2;
    static constexpr NibbleFloats kCodes{{-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7}};
    static inline void scales(const uint8_t* e, Group& s) {
        for (int v = 0; v < 4; ++v)   // rows 4 v to 4 v + 3, and the ones 16 after them
            s.v[v] = _mm256_cvtph_ps(_mm_unpacklo_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(e + 8 * v)),
                                                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(e + 32 + 8 * v))));
    }
};

/// A column whose activation is not zero.
struct Column {
    uint32_t code;   // where its codes for the first row are
    uint32_t block;
    float x;
};

/// All of them, lane after lane.
struct Columns {
    int start[kLanes + 1];
    uint32_t live[kMostBlocks];   // a bit per lane
    Column list[kMostBlocks * kLanes];

    Columns(const ByColumn& at, int r0, const float* x) {
        const int blocks = at.cols / kLanes;
        const __m256 zero = _mm256_setzero_ps();
        int n[kLanes] = {};
        for (int b = 0; b < blocks; ++b) {
            live[b] = 0;
            for (int v = 0; v < 4; ++v) {
                const __m256 on = _mm256_cmp_ps(_mm256_loadu_ps(x + b * kLanes + 8 * v), zero, _CMP_NEQ_UQ);
                live[b] |= static_cast<uint32_t>(_mm256_movemask_ps(on)) << (8 * v);
            }
            for (uint32_t on = live[b]; on != 0; on &= on - 1) ++n[std::countr_zero(on)];
        }
        start[0] = 0;
        for (int l = 0; l < kLanes; ++l) start[l + 1] = start[l] + n[l], n[l] = start[l];
        for (int b = 0; b < blocks; ++b)
            for (uint32_t on = live[b]; on != 0; on &= on - 1) {
                const int l = std::countr_zero(on), c = b * kLanes + l;
                list[n[l]++] = {static_cast<uint32_t>(at.code(r0, c)), static_cast<uint32_t>(b), x[c]};
            }
    }
};

inline void prefetch(const uint8_t* p) { _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0); }

/// Rows [r0, r0 + rows) of one token, 32 at a time: their scales are made for all columns first.
template <class Type>
void one_token(const uint8_t* m, const ByColumn& at, int r0, int rows, const float* x, float* out) {
    const Columns columns(at, r0, x);
    const int blocks = at.cols / kLanes, n = columns.start[kLanes];
    alignas(32) float sum[kLanes][kMostRows];
    alignas(32) Group scale[kMostBlocks];
    constexpr int kBlocksAhead = 8, kColumnsAhead = 24;   // for the prefetches, at the first 32 rows
    for (int r = 0; r < rows; r += kGroupRows) {
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* e = m + at.scale(r0 + r, b * kLanes);
            if (r == 0)
                for (int s = 0; s < rows * Type::kScaleBytes; s += 64) prefetch(e + kBlocksAhead * at.rows * Type::kScaleBytes + s);
            if (columns.live[b] != 0) Type::scales(e, scale[b]);
        }
        for (int l = 0; l < kLanes; ++l) {
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            for (int i = columns.start[l]; i < columns.start[l + 1]; ++i) {
                const Column& k = columns.list[i];
                if (r == 0 && i + kColumnsAhead < n) prefetch(m + columns.list[i + kColumnsAhead].code);
                const __m256 xc = _mm256_broadcast_ss(&k.x);
                const Group& f = scale[k.block];
                Group w;
                unpack_floats(split_nibbles(m + k.code + r / 2), Type::kCodes.b2, Type::kCodes.b3, w);
                a0 = _mm256_fmadd_ps(_mm256_mul_ps(w.v[0], f.v[0]), xc, a0);
                a1 = _mm256_fmadd_ps(_mm256_mul_ps(w.v[1], f.v[1]), xc, a1);
                a2 = _mm256_fmadd_ps(_mm256_mul_ps(w.v[2], f.v[2]), xc, a2);
                a3 = _mm256_fmadd_ps(_mm256_mul_ps(w.v[3], f.v[3]), xc, a3);
            }
            float* o = sum[l] + r;
            _mm256_store_ps(o, a0);
            _mm256_store_ps(o + 8, a1);
            _mm256_store_ps(o + 16, a2);
            _mm256_store_ps(o + 24, a3);
        }
    }
    for (int off = kLanes / 2; off > 0; off /= 2)
        for (int l = 0; l < off; ++l)
            for (int r = 0; r < rows; r += 8)
                _mm256_store_ps(sum[l] + r, _mm256_add_ps(_mm256_load_ps(sum[l] + r), _mm256_load_ps(sum[l + off] + r)));
    for (int r = 0; r < rows; r += kGroupRows)   // back to the order of the rows
        for (int h = 0; h < 2; ++h) {
            const __m256 a = _mm256_load_ps(sum[0] + r + 16 * h), b = _mm256_load_ps(sum[0] + r + 16 * h + 8);
            _mm256_storeu_ps(out + r + 8 * h, _mm256_permute2f128_ps(a, b, 0x20));
            _mm256_storeu_ps(out + r + 8 * h + 16, _mm256_permute2f128_ps(a, b, 0x31));
        }
}

}  // namespace

bool cpu_expert_rows_by_column_avx2(QuantFormat fmt, const uint8_t* m, int n_rows, int cols, const float* const* act,
                                    int nt, float* const* out, int r0, int rows) {
    const bool q4_0 = fmt == QuantFormat::Q4_0;
    if (!q4_0 && fmt != QuantFormat::MXFP4) return false;
    const ByColumn at{n_rows, cols, q4_0 ? Q4_0::kScaleBytes : Mxfp4::kScaleBytes};
    if (cols / kLanes > kMostBlocks || r0 % kGroupRows != 0 || rows % kGroupRows != 0) return false;
    for (int t = 0; t < nt; ++t)
        for (int r = 0; r < rows; r += kMostRows) {
            const int some = rows - r < kMostRows ? rows - r : kMostRows;
            if (q4_0) one_token<Q4_0>(m, at, r0 + r, some, act[t], out[t] + r);
            else one_token<Mxfp4>(m, at, r0 + r, some, act[t], out[t] + r);
        }
    return true;
}

}  // namespace basalt::backend::common

#else

namespace basalt::backend::common {
bool cpu_expert_rows_by_column_avx2(QuantFormat, const uint8_t*, int, int, const float* const*, int, float* const*, int, int) {
    return false;
}
}  // namespace basalt::backend::common

#endif
