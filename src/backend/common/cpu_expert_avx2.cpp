// src/backend/common/cpu_expert_avx2.cpp - AVX2/AVX/F16C row kernels for the shared CPU expert engine.
//
// Built with the AVX2 ISA flags (cmake/backend_targets.cmake sets them on this source); the engine calls these only
// after its runtime probe succeeds. Q4_0/Q8_0/Q4_K/IQ4_XS blocks are decoded straight to FP32 vectors and dotted
// against FP32 activations, matching the scalar oracle's values (only the FP32 summation order differs) without an
// activation-quantization step. A row is decoded once and reused across up to two tokens; the token chunk is the
// only loop nest dimension that changes with nt, so a token's output is independent of nt and of the thread count.
#include "backend/common/cpu_expert_kernels.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

namespace basalt::backend::common {
namespace {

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

inline float hsum_ps(__m256 v) {
    __m128 res = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

// Four independent accumulator chains per token keep the FMA latency off the critical path; the final reduction
// adds them pairwise into one horizontal sum.
template <int NT>
struct Acc4 {
    __m256 a0, a1, a2, a3;
    __m256 b0, b1, b2, b3;

    void clear() {
        a0 = a1 = a2 = a3 = _mm256_setzero_ps();
        if constexpr (NT == 2) b0 = b1 = b2 = b3 = _mm256_setzero_ps();
    }
};

inline void fma_one(__m256& acc, __m256 w, const float* x) {
    acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(x), acc);
}

template <int NT>
inline void add0(Acc4<NT>& acc, __m256 w, const float* const* act, size_t off) {
    fma_one(acc.a0, w, act[0] + off);
    if constexpr (NT == 2) fma_one(acc.b0, w, act[1] + off);
}
template <int NT>
inline void add1(Acc4<NT>& acc, __m256 w, const float* const* act, size_t off) {
    fma_one(acc.a1, w, act[0] + off);
    if constexpr (NT == 2) fma_one(acc.b1, w, act[1] + off);
}
template <int NT>
inline void add2(Acc4<NT>& acc, __m256 w, const float* const* act, size_t off) {
    fma_one(acc.a2, w, act[0] + off);
    if constexpr (NT == 2) fma_one(acc.b2, w, act[1] + off);
}
template <int NT>
inline void add3(Acc4<NT>& acc, __m256 w, const float* const* act, size_t off) {
    fma_one(acc.a3, w, act[0] + off);
    if constexpr (NT == 2) fma_one(acc.b3, w, act[1] + off);
}

template <int NT>
inline void finish(const Acc4<NT>& acc, float* const* out, int r) {
    const __m256 sa = _mm256_add_ps(_mm256_add_ps(acc.a0, acc.a1), _mm256_add_ps(acc.a2, acc.a3));
    out[0][r] = hsum_ps(sa);
    if constexpr (NT == 2) {
        const __m256 sb = _mm256_add_ps(_mm256_add_ps(acc.b0, acc.b1), _mm256_add_ps(acc.b2, acc.b3));
        out[1][r] = hsum_ps(sb);
    }
}

// ---- Q4_0: 18-byte block {fp16 d; 16 nibble bytes; low nibble = element 0..15, high = 16..31} -------------------
template <int NT>
inline void q4_0_row(const uint8_t* row, int nb, const float* const* act, float* const* out, int r) {
    Acc4<NT> acc;
    acc.clear();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * 18;
        const __m256 dv = _mm256_set1_ps(half_to_f32(u16(blk)));
        const __m128i qb = load16(blk + 2);
        const __m128i mask = _mm_set1_epi8(0x0F);
        const __m128i eight = _mm_set1_epi8(8);
        const __m128i lo = _mm_sub_epi8(_mm_and_si128(qb, mask), eight);
        const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(qb, 4), mask), eight);
        const size_t base = static_cast<size_t>(b) * 32;
        __m256 w = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), dv);
        add0(acc, w, act, base + 0);
        w = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), dv);
        add1(acc, w, act, base + 8);
        w = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), dv);
        add2(acc, w, act, base + 16);
        w = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), dv);
        add3(acc, w, act, base + 24);
    }
    finish(acc, out, r);
}

// ---- Q8_0: 34-byte block {fp16 d; int8 qs[32]} ------------------------------------------------------------------
template <int NT>
inline void q8_0_row(const uint8_t* row, int nb, const float* const* act, float* const* out, int r) {
    Acc4<NT> acc;
    acc.clear();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * 34;
        const __m256 dv = _mm256_set1_ps(half_to_f32(u16(blk)));
        const __m128i q0 = load16(blk + 2);
        const __m128i q1 = load16(blk + 18);
        const size_t base = static_cast<size_t>(b) * 32;
        __m256 w = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), dv);
        add0(acc, w, act, base + 0);
        w = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), dv);
        add1(acc, w, act, base + 8);
        w = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), dv);
        add2(acc, w, act, base + 16);
        w = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), dv);
        add3(acc, w, act, base + 24);
    }
    finish(acc, out, r);
}

// ---- Q4_K: 144-byte 256-value block {fp16 d; fp16 dmin; scales[12]; qs[128]} ------------------------------------
inline void q4k_scale_min(int j, const uint8_t* q, int& sc, int& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

inline __m256 q4k_chunk(__m128i bytes8, bool high, __m256 scale, __m256 minv) {
    __m128i nib;
    if (high)
        nib = _mm_and_si128(_mm_srli_epi16(bytes8, 4), _mm_set1_epi8(0x0F));
    else
        nib = _mm_and_si128(bytes8, _mm_set1_epi8(0x0F));
    const __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(nib));
    return _mm256_sub_ps(_mm256_mul_ps(qf, scale), minv);
}

template <int NT>
inline void q4_k_row(const uint8_t* row, int nb, const float* const* act, float* const* out, int r) {
    Acc4<NT> acc;
    acc.clear();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * 144;
        const float d = half_to_f32(u16(blk));
        const float mn = half_to_f32(u16(blk + 2));
        const uint8_t* scales = blk + 4;
        const uint8_t* q = blk + 16;
        const size_t blk_base = static_cast<size_t>(b) * 256;
        for (int g = 0; g < 4; ++g) {
            int sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
            q4k_scale_min(2 * g, scales, sc0, m0);
            q4k_scale_min(2 * g + 1, scales, sc1, m1);
            const __m256 scale0 = _mm256_set1_ps(d * static_cast<float>(sc0));
            const __m256 min0 = _mm256_set1_ps(mn * static_cast<float>(m0));
            const __m256 scale1 = _mm256_set1_ps(d * static_cast<float>(sc1));
            const __m256 min1 = _mm256_set1_ps(mn * static_cast<float>(m1));
            const uint8_t* qg = q + static_cast<size_t>(g) * 32;
            const size_t gbase = blk_base + static_cast<size_t>(g) * 64;
            // Low 32 values: qg bytes 0..31 low nibbles (elements 0..31 of the 64-value group).
            __m256 w = q4k_chunk(load8(qg + 0), false, scale0, min0);
            add0(acc, w, act, gbase + 0);
            w = q4k_chunk(load8(qg + 8), false, scale0, min0);
            add1(acc, w, act, gbase + 8);
            w = q4k_chunk(load8(qg + 16), false, scale0, min0);
            add2(acc, w, act, gbase + 16);
            w = q4k_chunk(load8(qg + 24), false, scale0, min0);
            add3(acc, w, act, gbase + 24);
            // High 32 values: same qg bytes high nibbles (elements 32..63).
            w = q4k_chunk(load8(qg + 0), true, scale1, min1);
            add0(acc, w, act, gbase + 32);
            w = q4k_chunk(load8(qg + 8), true, scale1, min1);
            add1(acc, w, act, gbase + 40);
            w = q4k_chunk(load8(qg + 16), true, scale1, min1);
            add2(acc, w, act, gbase + 48);
            w = q4k_chunk(load8(qg + 24), true, scale1, min1);
            add3(acc, w, act, gbase + 56);
        }
    }
    finish(acc, out, r);
}

// ---- IQ4_XS: 136-byte 256-value block {fp16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128]} ------------------------
inline __m256i iq4nl_table256() {
    alignas(16) static const int8_t kValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                                     1,    13,   25,  38,  53,  69,  89,  113};
    __m128i t;
    std::memcpy(&t, kValues, sizeof t);
    return _mm256_broadcastsi128_si256(t);
}

template <int NT>
inline void iq4_xs_row(const uint8_t* row, int nb, const float* const* act, float* const* out, int r) {
    Acc4<NT> acc;
    acc.clear();
    const __m256i table = iq4nl_table256();
    const __m128i mask = _mm_set1_epi8(0x0F);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * 136;
        const float d = half_to_f32(u16(blk));
        const uint16_t scales_h = u16(blk + 2);
        const uint8_t* scales_l = blk + 4;
        const uint8_t* qs = blk + 8;
        const size_t blk_base = static_cast<size_t>(b) * 256;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                           (((scales_h >> (2 * ib)) & 3) << 4);
            const __m256 scale = _mm256_set1_ps(d * static_cast<float>(ls - 32));
            const __m128i qb = load16(qs + static_cast<size_t>(ib) * 16);
            const __m128i lo = _mm_and_si128(qb, mask);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(qb, 4), mask);
            const __m256i codes = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
            const __m256i vals = _mm256_shuffle_epi8(table, codes);
            const __m128i v0 = _mm256_castsi256_si128(vals);
            const __m128i v1 = _mm256_extracti128_si256(vals, 1);
            const size_t base = blk_base + static_cast<size_t>(ib) * 32;
            __m256 w = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v0)), scale);
            add0(acc, w, act, base + 0);
            w = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v0, 8))), scale);
            add1(acc, w, act, base + 8);
            w = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v1)), scale);
            add2(acc, w, act, base + 16);
            w = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v1, 8))), scale);
            add3(acc, w, act, base + 24);
        }
    }
    finish(acc, out, r);
}

// One row for up to two tokens; token chunks of two run row-major inside the outer rows loop so one weight row stays
// hot in L1 while its tokens are processed.
template <typename Op>
inline void rows_impl(const uint8_t* w, int64_t row_bytes, int nb, const float* const* act, int nt, float* const* out,
                      int rows) {
    if (nt <= 0 || rows <= 0) return;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = w + static_cast<size_t>(r) * static_cast<size_t>(row_bytes);
        for (int t = 0; t + 1 < nt; t += 2) Op::template row<2>(row, nb, act + t, out + t, r);
        if (nt & 1) Op::template row<1>(row, nb, act + (nt - 1), out + (nt - 1), r);
    }
}

struct Q4_0Op {
    template <int NT>
    static inline void row(const uint8_t* r, int nb, const float* const* act, float* const* out, int ri) {
        q4_0_row<NT>(r, nb, act, out, ri);
    }
};
struct Q8_0Op {
    template <int NT>
    static inline void row(const uint8_t* r, int nb, const float* const* act, float* const* out, int ri) {
        q8_0_row<NT>(r, nb, act, out, ri);
    }
};
struct Q4_KOp {
    template <int NT>
    static inline void row(const uint8_t* r, int nb, const float* const* act, float* const* out, int ri) {
        q4_k_row<NT>(r, nb, act, out, ri);
    }
};
struct IQ4_XSOp {
    template <int NT>
    static inline void row(const uint8_t* r, int nb, const float* const* act, float* const* out, int ri) {
        iq4_xs_row<NT>(r, nb, act, out, ri);
    }
};

}  // namespace

void cpu_expert_rows_q4_0_avx2(const uint8_t* w, int64_t row_bytes, int cols, const float* const* act, int nt,
                               float* const* out, int rows) {
    rows_impl<Q4_0Op>(w, row_bytes, cols / 32, act, nt, out, rows);
}

void cpu_expert_rows_q8_0_avx2(const uint8_t* w, int64_t row_bytes, int cols, const float* const* act, int nt,
                               float* const* out, int rows) {
    rows_impl<Q8_0Op>(w, row_bytes, cols / 32, act, nt, out, rows);
}

void cpu_expert_rows_q4_k_avx2(const uint8_t* w, int64_t row_bytes, int cols, const float* const* act, int nt,
                               float* const* out, int rows) {
    rows_impl<Q4_KOp>(w, row_bytes, cols / 256, act, nt, out, rows);
}

void cpu_expert_rows_iq4_xs_avx2(const uint8_t* w, int64_t row_bytes, int cols, const float* const* act, int nt,
                                 float* const* out, int rows) {
    rows_impl<IQ4_XSOp>(w, row_bytes, cols / 256, act, nt, out, rows);
}

}  // namespace basalt::backend::common

#else

namespace basalt::backend::common {

void cpu_expert_rows_q4_0_avx2(const uint8_t*, int64_t, int, const float* const*, int, float* const*, int) {}
void cpu_expert_rows_q8_0_avx2(const uint8_t*, int64_t, int, const float* const*, int, float* const*, int) {}
void cpu_expert_rows_q4_k_avx2(const uint8_t*, int64_t, int, const float* const*, int, float* const*, int) {}
void cpu_expert_rows_iq4_xs_avx2(const uint8_t*, int64_t, int, const float* const*, int, float* const*, int) {}

}  // namespace basalt::backend::common

#endif
