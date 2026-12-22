// tests/backend/zha_reference.hpp - host double-precision ZHA reference and synthetic row helpers.
//
// Follows the Basalt-Ada shared ZHA approximation exactly (chunk=64 means, recent=1024 exact, groups of 16 far chunks
// with the highest-scoring chunk refined exactly and all others weighted by ln 64), including the FP16 rounding of
// stored chunk summaries. Header-only, no CUDA headers; used by tests/backend/zha_test.cpp (host) and
// tests/backend/zha_gpu_test.cu (GPU parity).
#pragma once

#include "basalt/backend/stages/zha.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace basalt::backend::zha::testref {

inline double half_to_double(uint16_t bits) {
    const uint32_t sign = (bits >> 15) & 1u;
    const uint32_t exp = (bits >> 10) & 0x1fu;
    const uint32_t mant = bits & 0x3ffu;
    double v = 0.0;
    if (exp == 0) {
        v = mant == 0 ? 0.0 : std::ldexp(static_cast<double>(mant), -24);
    } else if (exp == 31) {
        if (mant == 0) return sign ? -std::numeric_limits<double>::infinity()
                                   : std::numeric_limits<double>::infinity();
        return std::numeric_limits<double>::quiet_NaN();
    } else {
        v = std::ldexp(static_cast<double>(1024 + mant), static_cast<int>(exp) - 25);
    }
    return sign ? -v : v;
}

inline uint16_t double_to_half_bits(double v) {
    if (std::isnan(v)) return 0x7e00u;
    const uint16_t sign = std::signbit(v) ? 0x8000u : 0u;
    const double a = std::fabs(v);
    if (std::isinf(a) || a >= 65520.0) return static_cast<uint16_t>(sign | 0x7c00u);
    if (a == 0.0) return sign;
    if (a < std::ldexp(1.0, -14)) {
        const double scaled = std::ldexp(a, 24);
        uint32_t m = static_cast<uint32_t>(std::floor(scaled));
        const double frac = scaled - m;
        if (frac > 0.5 || (frac == 0.5 && (m & 1u))) ++m;
        if (m >= 1024u) return static_cast<uint16_t>(sign | 0x0400u);
        return static_cast<uint16_t>(sign | m);
    }
    int e = 0;
    const double m = std::frexp(a, &e);  // a = m * 2^e, m in [0.5, 1)
    int exp = e - 1;
    const double sig = std::ldexp(m, 1) * 1024.0;  // [1024, 2048)
    uint32_t mant = static_cast<uint32_t>(std::floor(sig));
    const double frac = sig - mant;
    if (frac > 0.5 || (frac == 0.5 && (mant & 1u))) ++mant;
    if (mant == 2048u) {
        mant = 1024u;
        ++exp;
    }
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 15) << 10) | (mant - 1024u));
}

inline uint16_t float_to_bf16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// ---- native INT8 row layout helpers (match kernel read_row) ------------------------------------------------------

inline int scale_offset(bool ink, int heads, int h, int group) {
    return ink ? h * 144 + 128 + group * 2 : heads * 128 + h * 4 + group * 2;
}

inline int code_offset(bool ink, int h, int d) { return ink ? h * 144 + d : h * 128 + d; }

inline double decode_code(const uint8_t* row, bool ink, int heads, int h, int d) {
    const int off = code_offset(ink, h, d);
    int8_t code = 0;
    std::memcpy(&code, row + off, 1);
    uint16_t scale_bits = 0;
    std::memcpy(&scale_bits, row + scale_offset(ink, heads, h, d / 64), 2);
    return static_cast<double>(code) * half_to_double(scale_bits);
}

inline void write_head(uint8_t* row, bool ink, int heads, int h, const int8_t codes[128], uint16_t scale0,
                       uint16_t scale1) {
    const int off = ink ? h * 144 : h * 128;
    for (int d = 0; d < 128; ++d) row[off + d] = static_cast<uint8_t>(codes[d]);
    std::memcpy(row + scale_offset(ink, heads, h, 0), &scale0, 2);
    std::memcpy(row + scale_offset(ink, heads, h, 1), &scale1, 2);
}

struct RefRows {
    const uint8_t* k = nullptr;
    const uint8_t* v = nullptr;
    int stride = 0;
    int row = 0;
    int kv_heads = 0;
    bool ink = false;

    const uint8_t* krow(int t) const { return k + static_cast<size_t>(t) * static_cast<size_t>(stride); }
    const uint8_t* vrow(int t) const { return v + static_cast<size_t>(t) * static_cast<size_t>(stride); }
    double kval(int t, int h, int d) const { return decode_code(krow(t), ink, kv_heads, h, d); }
    double vval(int t, int h, int d) const { return decode_code(vrow(t), ink, kv_heads, h, d); }
};

// ---- FP16-rounded chunk summaries (mirror summarize_kernel) ------------------------------------------------------

struct RefSummaries {
    int chunks = 0;
    int heads = 0;
    std::vector<double> k;  // [chunks][heads][128]
    std::vector<double> v;  // [chunks][heads][128]

    double* kchunk(int c) { return k.data() + static_cast<size_t>(c) * heads * 128; }
    double* vchunk(int c) { return v.data() + static_cast<size_t>(c) * heads * 128; }
    const double* kchunk(int c) const { return k.data() + static_cast<size_t>(c) * heads * 128; }
    const double* vchunk(int c) const { return v.data() + static_cast<size_t>(c) * heads * 128; }
};

inline void summarize_chunks(const RefRows& rows, int chunks, RefSummaries& out) {
    out.chunks = chunks;
    out.heads = rows.kv_heads;
    const size_t n = static_cast<size_t>(chunks) * static_cast<size_t>(rows.kv_heads) * 128;
    out.k.assign(n, 0.0);
    out.v.assign(n, 0.0);
    for (int c = 0; c < chunks; ++c) {
        for (int h = 0; h < rows.kv_heads; ++h) {
            for (int d = 0; d < 128; ++d) {
                double sk = 0.0, sv = 0.0;
                for (int t = 0; t < 64; ++t) {
                    sk += rows.kval(c * 64 + t, h, d);
                    sv += rows.vval(c * 64 + t, h, d);
                }
                out.kchunk(c)[h * 128 + d] = half_to_double(double_to_half_bits(sk / 64.0));
                out.vchunk(c)[h * 128 + d] = half_to_double(double_to_half_bits(sv / 64.0));
            }
        }
    }
}

// ---- generic double-precision reference attention (same approximation as attend_rows_kernel) --------------------

struct RefAttendArgs {
    const double* q = nullptr;      // [rows][q_heads][128]
    const double* rel = nullptr;    // optional [rows][q_heads][16]
    const double* table = nullptr;  // optional [16][1024]
    const double* sink = nullptr;   // optional [rows][q_heads]
    const double* gate = nullptr;   // optional [rows][gate_ld]
    int gate_ld = 0;
    int q_heads = 0;
    double scale = 1.0;
};

constexpr int kGroupSize = kSummaryGroup;

inline void attend_row(const RefRows& rows, const RefSummaries& sums, int pos, const double* qh_base,
                       const RefAttendArgs& a, int row_index, double* out_base) {
    const int q_heads = a.q_heads;
    const int group_heads = q_heads / rows.kv_heads;
    const int far = std::max(0, (pos + 1 - kRecent) / kChunk);
    const double ln64 = static_cast<double>(kSummaryLogWeight);
    std::vector<double> acc(128);
    for (int qh = 0; qh < q_heads; ++qh) {
        const int h = qh / group_heads;
        const double* qv = qh_base + static_cast<size_t>(qh) * 128;
        double m = -std::numeric_limits<double>::infinity();
        double l = 0.0;
        std::fill(acc.begin(), acc.end(), 0.0);
        auto push = [&](double score, const double* val) {
            const double top = std::max(m, score);
            const double old = std::isfinite(m) ? std::exp(m - top) : 0.0;
            const double w = std::exp(score - top);
            for (int d = 0; d < 128; ++d) acc[static_cast<size_t>(d)] = acc[static_cast<size_t>(d)] * old + val[d] * w;
            l = l * old + w;
            m = top;
        };
        auto push_zero = [&](double score) {
            const double top = std::max(m, score);
            const double old = std::isfinite(m) ? std::exp(m - top) : 0.0;
            const double w = std::exp(score - top);
            for (int d = 0; d < 128; ++d) acc[static_cast<size_t>(d)] *= old;
            l = l * old + w;
            m = top;
        };
        auto push_summary = [&](double score, const double* val) {
            // donor virtual weight: exp(score + ln 64) * summary value
            const double top = std::max(m, score + ln64);
            const double old = std::isfinite(m) ? std::exp(m - top) : 0.0;
            const double w = std::exp(score - top);  // == exp(score+ln64-top) * (1/64); we use *64 below
            const double w64 = w * 64.0;
            for (int d = 0; d < 128; ++d) acc[static_cast<size_t>(d)] = acc[static_cast<size_t>(d)] * old + val[d] * w64;
            l = l * old + w64;
            m = top;
        };
        auto dot_k = [&](const uint8_t* krow) {
            double s = 0.0;
            for (int d = 0; d < 128; ++d) {
                s += qv[d] * decode_code(krow, rows.ink, rows.kv_heads, h, d);
            }
            return s * a.scale;
        };
        // Recent window: exact individual INT8 rows, optional relative bias (donor recent-only condition).
        const int recent_start = far * kChunk;
        for (int i = recent_start; i <= pos; ++i) {
            double score = dot_k(rows.krow(i));
            if (a.rel != nullptr && a.table != nullptr && pos - i < 1024) {
                const double* rel_row = a.rel + (static_cast<size_t>(row_index) * q_heads + qh) * 16;
                double bias = 0.0;
                for (int l = 0; l < 16; ++l) bias += rel_row[l] * a.table[l * 1024 + (pos - i)];
                score += bias;
            }
            double vrow[128];
            for (int d = 0; d < 128; ++d) vrow[d] = rows.vval(i, h, d);
            push(score, vrow);
        }
        // Far chunks: groups of 16; refine only the highest-scoring chunk, summarize the rest.
        for (int begin = 0; begin < far; begin += kGroupSize) {
            const int end = std::min(far, begin + kGroupSize);
            int best = -1;
            double top = -std::numeric_limits<double>::infinity();
            for (int c = begin; c < end; ++c) {
                double s = 0.0;
                const double* mk = sums.kchunk(c) + h * 128;
                for (int d = 0; d < 128; ++d) s += qv[d] * mk[d];
                s *= a.scale;
                if (best < 0 || s > top) {
                    top = s;
                    best = c;
                }
            }
            for (int c = begin; c < end; ++c) {
                if (c == best) continue;
                double s = 0.0;
                const double* mk = sums.kchunk(c) + h * 128;
                for (int d = 0; d < 128; ++d) s += qv[d] * mk[d];
                s *= a.scale;
                push_summary(s, sums.vchunk(c) + h * 128);
            }
            for (int j = 0; j < kChunk; ++j) {
                const int t = best * kChunk + j;
                double score = dot_k(rows.krow(t));
                double vrow[128];
                for (int d = 0; d < 128; ++d) vrow[d] = rows.vval(t, h, d);
                push(score, vrow);
            }
        }
        if (a.sink != nullptr) push_zero(a.sink[static_cast<size_t>(row_index) * q_heads + qh]);
        double* out = out_base + static_cast<size_t>(qh) * 128;
        for (int d = 0; d < 128; ++d) {
            double v = acc[static_cast<size_t>(d)] / l;
            if (a.gate != nullptr) {
                const double g = a.gate[static_cast<size_t>(row_index) * static_cast<size_t>(a.gate_ld) +
                                         static_cast<size_t>(qh) * 128 + d];
                v /= 1.0 + std::exp(-g);
            }
            out[d] = v;
        }
    }
}

inline void attend_batch(const RefRows& rows, const std::vector<int>& positions, const RefAttendArgs& a,
                         double* out /* [rows][q_heads][128] */) {
    const int max_far = [&]() {
        int f = 0;
        for (int p : positions) f = std::max(f, std::max(0, (p + 1 - kRecent) / kChunk));
        return f;
    }();
    RefSummaries sums;
    summarize_chunks(rows, max_far, sums);
    for (size_t r = 0; r < positions.size(); ++r) {
        attend_row(rows, sums, positions[r], a.q + r * static_cast<size_t>(a.q_heads) * 128, a, static_cast<int>(r),
                   out + r * static_cast<size_t>(a.q_heads) * 128);
    }
}

// ---- donor synthetic fixture (constant channels, binary-exact fp16 scales) ----------------------------------------

inline int donor_code(int t, int h, bool v) {
    return v ? (t * 3 + h) % 11 - 5 : (t / 64 + h) % 7 + t % 2;
}

/// Analytic reference for the donor test: q is unit on channel zero, scale=1, all channels of a head carry the same
/// code, scales are 1.0; every full chunk's key mean is its first key + 0.5 and value mean is exact in FP16.
inline double donor_constant_reference(int pos, int h) {
    const int far = std::max(0, (pos + 1 - kRecent) / kChunk);
    double sum = 0.0, mass = 0.0;
    for (int first = 0; first < far; first += kSummaryGroup) {
        int best = first;
        for (int c = first; c < std::min(far, first + kSummaryGroup); ++c) {
            if (donor_code(64 * c, h, false) > donor_code(64 * best, h, false)) best = c;
        }
        for (int c = first; c < std::min(far, first + kSummaryGroup); ++c) {
            for (int t = 64 * c; t < 64 * c + 64; ++t) {
                const double w = std::exp(c == best ? static_cast<double>(donor_code(t, h, false))
                                                    : static_cast<double>(donor_code(c * 64, h, false)) + 0.5);
                sum += w * donor_code(t, h, true);
                mass += w;
            }
        }
    }
    for (int t = far * kChunk; t <= pos; ++t) {
        const double w = std::exp(static_cast<double>(donor_code(t, h, false)));
        sum += w * donor_code(t, h, true);
        mass += w;
    }
    return sum / mass;
}

}  // namespace basalt::backend::zha::testref
