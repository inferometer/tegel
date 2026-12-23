// tests/models/qwen4exp/backend_ext_host_test.cpp - host-only parity/refusal tests for the Qwen4 old-GPU Phase 1
// extension ops (linear/rms_norm/add_rows/rope/hc_read/hc_write/gdn/ple_block/shared_expert_gated).
//
// No GPU/CUDA calls: every op is checked through its host scalar reference against independent formulas and, for
// the quantized linear formats, against the fork's authoritative T3 scalar codec decoder
// (backend/common/codec/reference.cpp).  CUDA kernels share backend_ext_math.cuh's decoders but are only compiled
// (legacy+modern profiles), not executed here.
#include "basalt/models/qwen4exp/backend_ext.hpp"
#include "basalt/models/qwen4exp/backend_ext_host.hpp"

#include "backend/common/codec/codec.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "models/qwen4exp/backend_ext_math.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace basalt;
using basalt::models::qwen4exp::backend_ext::gdn_scratch_bytes;
using basalt::models::qwen4exp::backend_ext::linear_format_supported;
using basalt::models::qwen4exp::backend_ext::linear_supported_formats;
using basalt::models::qwen4exp::backend_ext::ple_scratch_bytes;
using basalt::models::qwen4exp::backend_ext::shared_expert_scratch_bytes;
using namespace basalt::models::qwen4exp::backend_ext::host;
namespace math = basalt::models::qwen4exp::backend_ext::math;

namespace {

int fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++fails;
    }
}

bool near(float a, float b, float tol = 1e-4f) {
    const float d = std::fabs(a - b);
    const float s = std::max(std::fabs(a), std::fabs(b));
    return d <= tol * (1.0f + s);
}

bool near_vec(const std::vector<float>& a, const std::vector<float>& b, float tol = 1e-4f) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (!near(a[i], b[i], tol)) return false;
    return true;
}

float val(int i, int seed = 0) {
    const int v = (i * 7 + seed * 13 + 5) % 19 - 9;
    return static_cast<float>(v) * 0.25f;
}

uint16_t bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>(u >> 16);
}

uint16_t f16_bits(float f) { return basalt::kernels::f16_from_f32(f); }

int64_t block_elems(backend::QuantFormat fmt) { return math::block_elems(fmt); }
int64_t block_bytes(backend::QuantFormat fmt) { return math::block_bytes(fmt); }

uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

/// Builds deterministic raw bytes for `fmt` (rows x cols) with finite small scales/codes, valid for every supported
/// format so the T3 scalar codec can decode it as an independent expected-value oracle.
std::vector<uint8_t> make_raw(backend::QuantFormat fmt, int rows, int cols, uint64_t seed) {
    const int64_t elems = block_elems(fmt), bytes = block_bytes(fmt);
    const int64_t row_bytes = (fmt == backend::QuantFormat::F32) ? cols * 4
                              : (fmt == backend::QuantFormat::F16 || fmt == backend::QuantFormat::BF16) ? cols * 2
                                                                                                        : (cols / elems) * bytes;
    std::vector<uint8_t> raw(static_cast<size_t>(rows * row_bytes), 0);
    uint32_t rs = static_cast<uint32_t>(seed * 2654435761u + 17u);
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = raw.data() + static_cast<size_t>(r) * row_bytes;
        if (fmt == backend::QuantFormat::F32) {
            float* f = reinterpret_cast<float*>(row);
            for (int c = 0; c < cols; ++c) f[c] = val(r * cols + c, static_cast<int>(seed));
        } else if (fmt == backend::QuantFormat::F16) {
            uint16_t* h = reinterpret_cast<uint16_t*>(row);
            for (int c = 0; c < cols; ++c) h[c] = f16_bits(val(r * cols + c, static_cast<int>(seed)));
        } else if (fmt == backend::QuantFormat::BF16) {
            uint16_t* h = reinterpret_cast<uint16_t*>(row);
            for (int c = 0; c < cols; ++c) h[c] = bf16_bits(val(r * cols + c, static_cast<int>(seed)));
        } else if (fmt == backend::QuantFormat::Q8_0) {
            for (int b = 0; b < cols / 32; ++b) {
                uint8_t* blk = row + b * 34;
                const uint16_t d = f16_bits(0.05f);
                blk[0] = static_cast<uint8_t>(d & 0xFF);
                blk[1] = static_cast<uint8_t>(d >> 8);
                for (int j = 0; j < 32; ++j) {
                    const int q = static_cast<int>(lcg(rs) % 33) - 16;
                    blk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
                }
            }
        } else if (fmt == backend::QuantFormat::Q4_K || fmt == backend::QuantFormat::Q5_K ||
                   fmt == backend::QuantFormat::Q6_K) {
            for (int b = 0; b < cols / 256; ++b) {
                uint8_t* blk = row + b * bytes;
                if (fmt == backend::QuantFormat::Q6_K) {
                    for (int i = 0; i < 190; ++i) blk[i] = static_cast<uint8_t>(lcg(rs) >> 8);
                    for (int i = 0; i < 16; ++i)
                        blk[192 + i] = static_cast<uint8_t>(static_cast<int8_t>((static_cast<int>(lcg(rs) % 17) - 8)));
                    const uint16_t d = f16_bits(0.02f);
                    blk[208] = static_cast<uint8_t>(d & 0xFF);
                    blk[209] = static_cast<uint8_t>(d >> 8);
                } else {
                    const uint16_t d = f16_bits(0.02f), mn = f16_bits(0.01f);
                    blk[0] = static_cast<uint8_t>(d & 0xFF);
                    blk[1] = static_cast<uint8_t>(d >> 8);
                    blk[2] = static_cast<uint8_t>(mn & 0xFF);
                    blk[3] = static_cast<uint8_t>(mn >> 8);
                    for (int i = 0; i < 12; ++i) blk[4 + i] = static_cast<uint8_t>(lcg(rs) >> 16);
                    for (int i = (fmt == backend::QuantFormat::Q4_K ? 16 : 16); i < bytes; ++i)
                        blk[i] = static_cast<uint8_t>(lcg(rs) >> 8);
                }
            }
        }
    }
    return raw;
}

std::vector<float> decode_reference(const std::vector<uint8_t>& raw, backend::QuantFormat fmt, int rows, int cols) {
    std::vector<float> out(static_cast<size_t>(rows * cols), 0.0f);
    backend::WeightView view;
    view.data = raw.data();
    view.fmt = fmt;
    view.rows = rows;
    view.cols = cols;
    const backend::Result r = backend::codec::dequantize_weight_rows(view, out.data());
    check(r.ok(), "T3 codec dequantize_weight_rows accepts test block bytes");
    return out;
}

std::vector<float> expected_linear(const std::vector<float>& w, int out_rows, int in_cols, const std::vector<float>& x,
                                   int x_rows) {
    std::vector<float> y(static_cast<size_t>(x_rows * out_rows), 0.0f);
    for (int r = 0; r < x_rows; ++r)
        for (int o = 0; o < out_rows; ++o) {
            double acc = 0.0;
            for (int k = 0; k < in_cols; ++k)
                acc += static_cast<double>(w[static_cast<size_t>(o * in_cols + k)]) *
                       static_cast<double>(x[static_cast<size_t>(r * in_cols + k)]);
            y[static_cast<size_t>(r * out_rows + o)] = static_cast<float>(acc);
        }
    return y;
}

void test_format_helpers() {
    check(linear_format_supported(backend::QuantFormat::F32), "linear format F32");
    check(linear_format_supported(backend::QuantFormat::F16), "linear format F16");
    check(linear_format_supported(backend::QuantFormat::BF16), "linear format BF16");
    check(linear_format_supported(backend::QuantFormat::Q8_0), "linear format Q8_0");
    check(linear_format_supported(backend::QuantFormat::Q4_K), "linear format Q4_K");
    check(linear_format_supported(backend::QuantFormat::Q5_K), "linear format Q5_K");
    check(linear_format_supported(backend::QuantFormat::Q6_K), "linear format Q6_K");
    for (backend::QuantFormat f : {backend::QuantFormat::IQ2_XXS, backend::QuantFormat::IQ2_XS,
                                   backend::QuantFormat::IQ2_S, backend::QuantFormat::IQ3_XXS,
                                   backend::QuantFormat::IQ3_S, backend::QuantFormat::IQ4_NL,
                                   backend::QuantFormat::IQ4_XS, backend::QuantFormat::Q2_0})
        check(linear_format_supported(f), "QFN low-bit dense format supported by linear");
    check(!linear_format_supported(backend::QuantFormat::NVFP4), "NVFP4 not supported by linear");
    check(!linear_format_supported(backend::QuantFormat::Unknown), "Unknown not supported by linear");
    check(linear_supported_formats() != nullptr, "linear_supported_formats text");
}

void test_linear() {
    // Explicit F32 case (also checks the row-major [rows][out] output layout and padded row stride).
    {
        const int R = 2, K = 5, O = 3;
        std::vector<float> w(static_cast<size_t>(O * K));
        for (int i = 0; i < O * K; ++i) w[static_cast<size_t>(i)] = val(i, 1);
        // padded F32 rows: stride K*4 + 12 bytes
        std::vector<uint8_t> padded(static_cast<size_t>(O) * (K * 4 + 12), 0xAA);
        for (int o = 0; o < O; ++o)
            std::memcpy(padded.data() + o * (K * 4 + 12), w.data() + o * K, K * 4);
        std::vector<float> x = {1.0f, -2.0f, 0.5f, 3.0f, 0.0f, -1.0f, 2.0f, -0.25f, 1.5f, 0.75f};
        std::vector<float> y(static_cast<size_t>(R * O));
        Matrix m{backend::QuantFormat::F32, padded.data(), O, K, static_cast<int64_t>(K * 4 + 12)};
        const backend::Result r = linear(m, x.data(), y.data(), R);
        check(r.ok(), "linear F32 padded succeeds");
        check(near_vec(y, expected_linear(w, O, K, x, R)), "linear F32 padded matches double reference");
    }
    // F16/BF16 exact small values.
    for (backend::QuantFormat fmt : {backend::QuantFormat::F16, backend::QuantFormat::BF16}) {
        const int R = 2, K = 4, O = 2;
        std::vector<uint16_t> enc(static_cast<size_t>(O * K));
        std::vector<float> dec(static_cast<size_t>(O * K));
        for (int i = 0; i < O * K; ++i) {
            const float v = static_cast<float>((i % 7) - 3) * 0.5f;  // exact in F16 and BF16
            dec[static_cast<size_t>(i)] = v;
            enc[static_cast<size_t>(i)] = (fmt == backend::QuantFormat::F16) ? f16_bits(v) : bf16_bits(v);
        }
        std::vector<float> x = {1.0f, 2.0f, -1.0f, 0.5f, -2.0f, 0.25f, 1.5f, -0.5f};
        std::vector<float> y(static_cast<size_t>(R * O));
        Matrix m{fmt, enc.data(), O, K, 0};
        const backend::Result r = linear(m, x.data(), y.data(), R);
        check(r.ok(), fmt == backend::QuantFormat::F16 ? "linear F16 succeeds" : "linear BF16 succeeds");
        check(near_vec(y, expected_linear(dec, O, K, x, R), 1e-6f),
              fmt == backend::QuantFormat::F16 ? "linear F16 matches exact reference"
                                               : "linear BF16 matches exact reference");
    }
    // Quantized formats vs the authoritative T3 scalar decoder.
    struct Case {
        backend::QuantFormat fmt;
        int rows;
        int cols;
    };
    const Case cases[] = {
        {backend::QuantFormat::Q8_0, 3, 64}, {backend::QuantFormat::Q4_K, 2, 256},
        {backend::QuantFormat::Q5_K, 2, 512}, {backend::QuantFormat::Q6_K, 2, 256},
        {backend::QuantFormat::IQ2_XXS, 2, 256}, {backend::QuantFormat::IQ2_XS, 2, 256},
        {backend::QuantFormat::IQ2_S, 2, 256}, {backend::QuantFormat::IQ3_XXS, 2, 256},
        {backend::QuantFormat::IQ3_S, 2, 256}, {backend::QuantFormat::IQ4_NL, 2, 64},
        {backend::QuantFormat::IQ4_XS, 2, 256}, {backend::QuantFormat::Q2_0, 2, 128},
    };
    for (const Case& c : cases) {
        const std::vector<uint8_t> raw = make_raw(c.fmt, c.rows, c.cols, 3 + static_cast<int>(c.fmt));
        const std::vector<float> dec = decode_reference(raw, c.fmt, c.rows, c.cols);
        bool finite = true;
        for (float v : dec) finite = finite && std::isfinite(v);
        check(finite, "codec reference decode is finite for synthetic block bytes");
        const int R = 2;
        std::vector<float> x(static_cast<size_t>(R * c.cols));
        for (size_t i = 0; i < x.size(); ++i) x[i] = val(static_cast<int>(i), 3);
        std::vector<float> y(static_cast<size_t>(R * c.rows));
        Matrix m{c.fmt, raw.data(), c.rows, c.cols, 0};
        const backend::Result r = linear(m, x.data(), y.data(), R);
        check(r.ok(), "quantized linear succeeds");
        const std::vector<float> expect = expected_linear(dec, c.rows, c.cols, x, R);
        bool ok = true;
        for (size_t i = 0; i < y.size(); ++i)
            ok = ok && near(y[i], expect[i], 3e-4f);
        check(ok, "quantized linear matches T3 decoder dot reference");
    }
    // Refusals: unsupported format, bad cols for block format, bad stride, bad shapes, null pointers.
    {
        std::vector<float> one = {1.0f};
        float out = 0.0f;
        Matrix bad_fmt{backend::QuantFormat::Q4_0, one.data(), 1, 1, 0};
        check(!linear(bad_fmt, one.data(), &out, 1).ok(), "linear refuses unsupported format");
        Matrix bad_cols{backend::QuantFormat::Q8_0, one.data(), 1, 40, 0};
        check(!linear(bad_cols, one.data(), &out, 1).ok(), "linear refuses non-block-multiple cols");
        Matrix bad_stride{backend::QuantFormat::F32, one.data(), 1, 2, 4};
        check(!linear(bad_stride, one.data(), &out, 1).ok(), "linear refuses short row_bytes");
        Matrix bad_shape{backend::QuantFormat::F32, nullptr, 1, 1, 0};
        check(!linear(bad_shape, one.data(), &out, 1).ok(), "linear refuses null data");
        Matrix ok{backend::QuantFormat::F32, one.data(), 1, 1, 0};
        check(!linear(ok, nullptr, &out, 1).ok(), "linear refuses null x");
        check(!linear(ok, one.data(), nullptr, 1).ok(), "linear refuses null out");
        check(!linear(ok, one.data(), &out, -1).ok(), "linear refuses negative rows");
        check(linear(ok, one.data(), &out, 0).ok(), "linear accepts rows=0");
    }
}

void test_rms_norm_add_rope() {
    {
        const int rows = 2, cols = 5;
        std::vector<float> x(static_cast<size_t>(rows * cols)), gamma(cols), out(x.size());
        for (int i = 0; i < rows * cols; ++i) x[static_cast<size_t>(i)] = val(i, 5);
        for (int c = 0; c < cols; ++c) gamma[static_cast<size_t>(c)] = 0.5f + 0.25f * c;
        const float eps = 1e-6f;
        check(rms_norm(x.data(), gamma.data(), out.data(), rows, cols, eps).ok(), "rms_norm succeeds");
        bool ok = true;
        for (int r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (int c = 0; c < cols; ++c) {
                const double v = x[static_cast<size_t>(r * cols + c)];
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / cols + eps);
            for (int c = 0; c < cols; ++c) {
                const double e = x[static_cast<size_t>(r * cols + c)] * inv * gamma[static_cast<size_t>(c)];
                ok = ok && near(out[static_cast<size_t>(r * cols + c)], static_cast<float>(e), 1e-5f);
            }
        }
        check(ok, "rms_norm matches independent reference");
        std::vector<float> inplace = x;
        check(rms_norm(inplace.data(), gamma.data(), inplace.data(), rows, cols, eps).ok() &&
                  near_vec(inplace, out, 1e-6f),
              "rms_norm supports exact out==x alias");
        check(!rms_norm(x.data(), gamma.data(), out.data(), rows, 0, eps).ok(), "rms_norm refuses cols=0");
        check(!rms_norm(x.data(), gamma.data(), out.data(), rows, cols, -1.0f).ok(), "rms_norm refuses negative eps");
        check(!rms_norm(x.data(), gamma.data(), out.data(), rows, cols, std::numeric_limits<float>::quiet_NaN()).ok(),
              "rms_norm refuses NaN eps");
        check(!rms_norm(nullptr, gamma.data(), out.data(), rows, cols, eps).ok(), "rms_norm refuses null x");
    }
    {
        std::vector<float> src = {1.0f, -2.0f, 3.5f, 0.25f};
        std::vector<float> acc = {0.5f, 0.5f, 0.5f, 0.5f};
        check(add_rows(src.data(), acc.data(), 4).ok(), "add_rows succeeds");
        const std::vector<float> expect = {1.5f, -1.5f, 4.0f, 0.75f};
        check(near_vec(acc, expect, 1e-7f), "add_rows matches reference");
        check(!add_rows(nullptr, acc.data(), 4).ok(), "add_rows refuses null src");
        check(!add_rows(src.data(), nullptr, 4).ok(), "add_rows refuses null acc");
        check(!add_rows(src.data(), acc.data(), -1).ok(), "add_rows refuses negative count");
        check(add_rows(nullptr, nullptr, 0).ok(), "add_rows accepts count=0");
    }
    {
        const int rows = 2, head_dim = 8, n_rot = 4, half = n_rot / 2, max_pos = 5;
        std::vector<float> x(static_cast<size_t>(rows * head_dim));
        for (int i = 0; i < rows * head_dim; ++i) x[static_cast<size_t>(i)] = val(i, 7);
        const std::vector<float> orig = x;
        const int32_t pos[2] = {0, 3};
        std::vector<float> cos_tab(static_cast<size_t>(max_pos * half)), sin_tab(cos_tab.size());
        for (int p = 0; p < max_pos; ++p)
            for (int i = 0; i < half; ++i) {
                const float ang = static_cast<float>(p * 7 + i * 3) * 0.1f;
                cos_tab[static_cast<size_t>(p * half + i)] = std::cos(ang);
                sin_tab[static_cast<size_t>(p * half + i)] = std::sin(ang);
            }
        check(rope(x.data(), pos, cos_tab.data(), sin_tab.data(), rows, head_dim, n_rot, max_pos).ok(),
              "rope succeeds");
        bool ok = true;
        for (int r = 0; r < rows; ++r) {
            const float* row = orig.data() + r * head_dim;
            const float* ctab = cos_tab.data() + pos[r] * half;
            const float* stab = sin_tab.data() + pos[r] * half;
            float* got = x.data() + r * head_dim;
            for (int i = 0; i < half; ++i) {
                const float c = ctab[i], s = stab[i];
                ok = ok && near(got[i], row[i] * c - row[i + half] * s, 1e-5f) &&
                     near(got[i + half], row[i] * s + row[i + half] * c, 1e-5f);
            }
            for (int d = n_rot; d < head_dim; ++d) ok = ok && got[d] == row[d];
        }
        check(ok, "rope matches NEOX pair rotation and leaves tail untouched");
        std::vector<float> bad = orig;
        const int32_t bad_pos[2] = {0, max_pos};
        check(!rope(bad.data(), bad_pos, cos_tab.data(), sin_tab.data(), rows, head_dim, n_rot, max_pos).ok(),
              "rope refuses out-of-range position with max_pos");
        check(!rope(bad.data(), pos, cos_tab.data(), sin_tab.data(), rows, head_dim, 3, max_pos).ok(),
              "rope refuses odd n_rot");
        check(!rope(bad.data(), pos, cos_tab.data(), sin_tab.data(), rows, head_dim, 10, max_pos).ok(),
              "rope refuses n_rot > head_dim");
        check(!rope(bad.data(), nullptr, cos_tab.data(), sin_tab.data(), rows, head_dim, n_rot, max_pos).ok(),
              "rope refuses null pos");
    }
}

void test_hc() {
    const int hc = 2, N = 4, LR = 3, D = hc * N, rows = 2;
    std::vector<float> norm(static_cast<size_t>(D)), down(static_cast<size_t>(LR * D)),
        up(static_cast<size_t>(D * LR)), inject(static_cast<size_t>(hc * D));
    for (int i = 0; i < D; ++i) norm[static_cast<size_t>(i)] = 0.5f + 0.25f * (i % 4);
    for (int i = 0; i < LR * D; ++i) down[static_cast<size_t>(i)] = val(i, 11);
    for (int i = 0; i < D * LR; ++i) up[static_cast<size_t>(i)] = val(i, 13);
    for (int i = 0; i < hc * D; ++i) inject[static_cast<size_t>(i)] = val(i, 17);
    HcWeights w;
    w.norm = Matrix{backend::QuantFormat::F32, norm.data(), hc, N, 0};
    w.down = Matrix{backend::QuantFormat::F32, down.data(), LR, D, 0};
    w.up = Matrix{backend::QuantFormat::F32, up.data(), D, LR, 0};
    w.inject = Matrix{backend::QuantFormat::F32, inject.data(), hc, D, 0};
    w.hc = hc;
    w.n_embd = N;
    w.hc_lr = LR;
    w.eps = 1e-6f;

    // Independent reference for one hc_read call (no apply).
    auto reference = [&](const std::vector<float>& R_in, bool apply, const std::vector<float>& bo,
                         const std::vector<float>& inj, std::vector<float>& Rs, std::vector<float>& mixed,
                         std::vector<float>& lo, std::vector<float>& rs, std::vector<float>& inj_out) {
        Rs.assign(R_in.size(), 0.0f);
        mixed.assign(static_cast<size_t>(rows * N), 0.0f);
        lo.assign(static_cast<size_t>(rows * LR), 0.0f);
        rs.assign(static_cast<size_t>(rows * hc), 0.0f);
        inj_out.assign(static_cast<size_t>(rows * hc), 0.0f);
        std::vector<double> xn(static_cast<size_t>(D));
        for (int t = 0; t < rows; ++t) {
            for (int c = 0; c < hc; ++c) {
                const double gw = apply ? 2.0 / (1.0 + std::exp(-static_cast<double>(inj[static_cast<size_t>(t * hc + c)]) / hc)) : 0.0;
                double ss = 0.0;
                for (int d = 0; d < N; ++d) {
                    const size_t idx = static_cast<size_t>(t * D + c * N + d);
                    double rv = R_in[idx];
                    if (apply) rv += static_cast<double>(bo[static_cast<size_t>(t * N + d)]) * gw;
                    Rs[idx] = static_cast<float>(rv);
                    ss += rv * rv;
                }
                const double r = 1.0 / std::sqrt(ss / N + w.eps);
                rs[static_cast<size_t>(t * hc + c)] = static_cast<float>(r);
                for (int d = 0; d < N; ++d)
                    xn[static_cast<size_t>(c * N + d)] = Rs[static_cast<size_t>(t * D + c * N + d)] * norm[static_cast<size_t>(c * N + d)] * r;
            }
            for (int k = 0; k < LR; ++k) {
                double acc = 0.0;
                for (int c = 0; c < D; ++c) acc += down[static_cast<size_t>(k * D + c)] * xn[static_cast<size_t>(c)];
                const double x = acc / hc;
                lo[static_cast<size_t>(t * LR + k)] = static_cast<float>(x / (1.0 + std::exp(-x)));
            }
            for (int c = 0; c < hc; ++c) {
                double acc = 0.0;
                for (int d = 0; d < D; ++d) acc += inject[static_cast<size_t>(c * D + d)] * xn[static_cast<size_t>(d)];
                inj_out[static_cast<size_t>(t * hc + c)] = static_cast<float>(acc);
            }
            for (int d = 0; d < N; ++d) {
                double s = 0.0;
                for (int c = 0; c < hc; ++c) {
                    double uv = 0.0;
                    for (int k = 0; k < LR; ++k)
                        uv += up[static_cast<size_t>((c * N + d) * LR + k)] * lo[static_cast<size_t>(t * LR + k)];
                    const double sig = 1.0 / (1.0 + std::exp(-uv));
                    s += xn[static_cast<size_t>(c * N + d)] * sig;
                }
                mixed[static_cast<size_t>(t * N + d)] = static_cast<float>(s / hc);
            }
        }
    };

    std::vector<float> R0(static_cast<size_t>(rows * D));
    for (int i = 0; i < rows * D; ++i) R0[static_cast<size_t>(i)] = val(i, 19);
    std::vector<float> mixed(static_cast<size_t>(rows * N)), lo(static_cast<size_t>(rows * LR)),
        rs(static_cast<size_t>(rows * hc)), inj_out(static_cast<size_t>(rows * hc));
    HcReadArgs a{};
    a.R = R0.data();
    a.apply = false;
    a.mixed = mixed.data();
    a.lo = lo.data();
    a.rs = rs.data();
    a.inject_out = inj_out.data();
    a.rows = rows;
    check(hc_read(w, a).ok(), "hc_read no-apply succeeds");
    std::vector<float> Rs_ref, mixed_ref, lo_ref, rs_ref, inj_ref;
    reference(R0, false, {}, {}, Rs_ref, mixed_ref, lo_ref, rs_ref, inj_ref);
    check(near_vec(R0, Rs_ref, 1e-6f), "hc_read no-apply leaves R unchanged");
    check(near_vec(mixed, mixed_ref), "hc_read no-apply mixed matches reference");
    check(near_vec(lo, lo_ref), "hc_read no-apply lo matches reference");
    check(near_vec(rs, rs_ref, 1e-5f), "hc_read no-apply rs matches reference");
    check(near_vec(inj_out, inj_ref), "hc_read no-apply inject matches reference");

    // apply=true: folds bo_prev (from hc_write) and computes new mixed/inject.
    std::vector<float> bo(static_cast<size_t>(rows * N)), inj(static_cast<size_t>(rows * hc));
    for (int i = 0; i < rows * N; ++i) bo[static_cast<size_t>(i)] = val(i, 23);
    for (int i = 0; i < rows * hc; ++i) inj[static_cast<size_t>(i)] = val(i, 29);
    std::vector<float> R_write = R0;
    HcWriteArgs wa{R_write.data(), bo.data(), inj.data(), rows, hc, N};
    check(hc_write(wa).ok(), "hc_write succeeds");
    std::vector<float> R_applied = R0;
    HcReadArgs ap{};
    ap.R = R_applied.data();
    ap.bo_prev = bo.data();
    ap.inj_prev = inj.data();
    ap.apply = true;
    ap.mixed = mixed.data();
    ap.lo = lo.data();
    ap.rs = rs.data();
    ap.inject_out = inj_out.data();
    ap.rows = rows;
    check(hc_read(w, ap).ok(), "hc_read apply succeeds");
    reference(R0, true, bo, inj, Rs_ref, mixed_ref, lo_ref, rs_ref, inj_ref);
    check(near_vec(R_applied, R_write, 1e-6f), "hc_write equals the apply fold applied by hc_read");
    check(near_vec(R_applied, Rs_ref, 1e-6f), "hc_read apply R' matches reference");
    check(near_vec(mixed, mixed_ref) && near_vec(lo, lo_ref) && near_vec(inj_out, inj_ref),
          "hc_read apply outputs match reference");

    // BF16 matrices holding exactly representable values match the F32 result.
    {
        std::vector<uint16_t> norm16(D), down16(static_cast<size_t>(LR * D)), up16(static_cast<size_t>(D * LR)),
            inject16(static_cast<size_t>(hc * D));
        auto exact = [](float v) {
            return v * 4.0f == std::round(v * 4.0f) && std::fabs(v) <= 4.0f;
        };
        bool all_exact = true;
        for (int i = 0; i < D; ++i) {
            all_exact = all_exact && exact(norm[static_cast<size_t>(i)]);
            norm16[static_cast<size_t>(i)] = bf16_bits(norm[static_cast<size_t>(i)]);
        }
        for (int i = 0; i < LR * D; ++i) {
            all_exact = all_exact && exact(down[static_cast<size_t>(i)]);
            down16[static_cast<size_t>(i)] = bf16_bits(down[static_cast<size_t>(i)]);
        }
        for (int i = 0; i < D * LR; ++i) {
            all_exact = all_exact && exact(up[static_cast<size_t>(i)]);
            up16[static_cast<size_t>(i)] = bf16_bits(up[static_cast<size_t>(i)]);
        }
        for (int i = 0; i < hc * D; ++i) {
            all_exact = all_exact && exact(inject[static_cast<size_t>(i)]);
            inject16[static_cast<size_t>(i)] = bf16_bits(inject[static_cast<size_t>(i)]);
        }
        check(all_exact, "hc synthetic weights are BF16-exact");
        HcWeights wb = w;
        wb.norm = Matrix{backend::QuantFormat::BF16, norm16.data(), hc, N, 0};
        wb.down = Matrix{backend::QuantFormat::BF16, down16.data(), LR, D, 0};
        wb.up = Matrix{backend::QuantFormat::BF16, up16.data(), D, LR, 0};
        wb.inject = Matrix{backend::QuantFormat::BF16, inject16.data(), hc, D, 0};
        std::vector<float> Rm = R0, mixb(static_cast<size_t>(rows * N)), lob(static_cast<size_t>(rows * LR)),
            rsb(static_cast<size_t>(rows * hc)), injb(static_cast<size_t>(rows * hc));
        HcReadArgs ab = a;
        ab.R = Rm.data();
        ab.bo_prev = bo.data();
        ab.inj_prev = inj.data();
        ab.apply = true;
        ab.mixed = mixb.data();
        ab.lo = lob.data();
        ab.rs = rsb.data();
        ab.inject_out = injb.data();
        check(hc_read(wb, ab).ok(), "hc_read BF16 matrices succeed");
        check(near_vec(mixb, mixed_ref, 1e-5f) && near_vec(lob, lo_ref, 1e-5f) && near_vec(injb, inj_ref, 1e-5f),
              "hc_read BF16 matrices match F32 result");
    }

    // Absent inject (final output mixer) with inject_out=null is accepted; requesting inject_out is refused.
    {
        HcWeights no_inj = w;
        no_inj.inject = Matrix{};
        HcReadArgs an = a;
        an.inject_out = nullptr;
        std::vector<float> Rtmp = R0;
        an.R = Rtmp.data();
        an.mixed = mixed.data();
        an.lo = lo.data();
        an.rs = rs.data();
        check(hc_read(no_inj, an).ok(), "hc_read accepts absent inject weight (final mixer)");
        HcReadArgs bad = an;
        bad.inject_out = inj_out.data();
        check(!hc_read(no_inj, bad).ok(), "hc_read refuses inject_out without inject weights");
    }
    // Refusals.
    {
        HcWeights bad = w;
        bad.down = Matrix{backend::QuantFormat::F32, down.data(), LR + 1, D, 0};
        HcReadArgs ar = a;
        check(!hc_read(bad, ar).ok(), "hc_read refuses down shape mismatch");
        HcWeights bad_fmt = w;
        bad_fmt.down = Matrix{backend::QuantFormat::IQ4_XS, down.data(), LR, D, 0};
        check(!hc_read(bad_fmt, ar).ok(), "hc_read refuses unsupported weight format");
        bad = w;
        bad.down = Matrix{backend::QuantFormat::F32, down.data(), LR, D, 0};
        HcReadArgs nulls = a;
        nulls.mixed = nullptr;
        check(!hc_read(bad, nulls).ok(), "hc_read refuses null mixed");
        HcReadArgs apply_bad = a;
        apply_bad.apply = true;
        check(!hc_read(bad, apply_bad).ok(), "hc_read refuses apply without bo_prev/inj_prev");
        HcWriteArgs wb = wa;
        wb.hc = 0;
        check(!hc_write(wb).ok(), "hc_write refuses hc=0");
    }
}

void test_gdn() {
    const int N = 4, HK = 1, HV = 2, S = 3, K = 3, H = K - 1;
    const int C = (2 * HK + HV) * S;  // 12
    const int V = HV * S;             // 6
    const int rows = 4;
    std::vector<float> qkv(static_cast<size_t>(C * N)), gate(static_cast<size_t>(V * N)),
        out(static_cast<size_t>(N * V)), alpha(static_cast<size_t>(HV * N)), beta(static_cast<size_t>(HV * N)),
        conv(static_cast<size_t>(C * K));
    for (int i = 0; i < C * N; ++i) qkv[static_cast<size_t>(i)] = val(i, 31) * 0.25f;
    for (int i = 0; i < V * N; ++i) gate[static_cast<size_t>(i)] = val(i, 33);
    for (int i = 0; i < N * V; ++i) out[static_cast<size_t>(i)] = val(i, 35);
    for (int i = 0; i < HV * N; ++i) alpha[static_cast<size_t>(i)] = val(i, 37) * 0.25f;
    for (int i = 0; i < HV * N; ++i) beta[static_cast<size_t>(i)] = val(i, 39) * 0.25f;
    for (int i = 0; i < C * K; ++i) conv[static_cast<size_t>(i)] = 0.25f + 0.125f * (i % 5);
    const std::vector<float> norm_w = {0.75f, 1.25f, 0.5f};
    const std::vector<float> dt_bias = {0.125f, -0.25f};
    const std::vector<float> ssm_a = {0.5f, 0.75f};
    GdnWeights w;
    w.qkv = Matrix{backend::QuantFormat::F32, qkv.data(), C, N, 0};
    w.gate = Matrix{backend::QuantFormat::F32, gate.data(), V, N, 0};
    w.out = Matrix{backend::QuantFormat::F32, out.data(), N, V, 0};
    w.alpha = Matrix{backend::QuantFormat::F32, alpha.data(), HV, N, 0};
    w.beta = Matrix{backend::QuantFormat::F32, beta.data(), HV, N, 0};
    w.conv = Matrix{backend::QuantFormat::F32, conv.data(), C, K, 0};
    w.norm_w = norm_w.data();
    w.dt_bias = dt_bias.data();
    w.ssm_a = ssm_a.data();
    w.n_embd = N;
    w.conv_channels = C;
    w.k_heads = HK;
    w.v_heads = HV;
    w.state_size = S;
    w.conv_kernel = K;
    w.gate_silu = false;
    w.eps = 1e-5f;

    std::vector<float> x(static_cast<size_t>(rows * N));
    for (int i = 0; i < rows * N; ++i) x[static_cast<size_t>(i)] = val(i, 41);
    const size_t state_elems = static_cast<size_t>(S * HV * S + C * H);

    // Independent reference implementation (explicit double accumulation, separate formula transcription).
    auto reference = [&](const std::vector<float>& xin, int nrows, std::vector<float>& state,
                         std::vector<float>& yout) {
        yout.assign(static_cast<size_t>(nrows * N), 0.0f);
        float* hist = state.data() + static_cast<size_t>(S * HV * S);
        for (int t = 0; t < nrows; ++t) {
            const float* xt = xin.data() + static_cast<size_t>(t * N);
            std::vector<double> qv(C), z(V), av(HV), bv(HV);
            for (int r = 0; r < C; ++r) {
                double a = 0;
                for (int k = 0; k < N; ++k) a += qkv[static_cast<size_t>(r * N + k)] * xt[k];
                qv[static_cast<size_t>(r)] = a;
            }
            for (int r = 0; r < V; ++r) {
                double a = 0;
                for (int k = 0; k < N; ++k) a += gate[static_cast<size_t>(r * N + k)] * xt[k];
                z[static_cast<size_t>(r)] = a;
            }
            for (int h = 0; h < HV; ++h) {
                double a = 0, b = 0;
                for (int k = 0; k < N; ++k) {
                    a += alpha[static_cast<size_t>(h * N + k)] * xt[k];
                    b += beta[static_cast<size_t>(h * N + k)] * xt[k];
                }
                av[static_cast<size_t>(h)] = a;
                bv[static_cast<size_t>(h)] = b;
            }
            std::vector<double> hbuf(C);
            for (int c = 0; c < C; ++c) {
                double sum = 0;
                for (int k = 0; k < H; ++k)
                    sum += hist[static_cast<size_t>(c * H + k)] * conv[static_cast<size_t>(c * K + k)];
                const double raw = qv[static_cast<size_t>(c)];
                sum += raw * conv[static_cast<size_t>(c * K + H)];
                for (int k = 0; k + 1 < H; ++k) hist[static_cast<size_t>(c * H + k)] = hist[static_cast<size_t>(c * H + k + 1)];
                hist[static_cast<size_t>(c * H + H - 1)] = static_cast<float>(raw);
                hbuf[static_cast<size_t>(c)] = sum / (1.0 + std::exp(-sum));
            }
            for (int head = 0; head < 2 * HK; ++head) {
                double ss = 0;
                for (int i = 0; i < S; ++i) ss += hbuf[static_cast<size_t>(head * S + i)] * hbuf[static_cast<size_t>(head * S + i)];
                const double inv = 1.0 / std::sqrt(ss + w.eps);
                for (int i = 0; i < S; ++i) hbuf[static_cast<size_t>(head * S + i)] *= inv;
            }
            std::vector<float> output(static_cast<size_t>(V));
            for (int h = 0; h < HV; ++h) {
                const double raw_a = av[static_cast<size_t>(h)] + dt_bias[static_cast<size_t>(h)];
                const double sp = raw_a > 20.0 ? raw_a : std::log1p(std::exp(raw_a));
                const double gateval = sp * ssm_a[static_cast<size_t>(h)];
                const double decay = std::exp(gateval);
                const double be = 1.0 / (1.0 + std::exp(-bv[static_cast<size_t>(h)]));
                for (int j = 0; j < S; ++j) {
                    double sk = 0;
                    for (int i = 0; i < S; ++i) {
                        const size_t idx = static_cast<size_t>((i * HV + h) * S + j);
                        sk += state[idx] * hbuf[static_cast<size_t>((HK + (h % HK)) * S + i)];
                    }
                    const double delta = (hbuf[static_cast<size_t>((2 * HK + h) * S + j)] - decay * sk) * be;
                    double osum = 0;
                    for (int i = 0; i < S; ++i) {
                        const size_t idx = static_cast<size_t>((i * HV + h) * S + j);
                        const double ns = decay * state[idx] +
                                          hbuf[static_cast<size_t>((HK + (h % HK)) * S + i)] * delta;
                        state[idx] = static_cast<float>(ns);
                        osum += ns * hbuf[static_cast<size_t>((h % HK) * S + i)];
                    }
                    output[static_cast<size_t>(h * S + j)] = static_cast<float>(osum / std::sqrt(static_cast<double>(S)));
                }
            }
            for (int h = 0; h < HV; ++h) {
                double ss = 0;
                for (int j = 0; j < S; ++j) ss += static_cast<double>(output[static_cast<size_t>(h * S + j)]) *
                                                  static_cast<double>(output[static_cast<size_t>(h * S + j)]);
                const double scale = 1.0 / std::sqrt(ss / S + w.eps);
                for (int j = 0; j < S; ++j) {
                    const double zv = z[static_cast<size_t>(h * S + j)];
                    const double act = w.gate_silu ? zv / (1.0 + std::exp(-zv)) : 1.0 / (1.0 + std::exp(-zv));
                    output[static_cast<size_t>(h * S + j)] = static_cast<float>(
                        static_cast<double>(output[static_cast<size_t>(h * S + j)]) * scale *
                        norm_w[static_cast<size_t>(j)] * act);
                }
            }
            for (int d = 0; d < N; ++d) {
                double a = 0;
                for (int k = 0; k < V; ++k) a += out[static_cast<size_t>(d * V + k)] * output[static_cast<size_t>(k)];
                yout[static_cast<size_t>(t * N + d)] = static_cast<float>(a);
            }
        }
    };

    // Chunk call vs step-by-step calls: same outputs and final state.
    std::vector<float> state_chunk(state_elems, 0.0f), state_step(state_elems, 0.0f);
    std::vector<float> y_chunk(static_cast<size_t>(rows * N)), y_step(static_cast<size_t>(rows * N));
    GdnArgs ga{x.data(), y_chunk.data(), state_chunk.data(), rows};
    check(gdn(w, ga).ok(), "gdn chunk succeeds");
    for (int t = 0; t < rows; ++t) {
        GdnArgs gs{x.data() + t * N, y_step.data() + t * N, state_step.data(), 1};
        check(gdn(w, gs).ok(), "gdn step succeeds");
    }
    check(near_vec(y_chunk, y_step, 1e-6f), "gdn chunk == 4 steps outputs");
    check(near_vec(state_chunk, state_step, 1e-6f), "gdn chunk == 4 steps state");

    std::vector<float> state_ref(state_elems, 0.0f), y_ref;
    reference(x, rows, state_ref, y_ref);
    check(near_vec(y_chunk, y_ref, 2e-4f), "gdn outputs match independent reference");
    check(near_vec(state_chunk, state_ref, 5e-4f), "gdn state matches independent reference");

    // gate_silu variant.
    {
        GdnWeights ws = w;
        ws.gate_silu = true;
        std::vector<float> state(state_elems, 0.0f), ys(static_cast<size_t>(rows * N)), yref;
        GdnArgs a{x.data(), ys.data(), state.data(), rows};
        check(gdn(ws, a).ok(), "gdn gate_silu succeeds");
        std::vector<float> sref(state_elems, 0.0f);
        // Reference with the silu closing gate (our lambda reads w.gate_silu).
        w.gate_silu = true;
        reference(x, rows, sref, yref);
        w.gate_silu = false;
        check(near_vec(ys, yref, 2e-4f), "gdn gate_silu matches reference");
    }

    // State rollover: starting from a nonzero state and conv history, two 2-row chunk calls give the same
    // outputs and carried final state as one 4-row call (the state advances across the call boundary).
    {
        std::vector<float> init(state_elems, 0.0f);
        for (size_t i = 0; i < init.size(); ++i) init[i] = val(static_cast<int>(i), 97) * 0.0625f;
        std::vector<float> state_a = init, state_b = init;
        std::vector<float> ya(static_cast<size_t>(rows * N), 0.0f), yb(ya.size(), 0.0f);
        GdnArgs ga4{x.data(), ya.data(), state_a.data(), rows};
        check(gdn(w, ga4).ok(), "gdn rollover full call succeeds");
        GdnArgs g1{x.data(), yb.data(), state_b.data(), 2};
        check(gdn(w, g1).ok(), "gdn rollover first half succeeds");
        GdnArgs g2{x.data() + 2 * N, yb.data() + 2 * N, state_b.data(), 2};
        check(gdn(w, g2).ok(), "gdn rollover second half succeeds");
        check(near_vec(ya, yb, 1e-6f), "gdn split calls carry state across call boundaries (outputs)");
        check(near_vec(state_a, state_b, 1e-6f), "gdn split calls carry state across call boundaries (state)");
    }

    // Format/shape/argument refusals.
    {
        GdnWeights b = w;
        b.qkv = Matrix{backend::QuantFormat::IQ4_XS, qkv.data(), C, N, 0};
        std::vector<float> st(state_elems, 0.0f);
        GdnArgs a{x.data(), y_chunk.data(), st.data(), rows};
        check(!gdn(b, a).ok(), "gdn refuses unsupported qkv format");
        b = w;
        b.conv = Matrix{backend::QuantFormat::Q8_0, conv.data(), C, K, 0};
        check(!gdn(b, a).ok(), "gdn refuses conv block format with cols=4");
        b = w;
        b.conv_channels = C + 1;
        check(!gdn(b, a).ok(), "gdn refuses conv_channels mismatch");
        b = w;
        b.v_heads = 3;
        check(!gdn(b, a).ok(), "gdn refuses v_heads % k_heads != 0");
        b = w;
        b.norm_w = nullptr;
        check(!gdn(b, a).ok(), "gdn refuses null norm_w");
        b = w;
        GdnArgs bad{x.data(), y_chunk.data(), nullptr, rows};
        check(!gdn(b, bad).ok(), "gdn refuses null state");
        GdnArgs neg{x.data(), y_chunk.data(), st.data(), -1};
        check(!gdn(b, neg).ok(), "gdn refuses negative rows");
        GdnArgs zero{x.data(), y_chunk.data(), nullptr, 0};
        check(gdn(b, zero).ok(), "gdn accepts rows=0");
        w.eps = -1.0f;
        check(!gdn(w, a).ok(), "gdn refuses negative eps");
        w.eps = 1e-5f;
    }
    check(gdn_scratch_bytes(3, C, HV, S) >= static_cast<uint64_t>(3 * (C + 2 * V + 2 * HV) * 4),
          "gdn_scratch_bytes covers the workspace");
}

void test_ple() {
    const int hc = 2, N = 4, D = hc * N, K = 4, dilation = 3, Hrows = (K - 1) * dilation, rows = 2;
    std::vector<float> key(static_cast<size_t>(D * N)), value(static_cast<size_t>(N * N)),
        conv(static_cast<size_t>(D * K)), norm_key(D), norm_query(D), norm_conv(D);
    for (int i = 0; i < D * N; ++i) key[static_cast<size_t>(i)] = val(i, 43) * 0.5f;
    for (int i = 0; i < N * N; ++i) value[static_cast<size_t>(i)] = val(i, 47) * 0.5f;
    for (int i = 0; i < D * K; ++i) conv[static_cast<size_t>(i)] = 0.25f + 0.125f * (i % 7);
    for (int i = 0; i < D; ++i) {
        norm_key[static_cast<size_t>(i)] = 0.5f + 0.125f * (i % 5);
        norm_query[static_cast<size_t>(i)] = 0.75f + 0.125f * ((i + 1) % 4);
        norm_conv[static_cast<size_t>(i)] = 1.0f + 0.125f * ((i + 2) % 3);
    }
    PleWeights w;
    w.key = Matrix{backend::QuantFormat::F32, key.data(), D, N, 0};
    w.value = Matrix{backend::QuantFormat::F32, value.data(), N, N, 0};
    w.conv = Matrix{backend::QuantFormat::F32, conv.data(), D, K, 0};
    w.norm_key = norm_key.data();
    w.norm_query = norm_query.data();
    w.norm_conv = norm_conv.data();
    w.hc = hc;
    w.n_embd = N;
    w.conv_kernel = K;
    w.dilation = dilation;

    std::vector<float> emb(static_cast<size_t>(rows * N));
    for (int i = 0; i < rows * N; ++i) emb[static_cast<size_t>(i)] = val(i, 53) * 0.5f;
    std::vector<float> R0(static_cast<size_t>(rows * D));
    for (int i = 0; i < rows * D; ++i) R0[static_cast<size_t>(i)] = val(i, 59) * 0.25f;

    // Independent reference: grouped norms, signed-sqrt gate, gated value, normalized conv with
    // history rows k*dilation and history advance after each token.
    auto reference = [&](const std::vector<float>& embin, int nrows, std::vector<float>& R,
                         std::vector<float>& hist) {
        const double eps = 1e-6;
        auto gnorm = [&](const std::vector<double>& in, const float* gamma, std::vector<double>& out) {
            out.assign(static_cast<size_t>(D), 0.0);
            for (int c = 0; c < hc; ++c) {
                double ss = 0;
                for (int d = 0; d < N; ++d) {
                    const double v = in[static_cast<size_t>(c * N + d)];
                    ss += v * v;
                }
                const double sc = 1.0 / std::sqrt(ss / N + eps);
                for (int d = 0; d < N; ++d)
                    out[static_cast<size_t>(c * N + d)] =
                        sc * in[static_cast<size_t>(c * N + d)] * gamma[static_cast<size_t>(c * N + d)];
            }
        };
        for (int t = 0; t < nrows; ++t) {
            std::vector<double> kp(D), vp(N), qn(D), kn(D), gated(D), normd(D);
            for (int r = 0; r < D; ++r) {
                double a = 0;
                for (int c = 0; c < N; ++c)
                    a += key[static_cast<size_t>(r * N + c)] * embin[static_cast<size_t>(t * N + c)];
                kp[static_cast<size_t>(r)] = a;
            }
            for (int r = 0; r < N; ++r) {
                double a = 0;
                for (int c = 0; c < N; ++c)
                    a += value[static_cast<size_t>(r * N + c)] * embin[static_cast<size_t>(t * N + c)];
                vp[static_cast<size_t>(r)] = a;
            }
            std::vector<double> hidden(D);
            for (int i = 0; i < D; ++i) hidden[static_cast<size_t>(i)] = R[static_cast<size_t>(t * D + i)];
            gnorm(kp, norm_key.data(), kn);
            gnorm(hidden, norm_query.data(), qn);
            std::vector<double> gate(hc);
            for (int c = 0; c < hc; ++c) {
                double sum = 0;
                for (int d = 0; d < N; ++d)
                    sum += kn[static_cast<size_t>(c * N + d)] * qn[static_cast<size_t>(c * N + d)];
                const double s = sum / std::sqrt(static_cast<double>(N));
                const double mag = std::sqrt(std::max(std::fabs(s), 1e-6));
                const double sign = (s > 0.0) - (s < 0.0);
                gate[static_cast<size_t>(c)] = 1.0 / (1.0 + std::exp(-sign * mag));
                for (int d = 0; d < N; ++d)
                    gated[static_cast<size_t>(c * N + d)] = vp[static_cast<size_t>(d)] * gate[static_cast<size_t>(c)];
            }
            gnorm(gated, norm_conv.data(), normd);
            for (int c = 0; c < D; ++c) {
                double sum = 0;
                for (int k = 0; k < K - 1; ++k)
                    sum += static_cast<double>(hist[static_cast<size_t>(c * Hrows + k * dilation)]) *
                           conv[static_cast<size_t>(c * K + k)];
                const double norm_c = normd[static_cast<size_t>(c)];
                sum += norm_c * conv[static_cast<size_t>(c * K + (K - 1))];
                const double act = sum / (1.0 + std::exp(-sum));
                R[static_cast<size_t>(t * D + c)] =
                    static_cast<float>(hidden[static_cast<size_t>(c)] +
                                       (gated[static_cast<size_t>(c)] + act));
                for (int r = 0; r + 1 < Hrows; ++r)
                    hist[static_cast<size_t>(c * Hrows + r)] = hist[static_cast<size_t>(c * Hrows + r + 1)];
                hist[static_cast<size_t>(c * Hrows + Hrows - 1)] = static_cast<float>(norm_c);
            }
        }
    };

    std::vector<float> R_chunk = R0, R_step_states = R0;
    std::vector<float> hist_chunk(static_cast<size_t>(D * Hrows), 0.0f);
    std::vector<float> hist_step(static_cast<size_t>(D * Hrows), 0.0f);
    // Nonzero initial history to verify history read/advance; copy to both.
    for (int i = 0; i < D * Hrows; ++i)
        hist_chunk[static_cast<size_t>(i)] = hist_step[static_cast<size_t>(i)] = val(i, 61) * 0.125f;
    PleArgs a{emb.data(), R_chunk.data(), hist_chunk.data(), rows};
    check(ple_block(w, a).ok(), "ple_block chunk succeeds");
    for (int t = 0; t < rows; ++t) {
        PleArgs s{emb.data() + t * N, R_step_states.data() + t * D, hist_step.data(), 1};
        check(ple_block(w, s).ok(), "ple_block one-row call succeeds");
    }
    check(near_vec(R_chunk, R_step_states, 1e-6f), "ple_block rows=N == N rows=1 calls (R)");
    check(near_vec(hist_chunk, hist_step, 1e-6f), "ple_block rows=N == N rows=1 calls (history)");

    std::vector<float> R_ref = R0, hist_ref(static_cast<size_t>(D * Hrows));
    for (int i = 0; i < D * Hrows; ++i) hist_ref[static_cast<size_t>(i)] = hist_step[static_cast<size_t>(i)];  // overwritten below
    hist_ref.assign(hist_step.size(), 0.0f);
    for (int i = 0; i < D * Hrows; ++i) hist_ref[static_cast<size_t>(i)] = val(i, 61) * 0.125f;
    reference(emb, rows, R_ref, hist_ref);
    check(near_vec(R_chunk, R_ref, 2e-4f), "ple_block R matches independent reference");
    check(near_vec(hist_chunk, hist_ref, 2e-4f), "ple_block history matches independent reference");
    // History layout: newest normalized row is at c*Hrows + Hrows-1.
    bool moved = false;
    for (int c = 0; c < D; ++c)
        moved = moved || hist_chunk[static_cast<size_t>(c * Hrows + Hrows - 1)] != hist_chunk[static_cast<size_t>(c * Hrows + Hrows - 2)];
    check(moved, "ple_block advances the row-fastest history");

    // PLE row/gamma mapping: a one-hot key matrix and identity value map the 16-row gathered embedding order into
    // the stream/channel layout; the op's per-stream norm/gate treats each contiguous n_embd block as a stream row.
    {
        const int Nm = 4, hcm = 2, Dm = Nm * hcm;
        std::vector<float> km(static_cast<size_t>(Dm * Nm), 0.0f), vm(static_cast<size_t>(Nm * Nm), 0.0f),
            cm(static_cast<size_t>(Dm * K), 0.0f), n1(Dm, 1.0f), n2(Dm, 1.0f), n3(Dm, 1.0f);
        // key rows 0..3 copy emb columns 0..3; rows 4..7 are a second stream copying the same emb columns reversed.
        for (int d = 0; d < Nm; ++d) {
            km[static_cast<size_t>(d * Nm + d)] = 1.0f;
            km[static_cast<size_t>((Nm + d) * Nm + (Nm - 1 - d))] = 1.0f;
            vm[static_cast<size_t>(d * Nm + d)] = 1.0f;
        }
        PleWeights wm = w;
        wm.key = Matrix{backend::QuantFormat::F32, km.data(), Dm, Nm, 0};
        wm.value = Matrix{backend::QuantFormat::F32, vm.data(), Nm, Nm, 0};
        wm.conv = Matrix{backend::QuantFormat::F32, cm.data(), Dm, K, 0};
        wm.norm_key = n1.data();
        wm.norm_query = n2.data();
        wm.norm_conv = n3.data();
        wm.hc = hcm;
        wm.n_embd = Nm;
        const float e[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        std::vector<float> Rr(Dm, 0.0f), hh(static_cast<size_t>(Dm * Hrows), 0.0f);
        PleArgs am{e, Rr.data(), hh.data(), 1};
        check(ple_block(wm, am).ok(), "ple_block one-hot row mapping case succeeds");
        // With identity/zero weights: key_norm per stream is unit-RMS-scaled [1,2,3,4] or reversed, gate nonzero,
        // normalized gated values per stream have RMS gamma 1; result equals gated + silu(0)=gated since conv=0.
        // Both streams see the same value projection 1..4, so the gate differs only by the reversed key (norm
        // invariant to reversal) -> identical streams; nonzero and finite checks confirm the mapping ran.
        bool all_finite = true, nonzero = true;
        for (float v : Rr) {
            all_finite = all_finite && std::isfinite(v);
            nonzero = nonzero && std::fabs(v) > 1e-4f;
        }
        check(all_finite && nonzero, "ple_block projected both streams from the gathered embedding rows");
        check(Rr[0] == Rr[Nm] || near(Rr[0], Rr[Nm], 1e-6f), "ple_block stream rows from reversed key match");
        bool mapped = true;
        for (int c = 0; c < hcm; ++c)
            for (int d = 0; d < Nm; ++d)
                mapped = mapped && near(Rr[static_cast<size_t>(c * Nm + d)],
                                        0.5f * static_cast<float>(d + 1), 1e-6f);
        check(mapped, "ple_block row mapping: value[emb[d]] * gate(0.5) lands at stream*d + d with zero conv");
    }

    // Refusals.
    {
        PleWeights b = w;
        b.key = Matrix{backend::QuantFormat::IQ4_XS, key.data(), D, N, 0};
        std::vector<float> Rr = R0, hh(static_cast<size_t>(D * Hrows), 0.0f);
        PleArgs ar{emb.data(), Rr.data(), hh.data(), rows};
        check(!ple_block(b, ar).ok(), "ple_block refuses unsupported key format");
        b = w;
        b.key = Matrix{backend::QuantFormat::F32, key.data(), D - 1, N, 0};
        check(!ple_block(b, ar).ok(), "ple_block refuses key shape mismatch");
        b = w;
        b.conv = Matrix{backend::QuantFormat::Q8_0, conv.data(), D, K, 0};
        check(!ple_block(b, ar).ok(), "ple_block refuses block-format conv with cols=4");
        b = w;
        b.norm_query = nullptr;
        check(!ple_block(b, ar).ok(), "ple_block refuses null norm_query");
        b = w;
        PleArgs bad{emb.data(), Rr.data(), nullptr, rows};
        check(!ple_block(b, bad).ok(), "ple_block refuses null history");
        b = w;
        b.dilation = 0;
        check(!ple_block(b, ar).ok(), "ple_block refuses dilation=0");
    }
    check(ple_scratch_bytes(3, hc, N) >= static_cast<uint64_t>((3 * (D + N) + 3 * D) * 4), "ple_scratch_bytes covers workspace");
}

void test_shared_expert() {
    const int N = 4, F = 3, rows = 2;
    std::vector<float> gate(static_cast<size_t>(F * N)), up(static_cast<size_t>(F * N)),
        down(static_cast<size_t>(N * F)), gv(N);
    for (int i = 0; i < F * N; ++i) gate[static_cast<size_t>(i)] = val(i, 67);
    for (int i = 0; i < F * N; ++i) up[static_cast<size_t>(i)] = val(i, 71);
    for (int i = 0; i < N * F; ++i) down[static_cast<size_t>(i)] = val(i, 73);
    for (int i = 0; i < N; ++i) gv[static_cast<size_t>(i)] = val(i, 79) * 0.5f;
    std::vector<float> x(static_cast<size_t>(rows * N));
    for (int i = 0; i < rows * N; ++i) x[static_cast<size_t>(i)] = val(i, 83);
    SharedExpertWeights w;
    w.gate = Matrix{backend::QuantFormat::F32, gate.data(), F, N, 0};
    w.up = Matrix{backend::QuantFormat::F32, up.data(), F, N, 0};
    w.down = Matrix{backend::QuantFormat::F32, down.data(), N, F, 0};
    w.gate_vec = Matrix{backend::QuantFormat::F32, gv.data(), 1, N, 0};
    w.n_embd = N;
    w.n_ff = F;
    std::vector<float> out(static_cast<size_t>(rows * N), 0.0f);
    check(shared_expert_gated(w, x.data(), out.data(), rows).ok(), "shared_expert_gated succeeds");
    std::vector<float> expect(static_cast<size_t>(rows * N), 0.0f);
    for (int r = 0; r < rows; ++r) {
        const float* xr = x.data() + r * N;
        double gd = 0;
        for (int i = 0; i < N; ++i) gd += static_cast<double>(gv[static_cast<size_t>(i)]) * xr[i];
        const double g = 1.0 / (1.0 + std::exp(-gd));
        std::vector<double> h(F);
        for (int f = 0; f < F; ++f) {
            double a = 0, b = 0;
            for (int i = 0; i < N; ++i) {
                a += gate[static_cast<size_t>(f * N + i)] * xr[i];
                b += up[static_cast<size_t>(f * N + i)] * xr[i];
            }
            h[static_cast<size_t>(f)] = (a / (1.0 + std::exp(-a))) * b;
        }
        for (int d = 0; d < N; ++d) {
            double a = 0;
            for (int f = 0; f < F; ++f) a += down[static_cast<size_t>(d * F + f)] * h[static_cast<size_t>(f)];
            expect[static_cast<size_t>(r * N + d)] = static_cast<float>(a * g);
        }
    }
    check(near_vec(out, expect, 2e-4f), "shared_expert_gated matches independent reference");

    // Flat gate_vec [N][1] and BF16-exact weights.
    {
        std::vector<float> flat = gv;
        std::vector<uint16_t> g16(F * N), u16(F * N), d16(N * F), gv16(N);
        for (int i = 0; i < F * N; ++i) {
            g16[static_cast<size_t>(i)] = bf16_bits(gate[static_cast<size_t>(i)]);
            u16[static_cast<size_t>(i)] = bf16_bits(up[static_cast<size_t>(i)]);
        }
        for (int i = 0; i < N * F; ++i) d16[static_cast<size_t>(i)] = bf16_bits(down[static_cast<size_t>(i)]);
        for (int i = 0; i < N; ++i) gv16[static_cast<size_t>(i)] = bf16_bits(gv[static_cast<size_t>(i)]);
        SharedExpertWeights wb = w;
        wb.gate = Matrix{backend::QuantFormat::BF16, g16.data(), F, N, 0};
        wb.up = Matrix{backend::QuantFormat::BF16, u16.data(), F, N, 0};
        wb.down = Matrix{backend::QuantFormat::BF16, d16.data(), N, F, 0};
        wb.gate_vec = Matrix{backend::QuantFormat::BF16, gv16.data(), N, 1, 0};
        // BF16 rounds val()*0.5? val() is a quarter multiple <=2.25, exactly representable in BF16; expect equal.
        std::vector<float> outb(static_cast<size_t>(rows * N), 0.0f);
        check(shared_expert_gated(wb, x.data(), outb.data(), rows).ok(), "shared_expert_gated BF16/flat vector succeeds");
        check(near_vec(outb, out, 1e-5f), "shared_expert_gated BF16-exact matches F32");
    }
    // Refusals.
    {
        SharedExpertWeights b = w;
        b.gate = Matrix{backend::QuantFormat::IQ4_XS, gate.data(), F, N, 0};
        check(!shared_expert_gated(b, x.data(), out.data(), rows).ok(), "shared_expert_gated refuses unsupported format");
        b = w;
        b.up = Matrix{backend::QuantFormat::F32, up.data(), F + 1, N, 0};
        check(!shared_expert_gated(b, x.data(), out.data(), rows).ok(), "shared_expert_gated refuses up shape mismatch");
        b = w;
        b.gate_vec = Matrix{backend::QuantFormat::F32, gv.data(), 1, N - 1, 0};
        check(!shared_expert_gated(b, x.data(), out.data(), rows).ok(), "shared_expert_gated refuses gate_vec size mismatch");
        b = w;
        check(!shared_expert_gated(b, nullptr, out.data(), rows).ok(), "shared_expert_gated refuses null x");
        check(!shared_expert_gated(b, x.data(), out.data(), -1).ok(), "shared_expert_gated refuses negative rows");
        check(shared_expert_gated(b, x.data(), out.data(), 0).ok(), "shared_expert_gated accepts rows=0");
    }
    check(shared_expert_scratch_bytes(rows, F) >= static_cast<uint64_t>(rows * (2 * F + 1) * 4),
          "shared_expert_scratch_bytes covers workspace");
}

}  // namespace

int main() {
    test_format_helpers();
    test_linear();
    test_rms_norm_add_rope();
    test_hc();
    test_gdn();
    test_ple();
    test_shared_expert();
    if (fails == 0) {
        std::printf("qwen4exp_backend_ext_host_test: ok\n");
        return 0;
    }
    std::printf("qwen4exp_backend_ext_host_test: %d failure(s)\n", fails);
    return 1;
}
