// tests/backend/backend_cpu_expert_test.cpp - host-only parity/determinism tests for the shared CPU expert engine
// (src/backend/common/cpu_expert_engine.cpp + cpu_expert_avx2.cpp, exposed by all four old-GPU backends through
// OpTable::cpu / CpuExpertOps). No CUDA device or GPU job is used: weights are host buffers and the reference is an
// independent scalar dequantizer from include/basalt/artifact/dequant.hpp.
#include "basalt/backend/stages/cpu.hpp"
#include "basalt/artifact/dequant.hpp"
#include "basalt/platform/compiler.hpp"
#include "backend/common/cpu_expert_kernels.hpp"
#include "backend/common/cpu_expert_quant.hpp"
#include "backend/common/expert_math.hpp"
#include "backend/common/lowbit_decode.hpp"
#include "backend/common/cpu_expert_run.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace basalt;
using namespace basalt::backend;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
uint32_t rng32() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return static_cast<uint32_t>(g_rng);
}

void put16(std::vector<uint8_t>& v, size_t at, uint16_t x) {
    v[at] = static_cast<uint8_t>(x & 0xFF);
    v[at + 1] = static_cast<uint8_t>(x >> 8);
}
void put32(std::vector<uint8_t>& v, size_t at, uint32_t x) {
    for (int i = 0; i < 4; ++i) v[at + i] = static_cast<uint8_t>((x >> (8 * i)) & 0xFF);
}

// Blocks of random payload with safe fp16 scales so reference dots stay O(1)-O(10) and don't overflow/denormal.
std::vector<uint8_t> make_weights(QuantFormat fmt, int rows, int cols) {
    int elems = 0, bytes = 0;
    if (!common::cpu_detail::format_geometry(fmt, elems, bytes)) return {};
    const int blocks_per_row = (cols + elems - 1) / elems;
    std::vector<uint8_t> out(static_cast<size_t>(rows) * blocks_per_row * bytes);
    for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<uint8_t>(rng32() & 0xFF);
    if (fmt == QuantFormat::F32) {
        for (size_t i = 0; i + 4 <= out.size(); i += 4) {
            const float v = (static_cast<float>(rng32() % 2001) - 1000.0f) / 500.0f;
            uint32_t bits;
            std::memcpy(&bits, &v, 4);
            put32(out, i, bits);
        }
        return out;
    }
    const size_t total_blocks = out.size() / static_cast<size_t>(bytes);
    for (size_t b = 0; b < total_blocks; ++b) {
        const size_t base = b * static_cast<size_t>(bytes);
        switch (fmt) {
            case QuantFormat::Q4_0:
                put16(out, base, static_cast<uint16_t>(b & 1 ? 0x2C00 : 0x3000));  // 0.0625 / 0.125
                break;
            case QuantFormat::Q5_0:
                put16(out, base, 0x2C00);
                break;
            case QuantFormat::Q8_0:
                put16(out, base, 0x2800);  // 0.03125
                break;
            case QuantFormat::Q4_K:
                put16(out, base, 0x1400);      // d = 1/1024
                put16(out, base + 2, 0x1000);  // dmin = 1/2048
                break;
            case QuantFormat::IQ4_XS:
                put16(out, base, 0x0C00);  // d = 1/4096
                break;
            case QuantFormat::IQ4_NL:
            case QuantFormat::IQ2_XXS:
            case QuantFormat::IQ2_XS:
            case QuantFormat::IQ2_S:
            case QuantFormat::IQ3_XXS:
            case QuantFormat::IQ3_S:
            case QuantFormat::Q2_0:
                put16(out, base, 0x0C00);  // finite fp16 scale
                break;
            case QuantFormat::MXFP4:
                out[base] = static_cast<uint8_t>(b % 9 == 0 ? b % 2 : 114 + b % 7);
                break;
            default:
                break;
        }
    }
    return out;
}

float ref_dot(QuantFormat fmt, const uint8_t* row, int cols, const float* x) {
    int elems = 0, bytes = 0;
    if (!common::cpu_detail::format_geometry(fmt, elems, bytes)) return 0.0f;
    if (fmt == QuantFormat::F32) {
        double acc = 0.0;
        for (int j = 0; j < cols; ++j) {
            float v;
            std::memcpy(&v, row + j * 4, 4);
            acc += static_cast<double>(v) * x[j];
        }
        return static_cast<float>(acc);
    }
    const int nb = (cols + elems - 1) / elems;
    std::vector<float> tmp(static_cast<size_t>(elems));
    double acc = 0.0;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + static_cast<size_t>(b * bytes);
        switch (fmt) {
            case QuantFormat::Q4_0: dequantize_q4_0(bp, tmp.data()); break;
            case QuantFormat::Q5_0: dequantize_q5_0(bp, tmp.data()); break;
            case QuantFormat::Q8_0: dequantize_q8_0(bp, tmp.data()); break;
            case QuantFormat::Q4_K: dequantize_q4_K(bp, tmp.data()); break;
            case QuantFormat::IQ4_XS: dequantize_iq4_xs(bp, tmp.data()); break;
            case QuantFormat::IQ4_NL:
            case QuantFormat::IQ2_XXS:
            case QuantFormat::IQ2_XS:
            case QuantFormat::IQ2_S:
            case QuantFormat::IQ3_XXS:
            case QuantFormat::IQ3_S:
            case QuantFormat::Q2_0:
                for (int i = 0; i < elems; ++i)
                    tmp[static_cast<size_t>(i)] = backend::lowbit::decode_elem(fmt, bp, i);
                break;
            default: return 0.0f;
        }
        for (int i = 0; i < elems; ++i) {
            const int j = b * elems + i;
            if (j >= cols) break;
            acc += static_cast<double>(tmp[static_cast<size_t>(i)]) * x[j];
        }
    }
    return static_cast<float>(acc);
}

float act_gated(ActivationKind act, float g, float u) {
    switch (act) {
        case ActivationKind::SwiGLU: return (g / (1.0f + std::exp(-g))) * u;
        case ActivationKind::GELU: return 0.5f * g * (1.0f + std::erf(g * 0.70710678118654752440f)) * u;
        case ActivationKind::GELUApprox: {
            const float c = 0.7978845608028654f;
            return 0.5f * g * (1.0f + std::tanh(c * (g + 0.044715f * g * g * g))) * u;
        }
        case ActivationKind::ReLU2: {
            const float r = g > 0.0f ? g : 0.0f;
            return r * r * u;
        }
        case ActivationKind::Identity:
        default: return g * u;
    }
}

float act_ungated(ActivationKind act, float u) {
    switch (act) {
        case ActivationKind::ReLU2: {
            const float r = u > 0.0f ? u : 0.0f;
            return r * r;
        }
        case ActivationKind::GELU: return 0.5f * u * (1.0f + std::erf(u * 0.70710678118654752440f));
        case ActivationKind::GELUApprox: {
            const float c = 0.7978845608028654f;
            return 0.5f * u * (1.0f + std::tanh(c * (u + 0.044715f * u * u * u)));
        }
        case ActivationKind::SiLU: return u / (1.0f + std::exp(-u));
        case ActivationKind::Identity:
        default: return u;
    }
}

struct Layout {
    int n_embd = 0;
    int n_ff = 0;
    int n_expert = 0;
    QuantFormat up_fmt = QuantFormat::F32;
    QuantFormat down_fmt = QuantFormat::F32;
    QuantFormat gate_fmt = QuantFormat::Unknown;   ///< Unknown: up_fmt
    QuantFormat gate() const { return gate_fmt == QuantFormat::Unknown ? up_fmt : gate_fmt; }
    bool gated = false;
    bool fused = false;
    bool split = false;
    ActivationKind act = ActivationKind::SwiGLU;
    std::vector<uint8_t> up_blob;   // fused gate_up or [up] per expert
    std::vector<uint8_t> gate_blob; // split only
    std::vector<uint8_t> down_blob;
    int64_t up_expert_bytes = 0;
    int64_t gate_expert_bytes = 0;
    int64_t down_expert_bytes = 0;
};

CpuExpertPlan make_plan(const Layout& l) {
    CpuExpertPlan p;
    p.n_embd = l.n_embd;
    p.n_ff = l.n_ff;
    p.n_expert = l.n_expert;
    p.gate_up_fmt = l.up_fmt;
    p.gate_fmt = l.gate_fmt;
    p.down_fmt = l.down_fmt;
    p.gated = l.gated;
    p.flags = static_cast<uint32_t>(l.act);
    const int64_t up_row_bytes = common::cpu_detail::format_row_bytes(l.up_fmt, l.n_embd);
    const int64_t down_row_bytes = common::cpu_detail::format_row_bytes(l.down_fmt, l.n_ff);
    const int64_t up_matrix = static_cast<int64_t>(l.n_ff) * up_row_bytes;
    const int64_t down_matrix = static_cast<int64_t>(l.n_embd) * down_row_bytes;
    if (!l.gated) {
        p.up_weights = l.up_blob.data();
        p.up_expert_stride = l.up_expert_bytes > 0 ? l.up_expert_bytes : up_matrix;
        p.down_weights = l.down_blob.data();
        p.down_expert_stride = l.down_expert_bytes > 0 ? l.down_expert_bytes : down_matrix;
    } else if (l.fused) {
        p.gate_up_weights = l.up_blob.data();
        p.gate_up_expert_stride = l.up_expert_bytes;
        p.down_weights = l.down_blob.data();
        p.down_expert_stride = l.down_expert_bytes > 0 ? l.down_expert_bytes : down_matrix;
    } else if (l.split) {
        p.gate_weights = l.gate_blob.data();
        p.gate_expert_stride = l.gate_expert_bytes;
        p.up_weights = l.up_blob.data();
        p.up_expert_stride = l.up_expert_bytes > 0 ? l.up_expert_bytes : up_matrix;
        p.down_weights = l.down_blob.data();
        p.down_expert_stride = l.down_expert_bytes > 0 ? l.down_expert_bytes : down_matrix;
    }
    return p;
}

std::vector<float> reference(const Layout& l, const CpuExpertPlan& p, const float* x, int rows, const int32_t* ids,
                             const float* weights, int top_k, int expert_start, int expert_count) {
    std::vector<float> out(static_cast<size_t>(rows) * static_cast<size_t>(l.n_embd), 0.0f);
    std::vector<float> ff(static_cast<size_t>(l.n_ff));
    const int64_t gu_row = common::cpu_detail::format_row_bytes(l.up_fmt, l.n_embd);
    const int64_t gate_row = common::cpu_detail::format_row_bytes(l.gate(), l.n_embd), gate_matrix = l.n_ff * gate_row;
    const int64_t dn_row = common::cpu_detail::format_row_bytes(l.down_fmt, l.n_ff);
    const int64_t up_matrix = static_cast<int64_t>(l.n_ff) * gu_row;
    const int64_t down_matrix = static_cast<int64_t>(l.n_embd) * dn_row;
    const int64_t up_stride = p.up_expert_stride > 0 ? p.up_expert_stride : up_matrix;
    const int64_t gu_stride = p.gate_up_expert_stride > 0 ? p.gate_up_expert_stride : gate_matrix + up_matrix;
    const int64_t gate_stride = p.gate_expert_stride > 0 ? p.gate_expert_stride : gate_matrix;
    const int64_t down_stride = p.down_expert_stride > 0 ? p.down_expert_stride : down_matrix;
    const uint8_t* up_blob = static_cast<const uint8_t*>(p.up_weights);
    const uint8_t* gate_blob = static_cast<const uint8_t*>(p.gate_weights);
    const uint8_t* gu_blob = static_cast<const uint8_t*>(p.gate_up_weights);
    const uint8_t* down_blob = static_cast<const uint8_t*>(p.down_weights);
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(l.n_embd);
        for (int k = 0; k < top_k; ++k) {
            const int32_t e = ids[static_cast<size_t>(r) * static_cast<size_t>(top_k) + k];
            if (e < 0 || e >= l.n_expert) continue;
            if (expert_count > 0 && (e < expert_start || e >= expert_start + expert_count)) continue;
            const float rw = weights != nullptr ? weights[static_cast<size_t>(r) * top_k + k] : 1.0f;
            if (rw == 0.0f) continue;
            if (!l.gated) {
                const uint8_t* up = up_blob + static_cast<int64_t>(e) * up_stride;
                for (int f = 0; f < l.n_ff; ++f)
                    ff[static_cast<size_t>(f)] = act_ungated(l.act, ref_dot(l.up_fmt,
                        up + static_cast<int64_t>(f) * gu_row, l.n_embd, xr));
            } else if (l.fused) {
                const uint8_t* gu = gu_blob + static_cast<int64_t>(e) * gu_stride;
                for (int f = 0; f < l.n_ff; ++f) {
                    const float g = ref_dot(l.gate(), gu + static_cast<int64_t>(f) * gate_row, l.n_embd, xr);
                    const float u = ref_dot(l.up_fmt, gu + gate_matrix + static_cast<int64_t>(f) * gu_row, l.n_embd, xr);
                    ff[static_cast<size_t>(f)] = act_gated(l.act, g, u);
                }
            } else {
                const uint8_t* gate = gate_blob + static_cast<int64_t>(e) * gate_stride;
                const uint8_t* up = up_blob + static_cast<int64_t>(e) * up_stride;
                for (int f = 0; f < l.n_ff; ++f) {
                    const float g = ref_dot(l.gate(), gate + static_cast<int64_t>(f) * gate_row, l.n_embd, xr);
                    const float u = ref_dot(l.up_fmt, up + static_cast<int64_t>(f) * gu_row, l.n_embd, xr);
                    ff[static_cast<size_t>(f)] = act_gated(l.act, g, u);
                }
            }
            const uint8_t* dn = down_blob + static_cast<int64_t>(e) * down_stride;
            for (int d = 0; d < l.n_embd; ++d) {
                const float v = ref_dot(l.down_fmt, dn + static_cast<int64_t>(d) * dn_row, l.n_ff, ff.data());
                out[static_cast<size_t>(r) * l.n_embd + d] += rw * v;
            }
        }
    }
    return out;
}

Result run(const CpuExpertPlan& p, const float* x, float* out, int rows, const int32_t* ids, const float* weights,
           int top_k, int n_threads, int expert_start = 0, int expert_count = 0) {
    CpuExpertArgs a;
    a.plan = &p;
    a.x = x;
    a.out = out;
    a.rows = rows;
    a.ids = ids;
    a.weights = weights;
    a.top_k = top_k;
    a.n_threads = n_threads;
    a.expert_start = expert_start;
    a.expert_count = expert_count;
    return common::run_cpu_expert(a, "test");
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}
float max_rel_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        const float denom = std::max(1.0f, std::fabs(b[i]));
        m = std::max(m, std::fabs(a[i] - b[i]) / denom);
    }
    return m;
}

struct Xorshift {
    uint64_t s = 0x123456789ABCDEFull;
    float next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return (static_cast<float>(s % 2001) - 1000.0f) / 500.0f;
    }
};

void run_layout_case(const char* name, Layout& l, int rows, int top_k, int n_threads, float rel_tol) {
    l.gate_expert_bytes = 0;
    const int64_t up_row = common::cpu_detail::format_row_bytes(l.up_fmt, l.n_embd);
    const int64_t up_matrix = static_cast<int64_t>(l.n_ff) * up_row;
    const int64_t gate_matrix = l.n_ff * common::cpu_detail::format_row_bytes(l.gate(), l.n_embd);
    const int64_t dn_row = common::cpu_detail::format_row_bytes(l.down_fmt, l.n_ff);
    const int64_t down_matrix = static_cast<int64_t>(l.n_embd) * dn_row;
    if (!l.gated) {
        l.up_expert_bytes = up_matrix;
        l.up_blob = make_weights(l.up_fmt, l.n_expert * l.n_ff, l.n_embd);
    } else if (l.fused) {
        l.up_expert_bytes = gate_matrix + up_matrix;
        l.up_blob.clear();
        for (int m = 0; m < 2 * l.n_expert; ++m) {
            const std::vector<uint8_t> rows_of = make_weights(m % 2 == 0 ? l.gate() : l.up_fmt, l.n_ff, l.n_embd);
            l.up_blob.insert(l.up_blob.end(), rows_of.begin(), rows_of.end());
        }
    } else {
        l.up_expert_bytes = up_matrix;
        l.gate_expert_bytes = gate_matrix;
        l.up_blob = make_weights(l.up_fmt, l.n_expert * l.n_ff, l.n_embd);
        l.gate_blob = make_weights(l.gate(), l.n_expert * l.n_ff, l.n_embd);
    }
    l.down_expert_bytes = down_matrix;
    l.down_blob = make_weights(l.down_fmt, l.n_expert * l.n_embd, l.n_ff);
    CpuExpertPlan p = make_plan(l);

    Xorshift xr;
    std::vector<float> x(static_cast<size_t>(rows) * l.n_embd);
    for (float& v : x) v = xr.next();
    std::vector<int32_t> ids(static_cast<size_t>(rows) * top_k);
    std::vector<float> wts(static_cast<size_t>(rows) * top_k);
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < top_k; ++k) {
            // Include the last expert and, on one row, a repeated id to exercise grouping.
            ids[static_cast<size_t>(r) * top_k + k] =
                (r == rows - 1 && k == 0) ? l.n_expert - 1 : (r * top_k + k) % l.n_expert;
            wts[static_cast<size_t>(r) * top_k + k] = 0.2f * static_cast<float>(k + 1);
        }
    }
    const std::vector<float> ref = reference(l, p, x.data(), rows, ids.data(), wts.data(), top_k, 0, 0);

    std::vector<float> out1(static_cast<size_t>(rows) * l.n_embd, -7.0f);
    Result r1 = run(p, x.data(), out1.data(), rows, ids.data(), wts.data(), top_k, 1);
    check(r1.ok(), (std::string(name) + " single-thread run ok").c_str());
    std::vector<float> outn(static_cast<size_t>(rows) * l.n_embd, -5.0f);
    Result rn = run(p, x.data(), outn.data(), rows, ids.data(), wts.data(), top_k, n_threads);
    check(rn.ok(), (std::string(name) + " multi-thread run ok").c_str());
    const float ad = max_abs_diff(out1, ref);
    const float rd = max_rel_diff(out1, ref);
    std::printf("ok  %s: max_abs=%.6g max_rel=%.6g (tol %.1e)\n", name, ad, rd,
                static_cast<double>(rel_tol));
    check(rd <= rel_tol, (std::string(name) + " matches scalar reference tolerance").c_str());
    const float thread_diff = max_abs_diff(out1, outn);
    if (thread_diff != 0.0f) std::printf("  %s: thread diff=%.6g\n", name, thread_diff);
    check(thread_diff == 0.0f, (std::string(name) + " output bitwise independent of n_threads").c_str());
}

void test_q4_0_ungated_relu2() {
    Layout l;
    l.n_embd = 64;
    l.n_ff = 96;
    l.n_expert = 3;
    l.up_fmt = QuantFormat::Q4_0;
    l.down_fmt = QuantFormat::Q4_0;
    l.gated = false;
    l.act = ActivationKind::ReLU2;
    run_layout_case("Q4_0 ungated ReLU2 rows=3", l, 3, 2, 4, 2e-4f);

    // Nemotron-style [up | down] per-expert single blob with shared stride/blob_bytes.
    l.up_expert_bytes = 0;
    l.up_blob.clear();
    l.down_blob.clear();
    const int64_t up_row = common::cpu_detail::format_row_bytes(QuantFormat::Q4_0, l.n_embd);
    const int64_t dn_row = common::cpu_detail::format_row_bytes(QuantFormat::Q4_0, l.n_ff);
    const int64_t up_matrix = static_cast<int64_t>(l.n_ff) * up_row;
    const int64_t down_matrix = static_cast<int64_t>(l.n_embd) * dn_row;
    const int64_t blob_bytes = up_matrix + down_matrix;
    std::vector<uint8_t> blob;
    blob.assign(static_cast<size_t>(l.n_expert) * static_cast<size_t>(blob_bytes), 0x11);
    for (int e = 0; e < l.n_expert; ++e) {
        std::vector<uint8_t> up = make_weights(QuantFormat::Q4_0, l.n_ff, l.n_embd);
        std::vector<uint8_t> dn = make_weights(QuantFormat::Q4_0, l.n_embd, l.n_ff);
        std::memcpy(blob.data() + static_cast<size_t>(e) * blob_bytes, up.data(), up.size());
        std::memcpy(blob.data() + static_cast<size_t>(e) * blob_bytes + up_matrix, dn.data(), dn.size());
    }
    CpuExpertPlan p;
    p.n_embd = l.n_embd;
    p.n_ff = l.n_ff;
    p.n_expert = l.n_expert;
    p.gate_up_fmt = QuantFormat::Q4_0;
    p.down_fmt = QuantFormat::Q4_0;
    p.up_weights = blob.data();
    p.down_weights = blob.data() + up_matrix;
    p.up_expert_stride = blob_bytes;
    p.down_expert_stride = blob_bytes;
    p.gated = false;
    p.flags = static_cast<uint32_t>(ActivationKind::ReLU2);
    const int rows = 4, top_k = 2;
    Xorshift xr;
    std::vector<float> x(static_cast<size_t>(rows) * l.n_embd);
    for (float& v : x) v = xr.next();
    const int32_t ids[8] = {0, 1, 2, 0, 1, 1, -1, 5};
    const float wts[8] = {0.3f, 0.7f, 0.5f, 0.5f, 0.25f, 0.75f, 1.0f, 1.0f};
    std::vector<float> ref = reference(l, p, x.data(), rows, ids, wts, top_k, 0, 0);
    std::vector<float> out(static_cast<size_t>(rows) * l.n_embd, 0.0f);
    Result r = run(p, x.data(), out.data(), rows, ids, wts, top_k, 3);
    check(r.ok(), "Q4_0 ungated [up|down] single-blob run ok");
    check(max_rel_diff(out, ref) <= 2e-4f, "Q4_0 ungated [up|down] stride view matches scalar reference");
    // Repeated expert id, out-of-range id and expert-range filter.
    std::vector<float> out_filter(static_cast<size_t>(rows) * l.n_embd, 0.0f);
    Result rf = run(p, x.data(), out_filter.data(), rows, ids, wts, top_k, 2, 1, 1);
    check(rf.ok(), "Q4_0 expert range filter ok");
    std::vector<float> ref_filter = reference(l, p, x.data(), rows, ids, wts, top_k, 1, 1);
    check(max_rel_diff(out_filter, ref_filter) <= 2e-4f, "Q4_0 expert range filter matches reference");
}

void test_gated_formats() {
    {
        Layout l;
        l.n_embd = 64;
        l.n_ff = 32;
        l.n_expert = 2;
        l.up_fmt = QuantFormat::Q8_0;
        l.down_fmt = QuantFormat::Q8_0;
        l.gated = true;
        l.fused = true;
        l.act = ActivationKind::SwiGLU;
        run_layout_case("Q8_0 gated fused SwiGLU rows=2", l, 2, 2, 3, 2e-4f);
    }
    {
        Layout l;
        l.n_embd = 256;
        l.n_ff = 256;
        l.n_expert = 2;
        l.up_fmt = QuantFormat::Q4_K;
        l.down_fmt = QuantFormat::Q4_K;
        l.gated = true;
        l.split = true;
        l.act = ActivationKind::ReLU2;
        run_layout_case("Q4_K gated split ReLU2 rows=2", l, 2, 2, 2, 2e-4f);
    }
    {
        Layout l;
        l.n_embd = 256;
        l.n_ff = 256;
        l.n_expert = 2;
        l.up_fmt = QuantFormat::IQ4_XS;
        l.down_fmt = QuantFormat::IQ4_XS;
        l.gated = false;
        l.act = ActivationKind::ReLU2;
        run_layout_case("IQ4_XS ungated ReLU2 rows=2", l, 2, 2, 4, 2e-4f);
    }
    {
        Layout l;
        l.n_embd = 256;
        l.n_ff = 256;
        l.n_expert = 2;
        l.up_fmt = QuantFormat::IQ4_XS;
        l.down_fmt = QuantFormat::Q4_K;
        l.gated = true;
        l.fused = true;
        l.act = ActivationKind::SwiGLU;
        run_layout_case("IQ4_XS/Q4_K gated fused SwiGLU rows=2", l, 2, 2, 2, 2e-4f);
    }
    for (const bool fused : {true, false}) {   // gate, up and down rows of three types, with gate rows longer and shorter than up rows
        for (const auto& [gate, up] : {std::pair{QuantFormat::Q8_0, QuantFormat::IQ4_XS}, std::pair{QuantFormat::IQ4_XS, QuantFormat::Q8_0}}) {
            Layout l;
            l.n_embd = l.n_ff = 256;
            l.n_expert = 3;
            l.gate_fmt = gate;
            l.up_fmt = up;
            l.down_fmt = QuantFormat::Q4_K;
            l.gated = true;
            l.fused = fused;
            l.split = !fused;
            l.act = ActivationKind::SwiGLU;
            run_layout_case((std::string(backend::quant_format_name(gate)) + " + " + backend::quant_format_name(up) + (fused ? " fused" : " split")).c_str(), l, 2, 2, 3, 2e-4f);
        }
    }
}

void test_scalar_and_activations() {
    // F32 gated split GELU (scalar fallback path, independent of SIMD dispatch).
    {
        Layout l;
        l.n_embd = 8;
        l.n_ff = 4;
        l.n_expert = 2;
        l.up_fmt = QuantFormat::F32;
        l.down_fmt = QuantFormat::F32;
        l.gated = true;
        l.split = true;
        l.act = ActivationKind::GELU;
        run_layout_case("F32 gated split GELU", l, 2, 1, 2, 1e-5f);
    }
    // Q5_0 ungated ReLU2 falls through to the scalar decoder (no AVX2 kernel).
    {
        Layout l;
        l.n_embd = 64;
        l.n_ff = 32;
        l.n_expert = 2;
        l.up_fmt = QuantFormat::Q5_0;
        l.down_fmt = QuantFormat::Q5_0;
        l.gated = false;
        l.act = ActivationKind::ReLU2;
        run_layout_case("Q5_0 ungated ReLU2 scalar fallback", l, 2, 1, 2, 2e-4f);
    }
    // Every ungated activation kind.
    const ActivationKind acts[] = {ActivationKind::GELU, ActivationKind::GELUApprox, ActivationKind::SiLU,
                                   ActivationKind::Identity};
    for (ActivationKind a : acts) {
        Layout l;
        l.n_embd = 64;
        l.n_ff = 32;
        l.n_expert = 2;
        l.up_fmt = QuantFormat::Q4_0;
        l.down_fmt = QuantFormat::Q4_0;
        l.gated = false;
        l.act = a;
        run_layout_case("Q4_0 ungated activation variants", l, 1, 1, 2, 2e-4f);
    }
    // Default activation is SwiGLU; null weight pointer uses 1.0; weight 0 slot skipped.
    {
        Layout l;
        l.n_embd = 64;
        l.n_ff = 32;
        l.n_expert = 2;
        l.up_fmt = QuantFormat::Q4_0;
        l.down_fmt = QuantFormat::Q4_0;
        l.gated = false;
        l.act = ActivationKind::ReLU2;
        run_layout_case("Q4_0 null/zero weights baseline", l, 1, 2, 1, 2e-4f);
        // Reuse generated layout via a local plan/weights rebuild (run_layout_case populated l).
        CpuExpertPlan p = make_plan(l);
        Xorshift xr;
        std::vector<float> x(64), out(64, 0.0f), out_null(64, 0.0f);
        for (float& v : x) v = xr.next();
        const int32_t ids[2] = {0, 1};
        const float wts[2] = {0.4f, 0.6f};
        check(run(p, x.data(), out.data(), 1, ids, wts, 2, 1).ok(), "Q4_0 weighted run ok");
        check(run(p, x.data(), out_null.data(), 1, ids, nullptr, 2, 1).ok(), "Q4_0 null weights run ok");
        std::vector<float> ref_null = reference(l, p, x.data(), 1, ids, nullptr, 2, 0, 0);
        check(max_rel_diff(out_null, ref_null) <= 2e-4f, "null weights default to 1.0");
        const float zero_w[2] = {0.0f, 0.6f};
        std::vector<float> out_zero(64, 0.0f), ref_zero = reference(l, p, x.data(), 1, ids, zero_w, 2, 0, 0);
        check(run(p, x.data(), out_zero.data(), 1, ids, zero_w, 2, 1).ok(), "Q4_0 zero weight run ok");
        check(max_rel_diff(out_zero, ref_zero) <= 2e-4f, "zero route weight skipped");
    }
}

void test_refusals_and_layout_rules() {
    Layout l;
    l.n_embd = 64;
    l.n_ff = 32;
    l.n_expert = 1;
    l.up_fmt = QuantFormat::Q4_0;
    l.down_fmt = QuantFormat::Q4_0;
    l.gated = false;
    l.act = ActivationKind::ReLU2;
    l.up_expert_bytes = 32 * 18 * 2;
    l.up_blob.assign(static_cast<size_t>(l.up_expert_bytes), 0);
    l.down_expert_bytes = 64 * 18 * 2;
    l.down_blob.assign(static_cast<size_t>(l.down_expert_bytes), 0);
    CpuExpertPlan p = make_plan(l);
    float x[64] = {};
    float out[64] = {};
    int32_t ids[1] = {0};
    float wts[1] = {1.0f};

    CpuExpertPlan bad = p;
    bad.gate_up_fmt = QuantFormat::Unknown;
    check(run(bad, x, out, 1, ids, wts, 1, 1).status == Status::Refused, "unsupported quant format refused");
    bad = p;
    bad.flags = 6;
    check(run(bad, x, out, 1, ids, wts, 1, 1).status == Status::Refused, "invalid activation flag refused");
    bad = p;
    bad.flags = 0;  // SwiGLU is gated-only
    check(run(bad, x, out, 1, ids, wts, 1, 1).status == Status::Refused, "ungated SwiGLU refused");
    bad = p;
    bad.gate_up_weights = l.up_blob.data();
    check(run(bad, x, out, 1, ids, wts, 1, 1).status == Status::Error, "ungated plan carrying gate_up refused");
    bad = p;
    bad.up_weights = nullptr;
    check(run(bad, x, out, 1, ids, wts, 1, 1).status == Status::Error, "ungated plan missing up refused");
    bad = p;
    bad.down_weights = nullptr;
    check(run(bad, x, out, 1, ids, wts, 1, 1).status == Status::Error, "missing down refused");
    bad = p;
    bad.n_embd = 0;
    check(run(bad, x, out, 1, ids, wts, 1, 1).status == Status::Error, "invalid geometry refused");
    CpuExpertArgs null_args;
    check(common::run_cpu_expert(null_args, "test").status == Status::Error, "null plan refused");
    CpuExpertArgs bad_args;
    bad_args.plan = &p;
    bad_args.rows = 0;
    check(common::run_cpu_expert(bad_args, "test").status == Status::Error, "zero rows refused");
}

void test_qfn_lowbit_expert_formats() {
    // QFN routed expert formats: gate_up IQ2/IQ3 families (256-element blocks) and down IQ4_NL / Q2_0.
    const QuantFormat up_formats[] = {QuantFormat::IQ2_XXS, QuantFormat::IQ2_XS, QuantFormat::IQ2_S,
                                      QuantFormat::IQ3_XXS, QuantFormat::IQ3_S};
    for (QuantFormat up : up_formats) {
        Layout l;
        l.n_embd = 256;
        l.n_ff = 64;
        l.n_expert = 2;
        l.up_fmt = up;
        l.down_fmt = (up == QuantFormat::IQ3_XXS) ? QuantFormat::IQ4_NL : QuantFormat::Q2_0;
        l.gated = true;
        l.fused = true;
        l.act = ActivationKind::SwiGLU;
        run_layout_case("QFN low-bit gated fused SwiGLU rows=2", l, 2, 2, 2, 5e-4f);
    }
    {
        // Real QFN geometry (n_embd 2560, ff 640) mixed IQ3_S gate_up + IQ4_NL down, one expert/row.
        Layout l;
        l.n_embd = 2560;
        l.n_ff = 640;
        l.n_expert = 1;
        l.up_fmt = QuantFormat::IQ3_S;
        l.down_fmt = QuantFormat::IQ4_NL;
        l.gated = true;
        l.fused = true;
        l.act = ActivationKind::SwiGLU;
        run_layout_case("QFN geometry IQ3_S/IQ4_NL fused rows=1", l, 1, 1, 3, 5e-4f);
    }
}

void test_q4_0_64_block_and_multi_row() {
    // Larger realistic-width shape (n_embd=192 = 6 Q4_0 blocks, n_ff=128 = 4 blocks) with many rows/experts to
    // exercise the grouped task schedule, repeated experts, thread pool, and row-block scratch chunking.
    Layout l;
    l.n_embd = 192;
    l.n_ff = 128;
    l.n_expert = 4;
    l.up_fmt = QuantFormat::Q4_0;
    l.down_fmt = QuantFormat::Q4_0;
    l.gated = false;
    l.act = ActivationKind::ReLU2;
    run_layout_case("Q4_0 ungated 192x128 rows=8 n_threads=6", l, 8, 3, 6, 5e-4f);
}

#if defined(__GNUC__) && (defined(__x86_64__))
constexpr int kAvxCols = 2560;
std::vector<float> avx_rows() {
    std::vector<float> x(static_cast<size_t>(kAvxCols) * 3);
    for (float& f : x) f = (static_cast<float>(rng32() % 20001) - 10000.0f) / 3000.0f;
    return x;
}
void check_avx2_rows(QuantFormat fmt, const std::vector<uint8_t>& w, int rows, const std::vector<float>& x) {
    const int64_t rb = common::cpu_detail::format_row_bytes(fmt, kAvxCols);
    for (int nt = 1; nt <= 3; ++nt) {
        std::vector<float> out(static_cast<size_t>(rows * nt));
        const float* act[3];
        float* dst[3];
        for (int t = 0; t < nt; ++t) {
            act[t] = x.data() + t * kAvxCols;
            dst[t] = out.data() + t * rows;
        }
        check(common::cpu_expert_rows_avx2(fmt, w.data(), rb, kAvxCols, act, nt, dst, rows), "format has an AVX2 kernel");
        for (int t = 0; t < nt; ++t)
            for (int r = 0; r < rows; ++r) {
                const float ref = common::cpu_detail::dot_row(fmt, w.data() + r * rb, kAvxCols, act[t]);
                check(std::isfinite(ref) && std::memcmp(&ref, &dst[t][r], 4) == 0,
                      (std::string(quant_format_name(fmt)) + " AVX2 row has the oracle's bits").c_str());
            }
    }
}
#endif

// Every AVX2 row kernel gives the scalar oracle's bits, whatever the number of tokens and rows it serves at once, for
// random payloads under block scales of either sign, zero and subnormal ones included.
void test_avx2_rows_have_the_oracle_bits() {
#if defined(__GNUC__) && (defined(__x86_64__))
    if (!basalt::platform::cpu_has_avx2()) return;
    const int rows = 33;
    const uint16_t scales[] = {0x0C00, 0x8C00, 0x3C01, 0xBFFF, 0x0001, 0x83FF, 0x0000, 0x8000, 0x2ABC};
    const std::vector<float> x = avx_rows();
    const QuantFormat fmts[] = {QuantFormat::Q4_0,    QuantFormat::Q8_0,   QuantFormat::Q2_0,   QuantFormat::Q4_K,
                                QuantFormat::IQ4_NL,  QuantFormat::IQ4_XS, QuantFormat::IQ2_XXS, QuantFormat::IQ2_XS,
                                QuantFormat::IQ2_S,   QuantFormat::IQ3_XXS, QuantFormat::IQ3_S};
    for (const QuantFormat fmt : fmts) {
        std::vector<uint8_t> w = make_weights(fmt, rows, kAvxCols);
        int elems = 0, bytes = 0;
        common::cpu_detail::format_geometry(fmt, elems, bytes);
        for (size_t b = 0; b * static_cast<size_t>(bytes) < w.size(); ++b)   // each row's blocks see every scale
            put16(w, b * static_cast<size_t>(bytes), scales[(b + b / 7) % std::size(scales)]);
        check_avx2_rows(fmt, w, rows, x);
    }
    std::vector<float> g, u, h;
    for (float v = -120.0f; v < 120.0f; v += 0.0173f) g.push_back(v);
    for (const float v : {0.0f, -0.0f, 1e-30f, -1e-30f, 3e4f, -3e4f}) g.push_back(v);
    u.assign(g.size(), 1.0f);
    h.resize(g.size());
    common::cpu_expert_swiglu_avx2(g.data(), u.data(), h.data(), static_cast<int>(g.size()));
    for (size_t i = 0; i < g.size(); ++i) {
        const float ref = expert_math::silu(g[i]);
        check(std::memcmp(&ref, &h[i], 4) == 0, "SiLU vector has the scalar's bits");
        const double x64 = g[i], want = x64 / (1.0 + std::exp(-x64));
        check(std::fabs(ref - want) <= 3e-7 * std::fabs(want) + 1e-30, "SiLU is within a few ulp");
    }
    h = g;
    common::cpu_expert_relu2_capped_avx2(h.data(), 16.0f, static_cast<int>(h.size()));
    for (size_t i = 0; i < g.size(); ++i) {
        const float ref = expert_math::relu2_capped(g[i], 16.0f);
        check(std::memcmp(&ref, &h[i], 4) == 0, "capped ReLU2 vector has the scalar's bits");
        const double t = g[i] > 0 ? 16.0 * std::tanh(static_cast<double>(g[i]) / 16.0) : 0.0;
        check(std::fabs(ref - t * t) <= 1e-6 * t * t + 1e-37, "capped ReLU2 is within a few ulp");
    }
    u.assign(g.rbegin(), g.rend());
    common::cpu_expert_swiglu_softcapped_avx2(g.data(), u.data(), h.data(), 4.0f, 25.0f, static_cast<int>(g.size()));
    for (size_t i = 0; i < g.size(); ++i) {
        const float ref = expert_math::swiglu_softcapped(g[i], u[i], 4.0f, 25.0f);
        check(std::memcmp(&ref, &h[i], 4) == 0, "soft-capped SwiGLU vector has the scalar's bits");
        const double gd = g[i], ud = u[i], want = 4.0 * std::tanh(gd / 4.0) / (1.0 + std::exp(-gd)) * 25.0 * std::tanh(ud / 25.0);
        check(std::fabs(ref - want) <= 1e-6 * std::fabs(want) + 1e-30, "soft-capped SwiGLU is within a few ulp");
    }
#endif
}

// Near the end of main, so the cases before it keep their random weights.
void test_mxfp4_rows() {
#if defined(__GNUC__) && (defined(__x86_64__))
    if (!basalt::platform::cpu_has_avx2()) return;
    const std::vector<uint8_t> w = make_weights(QuantFormat::MXFP4, 33, kAvxCols);
    check_avx2_rows(QuantFormat::MXFP4, w, 33, avx_rows());
#endif
}

// The gated activations' vector forms have the scalar functions' bits: every pair of special values, every length up to
// 40 (so every rest of eight), nothing written behind the end, and a million random pairs, half of them any bit pattern.
void test_gated_activations() {
#if defined(__GNUC__) && (defined(__x86_64__))
    if (!basalt::platform::cpu_has_avx2()) return;
    struct Form {
        const char* name;
        bool nan;   // takes NaN as the scalar does
        std::function<void(const float*, const float*, float*, int)> vec;
        std::function<float(float, float)> scalar;
    };
    std::vector<Form> forms = {
        {"SwiGLU", true, common::cpu_expert_swiglu_avx2, [](float g, float u) { return expert_math::silu(g) * u; }},
        {"soft-capped SwiGLU", false, [](const float* g, const float* u, float* o, int n) { common::cpu_expert_swiglu_softcapped_avx2(g, u, o, 4.0f, 25.0f, n); },
         [](float g, float u) { return expert_math::swiglu_softcapped(g, u, 4.0f, 25.0f); }},
        {"GELU gate", true, common::cpu_expert_gelu_tanh_avx2, [](float g, float u) { return expert_math::gelu_tanh(g) * u; }}};
    const std::pair<float, float> limits[] = {{10.0f, 10.0f}, {1.5f, 0.25f}, {100.0f, 3e38f}};
    for (const auto& [gm, ul] : limits)
        forms.push_back({"clamped SwiGLU", true, [gm = gm, ul = ul](const float* g, const float* u, float* o, int n) { common::cpu_expert_swiglu_clamped_avx2(g, u, o, gm, ul, n); },
                         [gm = gm, ul = ul](float g, float u) { return expert_math::swiglu_clamped(g, u, gm, ul); }});
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> some = {0.0f, inf, nan, 1e-45f, 1.1754942e-38f, 1.17549435e-38f, 1e-30f, 1e-5f, 0.3f, 1.0f, 1e19f, 3.4028235e38f};
    for (const float v : {0.25f, 1.5f, 3.0f, 4.0f, 10.0f, 25.0f, 87.0f, 88.0f, 100.0f})
        for (const float w : {v, std::nextafter(v, 0.0f), std::nextafter(v, inf)}) some.push_back(w);
    for (size_t i = 0, n = some.size(); i < n; ++i) some.push_back(-some[i]);
    std::vector<float> g, u;
    for (const float a : some)
        for (const float b : some) g.push_back(a), u.push_back(b);
    for (int i = 0; i < 1000000; ++i) {
        const uint32_t bits[2] = {rng32(), rng32()};
        float v[2];
        std::memcpy(v, bits, sizeof v);
        if (i % 2 != 0)
            for (int k = 0; k < 2; ++k) v[k] = (static_cast<float>(bits[k] >> 8) / 8388608.0f - 1.0f) * 15.0f;
        g.push_back(v[0]), u.push_back(v[1]);
    }
    for (const Form& f : forms) {
        // which of two NaN a product keeps is the compiler's choice: there any NaN is right
        const auto same = [&](size_t i, float got) {
            const float want = f.scalar(g[i], u[i]);
            return std::memcmp(&want, &got, 4) == 0 || (std::isnan(g[i]) && std::isnan(u[i]) && std::isnan(got)) ||
                   (!f.nan && (std::isnan(g[i]) || std::isnan(u[i])));
        };
        std::vector<float> h(g.size());
        f.vec(g.data(), u.data(), h.data(), static_cast<int>(g.size()));
        size_t wrong = 0;
        for (size_t i = 0; i < g.size(); ++i)
            if (!same(i, h[i]) && wrong++ < 3) std::printf("  %s: g %a u %a gave %a, not %a\n", f.name, g[i], u[i], h[i], f.scalar(g[i], u[i]));
        check(wrong == 0, (std::string(f.name) + " vector has the scalar's bits").c_str());
        bool lengths = true, kept = true;
        for (int n = 0; n <= 40; ++n)
            for (size_t at = 0; at + 40 <= some.size() * some.size(); at += 37) {
                std::vector<float> out(48, 7.0f);
                f.vec(g.data() + at, u.data() + at, out.data(), n);
                for (int i = 0; i < n; ++i) lengths = lengths && same(at + static_cast<size_t>(i), out[static_cast<size_t>(i)]);
                for (size_t i = static_cast<size_t>(n); i < out.size(); ++i) kept = kept && out[i] == 7.0f;
            }
        check(lengths, (std::string(f.name) + " has the scalar's bits at every length").c_str());
        check(kept, (std::string(f.name) + " writes nothing behind the end").c_str());
    }
#endif
}

// Whole gated experts with each activation, in the types the models mix, for 1 to 9 rows and any number of threads.
void test_engine_activations() {
    using F = QuantFormat;
    const int n_embd = 256, n_ff = 256, n_expert = 5, top_k = 2, rows = 9;
    const std::pair<F, F> fmts[] = {{F::Q2_0, F::Q2_0},     {F::IQ2_XXS, F::Q2_0},   {F::Q2_0, F::IQ2_XXS},   {F::IQ2_XS, F::IQ2_XS},
                                    {F::IQ2_S, F::IQ2_S},   {F::IQ3_XXS, F::IQ4_NL}, {F::IQ3_S, F::IQ3_S},    {F::IQ4_NL, F::IQ4_XS},
                                    {F::IQ4_XS, F::IQ4_NL}, {F::Q4_0, F::Q8_0},      {F::Q8_0, F::Q4_0},      {F::Q4_K, F::Q4_K}};
    std::vector<float> x(static_cast<size_t>(rows * n_embd));
    for (float& f : x) f = (static_cast<float>(rng32() % 20001) - 10000.0f) / 3000.0f;
    std::vector<int32_t> ids(static_cast<size_t>(rows * top_k));
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = i == 5 ? -1 : static_cast<int32_t>((i * 3 + i / 4) % n_expert);
    const size_t ff = static_cast<size_t>(n_ff), wide = static_cast<size_t>(n_embd);
    for (const auto& [gu_fmt, down_fmt] : fmts) {
        const std::string name = std::string(quant_format_name(gu_fmt)) + "/" + quant_format_name(down_fmt);
        const std::vector<uint8_t> gu = make_weights(gu_fmt, n_expert * 2 * n_ff, n_embd), down = make_weights(down_fmt, n_expert * n_embd, n_ff);
        const int64_t gb = common::cpu_detail::format_row_bytes(gu_fmt, n_embd), db = common::cpu_detail::format_row_bytes(down_fmt, n_ff);
        CpuExpertPlan plain;
        plain.n_embd = n_embd, plain.n_ff = n_ff, plain.n_expert = n_expert;
        plain.gate_up_fmt = gu_fmt, plain.down_fmt = down_fmt;
        plain.gate_up_weights = gu.data(), plain.down_weights = down.data();
        std::vector<float> gate(ids.size() * ff), up(ids.size() * ff);
        std::vector<float> sizes[2];
        for (size_t s = 0; s < ids.size(); ++s)
            for (int f = 0; f < n_ff && ids[s] >= 0; ++f) {
                const float* xr = x.data() + s / static_cast<size_t>(top_k) * wide;
                const uint8_t* at = gu.data() + (ids[s] * 2 * n_ff + f) * gb;
                const size_t i = s * ff + static_cast<size_t>(f);
                gate[i] = common::cpu_detail::dot_row(gu_fmt, at, n_embd, xr);
                up[i] = common::cpu_detail::dot_row(gu_fmt, at + n_ff * gb, n_embd, xr);
                sizes[0].push_back(std::fabs(gate[i])), sizes[1].push_back(std::fabs(up[i]));
            }
        for (auto& v : sizes) std::sort(v.begin(), v.end());   // the limits: what half the values stay under
        CpuExpertPlan capped = plain, clamped = plain, gelu = plain;
        capped.gate_softcap = 4.0f, capped.up_softcap = 25.0f;
        clamped.gate_max = sizes[0][sizes[0].size() / 2], clamped.up_limit = sizes[1][sizes[1].size() / 2];
        gelu.gelu_tanh = true;
        for (const CpuExpertPlan* p : {&plain, &capped, &clamped, &gelu}) {
            const char* const form = p == &plain ? " plain" : p == &capped ? " soft-capped" : p == &clamped ? " clamped" : " GELU";
            std::vector<float> want(ids.size() * wide, 7.0f), h(ff);
            for (size_t s = 0; s < ids.size(); ++s) {
                if (ids[s] < 0) continue;
                for (size_t f = 0; f < ff; ++f) {
                    const float g = gate[s * ff + f], u = up[s * ff + f];
                    h[f] = p == &plain     ? expert_math::silu(g) * u
                           : p == &capped  ? expert_math::swiglu_softcapped(g, u, 4.0f, 25.0f)
                           : p == &clamped ? expert_math::swiglu_clamped(g, u, p->gate_max, p->up_limit)
                                           : expert_math::gelu_tanh(g) * u;
                }
                for (int d = 0; d < n_embd; ++d)
                    want[s * wide + static_cast<size_t>(d)] = common::cpu_detail::dot_row(down_fmt, down.data() + (ids[s] * n_embd + d) * db, n_ff, h.data());
            }
            bool ran = true, same = true;
            for (int m = 1; m <= rows; ++m)
                for (const int threads : {1, 2, 3, 5, 6, 0}) {
                    const size_t n = static_cast<size_t>(m * top_k) * wide;
                    std::vector<float> got(n, 7.0f);
                    CpuExpertArgs a;
                    a.plan = p, a.x = x.data(), a.slot_out = got.data(), a.rows = m, a.ids = ids.data(), a.top_k = top_k, a.n_threads = threads;
                    ran = ran && common::run_cpu_expert(a, "test").ok();
                    same = same && std::memcmp(got.data(), want.data(), n * sizeof(float)) == 0;
                }
            check(ran, (name + form + " runs").c_str());
            check(same, (name + form + " has the oracle's bits for any rows and threads").c_str());
        }
    }
}

// An engine call gives the oracle's bits for every slot, at a real layer's geometry, with one thread and with all.
void test_engine_has_the_oracle_bits() {
    const int n_embd = 2560, n_ff = 640, n_expert = 4, top_k = 3, rows = 2;
    const std::pair<QuantFormat, QuantFormat> fmts[] = {{QuantFormat::IQ2_XXS, QuantFormat::Q2_0},
                                                        {QuantFormat::IQ2_XS, QuantFormat::IQ4_NL},
                                                        {QuantFormat::IQ2_S, QuantFormat::Q2_0},
                                                        {QuantFormat::IQ3_XXS, QuantFormat::IQ4_NL},
                                                        {QuantFormat::IQ3_S, QuantFormat::Q2_0}};
    const int32_t ids[rows * top_k] = {3, 0, 2, 1, 3, -1};
    std::vector<float> x(static_cast<size_t>(rows * n_embd));
    for (float& f : x) f = (static_cast<float>(rng32() % 20001) - 10000.0f) / 9000.0f;
    for (const auto& [gu_fmt, down_fmt] : fmts) {
        const std::vector<uint8_t> gu = make_weights(gu_fmt, n_expert * 2 * n_ff, n_embd);
        const std::vector<uint8_t> down = make_weights(down_fmt, n_expert * n_embd, n_ff);
        const int64_t gb = common::cpu_detail::format_row_bytes(gu_fmt, n_embd);
        const int64_t db = common::cpu_detail::format_row_bytes(down_fmt, n_ff);
        CpuExpertPlan p;
        p.n_embd = n_embd;
        p.n_ff = n_ff;
        p.n_expert = n_expert;
        p.gate_up_fmt = gu_fmt;
        p.down_fmt = down_fmt;
        p.gate_up_weights = gu.data();
        p.down_weights = down.data();
        for (const bool capped : {false, true}) {
            if (capped) p.gate_softcap = 4.0f, p.up_softcap = 25.0f;
            std::vector<float> want(static_cast<size_t>(rows * top_k * n_embd), 7.0f), ff(static_cast<size_t>(n_ff));
            for (int s = 0; s < rows * top_k; ++s) {
                if (ids[s] < 0) continue;
                const uint8_t* g = gu.data() + ids[s] * 2 * n_ff * gb;
                const float* xr = x.data() + s / top_k * n_embd;
                for (int f = 0; f < n_ff; ++f) {
                    const float gate = common::cpu_detail::dot_row(gu_fmt, g + f * gb, n_embd, xr);
                    const float up = common::cpu_detail::dot_row(gu_fmt, g + (n_ff + f) * gb, n_embd, xr);
                    ff[static_cast<size_t>(f)] = capped ? expert_math::swiglu_softcapped(gate, up, p.gate_softcap, p.up_softcap)
                                                        : expert_math::silu(gate) * up;
                }
                for (int d = 0; d < n_embd; ++d)
                    want[static_cast<size_t>(s * n_embd + d)] =
                        common::cpu_detail::dot_row(down_fmt, down.data() + (ids[s] * n_embd + d) * db, n_ff, ff.data());
            }
            for (const int threads : {1, 0}) {
                std::vector<float> got(want.size(), 7.0f);
                CpuExpertArgs a;
                a.plan = &p;
                a.x = x.data();
                a.slot_out = got.data();
                a.rows = rows;
                a.ids = ids;
                a.top_k = top_k;
                a.n_threads = threads;
                check(common::run_cpu_expert(a, "test").ok(), "engine run ok");
                check(std::memcmp(got.data(), want.data(), want.size() * sizeof(float)) == 0,
                      (std::string(quant_format_name(gu_fmt)) + " engine output has the oracle's bits").c_str());
            }
        }
    }
}

// A down matrix by column gives the bits of the same one by row, with both kernels, wherever the zeros are; so do experts
// named by their addresses.
void test_down_by_column(QuantFormat fmt) {
    const int head = common::cpu_detail::by_column_scale_bytes(fmt), bytes = 16 + head;
    const int n_embd = 160, n_ff = 416, n_expert = 3, top_k = 2, rows = 3;
    std::vector<uint8_t> up = make_weights(fmt, n_expert * n_ff, n_embd);
    std::vector<uint8_t> down = make_weights(fmt, n_expert * n_embd, n_ff);
    for (int b = 0; b < 8 && head == 1; ++b) down[static_cast<size_t>(b) * 17] = static_cast<uint8_t>(b & 1);   // the two smallest scales
    const size_t ub = up.size() / n_expert, db = down.size() / n_expert;
    const expert_math::ByColumn at{n_embd, n_ff, head};
    std::vector<uint8_t> turned(down.size()), whole(n_expert * (ub + db));
    std::vector<const uint8_t*> blobs;
    for (int e = 0; e < n_expert; ++e) {
        const uint8_t* from = down.data() + e * db;
        uint8_t* to = turned.data() + e * db;
        for (int r = 0; r < n_embd; ++r)
            for (int c = 0; c < n_ff; ++c) {
                const uint8_t* blk = from + (r * (n_ff / 32) + c / 32) * bytes;
                const int code = blk[head + c % 16] >> (c % 32 < 16 ? 0 : 4) & 15;
                std::memcpy(to + at.scale(r, c), blk, static_cast<size_t>(head));
                to[at.code(r, c)] = static_cast<uint8_t>(to[at.code(r, c)] | code << at.shift(r));
            }
        blobs.push_back(whole.data() + e * (ub + db));
        std::memcpy(whole.data() + e * (ub + db), up.data() + e * ub, ub);
        std::memcpy(whole.data() + e * (ub + db) + ub, to, db);
    }
    std::vector<float> x(static_cast<size_t>(rows * n_embd));
    for (float& f : x) f = (static_cast<float>(rng32() % 20001) - 10000.0f) / 9000.0f;
    const int32_t ids[rows * top_k] = {2, 0, 1, -1, 0, 2};
    CpuExpertPlan p;
    p.n_embd = n_embd, p.n_ff = n_ff, p.n_expert = n_expert, p.gated = false;
    p.gate_up_fmt = p.down_fmt = fmt;
    p.flags = static_cast<uint32_t>(ActivationKind::ReLU2);
    p.relu2_cap = 16.0f;
    std::vector<float> want(static_cast<size_t>(rows * top_k * n_embd), 7.0f);
    const auto same = [&](const char* what) {
        for (const int threads : {1, 0}) {
            std::vector<float> got(want.size(), 7.0f);
            CpuExpertArgs a;
            a.plan = &p, a.x = x.data(), a.slot_out = got.data(), a.rows = rows, a.ids = ids, a.top_k = top_k, a.n_threads = threads;
            check(common::run_cpu_expert(a, "test").ok(), "down by column run ok");
            if (want[0] == 7.0f) want = got;
            check(std::memcmp(got.data(), want.data(), want.size() * sizeof(float)) == 0, what);
        }
    };
    p.up_weights = up.data();
    p.down_weights = down.data();
    same("down by row with any thread count");
    p.down_weights = turned.data();
    p.down_by_column = true;
    same("down by column has the bits of down by row");
    p.up_weights = p.down_weights = nullptr;
    p.blobs = blobs.data();
    same("ungated experts named by address");

    std::vector<float> h(static_cast<size_t>(n_ff));
    for (float& f : h) f = rng32() % 4 == 0 ? static_cast<float>(rng32() % 1000) / 100.0f : 0.0f;
    const float* act = h.data();
    std::vector<float> got(static_cast<size_t>(n_embd));
    float* out = got.data() + 32;
    for (int r = 32; r < n_embd; ++r) {
        const float by_row = common::cpu_detail::dot_row(fmt, down.data() + r * (n_ff / 32) * bytes, n_ff, act);
        got[static_cast<size_t>(r)] = common::cpu_detail::dot_by_column(fmt, turned.data(), at, r, act);
        check(std::memcmp(&by_row, &got[static_cast<size_t>(r)], sizeof by_row) == 0, "scalar by column has the bits of by row");
    }
#if defined(__GNUC__) && (defined(__x86_64__))
    if (basalt::platform::cpu_has_avx2()) {
        const std::vector<float> scalar = got;
        check(common::cpu_expert_rows_by_column_avx2(fmt, turned.data(), n_embd, n_ff, &act, 1, &out, 32, n_embd - 32), "by column runs");
        check(std::memcmp(got.data(), scalar.data(), got.size() * sizeof(float)) == 0, "the AVX2 kernel has the scalar's bits");
    }
#endif
    p.down_fmt = QuantFormat::IQ4_NL;
    CpuExpertArgs a;
    a.plan = &p, a.x = x.data(), a.slot_out = want.data(), a.rows = rows, a.ids = ids, a.top_k = top_k;
    check(common::run_cpu_expert(a, "test").status == Status::Refused, "only MXFP4 and Q4_0 lie by column");
}

// slot_out holds each slot's own output: their weighted sum is `out`, and a skipped slot is left alone.
void test_slot_outputs() {
    const int n_embd = 256, n_ff = 256, rows = 3, top_k = 2;
    const std::vector<uint8_t> gu = make_weights(QuantFormat::IQ4_XS, 4 * 2 * n_ff, n_embd);
    const std::vector<uint8_t> down = make_weights(QuantFormat::Q4_K, 4 * n_embd, n_ff);
    CpuExpertPlan p;
    p.n_embd = n_embd;
    p.n_ff = n_ff;
    p.n_expert = 4;
    p.gate_up_fmt = QuantFormat::IQ4_XS;
    p.down_fmt = QuantFormat::Q4_K;
    p.gate_up_weights = gu.data();
    p.down_weights = down.data();
    p.gated = true;
    std::vector<float> x(rows * n_embd), out(rows * n_embd), slots(rows * top_k * n_embd, 7.0f);
    for (float& f : x) f = (static_cast<float>(rng32() % 2001) - 1000.0f) / 5000.0f;
    const int32_t ids[] = {2, 0, 1, -1, 3, 2};
    const float w[] = {0.75f, 0.25f, 0.5f, 0.5f, 0.6f, 0.4f};
    CpuExpertArgs a;
    a.plan = &p;
    a.x = x.data();
    a.out = out.data();
    a.rows = rows;
    a.ids = ids;
    a.weights = w;
    a.top_k = top_k;
    a.n_threads = 4;
    check(common::run_cpu_expert(a, "test").ok(), "summed run ok");
    a.out = nullptr;
    a.slot_out = slots.data();
    check(common::run_cpu_expert(a, "test").ok(), "slot run ok");
    bool sum_ok = true, kept = true;
    for (int r = 0; r < rows; ++r)
        for (int d = 0; d < n_embd; ++d) {
            float s = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                const float v = slots[static_cast<size_t>((r * top_k + k) * n_embd + d)];
                if (ids[r * top_k + k] < 0) kept = kept && v == 7.0f;
                else s += w[r * top_k + k] * v;
            }
            sum_ok = sum_ok && s == out[static_cast<size_t>(r * n_embd + d)];
        }
    check(sum_ok, "weighted slot outputs add up to out");
    check(kept, "a skipped slot is not written");

    // what the caller does beside the workers runs once, also where no slot is left to compute, and changes no output
    const int32_t none[] = {-1, -1, -1, -1, -1, -1};
    for (const int threads : {1, 4})
        for (const int32_t* const which : {ids, none}) {
            int runs = 0;
            const std::function<void()> beside = [&runs] { ++runs; };
            std::vector<float> got(slots.size(), 7.0f);
            CpuExpertArgs b = a;
            b.n_threads = threads;
            b.ids = which;
            b.slot_out = got.data();
            b.beside = &beside;
            check(common::run_cpu_expert(b, "test").ok() && runs == 1, "the caller's part runs once");
            check(got == (which == ids ? slots : std::vector<float>(slots.size(), 7.0f)), "the caller's part changes no output");
            const std::function<void()> throws = [] { throw 1; };
            bool caught = false;
            b.beside = &throws;
            try {
                (void) common::run_cpu_expert(b, "test");
            } catch (int) {
                caught = true;
            }
            b.beside = nullptr;
            check(caught && common::run_cpu_expert(b, "test").ok(), "what the caller's part throws arrives, and the workers go on");
        }

    // the same experts, each wherever it lies
    const size_t gu_bytes = gu.size() / 4, down_bytes = down.size() / 4;
    std::vector<std::vector<uint8_t>> apart(4);
    const uint8_t* blobs[4] = {};
    for (size_t e = 4; e-- > 0;) {
        apart[e].assign(gu.begin() + static_cast<std::ptrdiff_t>(e * gu_bytes), gu.begin() + static_cast<std::ptrdiff_t>((e + 1) * gu_bytes));
        apart[e].insert(apart[e].end(), down.begin() + static_cast<std::ptrdiff_t>(e * down_bytes), down.begin() + static_cast<std::ptrdiff_t>((e + 1) * down_bytes));
        blobs[e] = apart[e].data();
    }
    p.gate_up_weights = p.down_weights = nullptr;
    p.blobs = blobs;
    std::vector<float> scattered(slots.size(), 7.0f);
    a.slot_out = scattered.data();
    check(common::run_cpu_expert(a, "test").ok(), "run by address ok");
    check(scattered == slots, "experts by address have the bits of experts in a row");
    p.gated = false;
    check(!common::run_cpu_expert(a, "test").ok(), "an ungated plan by address is refused");
}

}  // namespace

int main() {
    test_avx2_rows_have_the_oracle_bits();
    test_engine_has_the_oracle_bits();
    test_down_by_column(QuantFormat::MXFP4);
    test_down_by_column(QuantFormat::Q4_0);
    test_slot_outputs();
    test_q4_0_ungated_relu2();
    test_gated_formats();
    test_scalar_and_activations();
    test_refusals_and_layout_rules();
    test_q4_0_64_block_and_multi_row();
    test_qfn_lowbit_expert_formats();
    test_mxfp4_rows();
    test_gated_activations();
    test_engine_activations();
    if (failures == 0) {
        std::printf("PASS backend_cpu_expert_test\n");
        return 0;
    }
    std::printf("FAIL backend_cpu_expert_test: %d failure(s)\n", failures);
    return 1;
}
