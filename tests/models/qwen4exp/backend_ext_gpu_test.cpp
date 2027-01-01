// tests/models/qwen4exp/backend_ext_gpu_test.cpp - the Phase 1 CUDA extension ops against their host scalar reference.
//
// Random inputs on the real A3B widths (short vectors where the host reference would be slow).  Each op also runs its rows one at a
// time: a row's output must be bitwise the same alone and inside a batch.  Exit 77 without a CUDA device.
#include "basalt/backend/cuda/probe.hpp"
#include "basalt/backend/device.hpp"
#include "basalt/core/device.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/backend_ext.hpp"
#include "basalt/models/qwen4exp/backend_ext_host.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "backend/common/cpu_expert_run.hpp"
#include "basalt/backend/stages/cpu.hpp"
#include "models/qwen4exp/backend_ext_hc_chunk.hpp"
#include "models/qwen4exp/backend_ext_internal.hpp"
#include "models/qwen4exp/backend_ext_math.cuh"
#include "models/qwen4exp/backend_ext_prompt.hpp"
#include "models/qwen4exp/host_routing.hpp"
#include "oldgpu/one_on_card.hpp"
#include "oldgpu/row_experts.hpp"
#include "../../oldgpu/random_blocks.hpp"
#include "reference_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <memory>
#include <random>
#include <numeric>
#include <string>
#include <vector>

using namespace basalt;
namespace ext = basalt::models::qwen4exp::backend_ext;
namespace host = basalt::models::qwen4exp::backend_ext::host;
namespace math = basalt::models::qwen4exp::backend_ext::math;
using backend::QuantFormat;

namespace {

int fails = 0, checks = 0;
std::mt19937 rng;
/// The random inputs that follow are the case's own, drawn from its name: a case added before it does not change them.
void inputs_of(const std::string& name) {
    std::seed_seq seed(name.begin(), name.end());
    rng.seed(seed);
}

void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        std::printf("FAIL: %s\n", what.c_str());
        ++fails;
    }
}

void cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

std::vector<void*> dev_allocs;
template <typename T>
T* dev(const std::vector<T>& v) {
    void* p = nullptr;
    cu(cudaMalloc(&p, std::max<size_t>(v.size() * sizeof(T), 256)), "cudaMalloc");
    cu(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    dev_allocs.push_back(p);
    return static_cast<T*>(p);
}
template <typename T>
T* dev_zero(size_t n) { return dev(std::vector<T>(n)); }
std::vector<float> fetch(const float* p, size_t n) {
    std::vector<float> v(n);
    cu(cudaMemcpy(v.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost), "readback");
    return v;
}
void put(float* p, const std::vector<float>& v) {
    cu(cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice), "write");
}
void free_all() {
    for (void* p : dev_allocs) cudaFree(p);
    dev_allocs.clear();
}

std::vector<float> randn(size_t n, float sd = 1.0f) {
    std::normal_distribution<float> d(0.0f, sd);
    std::vector<float> v(n);
    for (float& f : v) f = d(rng);
    return v;
}

struct Mat {
    host::Matrix h;
    backend::WeightPlan d;
    std::vector<uint8_t> raw;
};

/// Random packed rows with small finite scales, or real values for the element formats.
std::unique_ptr<Mat> mat(QuantFormat fmt, int64_t rows, int64_t cols, float sd = 0.03f) {
    auto m = std::make_unique<Mat>();
    const int64_t rb = math::row_bytes(fmt, cols);
    m->raw.resize(static_cast<size_t>(rows * rb));
    const int64_t elems = math::block_elems(fmt), bytes = math::block_bytes(fmt);
    if (elems == 1) {
        const std::vector<float> v = randn(static_cast<size_t>(rows * cols), sd);
        for (size_t i = 0; i < v.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &v[i], 4);
            const uint16_t h = fmt == QuantFormat::F16 ? kernels::f16_from_f32(v[i]) : static_cast<uint16_t>(u >> 16);
            if (fmt == QuantFormat::F32) std::memcpy(m->raw.data() + i * 4, &u, 4);
            else std::memcpy(m->raw.data() + i * 2, &h, 2);
        }
    } else {
        for (uint8_t& b : m->raw) b = static_cast<uint8_t>(rng());
        const uint16_t d = kernels::f16_from_f32(0.0007f), mn = kernels::f16_from_f32(0.0005f);
        for (int64_t b = 0; b < rows * cols / elems; ++b) {
            uint8_t* blk = m->raw.data() + b * bytes;
            std::memcpy(fmt == QuantFormat::Q6_K ? blk + 208 : fmt == QuantFormat::Q3_K ? blk + 108 : blk, &d, 2);
            if (fmt == QuantFormat::Q4_K || fmt == QuantFormat::Q5_K || fmt == QuantFormat::Q4_1 || fmt == QuantFormat::Q5_1) std::memcpy(blk + 2, &mn, 2);
        }
    }
    m->h = host::Matrix{fmt, m->raw.data(), rows, cols, 0};
    m->d.data = dev(m->raw);
    m->d.source_fmt = m->d.device_fmt = fmt;
    m->d.rows = rows;
    m->d.cols = cols;
    m->d.row_bytes = rb;
    return m;
}

/// The largest error against the rms of `want`, or of `scale` where the error comes from there.
void compare(const std::string& what, const std::vector<float>& got, const std::vector<float>& want, double tol,
             const std::vector<float>* scale = nullptr) {
    double mx = 0.0, ss = 0.0, worst = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double s = scale != nullptr ? (*scale)[i] : want[i];
        ss += s * s;
        const double e = std::fabs(static_cast<double>(got[i]) - want[i]);
        worst = std::isfinite(got[i]) ? std::max(worst, e) : INFINITY;
        mx = std::max(mx, std::fabs(static_cast<double>(want[i])));
    }
    const double rms = std::sqrt(ss / static_cast<double>(want.size()));
    const double rel = worst / std::max(rms, 1e-30);
    std::printf("  %-34s max_abs %.3e  max_abs/rms %.3e  (rms %.3e)\n", what.c_str(), worst, rel, rms);
    check(rel <= tol && mx > 0.0, what + " matches the host reference");
}

/// Every value within its own bound; prints the largest share of a bound that an error takes.
void within(const std::string& what, const std::vector<float>& got, const std::vector<float>& want, const std::vector<float>& bound) {
    double most = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double e = std::fabs(static_cast<double>(got[i]) - want[i]) / bound[i];
        most = std::isfinite(e) ? std::max(most, e) : INFINITY;
    }
    std::printf("  %-34s largest error %.3f of its bound\n", what.c_str(), most);
    check(most <= 1.0, what + " is within the bound of its rounding");
}

/// The error's root mean square over the reference's.
double rms_error(const std::string& what, const std::vector<float>& got, const std::vector<float>& want, double most) {
    double ss = 0.0, ee = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double e = static_cast<double>(got[i]) - want[i];
        ss += static_cast<double>(want[i]) * want[i];
        ee += e * e;
    }
    const double rel = std::sqrt(ee / std::max(ss, 1e-300));
    std::printf("  %-34s rms error/rms %.3e\n", what.c_str(), rel);
    check(rel <= most, what + " is within the activations' rounding");
    return rel;
}

void bits(const std::string& what, const std::vector<float>& got, const std::vector<float>& want) {
    bool finite = true;
    for (const float v : want) finite = finite && std::isfinite(v);
    check(finite && got.size() == want.size() && std::memcmp(got.data(), want.data(), want.size() * 4) == 0,
          what + " has the reference's bits");
}

void same(const std::string& what, const std::vector<float>& a, const std::vector<float>& b) {
    check(a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0,
          what + " is bitwise independent of the batch");
}

const ext::Ops* ops = nullptr;
backend::Device* device = nullptr;
cudaStream_t stream = nullptr;
backend::Stream bstream() { return backend::Stream::from_native(reinterpret_cast<void*>(stream)); }
void run(const backend::Result& r, const char* what) {
    if (!r.ok()) std::printf("  %s: %s\n", what, r.message.c_str());
    check(r.ok(), std::string(what) + " runs");
    cu(cudaStreamSynchronize(stream), what);
}

void test_linear() {
    const QuantFormat fmts[] = {QuantFormat::F32,     QuantFormat::F16,    QuantFormat::BF16,    QuantFormat::Q8_0,
                                QuantFormat::Q4_K,    QuantFormat::Q5_K,   QuantFormat::Q6_K,    QuantFormat::IQ2_XXS,
                                QuantFormat::IQ2_XS,  QuantFormat::IQ2_S,  QuantFormat::IQ3_XXS, QuantFormat::IQ3_S,
                                QuantFormat::IQ4_NL,  QuantFormat::IQ4_XS, QuantFormat::Q2_0,    QuantFormat::Q3_K,
                                QuantFormat::Q4_0,    QuantFormat::Q4_1,   QuantFormat::Q5_0,    QuantFormat::Q5_1};
    const int cols = 2048;
    std::vector<std::array<int, 3>> cases;   // format, rows, outputs
    for (const QuantFormat f : fmts) cases.push_back({static_cast<int>(f), 27, 133});   // a batch of every size: 16 + 8 + a part of 8
    for (int rows = 2; rows < 8; ++rows) cases.push_back({static_cast<int>(QuantFormat::BF16), rows, 133});
    cases.push_back({static_cast<int>(QuantFormat::BF16), 519, 96});                    // whole tiles of 32 by 32, and 7 rows more
    for (const auto& [format, rows, outs] : cases) {
        const QuantFormat f = static_cast<QuantFormat>(format);
        inputs_of(std::string("linear ") + backend::quant_format_name(f) + " " + std::to_string(rows) + " " + std::to_string(outs));
        const auto w = mat(f, outs, cols);
        const std::vector<float> x = randn(static_cast<size_t>(rows * cols));
        std::vector<float> want(static_cast<size_t>(rows * outs));
        check(host::linear(w->h, x.data(), want.data(), rows).ok(), "host linear");
        float* dx = dev(x);
        float* dy = dev_zero<float>(want.size());
        ext::LinearPlan p;
        p.weight = w->d;
        p.in_cols = cols;
        p.out_rows = outs;
        ext::LinearArgs a;
        a.x = dx;
        a.out = dy;
        a.rows = rows;
        a.stream = bstream();
        run(ops->linear(*device, p, a), "linear");
        const std::vector<float> got = fetch(dy, want.size());
        compare(std::string("linear ") + backend::quant_format_name(f), got, want, 2e-5);
        for (int r = 0; r < rows; ++r) {
            a.x = dx + r * cols;
            a.out = dy + r * outs;
            a.rows = 1;
            run(ops->linear(*device, p, a), "linear row");
        }
        same(std::string("linear ") + backend::quant_format_name(f), fetch(dy, want.size()), got);
        // rows whose sums tell another order of additions: huge terms that cancel, sizes 2^80 apart, zeros of both signs
        std::vector<float> hard = x;
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c) {
                float& v = hard[static_cast<size_t>(r * cols + c)];
                if (r % 4 == 0) v = c % 7 == 0 ? (c % 2 == 0 ? 1e12f : -1e12f) : v;
                else if (r % 4 == 1) v = std::ldexp(v, static_cast<int>(rng() % 81) - 40);
                else if (r % 4 == 2) v = c % 3 == 0 ? v : (c % 2 == 0 ? -0.0f : 0.0f);
                else v = -0.0f;
            }
        const float* first = dev(hard);
        a.x = first;
        a.out = dy;
        a.rows = rows;
        run(ops->linear(*device, p, a), "linear hard rows");
        const std::vector<float> together = fetch(dy, want.size());
        for (int r = 0; r < rows; ++r) {
            a.x = first + r * cols;
            a.out = dy + r * outs;
            a.rows = 1;
            run(ops->linear(*device, p, a), "linear hard row");
        }
        same(std::string("linear hard rows ") + backend::quant_format_name(f), fetch(dy, want.size()), together);
        free_all();
    }
    // Element rows whose width is not a multiple of the warp.
    const auto w = mat(QuantFormat::BF16, 5, 45);
    const std::vector<float> x = randn(45 * 25);
    std::vector<float> want(25 * 5);
    host::linear(w->h, x.data(), want.data(), 25);
    ext::LinearPlan p;
    p.weight = w->d;
    p.in_cols = 45;
    p.out_rows = 5;
    ext::LinearArgs a;
    a.x = dev(x);
    float* dy = dev_zero<float>(want.size());
    a.out = dy;
    a.rows = 25;
    a.stream = bstream();
    run(ops->linear(*device, p, a), "linear odd width");
    compare("linear BF16 width 45", fetch(dy, want.size()), want, 2e-5);
    free_all();
}

void test_hc() {
    inputs_of("hc");
    const int rows = 9, hc = 4, N = 512, LR = 64, D = hc * N;
    const auto norm = mat(QuantFormat::F32, hc, N, 1.0f), down = mat(QuantFormat::BF16, LR, D),
               up = mat(QuantFormat::BF16, D, LR), inj = mat(QuantFormat::BF16, hc, D);
    const std::vector<float> R = randn(static_cast<size_t>(rows * D));
    std::vector<float> hR = R, mixed(rows * N), lo(rows * LR), rs(rows * hc), io(rows * hc);
    host::HcWeights hw{norm->h, down->h, up->h, inj->h, hc, N, LR, 1e-6f};
    host::HcReadArgs ha;
    ha.R = hR.data();
    ha.mixed = mixed.data();
    ha.lo = lo.data();
    ha.rs = rs.data();
    ha.inject_out = io.data();
    ha.rows = rows;
    check(host::hc_read(hw, ha).ok(), "host hc_read");
    ext::HcPlan p;
    p.norm = norm->d;
    p.down = down->d;
    p.up = up->d;
    p.inject = inj->d;
    p.hc = hc;
    p.n_embd = N;
    p.hc_lr = LR;
    p.eps = 1e-6f;
    const uint64_t sb = ext::hc_scratch_bytes(rows, hc, N);
    float *dR = dev(R), *dm = dev_zero<float>(mixed.size()), *dl = dev_zero<float>(lo.size()),
          *dr = dev_zero<float>(rs.size()), *di = dev_zero<float>(io.size());
    uint8_t* scr = dev_zero<uint8_t>(sb);
    const auto call = [&](int r0, int n) {
        ext::HcReadArgs a;
        a.R = dR + r0 * D;
        a.mixed = dm + r0 * N;
        a.lo = dl + r0 * LR;
        a.rs = dr + r0 * hc;
        a.inject_out = di + r0 * hc;
        a.rows = n;
        a.scratch = {scr, sb};
        a.stream = bstream();
        run(ops->hc_read(*device, p, a), "hc_read");
    };
    call(0, rows);
    const auto gm = fetch(dm, mixed.size()), gi = fetch(di, io.size());
    compare("hc_read mixed", gm, mixed, 5e-5);
    compare("hc_read inject", gi, io, 5e-5);
    compare("hc_read lo", fetch(dl, lo.size()), lo, 5e-5);
    for (int r = 0; r < rows; ++r) call(r, 1);
    same("hc_read mixed", fetch(dm, mixed.size()), gm);
    same("hc_read inject", fetch(di, io.size()), gi);
    // a read that takes the write before it along, against the write and then the read
    const float *bo = dev(randn(static_cast<size_t>(rows * N))), *pending = dev(randn(static_cast<size_t>(rows * hc)));
    std::vector<float> want[3];
    for (const bool fold : {false, true}) {
        put(dR, R);
        ext::HcReadArgs a;
        a.R = dR, a.mixed = dm, a.lo = dl, a.rs = dr, a.inject_out = di, a.rows = rows;
        a.scratch = {scr, sb}, a.stream = bstream();
        if (fold) {
            a.apply = true, a.bo_prev = bo, a.inj_prev = pending;
        } else {
            ext::HcWriteArgs wa;
            wa.R = dR, wa.bo = bo, wa.inj = pending, wa.rows = rows, wa.hc = hc, wa.n_embd = N, wa.stream = bstream();
            run(ops->hc_write(*device, wa), "hc_write");
        }
        run(ops->hc_read(*device, p, a), "hc_read after a write");
        const std::vector<float> got[3] = {fetch(dR, R.size()), fetch(dm, mixed.size()), fetch(di, io.size())};
        for (int i = 0; i < 3; ++i) {
            if (!fold) want[i] = got[i];
            else check(got[i] == want[i], "hc_read with the write folded in keeps the bits");
        }
    }
    free_all();
}

/// The BF16 rounding of `m`, as a matrix.
std::unique_ptr<Mat> rounded(const Mat& m) {
    auto r = mat(QuantFormat::BF16, m.h.rows, m.h.cols);
    const int64_t rb = math::row_bytes(m.h.fmt, m.h.cols);
    for (int64_t i = 0; i < m.h.rows * m.h.cols; ++i) {
        const float v = math::round_bf16(math::load_elem(m.raw.data() + i / m.h.cols * rb, m.h.fmt, i % m.h.cols));
        std::memcpy(r->raw.data() + 2 * i, reinterpret_cast<const char*>(&v) + 2, 2);
    }
    r->d.data = dev(r->raw);
    return r;
}

/// A read from as_bf16 matrices has the bits of the read from their rounded copies, batched and one row at a time.
void test_hc_as_bf16() {
    inputs_of("hc as bf16");
    const int rows = 27, hc = 4, N = 2048, LR = 256, D = hc * N;
    const auto norm = mat(QuantFormat::F32, hc, N, 1.0f), down = mat(QuantFormat::Q8_0, LR, D), up = mat(QuantFormat::Q6_K, D, LR),
               inj = mat(QuantFormat::Q8_0, hc, D), down16 = rounded(*down), up16 = rounded(*up), inj16 = rounded(*inj);
    float* R = dev(randn(static_cast<size_t>(rows * D)));
    const uint64_t sb = ext::hc_scratch_bytes(rows, hc, N);
    uint8_t* scr = dev_zero<uint8_t>(sb);
    std::vector<float> want[3];
    for (const bool as : {false, true}) {
        ext::HcPlan p;
        p.norm = norm->d, p.down = (as ? down : down16)->d, p.up = (as ? up : up16)->d, p.inject = (as ? inj : inj16)->d;
        p.hc = hc, p.n_embd = N, p.hc_lr = LR, p.eps = 1e-6f, p.as_bf16 = as;
        ext::HcReadArgs a;
        a.R = R, a.mixed = dev_zero<float>(rows * N), a.lo = dev_zero<float>(rows * LR), a.rs = dev_zero<float>(rows * hc);
        a.inject_out = dev_zero<float>(rows * hc), a.rows = rows, a.scratch = {scr, sb}, a.stream = bstream();
        run(ops->hc_read(*device, p, a), "hc_read");
        const std::vector<float> got[3] = {fetch(a.mixed, rows * N), fetch(a.lo, rows * LR), fetch(a.inject_out, rows * hc)};
        for (int i = 0; i < 3; ++i) {
            if (as) same("hc_read as bf16", got[i], want[i]);
            else want[i] = got[i];
        }
    }
    const float *x = dev(randn(D)), *lo = dev(randn(LR)), *xn = dev(randn(D));
    const auto products = [&](bool as) {
        const auto one = [&](const Mat& m, const float* in, int n, ext::RowPost post) {
            ext::RowProduct p;
            p.data = m.d.data, p.fmt = m.h.fmt, p.row_bytes = m.d.row_bytes, p.rows = static_cast<int>(m.h.rows);
            p.cols = static_cast<int>(m.h.cols), p.x = in, p.out = dev_zero<float>(static_cast<size_t>(n)), p.post = post;
            p.scale = 0.25f, p.aux = xn, p.as_bf16 = as;
            return p;
        };
        const ext::RowProduct ps[3] = {one(as ? *down : *down16, x, LR, ext::RowPost::ScaledSilu),
                                       one(as ? *inj : *inj16, x, hc, ext::RowPost::Plain),
                                       one(as ? *up : *up16, lo, N, ext::RowPost::HcMix)};
        run(ops->row_products(*device, {ps, 3, bstream()}), "row_products");
        std::vector<float> all = fetch(ps[0].out, LR);
        for (const auto& more : {fetch(ps[1].out, hc), fetch(ps[2].out, N)}) all.insert(all.end(), more.begin(), more.end());
        return all;
    };
    same("row products as bf16", products(true), products(false));
    free_all();
}

void test_gdn() {
    inputs_of("gdn");
    const int rows = 10, N = 512, S = 128, HK = 4, HV = 8, V = HV * S, C = (2 * HK + HV) * S, K = 4;
    const auto qkv = mat(QuantFormat::Q5_K, C, N), gate = mat(QuantFormat::Q8_0, V, N), out = mat(QuantFormat::Q4_K, N, V),
               al = mat(QuantFormat::BF16, HV, N), be = mat(QuantFormat::BF16, HV, N), conv = mat(QuantFormat::F32, C, K, 0.5f);
    const std::vector<float> x = randn(static_cast<size_t>(rows * N)), nw = randn(S), dt = randn(HV);
    std::vector<float> sa(HV);
    for (float& f : sa) f = -0.05f - 0.01f * static_cast<float>(rng() % 10);
    const std::vector<float> st0 = randn(static_cast<size_t>(S * HV * S + C * (K - 1)), 0.1f);
    std::vector<float> hst = st0, want(static_cast<size_t>(rows * N));
    host::GdnWeights hw;
    hw.qkv = qkv->h;
    hw.gate = gate->h;
    hw.out = out->h;
    hw.alpha = al->h;
    hw.beta = be->h;
    hw.conv = conv->h;
    hw.norm_w = nw.data();
    hw.dt_bias = dt.data();
    hw.ssm_a = sa.data();
    hw.n_embd = N;
    hw.conv_channels = C;
    hw.k_heads = HK;
    hw.v_heads = HV;
    hw.state_size = S;
    hw.conv_kernel = K;
    hw.eps = 1e-6f;
    check(host::gdn(hw, host::GdnArgs{x.data(), want.data(), hst.data(), rows}).ok(), "host gdn");
    ext::GdnPlan p;
    p.qkv = qkv->d;
    p.gate = gate->d;
    p.out = out->d;
    p.alpha = al->d;
    p.beta = be->d;
    p.conv = conv->d;
    p.norm_w = dev(nw);
    p.dt_bias = dev(dt);
    p.ssm_a = dev(sa);
    p.n_embd = N;
    p.conv_channels = C;
    p.k_heads = HK;
    p.v_heads = HV;
    p.state_size = S;
    p.conv_kernel = K;
    p.eps = 1e-6f;
    const uint64_t sb = ext::gdn_scratch_bytes(rows, C, HV, S);
    float *dx = dev(x), *dy = dev_zero<float>(want.size()), *dst = dev(st0);
    uint8_t* scr = dev_zero<uint8_t>(sb);
    const auto call = [&](int r0, int n) {
        ext::GdnArgs a;
        a.x = dx + r0 * N;
        a.out = dy + r0 * N;
        a.state = dst;
        a.rows = n;
        a.scratch = {scr, sb};
        a.stream = bstream();
        run((n > 1 ? ops->gdn_chunk : ops->gdn_step)(*device, p, a), "gdn");
    };
    call(0, rows);
    const auto gy = fetch(dy, want.size()), gs = fetch(dst, st0.size());
    compare("gdn out", gy, want, 2e-4);
    compare("gdn state", gs, hst, 2e-4);
    put(dst, st0);
    for (int r = 0; r < rows; ++r) call(r, 1);
    same("gdn out", fetch(dy, want.size()), gy);
    same("gdn state", fetch(dst, st0.size()), gs);
    free_all();
}

/// Against the host, a row alone and in pieces, and the gate against its plain loop.  `f`: the key and value matrices' format.
/// In the prompt arithmetic too the rows of a piece have the bits they have among more rows.
void test_ple(int N, QuantFormat f, bool prompt = false, bool coarse = false) {
    inputs_of(std::string("ple ") + backend::quant_format_name(f) + " " + std::to_string(N));
    ext::cuda::prompt_arithmetic(prompt);
    const int rows = 10, hc = 4, D = hc * N, K = 4, dil = 3, H = (K - 1) * dil;
    const auto key = mat(f, D, N), val = mat(f, N, N), conv = mat(QuantFormat::F32, D, K, 0.3f);
    const std::vector<float> nk = randn(D), nq = randn(D), nc = randn(D), emb = randn(static_cast<size_t>(rows * N)),
                             R = randn(static_cast<size_t>(rows * D)), h0 = randn(static_cast<size_t>(D * H), 0.1f);
    std::vector<float> hR = R, hh = h0;
    host::PleWeights hw{key->h, val->h, conv->h, nk.data(), nq.data(), nc.data(), hc, N, K, dil};
    check(host::ple_block(hw, host::PleArgs{emb.data(), hR.data(), hh.data(), rows}).ok(), "host ple");
    ext::PlePlan p;
    p.key = key->d;
    p.value = val->d;
    p.conv = conv->d;
    p.norm_key = dev(nk);
    p.norm_query = dev(nq);
    p.norm_conv = dev(nc);
    p.hc = hc;
    p.n_embd = N;
    p.conv_kernel = K;
    p.dilation = dil;
    p.history_rows = H;
    const uint64_t sb = ext::ple_scratch_bytes(rows, hc, N);
    float *de = dev(emb), *dR = dev(R), *dh = dev(h0);
    uint8_t* scr = dev_zero<uint8_t>(sb);
    const auto call = [&](int r0, int n) {
        ext::PleArgs a;
        a.emb = de + r0 * N;
        a.R = dR + r0 * D;
        a.hist_rows = dh;
        a.rows = n;
        a.scratch = {scr, sb};
        a.stream = bstream();
        run(ops->ple_block(*device, p, a), "ple_block");
    };
    const size_t RD = R.size(), RN = emb.size();
    float *gated = dev_zero<float>(RD), *value = dev_zero<float>(RN), *normalized = dev_zero<float>(RD);
    ext::LinearArgs la;
    la.x = de, la.rows = rows, la.stream = bstream(), la.out = gated;
    run(ops->linear(*device, {key->d, N, D}, la), "ple key");
    la.out = value;
    run(ops->linear(*device, {val->d, N, N}, la), "ple value");
    ext::ple_gate_reference({gated, value, p.norm_key, p.norm_query, p.norm_conv, dR, normalized, hc, N}, rows, stream);
    call(0, rows);
    const std::string width = " " + std::to_string(N);   // the op leaves both in its scratch
    bits("ple gated values" + width, fetch(reinterpret_cast<const float*>(scr), RD), fetch(gated, RD));
    bits("ple convolution input" + width, fetch(reinterpret_cast<const float*>(scr) + RD + RN, RD), fetch(normalized, RD));
    const auto gR = fetch(dR, R.size()), gh = fetch(dh, h0.size());
    if (coarse) {   // 8-bit codes: their worst value of 80,000 lies at the mean's five to tenfold, so the mean is what is bounded
        rms_error("ple R", gR, hR, 2e-2);
        rms_error("ple history", gh, hh, 2e-2);
    } else {
        const double bound = prompt ? 5e-3 : 1e-4;   // 16-bit codes, FP32
        compare("ple R", gR, hR, bound);
        compare("ple history", gh, hh, bound);
    }
    put(dR, R);
    put(dh, h0);
    for (int r = 0; r < rows; ++r) call(r, 1);
    same("ple R", fetch(dR, R.size()), gR);
    same("ple history", fetch(dh, h0.size()), gh);
    put(dR, R);
    put(dh, h0);
    for (const auto& [r0, n] : {std::pair{0, 7}, std::pair{7, 3}}) call(r0, n);   // fewer rows than the history holds
    same("ple R", fetch(dR, R.size()), gR);
    same("ple history", fetch(dh, h0.size()), gh);
    ext::cuda::prompt_arithmetic(false);
    free_all();
}

void test_shared() {
    const int rows = 9, N = 2048, F = 512;
    for (const bool column : {false, true}) {
        inputs_of(column ? "shared, column" : "shared");
        const auto g = mat(QuantFormat::Q5_K, F, N), u = mat(QuantFormat::Q5_K, F, N), d = mat(QuantFormat::Q6_K, N, F),
                   gv = mat(QuantFormat::BF16, column ? N : 1, column ? 1 : N);
        const std::vector<float> x = randn(static_cast<size_t>(rows * N));
        std::vector<float> want(x.size());
        host::SharedExpertWeights hw{g->h, u->h, d->h, gv->h, N, F};
        check(host::shared_expert_gated(hw, x.data(), want.data(), rows).ok(), "host shared");
        ext::SharedExpertGatedPlan p;
        p.gate = g->d;
        p.up = u->d;
        p.down = d->d;
        p.gate_vec = gv->d;
        p.n_embd = N;
        p.n_ff = F;
        const uint64_t sb = ext::shared_expert_scratch_bytes(rows, F);
        float *dx = dev(x), *dy = dev_zero<float>(want.size());
        uint8_t* scr = dev_zero<uint8_t>(sb);
        const auto call = [&](int r0, int n) {
            ext::SharedExpertGatedArgs a;
            a.x = dx + r0 * N;
            a.out = dy + r0 * N;
            a.rows = n;
            a.scratch = {scr, sb};
            a.stream = bstream();
            run(ops->shared_expert_gated(*device, p, a), "shared_expert_gated");
        };
        call(0, rows);
        const auto got = fetch(dy, want.size());
        compare(column ? "shared (gate_vec column)" : "shared (gate_vec row)", got, want, 5e-5);
        for (int r = 0; r < rows; ++r) call(r, 1);
        same("shared", fetch(dy, want.size()), got);
        // the gate left to the rows' first sum, which here has no outputs to add
        ext::SharedExpertGatedArgs later;
        later.x = dx, later.out = dy, later.gate = dev_zero<float>(static_cast<size_t>(rows)), later.rows = rows, later.scratch = {scr, sb}, later.stream = bstream();
        run(ops->shared_expert_gated(*device, p, later), "shared_expert_gated without its gate");
        std::vector<int32_t> every(static_cast<size_t>(rows));
        std::iota(every.begin(), every.end(), 0);
        run(ops->routed_add(*device, {dx, dev(every), dev(std::vector<int32_t>(static_cast<size_t>(rows) + 1, 0)), dev(every), dev(std::vector<float>(1, 0.0f)), dy, rows, N, later.gate, bstream()}), "routed_add with the gate");
        same("shared, its gate in the sum", fetch(dy, want.size()), got);
        free_all();
    }
}

/// Three sets of heads in one launch against rms_norm and the plain rotation: a set in place, a query beside its gate, a narrow set.
void test_norm_rope() {
    inputs_of("norm rope");
    const int n_rot = 64, max_pos = 4096;
    std::vector<float> c(static_cast<size_t>(max_pos) * n_rot / 2), s(c.size());
    for (size_t i = 0; i < c.size(); ++i) {
        const double angle = static_cast<double>(i / (n_rot / 2)) * std::pow(1e6, -2.0 * static_cast<double>(i % (n_rot / 2)) / n_rot);
        c[i] = static_cast<float>(std::cos(angle)), s[i] = static_cast<float>(std::sin(angle));
    }
    ext::NormRopeArgs a;
    a.cos_tab = dev(c), a.sin_tab = dev(s), a.n_rot = n_rot, a.eps = 1e-6f, a.stream = bstream();
    struct Shape { int count, cols, stride; bool in_place; };
    const Shape shapes[] = {{10, 256, 256, true}, {80, 256, 512, false}, {20, 128, 128, true}};
    std::vector<std::vector<float>> want;
    for (const Shape& h : shapes) {
        const size_t n = static_cast<size_t>(h.count) * h.cols;
        const std::vector<float> x = randn(static_cast<size_t>(h.count) * h.stride), gamma = randn(static_cast<size_t>(h.cols));
        std::vector<float> packed(n);
        std::vector<int32_t> pos(static_cast<size_t>(h.count));
        for (int i = 0; i < h.count; ++i) {
            pos[static_cast<size_t>(i)] = static_cast<int32_t>(rng() % max_pos);
            std::copy_n(x.begin() + static_cast<std::ptrdiff_t>(i) * h.stride, h.cols, packed.begin() + static_cast<std::ptrdiff_t>(i) * h.cols);
        }
        float *r = dev(packed), *in = dev(x);
        ext::NormRopeSet& set = a.sets[a.n_sets++];
        set = {in, h.stride, dev(gamma), dev(pos), h.in_place ? in : dev_zero<float>(n), h.count, h.cols};
        ext::RmsNormArgs na;
        na.x = r, na.gamma = set.gamma, na.out = r, na.rows = h.count, na.cols = h.cols, na.eps = a.eps, na.stream = bstream();
        run(ops->rms_norm(*device, na), "rms_norm");
        ext::rotate_reference(r, set.pos, a.cos_tab, a.sin_tab, h.count, h.cols, n_rot, stream);
        cu(cudaStreamSynchronize(stream), "rotate reference");
        want.push_back(fetch(r, n));
    }
    run(ops->norm_rope(*device, a), "norm_rope");
    for (int i = 0; i < a.n_sets; ++i)
        bits("norm_rope set " + std::to_string(i), fetch(a.sets[i].out, want[static_cast<size_t>(i)].size()), want[static_cast<size_t>(i)]);
    a.sets[0].cols = 512;
    check(!ops->norm_rope(*device, a).ok(), "norm_rope refuses a vector wider than a block");
    free_all();
}

/// The prompt attention at a chunk's own shape, timed alone: a piece of 2,048 rows at the end of 8,192 cells, each row with the
/// 512 blocks its scores choose.  `spread`: how far a row's scores are its own (0: every row of a tile chooses the same blocks).
void bench_prompt_qsa_chunk(ext::QsaKvMode mode, bool once, float spread) {
    const int64_t H = 16, KV = 2, D = 256, PS = 256, pages = 32, cap = 2051;
    const int rows = 2048, chosen = 512, cells = static_cast<int>(pages * PS), blocks = cells / 4;
    ext::cuda::prompt_arithmetic(true);
    const size_t n = static_cast<size_t>(pages * KV * PS * D);
    std::vector<int32_t> table(static_cast<size_t>(pages));
    for (int64_t i = 0; i < pages; ++i) table[static_cast<size_t>(i)] = static_cast<int32_t>((i * 5 + 3) % pages);
    std::vector<uint16_t> k16(n), v16(n), ks(n / 64, math::f32_to_fp16(0.03f)), vs(n / 64, math::f32_to_fp16(0.02f));
    std::vector<int8_t> k8(n), v8(n);
    {
        const std::vector<float> rk = randn(n), rv = randn(n);
        for (size_t i = 0; i < n; ++i) {
            k16[i] = math::f32_to_fp16(rk[i] * 0.25f), v16[i] = math::f32_to_fp16(rv[i]);
            k8[i] = static_cast<int8_t>(std::max(-127.0f, std::min(127.0f, rk[i] * 8.0f)));
            v8[i] = static_cast<int8_t>(std::max(-127.0f, std::min(127.0f, rv[i] * 32.0f)));
        }
    }
    const size_t nq = static_cast<size_t>(rows * H * D);
    std::vector<int32_t> ids(static_cast<size_t>(rows * cap), -1), steps(static_cast<size_t>(rows * ext::kQsaStepCount));
    const std::vector<float> shared = randn(static_cast<size_t>(blocks));
    std::vector<float> score(static_cast<size_t>(blocks));
    std::vector<int32_t> order(static_cast<size_t>(blocks));
    int64_t union_blocks = 0;
    std::vector<uint8_t> in_tile(static_cast<size_t>(blocks));
    for (int r = 0; r < rows; ++r) {
        const int pos = cells - rows + r, mine = pos / 4;   // whole blocks before the row's own
        int32_t* st = steps.data() + r * ext::kQsaStepCount;
        st[ext::kQsaStepPos] = pos, st[ext::kQsaStepNKv] = pos + 1, st[ext::kQsaStepNBid] = (pos + 1) / 4, st[ext::kQsaStepWidth] = chosen * 4;
        const std::vector<float> own = randn(static_cast<size_t>(mine));
        for (int b = 0; b < mine; ++b) score[static_cast<size_t>(b)] = shared[static_cast<size_t>(b)] + spread * own[static_cast<size_t>(b)], order[static_cast<size_t>(b)] = b;
        std::nth_element(order.begin(), order.begin() + chosen, order.begin() + mine, [&](int32_t x, int32_t y) { return score[static_cast<size_t>(x)] > score[static_cast<size_t>(y)]; });
        std::sort(order.begin(), order.begin() + chosen);
        if (r % 8 == 0) std::fill(in_tile.begin(), in_tile.end(), uint8_t{0});
        for (int j = 0; j < chosen; ++j) {
            const int b = order[static_cast<size_t>(j)];
            union_blocks += in_tile[static_cast<size_t>(b)] == 0, in_tile[static_cast<size_t>(b)] = 1;
            for (int c = 0; c < 4; ++c) ids[static_cast<size_t>(r) * cap + j * 4 + c] = b * 4 + c;
        }
    }
    ext::QsaAttnPlan plan;
    plan.shape.n_head = H, plan.shape.n_head_kv = KV, plan.shape.head_dim = D, plan.shape.page_size = PS;
    plan.kv_mode = mode, plan.one_rounding = once;
    ext::QsaAttnArgs d;
    d.pools = {mode, dev(k16), dev(v16), dev(k8), dev(v8), dev(ks), dev(vs), dev(table)};
    d.q = dev(randn(nq)), d.q_full = dev(randn(2 * nq)), d.ids = dev(ids), d.steps = dev(steps), d.cap = cap, d.rows = rows;
    d.new_k = dev(randn(static_cast<size_t>(rows * KV * D))), d.new_v = dev(randn(static_cast<size_t>(rows * KV * D)));
    d.attn = dev_zero<float>(nq), d.attn_gated = dev_zero<float>(nq);
    const uint64_t sb = ext::qsa_attn_scratch_bytes(rows, plan.shape, cap);
    d.scratch = {dev_zero<uint8_t>(sb), sb};
    d.stream = bstream();
    run(ops->qsa_prompt_attn(*device, plan, d), "qsa_prompt_attn");
    cu(cudaStreamSynchronize(stream), "bench");
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 10; ++i) ops->qsa_prompt_attn(*device, plan, d);
    cu(cudaStreamSynchronize(stream), "bench");
    const double micros = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 10;
    const std::vector<float> got = fetch(d.attn, nq);
    uint64_t hash = 1469598103934665603ull;
    for (const float v : got) {
        uint32_t u;
        std::memcpy(&u, &v, 4);
        hash = (hash ^ u) * 1099511628211ull;
    }
    std::printf("  bench prompt qsa chunk %s %s, 2048 rows at 8192 cells, %.0f blocks a tile of 8 rows: %.1f us, bits %016llx\n",
                mode == ext::QsaKvMode::F16 ? "F16" : "INT8", once ? "one rounding" : "two halves", static_cast<double>(union_blocks) / (rows / 8),
                micros, static_cast<unsigned long long>(hash));
    free_all();
}

/// Attention over selected cells: rows of very different widths, a masked page, both pool formats.
/// A row alone has the same bits, but not in the prompt arithmetic, which is close to it for any number of rows.
/// `exact`: queries a half holds, so that the prompt arithmetic rounds the softmax weights alone.
void test_qsa_attention(int64_t H, int64_t KV, int64_t D, int rows, bool prompt, bool fp32 = false, bool exact = false, bool once = true) {
    const int64_t PS = 256, pages = 9, cap = 2051;
    const int widths[] = {3, prompt ? 256 : 64, 257, prompt ? 1500 : 20, 2051};
    ext::cuda::prompt_arithmetic(prompt);
    for (const ext::QsaKvMode mode : {ext::QsaKvMode::F16, ext::QsaKvMode::INT8}) {
        const std::string kind = mode == ext::QsaKvMode::F16 ? "qsa F16" : "qsa INT8";
        const std::string name = kind + " " + std::to_string(H) + "/" + std::to_string(KV) + " x" + std::to_string(rows) + (fp32 ? " FP32" : "") + (exact ? " exact" : "") + (once ? "" : " two halves");
        inputs_of(name);
        const size_t n = static_cast<size_t>(pages * KV * PS * D);
        std::vector<int32_t> table(static_cast<size_t>(pages));
        for (int64_t i = 0; i < pages; ++i) table[static_cast<size_t>(i)] = static_cast<int32_t>((i * 4 + 1) % pages);
        table[2] = -1;
        std::vector<uint16_t> k16(n), v16(n), ks(n / 64), vs(n / 64);
        std::vector<int8_t> k8(n), v8(n);
        const std::vector<float> rk = randn(n), rv = randn(n);
        for (size_t i = 0; i < n; ++i) {
            k16[i] = math::f32_to_fp16(rk[i]);
            v16[i] = math::f32_to_fp16(rv[i]);
            k8[i] = static_cast<int8_t>(std::max(-127.0f, std::min(127.0f, rk[i] * 32.0f)));
            v8[i] = static_cast<int8_t>(std::max(-127.0f, std::min(127.0f, rv[i] * 32.0f)));
        }
        for (size_t i = 0; i < n / 64; ++i) {
            ks[i] = math::f32_to_fp16(0.03f + 0.0001f * static_cast<float>(i % 50));
            vs[i] = math::f32_to_fp16(0.02f + 0.0001f * static_cast<float>(i % 70));
        }
        const size_t nq = static_cast<size_t>(rows * H * D), nk = static_cast<size_t>(rows * KV * D);
        std::vector<float> q = randn(nq);
        if (exact)
            for (float& v : q) v = std::round(v * 64.0f) / 64.0f;
        const std::vector<float> qf = randn(2 * nq), kk = randn(nk), vv = randn(nk);
        std::vector<int32_t> ids(static_cast<size_t>(rows * cap), -1), steps(static_cast<size_t>(rows * ext::kQsaStepCount));
        for (int r = 0; r < rows; ++r) {
            const int pos = static_cast<int>(pages * PS) - rows + r;
            int32_t* st = steps.data() + r * ext::kQsaStepCount;
            st[ext::kQsaStepPos] = pos;
            st[ext::kQsaStepNKv] = pos + 1;
            st[ext::kQsaStepNBid] = (pos + 1) / 4;
            const int width = prompt ? widths[(r * 7 / 3) % 5] : widths[r], step = prompt ? std::min(1 + r % 5, pos / width) : (width == 64 || width == 20 ? 1900 / width : 1);   // these cross the masked page
            st[ext::kQsaStepWidth] = width;
            for (int j = 0; j < width; ++j)
                ids[static_cast<size_t>(r * cap + j)] = pos - (width - 1 - j) * step;
        }
        ext::QsaAttnPlan plan;
        plan.shape.n_head = H;
        plan.shape.n_head_kv = KV;
        plan.shape.head_dim = D;
        plan.shape.page_size = PS;
        plan.kv_mode = mode;
        plan.fp32 = fp32;
        plan.one_rounding = once;
        std::vector<float> want(nq), want_g(nq);
        ext::QsaAttnArgs h;
        h.q = q.data();
        h.q_full = qf.data();
        h.new_k = kk.data();
        h.new_v = vv.data();
        h.ids = ids.data();
        h.steps = steps.data();
        h.cap = cap;
        h.attn = want.data();
        h.attn_gated = want_g.data();
        h.rows = rows;
        ext::QsaAttnArgs d = h;
        d.pools = {mode, dev(k16), dev(v16), dev(k8), dev(v8), dev(ks), dev(vs), dev(table)};
        h.pools = {mode, k16.data(), v16.data(), k8.data(), v8.data(), ks.data(), vs.data(), table.data()};
        check(ext::host::qsa_prompt_attn(plan, h).ok(), name + " host reference runs");
        float *da = dev_zero<float>(nq), *dg = dev_zero<float>(nq);
        const uint64_t sb = ext::qsa_attn_scratch_bytes(rows, plan.shape, cap);
        d.q = dev(q);
        d.q_full = dev(qf);
        d.new_k = dev(kk);
        d.new_v = dev(vv);
        d.ids = dev(ids);
        d.steps = dev(steps);
        d.attn = da;
        d.attn_gated = dg;
        d.scratch = {dev_zero<uint8_t>(sb), sb};
        d.stream = bstream();
        run(ops->qsa_prompt_attn(*device, plan, d), "qsa_prompt_attn");
        const auto ga = fetch(da, nq), gg = fetch(dg, nq);
        // queries and weights rounded to FP16 once: half of 2^-10 of values up to 4, the rms is 0.3; two halves each: as FP32
        const double tol = !prompt || fp32 || !once ? 2e-5 : 1e-2;
        if (prompt && !fp32 && exact && once) {
            // The queries are halves already, so the weights alone are rounded, each by up to 2^-11 of itself or, below 2^-14, by 2^-25: an
            // output is off by at most 2^-11 of the weighted mean of its values' magnitudes, which the reference has with |v| for v, and
            // by 2^-25 of their sum (their mean is below 1 here, and the weights' sum at least 1); the sums are FP32's, as above.
            // The gate is below 1.
            std::vector<uint16_t> v16m = v16;
            std::vector<int8_t> v8m = v8;
            std::vector<float> vm = vv, mean(nq), unused(nq);
            for (uint16_t& v : v16m) v &= 0x7fff;
            for (int8_t& v : v8m) v = static_cast<int8_t>(std::abs(v));
            for (float& v : vm) v = std::fabs(v);
            ext::QsaAttnArgs m = h;
            m.pools = {mode, k16.data(), v16m.data(), k8.data(), v8m.data(), ks.data(), vs.data(), table.data()};
            m.new_v = vm.data(), m.attn = mean.data(), m.attn_gated = unused.data();
            check(ext::host::qsa_prompt_attn(plan, m).ok(), name + " host reference of the magnitudes runs");
            const float small = static_cast<float>(cap) * 0x1p-25f;
            for (float& b : mean) b = 0x1p-11f * b + small + 2e-5f * 0.31f;
            within(name + " attention", ga, want, mean);
            within(name + " gated", gg, want_g, mean);
        } else {
            compare(name + " attention", ga, want, tol);
            compare(name + " gated", gg, want_g, tol, &want);   // the gate halves the rms, not the attention's largest error
        }
        if (prompt) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 20; ++i) ops->qsa_prompt_attn(*device, plan, d);
            cu(cudaStreamSynchronize(stream), "bench");
            std::printf("  bench prompt %s: %.1f us\n", name.c_str(),
                        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20);
            free_all();
            continue;
        }
        for (int r = 0; r < rows; ++r) {
            ext::QsaAttnArgs o = d;
            o.rows = 1;
            o.q += r * H * D;
            o.q_full += r * H * 2 * D;
            o.new_k += r * KV * D;
            o.new_v += r * KV * D;
            o.ids += r * cap;
            o.steps += r * ext::kQsaStepCount;
            o.cells = widths[r];   // the short rows take their own launch
            o.attn += r * H * D;
            o.attn_gated += r * H * D;
            run(ops->qsa_decode_attn(*device, plan, o), "qsa_decode_attn");
        }
        same(name + " attention", fetch(da, nq), ga);
        same(name + " gated", fetch(dg, nq), gg);
        float *ra = dev_zero<float>(nq), *rg = dev_zero<float>(nq);
        for (int r = 0; r < rows; ++r)
            ext::attention_reference({d.pools, d.q + r * H * D, d.q_full + r * H * 2 * D, d.ids + r * cap, d.steps + r * ext::kQsaStepCount, ra + r * H * D, rg + r * H * D,
                                      static_cast<int>(H), static_cast<int>(KV), static_cast<int>(D), static_cast<int>(PS)}, stream);
        cu(cudaStreamSynchronize(stream), "attention reference");
        bits(name + " attention", fetch(da, nq), fetch(ra, nq));
        bits(name + " gated", fetch(dg, nq), fetch(rg, nq));
        ext::QsaAttnArgs o = d;
        o.rows = 1;
        o.ids += (rows - 1) * cap;
        o.steps += (rows - 1) * ext::kQsaStepCount;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i) ops->qsa_decode_attn(*device, plan, o);
        cu(cudaStreamSynchronize(stream), "bench");
        std::printf("  bench %s 1 row over %lld cells: %.1f us\n", name.c_str(), static_cast<long long>(cap),
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20);
        free_all();
    }
}

/// Block selection against the host reference: short, partial-block, tied and long rows, and an indexer head narrower
/// than a warp's four reads.  A row alone (a generated token) has the scores and cells it has in a chunk, bit for bit.
void test_qsa_select() {
    const int64_t BL = 4, mb = 65538, topk = 2048, cap = topk + BL - 1;
    std::vector<int> chunk(21);   // rows of a prompt read at depth: their unfinished blocks cross a tile of the scores
    std::iota(chunk.begin(), chunk.end(), 31990);
    struct Head {
        int64_t dim, heads;
    };
    for (const Head head : {Head{128, 4}, Head{100, 3}})
    for (const std::vector<int>& n_kvs : {std::vector<int>{1, 7, 2051, 2052, 2053, 4096, 6001, 9999, 32003, 65002, 131072, 262141}, chunk})
    for (const bool ties : {false, true}) {
        const int64_t ID = head.dim, IH = head.heads;
        const int rows = static_cast<int>(n_kvs.size());
        inputs_of("qsa select " + std::to_string(ID) + " " + std::to_string(rows) + (ties ? " tied" : ""));
        std::vector<float> q = randn(static_cast<size_t>(rows * IH * ID)), pooled = randn(static_cast<size_t>(mb * ID));
        const std::vector<float> dead = randn(static_cast<size_t>(ID));
        if (ties)   // a few distinct keys, so most scores tie
            for (int64_t b = 0; b < mb; ++b)
                std::copy_n(pooled.begin() + (b * 7 % 3) * ID, ID, pooled.begin() + b * ID);
        std::vector<int32_t> steps;
        for (const int n : n_kvs) {
            const int32_t st[] = {n - 1, n, static_cast<int32_t>(n / BL), static_cast<int32_t>(std::min<int64_t>(n, cap))};
            steps.insert(steps.end(), st, st + 4);
        }
        ext::QsaSelectPlan plan;
        plan.shape.idx_dim = ID;
        plan.shape.idx_n_head = IH;
        plan.shape.idx_block = BL;
        plan.shape.idx_top_k = topk;
        std::vector<int32_t> want(static_cast<size_t>(rows * cap), -7);
        std::vector<float> scr(ext::qsa_select_scratch_bytes(rows, mb) / 4);
        ext::QsaSelectArgs h;
        h.q_idx = q.data();
        h.pooled = pooled.data();
        h.pooled_stride = ID;
        h.dead = dead.data();
        h.steps = steps.data();
        h.ids = want.data();
        h.cap = cap;
        h.max_blocks = mb;
        h.rows = rows;
        h.scratch = {scr.data(), scr.size() * 4};
        ext::QsaSelectArgs d = h;
        check(ext::host::qsa_select(plan, h).ok(), "host qsa_select runs");
        // places a kernel must leave alone keep these values in the chunk's buffers and in a row's own
        const std::vector<int32_t> blank(want.size(), -7);
        const std::vector<float> unscored(static_cast<size_t>(rows * mb), -7.0f);
        int32_t *ids = dev(blank), *ids1 = dev(blank);
        float *scores = dev(unscored), *scores1 = dev(unscored);
        d.q_idx = dev(q);
        d.pooled = dev(pooled);
        d.dead = dev(dead);
        d.steps = dev(steps);
        d.ids = ids;
        d.scores = scores;
        const uint64_t sb = ext::qsa_select_scratch_bytes(rows, mb);   // the scores have their own place: the groups' largest keys go here
        d.scratch = {dev_zero<uint8_t>(sb), sb};
        d.stream = bstream();
        std::vector<int32_t> got(want.size()), got1(want.size());
        for (const int64_t cells : {int64_t{0}, int64_t{262141}}) {   // the launch for few cells, then the deep one
            const std::string kind = std::string(ties ? " cells, tied" : " cells") + (ID < 128 ? ", narrow head" : "") + (cells == 0 ? "" : ", deep launch");
            d.cells = cells;
            for (int32_t* to : {ids, ids1}) cu(cudaMemcpy(to, blank.data(), blank.size() * 4, cudaMemcpyHostToDevice), "blank ids");
            for (float* to : {scores, scores1}) cu(cudaMemcpy(to, unscored.data(), unscored.size() * 4, cudaMemcpyHostToDevice), "blank scores");
            run(ops->qsa_select(*device, plan, d), "qsa_select");
            cu(cudaMemcpy(got.data(), ids, got.size() * 4, cudaMemcpyDeviceToHost), "fetch ids");
            for (int r = 0; r < rows; ++r)
                check(std::equal(got.begin() + r * cap, got.begin() + (r + 1) * cap, want.begin() + r * cap),
                      "qsa_select row of " + std::to_string(n_kvs[r]) + kind);
            for (int r = 0; r < rows; ++r) {
                ext::QsaSelectArgs o = d;
                o.rows = 1;
                o.q_idx += r * IH * ID;
                o.steps += r * 4;
                o.ids = ids1 + r * cap;
                o.scores = scores1 + r * mb;
                run(ops->qsa_select(*device, plan, o), "qsa_select of a row alone");
            }
            cu(cudaMemcpy(got1.data(), ids1, got1.size() * 4, cudaMemcpyDeviceToHost), "fetch ids");
            same("qsa_select scores of 1 to " + std::to_string(n_kvs.back()) + kind, fetch(scores1, unscored.size()), fetch(scores, unscored.size()));
            check(got1 == got, "qsa_select cells of 1 to " + std::to_string(n_kvs.back()) + kind + " are independent of the batch");
        }
        d.rows = 1;
        d.q_idx += (rows - 1) * IH * ID;
        d.steps += (rows - 1) * 4;
        d.cells = n_kvs.back();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i) ops->qsa_select(*device, plan, d);
        cu(cudaStreamSynchronize(stream), "bench");
        std::printf("  bench qsa_select 1 row of %d cells: %.1f us\n", n_kvs.back(),
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20);
        free_all();
    }
}

/// A chunk's scores on the tensor cores (QsaSelectPlan::cores): close to the exact ones, the unfinished block's equal,
/// places past it untouched, and the same bits when the rows come in pieces.  Its time beside the exact kernel's.
void test_qsa_select_cores(int rows, int first_cells) {
    if (!core::device_tensor_cores()) return;
    const int64_t BL = 4, ID = 128, IH = 4, topk = 2048, cap = topk + BL - 1, mb = (first_cells + rows) / BL + 40;
    const std::vector<float> q = randn(static_cast<size_t>(rows * IH * ID)), pooled = randn(static_cast<size_t>(mb * ID)), dead = randn(static_cast<size_t>(ID));
    std::vector<int32_t> steps;
    for (int r = 0; r < rows; ++r) {
        const int n = r % 97 == 50 ? 0 : first_cells + r;   // a quiet row among them
        const int32_t st[] = {n - 1, n, static_cast<int32_t>(n / BL), static_cast<int32_t>(std::min<int64_t>(n, cap))};
        steps.insert(steps.end(), st, st + 4);
    }
    ext::QsaSelectPlan plan;
    plan.shape.idx_dim = ID, plan.shape.idx_n_head = IH, plan.shape.idx_block = BL, plan.shape.idx_top_k = topk;
    const std::vector<int32_t> blank(static_cast<size_t>(rows * cap), -7);
    const std::vector<float> unscored(static_cast<size_t>(rows * mb), -7.0f);
    ext::QsaSelectArgs d;
    d.q_idx = dev(q), d.pooled = dev(pooled), d.pooled_stride = ID, d.dead = dev(dead), d.steps = dev(steps);
    d.cap = cap, d.max_blocks = mb, d.rows = rows, d.cells = first_cells + rows;
    const uint64_t sb = ext::qsa_select_scratch_bytes(rows, mb);
    d.scratch = {dev_zero<uint8_t>(sb), sb};
    d.stream = bstream();
    std::vector<float> score[3];
    std::vector<int32_t> cells[3];
    double micros[2] = {0.0, 0.0};
    for (int form = 0; form < 3; ++form) {   // exact, on the cores, on the cores in pieces
        plan.cores = form > 0;
        float* scores = dev(unscored);
        int32_t* ids = dev(blank);
        const int piece = form == 2 ? 23 : rows;   // the last piece is a row alone
        for (int from = 0; from < rows; from += piece) {
            ext::QsaSelectArgs o = d;
            o.rows = std::min(piece, rows - from), o.q_idx += from * IH * ID, o.steps += from * 4, o.ids = ids + from * cap, o.scores = scores + from * mb;
            run(ops->qsa_select(*device, plan, o), "qsa_select on the cores");
        }
        score[form] = fetch(scores, unscored.size());
        cells[form].resize(blank.size());
        cu(cudaMemcpy(cells[form].data(), ids, blank.size() * 4, cudaMemcpyDeviceToHost), "fetch ids");
        if (form == 2) continue;
        d.ids = ids, d.scores = scores;
        cu(cudaStreamSynchronize(stream), "bench");
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 10; ++i) ops->qsa_select(*device, plan, d);
        cu(cudaStreamSynchronize(stream), "bench");
        micros[form] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 10;
    }
    double worst = 0.0;
    int64_t tails = 0, past = 0, kept = 0, chosen = 0;
    for (int r = 0; r < rows; ++r) {
        const int32_t n_kv = steps[static_cast<size_t>(r) * 4 + 1], n_bid = steps[static_cast<size_t>(r) * 4 + 2];
        const float* exact = score[0].data() + static_cast<size_t>(r) * mb;
        const float* got = score[1].data() + static_cast<size_t>(r) * mb;
        for (int64_t b = 0; b < mb; ++b) {
            if (n_kv <= 0 || b > n_bid) past += std::memcmp(exact + b, got + b, 4) != 0 || got[b] != -7.0f;
            else if (b == n_bid) tails += std::memcmp(exact + b, got + b, 4) != 0;
            else worst = std::max(worst, static_cast<double>(std::fabs(exact[b] - got[b])));
        }
        const int32_t* a = cells[0].data() + static_cast<size_t>(r) * cap;
        const int32_t* c = cells[1].data() + static_cast<size_t>(r) * cap;
        const int64_t width = std::min<int64_t>(n_kv, cap);
        std::vector<int32_t> both;
        if (n_kv > 0) std::set_intersection(a, a + width, c, c + width, std::back_inserter(both)), chosen += width;
        kept += static_cast<int64_t>(both.size());
    }
    const std::string name = "qsa_select on the cores, " + std::to_string(rows) + " rows from " + std::to_string(first_cells) + " cells";
    check(worst < 0.1, name + ": scores within 0.1 of the exact ones");
    check(tails == 0, name + ": the unfinished block's score is the exact one");
    check(past == 0, name + ": places past a row's blocks are untouched");
    check(std::memcmp(score[1].data(), score[2].data(), score[1].size() * 4) == 0 && cells[1] == cells[2], name + ": the same bits in pieces");
    uint64_t hash = 1469598103934665603ull;
    for (const float v : score[1]) {
        uint32_t u;
        std::memcpy(&u, &v, 4);
        hash = (hash ^ u) * 1099511628211ull;
    }
    std::printf("  bench %s: exact %.1f us, cores %.1f us, largest difference %.4f, cells in common %.3f %%, bits %016llx\n", name.c_str(), micros[0], micros[1],
                worst, 100.0 * static_cast<double>(kept) / static_cast<double>(std::max<int64_t>(chosen, 1)), static_cast<unsigned long long>(hash));
    free_all();
}

// The rows of a choice and what they choose from: the test of the choice in two passes builds some and reads others.
struct SelectCase {
    std::vector<float> q, pooled, dead;   // [rows][4][128], [blocks][128], [128]
    std::vector<int32_t> steps;           // [rows][4]
    int rows = 0;
    int64_t blocks = 0, cap = 0;
    float key_norm = 0.0f;                // no pooled key is longer
};

/// The longest pooled key of a case, rounded up.
float longest_key(const SelectCase& c) {
    double most = 0.0;
    for (int64_t b = 0; b < c.blocks; ++b) {
        double s = 0.0;
        for (int d = 0; d < 128; ++d) s += static_cast<double>(c.pooled[static_cast<size_t>(b * 128 + d)]) * c.pooled[static_cast<size_t>(b * 128 + d)];
        most = std::max(most, s);
    }
    return std::nextafter(static_cast<float>(std::sqrt(most) * (1.0 + 1e-6)), INFINITY);
}

/// The choice in two passes against the exact one, `piece` rows a call: the same ids; every score of a finished block the
/// exact one or the cheap one; the cheap ones within the bound of the exact ones.  With `timed`, the time of a call too.
void test_qsa_select_twice(const std::string& name, const SelectCase& c, int piece, bool timed) {
    if (!core::device_tensor_cores()) return;
    const int64_t BL = 4, ID = 128, IH = 4, mb = c.blocks, cap = c.cap;
    const int rows = c.rows;
    ext::QsaSelectPlan plan;
    plan.shape.idx_dim = ID, plan.shape.idx_n_head = IH, plan.shape.idx_block = BL, plan.shape.idx_top_k = cap - BL + 1;
    const std::vector<int32_t> blank(static_cast<size_t>(rows * cap), -7);
    const std::vector<float> unscored(static_cast<size_t>(rows * mb), -7.0f);
    ext::QsaSelectArgs d;
    d.q_idx = dev(c.q), d.pooled = dev(c.pooled), d.pooled_stride = ID, d.dead = dev(c.dead), d.steps = dev(c.steps);
    d.cap = cap, d.max_blocks = mb;
    for (int r = 0; r < rows; ++r) d.cells = std::max<int64_t>(d.cells, c.steps[static_cast<size_t>(r) * 4 + 1]);
    const uint64_t sb = ext::qsa_select_scratch_bytes(std::min(piece, rows), mb);
    d.scratch = {dev_zero<uint8_t>(sb), sb};
    d.stream = bstream();
    float* scores = dev(unscored);
    int32_t* ids = dev(blank);
    std::vector<float> score[3];
    std::vector<int32_t> cells[3];
    double micros[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    std::vector<int32_t> none = c.steps;   // rows of no width: their scores are made and nothing is chosen
    for (int r = 0; r < rows; ++r) none[static_cast<size_t>(r) * 4 + 3] = 0;
    for (int form = 0; form < (timed ? 5 : 3); ++form) {   // exact, cheap, in two passes; then the scores alone, exact and cheap
        plan.cores = form == 1 || form == 4, plan.key_norm = form == 2 ? c.key_norm : 0.0f;
        if (form == 3) d.steps = dev(none);
        cu(cudaMemcpy(scores, unscored.data(), unscored.size() * 4, cudaMemcpyHostToDevice), "scores");
        cu(cudaMemcpy(ids, blank.data(), blank.size() * 4, cudaMemcpyHostToDevice), "ids");
        const auto all = [&](bool checked) {
            for (int from = 0; from < rows; from += piece) {
                ext::QsaSelectArgs o = d;
                o.rows = std::min(piece, rows - from), o.q_idx += from * IH * ID, o.steps += from * 4, o.ids = ids + from * cap, o.scores = scores + from * mb;
                const backend::Result r = ops->qsa_select(*device, plan, o);
                if (checked) run(r, "qsa_select in two passes");
            }
        };
        all(true);
        if (form < 3) {
            score[form] = fetch(scores, unscored.size());
            cells[form].resize(blank.size());
            cu(cudaMemcpy(cells[form].data(), ids, blank.size() * 4, cudaMemcpyDeviceToHost), "fetch ids");
        }
        if (!timed) continue;
        const int rounds = 5;
        cu(cudaStreamSynchronize(stream), "bench");
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < rounds; ++i) all(false);
        cu(cudaStreamSynchronize(stream), "bench");
        micros[form] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (rounds * ((rows + piece - 1) / piece));
    }
    int64_t other = 0, again = 0, finished = 0, beyond = 0, differ = 0;
    double ratio = 0.0;
    for (int r = 0; r < rows; ++r) {
        const int32_t n_kv = c.steps[static_cast<size_t>(r) * 4 + 1], n_bid = c.steps[static_cast<size_t>(r) * 4 + 2];
        const float* exact = score[0].data() + static_cast<size_t>(r) * mb;
        const float* cheap = score[1].data() + static_cast<size_t>(r) * mb;
        const float* mixed = score[2].data() + static_cast<size_t>(r) * mb;
        double length = 0.0;
        bool held = true;
        for (int h = 0; h < IH; ++h) {
            double s = 0.0;
            for (int e = 0; e < ID; ++e) {
                const double v = c.q[static_cast<size_t>((r * IH + h) * ID + e)];
                s += v * v, held = held && std::fabs(v) <= 65504.0;
            }
            length += std::sqrt(s);
        }
        const double K = c.key_norm, bound = ((0x1p-10 + 0x1p-14) * K * length + 0x1p-25 * 11.32 * (length + 4.0 * K)) * (1.0 + 0x1p-10);
        for (int64_t b = 0; b < mb; ++b) {
            if (n_kv <= 0 || b >= n_bid) {
                other += std::memcmp(exact + b, mixed + b, 4) != 0;   // the unfinished block's score, and no score past it
                continue;
            }
            ++finished;
            const bool is_exact = std::memcmp(exact + b, mixed + b, 4) == 0, is_cheap = std::memcmp(cheap + b, mixed + b, 4) == 0;
            other += !is_exact && !is_cheap, again += is_exact && !is_cheap;
            if (!held || !(length == length)) continue;
            const double off = std::fabs(static_cast<double>(exact[b]) - static_cast<double>(cheap[b]));
            beyond += !(off <= bound), ratio = std::max(ratio, bound > 0.0 ? off / bound : 0.0);
        }
        differ += std::memcmp(cells[0].data() + static_cast<size_t>(r) * cap, cells[2].data() + static_cast<size_t>(r) * cap, static_cast<size_t>(cap) * 4) != 0;
    }
    const std::string what = "qsa_select in two passes, " + name + ", " + std::to_string(piece) + " rows a call";
    check(differ == 0, what + ": the ids of the exact scores (" + std::to_string(differ) + " rows differ)");
    check(other == 0, what + ": every score is the exact one or, away from the cut, the cheap one");
    check(beyond == 0, what + ": the cheap scores are within the bound");
    std::printf("  bench %s: exact %.1f us (its scores alone %.1f), cheap %.1f us (%.1f), two passes %.1f us a call, %.2f %% of %lld scores taken again, largest error %.3f of the bound\n",
                what.c_str(), micros[0], micros[3], micros[1], micros[4], micros[2], 100.0 * static_cast<double>(again) / static_cast<double>(std::max<int64_t>(finished, 1)), static_cast<long long>(finished), ratio);
    free_all();
}

/// Rows from first_cells cells on over random keys, with a quiet row among them.
SelectCase select_case(int rows, int first_cells) {
    SelectCase c;
    const int64_t BL = 4, ID = 128, IH = 4;
    c.rows = rows, c.cap = 2048 + BL - 1, c.blocks = (first_cells + rows) / BL + 40;
    c.q = randn(static_cast<size_t>(rows * IH * ID)), c.pooled = randn(static_cast<size_t>(c.blocks * ID)), c.dead = randn(static_cast<size_t>(ID));
    for (int r = 0; r < rows; ++r) {
        const int n = r % 97 == 50 ? 0 : first_cells + r;
        const int32_t st[] = {n - 1, n, static_cast<int32_t>(n / BL), static_cast<int32_t>(std::min<int64_t>(n, c.cap))};
        c.steps.insert(c.steps.end(), st, st + 4);
    }
    c.key_norm = longest_key(c);
    return c;
}

/// The same with scores that crowd the cut: a third of the keys are sixteen keys over and over, a third are one key
/// scaled by steps far below the bound, some have values that FP16 holds as subnormals or flushes; and rows whose query is
/// zero, tiny, past FP16's range, or holds a NaN.
SelectCase select_case_at_the_cut(int rows, int first_cells) {
    SelectCase c = select_case(rows, first_cells);
    const int64_t ID = 128, IH = 4, third = c.blocks / 3;
    for (int64_t b = third; b < c.blocks; ++b)
        for (int e = 0; e < ID; ++e) {
            float& v = c.pooled[static_cast<size_t>(b * ID + e)];
            if (b < 2 * third) v = c.pooled[static_cast<size_t>((b % 16) * ID + e)];
            else v = c.pooled[static_cast<size_t>(16 * ID + e)] * (1.0f + static_cast<float>(b - 2 * third) * 0x1p-21f);
        }
    for (int64_t b = 0; b < third; b += 7)
        for (int e = 0; e < ID; e += 3) c.pooled[static_cast<size_t>(b * ID + e)] *= e % 2 == 0 ? 1e-6f : 1e-9f;
    for (int r = 0; r < rows; ++r) {
        float* q = c.q.data() + static_cast<size_t>(r * IH * ID);
        if (r % 16 == 3) std::fill(q, q + IH * ID, 0.0f);
        if (r % 16 == 5) for (int e = 0; e < IH * ID; ++e) q[e] *= 1e-30f;
        if (r % 16 == 7) q[r % (IH * ID)] = 1e5f;
        if (r % 16 == 9) q[r % (IH * ID)] = NAN;
        if (r % 16 == 11) for (int e = 0; e < IH * ID; ++e) q[e] *= 1e-3f;
    }
    c.key_norm = longest_key(c);
    return c;
}

/// A dump's layer L of a model's queries and pooled keys (L<layer>.meta, .q, .pooled, .steps), the keys `times` over for a
/// context as many times as long.  False when the layer is not there.
bool select_case_of_dump(const std::string& dir, int layer, int times, float key_norm, SelectCase& c) {
    const std::string base = dir + "/L" + std::to_string(layer) + ".";
    const auto read = [&](const char* part, void* to, size_t bytes) {
        std::FILE* f = std::fopen((base + part).c_str(), "rb");
        const bool ok = f != nullptr && std::fread(to, 1, bytes, f) == bytes;
        if (f != nullptr) std::fclose(f);
        return ok;
    };
    int64_t meta[5];   // rows, blocks, the keys' stride, cap, a query's values
    if (!read("meta", meta, sizeof meta)) return false;
    const int64_t rows = meta[0], blocks = meta[1], ID = 128;
    if (meta[2] != ID || meta[4] != 4 * ID) return false;
    std::vector<float> keys(static_cast<size_t>(blocks * ID));
    c = SelectCase{};
    c.rows = static_cast<int>(rows), c.cap = meta[3], c.q.resize(static_cast<size_t>(rows * 4 * ID)), c.steps.resize(static_cast<size_t>(rows * 4));
    if (!read("q", c.q.data(), c.q.size() * 4) || !read("pooled", keys.data(), keys.size() * 4) || !read("steps", c.steps.data(), c.steps.size() * 4)) return false;
    const int64_t first = c.steps[2], more = (times - 1) * first;   // the blocks before the first row's are said again
    c.blocks = blocks + more;
    c.pooled.resize(static_cast<size_t>(c.blocks * ID));
    for (int64_t b = 0; b < c.blocks; ++b)
        std::copy_n(keys.data() + static_cast<size_t>((b < more ? b % first : b - more) * ID), ID, c.pooled.data() + static_cast<size_t>(b * ID));
    for (int r = 0; r < c.rows; ++r) c.steps[static_cast<size_t>(r) * 4] += static_cast<int32_t>(more * 4), c.steps[static_cast<size_t>(r) * 4 + 1] += static_cast<int32_t>(more * 4), c.steps[static_cast<size_t>(r) * 4 + 2] += static_cast<int32_t>(more);
    c.dead.assign(keys.begin(), keys.begin() + ID);
    c.key_norm = key_norm;
    return true;
}

/// Experts of [gate | up | down] blobs on the shared launch.
void row_experts(QuantFormat gu, QuantFormat down, int N, int F, const std::vector<backend::mx::Item>& items, const backend::mx::Runs& runs, const float* x,
                 float* out, const oldgpu::SideQueues* side = nullptr) {
    oldgpu::ExpertShape shape;
    shape.n_in = N, shape.n_ff = F, shape.gated = true;
    oldgpu::ExpertLayer l;
    l.up_type = static_cast<int>(gu), l.down_type = static_cast<int>(down);
    l.down_at = static_cast<size_t>(oldgpu_test::row_bytes(gu, N)) * 2 * static_cast<size_t>(F), l.up_at = l.down_at / 2;
    float* h = dev_zero<float>(items.size() * static_cast<size_t>(F));
    std::string err;
    check(oldgpu::row_experts(stream, shape, l, {}, items.data(), dev(items), runs, x, h, out, err, side), "row experts " + err);
}

struct ExpertShape {
    QuantFormat gu, down;   ///< gu: of the up rows, and of the gate rows unless `other`
    int N, F;
    QuantFormat other = QuantFormat::Unknown;
    QuantFormat gate() const { return other == QuantFormat::Unknown ? gu : other; }
};
/// `some`, and every type an expert may have for which `reads` holds, on both sides; prints which `what` runs.
std::vector<ExpertShape> with_every_type(std::vector<ExpertShape> some, const char* what, const std::function<bool(QuantFormat)>& reads) {
    std::string in, not_in;
    for (int type = 0; type < 256; ++type) {
        if (!oldgpu::experts_refused(type, type, true).empty()) continue;
        const QuantFormat f = backend::quant_format_from_type(static_cast<uint16_t>(type));
        (reads(f) ? in : not_in) += std::string(" ") + backend::quant_format_name(f);
        if (reads(f)) some.push_back({f, f, 2048, 512});
    }
    std::printf("  %s, types:%s; not:%s\n", what, in.c_str(), not_in.empty() ? " none" : not_in.c_str());
    return some;
}
/// The bytes behind an expert's down rows; `to` gets NVFP4's scales there.
size_t expert_tail(const ExpertShape& sh, int e, uint8_t* to) {
    const size_t n = oldgpu::scale_tail(static_cast<int>(sh.gu), static_cast<int>(sh.down));
    const float scales[4] = {0.0011f * static_cast<float>(e + 1), 0.02f, 0.3f / static_cast<float>(e + 1), 0.0f};
    if (to != nullptr) std::memcpy(to, scales, n);
    return n;
}
std::vector<uint8_t> expert_rows(QuantFormat f, int64_t rows, int64_t cols) {
    return oldgpu_test::lowbit::block_elems(f) == 1 ? mat(f, rows, cols)->raw : oldgpu_test::random_rows(f, rows, cols, static_cast<unsigned>(rng()));
}

/// A card runs an expert to the bits of the CPU engine, so a sum may mix both; it does not depend on where each ran.
void test_routed_experts() {
    const std::vector<ExpertShape> shapes = with_every_type({{QuantFormat::IQ4_XS, QuantFormat::Q4_K, 2048, 512}, {QuantFormat::IQ2_XXS, QuantFormat::Q2_0, 2560, 640},
        {QuantFormat::IQ2_XS, QuantFormat::IQ4_NL, 2560, 640}, {QuantFormat::IQ2_S, QuantFormat::Q2_0, 2560, 640},
        {QuantFormat::IQ3_XXS, QuantFormat::IQ4_NL, 2560, 640}, {QuantFormat::IQ3_S, QuantFormat::Q2_0, 2560, 640},
        {QuantFormat::F16, QuantFormat::F32, 2048, 512}, {QuantFormat::F32, QuantFormat::F16, 2048, 512},
        {QuantFormat::NVFP4, QuantFormat::NVFP4, 2560, 640}},
        "card experts", [](QuantFormat) { return true; });
    const int rows = 3, top_k = 4, n_expert = 6;
    for (const ExpertShape& sh : shapes) {
        inputs_of(std::string("routed experts ") + backend::quant_format_name(sh.gu) + " " + backend::quant_format_name(sh.down) + " " + std::to_string(sh.N));
        const int64_t gb = oldgpu_test::row_bytes(sh.gu, sh.N) * 2 * sh.F, db = oldgpu_test::row_bytes(sh.down, sh.F) * sh.N;
        const int64_t step = gb + db + static_cast<int64_t>(expert_tail(sh, 0, nullptr));
        std::vector<uint8_t> blobs(static_cast<size_t>(step * n_expert));
        for (int e = 0; e < n_expert; ++e) {
            const auto g = expert_rows(sh.gu, 2 * sh.F, sh.N), d = expert_rows(sh.down, sh.N, sh.F);
            std::memcpy(blobs.data() + e * step, g.data(), static_cast<size_t>(gb));
            std::memcpy(blobs.data() + e * step + gb, d.data(), static_cast<size_t>(db));
            expert_tail(sh, e, blobs.data() + e * step + gb + db);
        }
        const std::vector<float> x = randn(static_cast<size_t>(rows * sh.N));
        std::vector<int32_t> ids(rows * top_k);
        for (int i = 0; i < rows * top_k; ++i) ids[static_cast<size_t>(i)] = (i * 5 + i / top_k) % n_expert;
        const std::vector<float> weights = randn(ids.size(), 0.3f);

        backend::CpuExpertPlan cp;
        cp.n_embd = sh.N;
        cp.n_ff = sh.F;
        cp.n_expert = n_expert;
        cp.gate_up_fmt = sh.gu;
        cp.down_fmt = sh.down;
        cp.gate_up_weights = blobs.data();
        cp.down_weights = blobs.data() + gb;
        cp.gate_up_expert_stride = cp.down_expert_stride = step;
        cp.scale_tail = step != gb + db;
        cp.gated = true;
        std::vector<float> slots(ids.size() * static_cast<size_t>(sh.N));
        backend::CpuExpertArgs ca;
        ca.plan = &cp;
        ca.x = x.data();
        ca.slot_out = slots.data();
        ca.rows = rows;
        ca.ids = ids.data();
        ca.top_k = top_k;
        check(backend::common::run_cpu_expert(ca, "test").ok(), "cpu experts run");

        const uint8_t* dblobs = dev(blobs);
        std::vector<backend::mx::Item> items;
        for (int i = 0; i < rows * top_k; ++i) items.push_back({dblobs + ids[static_cast<size_t>(i)] * step, i / top_k, i});
        float* card = dev_zero<float>(slots.size());
        const float* dx = dev(x);
        backend::mx::Runs alone;
        alone.n1 = static_cast<int>(items.size());
        row_experts(sh.gu, sh.down, sh.N, sh.F, items, alone, dx, card);
        const std::string name = std::string(backend::quant_format_name(sh.gu)) + "/" + backend::quant_format_name(sh.down);
        const std::vector<float> got = fetch(card, slots.size());
        bool finite = true;
        for (const float v : slots) finite = finite && std::isfinite(v);
        check(finite, name + " expert outputs are finite");
        check(std::memcmp(got.data(), slots.data(), slots.size() * 4) == 0, name + " card expert has the CPU's bits");

        // more items than travel in a launch: one by one, and as runs that share a blob
        {
            std::vector<int32_t> every(static_cast<size_t>(rows * n_expert));
            for (size_t i = 0; i < every.size(); ++i) every[i] = static_cast<int32_t>(i) % n_expert;
            std::vector<float> pairs(every.size() * static_cast<size_t>(sh.N)), want;
            ca.slot_out = pairs.data(), ca.ids = every.data(), ca.top_k = n_expert;
            check(backend::common::run_cpu_expert(ca, "test").ok(), "cpu experts run");
            std::vector<backend::mx::Item> shared;
            backend::mx::Runs runs;
            runs.n4 = 17, runs.n2 = 2, runs.n1 = 3;
            int e = 0;
            for (int r = 0; r < runs.n4 + runs.n2 + runs.n1; ++r) {
                for (int j = 0, len = r < runs.n4 ? 4 : r < runs.n4 + runs.n2 ? 2 : 1; j < len; ++j) {
                    shared.push_back({dblobs + e * step, j % rows, static_cast<int32_t>(shared.size())});
                    const auto at = pairs.begin() + static_cast<int64_t>((j % rows) * n_expert + e) * sh.N;
                    want.insert(want.end(), at, at + sh.N);
                }
                e = (e + 1) % n_expert;
            }
            backend::mx::Runs single;
            single.n1 = runs.items();
            const size_t rn = shared.size() * static_cast<size_t>(sh.N);
            float *one = dev_zero<float>(rn), *many = dev_zero<float>(rn);
            row_experts(sh.gu, sh.down, sh.N, sh.F, shared, single, dx, one);
            row_experts(sh.gu, sh.down, sh.N, sh.F, shared, runs, dx, many);
            const auto bits = [&](float* got) { return std::memcmp(fetch(got, rn).data(), want.data(), rn * sizeof(float)) == 0; };
            check(bits(one) && bits(many), name + " card experts have the CPU's bits in " + std::to_string(shared.size()) + " items, alone and in runs");
            // each length in a queue of its own
            static oldgpu::SideQueues side;
            static_assert(oldgpu::side_use("auto", 7, true).shared && !oldgpu::side_use("auto", 7, true).shared_few && !oldgpu::side_use("auto", 7, true).runs);
            static_assert(oldgpu::side_use("auto", 8, true).shared_few && oldgpu::side_use("auto", 6, false).runs && !oldgpu::side_use("auto", 6, false).shared);
            static_assert(!oldgpu::side_use("auto", 7, false).runs && oldgpu::side_use("on", 7, false).shared && !oldgpu::side_use("off", 8, true).runs);
            if (!side.is_open()) cu(side.open(), "side queues");
            const size_t from = static_cast<size_t>(4 * (runs.n4 - 2));
            const std::vector<backend::mx::Item> last(shared.begin() + static_cast<int64_t>(from), shared.end());
            runs.n4 = 2;
            float* apart = dev_zero<float>(rn);
            row_experts(sh.gu, sh.down, sh.N, sh.F, last, runs, dx, apart, &side);
            const std::vector<float> got = fetch(apart, rn);
            check(std::memcmp(&got[from * static_cast<size_t>(sh.N)], &want[from * static_cast<size_t>(sh.N)], last.size() * static_cast<size_t>(sh.N) * sizeof(float)) == 0,
                  name + " card experts have the CPU's bits with a queue for each length of run");
        }

        const float* host_slots = dev(slots);
        std::vector<std::vector<float>> sums;
        for (int mode = 0; mode < 3; ++mode) {
            std::vector<int32_t> src(ids.size());
            for (size_t i = 0; i < src.size(); ++i)
                src[i] = mode == 0 || (mode == 2 && i % 3 == 0) ? static_cast<int32_t>(i) : -1;
            float* out = dev_zero<float>(x.size());
            ext::RoutedSumArgs sa;
            sa.card = card;
            sa.host = host_slots;
            sa.weights = dev(weights);
            sa.src = dev(src);
            sa.out = out;
            sa.rows = rows;
            sa.top_k = top_k;
            sa.n_embd = sh.N;
            sa.stream = bstream();
            run(ops->routed_sum(*device, sa), "routed_sum");
            sums.push_back(fetch(out, x.size()));
        }
        std::vector<float> want(x.size());
        for (int r = 0; r < rows; ++r)
            for (int d = 0; d < sh.N; ++d) {
                float s = 0.0f;
                for (int k = 0; k < top_k; ++k)
                    s = std::fma(weights[static_cast<size_t>(r * top_k + k)],
                                 slots[static_cast<size_t>((r * top_k + k) * sh.N + d)], s);
                want[static_cast<size_t>(r * sh.N + d)] = s;
            }
        for (const auto& v : sums) check(std::memcmp(v.data(), want.data(), want.size() * 4) == 0, name + " sum is placement free");
        // the same slots in ascending experts, on top of x: every way to part the launches gives one sum
        for (const int parts : {1, 3, n_expert}) {
            float* acc = dev(x);
            for (int part = 0; part < parts; ++part) {
                std::vector<int32_t> at_rows, bounds{0}, from;
                std::vector<float> w;
                for (int r = 0; r < rows; ++r) {
                    for (int ex = part * n_expert / parts; ex < (part + 1) * n_expert / parts; ++ex)
                        for (int k = 0; k < top_k; ++k)
                            if (ids[static_cast<size_t>(r * top_k + k)] == ex) from.push_back(r * top_k + k), w.push_back(weights[static_cast<size_t>(r * top_k + k)]);
                    if (static_cast<int32_t>(from.size()) == bounds.back()) continue;
                    at_rows.push_back(r);
                    bounds.push_back(static_cast<int32_t>(from.size()));
                }
                if (at_rows.empty()) continue;
                run(ops->routed_add(*device, {host_slots, dev(at_rows), dev(bounds), dev(from), dev(w), acc, static_cast<int>(at_rows.size()), sh.N, nullptr, bstream()}),
                    "routed_add");
            }
            std::vector<float> added(x);
            for (int r = 0; r < rows; ++r)
                for (int ex = 0; ex < n_expert; ++ex)
                    for (int k = 0; k < top_k; ++k)
                        if (ids[static_cast<size_t>(r * top_k + k)] == ex)
                            for (int d = 0; d < sh.N; ++d) {
                                float& s = added[static_cast<size_t>(r * sh.N + d)];
                                s = std::fma(weights[static_cast<size_t>(r * top_k + k)], slots[static_cast<size_t>((r * top_k + k) * sh.N + d)], s);
                            }
            same(name + " sum over " + std::to_string(parts) + " launches", fetch(acc, added.size()), added);
        }
        free_all();
    }
}

/// The error of the products on rounded activations: at most `most` of the output, and at least `least`, or another path ran.
void compare_rounded(const std::string& what, const std::vector<float>& got, const std::vector<float>& want, double least,
                     double most) {
    check(rms_error(what, got, want, most) >= least, what + " ran on rounded activations");
}

uint64_t hash_of(const std::vector<std::vector<float>>& parts) {
    uint64_t h = 1469598103934665603ull;
    for (const std::vector<float>& v : parts)
        for (const float f : v) h = (h ^ std::bit_cast<uint32_t>(f)) * 1099511628211ull;
    return h;
}

double micros(const std::function<void()>& f, int reps) {
    f();
    cu(cudaStreamSynchronize(stream), "warm");
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) f();
    cu(cudaStreamSynchronize(stream), "bench");
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
}

/// The hyper-connection read in the prompt arithmetic against the same rows out of it.  Runs with the prompt products ready.
/// `coarse`: 8-bit codes.  `bf16`: Flash-Next's matrices, else the 35B-A3B's.
void test_prompt_hc(bool coarse, bool cores = false, bool bf16 = false) {
    inputs_of("prompt hc");
    const int rows = cores ? 300 : 130, hc = 4, N = bf16 ? 2560 : 2048, LR = bf16 ? 320 : 256, D = hc * N;
    const QuantFormat wide = bf16 ? QuantFormat::BF16 : QuantFormat::Q8_0;
    const auto norm = mat(QuantFormat::F32, hc, N, 1.0f), down = mat(wide, LR, D), up = mat(bf16 ? wide : QuantFormat::Q6_K, D, LR), inj = mat(wide, hc, D);
    float* R = dev(randn(static_cast<size_t>(rows * D)));
    const uint64_t sb = ext::hc_scratch_bytes(rows, hc, N);
    ext::HcPlan p;
    p.norm = norm->d, p.down = down->d, p.up = up->d, p.inject = inj->d;
    p.hc = hc, p.n_embd = N, p.hc_lr = LR, p.eps = 1e-6f;
    ext::HcReadArgs a;
    a.scratch = {dev_zero<uint8_t>(sb), sb}, a.stream = bstream();
    float *mixed = dev_zero<float>(static_cast<size_t>(rows * N)), *lo = dev_zero<float>(static_cast<size_t>(rows * LR)),
          *rs = dev_zero<float>(static_cast<size_t>(rows * hc)), *io = dev_zero<float>(static_cast<size_t>(rows * hc));
    const auto read = [&](int step) {
        for (int r = 0; r < rows; r += step) {
            a.R = R + r * D, a.mixed = mixed + r * N, a.lo = lo + r * LR, a.rs = rs + r * hc, a.inject_out = io + r * hc;
            a.rows = std::min(step, rows - r);
            run(ops->hc_read(*device, p, a), "hc_read of a prompt");
        }
        return std::vector<std::vector<float>>{fetch(mixed, static_cast<size_t>(rows * N)), fetch(lo, static_cast<size_t>(rows * LR)),
                                               fetch(io, static_cast<size_t>(rows * hc))};
    };
    ext::cuda::prompt_arithmetic(false);
    const auto want = read(rows);
    const char* names[] = {"mixed", "lo", "inject"};
    ext::cuda::prompt_arithmetic(true);
    const auto got = read(rows), cut = read(3);
    for (size_t i = 0; i < 3; ++i) {
        const std::string what = std::string("prompt hc_read ") + names[i];
        same(what, cut[i], got[i]);
        if (cores) {   // FP16 rows on exact weights
            compare_rounded(what, got[i], want[i], 1e-6, 2e-3);
            if (i == 2) continue;
            a.R = R, a.mixed = mixed, a.lo = lo, a.rs = rs, a.inject_out = nullptr, a.rows = rows;
            run(ops->hc_read(*device, p, a), "hc_read without the injection");
            same(what + " without the injection", i == 0 ? fetch(mixed, got[0].size()) : fetch(lo, got[1].size()), got[i]);
            continue;
        }
        if (coarse) {
            compare_rounded(what, got[i], want[i], 1e-3, 3e-2);
            continue;
        }
        compare_rounded(what, got[i], want[i], 5e-6, 5e-4);
        // the worst value too: 1.4e-3 measured, on `mixed`, where the errors of two products meet
        compare(what, got[i], want[i], 2e-3);
    }
    if (!cores) {   // the inject matrix right behind the down matrix: one launch for both, the same bits
        std::vector<uint8_t> both = down->raw;
        both.insert(both.end(), inj->raw.begin(), inj->raw.end());
        const uint8_t* w = dev(both);
        ext::detail::MatView d, j;
        std::string why;
        check(ext::detail::make_plan_view(p.down, d, why, "down") && ext::detail::make_plan_view(p.inject, j, why, "inject"), "views of the matrices");
        check(!ext::cuda::prompt_hc_in_one(d, j, rows), "matrices apart take two launches");
        p.down.data = w, p.inject.data = w + down->raw.size();
        d.data = w, j.data = w + down->raw.size();
        check(ext::cuda::prompt_hc_in_one(d, j, rows), "matrices side by side take one launch");
        for (const int step : {rows, 35, 3}) {
            const auto one = read(step);
            for (size_t i = 0; i < 3; ++i) same("prompt hc_read in one launch, " + std::to_string(step) + " rows, " + names[i], one[i], got[i]);
        }
    }
    free_all();
}

/// `coarse`: the dense products take 8-bit codes (PromptProductsArgs::dense8), else 16-bit ones.
/// A piece's read of the hyper-connections at the 35B-A3B's sizes, or with `bf16` Flash-Next's.
void bench_prompt_hc(const char* how, int rows = 512, bool pending = false, bool bf16 = false) {
    const int hc = 4, N = bf16 ? 2560 : 2048, LR = bf16 ? 320 : 256, D = hc * N;
    const QuantFormat wide = bf16 ? QuantFormat::BF16 : QuantFormat::Q8_0;
    const auto norm = mat(QuantFormat::F32, hc, N, 1.0f), down = mat(wide, LR, D), up = mat(bf16 ? wide : QuantFormat::Q6_K, D, LR), inj = mat(wide, hc, D);
    const uint64_t sb = ext::hc_scratch_bytes(rows, hc, N);
    ext::HcPlan p;
    p.norm = norm->d, p.down = down->d, p.up = up->d, p.inject = inj->d;
    p.hc = hc, p.n_embd = N, p.hc_lr = LR, p.eps = 1e-6f;
    ext::HcReadArgs a;
    a.scratch = {dev_zero<uint8_t>(sb), sb}, a.stream = bstream();
    a.R = dev(randn(static_cast<size_t>(rows) * D)), a.mixed = dev_zero<float>(static_cast<size_t>(rows) * N);
    a.lo = dev_zero<float>(static_cast<size_t>(rows) * LR), a.rs = dev_zero<float>(static_cast<size_t>(rows) * hc);
    a.inject_out = dev_zero<float>(static_cast<size_t>(rows) * hc), a.rows = rows;
    a.apply = pending;   // the write of a block's output before the read; zeros, so that every call reads the same rows
    a.bo_prev = dev_zero<float>(static_cast<size_t>(rows) * N), a.inj_prev = dev_zero<float>(static_cast<size_t>(rows) * hc);
    ext::cuda::prompt_arithmetic(true);
    const double us = micros([&] { ops->hc_read(*device, p, a); }, rows > 512 ? 60 : 20);
    const uint64_t bits = hash_of({fetch(a.mixed, static_cast<size_t>(rows) * N), fetch(a.lo, static_cast<size_t>(rows) * LR), fetch(a.inject_out, static_cast<size_t>(rows) * hc)});
    std::printf("  bench prompt hc_read %d rows of %d, %s: %9.1f us, bits %016llx\n", rows, N, how, us, static_cast<unsigned long long>(bits));
    // the calls above find the weights decoded; in a chunk the first piece of every read decodes them
    const auto weights = [](const Mat& m) { return static_cast<const uint8_t*>(m.d.data); };
    if (!bf16 && ext::cuda::prompt_hc_half(stream, weights(*down), weights(*inj), weights(*up), hc, N, LR, rows) != nullptr) {
        uint16_t* const to = dev_zero<uint16_t>(static_cast<size_t>(ext::cuda::hc_chunk_halves(hc, N, LR)));
        std::printf("  bench prompt hc_read, decoding its weights, once a chunk: %9.1f us\n",
                    micros([&] { ext::cuda::hc_chunk_decode(stream, weights(*down), weights(*inj), weights(*up), to, hc, N, LR); }, 60));
    }
    ext::cuda::prompt_arithmetic(false);
    free_all();
}

/// The hyper-connection products on weights decoded beforehand against the tiles that decode them: the same bits for every
/// number of rows, with and without the injection.
void test_hc_chunk_half() {
    if (!core::device_tensor_cores() || !ext::cuda::hc_half_tiles(device->caps().cc_major)) return;
    inputs_of("hc chunk half");
    cu(ext::cuda::load_hc_chunk(false, true), "load_hc_chunk");
    const int most = 2048, hc = 4, N = 2048, LR = 256, D = hc * N;
    const auto down = mat(QuantFormat::Q8_0, LR, D), up = mat(QuantFormat::Q6_K, D, LR), inj = mat(QuantFormat::Q8_0, hc, D);
    std::vector<uint16_t> normed(static_cast<size_t>(most) * D);
    const std::vector<float> values = randn(normed.size());
    std::ranges::transform(values, normed.begin(), kernels::f16_from_f32);
    float *mixed = dev_zero<float>(static_cast<size_t>(most) * N), *lo = dev_zero<float>(static_cast<size_t>(most) * LR), *io = dev_zero<float>(static_cast<size_t>(most) * hc);
    ext::cuda::HcChunkArgs a{static_cast<const uint8_t*>(down->d.data), nullptr, static_cast<const uint8_t*>(up->d.data), dev(normed), lo, nullptr, mixed,
                             dev_zero<float>(static_cast<size_t>(most) * D), most, hc, N, LR, false, false};
    uint16_t* const half = dev_zero<uint16_t>(static_cast<size_t>(ext::cuda::hc_chunk_halves(hc, N, LR)));
    const auto products = [&](int rows, const uint16_t* weights) {
        a.rows = rows, a.half = weights;
        for (const auto& [p, width] : {std::pair(mixed, N), std::pair(lo, LR), std::pair(io, hc)}) cu(cudaMemset(p, 0x7f, static_cast<size_t>(most) * width * sizeof(float)), "fill");
        ext::cuda::hc_chunk_products(stream, a);
        cu(cudaStreamSynchronize(stream), "hc_chunk_products");
        cu(cudaGetLastError(), "hc_chunk_products");
        // a row more than asked for, which must stay as it was
        const size_t n = static_cast<size_t>(std::min(rows + 1, most));
        return std::vector<std::vector<float>>{fetch(mixed, n * N), fetch(lo, n * LR), fetch(io, n * hc)};
    };
    const char* names[] = {"mixed", "lo", "inject"};
    for (const bool injects : {true, false}) {
        a.inject = injects ? static_cast<const uint8_t*>(inj->d.data) : nullptr, a.inject_out = injects ? io : nullptr;
        ext::cuda::hc_chunk_decode(stream, a.down, a.inject, a.up, half, hc, N, LR);
        for (const int rows : {1, 3, 64, 130, 300, most}) {
            const auto want = products(rows, nullptr), got = products(rows, half);
            for (size_t i = 0; i < 3; ++i)
                check(std::memcmp(got[i].data(), want[i].data(), want[i].size() * sizeof(float)) == 0,
                      std::string("hc products on decoded weights, ") + std::to_string(rows) + " rows" + (injects ? ", with the injection, " : ", ") + names[i] + ": the other tiles' bits");
        }
    }
    free_all();
}

/// A piece long enough for decoded weights against the same rows in shorter ones, which decode their own; two layers' reads in
/// turn, so that a read's weights are replaced and asked for again.
void test_prompt_hc_half() {
    const int rows = 2048, hc = 4, N = 2048, LR = 256, D = hc * N;
    ext::PromptProductsArgs sizes{rows, rows, 2560};
    sizes.dense8 = sizes.hc_cores = true;
    if (!core::device_tensor_cores() || !ops->prompt_products(*device, sizes).ok()) return;
    inputs_of("prompt hc half");
    const auto norm = mat(QuantFormat::F32, hc, N, 1.0f);
    const std::vector<float> R = randn(static_cast<size_t>(rows) * D);
    const uint64_t sb = ext::hc_scratch_bytes(rows, hc, N);
    float *const dR = dev(R), *const mixed = dev_zero<float>(static_cast<size_t>(rows) * N), *const lo = dev_zero<float>(static_cast<size_t>(rows) * LR),
                *const rs = dev_zero<float>(static_cast<size_t>(rows) * hc), *const io = dev_zero<float>(static_cast<size_t>(rows) * hc);
    const float *const bo = dev(randn(static_cast<size_t>(rows) * N)), *const pending = dev(randn(static_cast<size_t>(rows) * hc));
    void* const scr = dev_zero<uint8_t>(sb);
    struct Read { std::unique_ptr<Mat> down, up, inject; };
    std::vector<Read> reads;
    for (int i = 0; i < 3; ++i) reads.push_back({mat(QuantFormat::Q8_0, LR, D), mat(QuantFormat::Q6_K, D, LR), i == 1 ? nullptr : mat(QuantFormat::Q8_0, hc, D)});
    const auto read = [&](const Read& w, bool write, int step) {
        put(dR, R);
        ext::HcPlan p;
        p.norm = norm->d, p.down = w.down->d, p.up = w.up->d;
        if (w.inject) p.inject = w.inject->d;
        p.hc = hc, p.n_embd = N, p.hc_lr = LR, p.eps = 1e-6f;
        for (int r = 0; r < rows; r += step) {
            ext::HcReadArgs a;
            a.R = dR + static_cast<size_t>(r) * D, a.mixed = mixed + static_cast<size_t>(r) * N, a.lo = lo + static_cast<size_t>(r) * LR, a.rs = rs + r * hc;
            if (w.inject) a.inject_out = io + r * hc;
            if (write) a.apply = true, a.bo_prev = bo + static_cast<size_t>(r) * N, a.inj_prev = pending + r * hc;
            a.rows = std::min(step, rows - r), a.scratch = {scr, sb}, a.stream = bstream();
            run(ops->hc_read(*device, p, a), "hc_read of a long piece");
        }
        std::vector<std::vector<float>> out{fetch(mixed, static_cast<size_t>(rows) * N), fetch(lo, static_cast<size_t>(rows) * LR)};
        if (w.inject) out.push_back(fetch(io, static_cast<size_t>(rows) * hc));
        return out;
    };
    ext::cuda::prompt_arithmetic(true);
    const auto half = [&](const Read& w, int n) {
        return ext::cuda::prompt_hc_half(stream, static_cast<const uint8_t*>(w.down->d.data), w.inject ? static_cast<const uint8_t*>(w.inject->d.data) : nullptr,
                                         static_cast<const uint8_t*>(w.up->d.data), hc, N, LR, n);
    };
    check((half(reads[0], rows) != nullptr) == ext::cuda::hc_half_tiles(device->caps().cc_major), "a long piece takes decoded weights where the card has their tiles");
    check(half(reads[0], 512) == nullptr, "a short piece decodes its own weights");
    for (const int i : {0, 1, 0, 2, 1, 0})
        for (const bool write : {false, true}) {
            const auto whole = read(reads[static_cast<size_t>(i)], write, rows), parts = read(reads[static_cast<size_t>(i)], write, 512);
            for (size_t o = 0; o < whole.size(); ++o) same("hc_read of 2,048 rows, weights " + std::to_string(i) + (write ? ", after a write" : "") + ", output " + std::to_string(o), whole[o], parts[o]);
        }
    ext::cuda::prompt_arithmetic(false);
    free_all();
    // the decoded weights are known by their addresses, which the next case may use again
    (void) ops->prompt_products(*device, {});
}

/// A long piece's read that takes the last sum of the write before it along, against routed_add() and then the read: the same bits, in the
/// outputs and in the residual. Rows of no, one and many experts, with and without the shared expert's gate. Then a layer's two reads of
/// which only the second writes the residual, against two that do. `timed`: both ways' times.
void test_prompt_hc_sum(bool timed) {
    const int rows = timed ? 2048 : 150, hc = 4, N = 2048, LR = 256, D = hc * N;
    ext::PromptProductsArgs sizes{2048, 2048, 2560};
    sizes.dense8 = sizes.hc_cores = true;
    if (!ops->prompt_products(*device, sizes).ok()) return;
    inputs_of("prompt hc sum");
    const auto norm = mat(QuantFormat::F32, hc, N, 1.0f), down = mat(QuantFormat::Q8_0, LR, D), up = mat(QuantFormat::Q6_K, D, LR), inj = mat(QuantFormat::Q8_0, hc, D);
    ext::HcPlan p;
    p.norm = norm->d, p.down = down->d, p.up = up->d, p.inject = inj->d, p.hc = hc, p.n_embd = N, p.hc_lr = LR, p.eps = 1e-6f;
    ext::cuda::prompt_arithmetic(true);
    check(ext::cuda::prompt_hc_sums(p), "a long chunk's read takes a sum along");
    std::vector<int32_t> bounds{5}, every(static_cast<size_t>(rows));   // the tables of a chunk's other sums lie before
    std::iota(every.begin(), every.end(), 0);
    for (int r = 0; r < rows; ++r) bounds.push_back(bounds.back() + (timed ? 2 + r % 2 : r % 7 == 3 ? 0 : r % 7 == 5 ? 8 : 1 + r % 3));
    const auto n = static_cast<size_t>(bounds.back());
    std::vector<int32_t> items(n);
    std::iota(items.begin(), items.end(), 0);
    std::shuffle(items.begin(), items.end(), rng);
    const size_t all = static_cast<size_t>(rows);
    const std::vector<float> R = randn(all * D), out = randn(all * N);
    const uint64_t sb = ext::hc_scratch_bytes(rows, hc, N);
    float *const dR = dev(R), *const acc = dev(out);
    ext::RoutedAddArgs sum{dev(randn(n * N)), dev(every), dev(bounds), dev(items), dev(randn(n, 0.3f)), acc, rows, N, nullptr, bstream()};
    ext::HcReadArgs a;
    a.R = dR, a.bo_prev = acc, a.inj_prev = dev(randn(all * hc)), a.apply = true, a.mixed = dev_zero<float>(all * N), a.lo = dev_zero<float>(all * LR), a.rs = dev_zero<float>(all * hc);
    a.inject_out = dev_zero<float>(all * hc), a.rows = rows, a.scratch = {dev_zero<uint8_t>(sb), sb}, a.stream = bstream();
    const auto two = [&] { a.sum = nullptr, run(ops->routed_add(*device, sum), "routed_add"), run(ops->hc_read(*device, p, a), "hc_read after a sum"); };
    const auto one = [&] { a.sum = &sum, run(ops->hc_read(*device, p, a), "hc_read with a sum"); };
    for (const float* gate : {static_cast<const float*>(nullptr), static_cast<const float*>(dev(randn(all)))}) {
        sum.gate = gate;
        std::vector<std::vector<float>> got[2];
        for (const int i : {0, 1}) {
            put(dR, R), put(acc, out);
            i == 0 ? two() : one();
            got[i] = {fetch(dR, all * D), fetch(a.mixed, all * N), fetch(a.lo, all * LR), fetch(a.rs, all * hc), fetch(a.inject_out, all * hc)};
        }
        for (size_t o = 0; o < got[0].size(); ++o) bits("hc_read with the last sum" + std::string(gate != nullptr ? " and the gate" : "") + ", output " + std::to_string(o), got[1][o], got[0][o]);
    }
    sum.gate = nullptr;
    // the next read of the same rows, behind a block's output of its own
    ext::HcReadArgs b = a;
    b.sum = nullptr, b.bo_prev = dev(randn(all * N)), b.inj_prev = dev(randn(all * hc)), b.mixed = dev_zero<float>(all * N);
    const float* const kept_inject = a.inj_prev;
    float* const kept = dev_zero<float>(all * N);
    const auto both_write = [&] { a.sum = &sum, a.kept = nullptr, b.bo_kept = b.inj_kept = nullptr, run(ops->hc_read(*device, p, a), "the first read"), run(ops->hc_read(*device, p, b), "the second read"); };
    const auto second_writes = [&] {
        a.sum = &sum, a.kept = kept, b.bo_kept = kept, b.inj_kept = kept_inject;
        run(ops->hc_read(*device, p, a), "a read that keeps its write"), run(ops->hc_read(*device, p, b), "a read with a kept write");
    };
    std::vector<std::vector<float>> got[2];
    for (const int i : {0, 1}) {
        put(dR, R), put(acc, out);
        i == 0 ? both_write() : second_writes();
        got[i] = {fetch(dR, all * D), fetch(a.mixed, all * N), fetch(b.mixed, all * N), fetch(b.lo, all * LR), fetch(b.rs, all * hc), fetch(b.inject_out, all * hc)};
    }
    for (size_t o = 0; o < got[0].size(); ++o) bits("two reads and one write, output " + std::to_string(o), got[1][o], got[0][o]);
    if (timed) {
        double a0 = micros(both_write, 60), b0 = micros(second_writes, 60), b1 = micros(second_writes, 60), a1 = micros(both_write, 60);
        std::printf("  a layer's two reads of 2,048 rows: %.1f and %.1f us, with one write %.1f and %.1f\n", a0, a1, b0, b1);
        a.kept = nullptr;
        a0 = micros(two, 60), b0 = micros(one, 60), b1 = micros(one, 60), a1 = micros(two, 60);
        std::printf("  a sum of %zu outputs and the read of 2,048 rows: %.1f and %.1f us, in one %.1f and %.1f\n", n, a0, a1, b0, b1);
    }
    ext::cuda::prompt_arithmetic(false);
    free_all();
    (void) ops->prompt_products(*device, {});   // its decoded weights are known by their addresses
}

/// The hyper-connections' products of a long prompt on the FP16 tensor cores.
void test_prompt_hc_cores() {
    if (!core::device_tensor_cores()) return;
    ext::PromptProductsArgs sizes{2048, 2048, 2560};
    sizes.dense8 = sizes.hc_cores = true;
    if (!ops->prompt_products(*device, sizes).ok()) return;
    test_prompt_hc(true, true);
    bench_prompt_hc("FP16 rows on the tensor cores");
    test_prompt_hc(true, true, true);
    bench_prompt_hc("FP16 rows and BF16 weights on the tensor cores", 512, false, true);
    sizes.hc_cores = false;
    if (ops->prompt_products(*device, sizes).ok()) bench_prompt_hc("FP32", 512, false, true);
}

/// A long prompt's products with BF16 matrices on the FP16 tensor cores: few outputs (the inputs divided among blocks)
/// and many, against FP32.
void test_prompt_bf16_cores() {
    if (!core::device_tensor_cores()) return;
    const int rows = 130, wide = 512, cols = 2048;
    ext::PromptProductsArgs sizes{512, 4096, 2048};
    sizes.dense8 = sizes.bf16_cores = true;
    if (!ops->prompt_products(*device, sizes).ok()) return;
    for (const int outs : {32, 256, 500, 2048}) {
        inputs_of("prompt bf16 cores " + std::to_string(outs));
        const auto w = mat(QuantFormat::BF16, outs, cols);
        ext::LinearPlan p;
        p.weight = w->d, p.in_cols = cols, p.out_rows = outs;
        ext::LinearArgs a;
        a.x = dev(randn(static_cast<size_t>(wide) * cols)), a.out = dev_zero<float>(static_cast<size_t>(wide) * outs), a.stream = bstream(), a.rows = rows;
        const size_t n = static_cast<size_t>(rows) * outs;
        run(ops->linear(*device, p, a), "linear with a BF16 matrix");
        const std::vector<float> want = fetch(a.out, n);
        ext::cuda::prompt_arithmetic(true);
        run(ops->linear(*device, p, a), "prompt linear with a BF16 matrix");
        const std::vector<float> got = fetch(a.out, n);
        const std::string name = "prompt linear BF16 " + std::to_string(outs) + "x" + std::to_string(cols);
        check(got != want, name + " took the tensor cores");
        compare_rounded(name, got, want, 1e-6, 2e-3);
        a.rows = 3;
        run(ops->linear(*device, p, a), "fewer prompt rows");
        same(name, fetch(a.out, static_cast<size_t>(3) * outs), std::vector<float>(got.begin(), got.begin() + 3 * outs));
        a.rows = wide;
        double us[2];
        for (const bool on : {true, false}) {
            ext::cuda::prompt_arithmetic(on);
            us[on] = micros([&] { ops->linear(*device, p, a); }, 10);
        }
        std::printf("  bench %s rows %d: %9.1f us on the tensor cores, %9.1f us in FP32\n", name.c_str(), wide, us[1], us[0]);
        free_all();
    }
}

/// The recurrence of a long prompt, in chunks of 16 rows on the FP16 tensor cores, against the row form on the same
/// products; rows fed in parts that end with a chunk leave the same bits.  `HK`, `HV`: key and value heads.
void test_prompt_gdn(int HK, int HV) {
    inputs_of("prompt gdn " + std::to_string(HV));
    const int rows = 150, N = 2048, S = 128, V = HV * S, C = (2 * HK + HV) * S, K = 4, most = 2048;
    const auto qkv = mat(QuantFormat::Q5_K, C, N), gate = mat(QuantFormat::Q5_K, V, N), out = mat(QuantFormat::Q8_0, N, V),
               al = mat(QuantFormat::BF16, HV, N), be = mat(QuantFormat::BF16, HV, N), conv = mat(QuantFormat::F32, C, K, 0.5f);
    std::vector<float> sa(static_cast<size_t>(HV));
    for (float& f : sa) f = -0.05f - 0.01f * static_cast<float>(rng() % 10);
    const std::vector<float> st0 = randn(static_cast<size_t>(S * HV * S + C * (K - 1)), 0.1f);
    ext::GdnPlan p;
    p.qkv = qkv->d, p.gate = gate->d, p.out = out->d, p.alpha = al->d, p.beta = be->d, p.conv = conv->d;
    p.norm_w = dev(randn(S)), p.dt_bias = dev(randn(static_cast<size_t>(HV))), p.ssm_a = dev(sa);
    p.n_embd = N, p.conv_channels = C, p.k_heads = HK, p.v_heads = HV, p.state_size = S, p.conv_kernel = K, p.eps = 1e-6f;
    const uint64_t sb = ext::gdn_scratch_bytes(most, C, HV, S);
    const size_t n = static_cast<size_t>(rows) * N;
    const float* x = dev(randn(n));
    float *y = dev_zero<float>(n), *state = dev(st0);
    void* scr = dev_zero<uint8_t>(sb);
    const auto feed = [&](int from, int count) {
        ext::GdnArgs a;
        a.x = x + static_cast<size_t>(from) * N, a.out = y + static_cast<size_t>(from) * N, a.state = state, a.rows = count;
        a.scratch = {scr, sb}, a.stream = bstream();
        run(ops->gdn_chunk(*device, p, a), "prompt gdn");
    };
    std::vector<float> ys[2], states[2];
    const std::string name = "prompt gdn " + std::to_string(HK) + " x " + std::to_string(HV) + " heads";
    for (const bool rowwise : {true, false}) {
        ext::PromptProductsArgs sizes{most, most, 2560};
        sizes.gdn_chunks = !rowwise;
        if (!ops->prompt_products(*device, sizes).ok()) {
            free_all();
            return;
        }
        ext::cuda::prompt_arithmetic(true);
        put(state, st0);
        feed(0, rows);
        ys[rowwise] = fetch(y, n), states[rowwise] = fetch(state, st0.size());
        if (!rowwise) {
            put(state, st0);
            feed(0, 64), feed(64, rows - 64);
            same(name, fetch(y, n), ys[0]);
            same(name + " state", fetch(state, st0.size()), states[0]);
        }
        {
            const int T = 512;
            const float* wide = dev(randn(static_cast<size_t>(T) * N));
            float* to = dev_zero<float>(static_cast<size_t>(T) * N);
            ext::GdnArgs a;
            a.x = wide, a.out = to, a.state = state, a.rows = T, a.scratch = {scr, sb}, a.stream = bstream();
            std::printf("  bench %s, %d rows, %s: %9.1f us\n", name.c_str(), T, rowwise ? "a row after the other" : "chunks of 16 where the card has the cores",
                        micros([&] { ops->gdn_chunk(*device, p, a); }, 10));
        }
        ext::cuda::prompt_arithmetic(false);
    }
    if (core::device_tensor_cores()) {
        // the state, q and k enter the products in FP16
        compare_rounded(name, ys[0], ys[1], 1e-7, 5e-3);
        compare_rounded(name + " state", states[0], states[1], 1e-7, 5e-3);
    } else {
        bits(name, ys[0], ys[1]);
        bits(name + " state", states[0], states[1]);
    }
    free_all();
}

/// What the dense stages of a long prompt share between their products, against the same products each on its own: the GDN's
/// and the shared expert's, whose operands stay in the scratch.  `first`, `second`: the formats of the two matrices that read
/// the same rows, whose rounding is made once where they round alike.
void test_prompt_stages(QuantFormat first, QuantFormat second, QuantFormat last, bool coarse) {
    const std::string name = std::string("prompt stages ") + backend::quant_format_name(first) + " " + backend::quant_format_name(second) + " " + backend::quant_format_name(last) + (coarse ? ", 8 bits" : ", 16 bits");
    inputs_of(name);
    const int rows = 150, N = 2048, S = 128, HK = 16, HV = 32, V = HV * S, C = (2 * HK + HV) * S, F = 512;
    ext::PromptProductsArgs sizes{512, 4096, V};   // the items make the activations large enough for BF16 products on the cores
    sizes.dense8 = coarse, sizes.gdn_chunks = sizes.bf16_cores = true;
    if (!ops->prompt_products(*device, sizes).ok()) return;
    ext::cuda::prompt_arithmetic(true);
    const float* const x = dev(randn(static_cast<size_t>(rows) * N));
    const auto alone = [&](const Mat& w, const float* from) {
        float* to = dev_zero<float>(static_cast<size_t>(rows) * static_cast<size_t>(w.d.rows));
        ext::LinearPlan p;
        p.weight = w.d, p.in_cols = static_cast<int>(w.d.cols), p.out_rows = static_cast<int>(w.d.rows);
        ext::LinearArgs a;
        a.x = from, a.out = to, a.rows = rows, a.stream = bstream();
        run(ops->linear(*device, p, a), "a product on its own");
        return fetch(to, static_cast<size_t>(rows) * static_cast<size_t>(w.d.rows));
    };
    {
        const auto qkv = mat(first, C, N), gate = mat(second, V, N), out = mat(last, N, V), al = mat(QuantFormat::BF16, HV, N), be = mat(QuantFormat::BF16, HV, N),
                   conv = mat(QuantFormat::F32, C, 4, 0.5f);
        ext::GdnPlan p;
        p.qkv = qkv->d, p.gate = gate->d, p.out = out->d, p.alpha = al->d, p.beta = be->d, p.conv = conv->d;
        p.norm_w = dev(randn(S)), p.dt_bias = dev(randn(HV)), p.ssm_a = dev(std::vector<float>(HV, -0.07f));
        p.n_embd = N, p.conv_channels = C, p.k_heads = HK, p.v_heads = HV, p.state_size = S, p.conv_kernel = 4, p.eps = 1e-6f;
        const uint64_t sb = ext::gdn_scratch_bytes(rows, C, HV, S);
        ext::GdnArgs a;
        float* const scr = reinterpret_cast<float*>(dev_zero<uint8_t>(sb));
        a.x = x, a.out = dev_zero<float>(static_cast<size_t>(rows) * N), a.state = dev(randn(static_cast<size_t>(S * HV * S + C * 3), 0.1f)), a.rows = rows;
        a.scratch = {scr, sb}, a.stream = bstream();
        run(ops->gdn_chunk(*device, p, a), "gdn of a prompt");
        const float* const z = scr + static_cast<size_t>(rows) * C;
        bits(name + ", gdn gate", fetch(z, static_cast<size_t>(rows) * V), alone(*gate, x));
        const float* const alpha = z + 2 * static_cast<size_t>(rows) * V;
        bits(name + ", gdn alpha", fetch(alpha, static_cast<size_t>(rows) * HV), alone(*al, x));
        bits(name + ", gdn beta", fetch(alpha + static_cast<size_t>(rows) * HV, static_cast<size_t>(rows) * HV), alone(*be, x));
        ext::detail::MatView av, bv;
        std::string why;
        check(ext::detail::make_plan_view(p.alpha, av, why, "alpha") && ext::detail::make_plan_view(p.beta, bv, why, "beta"), "views of the gates");
        float *const a2 = dev_zero<float>(static_cast<size_t>(rows) * HV), *const b2 = dev_zero<float>(static_cast<size_t>(rows) * HV);
        check(ext::cuda::prompt_bf16_two(stream, av, bv, x, a2, b2, rows) == (coarse && core::device_tensor_cores()), name + ": the gates share a launch on the cores alone");
        // with 8-bit codes the last step writes them in place of its FP32 rows, so the scratch still has what it read
        float* const y = dev(fetch(z + static_cast<size_t>(rows) * V, static_cast<size_t>(rows) * V));
        if (coarse) ext::cuda::gdn_close(stream, y, z, p.norm_w, static_cast<int64_t>(rows) * HV, p.gate_silu, p.eps);
        bits(name + ", gdn out", fetch(a.out, static_cast<size_t>(rows) * N), alone(*out, y));
    }
    {
        const auto gate = mat(first, F, N), up = mat(second, F, N), down = mat(last, N, F), gv = mat(QuantFormat::BF16, 1, N);
        ext::SharedExpertGatedPlan p;
        p.gate = gate->d, p.up = up->d, p.down = down->d, p.gate_vec = gv->d, p.n_embd = N, p.n_ff = F;
        const uint64_t sb = ext::shared_expert_scratch_bytes(rows, F);
        ext::SharedExpertGatedArgs a;
        float* const scr = reinterpret_cast<float*>(dev_zero<uint8_t>(sb));
        a.x = x, a.out = dev_zero<float>(static_cast<size_t>(rows) * N), a.gate = dev_zero<float>(rows), a.rows = rows, a.scratch = {scr, sb}, a.stream = bstream();
        run(ops->shared_expert_gated(*device, p, a), "shared expert of a prompt");
        const float* const u = scr + static_cast<size_t>(rows) * F;
        bits(name + ", shared up", fetch(u, static_cast<size_t>(rows) * F), alone(*up, x));
        float* const h = dev(fetch(scr, static_cast<size_t>(rows) * F));
        if (coarse) ext::cuda::swiglu(stream, h, u, static_cast<int64_t>(rows) * F);
        bits(name + ", shared down", fetch(a.out, static_cast<size_t>(rows) * N), alone(*down, h));
    }
    ext::cuda::prompt_arithmetic(false);
    free_all();
}

/// The rows two stages round as they compute them, against the stage in FP32 and quantize() behind it: the same bytes.  Groups
/// of zeros, of an infinite value, of a NaN, and of values so small or so large that their scale leaves FP32's or FP16's range.
/// `timed`: at a long piece's size, with the times and the bytes' hashes.
void test_rounded_in_place(bool timed) {
    namespace mmq = basalt::prefill::mmq;
    constexpr int kHeads = 32, kHead = 128;
    inputs_of("rounded in place");
    const float norm_eps = 1e-6f;
    const auto bytes = [](const void* p, size_t n) {
        std::vector<float> v(n / 4);
        cu(cudaMemcpy(v.data(), p, n, cudaMemcpyDeviceToHost), "readback");
        return v;
    };
    const auto compare_bytes = [&](const std::string& what, size_t n, void* apart, void* joined, const std::function<void()>& two, const std::function<bool()>& one) {
        for (void* p : {apart, joined}) cu(cudaMemset(p, 0x55, n), "fill");
        two();
        check(one(), what + " is rounded in place");
        cu(cudaStreamSynchronize(stream), what.c_str());
        const std::vector<float> a = bytes(apart, n), b = bytes(joined, n);
        check(std::memcmp(a.data(), b.data(), n) == 0, what + ": the bytes of two launches");
        if (!timed) return;
        const double before = micros(two, 100), now = micros([&] { (void) one(); }, 100);
        std::printf("  bench %s: %8.1f us in two launches, %8.1f us in one, bytes %016llx %016llx\n", what.c_str(), before, now, static_cast<unsigned long long>(hash_of({a})),
                    static_cast<unsigned long long>(hash_of({b})));
    };
    /// values of a normal distribution; where not timed, every third group of 32 is an odd one
    const auto values = [&](size_t n) {
        std::vector<float> v = randn(n);
        const float odd[] = {0.0f, -84.0f, -86.5f, -88.0f, -95.0f, -200.0f, 1e6f, 3e7f, 1e12f, 1e-20f, 1e-37f, 1e-42f};
        if (!timed)
            for (size_t g = 0; g + 32 <= n; g += 96) {
                const size_t kind = rng() % (std::size(odd) + 3);
                if (kind < std::size(odd))
                    for (size_t i = g; i < g + 32; ++i) v[i] = odd[kind] * (1.0f + 0.01f * static_cast<float>(i - g));
                else v[g + rng() % 32] = kind == std::size(odd) ? INFINITY : kind == std::size(odd) + 1 ? -INFINITY : NAN;
            }
        return v;
    };
    for (const QuantFormat f : {QuantFormat::Q8_0, QuantFormat::Q5_K})   // scales alone, and with sums
        for (const int rows : timed ? std::vector<int>{2048} : std::vector<int>{1, 3, 130}) {
            const int type = static_cast<int>(f);
            const std::string size = std::string(" ") + backend::quant_format_name(f) + ", " + std::to_string(rows) + " rows";
            for (const bool silu : {true, false}) {
                const size_t n = static_cast<size_t>(rows) * kHeads * kHead, packed = mmq::q8_bytes(rows, kHeads * kHead);
                const std::vector<float> y = values(n);
                float *const from = dev(y), *const closed = dev(y);
                const float *const z = dev(values(n)), *const norm = dev(randn(kHead));
                void *const apart = dev_zero<uint8_t>(packed), *const joined = dev_zero<uint8_t>(packed);
                compare_bytes("rounded gdn close" + std::string(silu ? ", silu" : ", sigmoid") + size, packed, apart, joined,
                              [&] {
                                  ext::cuda::gdn_close(stream, closed, z, norm, static_cast<int64_t>(rows) * kHeads, silu, norm_eps);
                                  mmq::quantize(closed, nullptr, apart, type, kHeads * kHead, kHeads * kHead, rows, stream);
                              },
                              [&] { return mmq::quantize_gated_norm(from, z, norm, joined, type, rows, kHeads, silu, norm_eps, stream); });
                free_all();
            }
            for (const int F : {512, 768}) {   // the second is no multiple of the codes' 512
                const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(F), packed = mmq::q8_bytes(rows, F);
                const std::vector<float> g = values(n);
                float *const from = dev(g), *const gated = dev(g);
                const float* const up = dev(values(n));
                void *const apart = dev_zero<uint8_t>(packed), *const joined = dev_zero<uint8_t>(packed);
                compare_bytes("rounded swiglu of " + std::to_string(F) + size, packed, apart, joined,
                              [&] {
                                  ext::cuda::swiglu(stream, gated, up, static_cast<int64_t>(n));
                                  mmq::quantize(gated, nullptr, apart, type, F, F, rows, stream);
                              },
                              [&] { return mmq::quantize_swiglu(from, up, joined, type, rows, F, stream); });
                free_all();
            }
        }
    check(!mmq::quantize_swiglu(nullptr, nullptr, nullptr, static_cast<int>(QuantFormat::Q2_K), 1, 512, stream), "Q2_K's groups of 64 values are left to quantize()");
}

/// Two BF16 matrices of few outputs in one launch on the tensor cores against a launch for each: the same bits.
void test_prompt_bf16_two(bool timed) {
    if (!core::device_tensor_cores()) return;
    ext::PromptProductsArgs sizes{2048, 4096, 4096};
    sizes.dense8 = sizes.bf16_cores = true;
    if (!ops->prompt_products(*device, sizes).ok()) return;
    ext::cuda::prompt_arithmetic(true);
    const int N = 2048;
    for (const int outs : timed ? std::vector<int>{32} : std::vector<int>{32, 24, 1})
        for (const int rows : timed ? std::vector<int>{2048} : std::vector<int>{1, 130, 512}) {
            inputs_of("prompt bf16 two " + std::to_string(outs) + " " + std::to_string(rows));
            const auto w = mat(QuantFormat::BF16, outs, N), w2 = mat(QuantFormat::BF16, outs, N);
            const float* const x = dev(randn(static_cast<size_t>(rows) * N));
            const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(outs);
            float* out[4];   // each alone, then the two together, with a row more that must stay as it was
            for (float*& p : out) p = dev(std::vector<float>(n + 64, 7.0f));
            ext::detail::MatView a, b;
            std::string why;
            check(ext::detail::make_plan_view(w->d, a, why, "first") && ext::detail::make_plan_view(w2->d, b, why, "second"), "views of the matrices");
            const auto apart = [&] { ext::cuda::prompt_bf16_product(stream, a, x, out[0], rows), ext::cuda::prompt_bf16_product(stream, b, x, out[1], rows); };
            const auto together = [&] { return ext::cuda::prompt_bf16_two(stream, a, b, x, out[2], out[3], rows); };
            apart();
            check(together(), "two BF16 matrices of few outputs take one launch");
            cu(cudaStreamSynchronize(stream), "two BF16 matrices");
            const std::string name = "two BF16 matrices of " + std::to_string(outs) + " outputs, " + std::to_string(rows) + " rows";
            const std::vector<float> want[2] = {fetch(out[0], n + 64), fetch(out[1], n + 64)}, got[2] = {fetch(out[2], n + 64), fetch(out[3], n + 64)};
            check(want[0] != want[1], name + " differ");
            for (int i = 0; i < 2; ++i) bits(name + ", matrix " + std::to_string(i), got[i], want[i]);
            if (timed) {
                const double before = micros(apart, 100), now = micros([&] { (void) together(); }, 100);
                std::printf("  bench %s: %8.1f us in two launches, %8.1f us in one, bits %016llx %016llx\n", name.c_str(), before, now,
                            static_cast<unsigned long long>(hash_of({want[0], want[1]})), static_cast<unsigned long long>(hash_of({got[0], got[1]})));
            }
            free_all();
        }
    const auto wide = mat(QuantFormat::BF16, 48, N);
    ext::detail::MatView v;
    std::string why;
    check(ext::detail::make_plan_view(wide->d, v, why, "wide") && !ext::cuda::prompt_bf16_two(stream, v, v, dev_zero<float>(N), nullptr, nullptr, 1), "matrices that fill more than half a tile keep a launch each");
    ext::cuda::prompt_arithmetic(false);
    free_all();
}

void test_prompt_stages() {
    for (const bool coarse : {false, true}) {
        test_prompt_stages(QuantFormat::Q5_K, QuantFormat::Q5_K, QuantFormat::Q5_K, coarse);
        test_prompt_stages(QuantFormat::IQ4_XS, QuantFormat::Q8_0, QuantFormat::Q6_K, coarse);   // two formats that round alike
        test_prompt_stages(QuantFormat::Q5_K, QuantFormat::Q8_0, QuantFormat::IQ4_XS, coarse);   // and two that do not
    }
    test_rounded_in_place(false);
    test_prompt_bf16_two(false);
}

/// A sparse layer's five products of one input, each with a rounding of its own and with the first one's.
void bench_products_of_one_input() {
    const int rows = 2048, cols = 2048;
    ext::PromptProductsArgs sizes{rows, rows, 2560};
    sizes.dense8 = true;
    if (!ops->prompt_products(*device, sizes).ok()) return;
    std::vector<ext::LinearPlan> plans;
    for (const int outs : {2048, 512, 512, 128, 128}) {
        ext::LinearPlan p;
        p.weight = mat(QuantFormat::Q8_0, outs, cols)->d, p.in_cols = cols, p.out_rows = outs;
        plans.push_back(p);
    }
    ext::LinearArgs a;
    a.x = dev(randn(static_cast<size_t>(rows) * cols)), a.out = dev_zero<float>(static_cast<size_t>(rows) * 2048), a.rows = rows, a.stream = bstream();
    const auto all = [&](bool one) {
        for (size_t i = 0; i < plans.size(); ++i) {
            a.before = one && i > 0 ? &plans[i - 1] : nullptr;
            run(ops->linear(*device, plans[i], a), "a product of a sparse layer");
        }
    };
    ext::cuda::prompt_arithmetic(true);
    const double a0 = micros([&] { all(false); }, 60), b0 = micros([&] { all(true); }, 60), b1 = micros([&] { all(true); }, 60), a1 = micros([&] { all(false); }, 60);
    ext::cuda::prompt_arithmetic(false);
    std::printf("  five products of 2,048 rows: %.1f and %.1f us, with one rounding %.1f and %.1f\n", a0, a1, b0, b1);
}

void test_prompt_products(bool coarse) {
    const int rows = 130, cols = 2048, outs = 256, most = 2048;
    const bool covered = 10 * device->caps().cc_major + device->caps().cc_minor >= basalt::prefill::mmq::kLeastCc;
    ext::PromptProductsArgs sizes{most, most, 2560};
    sizes.dense8 = coarse;
    const backend::Result ready = ops->prompt_products(*device, sizes);
    check(ready.ok() == covered, "prompt products exist where the card has the instructions");
    if (!ready.ok()) {
        std::printf("  prompt products: %s\n", ready.message.c_str());
        return;
    }
    for (const QuantFormat f : {QuantFormat::Q8_0, QuantFormat::Q4_K, QuantFormat::Q5_K, QuantFormat::Q6_K, QuantFormat::IQ2_XXS,
                                QuantFormat::IQ2_XS, QuantFormat::IQ2_S, QuantFormat::IQ3_XXS, QuantFormat::IQ3_S,
                                QuantFormat::IQ4_NL, QuantFormat::IQ4_XS, QuantFormat::Q2_0, QuantFormat::Q3_K, QuantFormat::Q4_0,
                                QuantFormat::Q4_1, QuantFormat::Q5_0, QuantFormat::Q5_1}) {
        inputs_of(std::string("prompt product ") + backend::quant_format_name(f));
        const auto w = mat(f, outs, cols);
        const std::vector<float> x = randn(static_cast<size_t>(rows * cols));
        std::vector<float> want(static_cast<size_t>(rows * outs));
        check(host::linear(w->h, x.data(), want.data(), rows).ok(), "host linear");
        ext::LinearPlan p;
        p.weight = w->d;
        p.in_cols = cols;
        p.out_rows = outs;
        ext::LinearArgs a;
        a.x = dev(x);
        a.out = dev_zero<float>(want.size());
        a.stream = bstream();
        a.rows = rows;
        ext::cuda::prompt_arithmetic(true);
        run(ops->linear(*device, p, a), "prompt linear");
        const std::string name = std::string("prompt linear ") + backend::quant_format_name(f);
        std::vector<float> all = fetch(a.out, want.size());
        // 8-bit codes with a scale per 32 values: about 5e-3 of the rms on these rows. 16-bit codes: Q4_K and Q5_K tiles hold
        // the weights' scales in FP16, which bounds them; the others are at the rounding
        if (coarse) compare_rounded(name, all, want, 2e-3, 1e-2);
        else compare_rounded(name, all, want, 5e-6, f == QuantFormat::Q4_K || f == QuantFormat::Q5_K ? 1e-3 : 1e-4);
        for (const int few : {ext::kFewRows + 7, 1}) {
            a.rows = few;
            run(ops->linear(*device, p, a), "fewer prompt rows");
            all.resize(static_cast<size_t>(few * outs));
            same(name, fetch(a.out, all.size()), all);
        }
        a.rows = rows;
        // another matrix over the same rows, which takes their rounding where its format has the same
        for (const QuantFormat g : {f, QuantFormat::Q8_0, QuantFormat::Q5_K}) {
            const auto other = mat(g, outs, cols);
            ext::LinearPlan q = p;
            q.weight = other->d;
            ext::LinearArgs b = a;
            b.out = dev_zero<float>(want.size());
            run(ops->linear(*device, q, b), "another product");
            const std::vector<float> alone = fetch(b.out, want.size());
            run(ops->linear(*device, p, a), "prompt linear");
            b.before = &p;
            put(b.out, std::vector<float>(want.size(), 0.0f));
            run(ops->linear(*device, q, b), "a product behind another");
            same(name + " and " + backend::quant_format_name(g) + " behind it", fetch(b.out, want.size()), alone);
        }
        ext::cuda::prompt_arithmetic(false);
        run(ops->linear(*device, p, a), "linear out of the prompt arithmetic");
        compare(name + " off", fetch(a.out, want.size()), want, 2e-5);
        free_all();
    }
    test_prompt_hc(coarse);
    bench_prompt_hc(coarse ? "8-bit codes" : "16-bit codes");
    for (const QuantFormat f : {QuantFormat::Q8_0, QuantFormat::BF16}) test_ple(2048, f, true, coarse);
    std::vector<ExpertShape> shapes = with_every_type({{QuantFormat::IQ4_XS, QuantFormat::Q4_K, 2048, 512}, {QuantFormat::IQ2_XXS, QuantFormat::Q2_0, 2560, 640},
        {QuantFormat::IQ2_XS, QuantFormat::IQ4_NL, 2560, 640}, {QuantFormat::IQ2_S, QuantFormat::Q2_0, 2560, 640},
        {QuantFormat::IQ3_XXS, QuantFormat::IQ4_NL, 2560, 640}, {QuantFormat::IQ3_S, QuantFormat::Q2_0, 2560, 640},
        {QuantFormat::NVFP4, QuantFormat::NVFP4, 2560, 640}},
        "prompt experts", [](QuantFormat f) { return ext::cuda::prompt_experts_cover({f, f, 2048, 512}, core::device_tensor_cores()); });   // the others run as in test_routed_experts
    // gate rows of another type: with the up rows' rounded input, and with their own
    for (const QuantFormat gate : {QuantFormat::IQ1_M, QuantFormat::IQ1_S}) shapes.push_back({QuantFormat::IQ2_XS, QuantFormat::IQ2_XXS, 2048, 512, gate});
    shapes.push_back({QuantFormat::IQ4_XS, QuantFormat::Q4_K, 2048, 512, QuantFormat::Q5_K});
    if (core::device_tensor_cores())   // MXFP8 rows and integer products in one expert
        shapes.insert(shapes.end(), {{QuantFormat::MXFP8, QuantFormat::MXFP8, 2560, 640}, {QuantFormat::MXFP8, QuantFormat::Q8_0, 2048, 512}, {QuantFormat::IQ4_XS, QuantFormat::MXFP8, 2048, 512}});
    for (const ExpertShape& sh : shapes) {
        const int n_expert = 7, top_k = 2;
        inputs_of(std::string("prompt experts ") + backend::quant_format_name(sh.gate()) + " " + backend::quant_format_name(sh.gu) + " " + backend::quant_format_name(sh.down) + " " + std::to_string(sh.N));
        const int64_t up_at = oldgpu_test::row_bytes(sh.gate(), sh.N) * sh.F, gb = up_at + oldgpu_test::row_bytes(sh.gu, sh.N) * sh.F, db = oldgpu_test::row_bytes(sh.down, sh.F) * sh.N;
        const int64_t step = gb + db + 256;   // zeros after each down matrix
        std::vector<uint8_t> blobs(static_cast<size_t>(step * n_expert));
        for (int e = 0; e < n_expert; ++e) {
            const auto g = expert_rows(sh.gu, 2 * sh.F, sh.N), d = expert_rows(sh.down, sh.N, sh.F);
            std::memcpy(blobs.data() + e * step, sh.gate() == sh.gu ? g.data() : expert_rows(sh.gate(), sh.F, sh.N).data(), static_cast<size_t>(up_at));
            std::memcpy(blobs.data() + e * step + up_at, g.data() + (g.size() - static_cast<size_t>(gb - up_at)), static_cast<size_t>(gb - up_at));
            std::memcpy(blobs.data() + e * step + gb, d.data(), static_cast<size_t>(db));
            expert_tail(sh, e, blobs.data() + e * step + gb + db);
        }
        const std::vector<float> x = randn(static_cast<size_t>(rows * sh.N), 0.05f);   // Q4_K and Q5_K hold the sum of 32 hidden values in FP16
        std::vector<int32_t> ids(rows * top_k);
        for (int r = 0; r < rows; ++r) {   // one expert with a single row, one with none
            ids[static_cast<size_t>(2 * r)] = r % 3;
            ids[static_cast<size_t>(2 * r + 1)] = r == 0 ? 5 : 3 + (r % 11 == 0);
        }
        backend::CpuExpertPlan cp;
        cp.n_embd = sh.N;
        cp.n_ff = sh.F;
        cp.n_expert = n_expert;
        cp.gate_up_fmt = sh.gu, cp.gate_fmt = sh.other;
        cp.down_fmt = sh.down;
        cp.gate_up_weights = blobs.data();
        cp.down_weights = blobs.data() + gb;
        cp.scale_tail = sh.gu == QuantFormat::NVFP4;
        cp.gate_up_expert_stride = cp.down_expert_stride = step;
        cp.gated = true;
        std::vector<float> slots(ids.size() * static_cast<size_t>(sh.N));
        backend::CpuExpertArgs ca;
        ca.plan = &cp;
        ca.x = x.data();
        ca.slot_out = slots.data();
        ca.rows = rows;
        ca.ids = ids.data();
        ca.top_k = top_k;
        check(backend::common::run_cpu_expert(ca, "test").ok(), "cpu experts run");

        const uint8_t* dblobs = dev(blobs);
        std::vector<int32_t> item_rows, bounds{0};
        std::vector<const void*> gate_up, up, down;
        std::vector<float> want;
        int64_t max_rows = 0;
        for (int e = 0; e < n_expert; ++e) {
            for (size_t i = 0; i < ids.size(); ++i)
                if (ids[i] == e) {
                    item_rows.push_back(static_cast<int32_t>(i) / top_k);
                    want.insert(want.end(), slots.begin() + static_cast<int64_t>(i) * sh.N, slots.begin() + static_cast<int64_t>(i + 1) * sh.N);
                }
            const auto end = static_cast<int32_t>(item_rows.size());
            if (end == bounds.back()) continue;
            max_rows = std::max<int64_t>(max_rows, end - bounds.back());
            bounds.push_back(end);
            gate_up.push_back(dblobs + e * step);
            up.push_back(dblobs + e * step + up_at);
            down.push_back(dblobs + e * step + gb);
        }
        ext::PromptExpertsArgs a;
        a.x = dev(x);
        a.rows = dev(item_rows);
        a.bounds = dev(bounds);
        a.gate_up = dev(gate_up);
        a.up = dev(up);
        a.down = dev(down);
        a.out = dev_zero<float>(want.size());
        a.n_experts = static_cast<int>(gate_up.size());
        a.n_items = static_cast<int64_t>(item_rows.size());
        a.max_rows = max_rows;
        a.scratch.bytes = item_rows.size() * 2 * static_cast<size_t>(sh.F) * sizeof(float);
        a.scratch.data = dev_zero<uint8_t>(a.scratch.bytes);
        a.stream = bstream();
        /// Gives `to` the parts of `n` experts from `e` on, whose items begin at bounds[e].
        const auto with_parts = [&](ext::PromptExpertsArgs& to, int e, int n) {
            std::vector<int32_t> b;
            for (int i = 0; i <= n; ++i) b.push_back(bounds[static_cast<size_t>(e + i)] - bounds[static_cast<size_t>(e)]);
            for (const auto& [w, parts] : {std::pair{&gate_up, &to.gate_up_parts}, std::pair{&down, &to.down_parts}}) {
                std::vector<backend::mx::Part> cut(static_cast<size_t>(b.back() / backend::mx::Part::kMostRows + n));
                const auto of = backend::mx::order_parts(w->data() + e, b.data(), n, cut.data());
                std::copy(of.begin(), of.end(), to.parts);
                *parts = dev(cut);
            }
        };
        with_parts(a, 0, a.n_experts);
        const ext::RoutedExpertsPlan p{sh.gu, sh.down, sh.N, sh.F, sh.other};
        run(ops->prompt_experts(*device, p, a), "prompt_experts");
        const std::string name = std::string("prompt experts ") + (p.mixed() ? backend::quant_format_name(sh.other) + std::string("+") : "") + backend::quant_format_name(sh.gu) + "/" + backend::quant_format_name(sh.down);
        const std::vector<float> all = fetch(a.out, want.size());
        compare_rounded(name, all, want, sh.gu == QuantFormat::MXFP8 && sh.down == QuantFormat::MXFP8 ? 1e-4 : 1e-3, 0.03);   // FP16 rounds less than 8 bits
        for (int e = 0; e < a.n_experts; ++e) {   // each expert in a launch of its own
            ext::PromptExpertsArgs one = a;
            const int from = bounds[static_cast<size_t>(e)], n = bounds[static_cast<size_t>(e) + 1] - from;
            one.rows = a.rows + from;
            one.bounds = dev(std::vector<int32_t>{0, n});
            one.gate_up = a.gate_up + e;
            one.up = a.up + e;
            one.down = a.down + e;
            one.out = a.out + static_cast<int64_t>(from) * sh.N;
            one.n_experts = 1;
            one.n_items = one.max_rows = n;
            with_parts(one, e, 1);
            run(ops->prompt_experts(*device, p, one), "prompt_experts alone");
        }
        same(name, fetch(a.out, want.size()), all);
        if (sh.gu != QuantFormat::MXFP8) {   // the rows rounded once, then copied for each item
            ext::PromptExpertsArgs once = a;
            void* rounded = dev_zero<uint8_t>(prefill::mmq::q8_bytes(rows, sh.N));
            prefill::mmq::quantize(a.x, nullptr, rounded, static_cast<int>(p.gate()), sh.N, sh.N, rows, stream);
            if (!p.mixed()) once.x = nullptr;
            once.rounded = rounded, once.x_rows = rows, once.out = dev_zero<float>(want.size());
            run(ops->prompt_experts(*device, p, once), "prompt_experts of rounded rows");
            same(name + ", rounded once", fetch(once.out, want.size()), all);
        }
        const double us = micros([&] { ops->prompt_experts(*device, p, a); }, 20);
        std::printf("  bench %-32s %4zu items %8.1f us\n", name.c_str(), item_rows.size(), us);
        free_all();
    }
    const struct { QuantFormat f; int wide, cols; } dense[] = {{QuantFormat::Q5_K, 8192, 2048}, {QuantFormat::Q5_K, 4096, 2048}, {QuantFormat::Q5_K, 2048, 4096},
                                                                {QuantFormat::Q8_0, 2048, 2048}, {QuantFormat::Q8_0, 256, 8192}, {QuantFormat::Q6_K, 8192, 256},
                                                                {QuantFormat::Q8_0, 8192, 2048}, {QuantFormat::IQ4_XS, 8192, 2048}};
    for (const auto& [f, wide, cols] : dense) {
        const int n = 512;
        inputs_of(std::string("wide prompt product ") + backend::quant_format_name(f) + " " + std::to_string(wide) + " " + std::to_string(cols));
        const auto w = mat(f, wide, cols);
        ext::LinearPlan p;
        p.weight = w->d;
        p.in_cols = cols;
        p.out_rows = wide;
        ext::LinearArgs a;
        a.x = dev(randn(static_cast<size_t>(n) * cols));
        a.out = dev_zero<float>(static_cast<size_t>(n) * wide);
        a.rows = n;
        a.stream = bstream();
        double us[2];
        for (const bool on : {true, false}) {
            ext::cuda::prompt_arithmetic(on);
            us[on] = micros([&] { ops->linear(*device, p, a); }, 10);
        }
        std::printf("  bench prompt linear %-7s %dx%d rows %d, %d-bit codes: %9.1f us, without prompt products %9.1f us\n",
                    backend::quant_format_name(f), wide, cols, n, coarse ? 8 : 16, us[1], us[0]);
        free_all();
    }
}

/// A long chunk's launch of experts, IQ4_XS gate/up and Q4_K down of 2048 x 512, its rows drawn from 8,192 that are rounded once: the time of each step.
void bench_prompt_experts() {
    namespace mmq = basalt::prefill::mmq;
    constexpr int kRows = 8192, N = 2048, F = 512;
    constexpr int gu_type = static_cast<int>(QuantFormat::IQ4_XS), down_type = static_cast<int>(QuantFormat::Q4_K);
    const std::vector<int> a{1, 17, 63, 64, 65, 127, 128, 129, 190, 256, 300, 480, 700, 1576};
    std::vector<int> twice = a;
    twice.insert(twice.end(), a.begin(), a.end());
    const std::pair<const char*, std::vector<int>> cases[] = {
        {"4,096 items in 14 experts", a}, {"8,192 items in 28 experts", twice},
        {"8,192 items in 40 experts", {1,   3,   9,   17,  33,  40,  63,  64,  65,  70,  90,  100, 110, 127, 128, 129, 140, 150, 160, 170,
                                       180, 190, 200, 210, 220, 230, 240, 250, 256, 260, 280, 300, 320, 340, 360, 400, 480, 560, 700, 547}},
        {"4,096 items in 16 experts of 256", std::vector<int>(16, 256)}};
    ext::PromptProductsArgs sizes{2048, kRows, N};
    sizes.dense8 = true;
    if (!ops->prompt_products(*device, sizes).ok()) return;
    inputs_of("prompt experts bench");
    std::vector<const void*> gate_up(40), down(40);
    for (size_t e = 0; e < gate_up.size(); ++e) gate_up[e] = dev(expert_rows(QuantFormat::IQ4_XS, 2 * F, N)), down[e] = dev(expert_rows(QuantFormat::Q4_K, N, F));
    void *const rounded = dev_zero<uint8_t>(mmq::q8_bytes(kRows, N)), *const codes = dev_zero<uint8_t>(mmq::q8_bytes(kRows, N));
    mmq::quantize(dev(randn(static_cast<size_t>(kRows) * N, 0.05f)), nullptr, rounded, gu_type, N, N, kRows, stream);
    float *const gu = dev_zero<float>(static_cast<size_t>(kRows) * 2 * F), *const out = dev_zero<float>(static_cast<size_t>(kRows) * N);
    int32_t* const own = dev_zero<int32_t>(kRows);
    mmq::iota(own, kRows, stream);
    mmq::Context context;
    for (const auto& [name, counts] : cases) {
        std::vector<int32_t> rows, bounds{0}, all(kRows);
        std::iota(all.begin(), all.end(), 0);
        for (const int n : counts) {
            std::vector<int32_t> some;
            std::sample(all.begin(), all.end(), std::back_inserter(some), n, rng);
            rows.insert(rows.end(), some.begin(), some.end());
            bounds.push_back(static_cast<int32_t>(rows.size()));
        }
        const auto items = static_cast<int64_t>(rows.size());
        ext::PromptExpertsArgs args;
        args.rounded = rounded, args.x_rows = kRows;
        args.rows = dev(rows), args.bounds = dev(bounds), args.gate_up = dev(gate_up), args.down = dev(down), args.out = out;
        args.n_experts = static_cast<int>(counts.size()), args.n_items = items, args.max_rows = *std::max_element(counts.begin(), counts.end());
        args.scratch = {gu, static_cast<size_t>(items) * 2 * F * sizeof(float)};
        args.stream = bstream();
        mmq::Product p;
        p.n = args.n_experts, p.xq = codes, p.bounds = args.bounds, p.ids = own, p.total_rows = items, p.max_rows = args.max_rows;
        const auto product = [&](int type, int w_rows, int w_cols, const void* const* w, float* dst) {
            p.type = type, p.w_rows = w_rows, p.w_cols = w_cols, p.expert_bytes = mmq::matrix_bytes(type, w_rows, w_cols), p.w_ptrs = w, p.dst = dst, p.ld_dst = w_rows;
            context.run(p, stream);
        };
        const auto time = [&](const char* what, const std::function<void()>& f) { std::printf("  %-34s %-12s %8.1f us\n", name, what, micros(f, 60)); };
        time("gather", [&] { mmq::gather_q8(rounded, kRows, args.rows, codes, items, N, stream); });
        time("gate/up", [&] { product(gu_type, 2 * F, N, args.gate_up, gu); });
        time("SwiGLU", [&] { mmq::swiglu_clamped_quantize(gu, nullptr, codes, down_type, items, F, 0.0f, stream, nullptr, true); });
        time("down", [&] { product(down_type, N, F, args.down, out); });
        time("whole", [&] { run(ops->prompt_experts(*device, {QuantFormat::IQ4_XS, QuantFormat::Q4_K, N, F}, args), "prompt_experts"); });
        for (const size_t calls : {size_t{2}, size_t{3}}) {   // the same experts in several launches
            if (items <= 4096) break;
            std::vector<ext::PromptExpertsArgs> parts;
            for (size_t c = 0, e = 0; c < calls; ++c) {
                const size_t from = e;
                while (e < counts.size() && (c + 1 == calls || bounds[e + 1] * static_cast<int64_t>(calls) <= items * static_cast<int64_t>(c + 1))) ++e;
                std::vector<int32_t> own_bounds;
                for (size_t k = from; k <= e; ++k) own_bounds.push_back(bounds[k] - bounds[from]);
                ext::PromptExpertsArgs& a = parts.emplace_back(args);
                a.rows += bounds[from], a.bounds = dev(own_bounds), a.gate_up += from, a.down += from, a.out += static_cast<int64_t>(bounds[from]) * N;
                a.n_experts = static_cast<int>(e - from), a.n_items = bounds[e] - bounds[from], a.max_rows = *std::max_element(counts.begin() + static_cast<std::ptrdiff_t>(from), counts.begin() + static_cast<std::ptrdiff_t>(e));
            }
            time(calls == 2 ? "in two" : "in three", [&] { for (const auto& a : parts) run(ops->prompt_experts(*device, {QuantFormat::IQ4_XS, QuantFormat::Q4_K, N, F}, a), "prompt_experts"); });
        }
    }
    free_all();
}

ext::RowProduct product(const Mat& m, const float* x, float* out, int tokens = 1, ext::RowPost post = ext::RowPost::Plain) {
    ext::RowProduct p;
    p.data = m.d.data;
    p.fmt = m.h.fmt;
    p.row_bytes = m.d.row_bytes;
    p.rows = static_cast<int>(m.d.rows);
    p.cols = static_cast<int>(m.d.cols);
    p.x = x;
    p.out = out;
    p.post = post;
    p.tokens = tokens;
    p.x_stride = p.cols;
    p.out_stride = post == ext::RowPost::HcMix ? p.rows / 4 : p.rows;
    p.aux_stride = p.rows;
    return p;
}

void products(const std::vector<ext::RowProduct>& p) {
    run(ops->row_products(*device, {p.data(), static_cast<int>(p.size()), bstream()}), "row_products");
}

std::string tokens_name(int T) { return " tokens " + std::to_string(T); }

/// The steps for a few tokens against the batched ops, bit for bit.  Token k reads row (k + 1) % T.
struct DenseShape {
    QuantFormat f;
    int rows, cols;
};
void test_row_products(const std::vector<DenseShape>& shapes) {
    inputs_of("row products of " + std::to_string(shapes.size()) + " shapes");
    std::vector<std::unique_ptr<Mat>> ms;
    for (const auto& s : shapes) ms.push_back(mat(s.f, s.rows, s.cols));
    const auto linear = [&](const Mat& m, const float* x, int T) {
        ext::LinearPlan p;
        p.weight = m.d;
        p.in_cols = m.d.cols;
        p.out_rows = m.d.rows;
        ext::LinearArgs a;
        a.x = x;
        a.out = dev_zero<float>(static_cast<size_t>(T * m.d.rows));
        a.rows = T;
        a.stream = bstream();
        run(ops->linear(*device, p, a), "linear");
        return fetch(a.out, static_cast<size_t>(T * m.d.rows));
    };
    for (int T = 1; T <= ext::kRowTokens + 1; ++T) {   // the last round mixes token counts in one launch
        inputs_of("row products" + tokens_name(T));
        std::vector<ext::RowProduct> ps;
        std::vector<std::vector<float>> want;
        for (size_t i = 0; i < ms.size(); ++i) {
            const int n = T <= ext::kRowTokens ? T : 1 + static_cast<int>(i % ext::kRowTokens);
            const int cols = static_cast<int>(ms[i]->d.cols);
            const std::vector<float> x = randn(static_cast<size_t>(n * cols));
            std::vector<float> turned(x.end() - cols, x.end());
            turned.insert(turned.end(), x.begin(), x.end() - cols);
            want.push_back(linear(*ms[i], dev(x), n));
            ps.push_back(product(*ms[i], dev(turned), dev_zero<float>(want.back().size()), n));
            for (int k = 0; k < n; ++k) ps.back().token[k] = static_cast<uint8_t>((k + 1) % n);
        }
        products(ps);
        for (size_t i = 0; i < ps.size(); ++i)
            bits(std::string("row product ") + backend::quant_format_name(ps[i].fmt) + tokens_name(ps[i].tokens),
                 fetch(ps[i].out, want[i].size()), want[i]);
        std::vector<ext::RowProduct> narrow;   // a launch of short rows alone takes its own path
        std::vector<size_t> of;
        for (size_t i = 0; i < ps.size(); ++i)
            if (ps[i].cols <= 512) narrow.push_back(ps[i]), narrow.back().out = dev_zero<float>(want[i].size()), of.push_back(i);
        products(narrow);
        for (size_t i = 0; i < of.size(); ++i)
            bits(std::string("short row product ") + backend::quant_format_name(narrow[i].fmt) + tokens_name(narrow[i].tokens),
                 fetch(narrow[i].out, want[of[i]].size()), want[of[i]]);
        std::vector<ext::RowProduct> long_q8;   // so does a launch of long Q8_0 rows alone before sm_70
        of.clear();
        for (size_t i = 0; i < ps.size(); ++i)
            if (ps[i].fmt == QuantFormat::Q8_0 && ps[i].cols >= 2048 && ps[i].cols % 256 == 0)
                long_q8.push_back(ps[i]), long_q8.back().out = dev_zero<float>(want[i].size()), of.push_back(i);
        products(long_q8);
        for (size_t i = 0; i < of.size(); ++i)
            bits(std::string("long Q8_0 row product alone") + tokens_name(long_q8[i].tokens), fetch(long_q8[i].out, want[of[i]].size()), want[of[i]]);
        ext::RowProduct odd = ps[2];
        odd.cols = 45;
        check(!ops->row_products(*device, {&odd, 1, bstream()}).ok(), "row_products refuses a width that is not whole lanes");
        odd = ps[2];
        odd.tokens = ext::kRowTokens + 1;
        check(!ops->row_products(*device, {&odd, 1, bstream()}).ok(), "row_products refuses more tokens than it takes");
    }
    free_all();
}
void test_row_products() {
    test_row_products({
        {QuantFormat::F32, 70, 2048},     {QuantFormat::F16, 33, 2048},     {QuantFormat::BF16, 256, 8192},
        {QuantFormat::BF16, 4, 320},      {QuantFormat::Q8_0, 2048, 4096},  {QuantFormat::Q8_0, 1, 2560},
        {QuantFormat::Q4_K, 2048, 512},   {QuantFormat::Q5_K, 4096, 2048},  {QuantFormat::Q6_K, 8192, 256},
        {QuantFormat::IQ2_XXS, 1280, 2560}, {QuantFormat::IQ2_XS, 1280, 2560}, {QuantFormat::IQ2_S, 1280, 2560},
        {QuantFormat::IQ3_XXS, 1280, 2560}, {QuantFormat::IQ3_S, 1280, 2560}, {QuantFormat::IQ4_NL, 2560, 640},
        {QuantFormat::IQ4_XS, 1024, 2048}, {QuantFormat::Q2_0, 2560, 640},
        {QuantFormat::Q8_0, 128, 8192},   {QuantFormat::Q8_0, 256, 8192},   {QuantFormat::Q8_0, 512, 2048},
        {QuantFormat::Q8_0, 600, 2080}});   // rows of an odd number of blocks, every other one off a word
    // the types with a kernel of their own, one of the others in the same launch
    test_row_products({{QuantFormat::Q3_K, 2048, 512}, {QuantFormat::Q4_0, 2560, 640}, {QuantFormat::Q4_1, 1280, 2560}, {QuantFormat::Q5_0, 2560, 640},
                       {QuantFormat::Q5_1, 1024, 2048}, {QuantFormat::Q3_K, 640, 2560}, {QuantFormat::Q5_0, 100, 2080}, {QuantFormat::Q8_0, 2048, 4096}});
}

/// The read as one launch against its steps, for the shapes of the released files and one that takes the steps: with and without inject,
/// after a mixer and after experts, and over again, as the launch leaves its counts for the next.
void test_row_hc_read() {
    inputs_of("row hc read");
    ext::RowHcReadTurns turns{dev_zero<ext::RowHcReadCounts>(2), 0, false};
    const struct { QuantFormat down, up; int N, LR; bool as_bf16, released; } shapes[] = {
        {QuantFormat::Q8_0, QuantFormat::Q6_K, 2048, 256, true, true}, {QuantFormat::BF16, QuantFormat::BF16, 2560, 320, false, true},
        {QuantFormat::Q8_0, QuantFormat::Q8_0, 2048, 256, true, true}, {QuantFormat::BF16, QuantFormat::BF16, 2048, 256, false, false}};
    for (const auto& h : shapes) {
        const int hc = 4, D = hc * h.N;
        const std::string kind = std::string(backend::quant_format_name(h.up)) + " " + std::to_string(D);
        const auto down = mat(h.down, h.LR, D), up = mat(h.up, D, h.LR), inj = mat(h.down, hc, D);
        const size_t n = static_cast<size_t>(h.N);
        const float *norm = dev(randn(static_cast<size_t>(D))), *bo = dev(randn(n)), *prev = dev(randn(hc)), *shared = dev(randn(n)), *gate = dev(randn(1));
        const float* slots = dev(randn(3 * n));
        for (int T = 1; T <= ext::kRowTokens; ++T)
            for (int round = 0; round < 8; ++round) {
                inputs_of("row hc read " + kind + tokens_name(T) + " round " + std::to_string(round));
                const bool experts = (round & 1) != 0, inject = (round & 2) == 0;
                const size_t TD = static_cast<size_t>(T * D), TN = static_cast<size_t>(T) * n, TL = static_cast<size_t>(T * h.LR), TH = static_cast<size_t>(T * hc);
                const std::vector<float> R = randn(TD);
                std::vector<float> got[2][3];
                for (int way = 0; way < 2; ++way) {
                    float *r = dev(R), *xn = dev_zero<float>(TD), *lo = dev_zero<float>(TL), *io = dev_zero<float>(TH), *mixed = dev_zero<float>(TN);
                    ext::RowHcOpenArgs o[ext::kRowTokens];
                    for (int t = 0; t < T; ++t) {
                        o[t].R = r + t * D, o[t].inj = prev, o[t].norm = norm, o[t].xn = xn + t * D;
                        o[t].hc = hc, o[t].n_embd = h.N, o[t].eps = 1e-6f, o[t].stream = bstream();
                        if (!experts) o[t].bo = bo;
                        else o[t].n_slots = 3, o[t].shared = shared, o[t].shared_gate = gate;
                        for (int k = 0; k < o[t].n_slots; ++k) o[t].slots[k] = slots + static_cast<size_t>(k) * n, o[t].weights[k] = 0.3f * static_cast<float>(k + 1);
                    }
                    ext::RowHcReadArgs a;
                    a.open = o, a.tokens = T;
                    a.down = product(*down, xn, lo, T, ext::RowPost::ScaledSilu), a.up = product(*up, lo, mixed, T, ext::RowPost::HcMix);
                    a.down.scale = a.up.scale = 1.0f / hc, a.up.aux = xn;
                    if (inject) a.inject = product(*inj, xn, io, T);
                    a.down.as_bf16 = a.inject.as_bf16 = a.up.as_bf16 = h.as_bf16, a.turns = &turns, turns.alone = (round & 4) != 0;
                    if (way == 0) {
                        run(ops->row_hc_open(*device, o, T), "row_hc_open");
                        products(inject ? std::vector<ext::RowProduct>{a.down, a.inject} : std::vector<ext::RowProduct>{a.down});
                        products({a.up});
                    } else {
                        const bool one = h.released && device->caps().cc_major >= 7 && (T == 1 || T >= 4 || h.up != QuantFormat::BF16);
                        check(ext::cuda::row_hc_read_in_one(*device, a) == one, "row hc read " + kind + (one ? " is" : " is not") + " one launch");
                        run(ops->row_hc_read(*device, a), "row_hc_read");
                    }
                    got[way][0] = fetch(r, TD), got[way][1] = fetch(io, TH), got[way][2] = fetch(mixed, TN);
                }
                const char* what[] = {"residual", "inject", "mixed"};
                for (int k = 0; k < 3; ++k)
                    bits("row hc read " + kind + " " + what[k] + tokens_name(T) + " round " + std::to_string(round), got[1][k], got[0][k]);
            }
        for (const bool one : {false, true}) {
            std::printf("  bench row hc read %-10s %s, us by tokens:", kind.c_str(), one ? "as the op takes it" : "by its steps");
            for (int T = 1; T <= ext::kRowTokens; ++T) {
                const size_t TD = static_cast<size_t>(T * D), TN = static_cast<size_t>(T) * n;
                float *r = dev(randn(TD)), *xn = dev_zero<float>(TD), *lo = dev_zero<float>(static_cast<size_t>(T * h.LR)), *io = dev_zero<float>(static_cast<size_t>(T * hc)), *mixed = dev_zero<float>(TN);
                ext::RowHcOpenArgs o[ext::kRowTokens];
                for (int t = 0; t < T; ++t) {
                    o[t].R = r + t * D, o[t].bo = bo, o[t].inj = prev, o[t].norm = norm, o[t].xn = xn + t * D;
                    o[t].hc = hc, o[t].n_embd = h.N, o[t].eps = 1e-6f, o[t].stream = bstream();
                }
                ext::RowHcReadArgs a;
                a.open = o, a.tokens = T, a.turns = one ? &turns : nullptr, turns.alone = true;
                a.down = product(*down, xn, lo, T, ext::RowPost::ScaledSilu), a.up = product(*up, lo, mixed, T, ext::RowPost::HcMix), a.inject = product(*inj, xn, io, T);
                a.down.scale = a.up.scale = 1.0f / hc, a.up.aux = xn, a.down.as_bf16 = a.inject.as_bf16 = a.up.as_bf16 = h.as_bf16;
                std::printf(" %.1f", micros([&] { if (!ops->row_hc_read(*device, a).ok()) check(false, "row_hc_read runs"); }, 200));
            }
            std::printf("\n");
        }
    }
    free_all();
}

/// Reads of several streams at once: each stream runs a chain of reads whose every output goes into the next one's residual, so
/// that a wrong bit in any of them stays.  Against the same chains by the steps, a stream after the other.  The first stream
/// has its reads' work given out by block number, the last one takes the steps, and long launches of a further stream run between.
void test_row_hc_read_of_streams() {
    inputs_of("row hc read of streams");
    {
        basalt::oldgpu::OneOnCard first, second;
        check(first.take(0) && !second.take(0) && second.take(1) && first.take(0), "one holder has a card's place");
        first.leave();
        check(second.take(0) && !first.take(0) && first.take(1), "a place left is free again");
    }
    if (device->caps().cc_major < 7) return;
    constexpr int kChains = 4, hc = 4;
    const struct { QuantFormat down, up; int N, LR; bool as_bf16; } shapes[] = {{QuantFormat::Q8_0, QuantFormat::Q6_K, 2048, 256, true}, {QuantFormat::Q8_0, QuantFormat::Q8_0, 2048, 256, true},
                                                                                {QuantFormat::BF16, QuantFormat::BF16, 2560, 320, false}};
    for (const int T : {1, 4, ext::kRowTokens})
    for (const auto& h : shapes) {
        const int D = hc * h.N, kReads = T == 1 ? 4000 : 1000;
        const std::string name = std::string("row hc read ") + backend::quant_format_name(h.up) + tokens_name(T);
        inputs_of(name + " of streams");
        const auto down = mat(h.down, h.LR, D), up = mat(h.up, D, h.LR), inj = mat(h.down, hc, D);
        const float* norm = dev(randn(static_cast<size_t>(D)));
        struct Chain {
            float *R, *mixed, *io, *xn, *lo;
            cudaStream_t on;
            ext::RowHcReadTurns turns;
        };
        const auto read = [&](Chain& c, bool one) {
            const backend::Stream on = backend::Stream::from_native(reinterpret_cast<void*>(c.on));
            ext::RowHcOpenArgs o[ext::kRowTokens];
            for (int t = 0; t < T; ++t) {
                o[t].R = c.R + t * D, o[t].bo = c.mixed + t * h.N, o[t].inj = c.io + t * hc, o[t].norm = norm, o[t].xn = c.xn + t * D;
                o[t].hc = hc, o[t].n_embd = h.N, o[t].eps = 1e-6f, o[t].stream = on;
            }
            ext::RowHcReadArgs a;
            a.open = o, a.tokens = T, a.turns = one ? &c.turns : nullptr;
            a.down = product(*down, c.xn, c.lo, T, ext::RowPost::ScaledSilu), a.inject = product(*inj, c.xn, c.io, T);
            a.up = product(*up, c.lo, c.mixed, T, ext::RowPost::HcMix);
            a.down.scale = a.up.scale = 1.0f / hc, a.up.aux = c.xn;
            a.down.as_bf16 = a.inject.as_bf16 = a.up.as_bf16 = h.as_bf16;
            if (ext::cuda::row_hc_read_in_one(*device, a) != one || !ops->row_hc_read(*device, a).ok()) check(false, name + " of a chain runs");
        };
        std::vector<Chain> chains[2];
        for (int k = 0; k < kChains; ++k) {
            const std::vector<float> R = randn(static_cast<size_t>(T * D)), mixed = randn(static_cast<size_t>(T * h.N)), io = randn(static_cast<size_t>(T * hc));
            for (int way = 0; way < 2; ++way) {
                Chain c{dev(R), dev(mixed), dev(io), dev_zero<float>(static_cast<size_t>(T * D)), dev_zero<float>(static_cast<size_t>(T * h.LR)), stream, {}};
                if (way == 1) cu(cudaStreamCreate(&c.on), "stream"), c.turns.card = dev_zero<ext::RowHcReadCounts>(2), c.turns.alone = k == 0;
                chains[way].push_back(c);
            }
        }
        for (Chain& c : chains[0])
            for (int i = 0; i < kReads; ++i) read(c, false);
        cu(cudaStreamSynchronize(stream), "chains by the steps");
        cudaStream_t beside = nullptr;
        cu(cudaStreamCreate(&beside), "stream");
        ext::LinearPlan long_plan;
        long_plan.weight = up->d, long_plan.in_cols = h.LR, long_plan.out_rows = D;
        ext::LinearArgs long_args;
        long_args.x = dev(randn(static_cast<size_t>(64 * h.LR))), long_args.out = dev_zero<float>(static_cast<size_t>(64 * D)), long_args.rows = 64;
        long_args.stream = backend::Stream::from_native(reinterpret_cast<void*>(beside));
        for (int i = 0; i < kReads; ++i) {
            for (Chain& c : chains[1]) read(c, &c != &chains[1].back());
            if (i % 20 == 0) check(ops->linear(*device, long_plan, long_args).ok(), "a long launch beside the reads runs");
        }
        cu(cudaStreamSynchronize(beside), "launches beside the chains"), cu(cudaStreamDestroy(beside), "stream");
        for (Chain& c : chains[1]) cu(cudaStreamSynchronize(c.on), "chains at once"), cu(cudaStreamDestroy(c.on), "stream");
        for (int k = 0; k < kChains; ++k) {
            const Chain &c = chains[1][k], &w = chains[0][k];
            const std::vector<float> R = fetch(w.R, static_cast<size_t>(T * D));
            check(std::all_of(R.begin(), R.end(), [](float v) { return std::isfinite(v); }), name + " of a chain stays finite");
            bits(name + " of streams at once, residual", fetch(c.R, R.size()), R);
            bits(name + " of streams at once, mixed", fetch(c.mixed, static_cast<size_t>(T * h.N)), fetch(w.mixed, static_cast<size_t>(T * h.N)));
        }
        Chain one = chains[1][0];
        one.on = stream;
        for (const bool alone : {true, false}) {
            one.turns.alone = alone;
            std::printf("  bench %s in one launch%s: %.2f us\n", name.c_str(), alone ? ", by number" : "", micros([&] { read(one, true); }, 4000));
        }
        free_all();
    }
}

/// One token's products alone in a launch and those of one format together, which have kernels of their own before sm_70, against
/// a launch of two tokens, which has none but for long Q8_0 rows (test_row_products holds those to linear's bits).
void test_row_products_of_one_format() {
    inputs_of("row products of one format");
    const auto first_of_two = [](ext::RowProduct p, size_t n) {
        p.tokens = 2, p.token[0] = p.token[1] = 0, p.x_stride = 0;
        p.out = dev_zero<float>(2 * n);
        products({p});
        return fetch(p.out, n);
    };
    const struct { QuantFormat f; int rows, cols; } shapes[] = {
        {QuantFormat::F32, 70, 2048},    {QuantFormat::BF16, 256, 2048}, {QuantFormat::Q8_0, 1, 2560},   {QuantFormat::Q8_0, 256, 8192},
        {QuantFormat::BF16, 3, 2048},    {QuantFormat::BF16, 2048, 512}, {QuantFormat::Q8_0, 4112, 2048}, {QuantFormat::Q6_K, 12288, 2048}, {QuantFormat::BF16, 300, 2080},
        {QuantFormat::Q8_0, 1022, 2048}, {QuantFormat::Q8_0, 2048, 512}, {QuantFormat::Q8_0, 600, 2080}, {QuantFormat::Q6_K, 8192, 256},
        {QuantFormat::Q6_K, 510, 2048},  {QuantFormat::Q5_K, 4096, 2048}, {QuantFormat::Q5_K, 300, 256}, {QuantFormat::Q4_K, 2048, 512},
        {QuantFormat::Q4_K, 70, 256}};
    std::vector<std::unique_ptr<Mat>> ms;
    std::vector<ext::RowProduct> all;
    std::vector<std::vector<float>> want;
    for (const auto& s : shapes) {
        ms.push_back(mat(s.f, s.rows, s.cols));
        const float* x = dev(randn(static_cast<size_t>(s.cols)));
        const size_t n = static_cast<size_t>(s.rows);
        for (const ext::RowPost post : {ext::RowPost::Plain, ext::RowPost::ScaledSilu})
            for (const bool round : {false, true}) {
                if (round && !ext::rounds_to_bf16(s.f)) continue;
                ext::RowProduct p = product(*ms.back(), x, dev_zero<float>(n), 1, post);
                p.scale = 0.25f, p.as_bf16 = round;
                want.push_back(first_of_two(p, n));
                products({p});
                bits(std::string("row product alone ") + backend::quant_format_name(s.f) + (round ? " as bf16" : ""), fetch(p.out, n), want.back());
                p.out = dev_zero<float>(n);
                all.push_back(p);
            }
    }
    const auto together = [&](const std::string& what, const auto& take) {
        std::vector<ext::RowProduct> some;
        std::vector<size_t> of;
        for (size_t i = 0; i < all.size() && some.size() < 20; ++i)
            if (take(all[i])) some.push_back(all[i]), of.push_back(i);
        for (size_t i = 0; i < some.size(); ++i) some[i].out = dev_zero<float>(want[of[i]].size());
        products(some);
        for (size_t i = 0; i < some.size(); ++i) bits("row products of " + what, fetch(some[i].out, want[of[i]].size()), want[of[i]]);
    };
    const auto long_q8 = [](const ext::RowProduct& p) { return p.fmt == QuantFormat::Q8_0 && p.cols >= 2048 && p.cols % 256 == 0 && p.rows <= 4096; };
    const auto output_q6 = [](const ext::RowProduct& p) { return p.fmt == QuantFormat::Q6_K && p.rows >= 12288 && !p.as_bf16; };
    together("long Q8_0 rows alone", long_q8);
    together("Q6_K output matrices alone", output_q6);
    together("long Q8_0 rows and Q6_K output matrices", [&](const ext::RowProduct& p) { return long_q8(p) || output_q6(p); });
    for (const QuantFormat f : {QuantFormat::F32, QuantFormat::BF16, QuantFormat::Q8_0, QuantFormat::Q6_K, QuantFormat::Q5_K, QuantFormat::Q4_K})
        for (const bool round : {false, true})   // the format's products, and the long Q8_0 rows beside them
            together(backend::quant_format_name(f), [&](const ext::RowProduct& p) { return (p.fmt == f && p.as_bf16 == round) || long_q8(p); });
    free_all();
    for (const QuantFormat f : {QuantFormat::BF16, QuantFormat::Q8_0, QuantFormat::Q6_K, QuantFormat::Q5_K, QuantFormat::Q4_K}) {
        const auto m = mat(f, 8192, 256), wide = mat(f, 256, 2048), taps = mat(QuantFormat::F32, 256, 4, 0.5f);
        ext::RowProduct p = product(*m, dev(randn(256)), dev_zero<float>(2048), 1, ext::RowPost::HcMix);
        p.aux = dev(randn(8192)), p.scale = 0.25f;
        const std::vector<float> mixed = first_of_two(p, 2048);
        products({p});
        bits(std::string("row product mixed alone ") + backend::quant_format_name(f), fetch(p.out, 2048), mixed);
        const std::vector<float> before = randn(256 * 3);
        ext::RowProduct c = product(*wide, dev(randn(2048)), dev_zero<float>(256), 1, ext::RowPost::GdnConv);
        c.aux = static_cast<const float*>(taps->d.data), c.state = dev(before), c.state_out = dev_zero<float>(256 * 3);
        const std::vector<float> convolved = first_of_two(c, 256);
        ext::RowProduct plain = c;
        plain.post = ext::RowPost::Plain, plain.out = dev_zero<float>(256);
        products({plain});
        const std::vector<float> now = fetch(plain.out, 256);
        std::vector<float> after;
        for (size_t r = 0; r < 256; ++r) after.insert(after.end(), {before[3 * r + 1], before[3 * r + 2], now[r]});
        products({c});
        bits(std::string("row product convolved alone ") + backend::quant_format_name(f), fetch(c.out, 256), convolved);
        bits(std::string("its history ") + backend::quant_format_name(f), fetch(c.state_out, after.size()), after);
        free_all();
    }
}

/// `f`: the formats of down, up and inject; `round`: their HcPlan::as_bf16.
void test_row_hc(const QuantFormat (&f)[3], bool round) {
    inputs_of(std::string("row hc ") + backend::quant_format_name(f[1]));
    const int hc = 4, N = 2048, LR = 256, D = hc * N;
    const auto norm = mat(QuantFormat::F32, hc, N, 1.0f), down = mat(f[0], LR, D), up = mat(f[1], D, LR), inj = mat(f[2], hc, D);
    for (int T = 1; T <= ext::kRowTokens; ++T) {
        inputs_of("row hc" + tokens_name(T));
        const size_t TD = static_cast<size_t>(T * D), TN = static_cast<size_t>(T * N), TH = static_cast<size_t>(T * hc);
        const std::vector<float> R = randn(TD), before = randn(TH);
        const float *bo = dev(randn(TN)), *prev = dev(before);
        ext::HcPlan p;
        p.norm = norm->d, p.down = down->d, p.up = up->d, p.inject = inj->d;
        p.hc = hc, p.n_embd = N, p.hc_lr = LR, p.eps = 1e-6f, p.as_bf16 = round;
        const uint64_t sb = ext::hc_scratch_bytes(T, hc, N);
        float *R0 = dev(R), *R1 = dev(R), *m0 = dev_zero<float>(TN), *m1 = dev_zero<float>(TN), *i0 = dev_zero<float>(TH),
              *i1 = dev_zero<float>(TH), *xn = dev_zero<float>(TD), *lo = dev_zero<float>(static_cast<size_t>(T * LR));
        ext::HcWriteArgs w;
        w.R = R0, w.bo = bo, w.inj = prev, w.rows = T, w.hc = hc, w.n_embd = N, w.stream = bstream();
        run(ops->hc_write(*device, w), "hc_write");
        ext::HcReadArgs a;
        a.R = R0, a.mixed = m0, a.lo = dev_zero<float>(static_cast<size_t>(T * LR)), a.rs = dev_zero<float>(TH);
        a.inject_out = i0, a.rows = T, a.scratch = {dev_zero<uint8_t>(sb), sb}, a.stream = bstream();
        run(ops->hc_read(*device, p, a), "hc_read");

        std::vector<ext::RowHcOpenArgs> o(static_cast<size_t>(T));
        for (int t = 0; t < T; ++t) {
            ext::RowHcOpenArgs& q = o[static_cast<size_t>(t)];
            q.R = R1 + t * D, q.bo = bo + t * N, q.inj = prev + t * hc, q.xn = xn + t * D;
            q.norm = static_cast<const float*>(norm->d.data);
            q.hc = hc, q.n_embd = N, q.eps = p.eps, q.stream = bstream();
        }
        run(ops->row_hc_open(*device, o.data(), T), "row_hc_open");
        auto pd = product(*down, xn, lo, T, ext::RowPost::ScaledSilu);
        pd.scale = 1.0f / hc;
        auto pi = product(*inj, xn, i1, T);
        pd.as_bf16 = pi.as_bf16 = round;
        products({pd, pi});
        auto pu = product(*up, lo, m1, T, ext::RowPost::HcMix);
        pu.scale = 1.0f / hc, pu.aux = xn, pu.as_bf16 = round;
        products({pu});
        bits("row hc residual" + tokens_name(T), fetch(R1, TD), fetch(R0, TD));
        bits("row hc inject" + tokens_name(T), fetch(i1, TH), fetch(i0, TH));
        bits("row hc mixed" + tokens_name(T), fetch(m1, TN), fetch(m0, TN));
    }
    free_all();
}

/// `few`: the format of alpha and beta.
void test_row_gdn(QuantFormat few) {
    inputs_of(std::string("row gdn ") + backend::quant_format_name(few));
    const int N = 2048, S = 128, HK = 16, HV = 32, V = HV * S, C = (2 * HK + HV) * S, K = 4, M = ext::kRowTokens;
    const auto qkv = mat(QuantFormat::Q5_K, C, N), gate = mat(QuantFormat::Q5_K, V, N), out = mat(QuantFormat::Q8_0, N, V),
               al = mat(few, HV, N), be = mat(few, HV, N), conv = mat(QuantFormat::F32, C, K, 0.5f);
    std::vector<float> sa(HV);
    for (float& f : sa) f = -0.05f - 0.01f * static_cast<float>(rng() % 10);
    const std::vector<float> st0 = randn(static_cast<size_t>(S * HV * S + C * (K - 1)), 0.1f);
    ext::GdnPlan p;
    p.qkv = qkv->d, p.gate = gate->d, p.out = out->d, p.alpha = al->d, p.beta = be->d, p.conv = conv->d;
    p.norm_w = dev(randn(S)), p.dt_bias = dev(randn(HV)), p.ssm_a = dev(sa);
    p.n_embd = N, p.conv_channels = C, p.k_heads = HK, p.v_heads = HV, p.state_size = S, p.conv_kernel = K, p.eps = 1e-6f;
    const uint64_t sb = ext::gdn_scratch_bytes(M, C, HV, S);
    const auto rows = [&](int n) { return dev_zero<float>(static_cast<size_t>(M * n)); };
    float *s0 = dev(st0), *s1 = dev(st0), *s2 = dev(st0), *h2 = rows(C), *raw = rows(C), *raw2 = rows(C), *y0 = rows(N), *y1 = rows(N), *h = rows(C), *z = rows(V), *a0 = rows(HV), *b0 = rows(HV),
          *y = rows(V);
    void* scr = dev_zero<uint8_t>(sb);
    for (const bool silu : {false, true})
        for (int T = 1; T <= M; ++T) {
            p.gate_silu = silu;
            inputs_of(std::string(silu ? "row gdn silu" : "row gdn") + tokens_name(T));
            const float* x = dev(randn(static_cast<size_t>(T * N)));
            ext::GdnArgs a;
            a.x = x, a.out = y0, a.state = s0, a.rows = T, a.scratch = {scr, sb}, a.stream = bstream();
            run(ops->gdn_step(*device, p, a), "gdn_step");
            auto in = product(*qkv, x, h, T, ext::RowPost::GdnConv);
            in.aux = static_cast<const float*>(conv->d.data), in.state = s1 + S * HV * S, in.raw = raw;
            products({in, product(*gate, x, z, T), product(*al, x, a0, T), product(*be, x, b0, T)});
            // the same in two steps, the sums first, in place and with a copy of them
            float* const sums = T % 2 != 0 ? h2 : raw2;
            products({product(*qkv, x, sums, T)});
            auto rest = in;
            rest.data = nullptr, rest.x = sums, rest.x_stride = rest.out_stride, rest.out = h2, rest.state = s2 + S * HV * S, rest.raw = T % 2 != 0 ? nullptr : raw2;
            products({rest});
            bits("row gdn convolution of sums" + tokens_name(T), fetch(h2, static_cast<size_t>(T * C)), fetch(h, static_cast<size_t>(T * C)));
            bits("row gdn history of sums" + tokens_name(T), fetch(s2 + S * HV * S, static_cast<size_t>(C * (K - 1))), fetch(s1 + S * HV * S, static_cast<size_t>(C * (K - 1))));
            if (T % 2 == 0) bits("row gdn sums" + tokens_name(T), fetch(raw2, static_cast<size_t>(T * C)), fetch(raw, static_cast<size_t>(T * C)));
            run(ops->row_gdn(*device, p, {h, z, a0, b0, s1, y, bstream(), T}), "row_gdn");
            products({product(*out, y, y1, T)});
            const size_t n = static_cast<size_t>(T * N);
            bits("row gdn out" + tokens_name(T), fetch(y1, n), fetch(y0, n));
            bits("row gdn state" + tokens_name(T), fetch(s1, st0.size()), fetch(s0, st0.size()));
        }
    free_all();
}

/// A window cut short leaves what the kept tokens alone would have.
void test_row_keep() {
    inputs_of("row keep");
    const int N = 2048, S = 128, HK = 16, HV = 32, V = HV * S, C = (2 * HK + HV) * S, K = 4, M = ext::kRowTokens, L = 3;
    const auto qkv = mat(QuantFormat::Q5_K, C, N), conv = mat(QuantFormat::F32, C, K, 0.5f);
    const int64_t SB = S * V + C * (K - 1), LOG = 2 * M * (C + HV);
    std::vector<ext::GdnPlan> plans(L);
    std::vector<const ext::GdnPlan*> at;
    for (ext::GdnPlan& p : plans) {
        p.norm_w = dev(randn(S)), p.dt_bias = dev(randn(HV)), p.ssm_a = dev(std::vector<float>(HV, -0.05f));
        p.conv_channels = C, p.k_heads = HK, p.v_heads = HV, p.state_size = S, p.conv_kernel = K, p.eps = 1e-6f;
        at.push_back(&p);
    }
    const float *x = dev(randn(static_cast<size_t>(M * N))), *z = dev(randn(static_cast<size_t>(M * V)));
    float *before = dev(randn(static_cast<size_t>(L * SB), 0.1f)), *after = dev_zero<float>(static_cast<size_t>(L * SB)),
          *log = dev(randn(static_cast<size_t>(L * LOG))), *y = dev_zero<float>(static_cast<size_t>(M * V));
    // T tokens of layer l, into the log and `to`
    const auto window = [&](int l, int T, float* to) {
        float *h = log + l * LOG, *raw = h + M * C, *alpha = raw + M * C, *beta = alpha + M * HV, *from = before + l * SB;
        auto in = product(*qkv, x, h, T, ext::RowPost::GdnConv);
        in.aux = static_cast<const float*>(conv->d.data), in.state = from + S * V, in.state_out = to + S * V, in.raw = raw;
        products({in});
        run(ops->row_gdn(*device, plans[static_cast<size_t>(l)], {h, z, alpha, beta, from, y, bstream(), T, to}), "row_gdn");
    };
    for (int T = 2; T <= M; ++T)
        for (int kept = 1; kept < T; ++kept) {
            std::vector<float> want;
            for (int l = 0; l < L; ++l) {
                window(l, kept, after + l * SB);
                const std::vector<float> one = fetch(after + l * SB, static_cast<size_t>(SB));
                want.insert(want.end(), one.begin(), one.end());
                window(l, T, after + l * SB);
            }
            ext::RowGdnKeepArgs a;
            a.plans = at.data(), a.layers = L, a.before = before, a.state = after, a.state_stride = SB, a.h = log, a.raw = log + M * C;
            a.alpha = a.raw + M * C, a.beta = a.alpha + M * HV, a.log_stride = LOG, a.kept = kept, a.stream = bstream();
            run(ops->row_gdn_keep(*device, a), "row_gdn_keep");
            bits("row gdn keep " + std::to_string(kept) + " of" + tokens_name(T), fetch(after, want.size()), want);
        }
    const int D = 700, H = 9;
    const std::vector<float> all = randn(static_cast<size_t>(D * (H + M)));
    const auto last = [&](int n) {   // the history after n tokens
        std::vector<float> v;
        for (int c = 0; c < D; ++c)
            for (int i = 0; i < H; ++i) v.push_back(all[static_cast<size_t>(c * (H + M) + n + i)]);
        return v;
    };
    for (int kept = 0; kept <= M; ++kept) {
        float* history = dev(last(M));
        run(ops->row_history_keep(*device, {dev(last(0)), history, D, H, M, kept, bstream()}), "row_history_keep");
        bits("row history keep " + std::to_string(kept), fetch(history, static_cast<size_t>(D * H)), last(kept));
    }
    free_all();
}

std::vector<ext::RowBest> fetch_best(const ext::RowBest* d, size_t n) {
    std::vector<float> raw = fetch(reinterpret_cast<const float*>(d), 2 * n);
    std::vector<ext::RowBest> h(n);
    std::memcpy(h.data(), raw.data(), n * sizeof(ext::RowBest));
    return h;
}

void test_row_best() {
    for (const int cols : {1, 4095, 24007, 248320}) {
        inputs_of("row best " + std::to_string(cols));
        std::vector<float> x = randn(static_cast<size_t>(4 * cols));
        const size_t n = static_cast<size_t>(cols);
        for (size_t i = 0; i < n; ++i) x[n + i] = -1.0f - std::fabs(x[n + i]);   // all negative
        x[2 * n + n / 3] = x[2 * n + n - 1] = 50.0f;                              // a tie
        ext::RowBest* best = dev_zero<ext::RowBest>(4);
        const float* d = dev(x);
        run(ops->row_best(*device, {d, best, 4, cols, bstream()}), "row_best");
        const std::vector<ext::RowBest> got = fetch_best(best, 4);
        bool ok = true;
        for (size_t r = 0; r < 4; ++r) {
            const auto from = x.begin() + static_cast<std::ptrdiff_t>(r * n);
            const auto at = std::max_element(from, from + cols);
            ok = ok && got[r].index == at - from && got[r].value == *at;
        }
        check(ok, "row best of " + std::to_string(cols));
        for (const float bad : {NAN, INFINITY, -INFINITY}) {
            x[n - 1] = bad;
            run(ops->row_best(*device, {dev(x), best, 2, cols, bstream()}), "row_best");
            const std::vector<ext::RowBest> two = fetch_best(best, 2);
            check(two[0].index == -1 && two[1].index >= 0, "row best flags a value that is not finite");
        }
        free_all();
    }
}

/// Experts, shared expert, routed sum and write.  Every expert serves a different set of the tokens.
/// The card's routes are the host's, bit for bit, in every row it does not leave to the host, and it leaves few.
void test_route_rows() {
    for (const auto& [n_expert, top_k] : {std::pair{256, 8}, std::pair{512, 16}, std::pair{256, 1}, std::pair{512, 32}}) {
        const int rows = 6000;
        inputs_of("route rows " + std::to_string(n_expert) + " " + std::to_string(top_k));
        std::vector<float> logits = randn(static_cast<size_t>(rows) * n_expert, 3.0f);
        const auto at = [&](int r, int e) -> float& { return logits[static_cast<size_t>(r) * n_expert + e]; };
        for (int r = 0; r < rows; r += 7) at(r, (r * 5 + 3) % n_expert) = at(r, r % n_expert);              // equal scores
        for (int r = 1; r < rows; r += 11)                                                                    // a wide span: some p tiny
            for (int e = 0; e < n_expert; ++e) at(r, e) *= 40.0f;
        for (int r = 2; r < rows; r += 13)                                                                    // all nearly equal
            for (int e = 0; e < n_expert; ++e) at(r, e) = 1.0f + 1e-7f * static_cast<float>((e * 37 + r) % 5);
        for (int e = 0; e < n_expert; ++e) at(3, e) = -2.5f;                                                   // all equal
        at(5, 9) = std::numeric_limits<float>::infinity();
        at(6, 1) = std::numeric_limits<float>::quiet_NaN();
        for (int i = 0; i < 8; ++i) at(4, 5 + 32 * i) = 30.0f + 0.37f * static_cast<float>((i * 3) % 8);          // the eight best with one lane
        // A plain row is the card's unless a further expert's score is in the band below the last one chosen, twice as wide as the
        // one in which the host looks again: at 512 experts and the top 32 that is one row in 2,400 of these (21 scores a unit there,
        // a band of 2e-5), at 256 and the top 8 one in 9,000.  Beyond those only a rounding too close to call marks a row: one in 10^5.
        const auto plain = [&](int r) {
            if (r <= 6 || r % 7 == 0 || r % 11 == 1 || r % 13 == 2) return false;
            std::vector<float> row(logits.begin() + static_cast<std::ptrdiff_t>(r) * n_expert, logits.begin() + static_cast<std::ptrdiff_t>(r + 1) * n_expert);
            std::sort(row.begin(), row.end(), std::greater<float>());
            const double top = row[0], least = row[static_cast<size_t>(top_k) - 1];
            const float near = static_cast<float>(least - 2e-6 * (1.0 + std::fabs(least) + top - least));
            return top_k == n_expert || row[static_cast<size_t>(top_k)] < near;
        };
        for (const bool renorm : {true, false}) {
            const size_t slots = static_cast<size_t>(rows) * top_k;
            std::vector<int32_t> ids(slots, -7);
            std::vector<float> w(slots, -7.0f);
            int32_t* d_ids = dev(ids);
            float* d_w = dev(w);
            const std::string name = "route_rows " + std::to_string(n_expert) + " top " + std::to_string(top_k) + (renorm ? " renorm" : "");
            // one lane alone decides for the host, as a lane does whose rounding is too close to call: every shuffle behind
            // that has to be taken by all lanes, or the kernel stands still here; all rows are then the host's
            // the logits of the rows left to the host come with the routes: here of up to 2,500 rows, more than the built ones
            const int held = 2500;
            std::vector<int32_t> spill_head(static_cast<size_t>(1 + held));
            int32_t* d_head = dev(spill_head);
            float* d_spilled = dev_zero<float>(static_cast<size_t>(held) * n_expert);
            const ext::RouteSpill spill{d_head, d_head + 1, d_spilled, held};
            const float* d_logits = dev(logits);
            const auto zero = [&] { cu(cudaMemset(d_head, 0, sizeof(int32_t)), "spill count"); };
            for (const int lone : {0, top_k - 1, 17, 31}) {
                zero();
                run(ops->route_rows(*device, {d_logits, d_ids, d_w, spill, rows, n_expert, top_k, renorm, lone, bstream()}), name.c_str());
                cu(cudaMemcpy(ids.data(), d_ids, slots * sizeof(int32_t), cudaMemcpyDeviceToHost), "readback");
                cu(cudaMemcpy(spill_head.data(), d_head, sizeof(int32_t), cudaMemcpyDeviceToHost), "readback");
                int marked = 0;
                for (int r = 0; r < rows; ++r) marked += static_cast<int>(ids[static_cast<size_t>(r) * top_k] == ext::kRouteOnHost);
                check(marked == rows && spill_head[0] == rows,
                      name + ": a lane's own word marks the row (lane " + std::to_string(lone) + ", " + std::to_string(marked) + " rows, " + std::to_string(spill_head[0]) + " counted)");
            }
            zero();
            run(ops->route_rows(*device, {d_logits, d_ids, d_w, spill, rows, n_expert, top_k, renorm, -1, bstream()}), name.c_str());
            cu(cudaMemcpy(spill_head.data(), d_head, spill_head.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "readback");
            const std::vector<float> spilled = fetch(d_spilled, static_cast<size_t>(held) * n_expert);
            cu(cudaMemcpy(ids.data(), d_ids, slots * sizeof(int32_t), cudaMemcpyDeviceToHost), "readback");
            w = fetch(d_w, slots);
            int left = 0, differ = 0, plain_left = 0;
            for (int r = 0; r < rows; ++r) {
                std::string why;
                const size_t o = static_cast<size_t>(r) * top_k;
                std::vector<int32_t> id(static_cast<size_t>(top_k));
                std::vector<float> ww(static_cast<size_t>(top_k));
                const bool finite = models::qwen4exp::router_topk_rows(logits.data() + static_cast<size_t>(r) * n_expert, 0, 1, n_expert, top_k, renorm, id, ww, why);
                if (ids[o] == ext::kRouteOnHost) {
                    ++left, plain_left += static_cast<int>(plain(r));
                    continue;
                }
                differ += static_cast<int>(!finite || std::memcmp(&ids[o], id.data(), id.size() * 4) != 0 || std::memcmp(&w[o], ww.data(), ww.size() * 4) != 0);
            }
            check(differ == 0, name + ": the host's ids and weights (" + std::to_string(differ) + " rows differ)");
            int wrong = 0;   // each row left to the host is in the spill once, with its logits
            std::vector<uint8_t> seen(static_cast<size_t>(rows), 0);
            for (int s = 0; s < std::min(spill_head[0], held); ++s) {
                const int r = spill_head[static_cast<size_t>(1 + s)];
                if (r < 0 || r >= rows || ids[static_cast<size_t>(r) * top_k] != ext::kRouteOnHost || std::exchange(seen[static_cast<size_t>(r)], uint8_t{1}) != 0) {
                    ++wrong;
                    continue;
                }
                // bits, not values: a row may hold a NaN
                wrong += static_cast<int>(std::memcmp(&spilled[static_cast<size_t>(s) * n_expert], &logits[static_cast<size_t>(r) * n_expert], static_cast<size_t>(n_expert) * 4) != 0);
            }
            check(spill_head[0] == left && left <= held && wrong == 0,
                  name + ": the rows left to the host come with their logits (" + std::to_string(spill_head[0]) + " counted, " + std::to_string(left) + " marked, " + std::to_string(wrong) + " wrong)");
            check(ids[5 * static_cast<size_t>(top_k)] == ext::kRouteOnHost && ids[6 * static_cast<size_t>(top_k)] == ext::kRouteOnHost, name + ": a row that is not finite is the host's");
            // left to the host: rows of equal or nearly equal scores and those whose least chance is tiny, and of the others next to none
            check(left >= 2 && plain_left <= 1, name + ": rows left to the host (" + std::to_string(plain_left) + " of the plain ones with no expert in the band, " + std::to_string(left) + " in all)");
            check(ids[4 * static_cast<size_t>(top_k)] != ext::kRouteOnHost, name + ": the row whose best experts one lane holds is the card's");
        }
    }
    // the pairs' exponential against the host's: the routes' margins allow four times this
    {
        const int count = 10'000'000;
        std::vector<float> a(static_cast<size_t>(count)), b(static_cast<size_t>(count));
        std::uniform_real_distribution<float> top(-60.0f, 60.0f), below(0.0f, 1.0f);
        for (int i = 0; i < count; ++i) {
            const float u = below(rng);
            b[static_cast<size_t>(i)] = top(rng);
            a[static_cast<size_t>(i)] = b[static_cast<size_t>(i)] - (i % 4 == 0 ? 100.0f * u : i % 4 == 1 ? 40.0f * u : 8.0f * u * u);
        }
        std::vector<double> got(static_cast<size_t>(count));
        void* d_out = nullptr;
        cu(cudaMalloc(&d_out, got.size() * sizeof(double)), "cudaMalloc");
        float *da = dev(a), *db = dev(b);
        ext::route_exp_reference(da, db, static_cast<double*>(d_out), count, stream);
        cu(cudaStreamSynchronize(stream), "route_exp");
        cu(cudaMemcpy(got.data(), d_out, got.size() * sizeof(double), cudaMemcpyDeviceToHost), "readback");
        cu(cudaFree(d_out), "cudaFree");
        double most = 0.0;   // in 2^-46 for each unit of the difference and one more
        int64_t counted = 0, zeros = 0;
        for (int i = 0; i < count; ++i) {
            const double x = static_cast<double>(a[static_cast<size_t>(i)]) - static_cast<double>(b[static_cast<size_t>(i)]), want = std::exp(x);
            if (x < -85.9) {
                zeros += static_cast<int64_t>(got[static_cast<size_t>(i)] > 2.0 * want);   // zero, or still right
                continue;
            }
            if (x < -70.0) continue;   // the low part leaves FP32's normal numbers; such rows are the host's
            most = std::max(most, std::fabs(got[static_cast<size_t>(i)] / want - 1.0) / (1.0 - x) * 0x1p46), ++counted;
        }
        check(most <= 1.0 && zeros == 0 && counted > count / 2, "the exponential in FP32 pairs is within 2^-46 a unit of the host's (" + std::to_string(most) + " of it over " + std::to_string(counted) + " arguments)");
        std::printf("route_exp: at most %.3f of 2^-46 (1 + x) from the host's over %lld arguments\n", most, static_cast<long long>(counted));
    }
    std::vector<float> one(64 * 4);
    std::vector<int32_t> ids(4 * 8);
    std::vector<float> w(4 * 8);
    check(ops->route_rows(*device, {dev(one), dev(ids), dev(w), {}, 4, 64, 8, true, -1, bstream()}).status == backend::Status::NotImplemented,
          "route_rows refuses experts its warps do not hold");
}

void test_row_moe(QuantFormat gate_up, QuantFormat ex_down) {
    const std::string types = std::string(" ") + backend::quant_format_name(gate_up) + "/" + backend::quant_format_name(ex_down);
    const int N = 2048, F = 512, hc = 4, K = 8;
    inputs_of("row moe" + types);
    const auto g = mat(QuantFormat::Q8_0, F, N), u = mat(QuantFormat::Q5_K, F, N), d = mat(QuantFormat::Q8_0, N, F),
               gv = mat(QuantFormat::BF16, 1, N);
    const int64_t gb = math::row_bytes(gate_up, N) * 2 * F, db = math::row_bytes(ex_down, F) * N;
    std::vector<std::unique_ptr<Mat>> gu, dn;
    std::vector<uint8_t> blobs(static_cast<size_t>((gb + db) * K));
    for (int k = 0; k < K; ++k) {
        gu.push_back(mat(gate_up, 2 * F, N));
        dn.push_back(mat(ex_down, N, F));
        std::memcpy(blobs.data() + k * (gb + db), gu.back()->raw.data(), static_cast<size_t>(gb));
        std::memcpy(blobs.data() + k * (gb + db) + gb, dn.back()->raw.data(), static_cast<size_t>(db));
    }
    const uint8_t* dblobs = dev(blobs);
    for (int T = 1; T <= ext::kRowTokens; ++T) {
        inputs_of("row moe" + tokens_name(T));
        const auto rows = [&](int n) { return dev_zero<float>(static_cast<size_t>(T * n)); };
        const float* x = dev(randn(static_cast<size_t>(T * N)));
        ext::SharedExpertGatedPlan sp;
        sp.gate = g->d, sp.up = u->d, sp.down = d->d, sp.gate_vec = gv->d, sp.n_embd = N, sp.n_ff = F;
        const uint64_t sb = ext::shared_expert_scratch_bytes(T, F);
        void* scr = dev_zero<uint8_t>(sb);
        float *shared = rows(N), *slots = rows(K * N), *bo = rows(N);
        ext::SharedExpertGatedArgs sa;
        sa.x = x, sa.out = shared, sa.rows = T, sa.scratch = {scr, sb}, sa.stream = bstream();
        run(ops->shared_expert_gated(*device, sp, sa), "shared");

        // expert k serves token t unless bit t of k is set; token 0 of one token has them all
        std::vector<backend::mx::Item> items;       // alone
        std::vector<backend::mx::Item> by_run[3];   // in runs of 4, 2 and 1
        std::vector<int32_t> src(static_cast<size_t>(T * K), 0);
        const std::vector<float> w = randn(static_cast<size_t>(T * K), 0.3f), R = randn(static_cast<size_t>(T * hc * N)),
                                 inj = randn(static_cast<size_t>(T * hc));
        std::vector<float> used(static_cast<size_t>(T * K), 0.0f);
        float *sg = rows(F), *su = rows(F), *sh = rows(F), *go = rows(1), *so = rows(N), *mine = rows(K * N);
        for (int k = 0; k < K; ++k) {
            std::vector<backend::mx::Item> sharing;
            for (int t = 0; t < T; ++t) {
                if (T > 1 && ((k >> t) & 1) != 0) continue;
                src[static_cast<size_t>(t * K + k)] = static_cast<int32_t>(items.size());
                used[static_cast<size_t>(t * K + k)] = w[static_cast<size_t>(t * K + k)];
                sharing.push_back({dblobs + k * (gb + db), t, static_cast<int32_t>(items.size())});
                items.push_back(sharing.back());
            }
            auto next = sharing.begin();
            for (int i = 0, len = 4; len > 0; ++i, len /= 2)
                for (; sharing.end() - next >= len; next += len) by_run[i].insert(by_run[i].end(), next, next + len);
        }
        const int n = static_cast<int>(items.size());
        backend::mx::Runs alone;
        alone.n1 = n;
        row_experts(gate_up, ex_down, N, F, items, alone, x, slots);
        ext::RoutedSumArgs rs;
        rs.card = rs.host = slots, rs.weights = dev(used), rs.src = dev(src), rs.out = bo, rs.rows = T, rs.top_k = K, rs.n_embd = N;
        rs.stream = bstream();
        run(ops->routed_sum(*device, rs), "routed_sum");
        run(ops->add_rows(*device, {shared, bo, static_cast<int64_t>(T) * N, bstream()}), "add_rows");
        float *R0 = dev(R), *R1 = dev(R);
        const float* di = dev(inj);
        run(ops->hc_write(*device, {R0, bo, di, T, hc, N, bstream()}), "hc_write");

        products({product(*g, x, sg, T), product(*u, x, su, T), product(*gv, x, go, T)});
        float* host = nullptr;   // the gates and the activations, written by the card
        if (cudaMallocHost(&host, static_cast<size_t>(T * (N + hc)) * sizeof(float)) != cudaSuccess) std::abort();
        ext::RowProduct copy;
        copy.post = ext::RowPost::Copy, copy.rows = copy.x_stride = copy.out_stride = N, copy.x = x, copy.out = host + T, copy.tokens = T;
        products({product(*gv, x, host, T), copy});
        cudaStreamSynchronize(stream);
        std::vector<float> want = fetch(go, static_cast<size_t>(T)), all = fetch(x, static_cast<size_t>(T * N));
        want.insert(want.end(), all.begin(), all.end());
        bits("row products to the host" + tokens_name(T), std::vector<float>(host, host + T * (N + 1)), want);
        // and back: rows spread over the streams, and indices
        std::vector<int32_t> index(static_cast<size_t>(T * hc));
        for (int32_t& i : index) i = static_cast<int32_t>(rng());
        std::memcpy(host, index.data(), index.size() * sizeof(float));
        std::copy(all.begin(), all.end(), host + T * hc);
        float *spread = rows(hc * N), *indices = rows(hc);
        std::vector<ext::RowProduct> copies;
        for (int c = 0; c < hc; ++c) {
            copy.x = host + T * hc, copy.out = spread + c * N, copy.out_stride = hc * N;
            copies.push_back(copy);
        }
        copy.x = host, copy.out = indices, copy.rows = T * hc, copy.tokens = 1;
        copies.push_back(copy);
        products(copies);
        const std::vector<float> got = fetch(spread, static_cast<size_t>(T * hc * N)), got_index = fetch(indices, index.size());
        bool same = std::memcmp(got_index.data(), index.data(), index.size() * sizeof(float)) == 0;
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < hc; ++c) same = same && std::equal(all.begin() + t * N, all.begin() + (t + 1) * N, got.begin() + (t * hc + c) * N);
        check(same, "row products from the host" + tokens_name(T));
        cudaFreeHost(host);
        // a router's 256 rows, read once the event after them has passed, with another launch behind it
        const auto router = mat(QuantFormat::BF16, 256, N);
        float *scores = rows(256), *late = rows(F);
        products({product(*router, x, scores, T)});
        if (cudaMallocHost(&host, static_cast<size_t>(T * 256) * sizeof(float)) != cudaSuccess) std::abort();
        std::fill_n(host, T * 256, std::nanf(""));
        cudaEvent_t done;
        cu(cudaEventCreateWithFlags(&done, cudaEventDisableTiming), "event");
        products({product(*router, x, host, T)});
        cu(cudaEventRecord(done, stream), "event record");
        products({product(*g, x, late, T)});
        cu(cudaEventSynchronize(done), "event wait");
        const std::vector<float> read(host, host + T * 256);
        bits("router scores on the host" + tokens_name(T), read, fetch(scores, static_cast<size_t>(T * 256)));
        cudaEventDestroy(done);
        cudaFreeHost(host);
        ext::RowProduct act;
        act.post = ext::RowPost::SwiGlu, act.rows = act.x_stride = act.out_stride = act.aux_stride = F;
        act.x = sg, act.aux = su, act.out = sh, act.tokens = T;
        products({act});
        products({product(*d, sh, so, T)});
        std::vector<backend::mx::Item> sorted;
        for (const auto& r : by_run) sorted.insert(sorted.end(), r.begin(), r.end());
        backend::mx::Runs runs;
        runs.n4 = static_cast<int>(by_run[0].size()) / 4, runs.n2 = static_cast<int>(by_run[1].size()) / 2, runs.n1 = static_cast<int>(by_run[2].size());
        row_experts(gate_up, ex_down, N, F, sorted, runs, x, mine);
        bits("row experts" + types + tokens_name(T), fetch(mine, static_cast<size_t>(n * N)), fetch(slots, static_cast<size_t>(n * N)));
        std::vector<ext::RowHcOpenArgs> o(static_cast<size_t>(T));
        for (int t = 0; t < T; ++t) {
            ext::RowHcOpenArgs& q = o[static_cast<size_t>(t)];
            q.R = R1 + t * hc * N, q.inj = di + t * hc, q.n_slots = K, q.shared = so + t * N, q.shared_gate = go + t;
            q.hc = hc, q.n_embd = N, q.stream = bstream();
            for (int k = 0; k < K; ++k)
                q.slots[k] = mine + src[static_cast<size_t>(t * K + k)] * N, q.weights[k] = used[static_cast<size_t>(t * K + k)];
        }
        run(ops->row_hc_open(*device, o.data(), T), "row_hc_open");
        bits("row moe residual" + types + tokens_name(T), fetch(R1, R.size()), fetch(R0, R.size()));
    }
    free_all();
}

/// What each further token adds to a product, and to the recurrence.
void bench_row_tokens() {
    const struct { QuantFormat f; int rows, cols; } shapes[] = {{QuantFormat::Q6_K, 65536, 2048}, {QuantFormat::Q5_K, 8192, 2048},
                                                                {QuantFormat::Q8_0, 1024, 8192}, {QuantFormat::Q4_K, 8192, 512},
                                                                {QuantFormat::BF16, 256, 8192}, {QuantFormat::IQ4_XS, 8192, 2048},
                                                                {QuantFormat::Q3_K, 8192, 2048}, {QuantFormat::Q4_0, 8192, 2048}, {QuantFormat::Q5_0, 8192, 2048}};
    for (const auto& s : shapes) {
        const auto m = mat(s.f, s.rows, s.cols);
        const float* x = dev(randn(static_cast<size_t>(ext::kRowTokens * s.cols)));
        float* y = dev_zero<float>(static_cast<size_t>(ext::kRowTokens) * static_cast<size_t>(s.rows));
        std::printf("  bench row product %-7s %dx%d us by tokens:", backend::quant_format_name(s.f), s.rows, s.cols);
        for (int T = 1; T <= ext::kRowTokens; ++T) std::printf(" %.1f", micros([&] { products({product(*m, x, y, T)}); }, 50));
        std::printf("\n");
        free_all();
    }
    const int S = 128, HK = 16, HV = 32, V = HV * S, C = (2 * HK + HV) * S, M = ext::kRowTokens;
    ext::GdnPlan p;
    p.norm_w = dev(randn(S)), p.dt_bias = dev(randn(HV)), p.ssm_a = dev(std::vector<float>(HV, -0.05f));
    p.conv_channels = C, p.k_heads = HK, p.v_heads = HV, p.state_size = S, p.conv_kernel = 4, p.eps = 1e-6f;
    const auto rows = [&](int n) { return dev(randn(static_cast<size_t>(M * n))); };
    const ext::RowGdnArgs a{rows(C), rows(V), rows(HV), rows(HV), dev(randn(static_cast<size_t>(S * V), 0.1f)), rows(V), bstream()};
    std::printf("  bench row_gdn us by tokens:");
    for (int T = 1; T <= M; ++T) {
        ext::RowGdnArgs b = a;
        b.tokens = T;
        std::printf(" %.1f", micros([&] { ops->row_gdn(*device, p, b); }, 50));
    }
    std::printf("\n");
    free_all();
}

/// Kernel microbenchmark: weight bytes read per second at the A3B widths.
void bench_linear() {
    const int N = 2048, outs = 8192;
    for (const QuantFormat f : {QuantFormat::Q5_K, QuantFormat::Q8_0, QuantFormat::BF16, QuantFormat::IQ4_XS, QuantFormat::Q6_K, QuantFormat::Q4_K}) {
        const auto w = mat(f, outs, N);
        for (const int rows : {1, 64}) {
            ext::LinearPlan p;
            p.weight = w->d;
            p.in_cols = N;
            p.out_rows = outs;
            ext::LinearArgs a;
            a.x = dev(randn(static_cast<size_t>(rows * N)));
            a.out = dev_zero<float>(static_cast<size_t>(rows) * outs);
            a.rows = rows;
            a.stream = bstream();
            for (int i = 0; i < 5; ++i) ops->linear(*device, p, a);
            cu(cudaStreamSynchronize(stream), "warm");
            const int reps = 40;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) ops->linear(*device, p, a);
            cu(cudaStreamSynchronize(stream), "bench");
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
            std::printf("  bench linear %-7s 8192x2048 rows %-3d %9.1f us/call %7.1f GB/s weights %8.1f GFLOP/s\n",
                        backend::quant_format_name(f), rows, us, static_cast<double>(w->raw.size()) / us * 1e-3,
                        2.0 * rows * outs * N / us * 1e-3);
        }
    }
    free_all();
}

/// The routes of a chunk's rows.
void bench_route_rows() {
    for (const auto& [n_expert, top_k] : {std::pair{256, 8}, std::pair{512, 10}}) {
        const int rows = 8192, held = rows / 8;
        const float* logits = dev(randn(static_cast<size_t>(rows) * n_expert, 3.0f));
        int32_t *ids = dev_zero<int32_t>(static_cast<size_t>(rows) * top_k), *head = dev_zero<int32_t>(static_cast<size_t>(held) + 1);
        float *w = dev_zero<float>(static_cast<size_t>(rows) * top_k), *spilled = dev_zero<float>(static_cast<size_t>(held) * n_expert);
        const ext::RouteSpill spill{head, head + 1, spilled, held};
        const double us = micros([&] { ops->route_rows(*device, {logits, ids, w, spill, rows, n_expert, top_k, false, -1, bstream()}); }, 50);
        std::printf("  bench route_rows %d rows, %d experts, top %d: %.1f us\n", rows, n_expert, top_k, us);
        free_all();
    }
}

}  // namespace

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    const int ordinal = argc > 1 ? std::atoi(argv[1]) : 0;
    std::unique_ptr<backend::Device> d;
    std::string why;
    if (!backend::cuda::open_cuda_device(ordinal, d, &why).ok()) {
        std::printf("FAIL: open device %d: %s\n", ordinal, why.c_str());
        return 1;
    }
    cu(cudaSetDevice(ordinal), "cudaSetDevice");
    cu(cudaStreamCreate(&stream), "stream");
    device = d.get();
    ops = ext::extension_ops();
    std::printf("device %d: %s sm_%d%d\n", ordinal, d->caps().name.c_str(), d->caps().cc_major, d->caps().cc_minor);
    if (argc > 2 && std::string(argv[2]) == "prompt-qsa") {   // the prompt attention alone, at a chunk's shape
        for (const float spread : {0.0f, 0.1f, 0.3f})
            for (const ext::QsaKvMode mode : {ext::QsaKvMode::F16, ext::QsaKvMode::INT8})
                for (const bool once : {true, false}) bench_prompt_qsa_chunk(mode, once, spread);
        return 0;
    }
    if (argc > 5 && std::string(argv[2]) == "select-twice") {   // the choice in two passes on a dump: DIR, the keys' largest length, how many times the keys
        SelectCase c;
        for (const int times : {std::atoi(argv[5])})
            for (int layer = 0; layer < 64; ++layer)
                for (const int piece : {160, 352, 2048})
                    if (select_case_of_dump(argv[3], layer, times, static_cast<float>(std::atof(argv[4])), c))
                        test_qsa_select_twice("layer " + std::to_string(layer) + " of the dump " + std::to_string(times) + " times over, " + std::to_string(c.blocks) + " blocks", c, piece, true);
        std::printf("RESULT: %s (%d checks, %d failed)\n", fails == 0 ? "PASS" : "FAIL", checks, fails);
        return fails == 0 ? 0 : 1;
    }
    if (argc > 2 && std::string(argv[2]) == "select-twice") {   // on built rows: the cases at the cut, then timed ones
        for (const int first : {2040, 2100, 9000, 40000})
            for (const int piece : {150, 23}) test_qsa_select_twice("keys at the cut from " + std::to_string(first) + " cells", select_case_at_the_cut(150, first), piece, false);
        for (const int first : {2560, 4096, 6144, 30720, 59392})
            for (const int piece : {160, 352, 2048}) test_qsa_select_twice("random keys from " + std::to_string(first) + " cells", select_case(piece == 2048 ? 2048 : 704, first), piece, true);
        std::printf("RESULT: %s (%d checks, %d failed)\n", fails == 0 ? "PASS" : "FAIL", checks, fails);
        return fails == 0 ? 0 : 1;
    }
    if (argc > 2 && std::string(argv[2]) == "select-cores") {   // a chunk's scores alone, at 8,192 and 32,768 cells
        for (const int first : {6144, 30720}) test_qsa_select_cores(2048, first);
        std::printf("RESULT: %s (%d checks, %d failed)\n", fails == 0 ? "PASS" : "FAIL", checks, fails);
        return fails == 0 ? 0 : 1;
    }
    if (argc > 2 && std::string(argv[2]) == "prompt-hc") {   // a long piece's read of the hyper-connections alone
        for (int i = 0; i < 2; ++i)
            for (const int rows : {512, 1024, 2048})
                for (const bool half : {false, true}) {
                    // the room for decoded weights is made where the products' rows are many enough
                    ext::PromptProductsArgs sizes{half ? 2048 : 512, 2048, 2560};
                    sizes.dense8 = sizes.hc_cores = true;
                    if (!ops->prompt_products(*device, sizes).ok()) return 77;
                    inputs_of("prompt hc bench");
                    bench_prompt_hc(half ? "weights decoded once where that is used" : "weights decoded in the tiles", rows, true);
                }
        return 0;
    }
    if (argc > 2 && std::string(argv[2]) == "hc-sum") {   // a layer's last sum of experts and the next one's read, apart and in one
        for (int i = 0; i < 2; ++i) test_prompt_hc_sum(true);
        return fails == 0 ? 0 : 1;
    }
    if (argc > 2 && std::string(argv[2]) == "prompt-experts") {   // a long chunk's launches of experts alone
        for (int i = 0; i < 2; ++i) bench_prompt_experts();
        return fails == 0 ? 0 : 1;
    }
    if (argc > 2 && std::string(argv[2]) == "prompt-stages") {   // the launches a long piece's dense stages share, then timed
        test_prompt_stages();
        for (int i = 0; i < 2; ++i) test_rounded_in_place(true), test_prompt_bf16_two(true), bench_products_of_one_input();
        std::printf("RESULT: %s (%d checks, %d failed)\n", fails == 0 ? "PASS" : "FAIL", checks, fails);
        return fails == 0 ? 0 : 1;
    }
    if (argc > 2 && std::string(argv[2]) == "route-rows") {   // a chunk's routes alone, then their test
        bench_route_rows();
        test_route_rows();
        std::printf("RESULT: %s (%d checks, %d failed)\n", fails == 0 ? "PASS" : "FAIL", checks, fails);
        return fails == 0 ? 0 : 1;
    }
    test_linear();
    test_hc();
    test_hc_as_bf16();
    test_gdn();
    for (const int N : {512, 2048, 2560}) test_ple(N, QuantFormat::Q8_0);
    for (const QuantFormat f : {QuantFormat::IQ4_NL, QuantFormat::BF16}) test_ple(2048, f);
    test_shared();
    test_routed_experts();
    test_norm_rope();
    test_qsa_attention(16, 4, 128, 5, false);
    test_qsa_attention(16, 2, 256, 75, true);
    test_qsa_attention(24, 2, 256, 129, true);
    test_qsa_attention(24, 2, 256, 3, true);
    test_qsa_attention(16, 2, 256, 75, true, true);
    test_qsa_select();
    for (const int first : {1, 2040, 6144}) test_qsa_select_cores(first == 6144 ? 2048 : 70, first);
    for (const int first : {2040, 2100, 9000}) {
        test_qsa_select_twice("random keys from " + std::to_string(first) + " cells", select_case(150, first), 150, false);
        for (const int piece : {150, 23}) test_qsa_select_twice("keys at the cut from " + std::to_string(first) + " cells", select_case_at_the_cut(150, first), piece, false);
    }
    for (const bool coarse : {false, true}) test_prompt_products(coarse);
    test_prompt_hc_cores();
    test_hc_chunk_half();
    test_prompt_hc_half();
    test_prompt_hc_sum(false);
    test_prompt_bf16_cores();
    test_prompt_stages();
    test_prompt_gdn(16, 32);
    test_prompt_gdn(8, 24);
    test_row_products();
    test_row_products_of_one_format();
    test_row_hc({QuantFormat::BF16, QuantFormat::BF16, QuantFormat::BF16}, false);
    for (const bool round : {false, true}) test_row_hc({QuantFormat::Q8_0, QuantFormat::Q6_K, QuantFormat::Q8_0}, round);
    test_row_hc_read();
    test_route_rows();
    test_row_hc_read_of_streams();
    for (const QuantFormat few : {QuantFormat::BF16, QuantFormat::Q8_0}) test_row_gdn(few);
    test_row_keep();
    test_row_best();
    test_row_moe(QuantFormat::IQ4_XS, QuantFormat::Q4_K), test_row_moe(QuantFormat::BF16, QuantFormat::F16);
    test_row_moe(QuantFormat::F32, QuantFormat::IQ3_S);
    test_qsa_attention(16, 2, 256, 5, false), test_qsa_attention(24, 2, 256, 5, false);
    test_qsa_attention(16, 2, 256, 75, true, false, true), test_qsa_attention(24, 2, 256, 129, true, false, true);
    test_qsa_attention(16, 2, 256, 75, true, false, false, false), test_qsa_attention(24, 2, 256, 129, true, false, false, false);
    bench_row_tokens();
    bench_linear();
    std::printf("RESULT: %s (%d checks, %d failed)\n", fails == 0 ? "PASS" : "FAIL", checks, fails);
    return fails == 0 ? 0 : 1;
}
