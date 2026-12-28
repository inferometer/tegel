// src/models/mistral5/oldgpu/kernels_parity.cpp - the old-GPU products and sparse attention against host references, on
// every visible card, and each row alone against the same row in a batch.
#include "backend/common/cpu_expert_run.hpp"
#include "backend/common/mx_gemm.hpp"
#include "models/mistral5/oldgpu/kernels.hpp"
#include "oldgpu/dense.hpp"
#include "oldgpu/row_experts.hpp"
#include "oldgpu/rows.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/core/device.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace basalt::models::mistral5;
namespace mx = basalt::backend::mx;
namespace bb = basalt::backend;
using basalt::oldgpu::Dense, basalt::oldgpu::Matrix, basalt::oldgpu::matrix_bytes, basalt::oldgpu::kQ8;

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) ++failures;
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

template <class T>
struct Dev {
    T* p = nullptr;
    size_t n;
    explicit Dev(size_t count) : n(count) {
        if (cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)) != cudaSuccess) std::printf("out of device memory\n"), std::exit(1);
    }
    explicit Dev(const std::vector<T>& v) : Dev(v.size()) { cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice); }
    Dev(const Dev&) = delete;
    ~Dev() { cudaFree(p); }
    std::vector<T> host() const {
        std::vector<T> v(n);
        cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
        return v;
    }
};

std::mt19937 rng(7);
std::vector<float> normal(size_t n, float s = 1.0f) {
    std::normal_distribution<float> d(0.0f, s);
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}
double e4m3(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    const double v = e ? std::ldexp(8 + m, e - 10) : std::ldexp(m, -9);
    return c & 128 ? -v : v;
}
/// The largest error over the largest reference value of a row.
double row_error(const std::vector<float>& got, const std::vector<double>& want, size_t width) {
    double worst = 0;
    for (size_t r = 0; r * width < want.size(); ++r) {
        double top = 0, err = 0;
        for (size_t i = r * width; i < (r + 1) * width; ++i) {
            top = std::max(top, std::fabs(want[i]));
            err = std::max(err, std::isfinite(got[i]) ? std::fabs(got[i] - want[i]) : INFINITY);
        }
        worst = std::max(worst, err / std::max(top, 1e-30));
    }
    return worst;
}
std::string num(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.2g", v);
    return b;
}
bool same(const std::vector<float>& a, size_t at, const std::vector<float>& b, size_t bt, size_t n) {
    return std::memcmp(a.data() + at, b.data() + bt, n * sizeof(float)) == 0;
}

/// The Q8_0 products against FP64: a few rows in FP32, many on int8 cores with 16-bit activations.
void q8_products() {
    std::string err;
    for (const auto& [n_out, n_in] : {std::pair{200, 3072}, std::pair{3072, 1536}, std::pair{768, 3072}}) {
        const int rows = 131;
        std::vector<uint8_t> w(matrix_bytes(kQ8, n_out, n_in));
        std::vector<double> wd(static_cast<size_t>(n_out) * n_in);
        for (size_t b = 0; b * mx::kQ8Bytes < w.size(); ++b) {
            const float s = std::ldexp(1.0f + static_cast<float>(rng() % 1024) / 1024.0f, -12 + static_cast<int>(rng() % 5));
            const uint16_t h = static_cast<uint16_t>((static_cast<int>(std::ilogb(s)) + 15) << 10 | static_cast<int>(std::lround((s / std::exp2(std::ilogb(s)) - 1.0f) * 1024.0f)));
            std::memcpy(w.data() + b * mx::kQ8Bytes, &h, 2);
            for (int i = 0; i < 32; ++i) {
                const int8_t c = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
                w[b * mx::kQ8Bytes + 2 + i] = static_cast<uint8_t>(c);
                wd[b * 32 + i] = static_cast<double>(s) * c;
            }
        }
        const std::vector<float> x = normal(static_cast<size_t>(rows) * n_in);
        std::vector<double> want(static_cast<size_t>(rows) * n_out);
        for (int r = 0; r < rows; ++r)
            for (int o = 0; o < n_out; ++o) {
                double a = 0;
                for (int i = 0; i < n_in; ++i) a += wd[static_cast<size_t>(o) * n_in + i] * x[static_cast<size_t>(r) * n_in + i];
                want[static_cast<size_t>(r) * n_out + o] = a;
            }
        Dev<uint8_t> dw(w);
        Dev<float> dx(x), out(want.size()), one(static_cast<size_t>(n_out));
        Matrix m;
        m.type = kQ8, m.w = dw.p, m.n_out = n_out, m.n_in = n_in;
        Dense d;
        Dense::Room room;
        room.rows = rows;
        room.need(kQ8, n_in);
        expect(d.open(room, err), "the dense products' buffers " + err);
        d.load(m);
        const std::string shape = " " + std::to_string(n_out) + "x" + std::to_string(n_in);
        for (const bool cores : {false, true}) {
            const std::string what = std::string(cores ? "q8 batch" : "q8 rows");
            expect(d.run(nullptr, m, dx.p, out.p, rows, cores, err), what + err);
            const std::vector<float> got = out.host();
            const double e = row_error(got, want, n_out);
            expect(e < (cores && m.int8 ? 1e-4 : 2e-6), what + shape + " error " + num(e));
            bool alone = true;
            for (const int r : {0, 17, 130}) {
                alone &= d.run(nullptr, m, dx.p + static_cast<size_t>(r) * n_in, one.p, 1, cores, err);
                alone &= same(one.host(), 0, got, static_cast<size_t>(r) * n_out, n_out);
            }
            expect(alone, what + ": a row alone has the same bits");
        }
        const std::vector<float> first = out.host();
        d.run(nullptr, m, dx.p, out.p, rows, true, err);
        d.run(nullptr, m, dx.p, out.p, rows, true, err, true);
        expect(same(out.host(), 0, first, 0, first.size()), "q8 batch: the last run's codes serve the same rows");
    }
}

void dense_products() {
    std::string err;
    for (const auto& [n_out, n_in] : {std::pair{200, 3072}, std::pair{3072, 1536}}) {
        const int rows = 131;
        std::vector<uint8_t> w(static_cast<size_t>(n_out) * mx::mxfp8_row_bytes(n_in));
        std::vector<double> wd(static_cast<size_t>(n_out) * n_in);
        for (int o = 0; o < n_out; ++o)
            for (int b = 0; b < n_in / 128; ++b) {
                uint8_t* p = w.data() + o * mx::mxfp8_row_bytes(n_in) + b * mx::kMxfp8Bytes;
                for (int s = 0; s < 4; ++s) p[s] = static_cast<uint8_t>(b % 7 == 3 && s == 1 ? 98 : 112 + rng() % 9);
                for (int i = 0; i < 128; ++i) {
                    uint8_t c = static_cast<uint8_t>(rng());
                    if ((c & 127) == 127) c ^= 1;   // no NaN
                    p[4 + i] = c;
                    wd[static_cast<size_t>(o) * n_in + b * 128 + i] = std::ldexp(e4m3(c), p[i / 32] - 127);
                }
            }
        std::vector<float> x = normal(static_cast<size_t>(rows) * n_in);
        std::vector<double> want(static_cast<size_t>(rows) * n_out);
        for (int r = 0; r < rows; ++r)
            for (int o = 0; o < n_out; ++o) {
                double a = 0;
                for (int i = 0; i < n_in; ++i) a += wd[static_cast<size_t>(o) * n_in + i] * x[static_cast<size_t>(r) * n_in + i];
                want[static_cast<size_t>(r) * n_out + o] = a;
            }
        Dev<uint8_t> dw(w);
        Dev<float> dx(x), out(want.size()), one(static_cast<size_t>(n_out));
        Dev<uint16_t> scratch(x.size());
        mx::Mxfp8 m{dw.p, n_out, n_in, 0};
        expect(mx::mxfp8_top(w.data(), m) && m.top == 120, "mxfp8 scale range");
        const std::string shape = " " + std::to_string(n_out) + "x" + std::to_string(n_in);
        // the matrix as two, their outputs side by side
        const auto halves = [&](auto first, int64_t row, auto product) {
            auto rest = first;
            first.n_out = 96, rest.n_out = n_out - 96, rest.w += 96 * row;
            cudaMemset(out.p, 0, out.n * sizeof(float));
            product(first, out.p), product(rest, out.p + 96);
            return out.host();
        };
        mx::mxfp8_rows(nullptr, m, dx.p, out.p, rows, err);
        const std::vector<float> few = out.host();
        double e = row_error(few, want, n_out);
        expect(err.empty() && e < 2e-6, "mxfp8 rows" + shape + " error " + num(e));
        expect(halves(m, mx::mxfp8_row_bytes(n_in), [&](const mx::Mxfp8& p, float* to) { mx::mxfp8_rows(nullptr, p, dx.p, to, rows, err, n_out); }) == few,
               "mxfp8 rows: two halves side by side");
        mx::mxfp8_batch(nullptr, m, dx.p, out.p, rows, scratch.p, err);
        const std::vector<float> batch = out.host();
        e = row_error(batch, want, n_out);
        expect(err.empty() && e < 5e-4, "mxfp8 batch" + shape + " error " + num(e));
        bool alone = true;
        for (const int r : {0, 17, 130}) {
            mx::mxfp8_batch(nullptr, m, dx.p + static_cast<size_t>(r) * n_in, one.p, 1, scratch.p, err);
            alone &= same(one.host(), 0, batch, static_cast<size_t>(r) * n_out, n_out);
        }
        expect(alone, "mxfp8 batch: a row alone has the same bits");
        expect(halves(m, mx::mxfp8_row_bytes(n_in), [&](const mx::Mxfp8& p, float* to) { mx::mxfp8_batch(nullptr, p, dx.p, to, rows, scratch.p, err, n_out); }) == batch,
               "mxfp8 batch: two halves side by side");

        std::vector<uint16_t> bw(static_cast<size_t>(n_out) * n_in);
        const std::vector<float> f = normal(bw.size(), 0.02f);
        for (size_t i = 0; i < bw.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &f[i], 4);
            bw[i] = static_cast<uint16_t>(u >> 16);
        }
        for (int r = 0; r < rows; ++r)
            for (int o = 0; o < n_out; ++o) {
                double a = 0;
                for (int i = 0; i < n_in; ++i) {
                    const uint32_t u = static_cast<uint32_t>(bw[static_cast<size_t>(o) * n_in + i]) << 16;
                    float v;
                    std::memcpy(&v, &u, 4);
                    a += static_cast<double>(v) * x[static_cast<size_t>(r) * n_in + i];
                }
                want[static_cast<size_t>(r) * n_out + o] = a;
            }
        Dev<uint16_t> dbw(bw);
        mx::Bf16 bm{dbw.p, n_out, n_in, 0};
        mx::bf16_top(bw.data(), bm);
        mx::bf16_rows(nullptr, bm, dx.p, out.p, rows, err);
        const std::vector<float> bb = out.host();
        e = row_error(bb, want, n_out);
        expect(err.empty() && e < 2e-6, "bf16 rows" + shape + " error " + num(e));
        mx::bf16_rows(nullptr, bm, dx.p + 5 * n_in, one.p, 1, err);
        expect(same(one.host(), 0, bb, static_cast<size_t>(5) * n_out, n_out), "bf16 rows: a row alone has the same bits");
        expect(halves(bm, n_in, [&](const mx::Bf16& p, float* to) { mx::bf16_rows(nullptr, p, dx.p, to, rows, err, n_out); }) == bb,
               "bf16 rows: two halves side by side");
        mx::bf16_batch(nullptr, bm, dx.p, out.p, rows, scratch.p, err);
        const std::vector<float> bt = out.host();
        e = row_error(bt, want, n_out);
        expect(err.empty() && e < 5e-4, "bf16 batch" + shape + " error " + num(e));
        mx::bf16_batch(nullptr, bm, dx.p + static_cast<size_t>(130) * n_in, one.p, 1, scratch.p, err);
        expect(same(one.host(), 0, bt, static_cast<size_t>(130) * n_out, n_out), "bf16 batch: a row alone has the same bits");
        expect(halves(bm, n_in, [&](const mx::Bf16& p, float* to) { mx::bf16_batch(nullptr, p, dx.p, to, rows, scratch.p, err, n_out); }) == bt,
               "bf16 batch: two halves side by side");
    }
}

void routed_experts() {
    const int n_in = 768, n_ff = 4096, experts = 3, rows = 15;
    const size_t blob = static_cast<size_t>(n_ff) * mx::mxfp4_row_bytes(n_in) + static_cast<size_t>(n_in) * mx::mxfp4_row_bytes(n_ff);
    std::vector<uint8_t> w(blob * experts);
    for (size_t b = 0; b < w.size() / 17; ++b) {
        for (int i = 1; i < 17; ++i) w[b * 17 + i] = static_cast<uint8_t>(rng());
        w[b * 17] = static_cast<uint8_t>(b % 101 == 0 ? b % 2 : 117 + rng() % 4);
    }
    const std::vector<float> x = normal(static_cast<size_t>(rows) * n_in, 1.5f);
    std::vector<int32_t> ids(rows);
    for (int r = 0; r < rows; ++r) ids[static_cast<size_t>(r)] = 1;   // one run of each length
    bb::CpuExpertPlan plan;
    plan.n_embd = n_in, plan.n_ff = n_ff, plan.n_expert = experts;
    plan.gate_up_fmt = plan.down_fmt = bb::QuantFormat::MXFP4;
    plan.up_weights = w.data();
    plan.down_weights = w.data() + static_cast<size_t>(n_ff) * mx::mxfp4_row_bytes(n_in);
    plan.up_expert_stride = plan.down_expert_stride = static_cast<int64_t>(blob);
    plan.gated = false, plan.flags = static_cast<uint32_t>(bb::ActivationKind::ReLU2), plan.relu2_cap = 16.0f;
    std::vector<float> host(static_cast<size_t>(rows) * n_in), unused(host.size()), ones(rows, 1.0f);
    bb::CpuExpertArgs a;
    a.plan = &plan, a.x = x.data(), a.out = unused.data(), a.slot_out = host.data(), a.rows = rows, a.ids = ids.data();
    a.weights = ones.data(), a.top_k = 1;
    const bb::Result res = bb::common::run_cpu_expert(a, "parity");
    expect(res.ok(), "host experts " + res.message);

    Dev<uint8_t> dw(w);
    Dev<float> dx(x), h(static_cast<size_t>(rows) * n_ff), out(host.size());
    std::vector<mx::Item> items;
    for (int r = 0; r < rows; ++r) items.push_back({dw.p + blob, r, rows - 1 - r});
    Dev<mx::Item> di(items);
    std::string err;
    mx::mxfp4_experts(nullptr, di.p, {1, 1, 1, 1}, n_in, n_ff, 16.0f, dx.p, h.p, out.p, err);
    const std::vector<float> got = out.host();
    bool bits = err.empty(), finite = true;
    for (int r = 0; r < rows; ++r) bits &= same(got, static_cast<size_t>(rows - 1 - r) * n_in, host, static_cast<size_t>(r) * n_in, n_in);
    double size = 0;
    for (const float v : host) finite &= std::isfinite(v), size += std::fabs(v);
    expect(finite && size > 0, "host experts are finite and not zero");
    expect(bits, "card and host experts have the same bits");

    // as the tier runs them: several experts a launch, their pairs in any order
    basalt::oldgpu::ExpertShape shape;
    shape.n_in = n_in, shape.n_ff = n_ff, shape.n_used = 1, shape.n_expert = experts;
    shape.layers.push_back({39, 39, 0, blob, 0, static_cast<size_t>(n_ff) * mx::mxfp4_row_bytes(n_in), 0});
    const basalt::oldgpu::RowExperts model(shape, {0.0f, 16.0f}, "parity", basalt::core::device_tensor_cores());
    std::vector<std::vector<int32_t>> pairs(experts);
    for (int r = rows - 1; r >= 0; --r) {
        ids[static_cast<size_t>(r)] = r < 9 ? 2 : r % 2;
        pairs[static_cast<size_t>(ids[static_cast<size_t>(r)])].push_back(r);
    }
    basalt::oldgpu::ExpertModel::Host on_host;
    std::vector<const uint8_t*> blobs;
    for (int e = 0; e < experts; ++e) blobs.push_back(w.data() + static_cast<size_t>(e) * blob);
    on_host.blobs = blobs.data(), on_host.ids = ids.data(), on_host.x = x.data(), on_host.out = host.data(), on_host.rows = rows;
    expect(model.on_cpu(on_host, err), "the tier's host experts " + err);
    std::vector<basalt::oldgpu::ExpertProduct::Work> work;
    for (int e = 0; e < experts; ++e) work.push_back({dw.p + static_cast<size_t>(e) * blob, &pairs[static_cast<size_t>(e)]});
    const auto pe = model.make(rows, rows, model.rounds(), nullptr, err);
    basalt::oldgpu::ExpertProduct::Launch l;
    l.work = &work, l.x = dx.p, l.out = out.p;
    expect(pe && pe->exact(nullptr, l, err) && same(out.host(), 0, host, 0, host.size()), "several experts in one launch have the host's bits " + err);
    // as a helper returns them: packed, then each row to its pair's place
    std::vector<int32_t> order;
    for (const std::vector<int32_t>& p : pairs) order.insert(order.end(), p.begin(), p.end());
    Dev<int32_t> dorder(order);
    Dev<float> tight(static_cast<size_t>(rows) * n_in), back(static_cast<size_t>(rows) * n_in);
    l.out = tight.p, l.packed = true;
    pe->begin();
    bool again = pe->exact(nullptr, l, err);
    basalt::oldgpu::move_rows(tight.p, back.p, dorder.p, rows, n_in, nullptr);
    expect(again && same(back.host(), 0, out.host(), 0, static_cast<size_t>(rows) * n_in), "packed results moved back have the same bits");
    if (!model.rounds()) return;

    l.out = out.p, l.packed = false;
    const bool ran = pe->rounded(nullptr, l, err);
    const double e = row_error(out.host(), std::vector<double>(host.begin(), host.end()), n_in);
    expect(ran && e < 2e-2, "int8 prompt experts error " + num(e) + " " + err);
    l.out = tight.p, l.packed = true;
    pe->begin();   // a layer of its own: the tables are counted for one
    again = pe->rounded(nullptr, l, err);
    basalt::oldgpu::move_rows(tight.p, back.p, dorder.p, rows, n_in, nullptr);
    expect(again && same(back.host(), 0, out.host(), 0, static_cast<size_t>(rows) * n_in), "packed int8 results moved back have the same bits " + err);
}

void sparse_attention(bool fp8) {
    const std::string rows_of = fp8 ? " (FP8 rows)" : " (FP16 rows)";
    const int n = 5000, top_k = 2048, heads = 16, dim = kSdsaHeadDim, H = 4, rows = 11;
    const size_t ld = static_cast<size_t>(heads + 2) * dim;
    const std::vector<float> kv = normal(static_cast<size_t>(n) * 2 * dim), q = normal(rows * ld);
    const std::vector<float> kw = normal(static_cast<size_t>(n) * 144), iq = normal(static_cast<size_t>(rows) * H * kIdxDim);
    const std::vector<float> kn = normal(kIdxDim), kb = normal(kIdxDim, 0.1f);
    Dev<float> dkv(kv), dq(q), dkw(kw), diq(iq), dkn(kn), dkb(kb);
    Dev<float> any(static_cast<size_t>(n) * H * kIdxDim), anyw(static_cast<size_t>(n) * H);
    Dev<uint8_t> ckv(static_cast<size_t>(n) * oldgpu::kv_row_bytes(fp8));
    Dev<uint8_t> cidx(static_cast<size_t>(n) * kIdxRowBytes);
    const oldgpu::Cache c{ckv.p, cidx.p, fp8};
    oldgpu::kv_store(dkv.p, dkv.p + dim, 2 * dim, 0, n, c, nullptr);
    std::vector<float> held = kv;   // what the attention reads
    if (fp8) {
        const std::vector<uint8_t> row = ckv.host();
        double worst = 0;
        bool powers = true;
        for (size_t r = 0; r < static_cast<size_t>(n); ++r) {
            const uint8_t* at = row.data() + r * oldgpu::kv_row_bytes(true);
            for (int g = 0; g < 4; ++g) {
                float scale, most = 0;
                std::memcpy(&scale, at + 2 * dim + 4 * g, 4);
                int e;
                powers &= std::frexp(scale, &e) == 0.5f;
                for (int i = g * dim / 2; i < (g + 1) * dim / 2; ++i) {
                    const float x = kv[r * 2 * dim + i];
                    held[r * 2 * dim + i] = static_cast<float>(e4m3(at[i])) * scale;
                    most = std::max(most, std::fabs(x));
                    // half a step of three bits of mantissa, or of the smallest code
                    worst = std::max<double>(worst, std::fabs(held[r * 2 * dim + i] - x) / std::max(std::fabs(x) / 16.0, std::ldexp(static_cast<double>(scale), -10)));
                }
                powers &= most <= 448.0f * scale && most > 224.0f * scale;
            }
        }
        expect(powers, "FP8 K/V: the smallest power of two that holds each 128 values");
        expect(worst <= 1.0 + 1e-6, "FP8 K/V: each value to the nearest code, " + num(worst) + " of half a step");
    }
    oldgpu::idx_prepare(any.p, dkw.p, 144, dkw.p + kIdxDim, 144, dkn.p, dkb.p, 1e-6f, 0, n, 0, 0.0f, c, any.p, anyw.p, nullptr);

    // the queries: rows at the last positions, one early
    std::vector<int32_t> pos(rows);
    std::iota(pos.begin(), pos.end(), n - rows);
    pos[0] = 700, pos[1] = 2500;
    Dev<int32_t> dpos(pos), sel(static_cast<size_t>(rows) * top_k);
    Dev<float> qf(static_cast<size_t>(rows) * H * kIdxDim), qw(static_cast<size_t>(rows) * H);
    Dev<uint8_t> spare(static_cast<size_t>(rows) * kIdxRowBytes);
    oldgpu::idx_prepare(diq.p, dkw.p, 144, dkw.p + kIdxDim, 144, dkn.p, dkb.p, 1e-6f, 0, rows, H, 0.05f, {nullptr, spare.p}, qf.p, qw.p, nullptr);
    Dev<float> scores(static_cast<size_t>(rows) * n);
    oldgpu::idx_scores(qf.p, qw.p, dpos.p, rows, n, c, scores.p, n, false, nullptr);

    // host: the release's rounding of keys and queries
    const auto round8 = [](const double* v, double* out) {
        double a = 0;
        for (int i = 0; i < kIdxDim; ++i) a = std::max(a, std::fabs(v[i]));
        const double s = std::exp2(std::ceil(std::log2(a / 448.0)));
        for (int i = 0; i < kIdxDim; ++i) {
            const double t = std::fabs(v[i] / s);
            const int e = std::max(-6, static_cast<int>(std::floor(std::log2(std::max(t, 1e-30)))));
            const double u = std::ldexp(1.0, e - 3);
            out[i] = std::copysign(std::nearbyint(t / u) * u, v[i]) * s;
        }
    };
    std::vector<double> key(static_cast<size_t>(n) * kIdxDim), qry(static_cast<size_t>(rows) * H * kIdxDim), want(static_cast<size_t>(rows) * n);
    for (int i = 0; i < n; ++i) {
        double v[kIdxDim], mean = 0, var = 0;
        for (int d = 0; d < kIdxDim; ++d) mean += kw[static_cast<size_t>(i) * 144 + d];
        mean /= kIdxDim;
        for (int d = 0; d < kIdxDim; ++d) var += std::pow(kw[static_cast<size_t>(i) * 144 + d] - mean, 2);
        for (int d = 0; d < kIdxDim; ++d) v[d] = (kw[static_cast<size_t>(i) * 144 + d] - mean) / std::sqrt(var / kIdxDim + 1e-6) * kn[d] + kb[d];
        round8(v, &key[static_cast<size_t>(i) * kIdxDim]);
    }
    for (int h = 0; h < rows * H; ++h) {
        double v[kIdxDim];
        for (int d = 0; d < kIdxDim; ++d) v[d] = iq[static_cast<size_t>(h) * kIdxDim + d];
        round8(v, &qry[static_cast<size_t>(h) * kIdxDim]);
    }
    const std::vector<float> got = scores.host();
    double worst = 0, top = 0;
    bool masked = true;
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < n; ++i) {
            const size_t at = static_cast<size_t>(r) * n + i;
            if (i > pos[r]) {
                masked &= got[at] == -INFINITY;
                continue;
            }
            for (int h = 0; h < H; ++h) {
                double d = 0;
                for (int k = 0; k < kIdxDim; ++k) d += qry[(static_cast<size_t>(r) * H + h) * kIdxDim + k] * key[static_cast<size_t>(i) * kIdxDim + k];
                want[at] += std::max(d, 0.0) * kw[static_cast<size_t>(r) * 144 + kIdxDim + h] * 0.05;
            }
            worst = std::max(worst, std::fabs(got[at] - want[at])), top = std::max(top, std::fabs(want[at]));
        }
    // a code on a rounding tie may go either way after the FP32 layernorm
    expect(masked, "indexer scores: keys past the row are out");
    expect(worst < 2e-3 * top, "indexer scores error " + num(worst / top));
    Dev<float> alone(n);
    oldgpu::idx_scores(qf.p + 5 * H * kIdxDim, qw.p + 5 * H, dpos.p + 5, 1, n, c, alone.p, n, false, nullptr);
    double diff = 0;
    const std::vector<float> one = alone.host();
    for (int i = 0; i <= pos[5]; ++i) diff = std::max<double>(diff, std::fabs(one[i] - got[5 * static_cast<size_t>(n) + i]));
    expect(diff == 0, "indexer scores: a row alone has the same bits, difference " + num(diff));

    Dev<uint8_t> top_scr(std::max<size_t>(idx_topk_scratch_bytes(rows, top_k, n), 1));
    idx_topk(scores.p, n, dpos.p, rows, top_k, n, sel.p, top_scr.p, nullptr);
    const std::vector<int32_t> picked = sel.host();
    bool chosen = true;
    for (int r = 1; r < rows; ++r) {
        std::vector<int32_t> o(static_cast<size_t>(pos[r]) + 1);
        std::iota(o.begin(), o.end(), 0);
        const float* s = got.data() + static_cast<size_t>(r) * n;
        std::stable_sort(o.begin(), o.end(), [&](int32_t a, int32_t b) { return s[a] > s[b]; });
        o.resize(top_k);
        std::sort(o.begin(), o.end());
        chosen &= std::equal(o.begin(), o.end(), picked.begin() + static_cast<size_t>(r) * top_k);
    }
    expect(chosen, "the indexer's top keys");

    Dev<float> cores(static_cast<size_t>(rows) * n);
    Dev<int32_t> sel2(static_cast<size_t>(rows) * top_k);
    oldgpu::idx_scores(qf.p, qw.p, dpos.p, rows, n, c, cores.p, n, true, nullptr);
    const std::vector<float> fast = cores.host();
    double off = 0;
    bool out_too = true;
    for (size_t i = 0; i < fast.size(); ++i) {
        if (got[i] == -INFINITY || fast[i] == -INFINITY) out_too &= got[i] == fast[i];
        else off = std::max<double>(off, std::fabs(fast[i] - got[i]));
    }
    expect(out_too && off < 1e-6 * top, "a prompt's indexer scores against the FP32 ones: " + num(off / top));
    idx_topk(cores.p, n, dpos.p, rows, top_k, n, sel2.p, top_scr.p, nullptr);
    const std::vector<int32_t> picked2 = sel2.host();
    size_t others = 0;
    for (int r = 0; r < rows; ++r) {
        if (pos[r] < top_k) continue;
        const auto a = picked.begin() + static_cast<size_t>(r) * top_k, b = picked2.begin() + static_cast<size_t>(r) * top_k;
        for (int i = 0; i < top_k; ++i) others += !std::binary_search(a, a + top_k, b[i]);
    }
    expect(others == 0, "a prompt's top keys: " + std::to_string(others) + " others");
    oldgpu::idx_scores(qf.p + 5 * H * kIdxDim, qw.p + 5 * H, dpos.p + 5, 1, n, c, alone.p, n, true, nullptr);
    expect(same(alone.host(), 0, fast, 5 * static_cast<size_t>(n), n), "a prompt's indexer scores: a row alone has the same bits");

    Dev<uint8_t> scr(oldgpu::attend_scratch_bytes(rows, top_k));
    Dev<float> out(static_cast<size_t>(rows) * heads * dim), out1(static_cast<size_t>(heads) * dim);
    const float scale = 0.0625f;
    oldgpu::attend(dq.p, static_cast<int64_t>(ld), dpos.p, sel.p, rows, top_k, scale, c, n, scr.p, out.p, false, nullptr);
    std::vector<double> att(out.n);
    for (int r = 0; r < rows; ++r) {
        const int nk = std::min(pos[r] + 1, top_k);
        for (int h = 0; h < heads; ++h) {
            std::vector<double> s(nk);
            const auto key_of = [&](int i) { return static_cast<size_t>(pos[r] >= top_k ? picked[static_cast<size_t>(r) * top_k + i] : i); };
            for (int i = 0; i < nk; ++i)
                for (int d = 0; d < dim; ++d) s[i] += scale * q[r * ld + h * dim + d] * held[key_of(i) * 2 * dim + d];
            const double m = *std::max_element(s.begin(), s.end());
            double l = 0;
            double* o = &att[(static_cast<size_t>(r) * heads + h) * dim];
            for (int i = 0; i < nk; ++i) {
                const double p = std::exp(s[i] - m);
                l += p;
                for (int d = 0; d < dim; ++d) o[d] += p * held[key_of(i) * 2 * dim + dim + d];
            }
            for (int d = 0; d < dim; ++d) o[d] /= l;
        }
    }
    const std::vector<float> batch = out.host();
    const double e = row_error(batch, att, dim);
    expect(e < (fp8 ? 1e-5 : 2e-3), "attention error " + num(e) + rows_of);   // an FP16 row's rounding is in it, an FP8 row's is not
    oldgpu::attend(dq.p + 5 * ld, static_cast<int64_t>(ld), dpos.p + 5, sel.p + 5 * top_k, 1, top_k, scale, c, pos[5] + 1, scr.p, out1.p, false, nullptr);
    expect(same(out1.host(), 0, batch, static_cast<size_t>(5) * heads * dim, static_cast<size_t>(heads) * dim), "attention: a row alone has the same bits" + rows_of);
    oldgpu::attend(dq.p, static_cast<int64_t>(ld), dpos.p, sel.p, rows, top_k, scale, c, n, scr.p, out.p, true, nullptr);
    const std::vector<float> prompt = out.host();
    const double p = row_error(prompt, std::vector<double>(batch.begin(), batch.end()), dim);
    expect(p < 1e-5, "a prompt's attention against the FP32 one: " + num(p) + rows_of);
    oldgpu::attend(dq.p + 5 * ld, static_cast<int64_t>(ld), dpos.p + 5, sel.p + 5 * top_k, 1, top_k, scale, c, pos[5] + 1, scr.p, out1.p, true, nullptr);
    expect(same(out1.host(), 0, prompt, static_cast<size_t>(5) * heads * dim, static_cast<size_t>(heads) * dim), "a prompt's attention: a row alone has the same bits" + rows_of);
}

/// A decoded window as Stage runs it: its rows' outputs against rows fed one by one, and the state after the first rows
/// are kept (the copy taken before the window, gdp_commit and gdp_conv_commit over each mixer's records) against the state there.
void window_state() {
    GdpShape g;
    g.heads = 6, g.n = 3;
    const int layers = 2, rows = 5, ld = g.heads * (1 + g.n), width = g.out_cols(), cc = g.conv_cols();
    const size_t sf = static_cast<size_t>(g.heads) * kGdpV * kGdpK, cf = static_cast<size_t>(g.conv - 1) * cc, rec = static_cast<size_t>(kRows) * cc;
    const std::vector<float> proj = normal(static_cast<size_t>(layers) * rows * cc), ab = normal(static_cast<size_t>(layers) * rows * ld);
    const std::vector<float> w = normal(static_cast<size_t>(cc) * g.conv, 0.5f), a_log = normal(g.heads, 0.3f), dt = normal(g.heads, 0.3f);
    const std::vector<float> state = normal(layers * sf, 0.1f), history = normal(layers * cf);
    Dev<float> dp(proj), dw(w), dl(a_log), dd(dt);
    // one row at a time
    std::vector<std::vector<float>> states, histories;
    std::vector<float> alone;
    {
        Dev<float> st(state), hs(history), da(ab), conv(static_cast<size_t>(cc)), out(static_cast<size_t>(layers) * rows * width);
        for (int r = 0; r < rows; ++r) {
            for (int l = 0; l < layers; ++l) {
                const float* x = dp.p + (static_cast<size_t>(l) * rows + r) * cc;
                float* a = da.p + (static_cast<size_t>(l) * rows + r) * ld;
                gdp_conv_prep(x, cc, dw.p, hs.p + l * cf, 1, g, conv.p, nullptr, a, ld, dl.p, dd.p, nullptr);
                gdp_conv_commit(x, cc, 0, hs.p + l * cf, 1, 1, g, nullptr);
                gdp_scan(conv.p, a, ld, st.p + l * sf, st.p + l * sf, 1, g, out.p + (static_cast<size_t>(l) * rows + r) * width, nullptr);
            }
            states.push_back(st.host()), histories.push_back(hs.host());
        }
        alone = out.host();
    }
    // the window, then every number of kept rows
    Dev<float> st(state), hs(history), before(state), hbefore(history), da(ab), out(static_cast<size_t>(layers) * rows * width);
    Dev<float> rec_in(layers * rec), rec_conv(layers * rec), rec_ab(static_cast<size_t>(layers) * kRows * ld);
    for (int l = 0; l < layers; ++l) {
        const float* x = dp.p + static_cast<size_t>(l) * rows * cc;
        float* a = rec_ab.p + static_cast<size_t>(l) * kRows * ld;
        cudaMemcpy(a, da.p + static_cast<size_t>(l) * rows * ld, static_cast<size_t>(rows) * ld * 4, cudaMemcpyDeviceToDevice);
        gdp_conv_prep(x, cc, dw.p, hs.p + l * cf, rows, g, rec_conv.p + l * rec, rec_in.p + l * rec, a, ld, dl.p, dd.p, nullptr);
        gdp_conv_commit(x, cc, 0, hs.p + l * cf, 1, rows, g, nullptr);
        gdp_scan(rec_conv.p + l * rec, a, ld, st.p + l * sf, st.p + l * sf, rows, g, out.p + static_cast<size_t>(l) * rows * width, nullptr);
    }
    expect(same(out.host(), 0, alone, 0, alone.size()), "a window's rows have the bits of rows fed one by one");
    bool kept_same = same(st.host(), 0, states.back(), 0, layers * sf) && same(hs.host(), 0, histories.back(), 0, layers * cf);
    for (int kept = 1; kept < rows; ++kept) {
        cudaMemcpy(st.p, before.p, layers * sf * 4, cudaMemcpyDeviceToDevice);
        cudaMemcpy(hs.p, hbefore.p, layers * cf * 4, cudaMemcpyDeviceToDevice);
        for (int l = 0; l < layers; ++l) {
            gdp_commit(rec_conv.p + l * rec, rec_ab.p + static_cast<size_t>(l) * kRows * ld, st.p + l * sf, 1, kept, g, nullptr);
            gdp_conv_commit(rec_in.p + l * rec, cc, 0, hs.p + l * cf, 1, kept, g, nullptr);
        }
        kept_same = kept_same && same(st.host(), 0, states[static_cast<size_t>(kept) - 1], 0, layers * sf) &&
                    same(hs.host(), 0, histories[static_cast<size_t>(kept) - 1], 0, layers * cf);
    }
    expect(kept_same, "the state after 1 to 5 kept rows of a window has the bits of those rows fed one by one");
}

/// The prompt's recurrence against gdp_scan, both in FP32, and against itself in two calls.
void recurrence() {
    GdpShape g;
    g.heads = 6, g.n = 3;
    const int rows = 300, cut = 171, ld = g.heads * (1 + g.n), width = g.out_cols();
    std::vector<float> conv = normal(static_cast<size_t>(rows) * g.conv_cols()), ab = normal(static_cast<size_t>(rows) * ld);
    const std::vector<float> state = normal(static_cast<size_t>(g.heads) * kGdpV * kGdpK, 0.1f);
    for (int r = 0; r < rows; ++r) {
        float* row = &conv[static_cast<size_t>(r) * g.conv_cols()];
        for (int i = 0; i < g.heads * (1 + g.n); ++i) {   // q and k have unit length
            double q = 0;
            for (int c = 0; c < kGdpK; ++c) q += row[i * kGdpK + c] * row[i * kGdpK + c];
            for (int c = 0; c < kGdpK; ++c) row[i * kGdpK + c] /= static_cast<float>(std::sqrt(q));
        }
        for (int i = 0; i < ld; ++i) {
            float& x = ab[static_cast<size_t>(r) * ld + i];
            x = i < g.heads ? 1.0f - 0.05f * std::fabs(x) : 2.0f / (1.0f + std::exp(-x));
        }
    }
    Dev<float> dc(conv), da(ab), s0(state), s1(state), s2(state), o0(static_cast<size_t>(rows) * width), o1(o0.n), o2(o0.n);
    gdp_scan(dc.p, da.p, ld, s0.p, s0.p, rows, g, o0.p, nullptr);
    oldgpu::prompt_scan(dc.p, da.p, ld, s1.p, rows, g, o1.p, nullptr);
    oldgpu::prompt_scan(dc.p, da.p, ld, s2.p, cut, g, o2.p, nullptr);
    oldgpu::prompt_scan(dc.p + static_cast<size_t>(cut) * g.conv_cols(), da.p + static_cast<size_t>(cut) * ld, ld, s2.p, rows - cut, g, o2.p + static_cast<size_t>(cut) * width, nullptr);
    const std::vector<float> a = o0.host(), b = o1.host(), sa = s0.host(), sb = s1.host();
    const double e = row_error(b, std::vector<double>(a.begin(), a.end()), width), es = row_error(sb, std::vector<double>(sa.begin(), sa.end()), kGdpK);
    expect(e < 1e-5 && es < 1e-5, "a prompt's recurrence against the FP32 scan: " + num(e) + ", state " + num(es));
    expect(same(o2.host(), 0, b, 0, b.size()) && same(s2.host(), 0, sb, 0, sb.size()), "a prompt's recurrence in two calls has the same bits");
}

void expert_sum() {
    const int rows = 5, k = 10, width = 768;
    const std::vector<float> e = normal(static_cast<size_t>(rows) * k * width), w = normal(static_cast<size_t>(rows) * k), norm = normal(width);
    std::vector<uint8_t> off(static_cast<size_t>(rows) * k);
    std::vector<float> card = e;
    float* host = nullptr;
    cudaHostAlloc(reinterpret_cast<void**>(&host), e.size() * 4, cudaHostAllocMapped);
    std::fill(host, host + e.size(), NAN);
    for (size_t p = 0; p < off.size(); ++p)
        if ((off[p] = rng() & 1)) {
            std::copy_n(&e[p * width], width, host + p * width);
            std::fill_n(&card[p * width], width, NAN);
        }
    std::vector<double> want(static_cast<size_t>(rows) * width);
    for (int r = 0; r < rows; ++r) {
        double sq = 0;
        double* o = &want[static_cast<size_t>(r) * width];
        for (int c = 0; c < width; ++c) {
            for (int j = 0; j < k; ++j) o[c] += static_cast<double>(w[r * k + j]) * e[(static_cast<size_t>(r) * k + j) * width + c];
            sq += o[c] * o[c];
        }
        for (int c = 0; c < width; ++c) o[c] *= norm[c] / std::sqrt(sq / width + 1e-5);
    }
    Dev<float> de(card), dw(w), dn(norm), out(want.size());
    Dev<uint8_t> doff(off);
    oldgpu::latent_combine_split(de.p, host, doff.p, dw.p, rows, k, width, dn.p, 1e-5f, out.p, nullptr);
    const double err = row_error(out.host(), want, width);
    expect(err < 1e-6, "routed experts' sum error " + num(err));
    cudaFreeHost(host);
}

void token_rows() {
    const int rows = 3, width = 3072;
    for (const bool q8 : {true, false}) {
        std::vector<uint8_t> coded(static_cast<size_t>(rows) * (q8 ? width / 32 * 34 : width * 2));
        for (uint8_t& b : coded) b = static_cast<uint8_t>(rng());
        std::vector<float> want(static_cast<size_t>(rows) * width);
        if (q8)
            for (size_t b = 0; b < want.size() / 32; ++b) {
                coded[b * 34 + 1] &= 0xbf;   // a finite scale
                basalt::dequantize_q8_0(&coded[b * 34], &want[b * 32]);
            }
        else
            for (size_t i = 0; i < want.size(); ++i) {
                coded[i * 2 + 1] &= 0xbf;
                want[i] = basalt::bf16_to_fp32(basalt::read_u16(&coded[i * 2]));
            }
        Dev<uint8_t> d(coded);
        Dev<float> out(want.size() * kStreams);
        oldgpu::embed_coded(d.p, q8, rows, width, out.p, nullptr);
        const std::vector<float> got = out.host();
        bool equal = true;
        for (size_t r = 0; r < static_cast<size_t>(rows); ++r)
            for (size_t s = 0; s < static_cast<size_t>(kStreams); ++s) equal &= same(got, (r * kStreams + s) * width, want, r * width, width);
        expect(equal, std::string("token rows in ") + (q8 ? "Q8_0" : "BF16") + " have the host's bits in every stream");
    }
    // a picture's rows
    const std::vector<float> want = normal(static_cast<size_t>(rows) * width, 2.0f);
    Dev<float> d(want);
    Dev<float> out(want.size() * kStreams);
    oldgpu::embed_rows(d.p, rows, width, out.p, nullptr);
    const std::vector<float> got = out.host();
    bool equal = true;
    for (size_t r = 0; r < static_cast<size_t>(rows); ++r)
        for (size_t s = 0; s < static_cast<size_t>(kStreams); ++s) equal &= same(got, (r * kStreams + s) * width, want, r * width, width);
    expect(equal, "rows given in FP32 are the same bits in every stream");
}

void layernorm_rows() {
    const int rows = 6, width = 3072;
    const std::vector<float> x = normal(static_cast<size_t>(rows) * width, 3.0f), a = normal(width), b = normal(width);
    std::vector<double> want(x.size());
    for (int r = 0; r < rows; ++r) {
        const float* v = &x[static_cast<size_t>(r) * width];
        const double mean = std::accumulate(v, v + width, 0.0) / width;
        double var = 0;
        for (int i = 0; i < width; ++i) var += (v[i] - mean) * (v[i] - mean) / width;
        for (int i = 0; i < width; ++i) want[static_cast<size_t>(r) * width + i] = (v[i] - mean) / std::sqrt(var + 1e-6) * a[i] + b[i];
    }
    Dev<float> dx(x), da(a), dbb(b), out(x.size());
    oldgpu::layernorm(dx.p, da.p, dbb.p, rows, width, 1e-6f, out.p, nullptr);
    const double e = row_error(out.host(), want, width);
    expect(e < 1e-6, "layernorm error " + num(e));
}

}  // namespace

int main() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return std::printf("no card\n"), 77;
    for (int d = 0; d < cards; ++d) {
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, d);
        cudaSetDevice(d);
        std::printf("%s (sm_%d%d)\n", p.name, p.major, p.minor);
        dense_products();
        q8_products();
        routed_experts();
        for (const bool fp8 : {false, true}) sparse_attention(fp8);
        recurrence();
        window_state();
        expert_sum();
        token_rows();
        layernorm_rows();
        const cudaError_t e = cudaGetLastError();
        expect(e == cudaSuccess, std::string("CUDA state ") + cudaGetErrorString(e));
    }
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures != 0;
}
