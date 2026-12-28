// src/models/museglimmer/oldgpu/kernels_parity.cpp - the attention, the drafter's convolutions and the picks against double
// references, on every visible card, and each row alone against the same row among others.
#include "models/museglimmer/oldgpu/kernels.hpp"
#include "oldgpu/gqa_cores.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace basalt::models::museglimmer;

constexpr size_t D = kHeadDim;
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
        cudaMemset(p, 0, n * sizeof(T));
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
double half(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e ? std::ldexp(1024 + m, e - 25) : std::ldexp(m, -24);
    return h & 0x8000 ? -v : v;
}
/// The largest error over the largest reference value of a row.
double row_error(const float* got, const std::vector<double>& want, size_t width) {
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

/// Head `x` as prepare leaves it, in double.
std::vector<double> prepared(const float* x, const float* weight, double scale, double eps, int64_t pos, int rot, double base, bool adjacent) {
    std::vector<double> y(D), z;
    double s = 0;
    for (size_t i = 0; i < D; ++i) s += static_cast<double>(x[i]) * x[i];
    for (size_t i = 0; i < D; ++i) y[i] = x[i] / std::sqrt(s / D + eps) * scale * (weight ? weight[i] : 1.0);
    z = y;
    for (size_t i = 0; i < static_cast<size_t>(rot); ++i) {
        const double a = static_cast<double>(pos) * std::pow(base, -2.0 * static_cast<double>(i) / D);
        const size_t u = adjacent ? 2 * i : i, v = adjacent ? 2 * i + 1 : i + D / 2;
        z[u] = y[u] * std::cos(a) - y[v] * std::sin(a), z[v] = y[v] * std::cos(a) + y[u] * std::sin(a);
    }
    return z;
}

/// Rows of attention over the cells as they are, in double.
std::vector<double> attended(const std::vector<float>& q, const std::vector<float>* gate, const std::vector<uint16_t>& k, const std::vector<uint16_t>& v,
                             const oldgpu::Attend& a, int rows) {
    const size_t heads = static_cast<size_t>(a.sh.n_head), kvs = static_cast<size_t>(a.sh.n_kv);
    std::vector<double> out(static_cast<size_t>(rows) * heads * D);
    for (int r = 0; r < rows; ++r)
        for (size_t h = 0; h < heads; ++h) {
            const int64_t pos = a.pos0 + r, lo = std::max<int64_t>(a.first, a.sh.window ? pos - a.sh.window + 1 : 0), hi = a.last >= 0 ? a.last : pos;
            const size_t at = (static_cast<size_t>(r) * heads + h) * D, kv = h / (heads / kvs);
            std::vector<double> s;
            double top = -INFINITY, sum = 0;
            for (int64_t p = lo; p <= hi; ++p) {
                const size_t cell = (static_cast<size_t>(p % a.kv.cap) * kvs + kv) * D;
                double x = 0;
                for (size_t i = 0; i < D; ++i) x += static_cast<double>(q[at + i]) * half(k[cell + i]);
                s.push_back(x), top = std::max(top, x);
            }
            for (double& x : s) x = std::exp(x - top), sum += x;
            for (int64_t p = lo; p <= hi; ++p) {
                const size_t cell = (static_cast<size_t>(p % a.kv.cap) * kvs + kv) * D;
                for (size_t i = 0; i < D; ++i) out[at + i] += s[static_cast<size_t>(p - lo)] / sum * half(v[cell + i]);
            }
            for (size_t i = 0; gate && i < D; ++i) out[at + i] /= 1 + std::exp(-static_cast<double>((*gate)[at + i]));
        }
    return out;
}

struct Case {
    const char* name;
    oldgpu::LayerShape sh;
    int64_t cap;
    bool block;      ///< a drafter's: weighted norms, no gate, every row sees the whole block
    bool causal = false;   ///< or the block's rows up to its own, and no key of the context's first positions
};

void attention(const Case& c, int64_t positions, int rows) {
    const size_t heads = static_cast<size_t>(c.sh.n_head), kvs = static_cast<size_t>(c.sh.n_kv), R = static_cast<size_t>(rows);
    constexpr double kBase = 5e5;
    std::vector<float> lo(rope_lo_floats(D)), hi(rope_hi_floats(D, positions + rows)), lo_model(lo.size()), hi_model(hi.size());
    basalt::oldgpu::gqa::rope_tables(D, D / 2, kBase, positions + rows, lo.data(), hi.data());
    rope_tables(D, D / 2, kBase, positions + rows, lo_model.data(), hi_model.data());
    expect(lo == lo_model && hi == hi_model, std::string(c.name) + ": the rotary tables have the bits of the model's own");
    Dev<float> lo_d(lo), hi_d(hi);
    const auto weight = normal(D, 0.2f);
    Dev<float> weight_d(weight);
    Dev<uint16_t> kc(static_cast<size_t>(c.cap) * kvs * D), vc(static_cast<size_t>(c.cap) * kvs * D);
    oldgpu::Prepare p;
    p.q_scale = 3.87f / std::sqrt(static_cast<float>(D)), p.rope = {lo_d.p, hi_d.p}, p.sh = c.sh, p.kv.k = kc.p, p.kv.v = vc.p, p.kv.cap = c.cap;
    if (c.block) p.q_weight = p.k_weight = weight_d.p;
    p.adjacent = !c.block;
    // the cells of every position before the rows
    for (int64_t at = 0; at < positions;) {
        const int n = static_cast<int>(std::min<int64_t>(512, positions - at));
        Dev<float> k(normal(static_cast<size_t>(n) * kvs * D, 2.0f)), v(normal(static_cast<size_t>(n) * kvs * D, 3.0f));
        p.k = k.p, p.v = v.p, p.pos0 = at;
        oldgpu::prepare(p, n, nullptr);
        at += n;
    }
    auto q = normal(R * heads * D, 2.0f);
    const auto k = normal(R * kvs * D, 2.0f), v = normal(R * kvs * D, 3.0f), gate = normal(R * heads * D);
    // some queries near a key, so that a few keys hold most of a head's weight
    for (size_t h = 0; h < R * heads; h += 3)
        for (size_t i = 0; i < D; ++i) q[h * D + i] += 3 * k[(h / heads * kvs) * D + i];
    Dev<float> qd(q), kd(k), vd(v), gd(gate), qo(q.size());
    p.q = qd.p, p.k = kd.p, p.v = vd.p, p.q_out = qo.p, p.pos0 = positions;
    oldgpu::prepare(p, rows, nullptr);
    const auto ready = qo.host();
    const auto cells_k = kc.host(), cells_v = vc.host();
    double worst = 0, worst_k = 0;
    for (size_t r = 0; r < R; r += 7) {
        const int64_t pos = positions + static_cast<int64_t>(r);
        const float* w = c.block ? weight.data() : nullptr;
        for (size_t h = 0; h < heads; ++h)
            worst = std::max(worst, row_error(ready.data() + (r * heads + h) * D, prepared(q.data() + (r * heads + h) * D, w, p.q_scale, p.eps, pos, c.sh.rot, kBase, p.adjacent), D));
        for (size_t h = 0; h < kvs; ++h) {
            std::vector<float> got(D);
            for (size_t i = 0; i < D; ++i) got[i] = static_cast<float>(half(cells_k[(static_cast<size_t>(pos % c.cap) * kvs + h) * D + i]));
            worst_k = std::max(worst_k, row_error(got.data(), prepared(k.data() + (r * kvs + h) * D, w, 1, p.eps, pos, c.sh.rot, kBase, p.adjacent), D));
        }
    }
    expect(worst < 2e-6 && worst_k < 6e-4, std::string(c.name) + ": prepare, queries " + num(worst) + ", FP16 keys " + num(worst_k));

    oldgpu::Attend a;
    a.q = qo.p, a.pos0 = positions, a.sh = c.sh, a.kv = p.kv, a.gate = c.block ? nullptr : gd.p;
    if (c.block && !c.causal) a.last = positions + rows - 1;
    if (c.causal) a.first = positions / 2;
    const int seen = std::min(rows, 16);
    const auto want = attended(ready, c.block ? nullptr : &gate, cells_k, cells_v, a, seen);
    Dev<float> out(R * heads * D), one(heads * D);
    Dev<uint8_t> scratch(oldgpu::attend_scratch_bytes(seen, positions + rows, c.sh.n_kv));
    a.out = out.p;
    oldgpu::attend_rows(a, seen, scratch.p, nullptr);
    const auto got = out.host();
    double e = row_error(got.data(), want, D);
    expect(e < 5e-6, std::string(c.name) + ": attend_rows " + num(e));
    bool same = true;
    for (const int r : {0, 3, seen - 1}) {
        oldgpu::Attend b = a;
        const size_t at = static_cast<size_t>(r) * heads * D;
        b.q += at, b.pos0 += r, b.out = one.p;
        if (b.gate) b.gate += at;
        oldgpu::attend_rows(b, 1, scratch.p, nullptr);
        same = same && std::memcmp(one.host().data(), got.data() + at, heads * D * 4) == 0;
    }
    expect(same, std::string(c.name) + ": a row alone has the bits it has among others");
    const auto time = [&](auto&& f) {
        cudaEvent_t t0, t1;
        cudaEventCreate(&t0), cudaEventCreate(&t1);
        float ms = 0;
        cudaDeviceSynchronize();
        cudaEventRecord(t0);
        for (int i = 0; i < 20; ++i) f();
        cudaEventRecord(t1), cudaEventSynchronize(t1), cudaEventElapsedTime(&ms, t0, t1);
        cudaEventDestroy(t0), cudaEventDestroy(t1);
        return ms / 20;
    };
    uint32_t bits = 2166136261u;   // equal in two builds: the same arithmetic
    for (size_t i = 0; i < static_cast<size_t>(seen) * heads * D; ++i) bits = (bits ^ std::bit_cast<uint32_t>(got[i])) * 16777619u;
    std::printf("       attend_rows at %lld, bits %08x:", static_cast<long long>(positions), bits);
    for (const int n : {1, 2, 4, 8, seen})
        if (n <= seen) std::printf(" %d rows %.3f ms", n, time([&] { oldgpu::attend_rows(a, n, scratch.p, nullptr); }));
    std::printf("\n");
    if (c.block) return;
    oldgpu::attend_prompt(a, seen, scratch.p, nullptr);
    const auto tiled = out.host();
    e = row_error(tiled.data(), want, D);
    expect(e < 5e-6, std::string(c.name) + ": attend_prompt " + num(e));
    same = true;
    for (const int r : {0, 3, seen - 1}) {
        oldgpu::Attend b = a;
        const size_t at = static_cast<size_t>(r) * heads * D;
        b.q += at, b.pos0 += r, b.out = one.p;
        if (b.gate) b.gate += at;
        oldgpu::attend_prompt(b, 1, scratch.p, nullptr);
        same = same && std::memcmp(one.host().data(), tiled.data() + at, heads * D * 4) == 0;
    }
    expect(same, std::string(c.name) + ": attend_prompt, a row alone has the bits it has among others");
    std::printf("       attend_prompt of %d rows: %.3f ms\n", seen, time([&] { oldgpu::attend_prompt(a, seen, scratch.p, nullptr); }));
    // a whole chunk against the rows' own kernel
    Dev<uint8_t> more(oldgpu::attend_scratch_bytes(rows, positions + rows, c.sh.n_kv));
    oldgpu::attend_rows(a, rows, more.p, nullptr);
    const auto by_rows = out.host();
    oldgpu::attend_prompt(a, rows, more.p, nullptr);
    const auto chunk = out.host();
    double most = 0;
    for (size_t h = 0; h < R * heads; ++h) most = std::max(most, row_error(chunk.data() + h * D, std::vector<double>(by_rows.begin() + static_cast<std::ptrdiff_t>(h * D), by_rows.begin() + static_cast<std::ptrdiff_t>((h + 1) * D)), D));
    expect(most < 1e-5, std::string(c.name) + ": attend_prompt of " + std::to_string(rows) + " rows against attend_rows, a head " + num(most));
    if (!oldgpu::attend_cores()) return;
    oldgpu::attend_chunk(a, rows, nullptr);
    const auto whole = out.host();
    e = row_error(whole.data(), want, D);
    expect(e < 3e-3, std::string(c.name) + ": attend_chunk " + num(e));
    if (const int m = rows / 2 | 1; m < rows) {
        oldgpu::Attend b = a;
        const size_t at = static_cast<size_t>(m) * heads * D;
        b.q += at, b.pos0 += m, b.out += at;
        if (b.gate) b.gate += at;
        oldgpu::attend_chunk(a, m, nullptr), oldgpu::attend_chunk(b, rows - m, nullptr);
        expect(out.host() == whole, std::string(c.name) + ": a prompt's rows have the same bits in two calls");
    }
    std::printf("       attend_chunk of %d: %.3f ms\n", rows, time([&] { oldgpu::attend_chunk(a, rows, nullptr); }));
    // the shared kernel of src/oldgpu on the same cores
    namespace gqa = basalt::oldgpu::gqa;
    gqa::Cores sc;
    sc.q = a.q, sc.pos0 = a.pos0, sc.gate = a.gate, sc.sh = a.sh, sc.kv = a.kv, sc.out = a.out;
    const char* why = nullptr;
    if (!gqa::cores_can(sc, why)) return;
    gqa::attend_on_cores(sc, rows, nullptr);
    const auto shared = out.host();
    e = row_error(shared.data(), want, D);
    expect(e < 3e-3, std::string(c.name) + ": attend_on_cores " + num(e));
    bool own = true;
    for (const int r : {0, rows / 2, rows - 1}) {
        gqa::Cores b = sc;
        const size_t at = static_cast<size_t>(r) * heads * D;
        b.q += at, b.pos0 += r, b.out = one.p;
        if (b.gate) b.gate += at;
        gqa::attend_on_cores(b, 1, nullptr);
        own = own && std::memcmp(one.host().data(), shared.data() + at, heads * D * 4) == 0;
    }
    expect(own, std::string(c.name) + ": attend_on_cores, a row alone has the bits it has in a chunk");
    if (const int m = rows / 2 | 1; m < rows) {
        gqa::Cores b = sc;
        const size_t at = static_cast<size_t>(m) * heads * D;
        b.q += at, b.pos0 += m, b.out += at;
        if (b.gate) b.gate += at;
        gqa::attend_on_cores(sc, m, nullptr), gqa::attend_on_cores(b, rows - m, nullptr);
        expect(out.host() == shared, std::string(c.name) + ": attend_on_cores, the same bits in two calls");
    }
    // a few rows: the keys in parts, a row's parts its own
    Dev<float> room(gqa::cores_scratch_floats(sc, seen));
    gqa::attend_few_on_cores(sc, seen, room.p, nullptr);
    const auto few = out.host();
    e = row_error(few.data(), want, D);
    expect(e < 3e-3, std::string(c.name) + ": attend_few_on_cores " + num(e));
    own = true;
    for (const int r : {0, seen / 2, seen - 1}) {
        gqa::Cores b = sc;
        const size_t at = static_cast<size_t>(r) * heads * D;
        b.q += at, b.pos0 += r, b.out = one.p;
        if (b.gate) b.gate += at;
        gqa::attend_few_on_cores(b, 1, room.p, nullptr);
        own = own && std::memcmp(one.host().data(), few.data() + at, heads * D * 4) == 0;
    }
    expect(own, std::string(c.name) + ": attend_few_on_cores, a row alone has the bits it has in a window");
}

void picks() {
    constexpr int64_t V = 202048;
    constexpr int R = 3;
    auto x = normal(static_cast<size_t>(V) * R, 5.0f);
    x[17] = x[90000] = 99.0f, x[V + 5] = x[V + 4] = 98.0f;   // ties: the lower id first
    const int parts = oldgpu::top_parts(V);
    Dev<float> xd(x);
    Dev<oldgpu::TopPart> top(static_cast<size_t>(parts) * R);
    oldgpu::top_rows(xd.p, V, R, V, top.p, nullptr);
    const auto got = top.host();
    bool ok = true;
    for (int r = 0; r < R; ++r) {
        std::vector<std::pair<float, int32_t>> all, want;
        for (int i = 0; i < parts; ++i)
            for (int k = 0; k < oldgpu::kTopRow; ++k) all.emplace_back(-got[static_cast<size_t>(r * parts + i)].value[k], got[static_cast<size_t>(r * parts + i)].id[k]);
        for (int64_t i = 0; i < V; ++i) want.emplace_back(-x[static_cast<size_t>(r * V + i)], static_cast<int32_t>(i));
        std::sort(all.begin(), all.end());
        std::partial_sort(want.begin(), want.begin() + oldgpu::kTopRow, want.end());
        ok = ok && std::equal(want.begin(), want.begin() + oldgpu::kTopRow, all.begin());
    }
    expect(ok, "top_rows: each row's 16 best tokens");
}

void convolution() {
    constexpr int R = 16, W = 6656, G = 16, S = W / G;
    const auto x = normal(static_cast<size_t>(R) * W), dyn = normal(static_cast<size_t>(R) * 4 * S), base = normal(2 * W);
    Dev<float> xd(x), dd(dyn), bd(base), out(x.size());
    oldgpu::block_conv(xd.p, dd.p, 4 * S, bd.p, R, W, G, out.p, nullptr);
    std::vector<double> want(x.size());
    for (size_t r = 0; r < R; ++r)
        for (size_t i = 0; i < W; ++i) {
            const float* k = dyn.data() + r * 4 * S;
            want[r * W + i] = (static_cast<double>(k[i / G]) + base[i]) * x[r * W + i];
            if (r > 0) want[r * W + i] += (static_cast<double>(k[S + i / G]) + base[W + i]) * x[(r - 1) * W + i];
        }
    const double e = row_error(out.host().data(), want, W);
    expect(e < 1e-6, "block_conv " + num(e));
}

}  // namespace

int main() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return std::printf("no card\n"), 77;
    for (int d = 0; d < cards; ++d) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, d);
        cudaSetDevice(d);
        std::printf("%s\n", prop.name);
        rng.seed(7);
        oldgpu::LayerShape window, global, block, eight;
        window.n_head = global.n_head = block.n_head = 32, window.n_kv = global.n_kv = 2, block.n_kv = 8;
        eight.n_head = 16, eight.n_kv = 2;
        window.window = block.window = eight.window = 2048, window.rot = block.rot = eight.rot = 64;
        attention({"window", window, 4096, false}, 5000, 512);
        attention({"window, first rows", window, 4096, false}, 0, 130);
        attention({"global", global, 8192, false}, 6000, 512);
        attention({"drafter", block, 2560, true}, 5000, 16);
        attention({"drafter, eight query heads a key head, causal", eight, 4096, true, true}, 3000, 8);
        picks();
        convolution();
    }
    std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
