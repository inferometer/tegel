// src/models/nemotronh/oldgpu/kernels_parity.cpp - the Mamba-2 mixer, the attention and the glue against FP64 on every
// visible card, each row in any division of the rows into calls, and the FP32 results of one card against the next.
#include "models/nemotronh/oldgpu/kernels.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/core/device.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace basalt::models::nemotronh::oldgpu;

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) ++failures;
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}
void below(double err, double most, const std::string& what) {
    char b[64];
    std::snprintf(b, sizeof b, ": off by %.2g of the row's largest", err);
    expect(err <= most, what + b);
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

using Floats = std::vector<float>;
using Doubles = std::vector<double>;

Floats normal(std::mt19937& rng, size_t n, float s = 1.0f, float mean = 0.0f) {
    std::normal_distribution<float> d(mean, s);
    Floats v(n);
    for (float& x : v) x = d(rng);
    return v;
}
/// The largest error over the largest reference value of a row.
double row_error(const Floats& got, const Doubles& want, size_t width) {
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

/// What the first card computed, for the next ones.
std::map<std::string, Floats> first;
void as_first_card(const std::string& what, const Floats& got) {
    const auto [it, added] = first.emplace(what, got);
    if (!added) expect(std::memcmp(it->second.data(), got.data(), got.size() * 4) == 0, what + ": the first card's bits");
}

double silu(double x) { return x / (1.0 + std::exp(-x)); }

void mamba() {
    std::mt19937 rng(11);
    const MambaShape s{64, 8};
    const int rows = 150, inner = s.inner(), cols = s.conv(), width = s.proj();
    const Floats proj = normal(rng, static_cast<size_t>(rows) * width), conv = normal(rng, static_cast<size_t>(cols) * kTaps, 0.5f), bias = normal(rng, cols, 0.1f),
                 d = normal(rng, s.heads), norm = normal(rng, inner, 0.2f, 1.0f), history0 = normal(rng, s.conv_floats()), state0 = normal(rng, s.scan_floats(), 0.3f);
    Floats a(s.heads), dt_bias(s.heads);
    for (int h = 0; h < s.heads; ++h) a[h] = -1.0f - static_cast<float>(h % 16), dt_bias[h] = -static_cast<float>(h) * 0.3f;   // steps from 1 to 1e-9

    Doubles in(static_cast<size_t>(rows) * cols), out(static_cast<size_t>(rows) * inner), state(state0.begin(), state0.end());
    Doubles gated(out.size());
    const auto input = [&](int r, int c) { return static_cast<double>(r < 0 ? history0[static_cast<size_t>(r + kTaps - 1) * cols + c] : proj[static_cast<size_t>(r) * width + inner + c]); };
    for (int r = 0; r < rows; ++r) {
        double* x = in.data() + static_cast<size_t>(r) * cols;
        for (int c = 0; c < cols; ++c) {
            double y = bias[c];
            for (int k = 0; k < kTaps; ++k) y += conv[static_cast<size_t>(c) * kTaps + k] * input(r - kTaps + 1 + k, c);
            x[c] = silu(y);
        }
        for (int h = 0; h < s.heads; ++h) {
            const double dt = std::log1p(std::exp(static_cast<double>(proj[static_cast<size_t>(r) * width + inner + cols + h]) + dt_bias[h])), decay = std::exp(dt * a[h]);
            const double *b = x + inner + h / (s.heads / s.groups) * kState, *c = b + s.groups * kState;
            for (int v = 0; v < kHeadDim; ++v) {
                double* st = state.data() + (static_cast<size_t>(h) * kHeadDim + v) * kState;
                double y = 0;
                for (int i = 0; i < kState; ++i) st[i] = decay * st[i] + dt * x[h * kHeadDim + v] * b[i], y += st[i] * c[i];
                out[static_cast<size_t>(r) * inner + h * kHeadDim + v] = y + d[h] * x[h * kHeadDim + v];
            }
        }
        for (int g = 0; g < inner; g += kNormGroup) {
            double sq = 0;
            for (int i = g; i < g + kNormGroup; ++i) {
                double& y = gated[static_cast<size_t>(r) * inner + i];
                y = out[static_cast<size_t>(r) * inner + i] * silu(proj[static_cast<size_t>(r) * width + i]), sq += y * y;
            }
            for (int i = g; i < g + kNormGroup; ++i) gated[static_cast<size_t>(r) * inner + i] *= norm[i] / std::sqrt(sq / kNormGroup + 1e-5);
        }
    }

    Dev<float> dp(proj), dconv(conv), dbias(bias), da(a), dd(d), ddt(dt_bias), dn(norm), din(in.size()), dsteps(static_cast<size_t>(rows) * s.heads * 2), dout(out.size());
    MambaWeights w;
    w.conv = dconv.p, w.conv_bias = dbias.p, w.a = da.p, w.d = dd.p, w.dt_bias = ddt.p, w.norm = dn.p;
    struct Result {
        Floats scan, gated, state, history;
    };
    const auto run = [&](const std::vector<int>& calls) {
        Dev<float> hist(history0), st(state0);
        Result res;
        int r = 0;
        for (const int n : calls) {
            const float* p = dp.p + static_cast<size_t>(r) * width;
            float* o = dout.p + static_cast<size_t>(r) * inner;
            mamba_inputs(p, w, s, hist.p, n, din.p + static_cast<size_t>(r) * cols, dsteps.p + static_cast<size_t>(r) * s.heads * 2, nullptr);
            mamba_scan(din.p + static_cast<size_t>(r) * cols, dsteps.p + static_cast<size_t>(r) * s.heads * 2, w.d, s, st.p, n, o, nullptr);
            r += n;
        }
        res.scan = dout.host();
        mamba_gate_norm(dout.p, dp.p, w.norm, 1e-5f, s, rows, nullptr);
        res.gated = dout.host(), res.state = st.host(), res.history = hist.host();
        return res;
    };
    const Result whole = run({rows});
    below(row_error(din.host(), in, cols), 2e-6, "mamba: the convolved inputs");
    below(row_error(whole.scan, out, inner), 5e-6, "mamba: the scan");
    below(row_error(whole.state, state, static_cast<size_t>(kHeadDim) * kState), 1e-5, "mamba: the state behind it, by head");
    below(row_error(whole.gated, gated, inner), 5e-6, "mamba: the gated norm");
    Floats last;
    for (int r = rows - kTaps + 1; r < rows; ++r) {
        const float* x = proj.data() + static_cast<size_t>(r) * width + inner;
        last.insert(last.end(), x, x + cols);
    }
    expect(whole.history == last, "mamba: the convolution's history");
    const auto same = [](const Floats& x, const Floats& y) { return std::memcmp(x.data(), y.data(), x.size() * 4) == 0; };
    for (const auto& [name, calls] : {std::pair{"single rows", std::vector<int>(rows, 1)}, std::pair{"calls of 2, 1, 3, 64, 80 rows", std::vector<int>{2, 1, 3, 64, 80}}}) {
        const Result r = run(calls);
        expect(same(r.scan, whole.scan) && same(r.state, whole.state) && same(r.history, whole.history), std::string("mamba: the same bits in ") + name);
    }
    // a decoded window of which a session keeps the first rows: the state before it comes back and those rows run again
    for (const int kept : {1, 2, 4, 7}) {
        const int before = 9, window = 8;
        Dev<float> hist(history0), st(state0), hist0(history0.size()), st0(state0.size());
        const auto pass = [&](int from, int n) {
            mamba_inputs(dp.p + static_cast<size_t>(from) * width, w, s, hist.p, n, din.p, dsteps.p, nullptr);
            mamba_scan(din.p, dsteps.p, w.d, s, st.p, n, dout.p, nullptr);
        };
        for (int r = 0; r < before; ++r) pass(r, 1);
        cudaMemcpy(hist0.p, hist.p, hist.n * 4, cudaMemcpyDeviceToDevice), cudaMemcpy(st0.p, st.p, st.n * 4, cudaMemcpyDeviceToDevice);
        pass(before, window);
        cudaMemcpy(hist.p, hist0.p, hist.n * 4, cudaMemcpyDeviceToDevice), cudaMemcpy(st.p, st0.p, st.n * 4, cudaMemcpyDeviceToDevice);
        pass(before, kept);
        const Result one = run(std::vector<int>(static_cast<size_t>(before + kept), 1));
        expect(same(st.host(), one.state) && same(hist.host(), one.history), "mamba: a window of 8 rows with " + std::to_string(kept) + " kept leaves the state of single rows");
    }
    as_first_card("mamba: the gated norm", whole.gated);
    as_first_card("mamba: the state", whole.state);
}

void attention(int device, int64_t pos0, int rows) {
    std::mt19937 rng(12);
    const int kv_heads = 2, heads = kv_heads * kGroupHeads;
    const int64_t keys = pos0 + rows;
    const std::string what = "attention at " + std::to_string(pos0) + ", " + std::to_string(rows) + " rows";
    const size_t qw = static_cast<size_t>(heads) * kAttnDim, kw = static_cast<size_t>(kv_heads) * kAttnDim;
    Floats q = normal(rng, rows * qw), k = normal(rng, static_cast<size_t>(keys) * kw, 1.5f), v = normal(rng, static_cast<size_t>(keys) * kw);
    for (size_t i = 0; i < q.size(); ++i) q[i] *= 1.0f + 3.0f * static_cast<float>(i / qw % 3);   // every third row attends evenly, the others to few keys
    Dev<float> dq(q), dk(k), dv(v), out(q.size());
    Dev<uint16_t> kv(static_cast<size_t>(keys) * kv_row_values(kv_heads));
    for (int64_t p = 0; p < keys; p += 100) kv_store(dk.p + p * static_cast<int64_t>(kw), dv.p + p * static_cast<int64_t>(kw), kv_heads, p, static_cast<int>(std::min<int64_t>(100, keys - p)), kv.p, nullptr);
    // the reference works from the cells, so that the cache's rounding is measured apart from the sums'
    const auto cells = kv.host();
    double rounded = 0;
    for (size_t p = 0; p < static_cast<size_t>(keys); ++p)
        for (int g = 0; g < kv_heads; ++g)
            for (int i = 0; i < kAttnDim; ++i) {
                const uint16_t* c = cells.data() + p * kv_row_values(kv_heads) + static_cast<size_t>(g) * 2 * kAttnDim + i;
                const size_t at = p * kw + static_cast<size_t>(g) * kAttnDim + i;
                const float key = basalt::fp16_to_fp32(c[0]), value = basalt::fp16_to_fp32(c[kAttnDim]);
                rounded = std::max<double>({rounded, std::fabs(key - k[at]), std::fabs(value - v[at])});
                k[at] = key, v[at] = value;
            }
    expect(rounded <= 4e-3, what + ": the cells");   // half a step of FP16 between 4 and 8, or 8 and 16
    Doubles want(q.size());
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < heads; ++h) {
            const float* qr = q.data() + r * qw + static_cast<size_t>(h) * kAttnDim;
            const int g = h / kGroupHeads;
            Doubles p(static_cast<size_t>(pos0 + r + 1));
            double top = -INFINITY, sum = 0;
            for (size_t j = 0; j < p.size(); ++j) {
                double dot = 0;
                for (int i = 0; i < kAttnDim; ++i) dot += static_cast<double>(qr[i]) * k[j * kw + static_cast<size_t>(g) * kAttnDim + i];
                p[j] = dot / std::sqrt(static_cast<double>(kAttnDim)), top = std::max(top, p[j]);
            }
            for (double& x : p) x = std::exp(x - top), sum += x;
            double* o = want.data() + r * qw + static_cast<size_t>(h) * kAttnDim;
            for (size_t j = 0; j < p.size(); ++j)
                for (int i = 0; i < kAttnDim; ++i) o[i] += p[j] / sum * v[j * kw + static_cast<size_t>(g) * kAttnDim + i];
        }
    Dev<uint8_t> scratch(attend_scratch_bytes(rows, keys, kv_heads));
    attend(dq.p, kv_heads, pos0, rows, kv.p, scratch.p, out.p, nullptr);
    const Floats all = out.host();
    below(row_error(all, want, qw), 2e-5, what + ": FP32 over the FP16 cache");
    bool alone = true;
    for (int r = 0; r < rows; ++r) {
        attend(dq.p + r * qw, kv_heads, pos0 + r, 1, kv.p, scratch.p, out.p, nullptr);
        alone = alone && std::memcmp(out.host().data(), all.data() + r * qw, qw * 4) == 0;
    }
    expect(alone, what + ": the same bits row by row");
    as_first_card(what, all);
    // a long prompt's rows, in one call and cut otherwise
    const auto prompt = [&](const auto& attend_rows, double most, const std::string& how) {
        attend_rows(dq.p, pos0, rows, out.p);
        const Floats many = out.host();
        below(row_error(many, want, qw), most, what + how);
        bool same = true;
        for (const int cut : {1, 3, 4, 21})
            for (int r = 0; r < rows; r += cut) {
                const int n = std::min(cut, rows - r);
                attend_rows(dq.p + r * qw, pos0 + r, n, out.p);
                const Floats some = out.host();
                same = same && std::memcmp(some.data(), many.data() + r * qw, static_cast<size_t>(n) * qw * 4) == 0;
            }
        expect(same, what + how + ", the same bits in any call");
        return many;
    };
    as_first_card(what + ", a long prompt's in FP32", prompt([&](const float* rq, int64_t p, int n, float* o) { attend_prompt_fp32(rq, kv_heads, p, n, kv.p, o, nullptr); },
                                                            2e-5, ", a long prompt's in FP32"));
    const int piece = attend_prompt_fp32_rows(512, kv_heads, device);
    expect(piece > 256 && piece <= 512, what + ": a call of " + std::to_string(piece) + " of at most 512 rows fills the card");
    if (basalt::core::device_tensor_cores(device))
        prompt([&](const float* rq, int64_t p, int n, float* o) { attend_prompt(rq, kv_heads, p, n, kv.p, o, nullptr); }, 4e-3, ", on the tensor cores");
}

void glue() {
    std::mt19937 rng(13);
    const int width = 2688, n_out = 128, rows = 9;
    const Floats x = normal(rng, static_cast<size_t>(rows) * width, 3.0f), w = normal(rng, width, 0.2f, 1.0f), m = normal(rng, static_cast<size_t>(n_out) * width, 0.02f);
    Dev<float> dx(x), dw(w), dm(m), out(x.size()), logits(static_cast<size_t>(rows) * n_out);
    Doubles want(x.size()), wl(static_cast<size_t>(rows) * n_out);
    for (int r = 0; r < rows; ++r) {
        const float* xr = x.data() + static_cast<size_t>(r) * width;
        double sq = 0;
        for (int i = 0; i < width; ++i) sq += static_cast<double>(xr[i]) * xr[i];
        for (int i = 0; i < width; ++i) want[static_cast<size_t>(r) * width + i] = xr[i] / std::sqrt(sq / width + 1e-5) * w[i];
        for (int o = 0; o < n_out; ++o)
            for (int i = 0; i < width; ++i) wl[static_cast<size_t>(r) * n_out + o] += static_cast<double>(xr[i]) * m[static_cast<size_t>(o) * width + i];
    }
    rms_norm(dx.p, dw.p, rows, width, 1e-5f, out.p, nullptr);
    const Floats normed = out.host();
    below(row_error(normed, want, width), 1e-6, "rms norm");
    float* host = nullptr;
    expect(cudaHostAlloc(reinterpret_cast<void**>(&host), x.size() * 4, cudaHostAllocMapped) == cudaSuccess, "host memory");
    rms_norm(dx.p, dw.p, rows, width, 1e-5f, out.p, nullptr, host);
    expect(cudaDeviceSynchronize() == cudaSuccess && std::memcmp(host, normed.data(), x.size() * 4) == 0 && out.host() == normed, "rms norm, into host memory as well");
    cudaFreeHost(host);
    f32_rows(dm.p, n_out, width, dx.p, rows, logits.p, nullptr);
    const Floats l = logits.host();
    below(row_error(l, wl, n_out), 2e-6, "FP32 rows");
    f32_rows(dm.p, n_out, width, dx.p + 5 * static_cast<size_t>(width), 1, logits.p, nullptr);
    expect(std::memcmp(logits.host().data(), l.data() + 5 * n_out, n_out * 4) == 0, "FP32 rows: the same bits alone");
    relu2(dx.p, static_cast<int64_t>(x.size()), nullptr);
    const Floats sq = dx.host();
    add(dx.p, out.p, nullptr, static_cast<int64_t>(x.size()), nullptr);
    const Floats one = dx.host();
    add(dx.p, out.p, out.p, static_cast<int64_t>(x.size()), nullptr);
    const Floats two = dx.host();
    const Dev<float> more(normal(rng, x.size(), 0.5f));
    for (const float* b : {static_cast<const float*>(nullptr), static_cast<const float*>(more.p)}) {   // the two in one launch
        Dev<float> apart(x), at_once(x), want_norm(x.size()), got_norm(x.size());
        add(apart.p, out.p, b, static_cast<int64_t>(x.size()), nullptr);
        rms_norm(apart.p, dw.p, rows, width, 1e-5f, want_norm.p, nullptr);
        add_norm(at_once.p, out.p, b, dw.p, rows, width, 1e-5f, got_norm.p, nullptr);
        expect(apart.host() == at_once.host() && want_norm.host() == got_norm.host(), "a sum and its norm in one launch: the bits of two");
    }
    bool ok = true;
    for (size_t i = 0; i < x.size(); ++i) {
        const float p = std::max(x[i], 0.0f), a = p * p + normed[i];
        ok = ok && sq[i] == p * p && one[i] == a && two[i] == a + (normed[i] + normed[i]);
    }
    expect(ok, "squared ReLU and the residual sums");
    as_first_card("rms norm", normed);
    as_first_card("FP32 rows", l);
}

}  // namespace

int main() try {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return std::printf("no card\n"), 77;
    for (int d = 0; d < cards; ++d) {
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, d);
        cudaSetDevice(d);
        std::printf("%s (sm_%d%d)\n", p.name, p.major, p.minor);
        mamba();
        attention(d, 0, 70), attention(d, 470, 75), attention(d, 4089, 13), attention(d, 36850, 7);   // from the start, over the borders of a part and of a prompt chunk, deep
        glue();
        const cudaError_t e = cudaGetLastError();
        expect(e == cudaSuccess, std::string("CUDA state ") + cudaGetErrorString(e));
    }
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures != 0;
} catch (const std::exception& e) {
    std::printf("FAILED: %s\n", e.what());
    return 1;
}
