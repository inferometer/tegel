// src/models/lfm3/oldgpu/kernels_parity.cpp - the short convolution, a prompt's attention, the heads' gate and the sublayer's end
// against FP64 on every visible card, each row in any division of the rows into calls, and a window of which only the first rows stay.
#include "models/lfm3/oldgpu/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace basalt::models::lfm3::oldgpu;
using Floats = std::vector<float>;
using Doubles = std::vector<double>;

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) ++failures;
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

struct Dev {
    float* p = nullptr;
    size_t n;
    explicit Dev(size_t count) : n(count) {
        if (cudaMalloc(reinterpret_cast<void**>(&p), n * 4) != cudaSuccess) std::printf("out of device memory\n"), std::exit(1);
        cudaMemset(p, 0, n * 4);
    }
    explicit Dev(const Floats& v) : Dev(v.size()) { cudaMemcpy(p, v.data(), n * 4, cudaMemcpyHostToDevice); }
    Dev(const Dev&) = delete;
    ~Dev() { cudaFree(p); }
    Floats host() const {
        Floats v(n);
        cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost);
        return v;
    }
};

Floats normal(std::mt19937& rng, size_t n, float s = 1.0f) {
    std::normal_distribution<float> d(0.0f, s);
    Floats v(n);
    for (float& x : v) x = d(rng);
    return v;
}
void close(const Floats& got, const Doubles& want, size_t width, double most, const std::string& what) {
    double worst = 0;
    for (size_t r = 0; r * width < want.size(); ++r) {
        double top = 1e-30, err = 0;
        for (size_t i = r * width; i < (r + 1) * width; ++i) top = std::max(top, std::fabs(want[i])), err = std::max(err, std::isfinite(got[i]) ? std::fabs(got[i] - want[i]) : INFINITY);
        worst = std::max(worst, err / top);
    }
    char b[64];
    std::snprintf(b, sizeof b, ": off by %.2g of the row's largest", worst);
    expect(worst <= most, what + b);
}

uint16_t half_bits(float x) {
    const _Float16 h = static_cast<_Float16>(x);
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}
float half_value(uint16_t b) {
    _Float16 h;
    std::memcpy(&h, &b, 2);
    return static_cast<float>(h);
}

void conv() {
    std::mt19937 rng(5);
    const int rows = 210, E = 512;
    const size_t W = static_cast<size_t>(E);
    const Floats bcx = normal(rng, 3 * W * rows), w = normal(rng, W * kTaps, 0.3f);
    Doubles want(W * rows);
    for (int r = 0; r < rows; ++r)
        for (size_t i = 0; i < W; ++i) {
            double y = 0;
            for (int k = 0; k < kTaps; ++k)
                if (const int at = r - kTaps + 1 + k; at >= 0) y += static_cast<double>(w[i * kTaps + k]) * bcx[3 * W * at + i] * bcx[3 * W * at + 2 * W + i];
            want[W * r + i] = y * bcx[3 * W * r + W + i];
        }
    const Dev in(bcx), taps(w);
    Floats whole;
    // `drop`: every call computes so many rows more than stay, as a decoded window whose last tokens were wrong
    const auto read = [&](std::vector<int> calls, int drop, const std::string& what) {
        Dev kept(W * kKept), out(W * (rows + kWindow));
        cudaMemset(kept.p, 0x7f, kept.n * 4);   // what another text left: huge values
        int at = 0;
        for (size_t i = 0; at < rows; ++i) {
            const int n = std::min(calls[i % calls.size()], rows - at), more = std::min(drop, rows - at - n);
            ShortConv c;
            c.bcx = in.p + 3 * W * at, c.w = taps.p, c.kept = kept.p, c.pos0 = at, c.out = out.p + W * at;
            short_conv(c, n + more, E, nullptr);
            at += n;
        }
        Floats got = out.host();
        got.resize(want.size());
        if (whole.empty()) close(got, want, W, 2e-6, what), whole = got;
        else expect(std::memcmp(whole.data(), got.data(), got.size() * 4) == 0, what + ": the same bits");
    };
    read({rows}, 0, "the convolution, one call");
    read({1}, 0, "a row a call");
    read({3, 58, 59, 1, 7, 64, 2}, 0, "uneven calls");
    read({1, 2, 5}, kWindow - 5, "windows whose last rows are dropped");
}

/// `rows` rows from position pos0 on against FP64, whole and in uneven calls.
void attention(int64_t pos0, int rows, int window, int64_t cap) {
    namespace gqa = basalt::oldgpu::gqa;
    std::mt19937 rng(static_cast<unsigned>(pos0 + window));
    const int heads = 16, n_kv = 4, D = gqa::kDim;
    const int64_t all = pos0 + rows, base = std::max<int64_t>(0, all - cap);
    const size_t kv = static_cast<size_t>(n_kv) * D, qd = static_cast<size_t>(heads) * D;
    const Floats q = normal(rng, qd * rows, 0.3f), k = normal(rng, kv * (all - base)), v = normal(rng, kv * (all - base));
    std::vector<uint16_t> kc(kv * cap, 0x7bff), vc(kv * cap, 0x7bff);   // what is not written holds FP16's largest value
    Floats kr(k.size()), vr(k.size());
    for (size_t i = 0; i < k.size(); ++i) {
        const size_t at = static_cast<size_t>((base + static_cast<int64_t>(i / kv)) % cap) * kv + i % kv;
        kc[at] = half_bits(k[i]), vc[at] = half_bits(v[i]), kr[i] = half_value(kc[at]), vr[i] = half_value(vc[at]);
    }
    Doubles want(qd * rows);
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < heads; ++h) {
            const int64_t p = pos0 + r, lo = window > 0 ? std::max<int64_t>(0, p - window + 1) : 0;
            std::vector<double> s;
            double top = -1e300, sum = 0;
            for (int64_t at = lo; at <= p; ++at) {
                double x = 0;
                for (int d = 0; d < D; ++d) x += static_cast<double>(q[qd * r + h * D + d]) * kr[static_cast<size_t>(at - base) * kv + h / 4 * D + d];
                s.push_back(x), top = std::max(top, x);
            }
            for (double& x : s) x = std::exp(x - top), sum += x;
            for (int64_t at = lo; at <= p; ++at)
                for (int d = 0; d < D; ++d) want[qd * r + h * D + d] += s[static_cast<size_t>(at - lo)] / sum * vr[static_cast<size_t>(at - base) * kv + h / 4 * D + d];
        }
    const Dev dq(q), cells((kc.size() + vc.size()) / 2);
    cudaMemcpy(cells.p, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(cells.p + kc.size() / 2, vc.data(), vc.size() * 2, cudaMemcpyHostToDevice);
    Floats whole;
    const std::string name = "attention from " + std::to_string(pos0) + (window ? ", a window of " + std::to_string(window) : "");
    for (const std::vector<int>& calls : {std::vector<int>{rows}, std::vector<int>{1, 15, 3, 16, 29}}) {
        const Dev out(want.size());
        for (int at = 0, i = 0; at < rows; ++i) {
            const int n = std::min(calls[static_cast<size_t>(i) % calls.size()], rows - at);
            Attend a;
            a.q = dq.p + qd * at, a.pos0 = pos0 + at, a.sh.n_head = heads, a.sh.n_kv = n_kv, a.sh.window = window;
            a.kv = {cells.p, cells.p + kc.size() / 2, cap}, a.out = out.p + qd * at;
            attend_chunk(a, n, nullptr);
            at += n;
        }
        const Floats got = out.host();
        if (whole.empty()) close(got, want, D, 3e-3, name), whole = got;
        else expect(std::memcmp(whole.data(), got.data(), got.size() * 4) == 0, name + ", uneven calls: the same bits");
    }
}

void glue() {
    std::mt19937 rng(7);
    const int rows = 5, heads = 16, dim = 128, E = 2048;
    const Floats x = normal(rng, static_cast<size_t>(rows) * heads * dim), wide = normal(rng, static_cast<size_t>(rows) * 40, 3.0f);
    Doubles want(x.size());
    for (size_t i = 0; i < x.size(); ++i) want[i] = x[i] / (1.0 + std::exp(-static_cast<double>(wide[i / (heads * dim) * 40 + 24 + i % (heads * dim) / dim])));
    const Dev dx(x), dw(wide);
    gate_heads(dx.p, dw.p + 24, 40, rows, heads, dim, nullptr);
    close(dx.host(), want, static_cast<size_t>(heads) * dim, 1e-6, "the heads' gate");

    const Floats r0 = normal(rng, static_cast<size_t>(rows) * E, 4.0f), y = normal(rng, r0.size(), 0.1f), post = normal(rng, E), next = normal(rng, E);
    Doubles sum(r0.size()), normed(r0.size());
    const double eps = 1e-5;
    for (int r = 0; r < rows; ++r) {
        const size_t at = static_cast<size_t>(r) * E;
        double s = 0;
        for (int i = 0; i < E; ++i) s += static_cast<double>(y[at + i]) * y[at + i];
        const double a = 1.0 / std::sqrt(s / E + eps);
        s = 0;
        for (int i = 0; i < E; ++i) sum[at + i] = r0[at + i] + y[at + i] * a * post[i], s += sum[at + i] * sum[at + i];
        const double b = 1.0 / std::sqrt(s / E + eps);
        for (int i = 0; i < E; ++i) normed[at + i] = sum[at + i] * b * next[i];
    }
    const Dev dr(r0), dy(y), dp(post), dn(next), out(r0.size());
    end_sublayer(dr.p, dy.p, dp.p, dn.p, rows, E, 1e-5f, out.p, nullptr);
    close(dr.host(), sum, E, 1e-6, "a sublayer's end, the residual");
    close(out.host(), normed, E, 1e-6, "a sublayer's end, the next input");
}

}  // namespace

int main() try {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return std::printf("no card\n"), 77;
    for (int d = 0; d < cards; ++d) {
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, d);
        std::printf("card %d: %s\n", d, p.name);
        cudaSetDevice(d);
        conv();
        if (attend_cores() && attend_chunk_takes({16, 4})) {
            attention(0, 70, 0, 2048);
            attention(1500, 130, 0, 2048);
            attention(0, 300, 256, 768);
            attention(3001, 130, 256, 768);
        }
        glue();
    }
    std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
    return failures != 0;
} catch (const std::exception& e) {
    std::printf("FAIL: %s\n", e.what());
    return 1;
}
