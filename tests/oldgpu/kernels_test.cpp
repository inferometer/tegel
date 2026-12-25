// tests/oldgpu/kernels_test.cpp - the kernels the models share against host references, on every visible card.
#include "oldgpu/routing.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace basalt::oldgpu;

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    failures += !ok;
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

std::mt19937 rng(11);
std::vector<float> normal(size_t n, float s = 1.0f) {
    std::normal_distribution<float> d(0.0f, s);
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}

void router(int n, int k) {
    const int rows = 6;
    std::vector<float> l = normal(static_cast<size_t>(rows) * n, 2.0f);
    const std::vector<float> bias = normal(static_cast<size_t>(n), 0.1f);
    std::fill_n(l.begin() + n, n, 0.5f);   // equal logits: the bias decides
    Dev<float> dl(l), db(bias), w(static_cast<size_t>(rows) * k);
    Dev<int32_t> ids(static_cast<size_t>(rows) * k);
    route(dl.p, db.p, rows, n, k, 3.16f, ids.p, w.p, nullptr);
    const std::vector<int32_t> gi = ids.host();
    const std::vector<float> gw = w.host();
    bool chosen = true;
    double worst = 0;
    for (int r = 0; r < rows; ++r) {
        std::vector<int> o(static_cast<size_t>(n));
        std::iota(o.begin(), o.end(), 0);
        const auto s = [&](int e) { return 1.0 / (1.0 + std::exp(-static_cast<double>(l[static_cast<size_t>(r) * n + e]))); };
        std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return s(a) + bias[a] > s(b) + bias[b]; });
        double sum = 0;
        for (int j = 0; j < k; ++j) chosen &= gi[static_cast<size_t>(r) * k + j] == o[j], sum += s(o[j]);
        for (int j = 0; j < k; ++j) worst = std::max(worst, std::fabs(gw[static_cast<size_t>(r) * k + j] - 3.16 * s(o[j]) / sum));
    }
    check(chosen && worst < 1e-6, "router, " + std::to_string(k) + " of " + std::to_string(n) + ": choices in order, weights to " + std::to_string(worst));
}

void pairs_sum() {
    const int rows = 5, k = 8, width = 2304;
    const size_t values = static_cast<size_t>(rows) * k * width;
    const std::vector<float> e = normal(values), w = normal(static_cast<size_t>(rows) * k);
    std::vector<uint8_t> off(static_cast<size_t>(rows) * k);
    std::vector<float> card = e, want(static_cast<size_t>(rows) * width);
    float* host = nullptr;
    cudaHostAlloc(reinterpret_cast<void**>(&host), values * 4, cudaHostAllocMapped);
    std::fill(host, host + values, NAN);
    for (size_t p = 0; p < off.size(); ++p)
        if ((off[p] = rng() & 1)) std::copy_n(&e[p * width], width, host + p * width), std::fill_n(&card[p * width], width, NAN);
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < k; ++j)
            for (int c = 0; c < width; ++c) {
                float& o = want[static_cast<size_t>(r) * width + c];
                o = std::fma(w[static_cast<size_t>(r) * k + j], e[(static_cast<size_t>(r) * k + j) * width + c], o);
            }
    Dev<float> de(card), dw(w), out(want.size());
    Dev<uint8_t> doff(off);
    combine_pairs(de.p, host, doff.p, dw.p, rows, k, width, out.p, nullptr);
    check(out.host() == want, "pairs on the card and in host memory sum to the host's bits");
    cudaFreeHost(host);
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
        router(512, 10), router(128, 6);
        pairs_sum();
    }
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures != 0;
}
