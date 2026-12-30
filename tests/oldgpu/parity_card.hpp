// tests/oldgpu/parity_card.hpp - what the card parity tests of the latent attention share: checks, device memory, random
// rows, and the time of a launch.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace parity {

inline int failures = 0;
inline void check(bool ok, const std::string& what) {
    if (!ok) { ++failures; std::printf("FAIL %s\n", what.c_str()); }
}
inline void cu(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("CUDA error in %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}

/// Device memory with a host copy.
template <class T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t count) : n(count) {
        cu(cudaMalloc(reinterpret_cast<void**>(&p), std::max<size_t>(count, 1) * sizeof(T)), "cudaMalloc");
        cu(cudaMemset(p, 0, std::max<size_t>(count, 1) * sizeof(T)), "cudaMemset");
    }
    explicit Dev(const std::vector<T>& v) : Dev(v.size()) { put(v); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void put(const std::vector<T>& v) { cu(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload"); }
    std::vector<T> get() const {
        std::vector<T> v(n);
        cu(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return v;
    }
};

inline std::vector<float> bell(size_t n, float scale, std::mt19937& rng) {
    std::normal_distribution<float> d(0.0f, 1.0f);
    std::vector<float> v(n);
    for (float& x : v) x = scale * d(rng);
    return v;
}

/// The largest |got - want| / (|want| + floor) over the values.
template <class A, class B>
double worst(const A* got, const B* want, size_t n, double floor) {
    double w = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = static_cast<double>(got[i]), x = static_cast<double>(want[i]);
        if (!(std::abs(g - x) <= 1e300)) return INFINITY;   // a NaN or an Inf on either side
        w = std::max(w, std::abs(g - x) / (std::abs(x) + floor));
    }
    return w;
}

/// The root mean square of the values: the floor of worst() for sums, whose single outputs can lie near zero while their
/// error is that of their terms.
template <class A>
double size_of(const A* want, size_t n) {
    double ss = 0.0;
    for (size_t i = 0; i < n; ++i) ss += static_cast<double>(want[i]) * static_cast<double>(want[i]);
    return std::sqrt(ss / static_cast<double>(std::max<size_t>(n, 1))) + 1e-6;
}

/// Microseconds of one of many launches queued together (`launch` enqueues it on the default stream): the median of 5 rounds
/// behind a warm-up. The card must be idle beside it.
template <class F>
double us_of(F&& launch) {
    constexpr int kRounds = 5, kLaunches = 200;
    std::vector<double> us;
    for (int round = 0; round <= kRounds; ++round) {
        cu(cudaDeviceSynchronize(), "the card's work");
        const auto from = std::chrono::steady_clock::now();
        for (int i = 0; i < kLaunches; ++i) launch();
        cu(cudaDeviceSynchronize(), "the card's work");
        if (round > 0) us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - from).count() / kLaunches);
    }
    std::sort(us.begin(), us.end());
    return us[kRounds / 2];
}

/// Runs `on_card` on every visible card; 77 without one, 1 after a failed check.
template <class F>
int on_cards(F&& on_card) {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) {
        std::printf("no CUDA device: the card checks did not run\n");
        return failures ? 1 : 77;
    }
    for (int d = 0; d < cards; ++d) {
        cudaDeviceProp prop{};
        cu(cudaSetDevice(d), "cudaSetDevice");
        cu(cudaGetDeviceProperties(&prop, d), "properties");
        std::printf("card %d: %s (sm_%d%d)\n", d, prop.name, prop.major, prop.minor);
        const int before = failures;
        on_card();
        cu(cudaDeviceSynchronize(), "the card's work");
        std::printf("card %d: %s\n", d, failures == before ? "passed" : "FAILED");
    }
    return failures ? 1 : 0;
}

}  // namespace parity
