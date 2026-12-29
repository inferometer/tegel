// tests/oldgpu/q8_window_parity.cpp - a window's Q8_0 and MXFP8 products against mx::q8_rows or mx::mxfp8_rows of every row
// alone (the same bits) and against the sums in double precision, on every visible card. `--bench`: their times, and an
// output head's shape.
#include "backend/common/mx_gemm.hpp"
#include "oldgpu/q8_window.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace mx = basalt::backend::mx;
namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) ++failures;
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}
template <class T>
T* put(const std::vector<T>& v) {
    T* p = nullptr;
    if (cudaMalloc(&p, v.size() * sizeof(T)) != cudaSuccess || cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess)
        std::printf("out of device memory\n"), std::exit(1);
    return p;
}
float half(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    return (h >> 15 ? -1.0f : 1.0f) * (e == 0 ? std::ldexp(static_cast<float>(m), -24) : std::ldexp(static_cast<float>(m + 1024), e - 25));
}
double e4m3(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    return (c >> 7 ? -1.0 : 1.0) * (e == 0 ? std::ldexp(static_cast<double>(m), -9) : std::ldexp(static_cast<double>(m + 8), e - 10));
}

/// A type's blocks of `values` weights in `bytes` bytes: random ones, one weight's value, and the two products.
struct Q8 {
    static constexpr const char* kName = "Q8_0";
    static constexpr size_t values = 32, bytes = 34;
    static void fill(uint8_t* b, std::mt19937& rng) {
        const uint16_t scale = static_cast<uint16_t>(0x1400 + rng() % 0x0800);
        std::memcpy(b, &scale, 2);
        for (size_t j = 0; j < 32; ++j) b[2 + j] = static_cast<uint8_t>(rng());
    }
    static double weight(const uint8_t* b, size_t j) {
        uint16_t h;
        std::memcpy(&h, b, 2);
        return static_cast<double>(half(h)) * static_cast<int8_t>(b[2 + j]);
    }
    static bool rows(const uint8_t* w, int n_out, int n_in, const float* x, float* out, int rows, std::string& err) { return mx::q8_rows(nullptr, {w, n_out, n_in}, x, out, rows, err); }
    static cudaError_t window(const uint8_t* w, int n_out, int n_in, const float* x, float* out, int ld, int rows) { return basalt::oldgpu::q8_window(nullptr, w, n_out, n_in, x, out, ld, rows); }
};
struct Mxfp8 {
    static constexpr const char* kName = "MXFP8";
    static constexpr size_t values = 128, bytes = 132;
    static void fill(uint8_t* b, std::mt19937& rng) {
        for (size_t j = 0; j < 4; ++j) b[j] = static_cast<uint8_t>(118 + rng() % 12);
        for (size_t j = 4; j < 132; ++j) {
            b[j] = static_cast<uint8_t>(rng());
            if ((b[j] & 127) == 127) b[j] ^= 1;   // no NaN
        }
    }
    static double weight(const uint8_t* b, size_t j) { return e4m3(b[4 + j]) * std::ldexp(1.0, b[j / 32] - 127); }
    static bool rows(const uint8_t* w, int n_out, int n_in, const float* x, float* out, int rows, std::string& err) { return mx::mxfp8_rows(nullptr, {w, n_out, n_in, 0}, x, out, rows, err); }
    static cudaError_t window(const uint8_t* w, int n_out, int n_in, const float* x, float* out, int ld, int rows) { return basalt::oldgpu::mxfp8_window(nullptr, w, n_out, n_in, x, out, ld, rows); }
};
struct Shape {
    int n_out, n_in;
};

template <class F>
bool one(const Shape m, bool bench, std::mt19937& rng) {
    constexpr int kMost = 64;
    std::normal_distribution<float> value;
    const std::string name = std::string(F::kName) + " " + std::to_string(m.n_out) + " x " + std::to_string(m.n_in);
    const size_t n_out = static_cast<size_t>(m.n_out), n_in = static_cast<size_t>(m.n_in), per_row = n_in / F::values, bytes = n_out * per_row * F::bytes;
    std::vector<uint8_t> w(bytes);
    for (size_t i = 0; i < bytes; i += F::bytes) F::fill(&w[i], rng);
    std::vector<float> x(kMost * n_in);
    for (float& v : x) v = value(rng);
    const int ld = m.n_out + 3;
    uint8_t* dw = put(w);
    float *dx = put(x), *alone = put(std::vector<float>(kMost * n_out)), *out = put(std::vector<float>(kMost * static_cast<size_t>(ld)));
    std::string err;
    for (int r = 0; r < kMost; ++r)
        if (!F::rows(dw, m.n_out, m.n_in, dx + r * n_in, alone + r * n_out, 1, err)) return std::printf("%s\n", err.c_str()), false;
    std::vector<float> want(kMost * n_out), got(kMost * static_cast<size_t>(ld));
    cudaMemcpy(want.data(), alone, want.size() * 4, cudaMemcpyDeviceToHost);
    double worst = 0, scale_of = 0;   // against the definition
    for (size_t o = 0; o < std::min<size_t>(n_out, 64); ++o) {
        double sum = 0, mag = 0;
        for (size_t b = 0; b < per_row; ++b)
            for (size_t j = 0; j < F::values; ++j) {
                const double t = F::weight(&w[(o * per_row + b) * F::bytes], j) * x[b * F::values + j];
                sum += t, mag += std::fabs(t);
            }
        worst = std::max(worst, std::fabs(sum - want[o])), scale_of = std::max(scale_of, mag);
    }
    expect(worst <= 1e-6 * scale_of, name + ": a row against the sums in double precision, " + std::to_string(worst) + " of " + std::to_string(scale_of));
    bool same = true;
    for (int rows = 2; rows <= kMost; ++rows) {
        cudaMemset(out, 0xFF, got.size() * 4);
        if (F::window(dw, m.n_out, m.n_in, dx, out, ld, rows) != cudaSuccess) return std::printf("launch failed\n"), false;
        cudaMemcpy(got.data(), out, got.size() * 4, cudaMemcpyDeviceToHost);
        for (int r = 0; r < kMost; ++r) {
            const uint32_t* row = reinterpret_cast<const uint32_t*>(&got[static_cast<size_t>(r) * ld]);
            same = same && (r < rows ? std::memcmp(row, &want[r * n_out], n_out * 4) == 0 : std::all_of(row, row + n_out, [](uint32_t v) { return v == 0xFFFFFFFFu; }));
            same = same && std::all_of(row + n_out, row + ld, [](uint32_t v) { return v == 0xFFFFFFFFu; });
        }
    }
    expect(same, name + ": windows of 2 to 64 rows have each row's bits alone, and write nothing else");
    if (bench) {
        const auto time = [&](auto&& run) {
            cudaDeviceSynchronize();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 100; ++i) run();
            cudaDeviceSynchronize();
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 100;
        };
        for (const int rows : {1, 2, 3, 4, 6, 8, 16}) {
            const double a = time([&] { F::rows(dw, m.n_out, m.n_in, dx, alone, rows, err); });
            const double b = rows > 1 ? time([&] { F::window(dw, m.n_out, m.n_in, dx, out, ld, rows); }) : a;
            std::printf("  %s, %d rows: by row %.1f us, as a window %.1f us (%.1f GB/s of weights)\n", name.c_str(), rows, a, b, static_cast<double>(bytes) / b / 1e3);
        }
    }
    cudaFree(dw), cudaFree(dx), cudaFree(alone), cudaFree(out);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return std::printf("no card\n"), 77;
    std::mt19937 rng(5);
    for (int g = 0; g < cards; ++g) {
        cudaSetDevice(g);
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, g);
        std::printf("%s (sm_%d%d)\n", p.name, p.major, p.minor);
        for (const Shape m : {Shape{18432, 3072}, Shape{4096, 3072}, Shape{3072, 768}, Shape{768, 3072}, Shape{97, 128}, Shape{2816, 2112}, Shape{66, 96}, Shape{130, 160}})
            if (!one<Q8>(m, bench, rng)) return 1;
        for (const Shape m : {Shape{18432, 3072}, Shape{4096, 3072}, Shape{3072, 768}, Shape{768, 3072}, Shape{97, 128}, Shape{2816, 2048}})
            if (!one<Mxfp8>(m, bench, rng)) return 1;
        if (bench && (!one<Mxfp8>({248320, 5120}, true, rng) || !one<Q8>({248320, 5120}, true, rng))) return 1;
        expect(cudaGetLastError() == cudaSuccess, "CUDA state");
    }
    std::printf(failures == 0 ? "q8_window_parity: ok\n" : "q8_window_parity: %d FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
