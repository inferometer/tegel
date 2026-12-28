// tests/oldgpu/q8_window_parity.cpp - a window's Q8_0 product against mx::q8_rows of every row alone (the same bits) and against
// the sums in double precision, on every visible card. `--bench`: their times.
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

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return std::printf("no card\n"), 77;
    std::mt19937 rng(5);
    std::normal_distribution<float> value;
    constexpr int kMost = 64;
    struct Shape {
        int n_out, n_in;
    };
    for (int g = 0; g < cards; ++g) {
        cudaSetDevice(g);
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, g);
        std::printf("%s (sm_%d%d)\n", p.name, p.major, p.minor);
        for (const Shape m : {Shape{18432, 3072}, Shape{4096, 3072}, Shape{3072, 768}, Shape{768, 3072}, Shape{97, 128}, Shape{2816, 2112}, Shape{66, 96}}) {
            const std::string name = std::to_string(m.n_out) + " x " + std::to_string(m.n_in);
            const size_t bytes = static_cast<size_t>(m.n_out) * (m.n_in / 32) * 34, n_out = static_cast<size_t>(m.n_out), n_in = static_cast<size_t>(m.n_in);
            std::vector<uint8_t> w(bytes);
            for (size_t i = 0; i < bytes; i += 34) {
                const uint16_t scale = static_cast<uint16_t>(0x1400 + rng() % 0x0800);
                std::memcpy(&w[i], &scale, 2);
                for (size_t j = 0; j < 32; ++j) w[i + 2 + j] = static_cast<uint8_t>(rng());
            }
            std::vector<float> x(kMost * n_in);
            for (float& v : x) v = value(rng);
            const int ld = m.n_out + 3;
            uint8_t* dw = put(w);
            float *dx = put(x), *alone = put(std::vector<float>(kMost * n_out)), *out = put(std::vector<float>(kMost * static_cast<size_t>(ld)));
            std::string err;
            for (int r = 0; r < kMost; ++r)
                if (!mx::q8_rows(nullptr, {dw, m.n_out, m.n_in}, dx + r * n_in, alone + r * n_out, 1, err)) return std::printf("%s\n", err.c_str()), 1;
            std::vector<float> want(kMost * n_out), got(kMost * static_cast<size_t>(ld));
            cudaMemcpy(want.data(), alone, want.size() * 4, cudaMemcpyDeviceToHost);
            double worst = 0, scale_of = 0;   // against the definition
            for (size_t o = 0; o < std::min<size_t>(n_out, 64); ++o) {
                double sum = 0, mag = 0;
                for (size_t b = 0; b < n_in / 32; ++b) {
                    const uint8_t* q = &w[(o * (n_in / 32) + b) * 34];
                    uint16_t h;
                    std::memcpy(&h, q, 2);
                    for (size_t j = 0; j < 32; ++j) {
                        const double t = static_cast<double>(half(h)) * static_cast<int8_t>(q[2 + j]) * x[b * 32 + j];
                        sum += t, mag += std::fabs(t);
                    }
                }
                worst = std::max(worst, std::fabs(sum - want[o])), scale_of = std::max(scale_of, mag);
            }
            expect(worst <= 1e-6 * scale_of, name + ": a row against the sums in double precision, " + std::to_string(worst) + " of " + std::to_string(scale_of));
            bool same = true;
            for (int rows = 2; rows <= kMost; ++rows) {
                cudaMemset(out, 0xFF, got.size() * 4);
                if (basalt::oldgpu::q8_window(nullptr, dw, m.n_out, m.n_in, dx, out, ld, rows) != cudaSuccess) return std::printf("launch failed\n"), 1;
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
                    for (int i = 0; i < 300; ++i) run();
                    cudaDeviceSynchronize();
                    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 300;
                };
                for (const int rows : {1, 2, 3, 4, 6, 8, 16}) {
                    const double a = time([&] { mx::q8_rows(nullptr, {dw, m.n_out, m.n_in}, dx, alone, rows, err); });
                    const double b = rows > 1 ? time([&] { basalt::oldgpu::q8_window(nullptr, dw, m.n_out, m.n_in, dx, out, ld, rows); }) : a;
                    std::printf("  %s, %d rows: by row %.1f us, as a window %.1f us (%.1f GB/s of weights)\n", name.c_str(), rows, a, b, static_cast<double>(bytes) / b / 1e3);
                }
            }
            cudaFree(dw), cudaFree(dx), cudaFree(alone), cudaFree(out);
        }
        expect(cudaGetLastError() == cudaSuccess, "CUDA state");
    }
    std::printf(failures == 0 ? "q8_window_parity: ok\n" : "q8_window_parity: %d FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
