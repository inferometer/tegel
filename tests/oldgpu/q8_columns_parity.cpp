// tests/oldgpu/q8_columns_parity.cpp - a Q8_0 matrix by columns, there and back, and its products against mx::q8_rows', on every
// visible card. `--bench`: their times.
#include "backend/common/mx_gemm.hpp"
#include "oldgpu/q8_columns.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using basalt::oldgpu::Q8Shape;
namespace mx = basalt::backend::mx;
namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) ++failures;
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}
bool good(cudaError_t e) {
    if (e != cudaSuccess) std::printf("  %s\n", cudaGetErrorString(e));
    return e == cudaSuccess;
}
template <class T>
T* put(const std::vector<T>& v) {
    T* p = nullptr;
    if (!good(cudaMalloc(&p, v.size() * sizeof(T))) || !good(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice))) std::exit(1);
    return p;
}
template <class T>
std::vector<T> get(const T* p, size_t n) {
    std::vector<T> v(n);
    if (!good(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost))) std::exit(1);
    return v;
}

std::vector<uint8_t> by_definition(const Q8Shape& m, const std::vector<uint8_t>& rows) {
    std::vector<uint8_t> v(m.bytes());
    const size_t blocks = static_cast<size_t>(m.n_in / 32), n_out = static_cast<size_t>(m.n_out);
    for (size_t r = 0; r < n_out; ++r)
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t* p = &rows[(r * blocks + b) * 34];
            std::memcpy(&v[(b * n_out + r) * 2], p, 2);
            for (size_t l = 0; l < 32; ++l) v[blocks * n_out * 2 + (b * 32 + l) * n_out + r] = p[2 + l];
        }
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return std::printf("no card\n"), 77;
    std::mt19937 rng(3);
    std::normal_distribution<float> value;
    for (int g = 0; g < cards; ++g) {
        cudaSetDevice(g);
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, g);
        for (const Q8Shape m : {Q8Shape{3072, 12288}, Q8Shape{3072, 4096}, Q8Shape{96, 128}}) {
            const std::string name = std::string(p.name) + " " + std::to_string(m.n_out) + " x " + std::to_string(m.n_in);
            std::vector<uint8_t> rows(m.bytes());
            for (size_t i = 0; i + 34 <= rows.size(); i += 34) {
                const uint16_t scale = static_cast<uint16_t>(0x1400 + rng() % 0x0800);
                std::memcpy(&rows[i], &scale, 2);
                for (int j = 0; j < 32; ++j) rows[i + 2 + static_cast<size_t>(j)] = static_cast<uint8_t>(rng());
            }
            const std::vector<uint8_t> want = by_definition(m, rows);
            uint8_t *d_rows = put(rows), *d_cols = put(std::vector<uint8_t>(m.bytes())), *d_back = put(std::vector<uint8_t>(m.bytes()));
            const auto time = [&](const char* what, auto&& run) {
                const int times = bench ? 300 : 1;
                cudaDeviceSynchronize();
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < times; ++i) run();
                if (!good(cudaDeviceSynchronize())) std::exit(1);
                if (bench) std::printf("  %s, %s: %.1f us\n", name.c_str(), what, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / times);
            };
            time("to columns", [&] { good(basalt::oldgpu::q8_to_columns(nullptr, m, d_rows, d_cols)); });
            time("to rows", [&] { good(basalt::oldgpu::q8_to_rows(nullptr, m, d_cols, d_back)); });
            expect(get(d_cols, m.bytes()) == want, name + ": to columns");
            expect(get(d_back, m.bytes()) == rows, name + ": and back");
            for (const double zeros : {0.0, 0.65, 0.84, 1.0}) {
                std::vector<float> x(static_cast<size_t>(m.n_in));
                for (float& v : x) v = std::uniform_real_distribution<>()(rng) < zeros ? 0.0f : value(rng);
                const size_t n = static_cast<size_t>(m.n_out);
                float *d_x = put(x), *a = put(std::vector<float>(n)), *b = put(std::vector<float>(n)), *sums = put(std::vector<float>(32 * n));
                std::string err;
                time("a product by rows", [&] { if (!mx::q8_rows(nullptr, {d_rows, m.n_out, m.n_in}, d_x, a, 1, err)) std::exit(1); });
                time(("by columns, " + std::to_string(static_cast<int>(zeros * 100)) + " % zeros").c_str(), [&] { good(basalt::oldgpu::q8_by_column(nullptr, m, d_cols, d_x, b, sums)); });
                const std::vector<float> va = get(a, n), vb = get(b, n);
                expect(std::memcmp(va.data(), vb.data(), n * 4) == 0, name + ": a product with " + std::to_string(static_cast<int>(zeros * 100)) + " % zeros");
                for (float* q : {d_x, a, b, sums}) cudaFree(q);
            }
            for (uint8_t* q : {d_rows, d_cols, d_back}) cudaFree(q);
        }
    }
    std::printf(failures == 0 ? "q8_columns_parity: ok\n" : "q8_columns_parity: %d FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
