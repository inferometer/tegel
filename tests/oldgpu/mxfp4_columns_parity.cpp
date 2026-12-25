// tests/oldgpu/mxfp4_columns_parity.cpp - an MXFP4 matrix by columns against its definition, in host memory and on every visible
// card, there and back. `--bench`: the time of an upload's 16 matrices.
#include "oldgpu/mxfp4_columns.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using basalt::oldgpu::Mxfp4Shape;
namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) ++failures;
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

std::vector<uint8_t> by_definition(const Mxfp4Shape& m, const uint8_t* rows) {
    std::vector<uint8_t> v(m.bytes());
    const int blocks = m.n_in / 32;
    for (int r = 0; r < m.n_out; ++r)
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* p = rows + (static_cast<size_t>(r) * blocks + b) * 17;
            v[static_cast<size_t>(b) * m.n_out + r] = p[0];
            for (int l = 0; l < 32; ++l) {
                const int code = p[1 + l % 16] >> (l < 16 ? 0 : 4) & 15;
                const size_t column = static_cast<size_t>(blocks) * m.n_out + (static_cast<size_t>(l) * blocks + b) * (m.n_out / 2);
                v[column + r / 32 * 16 + r % 16] |= static_cast<uint8_t>(code << (r % 32 < 16 ? 0 : 4));
            }
        }
    return v;
}

bool good(cudaError_t e) {
    if (e != cudaSuccess) std::printf("  %s\n", cudaGetErrorString(e));
    return e == cudaSuccess;
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess) cards = 0;
    std::mt19937 rng(3);
    for (const Mxfp4Shape m : {Mxfp4Shape{768, 4096}, Mxfp4Shape{32, 256}, Mxfp4Shape{352, 1280}}) {
        const int n = m.n_out == 768 ? 16 : 3;
        const size_t stride = (m.bytes() + 63) / 64 * 64 + 64;
        const std::string name = std::to_string(m.n_out) + " x " + std::to_string(m.n_in);
        std::vector<uint8_t> rows(stride * n), columns(stride * n), mine(m.bytes());
        for (uint8_t& c : rows) c = static_cast<uint8_t>(rng());
        bool host = true;
        for (int i = 0; i < n; ++i) {
            const std::vector<uint8_t> want = by_definition(m, rows.data() + stride * i);
            const auto t0 = std::chrono::steady_clock::now();
            basalt::oldgpu::mxfp4_to_columns(m, rows.data() + stride * i, mine.data());
            if (bench && i == n - 1) std::printf("  host, one thread: %.0f us\n", std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            host = host && mine == want;
            std::memcpy(columns.data() + stride * i, want.data(), want.size());
        }
        expect(host, name + " host: to columns");
        for (int g = 0; g < cards; ++g) {
            cudaSetDevice(g);
            cudaDeviceProp p;
            cudaGetDeviceProperties(&p, g);
            uint8_t *a = nullptr, *b = nullptr;
            if (!good(cudaMalloc(&a, stride * n)) || !good(cudaMalloc(&b, stride * n))) return 1;
            std::vector<uint8_t> back(stride * n);
            const auto check = [&](const std::vector<uint8_t>& from, const std::vector<uint8_t>& want, bool to_rows) {
                bool ok = good(cudaMemcpy(a, from.data(), from.size(), cudaMemcpyHostToDevice)) && good(cudaMemset(b, 0, stride * n));
                const auto t0 = std::chrono::steady_clock::now();
                const int times = bench ? 200 : 1;
                for (int i = 0; i < times; ++i)
                    ok = ok && good(to_rows ? basalt::oldgpu::mxfp4_to_rows(nullptr, m, a, stride, b, stride, n) : basalt::oldgpu::mxfp4_to_columns(nullptr, m, a, stride, b, stride, n));
                ok = ok && good(cudaDeviceSynchronize());
                if (bench) std::printf("  %s: %.1f us a matrix\n", p.name, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / times / n);
                ok = ok && good(cudaMemcpy(back.data(), b, back.size(), cudaMemcpyDeviceToHost));
                for (int i = 0; i < n; ++i) ok = ok && std::memcmp(back.data() + stride * i, want.data() + stride * i, m.bytes()) == 0;
                expect(ok, name + " " + p.name + (to_rows ? ": to rows" : ": to columns"));
            };
            check(rows, columns, false);
            check(columns, rows, true);
            cudaFree(a), cudaFree(b);
        }
    }
    std::printf(failures == 0 ? "mxfp4_columns_parity: ok\n" : "mxfp4_columns_parity: %d FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
