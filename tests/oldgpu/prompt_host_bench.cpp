// tests/oldgpu/prompt_host_bench.cpp - what a row of a long feed costs on the CPU for an expert of Qwen4's shapes and
// types (gate and up IQ4_XS, down Q4_K) and of Nemotron's shape in the types with one scale for 32 values, by the rows an
// expert gets and the threads at work, and of NemoChonk's shape with the down matrix by rows and by columns: more experts than any cache holds, each thread its own.  prompt_host_bench [threads...]
#include "oldgpu/prompt_host.hpp"

#include "random_blocks.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace {
using namespace oldgpu_test;
namespace host = basalt::oldgpu::prompt_host;

constexpr int kExperts = 192, kMostRows = 16;

/// `zeros` of 16 values are zero, as hidden values are after a squared ReLU.
std::vector<uint8_t> rounded_rows(int cols, bool sums, unsigned seed, int zeros = 0) {
    std::vector<uint8_t> rows(static_cast<size_t>(cols / 128) * kMostRows * 144);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(0.001f, 0.9f);
    for (size_t b = 0; b < rows.size(); b += 144) {
        for (size_t s = 0; s < 4; ++s) {
            const float d = u(rng);
            const uint16_t pair[2] = {basalt::kernels::f16_from_f32(d), basalt::kernels::f16_from_f32(d * 100.0f)};
            std::memcpy(&rows[b + 4 * s], sums ? static_cast<const void*>(pair) : &d, 4);
        }
        for (size_t i = 0; i < 128; ++i) rows[b + 16 + i] = static_cast<int>(rng() % 16) < zeros ? 0 : static_cast<uint8_t>(static_cast<int>(rng() % 255) - 127);
    }
    return rows;
}

/// Experts whose first matrix is [first_rows][kHidden] of `up` and whose second is [kHidden][kInner] of `down`. `columns`: the
/// second, MXFP4, lies by columns. `zeros`: of 16 values that meet it.
void time(const std::vector<int>& threads, const char* up_name, QuantFormat up, const char* down_name, QuantFormat down_type, int first_rows, int kHidden, int kInner,
          bool columns = false, int zeros = 0) {
    const size_t gate_up = static_cast<size_t>(row_bytes(up, kHidden)) * static_cast<size_t>(first_rows);
    const size_t down = static_cast<size_t>(row_bytes(down_type, kInner)) * kHidden, expert = gate_up + down;
    std::vector<uint8_t> w(kExperts * expert);
    {
        const std::vector<uint8_t> a = random_rows(up, first_rows, kHidden, 3), b = random_rows(down_type, kHidden, kInner, 4);
        for (int e = 0; e < kExperts; ++e) {
            std::memcpy(&w[e * expert], a.data(), gate_up), std::memcpy(&w[e * expert + gate_up], b.data(), down);
            for (size_t i = 8; i < expert; i += 64) w[e * expert + i] ^= static_cast<uint8_t>(e);
        }
    }
    const std::vector<uint8_t> x = rounded_rows(kHidden, false, 5), h = rounded_rows(kInner, down_type == QuantFormat::Q4_K, 6, zeros);
    std::printf("an expert: %zu bytes (%s %d x %d, then %s %d x %d), %d of them\n", expert, up_name, first_rows, kHidden, down_name, kHidden, kInner, kExperts);
    for (const int t : threads)
        for (const int n : {1, 2, 4, 8, 16}) {
            double best = 1e30;
            for (int rep = 0; rep < 3; ++rep) {
                std::atomic<int> next{0};
                const auto work = [&] {
                    std::vector<float> o1(static_cast<size_t>(kMostRows) * static_cast<size_t>(first_rows)), o2(static_cast<size_t>(kMostRows) * kHidden);
                    const uint8_t* px[kMostRows];
                    const uint8_t* ph[kMostRows];
                    float* p1[kMostRows];
                    float* p2[kMostRows];
                    for (int i = 0; i < kMostRows; ++i)
                        px[i] = x.data() + i * 144, ph[i] = h.data() + i * 144, p1[i] = o1.data() + static_cast<size_t>(i) * static_cast<size_t>(first_rows), p2[i] = o2.data() + static_cast<size_t>(i) * kHidden;
                    for (int e; (e = next.fetch_add(1)) < kExperts;) {
                        (void) host::products(up, &w[e * expert], first_rows, kHidden, px, kMostRows * 144, n, p1);
                        if (columns) (void) host::products_columns(down_type, &w[e * expert + gate_up], kHidden, kInner, ph, kMostRows * 144, n, p2);
                        else (void) host::products(down_type, &w[e * expert + gate_up], kHidden, kInner, ph, kMostRows * 144, n, p2);
                    }
                };
                const auto t0 = std::chrono::steady_clock::now();
                std::vector<std::thread> pool;
                for (int i = 1; i < t; ++i) pool.emplace_back(work);
                work();
                for (auto& p : pool) p.join();
                best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kExperts);
            }
            std::printf("%d threads, %2d rows an expert: %6.1f us an expert, %6.1f us a row, %5.1f GB/s of weights\n", t, n, best, best / n,
                        static_cast<double>(expert) / best * 1e-3);
        }
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<int> threads;
    for (int i = 1; i < argc; ++i) threads.push_back(std::atoi(argv[i]));
    if (threads.empty()) threads = {1, 6};
    if (!host::covers(QuantFormat::IQ4_XS)) return std::printf("no vector code for this CPU\n"), 0;
    time(threads, "gate and up IQ4_XS", QuantFormat::IQ4_XS, "down Q4_K", QuantFormat::Q4_K, 1024, 2048, 512);
    time(threads, "up Q4_0", QuantFormat::Q4_0, "down Q4_0", QuantFormat::Q4_0, 1856, 2688, 1856);
    time(threads, "up IQ4_NL", QuantFormat::IQ4_NL, "down IQ4_NL", QuantFormat::IQ4_NL, 1856, 2688, 1856);
    time(threads, "up MXFP4", QuantFormat::MXFP4, "down MXFP4", QuantFormat::MXFP4, 1856, 2688, 1856);
    // NemoChonk: 84 % of the hidden values are zero
    time(threads, "up MXFP4", QuantFormat::MXFP4, "down MXFP4, 13 of 16 values zero", QuantFormat::MXFP4, 4096, 768, 4096, false, 13);
    time(threads, "up MXFP4", QuantFormat::MXFP4, "down MXFP4 by columns, 13 of 16 values zero", QuantFormat::MXFP4, 4096, 768, 4096, true, 13);
    return 0;
}
