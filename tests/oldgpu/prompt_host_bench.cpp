// tests/oldgpu/prompt_host_bench.cpp - what a row of a long feed costs on the CPU for an expert of Qwen4's shapes and
// types (gate and up IQ4_XS, down Q4_K), by the rows an expert gets and the threads at work: more experts than any
// cache holds, each thread its own.  prompt_host_bench [threads...]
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

constexpr int kExperts = 192, kHidden = 2048, kInner = 512, kMostRows = 16;

std::vector<uint8_t> rounded_rows(int cols, bool sums, unsigned seed) {
    std::vector<uint8_t> rows(static_cast<size_t>(cols / 128) * kMostRows * 144);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(0.001f, 0.9f);
    for (size_t b = 0; b < rows.size(); b += 144) {
        for (size_t s = 0; s < 4; ++s) {
            const float d = u(rng);
            const uint16_t pair[2] = {basalt::kernels::f16_from_f32(d), basalt::kernels::f16_from_f32(d * 100.0f)};
            std::memcpy(&rows[b + 4 * s], sums ? static_cast<const void*>(pair) : &d, 4);
        }
        for (size_t i = 0; i < 128; ++i) rows[b + 16 + i] = static_cast<uint8_t>(static_cast<int>(rng() % 255) - 127);
    }
    return rows;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<int> threads;
    for (int i = 1; i < argc; ++i) threads.push_back(std::atoi(argv[i]));
    if (threads.empty()) threads = {1, 6};
    const size_t gate_up = static_cast<size_t>(row_bytes(QuantFormat::IQ4_XS, kHidden)) * 2 * kInner;
    const size_t down = static_cast<size_t>(row_bytes(QuantFormat::Q4_K, kInner)) * kHidden, expert = gate_up + down;
    std::vector<uint8_t> w(kExperts * expert);
    {
        const std::vector<uint8_t> a = random_rows(QuantFormat::IQ4_XS, 2 * kInner, kHidden, 3), b = random_rows(QuantFormat::Q4_K, kHidden, kInner, 4);
        for (int e = 0; e < kExperts; ++e) {
            std::memcpy(&w[e * expert], a.data(), gate_up), std::memcpy(&w[e * expert + gate_up], b.data(), down);
            for (size_t i = 8; i < expert; i += 64) w[e * expert + i] ^= static_cast<uint8_t>(e);
        }
    }
    const std::vector<uint8_t> x = rounded_rows(kHidden, false, 5), h = rounded_rows(kInner, true, 6);
    std::printf("an expert: %zu bytes (gate and up IQ4_XS %d x %d, down Q4_K %d x %d), %d of them\n", expert, 2 * kInner, kHidden, kHidden, kInner, kExperts);
    for (const int t : threads)
        for (const int n : {1, 2, 4, 8, 16}) {
            double best = 1e30;
            for (int rep = 0; rep < 3; ++rep) {
                std::atomic<int> next{0};
                const auto work = [&] {
                    std::vector<float> o1(static_cast<size_t>(kMostRows) * 2 * kInner), o2(static_cast<size_t>(kMostRows) * kHidden);
                    const uint8_t* px[kMostRows];
                    const uint8_t* ph[kMostRows];
                    float* p1[kMostRows];
                    float* p2[kMostRows];
                    for (int i = 0; i < kMostRows; ++i)
                        px[i] = x.data() + i * 144, ph[i] = h.data() + i * 144, p1[i] = o1.data() + static_cast<size_t>(i) * 2 * kInner, p2[i] = o2.data() + static_cast<size_t>(i) * kHidden;
                    for (int e; (e = next.fetch_add(1)) < kExperts;) {
                        host::products_iq4_xs(&w[e * expert], 2 * kInner, kHidden, px, kMostRows * 144, n, p1);
                        host::products_q4_k(&w[e * expert + gate_up], kHidden, kInner, ph, kMostRows * 144, n, p2);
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
    return 0;
}
