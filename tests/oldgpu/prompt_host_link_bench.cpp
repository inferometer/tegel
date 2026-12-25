// tests/oldgpu/prompt_host_link_bench.cpp - the link and the CPU at the same experts' memory: experts of Qwen4's shapes go to
// the card 16 at a time from page-locked memory while threads compute prompt_host's products of others, and each alone.
// What both reach together against the link alone is what a long feed's off-card experts can gain.  prompt_host_link_bench [threads...]
#include "oldgpu/prompt_host.hpp"

#include "random_blocks.hpp"

#include <cuda_runtime.h>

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
using Clock = std::chrono::steady_clock;

constexpr int kExperts = 768, kHidden = 2048, kInner = 512, kMostRows = 16, kBatch = 16;

void ck(cudaError_t e) {
    if (e != cudaSuccess) std::printf("%s\n", cudaGetErrorString(e)), std::exit(1);
}

double us(Clock::time_point from) { return std::chrono::duration<double, std::micro>(Clock::now() - from).count(); }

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
    if (threads.empty()) threads = {5};
    cudaDeviceProp card;
    if (cudaGetDeviceProperties(&card, 0) != cudaSuccess) return std::printf("no CUDA device\n"), 77;
    const size_t gate_up = static_cast<size_t>(row_bytes(QuantFormat::IQ4_XS, kHidden)) * 2 * kInner;
    const size_t down = static_cast<size_t>(row_bytes(QuantFormat::Q4_K, kInner)) * kHidden, expert = gate_up + down;
    uint8_t *w = nullptr, *d_w = nullptr;
    ck(cudaHostAlloc(reinterpret_cast<void**>(&w), kExperts * expert, cudaHostAllocDefault));
    ck(cudaMalloc(reinterpret_cast<void**>(&d_w), 2 * kBatch * expert));
    {
        const std::vector<uint8_t> a = random_rows(QuantFormat::IQ4_XS, 2 * kInner, kHidden, 3), b = random_rows(QuantFormat::Q4_K, kHidden, kInner, 4);
        for (int e = 0; e < kExperts; ++e) {
            std::memcpy(w + e * expert, a.data(), gate_up), std::memcpy(w + e * expert + gate_up, b.data(), down);
            for (size_t i = 8; i < expert; i += 64) w[e * expert + i] ^= static_cast<uint8_t>(e);
        }
    }
    const std::vector<uint8_t> x = rounded_rows(kHidden, false, 5), h = rounded_rows(kInner, true, 6);
    cudaStream_t stream = nullptr;
    ck(cudaStreamCreate(&stream));
    // the link takes the experts of the first half, 16 at a time, until `stop`, at least `least` batches: experts a microsecond
    const int half = kExperts / 2;
    const auto link = [&](const std::atomic<bool>& stop, int least) {
        const auto t0 = Clock::now();
        int sent = 0;
        for (int b = 0; b < least || !stop.load(); ++b, sent += kBatch) {
            ck(cudaMemcpyAsync(d_w + static_cast<size_t>(b % 2) * kBatch * expert, w + static_cast<size_t>((b * kBatch) % half) * expert, kBatch * expert, cudaMemcpyHostToDevice, stream));
            ck(cudaStreamSynchronize(stream));
        }
        return sent / us(t0);
    };
    // `count` threads take the experts of the second half, `n` rows each: microseconds an expert
    const auto cpu = [&](int count, int n) {
        std::atomic<int> next{half};
        const auto work = [&] {
            std::vector<float> o1(static_cast<size_t>(kMostRows) * 2 * kInner), o2(static_cast<size_t>(kMostRows) * kHidden);
            const uint8_t *px[kMostRows], *ph[kMostRows];
            float *p1[kMostRows], *p2[kMostRows];
            for (int i = 0; i < kMostRows; ++i)
                px[i] = x.data() + i * 144, ph[i] = h.data() + i * 144, p1[i] = o1.data() + static_cast<size_t>(i) * 2 * kInner, p2[i] = o2.data() + static_cast<size_t>(i) * kHidden;
            for (int e; (e = next.fetch_add(1)) < kExperts;) {
                host::products_iq4_xs(w + e * expert, 2 * kInner, kHidden, px, kMostRows * 144, n, p1);
                host::products_q4_k(w + e * expert + gate_up, kHidden, kInner, ph, kMostRows * 144, n, p2);
            }
        };
        const auto t0 = Clock::now();
        std::vector<std::thread> pool;
        for (int i = 1; i < count; ++i) pool.emplace_back(work);
        work();
        for (auto& p : pool) p.join();
        return us(t0) / (kExperts - half);
    };
    const std::atomic<bool> at_once{true};
    (void) link(at_once, 4);
    const double alone = 1.0 / link(at_once, 96);
    std::printf("%s, an expert %zu bytes; the link alone: %.1f us an expert, %.2f GB/s\n", card.name, expert, alone, static_cast<double>(expert) / alone * 1e-3);
    for (const int t : threads)
        for (const int n : {1, 2, 4, 8, 16}) {
            const double cpu_alone = cpu(t, n);
            std::atomic<bool> stop{false};
            double rate = 0.0;
            std::thread sender([&] { rate = link(stop, 1); });
            const double cpu_beside = cpu(t, n);
            stop = true;
            sender.join();
            const double link_beside = 1.0 / rate;
            std::printf("%d threads, %2d rows an expert: CPU %6.1f us an expert alone, %6.1f beside the link; the link %6.1f us beside the CPU (%.2f GB/s); "
                        "both take %.0f %% of the link alone for the same experts\n",
                        t, n, cpu_alone, cpu_beside, link_beside, static_cast<double>(expert) / link_beside * 1e-3, 100.0 / (alone * (1.0 / link_beside + 1.0 / cpu_beside)));
        }
    return 0;
}
