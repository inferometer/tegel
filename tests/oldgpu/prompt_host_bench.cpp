// tests/oldgpu/prompt_host_bench.cpp - what a long feed's products of one matrix cost on the CPU in each instruction set this
// CPU has, by the feed's rows and the threads at work: the matrices of Qwen4's experts (gate and up IQ4_XS, down Q4_K),
// Flash-Next's in the types of two and three bits, Nemotron's shape in the types with one scale for 32 values, and
// NemoChonk's down matrix by rows and by columns. More matrices than any cache holds, each thread its own; the sets run
// A B B A, the better run of each counts.
// prompt_host_bench [threads...]
#include "oldgpu/prompt_host.hpp"
#include "oldgpu/prompt_host_isa.hpp"

#include "basalt/kernels/cpu/expert_layout.hpp"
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

constexpr size_t kBytes = size_t{384} << 20;   // of weights: more than any cache holds
constexpr int kMostRows = 16;

/// The products as one instruction set computes them.
struct Isa {
    const char* name;
    bool there;
    void (*iq4_xs)(const uint8_t*, int64_t, int64_t, const uint8_t* const*, int64_t, int, float* const*);
    void (*q4_k)(const uint8_t*, int64_t, int64_t, const uint8_t* const*, int64_t, int, float* const*);
    void (*scaled)(const host::ScaledForm&, const uint8_t*, int64_t, int64_t, const uint8_t* const*, int64_t, int, float* const*);
    void (*columns)(const uint8_t*, int64_t, int64_t, const uint8_t* const*, int64_t, int, float* const*);
    void (*low_bit)(QuantFormat, const uint8_t*, int64_t, int64_t, const uint8_t* const*, int64_t, int, float* const*);
};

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

/// Matrices [n_out][n_in] of `type`. `columns`: MXFP4 by columns. `zeros`: of 16 values that meet them.
void time(const std::vector<Isa>& sets, const std::vector<int>& threads, const char* name, QuantFormat type, int n_out, int n_in, bool columns = false, int zeros = 0) {
    const size_t bytes = static_cast<size_t>(row_bytes(type, n_in)) * static_cast<size_t>(n_out);
    const int count = static_cast<int>(kBytes / bytes);
    std::vector<uint8_t> w(static_cast<size_t>(count) * bytes);
    {
        const std::vector<uint8_t> a = random_rows(type, n_out, n_in, 3);
        for (size_t e = 0; e < w.size(); e += bytes) std::memcpy(&w[e], a.data(), bytes);
    }
    const std::vector<uint8_t> x = rounded_rows(n_in, type == QuantFormat::Q4_K, 5, zeros);
    std::printf("%s %d x %d, %zu bytes, %d of them\n", name, n_out, n_in, bytes, count);
    const auto run = [&](const Isa& set, int t, int n) {   // us a matrix
        std::atomic<int> next{0};
        const auto work = [&] {
            std::vector<float> o(static_cast<size_t>(kMostRows) * static_cast<size_t>(n_out));
            const uint8_t* px[kMostRows];
            float* po[kMostRows];
            for (int i = 0; i < kMostRows; ++i) px[i] = x.data() + i * 144, po[i] = o.data() + static_cast<size_t>(i) * static_cast<size_t>(n_out);
            for (int e; (e = next.fetch_add(1)) < count;) {
                const uint8_t* m = &w[static_cast<size_t>(e) * bytes];
                if (columns) set.columns(m, n_out, n_in, px, kMostRows * 144, n, po);
                else if (type == QuantFormat::IQ4_XS) set.iq4_xs(m, n_out, n_in, px, kMostRows * 144, n, po);
                else if (type == QuantFormat::Q4_K) set.q4_k(m, n_out, n_in, px, kMostRows * 144, n, po);
                else if (host::low_bit_form(type) != nullptr) set.low_bit(type, m, n_out, n_in, px, kMostRows * 144, n, po);
                else set.scaled(*host::scaled_form(type), m, n_out, n_in, px, kMostRows * 144, n, po);
            }
        };
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> pool;
        for (int i = 1; i < t; ++i) pool.emplace_back(work);
        work();
        for (auto& p : pool) p.join();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / count;
    };
    for (const int t : threads)
        for (const int n : {1, 2, 4, 8, 16}) {
            std::vector<double> best(sets.size(), 1e30);
            for (size_t k = 0; k < sets.size(); ++k) best[k] = run(sets[k], t, n);
            for (size_t k = sets.size(); k-- > 0;) best[k] = std::min(best[k], run(sets[k], t, n));
            std::printf("  %2d threads, %2d rows:", t, n);
            for (size_t k = 0; k < sets.size(); ++k) std::printf("  %s %7.1f us, %5.1f GB/s", sets[k].name, best[k], static_cast<double>(bytes) / best[k] * 1e-3);
            std::printf("\n");
        }
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<int> threads;
    for (int i = 1; i < argc; ++i) threads.push_back(std::atoi(argv[i]));
    if (threads.empty()) threads = {1, 6};
    std::vector<Isa> sets;
    for (const Isa& set : {Isa{"AVX2", basalt::kernels::cpu::cpu_avx2_ok(), host::products_iq4_xs_avx2, host::products_q4_k_avx2, host::products_scaled_avx2,
                                [](const uint8_t* w, int64_t n_out, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out) {
                                    host::products_columns_avx2(*host::scaled_form(QuantFormat::MXFP4), w, n_out, cols, rows, stride, n, out);
                                },
                                host::products_low_bit_avx2},
                           Isa{"AVX-512", basalt::kernels::cpu::cpu_avx512_ok(), host::products_iq4_xs_avx512, host::products_q4_k_avx512, host::products_scaled_avx512, host::products_mxfp4_columns_avx512, host::products_low_bit_avx512}})
        if (set.there) sets.push_back(set);
    if (sets.empty()) return std::printf("no vector code for this CPU\n"), 0;
    // Flash-Next's gate and up, and its down
    for (const QuantFormat f : {QuantFormat::IQ2_XXS, QuantFormat::IQ2_XS, QuantFormat::IQ2_S, QuantFormat::IQ3_XXS, QuantFormat::IQ3_S}) time(sets, threads, type_name(f), f, 1280, 2560);
    time(sets, threads, "Q2_0", QuantFormat::Q2_0, 2560, 640);
    time(sets, threads, "IQ4_NL", QuantFormat::IQ4_NL, 2560, 640);
    time(sets, threads, "IQ4_XS", QuantFormat::IQ4_XS, 1024, 2048);
    time(sets, threads, "Q4_K", QuantFormat::Q4_K, 2048, 512);
    time(sets, threads, "Q4_0", QuantFormat::Q4_0, 1856, 2688);
    time(sets, threads, "IQ4_NL", QuantFormat::IQ4_NL, 1856, 2688);
    time(sets, threads, "MXFP4", QuantFormat::MXFP4, 1856, 2688);
    // NemoChonk's down matrix: 84 % of the hidden values are zero
    time(sets, threads, "MXFP4, 13 of 16 values zero,", QuantFormat::MXFP4, 768, 4096, false, 13);
    time(sets, threads, "MXFP4 by columns, 13 of 16 values zero,", QuantFormat::MXFP4, 768, 4096, true, 13);
    return 0;
}
