// tests/oldgpu/head_shortlist_test.cpp - a head's scores by an estimate first: those near the best have the whole product's
// bits, all others the lowest value, and which are which is the estimate's word, worked out here from the bytes.
#include "basalt/backend/types.hpp"
#include "oldgpu/head_shortlist.hpp"
#include "oldgpu/row_product.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt;
using oldgpu::HeadShortlist;

static int failed = 0;
static void check(bool ok, const char* what) {
    if (!ok) std::printf("FAIL %s\n", what), ++failed;
}
static float half(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    return (h >> 15 ? -1.0f : 1.0f) * (e == 0 ? std::ldexp(static_cast<float>(m), -24) : std::ldexp(static_cast<float>(1024 + m), e - 25));
}

int main() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return std::printf("no card\n"), 77;
    constexpr int kRows = 9000;
    std::mt19937 rng(11);
    cudaStream_t s = nullptr;
    check(cudaStreamCreate(&s) == cudaSuccess, "a stream");
    check(HeadShortlist::takes(static_cast<int>(backend::QuantFormat::Q6_K), kRows, 2048) && !HeadShortlist::takes(static_cast<int>(backend::QuantFormat::Q8_0), kRows, 2048) &&
              !HeadShortlist::takes(static_cast<int>(backend::QuantFormat::Q6_K), kRows, 2048 + 32) && !HeadShortlist::takes(static_cast<int>(backend::QuantFormat::Q6_K), 1 << 20, 2048),
          "Q6_K alone, in whole blocks, of a length the search takes");
    for (const int cols : {2048, 2304, 256}) {   // an even and an odd number of blocks, and one
        const int blocks = cols / 256;
        const size_t row_bytes = static_cast<size_t>(blocks) * 210, n = kRows * row_bytes;
        std::vector<uint8_t> w(n);
        for (uint8_t& b : w) b = static_cast<uint8_t>(rng());
        for (size_t at = 208; at < n; at += 210) w[at] = static_cast<uint8_t>(rng()), w[at + 1] = static_cast<uint8_t>(0x04 | (rng() & 0x83));   // steps of 2^-14
        std::normal_distribution<float> normal(0.0f, 1.0f);
        std::vector<float> x(4 * static_cast<size_t>(cols));
        for (float& v : x) v = normal(rng);
        x[5] = 12.0f;
        const auto on_card = [](const auto& v) {
            using T = std::remove_cvref_t<decltype(v[0])>;
            T* d = nullptr;
            check(cudaMalloc(reinterpret_cast<void**>(&d), v.size() * sizeof(T) + 256) == cudaSuccess && cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess, "room on the card");
            return d;
        };
        std::vector<float> whole(4 * static_cast<size_t>(kRows)), out(whole.size());
        uint8_t* const dw = on_card(w);
        float *const dx = on_card(x), *const dout = on_card(out);
        HeadShortlist head;
        check(!head.is_open() && head.run(s, dw, false, kRows, cols, dx, 1, 1.0f, dout) != cudaSuccess, "nothing before it is opened");
        check(head.open(cols) == cudaSuccess, "its buffers");
        std::string err;
        const auto fetch = [&](std::vector<float>& to) { check(cudaMemcpyAsync(to.data(), dout, to.size() * 4, cudaMemcpyDeviceToHost, s) == cudaSuccess && cudaStreamSynchronize(s) == cudaSuccess, "the scores"); };

        // the estimates
        std::vector<double> guess(whole.size());
        for (size_t k = 0; k < 4; ++k) {
            float most = 0.0f;
            for (int i = 0; i < cols; ++i) most = std::max(most, std::fabs(x[k * static_cast<size_t>(cols) + static_cast<size_t>(i)]));
            const float one = most / 127.0f;
            for (size_t r = 0; r < kRows; ++r) {
                double sum = 0.0;
                for (size_t i = 0; i < static_cast<size_t>(cols); ++i) {
                    const uint8_t* const q = w.data() + r * row_bytes + i / 256 * 210;
                    const size_t e = i % 256, high = (q[128 + e / 128 * 32 + e % 32] >> (e % 128 / 32 * 2)) & 3u;
                    uint16_t d = 0;
                    std::memcpy(&d, q + 208, 2);
                    sum += static_cast<double>(half(d)) * static_cast<int8_t>(q[192 + e / 16]) * (16.0 * static_cast<double>(high) - 24.5) * std::nearbyint(x[k * static_cast<size_t>(cols) + i] / one) * one;
                }
                guess[k * kRows + r] = sum;
            }
        }
        double cut[4];
        for (std::ptrdiff_t k = 0; k < 4; ++k) {
            std::vector<double> g(guess.begin() + k * kRows, guess.begin() + (k + 1) * kRows);
            std::nth_element(g.begin(), g.begin() + HeadShortlist::kBest - 1, g.end(), std::greater<>());
            cut[k] = g[HeadShortlist::kBest - 1];
        }
        const auto margin = static_cast<float>(0.2 * (*std::max_element(guess.begin(), guess.begin() + kRows) - cut[0]));
        for (int rows = 1; rows <= 4; ++rows) {
            const size_t all = static_cast<size_t>(rows) * kRows;
            check(oldgpu::row_product(s, backend::QuantFormat::Q6_K, dw, kRows, cols, dx, dout, kRows, rows, err), "the whole product");
            fetch(whole);
            check(head.run(s, dw, false, kRows, cols, dx, rows, 1e30f, dout) == cudaSuccess, "a margin that takes all");
            fetch(out);
            check(std::memcmp(out.data(), whole.data(), all * 4) == 0, "every score then has the whole product's bits");
            check(head.run(s, dw, false, kRows, cols, dx, rows, margin, dout) == cudaSuccess, "a narrow margin");
            fetch(out);
            size_t scored = 0, missing = 0, other = 0, split = 0;
            for (size_t r = 0; r < kRows; ++r) {
                const bool there = out[r] != -FLT_MAX;
                scored += there;
                bool near = false;
                for (size_t k = 0; k < static_cast<size_t>(rows); ++k) {
                    near |= guess[k * kRows + r] > cut[k] - margin + 1e-4 * std::fabs(cut[k]);
                    other += there && std::memcmp(&out[k * kRows + r], &whole[k * kRows + r], 4) != 0;
                    split += (out[k * kRows + r] != -FLT_MAX) != there;
                }
                missing += near && !there;
            }
            check(missing == 0, "every token within the margin has a score");
            check(other == 0 && split == 0, "with the whole product's bits, for all rows of x");
            check(scored >= static_cast<size_t>(HeadShortlist::kBest) && scored < kRows / 4, "and most tokens have none");
        }
        x[7] = NAN;
        check(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess && head.run(s, dw, false, kRows, cols, dx, 1, 1.0f, dout) == cudaSuccess, "an input that is no number");
        fetch(out);
        const auto odd = std::count_if(out.begin(), out.begin() + kRows, [](float v) { return !std::isfinite(v); });
        const auto none = std::count(out.begin(), out.begin() + kRows, -FLT_MAX);
        check(odd > 0 && odd + none == kRows, "shows in every score there is");
        (void) cudaFree(dw), (void) cudaFree(dx), (void) cudaFree(dout);
    }
    std::printf(failed == 0 ? "PASS oldgpu_head_shortlist_test\n" : "%d checks failed\n", failed);
    return failed != 0;
}
