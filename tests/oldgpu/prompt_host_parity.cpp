// tests/oldgpu/prompt_host_parity.cpp - a prompt's products of packed weights (prefill::mmq) against oldgpu::prompt_host, which
// repeats them on the CPU from the rows the card rounded: the same bits for any number of rows, experts and tile height.
#include "oldgpu/prompt_host.hpp"

#include "basalt/prefill/moe_mmq.hpp"
#include "random_blocks.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace oldgpu_test;
namespace mmq = basalt::prefill::mmq;
namespace host = basalt::oldgpu::prompt_host;

void ck(cudaError_t e) {
    if (e != cudaSuccess) std::printf("%s\n", cudaGetErrorString(e)), std::exit(1);
}

int failures = 0;
size_t compared = 0;

/// Random rows through the card's rounding, then their products on the card and on the CPU: expert e takes rows[e] of them
/// and has a [w_rows, cols] matrix of its own. One expert: weights by address and stride; several: by a pointer each, as a
/// prompt's experts are launched. `tile` > 0 picks the launch's tile height (the most rows of an expert must exceed it).
void compare(mmq::Context& context, QuantFormat f, int w_rows, int cols, const std::vector<int>& rows, int tile, unsigned seed) {
    const int n = static_cast<int>(rows.size());
    std::vector<int32_t> bounds(1, 0);
    int most = 0;
    for (const int r : rows) bounds.push_back(bounds.back() + r), most = std::max(most, r);
    const int total = bounds.back();
    const size_t bytes = static_cast<size_t>(w_rows) * static_cast<size_t>(row_bytes(f, cols));
    const std::vector<uint8_t> w = random_rows(f, static_cast<int64_t>(n) * w_rows, cols, seed);
    const int type = static_cast<int>(f);
    const size_t past = mmq::read_past_bytes(type, cols), q8 = mmq::q8_bytes(total, cols);
    std::vector<float> hx(static_cast<size_t>(total) * static_cast<size_t>(cols));
    std::mt19937 rng(seed + 2);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (int r = 0; r < total; ++r) {
        const float size = r % 3 == 0 ? 40.0f : r % 3 == 1 ? 1.0f : 0.02f;
        for (int c = 0; c < cols; ++c) hx[static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c)] = size * normal(rng);
    }
    for (int c = 0; total > 1 && c < 64; ++c) hx[static_cast<size_t>(cols) + static_cast<size_t>(c)] = 0.0f;   // blocks of zeros

    uint8_t* d_w = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    void* d_codes = nullptr;
    const void** d_ptrs = nullptr;
    int32_t *d_ids = nullptr, *d_bounds = nullptr;
    ck(cudaMalloc(&d_w, n * bytes + past)), ck(cudaMemset(d_w, 0, n * bytes + past)), ck(cudaMemcpy(d_w, w.data(), n * bytes, cudaMemcpyHostToDevice));
    ck(cudaMalloc(&d_x, hx.size() * 4)), ck(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMalloc(&d_y, static_cast<size_t>(total) * static_cast<size_t>(w_rows) * 4));
    ck(cudaMalloc(&d_codes, q8)), ck(cudaMalloc(&d_ids, static_cast<size_t>(total) * 4));
    ck(cudaMalloc(&d_bounds, bounds.size() * 4)), ck(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice));
    std::vector<const void*> ptrs;
    for (int e = 0; e < n; ++e) ptrs.push_back(d_w + static_cast<size_t>(e) * bytes);
    ck(cudaMalloc(&d_ptrs, ptrs.size() * sizeof(void*))), ck(cudaMemcpy(d_ptrs, ptrs.data(), ptrs.size() * sizeof(void*), cudaMemcpyHostToDevice));
    mmq::iota(d_ids, total, nullptr);
    mmq::load(type, w_rows, n > 1);
    mmq::quantize(d_x, nullptr, d_codes, type, cols, cols, total, nullptr);
    mmq::Product p;
    p.type = type, p.w_rows = w_rows, p.w_cols = cols, p.expert_bytes = bytes, p.n = n, p.xq = d_codes;
    p.bounds = d_bounds, p.ids = d_ids, p.total_rows = total, p.max_rows = most, p.opt_rows = tile, p.dst = d_y, p.ld_dst = w_rows;
    if (n > 1) p.w_ptrs = d_ptrs;
    else p.w = d_w;
    context.run(p, nullptr);
    std::vector<float> card(static_cast<size_t>(total) * static_cast<size_t>(w_rows));
    ck(cudaMemcpy(card.data(), d_y, card.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<uint8_t> card_codes(q8);
    ck(cudaMemcpy(card_codes.data(), d_codes, q8, cudaMemcpyDeviceToHost));

    // the card keeps block k of row r at block k * total + r: 16 bytes of scales (and sums), then 128 codes
    const int blocks = cols / 128;
    size_t differ = 0;
    std::vector<int8_t> codes(static_cast<size_t>(cols));
    std::vector<uint8_t> scales(static_cast<size_t>(blocks) * 16);
    std::vector<float> mine(static_cast<size_t>(w_rows));
    for (int e = 0; e < n; ++e) {
        const uint8_t* we = w.data() + static_cast<size_t>(e) * bytes;
        for (int r = bounds[static_cast<size_t>(e)]; r < bounds[static_cast<size_t>(e) + 1]; ++r) {
            for (int k = 0; k < blocks; ++k) {
                const uint8_t* b = card_codes.data() + (static_cast<size_t>(k) * static_cast<size_t>(total) + static_cast<size_t>(r)) * 144;
                std::memcpy(scales.data() + 16 * k, b, 16), std::memcpy(codes.data() + 128 * k, b + 16, 128);
            }
            if (f == QuantFormat::IQ4_XS)
                host::product_iq4_xs(we, w_rows, cols, codes.data(), reinterpret_cast<const float*>(scales.data()), mine.data());
            else if (host::product_scaled(f, we, w_rows, cols, codes.data(), reinterpret_cast<const float*>(scales.data()), mine.data()) ||
                     host::product_low_bit(f, we, w_rows, cols, codes.data(), reinterpret_cast<const float*>(scales.data()), mine.data()))
                ;
            else
                host::product_q4_k(we, w_rows, cols, codes.data(), reinterpret_cast<const uint16_t*>(scales.data()), mine.data());
            const float* theirs = card.data() + static_cast<size_t>(r) * static_cast<size_t>(w_rows);
            for (int i = 0; i < w_rows; ++i) differ += std::memcmp(&mine[static_cast<size_t>(i)], theirs + i, 4) != 0;
        }
    }
    failures += differ != 0;
    compared += card.size();
    std::printf("  %s %s %d x %d, %d rows of %d experts (most %d", differ == 0 ? "ok  " : "FAIL", quant_format_name(f), w_rows, cols, total, n, most);
    if (tile > 0) std::printf(", tile %d", tile);
    std::printf("): %zu of %zu products differ\n", differ, card.size());
    cudaFree(d_w), cudaFree(d_x), cudaFree(d_y), cudaFree(d_codes), cudaFree(d_ptrs), cudaFree(d_ids), cudaFree(d_bounds);
}

}  // namespace

int main() {
    cudaDeviceProp card;
    if (cudaGetDeviceProperties(&card, 0) != cudaSuccess) return std::printf("no CUDA device: skipped\n"), 77;
    if (!mmq::fits(static_cast<int>(QuantFormat::IQ4_XS), 1024) || !mmq::fits(static_cast<int>(QuantFormat::Q4_K), 2048)) return std::printf("%s has no prompt tiles: skipped\n", card.name), 77;
    std::printf("%s\n", card.name);
    mmq::Context context;
    unsigned seed = 11;
    for (const int rows : {1, 2, 3, 7, 16, 17, 70, 129, 600}) {
        compare(context, QuantFormat::IQ4_XS, 1024, 2048, {rows}, 0, seed += 3);   // Qwen4's gate and up
        compare(context, QuantFormat::Q4_K, 2048, 512, {rows}, 0, seed += 3);      // and its down
        compare(context, QuantFormat::IQ4_XS, 1280, 2560, {rows}, 0, seed += 3);
        compare(context, QuantFormat::Q4_K, 1024, 2048, {rows}, 0, seed += 3);
    }
    // several experts of unequal rows in one launch: every tile height, then the heights the launch picks itself
    std::vector<std::vector<int>> groups;
    for (const int tile : {8, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128}) groups.push_back({tile + 1, 1, 5});
    groups.push_back(std::vector<int>(16, 1));
    groups.push_back({1, 9, 2, 30, 1, 1, 4, 17, 3, 1, 2, 6, 1, 12, 1, 5, 2, 1, 8, 1, 3, 22, 1, 1, 7, 2, 1, 4, 1, 10, 2, 1});
    groups.push_back(std::vector<int>(40, 3));
    for (size_t g = 0; g < groups.size(); ++g) {
        const int tile = g < 11 ? groups[g][0] - 1 : 0;
        compare(context, QuantFormat::IQ4_XS, 1024, 2048, groups[g], tile, seed += 3);
        compare(context, QuantFormat::Q4_K, 2048, 512, groups[g], tile, seed += 3);
    }
    // the types with one scale for 32 values, in the shapes of Nemotron's (Q4_0), Inkling's (IQ4_NL) and NemoChonk's (MXFP4) experts
    for (const QuantFormat f : {QuantFormat::Q4_0, QuantFormat::IQ4_NL, QuantFormat::MXFP4}) {
        if (!mmq::fits(static_cast<int>(f), 928) || !mmq::fits(static_cast<int>(f), 2304)) {
            std::printf("  no prompt tiles for %s on this card\n", quant_format_name(f));
            continue;
        }
        for (const int rows : {1, 3, 17, 70, 129, 600}) compare(context, f, 928, 2688, {rows}, 0, seed += 3), compare(context, f, 2304, 1152, {rows}, 0, seed += 3);
        for (size_t g = 0; g < groups.size(); g += 3) compare(context, f, 2304, 1152, groups[g], g < 11 ? groups[g][0] - 1 : 0, seed += 3);
    }
    // the types of two and three bits, in the shapes of Flash-Next's gate and up, and of its down
    for (const QuantFormat f : {QuantFormat::IQ2_XXS, QuantFormat::IQ2_XS, QuantFormat::IQ2_S, QuantFormat::IQ3_XXS, QuantFormat::IQ3_S, QuantFormat::Q2_0}) {
        const int w_rows = f == QuantFormat::Q2_0 ? 2560 : 1280, cols = f == QuantFormat::Q2_0 ? 640 : 2560;
        if (!mmq::fits(static_cast<int>(f), w_rows)) {
            std::printf("  no prompt tiles for %s on this card\n", quant_format_name(f));
            continue;
        }
        for (const int rows : {1, 3, 17, 70, 129, 600}) compare(context, f, w_rows, cols, {rows}, 0, seed += 3);
        for (size_t g = 0; g < groups.size(); g += 3) compare(context, f, w_rows, cols, groups[g], g < 11 ? groups[g][0] - 1 : 0, seed += 3);
    }
    std::printf("%zu products compared\n", compared);
    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
