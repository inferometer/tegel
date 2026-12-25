// tests/oldgpu/prompt_host_parity.cpp - a prompt's products of packed weights (prefill::mmq) against oldgpu::prompt_host, which
// repeats them on the CPU from the rows the card rounded: the same bits for any number of rows.
#include "oldgpu/prompt_host.hpp"

#include "basalt/prefill/moe_mmq.hpp"
#include "random_blocks.hpp"

#include <cuda_runtime.h>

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

/// `rows` random rows through the card's rounding, then their products with a [w_rows, cols] matrix on the card and on the CPU.
void compare(mmq::Context& context, QuantFormat f, int w_rows, int cols, int rows, unsigned seed) {
    std::vector<uint8_t> w = random_rows(f, w_rows, cols, seed);
    const size_t bytes = static_cast<size_t>(w_rows) * static_cast<size_t>(row_bytes(f, cols));
    if (f == QuantFormat::IQ4_XS) {   // a trained matrix's scale: random bytes would be any half, NaN too
        std::mt19937 rng(seed + 1);
        std::uniform_real_distribution<float> u(0.0001f, 0.0004f);
        for (size_t b = 0; b + 136 <= bytes; b += 136) {
            const uint16_t h = basalt::kernels::f16_from_f32(rng() % 8 == 0 ? -u(rng) : u(rng));
            std::memcpy(w.data() + b, &h, 2);
        }
    }
    const int type = static_cast<int>(f);
    const size_t past = mmq::read_past_bytes(type, cols), q8 = mmq::q8_bytes(rows, cols);
    std::vector<float> hx(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    std::mt19937 rng(seed + 2);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (int r = 0; r < rows; ++r) {
        const float size = r % 3 == 0 ? 40.0f : r % 3 == 1 ? 1.0f : 0.02f;
        for (int c = 0; c < cols; ++c) hx[static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c)] = size * normal(rng);
    }
    for (int c = 0; rows > 1 && c < 64; ++c) hx[static_cast<size_t>(cols) + static_cast<size_t>(c)] = 0.0f;   // blocks of zeros

    uint8_t* d_w = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    void* d_codes = nullptr;
    int32_t *d_ids = nullptr, *d_bounds = nullptr;
    ck(cudaMalloc(&d_w, bytes + past)), ck(cudaMemset(d_w, 0, bytes + past)), ck(cudaMemcpy(d_w, w.data(), bytes, cudaMemcpyHostToDevice));
    ck(cudaMalloc(&d_x, hx.size() * 4)), ck(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMalloc(&d_y, static_cast<size_t>(rows) * static_cast<size_t>(w_rows) * 4));
    ck(cudaMalloc(&d_codes, q8)), ck(cudaMalloc(&d_ids, static_cast<size_t>(rows) * 4)), ck(cudaMalloc(&d_bounds, 8));
    const int32_t span[2] = {0, rows};
    ck(cudaMemcpy(d_bounds, span, 8, cudaMemcpyHostToDevice));
    mmq::iota(d_ids, rows, nullptr);
    mmq::load(type, w_rows);
    mmq::quantize(d_x, nullptr, d_codes, type, cols, cols, rows, nullptr);
    mmq::Product p;
    p.w = d_w, p.type = type, p.w_rows = w_rows, p.w_cols = cols, p.expert_bytes = bytes, p.n = 1, p.xq = d_codes;
    p.bounds = d_bounds, p.ids = d_ids, p.total_rows = p.max_rows = rows, p.dst = d_y, p.ld_dst = w_rows;
    context.run(p, nullptr);
    std::vector<float> card(static_cast<size_t>(rows) * static_cast<size_t>(w_rows));
    ck(cudaMemcpy(card.data(), d_y, card.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<uint8_t> card_codes(q8);
    ck(cudaMemcpy(card_codes.data(), d_codes, q8, cudaMemcpyDeviceToHost));

    // the card keeps block k of row r at block k * rows + r: 16 bytes of scales (and sums), then 128 codes
    const int blocks = cols / 128;
    size_t differ = 0;
    std::vector<int8_t> codes(static_cast<size_t>(cols));
    std::vector<uint8_t> scales(static_cast<size_t>(blocks) * 16);
    std::vector<float> mine(static_cast<size_t>(w_rows));
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < blocks; ++k) {
            const uint8_t* b = card_codes.data() + (static_cast<size_t>(k) * static_cast<size_t>(rows) + static_cast<size_t>(r)) * 144;
            std::memcpy(scales.data() + 16 * k, b, 16), std::memcpy(codes.data() + 128 * k, b + 16, 128);
        }
        if (f == QuantFormat::IQ4_XS)
            host::product_iq4_xs(w.data(), w_rows, cols, codes.data(), reinterpret_cast<const float*>(scales.data()), mine.data());
        else
            host::product_q4_k(w.data(), w_rows, cols, codes.data(), reinterpret_cast<const uint16_t*>(scales.data()), mine.data());
        const float* theirs = card.data() + static_cast<size_t>(r) * static_cast<size_t>(w_rows);
        for (int i = 0; i < w_rows; ++i) differ += std::memcmp(&mine[static_cast<size_t>(i)], theirs + i, 4) != 0;
    }
    failures += differ != 0;
    std::printf("  %s %s %d x %d, %d rows: %zu of %zu products differ\n", differ == 0 ? "ok  " : "FAIL", quant_format_name(f), w_rows, cols, rows,
                differ, card.size());
    cudaFree(d_w), cudaFree(d_x), cudaFree(d_y), cudaFree(d_codes), cudaFree(d_ids), cudaFree(d_bounds);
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
        compare(context, QuantFormat::IQ4_XS, 1024, 2048, rows, seed += 3);   // Qwen4's gate and up
        compare(context, QuantFormat::Q4_K, 2048, 512, rows, seed += 3);      // and its down
        compare(context, QuantFormat::IQ4_XS, 1280, 2560, rows, seed += 3);
        compare(context, QuantFormat::Q4_K, 1024, 2048, rows, seed += 3);
    }
    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
