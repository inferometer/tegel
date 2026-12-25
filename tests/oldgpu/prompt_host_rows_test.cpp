// tests/oldgpu/prompt_host_rows_test.cpp - prompt_host's products of several rows in one pass over the weights against
// its product of one row, which the card's products are checked against: the same bits for any number of rows, any
// place of a row among them and matrices whose rows do not fill the last pass.
#include "oldgpu/prompt_host.hpp"
#include "oldgpu/prompt_host_isa.hpp"

#include "basalt/kernels/cpu/expert_layout.hpp"
#include "random_blocks.hpp"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace oldgpu_test;
namespace host = basalt::oldgpu::prompt_host;

int failures = 0;
size_t compared = 0;

const char* name_of(QuantFormat f) {
    return f == QuantFormat::IQ4_XS ? "IQ4_XS" : f == QuantFormat::Q4_K ? "Q4_K" : f == QuantFormat::Q4_0 ? "Q4_0" : f == QuantFormat::IQ4_NL ? "IQ4_NL" : "MXFP4";
}

using Products = void (*)(const uint8_t*, int64_t, int64_t, const uint8_t* const*, int64_t, int, float* const*);

/// `n` random rounded rows laid out as the card keeps them (block k of row r at block k * n + r), every code from -127
/// to 127 and scales of both signs, through `products` and row by row through the product of one row.
void compare(const char* name, Products products, QuantFormat f, int w_rows, int cols, int n, unsigned seed) {
    const std::vector<uint8_t> w = random_rows(f, w_rows, cols, seed);
    const int blocks = cols / 128;
    const int64_t stride = static_cast<int64_t>(n) * 144;
    std::vector<uint8_t> rounded(static_cast<size_t>(blocks) * static_cast<size_t>(stride));
    std::mt19937 rng(seed + 1);
    std::uniform_real_distribution<float> u(0.001f, 0.9f);
    for (size_t b = 0; b < rounded.size(); b += 144) {
        for (int s = 0; s < 4; ++s) {
            const float d = rng() % 16 == 0 ? 0.0f : u(rng);
            if (f != QuantFormat::Q4_K) {
                std::memcpy(&rounded[b + 4 * static_cast<size_t>(s)], &d, 4);
            } else {
                const uint16_t pair[2] = {basalt::kernels::f16_from_f32(d), basalt::kernels::f16_from_f32(d * (static_cast<float>(rng() % 8129) - 4064.0f))};
                std::memcpy(&rounded[b + 4 * static_cast<size_t>(s)], pair, 4);
            }
        }
        for (int i = 0; i < 128; ++i) rounded[b + 16 + static_cast<size_t>(i)] = static_cast<uint8_t>(static_cast<int>(rng() % 255) - 127);
    }
    std::vector<const uint8_t*> rows;
    std::vector<std::vector<float>> out(static_cast<size_t>(n), std::vector<float>(static_cast<size_t>(w_rows) + 1, 7.0f));
    std::vector<float*> outs;
    for (int r = 0; r < n; ++r) rows.push_back(rounded.data() + static_cast<size_t>(r) * 144), outs.push_back(out[static_cast<size_t>(r)].data());
    if (products != nullptr) products(w.data(), w_rows, cols, rows.data(), stride, n, outs.data());
    else if (std::strcmp(name, "avx2") == 0) host::products_scaled_avx2(*host::scaled_form(f), w.data(), w_rows, cols, rows.data(), stride, n, outs.data());
    else host::products(f, w.data(), w_rows, cols, rows.data(), stride, n, outs.data());

    size_t differ = 0;
    std::vector<int8_t> codes(static_cast<size_t>(cols));
    std::vector<uint8_t> scales(static_cast<size_t>(blocks) * 16);
    std::vector<float> one(static_cast<size_t>(w_rows));
    for (int r = 0; r < n; ++r) {
        for (int k = 0; k < blocks; ++k) {
            const uint8_t* b = rows[static_cast<size_t>(r)] + k * stride;
            std::memcpy(scales.data() + 16 * k, b, 16), std::memcpy(codes.data() + 128 * k, b + 16, 128);
        }
        if (f == QuantFormat::IQ4_XS)
            host::product_iq4_xs(w.data(), w_rows, cols, codes.data(), reinterpret_cast<const float*>(scales.data()), one.data());
        else if (host::product_scaled(f, w.data(), w_rows, cols, codes.data(), reinterpret_cast<const float*>(scales.data()), one.data()))
            ;
        else
            host::product_q4_k(w.data(), w_rows, cols, codes.data(), reinterpret_cast<const uint16_t*>(scales.data()), one.data());
        for (int i = 0; i < w_rows; ++i) differ += std::memcmp(&one[static_cast<size_t>(i)], &out[static_cast<size_t>(r)][static_cast<size_t>(i)], 4) != 0;
        differ += out[static_cast<size_t>(r)][static_cast<size_t>(w_rows)] != 7.0f;   // nothing written past a row's products
    }
    failures += differ != 0;
    compared += static_cast<size_t>(n) * static_cast<size_t>(w_rows);
    if (differ != 0) std::printf("  FAIL %s %s %d x %d, %d rows: %zu products differ\n", name, name_of(f), w_rows, cols, n, differ);
}

void all(const char* name, Products iq4_xs, Products q4_k) {
    unsigned seed = 5;
    for (const int n : {1, 2, 3, 4, 8, 16, 31, 32, 33, 70}) {
        compare(name, iq4_xs, QuantFormat::IQ4_XS, 1024, 2048, n, seed += 3);   // Qwen4's gate and up
        compare(name, q4_k, QuantFormat::Q4_K, 2048, 512, n, seed += 3);        // and its down
    }
    // the types with one scale for 32 values, in the shapes of Nemotron's, Inkling's and NemoChonk's experts
    for (const QuantFormat f : {QuantFormat::Q4_0, QuantFormat::IQ4_NL, QuantFormat::MXFP4}) {
        for (const int n : {1, 2, 5, 31, 32, 33, 70}) compare(name, nullptr, f, 928, 2688, n, seed += 3), compare(name, nullptr, f, 2304, 1152, n, seed += 3);
        for (const int w_rows : {1, 7, 9, 13}) compare(name, nullptr, f, w_rows, 768, 3, seed += 3);
    }
    for (const int w_rows : {1, 7, 9, 13})
        for (const int n : {1, 5}) {
            compare(name, iq4_xs, QuantFormat::IQ4_XS, w_rows, 768, n, seed += 3);
            compare(name, q4_k, QuantFormat::Q4_K, w_rows, 256, n, seed += 3);
        }
}

}  // namespace

int main() {
    all("picked", host::products_iq4_xs, host::products_q4_k);
    if (basalt::kernels::cpu::cpu_avx2_ok()) all("avx2", host::products_iq4_xs_avx2, host::products_q4_k_avx2);
    else std::printf("no AVX2: only the product of one row was run\n");
    // the entry by type takes what covers() names, and nothing else
    if (host::covers(QuantFormat::IQ4_XS) && host::covers(QuantFormat::Q4_K))
        all("by type",
            [](const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out) {
                failures += !host::products(QuantFormat::IQ4_XS, w, w_rows, cols, rows, stride, n, out);
            },
            [](const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out) {
                failures += !host::products(QuantFormat::Q4_K, w, w_rows, cols, rows, stride, n, out);
            });
    failures += host::covers(QuantFormat::Q8_0) || host::products(QuantFormat::Q8_0, nullptr, 0, 0, nullptr, 0, 0, nullptr);
    std::printf("%zu products compared\n%s\n", compared, failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
