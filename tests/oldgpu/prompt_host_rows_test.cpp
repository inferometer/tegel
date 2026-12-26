// tests/oldgpu/prompt_host_rows_test.cpp - prompt_host's products of several rows in one pass over the weights against
// its product of one row, which the card's products are checked against: the same bits for any number of rows, any
// place of a row among them and matrices whose rows do not fill the last pass. And an MXFP4 or Q4_0 matrix by columns against
// the same matrix by rows.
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

using Products = void (*)(const uint8_t*, int64_t, int64_t, const uint8_t* const*, int64_t, int, float* const*);
using ScaledProducts = void (*)(const host::ScaledForm&, const uint8_t*, int64_t, int64_t, const uint8_t* const*, int64_t, int, float* const*);
using LowBitProducts = void (*)(QuantFormat, const uint8_t*, int64_t, int64_t, const uint8_t* const*, int64_t, int, float* const*);

/// The products of one instruction set; `scaled`, the columns' and `low_bit` null: the ones prompt_host picks.
struct Set {
    const char* name;
    Products iq4_xs, q4_k;
    ScaledProducts scaled = nullptr;
    Products columns = nullptr;              ///< MXFP4 by columns
    ScaledProducts form_columns = nullptr;   ///< a type by columns, MXFP4 where `columns` is null
    LowBitProducts low_bit = nullptr;
};

/// `n` random rounded rows laid out as the card keeps them (block k of row r at block k * n + r), every code from -127
/// to 127 and scales of both signs, through `products` and row by row through the product of one row.
void compare(const Set& set, QuantFormat f, int w_rows, int cols, int n, unsigned seed) {
    const std::vector<uint8_t> w = random_rows(f, w_rows, cols, seed);
    const int blocks = (cols + 127) / 128;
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
    if (f == QuantFormat::IQ4_XS) set.iq4_xs(w.data(), w_rows, cols, rows.data(), stride, n, outs.data());
    else if (f == QuantFormat::Q4_K) set.q4_k(w.data(), w_rows, cols, rows.data(), stride, n, outs.data());
    else if (set.low_bit != nullptr && host::low_bit_form(f) != nullptr) set.low_bit(f, w.data(), w_rows, cols, rows.data(), stride, n, outs.data());
    else if (set.scaled != nullptr) set.scaled(*host::scaled_form(f), w.data(), w_rows, cols, rows.data(), stride, n, outs.data());
    else host::products(f, w.data(), w_rows, cols, rows.data(), stride, n, outs.data());

    size_t differ = 0;
    std::vector<int8_t> codes(static_cast<size_t>(blocks) * 128);
    std::vector<uint8_t> scales(static_cast<size_t>(blocks) * 16);
    std::vector<float> one(static_cast<size_t>(w_rows));
    for (int r = 0; r < n; ++r) {
        for (int k = 0; k < blocks; ++k) {
            const uint8_t* b = rows[static_cast<size_t>(r)] + k * stride;
            std::memcpy(scales.data() + 16 * k, b, 16), std::memcpy(codes.data() + 128 * k, b + 16, 128);
        }
        if (f == QuantFormat::IQ4_XS)
            host::product_iq4_xs(w.data(), w_rows, cols, codes.data(), reinterpret_cast<const float*>(scales.data()), one.data());
        else if (host::product_scaled(f, w.data(), w_rows, cols, codes.data(), reinterpret_cast<const float*>(scales.data()), one.data()) ||
                 host::product_low_bit(f, w.data(), w_rows, cols, codes.data(), reinterpret_cast<const float*>(scales.data()), one.data()))
            ;
        else
            host::product_q4_k(w.data(), w_rows, cols, codes.data(), reinterpret_cast<const uint16_t*>(scales.data()), one.data());
        for (int i = 0; i < w_rows; ++i) differ += std::memcmp(&one[static_cast<size_t>(i)], &out[static_cast<size_t>(r)][static_cast<size_t>(i)], 4) != 0;
        differ += out[static_cast<size_t>(r)][static_cast<size_t>(w_rows)] != 7.0f;   // nothing written past a row's products
    }
    failures += differ != 0;
    compared += static_cast<size_t>(n) * static_cast<size_t>(w_rows);
    if (differ != 0) std::printf("  FAIL %s %s %d x %d, %d rows: %zu products differ\n", set.name, type_name(f), w_rows, cols, n, differ);
}

void all(const Set& set) {
    unsigned seed = 5;
    const auto counts = [](const auto& run) {   // every number of rows a pass takes, and more than a pass
        for (int n = 1; n <= 33; ++n) run(n);
        run(70);
    };
    counts([&](int n) {
        compare(set, QuantFormat::IQ4_XS, 1024, 2048, n, seed += 3);   // Qwen4's gate and up
        compare(set, QuantFormat::Q4_K, 2048, 512, n, seed += 3);    // and its down
    });
    // the types with one scale for 32 values, in the shapes of Nemotron's, Inkling's and NemoChonk's experts
    for (const QuantFormat f : {QuantFormat::Q4_0, QuantFormat::IQ4_NL, QuantFormat::MXFP4}) {
        counts([&](int n) { compare(set, f, 928, 2688, n, seed += 3), compare(set, f, 2304, 1152, n, seed += 3); });
        for (const int w_rows : {1, 7, 9, 13, 15, 16, 17, 31, 33}) compare(set, f, w_rows, 768, 3, seed += 3);
        for (const int cols : {32, 96, 160, 416}) compare(set, f, 37, cols, 3, seed += 3);
    }
    // the types of two and three bits, in the shapes of Flash-Next's gate and up, and of its down
    for (const QuantFormat f : {QuantFormat::IQ2_XXS, QuantFormat::IQ2_XS, QuantFormat::IQ2_S, QuantFormat::IQ3_XXS, QuantFormat::IQ3_S, QuantFormat::Q2_0}) {
        const bool pairs = f == QuantFormat::Q2_0;
        counts([&](int n) { compare(set, f, pairs ? 2560 : 640, pairs ? 640 : 2560, n, seed += 3); });
        for (const int w_rows : {1, 7, 9, 13, 15, 16, 17, 31, 33}) compare(set, f, w_rows, 768, 3, seed += 3);
        for (const int cols : {64, 192, 320, 832}) if (pairs) compare(set, f, 37, cols, 3, seed += 3);
    }
    for (const int w_rows : {1, 7, 9, 13, 15, 16, 17, 31, 33})
        for (const int n : {1, 5}) {
            compare(set, QuantFormat::IQ4_XS, w_rows, 768, n, seed += 3);
            compare(set, QuantFormat::Q4_K, w_rows, 256, n, seed += 3);
        }
}

/// mxfp4_columns.hpp's and q4_columns.hpp's order, from its words: the scales [blocks][n_out] of `head` bytes, then the codes [32 lanes][blocks][n_out / 2], where
/// lane l of block b is column 32 b + l and byte j of 16 has row r + j in its low half and row r + 16 + j in the high one.
std::vector<uint8_t> to_columns(const std::vector<uint8_t>& rows, int n_out, int cols, size_t head) {
    const size_t blocks = static_cast<size_t>(cols) / 32, out = static_cast<size_t>(n_out);
    std::vector<uint8_t> c(rows.size());
    const auto code = [&](size_t r, size_t column) {
        const uint8_t* block = rows.data() + (r * blocks + column / 32) * (16 + head);
        return (block[head + column % 16] >> (column % 32 < 16 ? 0 : 4)) & 15;
    };
    for (size_t b = 0; b < blocks; ++b)
        for (size_t r = 0; r < out; ++r) std::memcpy(&c[(b * out + r) * head], &rows[(r * blocks + b) * (16 + head)], head);
    for (size_t l = 0; l < 32; ++l)
        for (size_t b = 0; b < blocks; ++b)
            for (size_t r = 0; r < out; r += 32)
                for (size_t j = 0; j < 16; ++j)
                    c[blocks * out * head + (l * blocks + b) * (out / 2) + r / 2 + j] = static_cast<uint8_t>(code(r + j, 32 * b + l) | (code(r + 16 + j, 32 * b + l) << 4));
    return c;
}

/// A matrix by rows through the product of one row, and by columns through the products that read it so, one row
/// and several: `zeros` of 16 codes are zero, as after a squared ReLU, some steps wholly, and one row has none.
void by_columns(const Set& set, QuantFormat f, int n_out, int cols, int n, int zeros, unsigned seed) {
    if (f != QuantFormat::MXFP4 && set.columns != nullptr && set.form_columns == nullptr) return;   // this set has no kernel for the type
    const std::vector<uint8_t> w = random_rows(f, n_out, cols, seed);
    const std::vector<uint8_t> columns = to_columns(w, n_out, cols, f == QuantFormat::MXFP4 ? 1 : 2);
    const int blocks = (cols + 127) / 128;
    const int64_t stride = static_cast<int64_t>(n) * 144;
    std::vector<uint8_t> rounded(static_cast<size_t>(blocks) * static_cast<size_t>(stride));
    std::mt19937 rng(seed + 1);
    std::uniform_real_distribution<float> u(0.001f, 0.9f);
    for (size_t b = 0; b < rounded.size(); b += 144) {
        const bool full = b / 144 % static_cast<size_t>(n) == 0;   // the first row
        for (int s = 0; s < 4; ++s) {
            const float d = rng() % 16 == 0 ? 0.0f : rng() % 5 == 0 ? -u(rng) : u(rng);
            std::memcpy(&rounded[b + 4 * static_cast<size_t>(s)], &d, 4);
            const bool empty = !full && rng() % 3 == 0;
            for (int i = 0; i < 32; ++i)
                rounded[b + 16 + 32 * static_cast<size_t>(s) + static_cast<size_t>(i)] =
                    empty || (!full && static_cast<int>(rng() % 16) < zeros) ? 0 : static_cast<uint8_t>(static_cast<int>(rng() % 255) - 127);
        }
    }
    std::vector<const uint8_t*> rows;
    std::vector<std::vector<float>> out(static_cast<size_t>(n), std::vector<float>(static_cast<size_t>(n_out) + 1, 7.0f));
    std::vector<float*> outs;
    for (int r = 0; r < n; ++r) rows.push_back(rounded.data() + static_cast<size_t>(r) * 144), outs.push_back(out[static_cast<size_t>(r)].data());
    bool vectors = true;
    if (f == QuantFormat::MXFP4 && set.columns != nullptr) set.columns(columns.data(), n_out, cols, rows.data(), stride, n, outs.data());
    else if (set.form_columns != nullptr) set.form_columns(*host::scaled_form(f), columns.data(), n_out, cols, rows.data(), stride, n, outs.data());
    else vectors = host::products_columns(f, columns.data(), n_out, cols, rows.data(), stride, n, outs.data()), failures += vectors != host::covers(f);

    size_t differ = 0;
    std::vector<int8_t> codes(static_cast<size_t>(blocks) * 128);
    std::vector<uint8_t> scales(static_cast<size_t>(blocks) * 16);
    std::vector<float> by_rows(static_cast<size_t>(n_out)), one(static_cast<size_t>(n_out));
    for (int r = 0; r < n; ++r) {
        for (int k = 0; k < blocks; ++k) {
            const uint8_t* b = rows[static_cast<size_t>(r)] + k * stride;
            std::memcpy(scales.data() + 16 * k, b, 16), std::memcpy(codes.data() + 128 * k, b + 16, 128);
        }
        host::product_scaled(f, w.data(), n_out, cols, codes.data(), reinterpret_cast<const float*>(scales.data()), by_rows.data());
        failures += !host::product_columns(f, columns.data(), n_out, cols, codes.data(), reinterpret_cast<const float*>(scales.data()), one.data());
        differ += std::memcmp(by_rows.data(), one.data(), by_rows.size() * 4) != 0;
        for (int i = 0; vectors && i < n_out; ++i) differ += std::memcmp(&by_rows[static_cast<size_t>(i)], &out[static_cast<size_t>(r)][static_cast<size_t>(i)], 4) != 0;
        differ += out[static_cast<size_t>(r)][static_cast<size_t>(n_out)] != 7.0f;
    }
    failures += differ != 0;
    compared += static_cast<size_t>(n) * static_cast<size_t>(n_out) * (vectors ? 2 : 1);
    if (differ != 0) std::printf("  FAIL %s %s by columns %d x %d, %d rows, %d of 16 zero: %zu differ\n", set.name, type_name(f), n_out, cols, n, zeros, differ);
}

}  // namespace

int main() {
    std::vector<Set> sets{{"picked", host::products_iq4_xs, host::products_q4_k}};
    if (basalt::kernels::cpu::cpu_avx2_ok()) sets.push_back({"avx2", host::products_iq4_xs_avx2, host::products_q4_k_avx2, host::products_scaled_avx2, nullptr, host::products_columns_avx2, host::products_low_bit_avx2});
    else std::printf("no AVX2: only the product of one row was run\n");
    if (basalt::kernels::cpu::cpu_avx512_ok()) sets.push_back({"avx512", host::products_iq4_xs_avx512, host::products_q4_k_avx512, host::products_scaled_avx512, host::products_mxfp4_columns_avx512, nullptr, host::products_low_bit_avx512});
    else std::printf("no AVX-512: its products were not run\n");
    // the entry by type takes what covers() names, and nothing else
    if (host::covers(QuantFormat::IQ4_XS) && host::covers(QuantFormat::Q4_K))
        sets.push_back({"by type",
            [](const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out) {
                failures += !host::products(QuantFormat::IQ4_XS, w, w_rows, cols, rows, stride, n, out);
            },
            [](const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out) {
                failures += !host::products(QuantFormat::Q4_K, w, w_rows, cols, rows, stride, n, out);
            }});
    for (const Set& set : sets) {
        all(set);
        unsigned seed = 900;
        for (const int zeros : {0, 8, 13, 15})   // NemoChonk's down matrix, then other sizes
            for (const int n : {1, 2, 5, 33}) {
                for (const QuantFormat f : {QuantFormat::MXFP4, QuantFormat::Q4_0})
                    by_columns(set, f, 768, 4096, n, zeros, seed += 3), by_columns(set, f, 32, 256, n, zeros, seed += 3), by_columns(set, f, 96, 1280, n, zeros, seed += 3);
                by_columns(set, QuantFormat::Q4_0, 2688, 1856, n, zeros, seed += 3);   // Nemotron Cascade 3's: the last 128 values of a row are half used
            }
    }
    failures += host::covers(QuantFormat::Q8_0) || host::products(QuantFormat::Q8_0, nullptr, 0, 0, nullptr, 0, 0, nullptr);
    std::printf("%zu products compared\n%s\n", compared, failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
