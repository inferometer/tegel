// src/oldgpu/prompt_host.cpp - see prompt_host.hpp. The sums take the 32-value steps in ascending order, and the card's
// kernels fuse the last product of a step with the sum (mmq_vec_dot.cuh).
#include "oldgpu/prompt_host.hpp"

#include "basalt/core/prompt_weights.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "oldgpu/prompt_host_isa.hpp"

#include <cmath>
#include <cstring>
#include <vector>

namespace basalt::oldgpu::prompt_host {

void product_iq4_xs(const uint8_t* w, int64_t w_rows, int64_t cols, const int8_t* codes, const float* scales, float* out) {
    static constexpr int8_t kValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    constexpr int64_t kBlock = 136;   // 256 values: scale, 8 six-bit scales (2 + 4 bytes), 128 bytes of codes
    for (int64_t r = 0; r < w_rows; ++r) {
        float sum = 0.0f;
        for (int64_t b = 0; b < cols / 256; ++b) {
            const uint8_t* p = w + (r * (cols / 256) + b) * kBlock;
            uint16_t half, high;
            std::memcpy(&half, p, 2);
            std::memcpy(&high, p + 2, 2);
            const float d = kernels::f32_from_f16(half);
            for (int s = 0; s < 8; ++s) {   // 32 values: the low halves of 16 bytes, then their high halves
                const uint8_t* q = p + 8 + 16 * s;
                const int8_t* c = codes + b * 256 + s * 32;
                int dot = 0;
                for (int i = 0; i < 16; ++i) dot += kValues[q[i] & 15] * c[i] + kValues[q[i] >> 4] * c[16 + i];
                const int ls = ((p[4 + s / 2] >> (4 * (s % 2))) & 15) | (((high >> (2 * s)) & 3) << 4);
                sum = std::fmaf(static_cast<float>(dot) * (d * static_cast<float>(ls - 32)), scales[b * 8 + s], sum);
            }
        }
        out[r] = sum;
    }
}

void product_q4_k(const uint8_t* w, int64_t w_rows, int64_t cols, const int8_t* codes, const uint16_t* scale_sums, float* out) {
    constexpr int64_t kBlock = 144;   // 256 values: scale, minimum, 8 six-bit scales and minima (12 bytes), 128 bytes of codes
    // a step's scale and minimum are products of halves, rounded to a half as the card's tile keeps them
    const auto half_product = [](float a, int b) { return kernels::f32_from_f16(kernels::f16_from_f32(a * static_cast<float>(b))); };
    for (int64_t r = 0; r < w_rows; ++r) {
        float sum = 0.0f;
        for (int64_t b = 0; b < cols / 256; ++b) {
            const uint8_t* p = w + (r * (cols / 256) + b) * kBlock;
            uint16_t half[2];
            std::memcpy(half, p, 4);
            const float d = kernels::f32_from_f16(half[0]), least = -kernels::f32_from_f16(half[1]);
            const uint8_t* k = p + 4;
            for (int s = 0; s < 8; ++s) {   // 32 values: a half of each of 32 bytes
                const int scale = s < 4 ? k[s] & 63 : (k[s + 4] & 15) | ((k[s - 4] >> 6) << 4);
                const int minimum = s < 4 ? k[s + 4] & 63 : (k[s + 4] >> 4) | ((k[s] >> 6) << 4);
                const uint8_t* q = p + 16 + 32 * (s / 2);
                const int8_t* c = codes + b * 256 + s * 32;
                int dot = 0;
                for (int i = 0; i < 32; ++i) dot += ((q[i] >> (4 * (s % 2))) & 15) * c[i];
                const uint16_t* x = scale_sums + 2 * (b * 8 + s);
                sum = std::fmaf(half_product(d, scale) * kernels::f32_from_f16(x[0]), static_cast<float>(dot), sum);
                sum = std::fmaf(half_product(least, minimum), kernels::f32_from_f16(x[1]), sum);
            }
        }
        out[r] = sum;
    }
}

namespace {

/// Row by row through the product of one row.
template <typename Scale, typename Product>
void each_row(Product product, const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out) {
    std::vector<int8_t> codes(static_cast<size_t>(cols));
    std::vector<Scale> scales(static_cast<size_t>(cols / 128) * (16 / sizeof(Scale)));
    for (int i = 0; i < n; ++i) {
        for (int64_t k = 0; k < cols / 128; ++k) {
            std::memcpy(scales.data() + k * static_cast<int64_t>(16 / sizeof(Scale)), rows[i] + k * stride, 16);
            std::memcpy(codes.data() + k * 128, rows[i] + k * stride + 16, 128);
        }
        product(w, w_rows, cols, codes.data(), scales.data(), out[i]);
    }
}

}  // namespace

const int32_t* raised_starts(int raise, int of, int64_t cols, const uint8_t* const* rows, int64_t stride, int n) {
    thread_local std::vector<int32_t> starts;
    const int64_t sums = cols / of;
    starts.resize(static_cast<size_t>(n * sums));
    for (int i = 0; i < n; ++i)
        for (int64_t j = 0; j < sums; ++j) {
            const int8_t* c = reinterpret_cast<const int8_t*>(rows[i] + (j * of / 128) * stride + 16 + j * of % 128);
            int sum = 0;
            for (int k = 0; k < of; ++k) sum += c[k];
            starts[static_cast<size_t>(i * sums + j)] = -raise * sum;
        }
    return starts.data();
}

void* lanes_room(int64_t lanes) {
    struct alignas(64) Line {
        int32_t lanes[16];
    };
    thread_local std::vector<Line> room;
    if (room.size() < static_cast<size_t>((lanes + 15) / 16)) room.resize(static_cast<size_t>((lanes + 15) / 16));
    return room.data();
}

void products_iq4_xs(const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out) {
    if (kernels::cpu::cpu_avx512_ok()) return products_iq4_xs_avx512(w, w_rows, cols, rows, stride, n, out);
    if (kernels::cpu::cpu_avx2_ok()) return products_iq4_xs_avx2(w, w_rows, cols, rows, stride, n, out);
    each_row<float>(product_iq4_xs, w, w_rows, cols, rows, stride, n, out);
}

void products_q4_k(const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out) {
    if (kernels::cpu::cpu_avx512_ok()) return products_q4_k_avx512(w, w_rows, cols, rows, stride, n, out);
    if (kernels::cpu::cpu_avx2_ok()) return products_q4_k_avx2(w, w_rows, cols, rows, stride, n, out);
    each_row<uint16_t>(product_q4_k, w, w_rows, cols, rows, stride, n, out);
}

bool products(backend::QuantFormat f, const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n,
              float* const* out) {
    if (!covers(f)) return false;
    if (f == backend::QuantFormat::IQ4_XS) products_iq4_xs(w, w_rows, cols, rows, stride, n, out);
    else if (f == backend::QuantFormat::Q4_K) products_q4_k(w, w_rows, cols, rows, stride, n, out);
    else if (low_bit_form(f) != nullptr && kernels::cpu::cpu_avx512_ok()) products_low_bit_avx512(f, w, w_rows, cols, rows, stride, n, out);
    else if (low_bit_form(f) != nullptr) products_low_bit_avx2(f, w, w_rows, cols, rows, stride, n, out);
    else if (kernels::cpu::cpu_avx512_ok()) products_scaled_avx512(*scaled_form(f), w, w_rows, cols, rows, stride, n, out);
    else products_scaled_avx2(*scaled_form(f), w, w_rows, cols, rows, stride, n, out);
    return true;
}

bool products_columns(backend::QuantFormat f, const uint8_t* w, int64_t n_out, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out) {
    if ((f != backend::QuantFormat::MXFP4 && f != backend::QuantFormat::Q4_0) || !covers(f)) return false;
    if (f == backend::QuantFormat::MXFP4 && kernels::cpu::cpu_avx512_ok()) products_mxfp4_columns_avx512(w, n_out, cols, rows, stride, n, out);
    else products_columns_avx2(*scaled_form(f), w, n_out, cols, rows, stride, n, out);
    return true;
}
bool covers(backend::QuantFormat f) {
    // --prompt-weights bytes: the card rounds these two types' weights and this code does not, so the card keeps them all
    if (core::prompt_weights::bytes().load(std::memory_order_relaxed) && (f == backend::QuantFormat::IQ2_XS || f == backend::QuantFormat::IQ2_S)) return false;
    return kernels::cpu::cpu_avx2_ok() && (f == backend::QuantFormat::IQ4_XS || f == backend::QuantFormat::Q4_K || scaled_form(f) != nullptr || low_bit_form(f) != nullptr);
}

}  // namespace basalt::oldgpu::prompt_host
