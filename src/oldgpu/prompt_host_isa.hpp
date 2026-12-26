// src/oldgpu/prompt_host_isa.hpp - prompt_host's products as one instruction set computes them; prompt_host.cpp picks.
#pragma once

#include "basalt/backend/types.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <cstdint>
#include <cstring>

namespace basalt::oldgpu::prompt_host {

/// For every `of` of the `cols` values of each row of the feed, row by row: -`raise` times the sum of their codes, what the dots
/// of weights kept `raise` higher start at. The calling thread's, until its next call.
const int32_t* raised_starts(int raise, int of, int64_t cols, const uint8_t* const* rows, int64_t stride, int n);
/// Room for `lanes` 4-byte lanes at a cache line. The calling thread's, until its next call.
void* lanes_room(int64_t lanes);

/// A type whose 32 values share one scale, as its packed rows hold them: `bytes` a step, the 16 bytes of half-byte codes
/// `head` bytes in, the codes' values, and whether the scale is an exponent byte (MXFP4) or a half.
struct ScaledForm {
    int bytes, head;
    int8_t values[16];
    bool exponent;
    /// The scale the card's tiles keep for the step at `p`.
    float scale(const uint8_t* p) const {
        if (!exponent) {
            uint16_t h;
            std::memcpy(&h, p, 2);
            return kernels::f32_from_f16(h);
        }
        const uint32_t bits = *p < 2 ? 0x00200000u << *p : static_cast<uint32_t>(*p - 1) << 23;   // E8M0, half the value: kernels/mxfp4_scale.hpp
        float f;
        std::memcpy(&f, &bits, 4);
        return f;
    }
};
/// The form of `f`, or null: a type that is not one of these.
const ScaledForm* scaled_form(backend::QuantFormat f);

/// A type of two or three bits whose values are entries of a grid with signs, or two-bit codes (Q2_0): a block's bytes and
/// values, and whether every 16 of them have a scale of their own instead of every 32.
struct LowBitForm {
    int bytes, values;
    bool halves;
};
/// The form of `f`, or null: a type that is not one of these.
const LowBitForm* low_bit_form(backend::QuantFormat f);
/// The grid of a type that has one, for look-ups in registers, at cache lines: planes[k * entries + e] is byte k of entry e, 128
/// higher, and signs[v] the eight signs of seven bits v.
struct LowBitGrid {
    const uint8_t* planes;
    const uint8_t* signs;
};
LowBitGrid low_bit_grid(backend::QuantFormat f);
void products_low_bit_avx512(backend::QuantFormat f, const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out);
void products_low_bit_avx2(backend::QuantFormat f, const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out);

void products_scaled_avx2(const ScaledForm& form, const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out);
/// A form with an order by columns: MXFP4 or Q4_0.
void products_columns_avx2(const ScaledForm& form, const uint8_t* w, int64_t n_out, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out);

void products_scaled_avx512(const ScaledForm& form, const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out);
void products_mxfp4_columns_avx512(const uint8_t* w, int64_t n_out, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out);

void products_iq4_xs_avx2(const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out);
void products_q4_k_avx2(const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out);
void products_iq4_xs_avx512(const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out);
void products_q4_k_avx512(const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out);

}  // namespace basalt::oldgpu::prompt_host
