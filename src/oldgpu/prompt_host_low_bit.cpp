// src/oldgpu/prompt_host_low_bit.cpp - prompt_host's products for the types of two and three bits: IQ2_XXS, IQ2_XS, IQ2_S,
// IQ3_XXS, IQ3_S and Q2_0. The card unpacks their weights to bytes and keeps a scale as a float (mmq_load_tiles.cuh); with
// a scale for 32 values a step's integer dot times that scale is fused with the row's scale into the sum, with one for 16
// the two halves' scaled dots are added first (mmq_vec_dot.cuh, layouts Q8_0 and Q3_K).
#include "oldgpu/prompt_host.hpp"

#include "basalt/ggml/ggml.h"
#include "basalt/kernels/f16_bits.hpp"
#include "oldgpu/prompt_host_isa.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <cmath>
#include <cstring>

namespace basalt::oldgpu::prompt_host {

using backend::QuantFormat;

const LowBitForm* low_bit_form(QuantFormat f) {
    static constexpr LowBitForm kIq2Xxs{66, 256, false}, kIq2Xs{74, 256, true}, kIq2S{82, 256, true}, kIq3Xxs{98, 256, false}, kIq3S{110, 256, false}, kQ2_0{18, 64, false};
    switch (f) {
        case QuantFormat::IQ2_XXS: return &kIq2Xxs;
        case QuantFormat::IQ2_XS: return &kIq2Xs;
        case QuantFormat::IQ2_S: return &kIq2S;
        case QuantFormat::IQ3_XXS: return &kIq3Xxs;
        case QuantFormat::IQ3_S: return &kIq3S;
        case QuantFormat::Q2_0: return &kQ2_0;
        default: return nullptr;
    }
}

namespace {

template <size_t Bytes, size_t Entries>
struct Planes {
    alignas(64) uint8_t at[Bytes][Entries];
    template <typename T>
    explicit Planes(const T (&grid)[Entries]) {
        static_assert(sizeof(T) == Bytes);
        for (size_t k = 0; k < Bytes; ++k)
            for (size_t e = 0; e < Entries; ++e) at[k][e] = static_cast<uint8_t>(((grid[e] >> (8 * k)) & 255) + 128);
    }
};

/// Step `s` of the block at `p`: its 32 values and the scales of its halves.
void low_bit_step(QuantFormat f, const uint8_t* p, int s, int (&value)[32], float (&scale)[2]) {
    uint16_t half;
    std::memcpy(&half, p, 2);
    const float d = kernels::f32_from_f16(half);
    const uint8_t* q = p + 2;
    // `n` values of a grid's entry from value `at` on, with the signs of `signs`' bits
    const auto put = [&](int at, auto entry, int n, unsigned signs) {
        for (int i = 0; i < n; ++i) {
            const int v = static_cast<int>((entry >> (8 * i)) & 255);
            value[at + i] = ((signs >> i) & 1) != 0 ? -v : v;
        }
    };
    const auto odd = [&](int k) { return static_cast<float>(2 * k + 1) * d; };   // (k + 1/2) of the scale, twice
    uint32_t word = 0;
    switch (f) {
        case QuantFormat::IQ2_XXS:   // four entries, then four times seven signs and four bits of scale
            std::memcpy(&word, q + 8 * s + 4, 4);
            for (int l = 0; l < 4; ++l) put(8 * l, iq2xxs_grid[q[8 * s + l]], 8, ksigns_iq2xs[(word >> (7 * l)) & 127]);
            scale[0] = scale[1] = odd(static_cast<int>(word >> 28)) / 8.0f;
            break;
        case QuantFormat::IQ2_XS:   // nine bits of entry and seven signs; a scale for 16 values
            for (int l = 0; l < 4; ++l) {
                uint16_t v;
                std::memcpy(&v, q + 8 * s + 2 * l, 2);
                put(8 * l, iq2xs_grid[v & 511], 8, ksigns_iq2xs[v >> 9]);
            }
            scale[0] = odd(p[66 + s] & 15) / 8.0f, scale[1] = odd(p[66 + s] >> 4) / 8.0f;
            break;
        case QuantFormat::IQ2_S:   // entries' low bytes, signs, entries' high bits; a scale for 16 values
            for (int l = 0; l < 4; ++l) put(8 * l, iq2s_grid[q[4 * s + l] | (((p[66 + s] >> (2 * l)) & 3) << 8)], 8, q[32 + 4 * s + l]);
            scale[0] = odd(p[74 + s] & 15) / 8.0f, scale[1] = odd(p[74 + s] >> 4) / 8.0f;
            break;
        case QuantFormat::IQ3_XXS:   // entries of four values, then as IQ2_XXS
            std::memcpy(&word, q + 64 + 4 * s, 4);
            for (int l = 0; l < 8; ++l) put(4 * l, iq3xxs_grid[q[8 * s + l]], 4, ksigns_iq2xs[(word >> (7 * (l / 2))) & 127] >> (4 * (l % 2)));
            scale[0] = scale[1] = odd(static_cast<int>(word >> 28)) / 4.0f;
            break;
        case QuantFormat::IQ3_S:   // entries' low bytes, their high bits, signs, scales
            for (int l = 0; l < 8; ++l) put(4 * l, iq3s_grid[q[8 * s + l] | (((p[66 + s] >> l) & 1) << 8)], 4, static_cast<unsigned>(p[74 + 4 * s + l / 2] >> (4 * (l % 2))));
            scale[0] = scale[1] = odd((p[106 + s / 2] >> (4 * (s % 2))) & 15);
            break;
        default:   // Q2_0: codes less one
            for (int i = 0; i < 32; ++i) value[i] = ((q[8 * s + i / 4] >> (2 * (i % 4))) & 3) - 1;
            scale[0] = scale[1] = d;
            break;
    }
}

}  // namespace

LowBitGrid low_bit_grid(QuantFormat f) {
    static const struct Signs {
        alignas(64) uint8_t at[128];
        Signs() { std::memcpy(at, ksigns_iq2xs, sizeof at); }
    } signs;
    const auto of = [&](const auto& planes) { return LowBitGrid{&planes.at[0][0], signs.at}; };
    switch (f) {
        case QuantFormat::IQ2_XXS: { static const Planes<8, 256> p(iq2xxs_grid); return of(p); }
        case QuantFormat::IQ2_XS: { static const Planes<8, 512> p(iq2xs_grid); return of(p); }
        case QuantFormat::IQ2_S: { static const Planes<8, 1024> p(iq2s_grid); return of(p); }
        case QuantFormat::IQ3_XXS: { static const Planes<4, 256> p(iq3xxs_grid); return of(p); }
        case QuantFormat::IQ3_S: { static const Planes<4, 512> p(iq3s_grid); return of(p); }
        default: return {nullptr, nullptr};
    }
}

bool product_low_bit(QuantFormat f, const uint8_t* w, int64_t w_rows, int64_t cols, const int8_t* codes, const float* scales, float* out) {
    const LowBitForm* form = low_bit_form(f);
    if (form == nullptr) return false;
    const int64_t blocks = cols / form->values;
    const int steps = form->values / 32;
    for (int64_t r = 0; r < w_rows; ++r) {
        float sum = 0.0f;
        for (int64_t j = 0; j < blocks * steps; ++j) {
            int value[32], dot[2] = {0, 0};
            float scale[2];
            low_bit_step(f, w + (r * blocks + j / steps) * form->bytes, static_cast<int>(j % steps), value, scale);
            for (int i = 0; i < 32; ++i) dot[i / 16] += value[i] * codes[32 * j + i];
            if (form->halves) {
                const float both = std::fmaf(static_cast<float>(dot[0]), scale[0], static_cast<float>(dot[1]) * scale[1]);
                sum = std::fmaf(scales[j], both, sum);
            } else {
                sum = std::fmaf(static_cast<float>(dot[0] + dot[1]) * scale[0], scales[j], sum);
            }
        }
        out[r] = sum;
    }
    return true;
}

}  // namespace basalt::oldgpu::prompt_host
