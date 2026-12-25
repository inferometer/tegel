// tests/oldgpu/random_blocks.hpp - random packed rows of a quantized type: any code bytes, scales a trained matrix could have.
#pragma once

#include "backend/common/lowbit_geometry.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace oldgpu_test {

using basalt::backend::QuantFormat;
namespace lowbit = basalt::backend::lowbit;

inline int64_t row_bytes(QuantFormat f, int64_t cols) { return cols / lowbit::block_elems(f) * lowbit::block_bytes(f); }

/// The types' names for the tests that link no backend.
inline const char* type_name(QuantFormat f) {
    switch (f) {
        case QuantFormat::IQ2_XXS: return "IQ2_XXS";
        case QuantFormat::IQ2_XS: return "IQ2_XS";
        case QuantFormat::IQ2_S: return "IQ2_S";
        case QuantFormat::IQ3_XXS: return "IQ3_XXS";
        case QuantFormat::IQ3_S: return "IQ3_S";
        case QuantFormat::IQ4_XS: return "IQ4_XS";
        case QuantFormat::IQ4_NL: return "IQ4_NL";
        case QuantFormat::Q2_0: return "Q2_0";
        case QuantFormat::Q4_0: return "Q4_0";
        case QuantFormat::Q4_K: return "Q4_K";
        case QuantFormat::MXFP4: return "MXFP4";
        default: return "another type";
    }
}

inline std::vector<uint8_t> random_rows(QuantFormat f, int64_t rows, int64_t cols, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> w(static_cast<size_t>(rows * row_bytes(f, cols) + 3) / 4 * 4);
    for (size_t i = 0; i < w.size(); i += 4) {
        const uint32_t v = static_cast<uint32_t>(rng());
        std::memcpy(w.data() + i, &v, 4);
    }
    std::uniform_real_distribution<float> u(1.0f, 4.0f);
    const size_t bytes = static_cast<size_t>(lowbit::block_bytes(f));
    for (size_t b = 0; b + bytes <= w.size(); b += bytes) {
        const float s = rng() % 8 == 0 ? -u(rng) : u(rng);
        const auto put = [&](size_t at, float v) {
            const uint16_t h = basalt::kernels::f16_from_f32(v);
            std::memcpy(w.data() + b + at, &h, 2);
        };
        switch (f) {
            case QuantFormat::Q2_K: put(80, 0.0003f * s), put(82, 0.00045f * u(rng)); break;
            case QuantFormat::Q3_K: put(108, 0.0001f * s); break;
            case QuantFormat::Q4_K: put(0, 0.0002f * s), put(2, 0.0015f * u(rng)); break;
            case QuantFormat::Q5_K: put(0, 0.0001f * s), put(2, 0.00155f * u(rng)); break;
            case QuantFormat::Q6_K: put(208, 0.00002f * s); break;
            case QuantFormat::Q4_1: put(0, 0.004f * s), put(2, -0.03f * u(rng)); break;
            case QuantFormat::Q5_1: put(0, 0.002f * s), put(2, -0.031f * u(rng)); break;
            case QuantFormat::IQ1_M: {   // the scale's nibbles lie at the top of the last four words
                const uint32_t h = basalt::kernels::f16_from_f32(0.002f * s);
                for (int i = 0; i < 4; ++i) w[b + 49 + 2 * static_cast<size_t>(i)] = static_cast<uint8_t>((w[b + 49 + 2 * static_cast<size_t>(i)] & 0x0F) | (((h >> (4 * i)) & 15u) << 4));
                break;
            }
            case QuantFormat::NVFP4:
            case QuantFormat::MXFP4:
            case QuantFormat::MXFP8: {   // scales by a byte each, codes that are numbers
                const size_t scales = f == QuantFormat::MXFP4 ? 1 : 4;
                for (size_t i = 0; i < scales; ++i) w[b + i] = static_cast<uint8_t>(f == QuantFormat::NVFP4 ? 1 + rng() % 126 : 112 + rng() % 10);
                if (f == QuantFormat::MXFP8)
                    for (size_t i = scales; i < bytes; ++i) w[b + i] = (w[b + i] & 127) == 127 ? 0 : w[b + i];
                break;
            }
            default: put(0, 0.002f * s); break;
        }
    }
    return w;
}

}  // namespace oldgpu_test
