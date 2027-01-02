// src/oldgpu/token_rows.hpp - the rows of a token table that a pack stores in a quantized type, decoded on the host: a
// table is read a few rows a token, so it stays in the mapped file and no card holds it. Every type of
// backend/common/lowbit_decode.hpp whose blocks divide the row; the common ones through the block decoders of
// basalt/artifact/dequant.hpp, NVFP4 and MXFP8 blocks (what pack_form.hpp's to_blocks makes of a newer card's form) a block at a
// time here. The values are those llama.cpp's dequantization gives (the same formulas), in FP32.
// The runtimes read their tables through it (tests/oldgpu/token_rows_test.cpp: every type against lowbit::decode_elem).
// A table in a newer card's form (planes, FP8 or int8 rows with a scale) goes through pack_form.hpp's to_blocks a row at
// a time first.
#pragma once

#include "backend/common/lowbit_decode.hpp"
#include "backend/common/lowbit_geometry.hpp"
#include "basalt/artifact/dequant.hpp"
#include "basalt/backend/types.hpp"

#include <cstdint>
#include <string>

namespace basalt::oldgpu {

/// What the codes of the two newer block types stand for, worked out once: lowbit's e2m1_to_f32 and e4m3_to_f32.
struct CodeValues {
    float four[16], eight[256];
    CodeValues() {
        for (uint32_t c = 0; c < 16; ++c) four[c] = backend::lowbit::e2m1_to_f32(c);
        for (uint32_t c = 0; c < 256; ++c) eight[c] = backend::lowbit::e4m3_to_f32(static_cast<uint8_t>(c));
    }
};
inline const CodeValues& code_values() {
    static const CodeValues values;
    return values;
}

/// A table [rows][width] of `type` (a backend::QuantFormat) at `at` in host memory.
struct TokenRows {
    int type = -1;
    const uint8_t* at = nullptr;
    int64_t rows = 0;
    int width = 0;

    /// The bytes of one row; 0 for a type or a width this does not read.
    uint64_t row_bytes() const {
        if (type < 0 || type > 65535) return 0;
        const auto f = backend::quant_format_from_type(static_cast<uint16_t>(type));
        const int elems = backend::lowbit::block_elems(f), bytes = backend::lowbit::block_bytes(f);
        if (f == backend::QuantFormat::F32) return static_cast<uint64_t>(width) * 4;
        if (f == backend::QuantFormat::F16 || f == backend::QuantFormat::BF16) return static_cast<uint64_t>(width) * 2;
        return elems > 0 && width % elems == 0 ? static_cast<uint64_t>(width / elems) * static_cast<uint64_t>(bytes) : 0;
    }
    /// Whether the table of `bytes` bytes is one this reads; else `err` says why.
    bool known(uint64_t bytes, std::string& err) const {
        const uint64_t row = row_bytes();
        if (row == 0) return err = "a token table of ggml type " + std::to_string(type) + " with rows of " + std::to_string(width) + " values is not supported", false;
        if (bytes != row * static_cast<uint64_t>(rows)) return err = "the token table has " + std::to_string(bytes) + " bytes, its type and shape take " + std::to_string(row * static_cast<uint64_t>(rows)), false;
        return true;
    }
    /// Row `token` times `scale` into out[0..width).
    void row(int64_t token, float scale, float* out) const {
        using backend::QuantFormat;
        const auto f = backend::quant_format_from_type(static_cast<uint16_t>(type));
        const uint8_t* from = at + static_cast<uint64_t>(token) * row_bytes();
        const int elems = backend::lowbit::block_elems(f), bytes = backend::lowbit::block_bytes(f);
        switch (f) {
            case QuantFormat::F32: dequantize_f32(from, out, width); break;
            case QuantFormat::F16: dequantize_f16(from, out, width); break;
            case QuantFormat::BF16: dequantize_bf16(from, out, width); break;
            case QuantFormat::Q8_0:
                for (int i = 0; i < width; i += elems, from += bytes) dequantize_q8_0(from, out + i);
                break;
            case QuantFormat::Q4_K:
                for (int i = 0; i < width; i += elems, from += bytes) dequantize_q4_K(from, out + i);
                break;
            case QuantFormat::Q5_K:
                for (int i = 0; i < width; i += elems, from += bytes) dequantize_q5_K(from, out + i);
                break;
            case QuantFormat::Q6_K:
                for (int i = 0; i < width; i += elems, from += bytes) dequantize_q6_K(from, out + i);
                break;
            case QuantFormat::Q3_K:
                for (int i = 0; i < width; i += elems, from += bytes) dequantize_q3_K(from, out + i);
                break;
            case QuantFormat::IQ4_NL:   // an n-gram table's rows: several a token
                for (int i = 0; i < width; i += elems, from += bytes) dequantize_iq4_nl(from, out + i);
                break;
            case QuantFormat::NVFP4: {   // 64 values: four scales, then sixteen 4-bit codes each, the low halves of 8 bytes first
                const CodeValues& of = code_values();
                for (int i = 0; i < width; i += elems, from += bytes)
                    for (int g = 0; g < 4; ++g) {
                        const float by = backend::lowbit::ue4m3_to_f32(from[g]);
                        const uint8_t* codes = from + 4 + 8 * g;
                        float* to = out + i + 16 * g;
                        for (int j = 0; j < 8; ++j) to[j] = of.four[codes[j] & 15] * by, to[8 + j] = of.four[codes[j] >> 4] * by;
                    }
                break;
            }
            case QuantFormat::MXFP8: {   // 128 values: four scales, then 32 bytes each
                const CodeValues& of = code_values();
                for (int i = 0; i < width; i += elems, from += bytes)
                    for (int g = 0; g < 4; ++g) {
                        const float by = backend::lowbit::ue8m0_to_f32(from[g]);
                        for (int j = 0; j < 32; ++j) out[i + 32 * g + j] = of.eight[from[4 + 32 * g + j]] * by;
                    }
                break;
            }
            default:
                for (int i = 0; i < width; ++i) out[i] = backend::lowbit::decode_elem(f, from + static_cast<size_t>(i / elems) * static_cast<size_t>(bytes), i % elems);
        }
        if (scale != 1.0f)
            for (int i = 0; i < width; ++i) out[i] *= scale;
    }
};

}  // namespace basalt::oldgpu
