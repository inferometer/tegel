// src/oldgpu/token_rows.hpp - the rows of a token table that a pack stores in a quantized type, decoded on the host: a
// table is read a few rows a token, so it stays in the mapped file and no card holds it. Every type of
// backend/common/lowbit_decode.hpp whose blocks divide the row; the common ones through the block decoders of
// basalt/artifact/dequant.hpp. The values are those llama.cpp's dequantization gives (the same formulas), in FP32.
// Gemma 4, Inkling, Nemotron and Qwen 3.5 read their tables through it (tests/oldgpu/token_rows_test.cpp: every type
// against lowbit::decode_elem). Muse's table is not a table of ggml blocks in its newer packs (planes, FP8 or int8 rows
// with a scale: pack_form.hpp's to_blocks) and keeps its own reader, museglimmer/oldgpu/stage.cpp embedding_rows.
#pragma once

#include "backend/common/lowbit_decode.hpp"
#include "backend/common/lowbit_geometry.hpp"
#include "basalt/artifact/dequant.hpp"
#include "basalt/backend/types.hpp"

#include <cstdint>
#include <string>

namespace basalt::oldgpu {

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
            default:
                for (int i = 0; i < width; ++i) out[i] = backend::lowbit::decode_elem(f, from + static_cast<size_t>(i / elems) * static_cast<size_t>(bytes), i % elems);
        }
        if (scale != 1.0f)
            for (int i = 0; i < width; ++i) out[i] *= scale;
    }
};

}  // namespace basalt::oldgpu
