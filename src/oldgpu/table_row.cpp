// src/oldgpu/table_row.cpp - see table_row.hpp.
#include "oldgpu/table_row.hpp"

#include "backend/common/lowbit_decode.hpp"
#include "basalt/artifact/dequant.hpp"
#include "basalt/platform/compiler.hpp"

namespace basalt::oldgpu {
namespace {

using backend::QuantFormat;

using namespace backend::lowbit;

/// A block of `elems` elements.  The formats of the usual tables have loops that compile to vector code.
template <QuantFormat F>
BASALT_FORCEINLINE void decode_block(const uint8_t* blk, int elems, float* dst) {
    if constexpr (F == QuantFormat::Q8_0) {
        const float d = fp16_to_f32(ld16(blk));
        for (int i = 0; i < 32; ++i) dst[i] = static_cast<float>(static_cast<int8_t>(blk[2 + i])) * d;
    } else if constexpr (F == QuantFormat::IQ4_NL) {
        const float d = fp16_to_f32(ld16(blk));
        float level[16];
        for (int c = 0; c < 16; ++c) level[c] = d * iq4nl_value(static_cast<uint8_t>(c));
        for (int i = 0; i < 16; ++i) dst[i] = level[blk[2 + i] & 15], dst[16 + i] = level[blk[2 + i] >> 4];
    } else if constexpr (F == QuantFormat::Q4_K || F == QuantFormat::Q5_K) {
        constexpr bool kFive = F == QuantFormat::Q5_K;
        const float d = fp16_to_f32(ld16(blk)), mn = fp16_to_f32(ld16(blk + 2));
        for (int j = 0; j < 8; ++j) {   // 32 elements share a scale and a minimum
            int sc = 0, m = 0;
            q4k_scale_min(j, blk + 4, sc, m);
            const float scale = d * static_cast<float>(sc), minus = -(mn * static_cast<float>(m));
            const uint8_t* low = blk + (kFive ? 48 : 16) + 32 * (j / 2);
            const int shift = 4 * (j & 1);
            // decode_elem's fused product: 11 bits by 6 by 5 are exact in a float, so the sum alone rounds
            for (int i = 0; i < 32; ++i) {
                int q = (low[i] >> shift) & 15;
                if constexpr (kFive) q |= ((blk[16 + i] >> j) & 1) << 4;
                dst[32 * j + i] = scale * static_cast<float>(q) + minus;
            }
        }
    } else if constexpr (F == QuantFormat::Q6_K) {
        const float d = fp16_to_f32(ld16(blk + 208));
        for (int j = 0; j < 16; ++j) {   // 16 elements share a scale
            const int half = j / 8, sub = (j % 8) / 2, at = 16 * (j % 2);
            const uint8_t *low = blk + 64 * half + 32 * (sub & 1) + at, *high = blk + 128 + 32 * half + at;
            const float scale = d * static_cast<float>(static_cast<int8_t>(blk[192 + j]));
            for (int i = 0; i < 16; ++i) {
                const int q = ((low[i] >> (sub < 2 ? 0 : 4)) & 15) | (((high[i] >> (2 * sub)) & 3) << 4);
                dst[16 * j + i] = scale * static_cast<float>(q - 32);
            }
        }
    } else {
        for (int i = 0; i < elems; ++i) dst[i] = decode_elem(F, blk, i);
    }
}

template <QuantFormat F>
BASALT_FORCEINLINE void decode_as(const uint8_t* src, int64_t blocks, int elems, int bytes, float* dst) {
    for (int64_t b = 0; b < blocks; ++b) decode_block<F>(src + b * bytes, elems, dst + b * elems);
}

/// Built for AVX2 beside the plain code: a token's rows are decoded while the card has nothing to do.
BASALT_ALSO_AVX2
bool decode_blocks(QuantFormat fmt, const uint8_t* src, int64_t blocks, int elems, int bytes, float* dst) {
    switch (fmt) {
#define BASALT_ROW_FORMAT(F) case QuantFormat::F: decode_as<QuantFormat::F>(src, blocks, elems, bytes, dst); return true;
        BASALT_ROW_FORMAT(Q8_0)
        BASALT_ROW_FORMAT(Q4_K)
        BASALT_ROW_FORMAT(Q5_K)
        BASALT_ROW_FORMAT(Q6_K)
        BASALT_ROW_FORMAT(IQ4_NL)
        BASALT_ROW_FORMAT(IQ4_XS)
        BASALT_ROW_FORMAT(IQ2_XXS)
        BASALT_ROW_FORMAT(IQ2_XS)
        BASALT_ROW_FORMAT(IQ2_S)
        BASALT_ROW_FORMAT(IQ3_XXS)
        BASALT_ROW_FORMAT(IQ3_S)
        BASALT_ROW_FORMAT(Q2_0)
        BASALT_ROW_FORMAT(Q2_K)
        BASALT_ROW_FORMAT(Q3_K)
        BASALT_ROW_FORMAT(Q4_0)
        BASALT_ROW_FORMAT(Q4_1)
        BASALT_ROW_FORMAT(Q5_0)
        BASALT_ROW_FORMAT(Q5_1)
        BASALT_ROW_FORMAT(MXFP4)
#undef BASALT_ROW_FORMAT
        default: return false;
    }
}

}  // namespace

bool table_row(QuantFormat fmt, const uint8_t* src, int64_t cols, int64_t row_bytes, float* dst, std::string& err) {
    const auto disagree = [&] { err = std::string("row bytes disagree with ") + backend::quant_format_name(fmt) + " width"; return false; };
    switch (fmt) {
        case QuantFormat::F32:
            if (row_bytes != cols * 4) return disagree();
            basalt::dequantize_f32(src, dst, static_cast<int>(cols));
            return true;
        case QuantFormat::F16:
            if (row_bytes != cols * 2) return disagree();
            basalt::dequantize_f16(src, dst, static_cast<int>(cols));
            return true;
        case QuantFormat::BF16:
            if (row_bytes != cols * 2) return disagree();
            basalt::dequantize_bf16(src, dst, static_cast<int>(cols));
            return true;
        case QuantFormat::F8_E4M3:
            if (row_bytes != cols) return disagree();
            for (int64_t i = 0; i < cols; ++i) dst[i] = e4m3_to_f32(src[i]);
            return true;
        default: break;
    }
    int elems = 0, bytes = 0;
    if (!backend::lowbit::geometry(fmt, elems, bytes) || elems <= 0 || bytes <= 0) {
        err = std::string("unknown block geometry for row format ") + backend::quant_format_name(fmt);
        return false;
    }
    if (cols <= 0 || cols % elems != 0) {
        err = std::string("width is not whole blocks for ") + backend::quant_format_name(fmt);
        return false;
    }
    if (row_bytes != cols / elems * bytes) return disagree();
    if (decode_blocks(fmt, src, cols / elems, elems, bytes, dst)) return true;
    err = std::string("unsupported row format ") + backend::quant_format_name(fmt);
    return false;
}

int64_t table_row_bytes(QuantFormat fmt, int64_t cols) {
    if (cols <= 0) return 0;
    switch (fmt) {
        case QuantFormat::F32: return cols * 4;
        case QuantFormat::F16:
        case QuantFormat::BF16: return cols * 2;
        case QuantFormat::F8_E4M3: return cols;
        default: break;
    }
    int elems = 0, bytes = 0;
    if (!backend::lowbit::geometry(fmt, elems, bytes) || elems <= 0 || bytes <= 0 || cols % elems != 0) return 0;
    return decode_blocks(fmt, nullptr, 0, elems, bytes, nullptr) ? cols / elems * bytes : 0;   // no block is read: only whether the format has a reader
}

}  // namespace basalt::oldgpu
