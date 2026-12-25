// src/backend/common/lowbit_geometry.hpp - fixed block geometry for the low-bit row-block formats decoded on the
// old-GPU dense path (shared by lowbit_decode.hpp and the qwen35 dense extension plan/launch validation).
//
// Kept separate from lowbit_decode.hpp so host-only planning code can validate formats/column alignment without
// pulling the ggml decode tables into every translation unit.
#pragma once

#include "basalt/backend/types.hpp"

namespace basalt::backend::lowbit {

using QuantFormat = basalt::backend::QuantFormat;

/// Block geometry for the formats the extension decoders support (elements per block, bytes per block).
constexpr bool geometry(QuantFormat fmt, int& elems, int& bytes) {
    switch (fmt) {
        case QuantFormat::F32: elems = 1; bytes = 4; return true;
        case QuantFormat::F16:
        case QuantFormat::BF16: elems = 1; bytes = 2; return true;
        case QuantFormat::I8:
        case QuantFormat::F8_E4M3: elems = 1; bytes = 1; return true;
        case QuantFormat::Q4_0: elems = 32; bytes = 18; return true;
        case QuantFormat::Q4_1: elems = 32; bytes = 20; return true;
        case QuantFormat::Q5_0: elems = 32; bytes = 22; return true;
        case QuantFormat::Q5_1: elems = 32; bytes = 24; return true;
        case QuantFormat::Q8_0: elems = 32; bytes = 34; return true;
        case QuantFormat::Q2_K: elems = 256; bytes = 84; return true;
        case QuantFormat::Q3_K: elems = 256; bytes = 110; return true;
        case QuantFormat::Q4_K: elems = 256; bytes = 144; return true;
        case QuantFormat::Q5_K: elems = 256; bytes = 176; return true;
        case QuantFormat::Q6_K: elems = 256; bytes = 210; return true;
        case QuantFormat::IQ4_NL: elems = 32; bytes = 18; return true;
        case QuantFormat::IQ4_XS: elems = 256; bytes = 136; return true;
        case QuantFormat::IQ2_XXS: elems = 256; bytes = 66; return true;
        case QuantFormat::IQ2_XS: elems = 256; bytes = 74; return true;
        case QuantFormat::IQ2_S: elems = 256; bytes = 82; return true;
        case QuantFormat::IQ3_XXS: elems = 256; bytes = 98; return true;
        case QuantFormat::IQ3_S: elems = 256; bytes = 110; return true;
        case QuantFormat::Q2_0: elems = 64; bytes = 18; return true;
        case QuantFormat::IQ1_S: elems = 256; bytes = 50; return true;
        case QuantFormat::IQ1_M: elems = 256; bytes = 56; return true;
        case QuantFormat::MXFP4: elems = 32; bytes = 17; return true;
        case QuantFormat::NVFP4: elems = 64; bytes = 36; return true;
        case QuantFormat::MXFP8: elems = 128; bytes = 132; return true;
        default: return false;
    }
}
constexpr int block_elems(QuantFormat fmt) {
    int elems = 0, bytes = 0;
    return geometry(fmt, elems, bytes) ? elems : 0;
}
constexpr int block_bytes(QuantFormat fmt) {
    int elems = 0, bytes = 0;
    return geometry(fmt, elems, bytes) ? bytes : 0;
}

}  // namespace basalt::backend::lowbit
