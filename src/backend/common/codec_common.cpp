// src/backend/common/codec_common.cpp - backend-neutral format metadata (names, pack type ids, block geometry).
//
// Numeric ids mirror the pack/GGUF reader (include/basalt/artifact/gguf_reader.hpp) and the engine-form Q8P id in
// src/dense/internal.hpp. Keep this table in lockstep with those sources; it is data only (no decoders live here -
// T3's codec implementation owns canonical decode/quantize/repack ops).
#include "basalt/backend/types.hpp"

namespace basalt::backend {

QuantFormat quant_format_from_type(uint16_t pack_type) {
    switch (pack_type) {
        case 0: return QuantFormat::F32;
        case 1: return QuantFormat::F16;
        case 2: return QuantFormat::Q4_0;
        case 3: return QuantFormat::Q4_1;
        case 6: return QuantFormat::Q5_0;
        case 7: return QuantFormat::Q5_1;
        case 8: return QuantFormat::Q8_0;
        case 9: return QuantFormat::Q8_1;
        case 10: return QuantFormat::Q2_K;
        case 11: return QuantFormat::Q3_K;
        case 12: return QuantFormat::Q4_K;
        case 13: return QuantFormat::Q5_K;
        case 14: return QuantFormat::Q6_K;
        case 15: return QuantFormat::Q8_K;
        case 16: return QuantFormat::IQ2_XXS;
        case 17: return QuantFormat::IQ2_XS;
        case 18: return QuantFormat::IQ3_XXS;
        case 19: return QuantFormat::IQ1_S;
        case 20: return QuantFormat::IQ4_NL;
        case 21: return QuantFormat::IQ3_S;
        case 22: return QuantFormat::IQ2_S;
        case 23: return QuantFormat::IQ4_XS;
        case 24: return QuantFormat::I8;
        case 29: return QuantFormat::IQ1_M;
        case 30: return QuantFormat::BF16;
        case 34: return QuantFormat::TQ1_0;
        case 35: return QuantFormat::TQ2_0;
        case 39: return QuantFormat::MXFP4;
        case 40: return QuantFormat::NVFP4;
        case 41: return QuantFormat::Q1_0;
        case 42: return QuantFormat::Q2_0;
        case 44: return QuantFormat::F8_E4M3;
        case 45: return QuantFormat::NVFP4_PLANES;
        case 46: return QuantFormat::MXFP8;
        case 108: return QuantFormat::Q8P;
        case 162: return QuantFormat::EXL3_1;
        case 163: return QuantFormat::EXL3_1_5;
        case 164: return QuantFormat::EXL3_2;
        case 165: return QuantFormat::EXL3_2_5;
        case 166: return QuantFormat::EXL3_3;
        case 167: return QuantFormat::EXL3_3_5;
        case 168: return QuantFormat::EXL3_4;
        case 170: return QuantFormat::EXL3_5;
        case 172: return QuantFormat::EXL3_6;
        case 174: return QuantFormat::EXL3_7;
        case 176: return QuantFormat::EXL3_8;
        case 181: return QuantFormat::EXL3R_1;
        case 182: return QuantFormat::EXL3R_2;
        case 183: return QuantFormat::EXL3R_3;
        case 184: return QuantFormat::EXL3R_4;
        case 185: return QuantFormat::EXL3R_5;
        case 186: return QuantFormat::EXL3R_6;
        case 187: return QuantFormat::EXL3R_7;
        case 188: return QuantFormat::EXL3R_8;
        case 192: return QuantFormat::STQ_P1_N24;
        case 193: return QuantFormat::STQ_P1_N26;
        case 194: return QuantFormat::STQ_P1_N28;
        case 195: return QuantFormat::STQ_P1_N30;
        case 196: return QuantFormat::STQ_P1_N32;
        case 197: return QuantFormat::STQ_P1_N34;
        case 198: return QuantFormat::STQ_P1_N36;
        case 199: return QuantFormat::STQ_P1_N38;
        case 200: return QuantFormat::STQ_P1_N40;
        case 201: return QuantFormat::STQ_P1_N42;
        case 202: return QuantFormat::STQ_P1_N44;
        case 203: return QuantFormat::STQ_P1_N46;
        case 204: return QuantFormat::STQ_P1_N48;
        case 205: return QuantFormat::STQ_P1_N50;
        case 206: return QuantFormat::STQ_P1_N52;
        case 207: return QuantFormat::STQ_P1_N54;
        case 208: return QuantFormat::STQ_P1_N56;
        case 209: return QuantFormat::STQ_P1_N58;
        case 210: return QuantFormat::STQ_P1_N60;
        case 211: return QuantFormat::STQ_P1_N62;
        case 212: return QuantFormat::STQ_P1_N64;
        default: return QuantFormat::Unknown;
    }
}

const char* quant_format_name(QuantFormat fmt) {
    switch (fmt) {
        case QuantFormat::F32: return "F32";
        case QuantFormat::F16: return "F16";
        case QuantFormat::Q4_0: return "Q4_0";
        case QuantFormat::Q4_1: return "Q4_1";
        case QuantFormat::Q5_0: return "Q5_0";
        case QuantFormat::Q5_1: return "Q5_1";
        case QuantFormat::Q8_0: return "Q8_0";
        case QuantFormat::Q8_1: return "Q8_1";
        case QuantFormat::Q2_K: return "Q2_K";
        case QuantFormat::Q3_K: return "Q3_K";
        case QuantFormat::Q4_K: return "Q4_K";
        case QuantFormat::Q5_K: return "Q5_K";
        case QuantFormat::Q6_K: return "Q6_K";
        case QuantFormat::Q8_K: return "Q8_K";
        case QuantFormat::IQ2_XXS: return "IQ2_XXS";
        case QuantFormat::IQ2_XS: return "IQ2_XS";
        case QuantFormat::IQ3_XXS: return "IQ3_XXS";
        case QuantFormat::IQ1_S: return "IQ1_S";
        case QuantFormat::IQ4_NL: return "IQ4_NL";
        case QuantFormat::IQ3_S: return "IQ3_S";
        case QuantFormat::IQ2_S: return "IQ2_S";
        case QuantFormat::IQ4_XS: return "IQ4_XS";
        case QuantFormat::I8: return "I8";
        case QuantFormat::IQ1_M: return "IQ1_M";
        case QuantFormat::BF16: return "BF16";
        case QuantFormat::TQ1_0: return "TQ1_0";
        case QuantFormat::TQ2_0: return "TQ2_0";
        case QuantFormat::MXFP4: return "MXFP4";
        case QuantFormat::NVFP4: return "NVFP4";
        case QuantFormat::Q1_0: return "Q1_0";
        case QuantFormat::Q2_0: return "Q2_0";
        case QuantFormat::F8_E4M3: return "F8_E4M3";
        case QuantFormat::NVFP4_PLANES: return "NVFP4_PLANES";
        case QuantFormat::MXFP8: return "MXFP8";
        case QuantFormat::Q8P: return "Q8P";
        case QuantFormat::EXL3_1: return "EXL3_1";
        case QuantFormat::EXL3_1_5: return "EXL3_1_5";
        case QuantFormat::EXL3_2: return "EXL3_2";
        case QuantFormat::EXL3_2_5: return "EXL3_2_5";
        case QuantFormat::EXL3_3: return "EXL3_3";
        case QuantFormat::EXL3_3_5: return "EXL3_3_5";
        case QuantFormat::EXL3_4: return "EXL3_4";
        case QuantFormat::EXL3_5: return "EXL3_5";
        case QuantFormat::EXL3_6: return "EXL3_6";
        case QuantFormat::EXL3_7: return "EXL3_7";
        case QuantFormat::EXL3_8: return "EXL3_8";
        case QuantFormat::EXL3R_1: return "EXL3R_1";
        case QuantFormat::EXL3R_2: return "EXL3R_2";
        case QuantFormat::EXL3R_3: return "EXL3R_3";
        case QuantFormat::EXL3R_4: return "EXL3R_4";
        case QuantFormat::EXL3R_5: return "EXL3R_5";
        case QuantFormat::EXL3R_6: return "EXL3R_6";
        case QuantFormat::EXL3R_7: return "EXL3R_7";
        case QuantFormat::EXL3R_8: return "EXL3R_8";
        case QuantFormat::STQ_P1_N24: return "STQ_P1_N24";
        case QuantFormat::STQ_P1_N26: return "STQ_P1_N26";
        case QuantFormat::STQ_P1_N28: return "STQ_P1_N28";
        case QuantFormat::STQ_P1_N30: return "STQ_P1_N30";
        case QuantFormat::STQ_P1_N32: return "STQ_P1_N32";
        case QuantFormat::STQ_P1_N34: return "STQ_P1_N34";
        case QuantFormat::STQ_P1_N36: return "STQ_P1_N36";
        case QuantFormat::STQ_P1_N38: return "STQ_P1_N38";
        case QuantFormat::STQ_P1_N40: return "STQ_P1_N40";
        case QuantFormat::STQ_P1_N42: return "STQ_P1_N42";
        case QuantFormat::STQ_P1_N44: return "STQ_P1_N44";
        case QuantFormat::STQ_P1_N46: return "STQ_P1_N46";
        case QuantFormat::STQ_P1_N48: return "STQ_P1_N48";
        case QuantFormat::STQ_P1_N50: return "STQ_P1_N50";
        case QuantFormat::STQ_P1_N52: return "STQ_P1_N52";
        case QuantFormat::STQ_P1_N54: return "STQ_P1_N54";
        case QuantFormat::STQ_P1_N56: return "STQ_P1_N56";
        case QuantFormat::STQ_P1_N58: return "STQ_P1_N58";
        case QuantFormat::STQ_P1_N60: return "STQ_P1_N60";
        case QuantFormat::STQ_P1_N62: return "STQ_P1_N62";
        case QuantFormat::STQ_P1_N64: return "STQ_P1_N64";
        case QuantFormat::Unknown: return "Unknown";
    }
    return "Unknown";
}

bool quant_format_is_quantized(QuantFormat fmt) {
    switch (fmt) {
        case QuantFormat::Unknown:
        case QuantFormat::F32:
        case QuantFormat::F16:
        case QuantFormat::BF16:
        case QuantFormat::I8:
        case QuantFormat::F8_E4M3:
            return false;
        default:
            return fmt != QuantFormat::Unknown;
    }
}

bool quant_format_is_k_quant(QuantFormat fmt) {
    switch (fmt) {
        case QuantFormat::Q2_K:
        case QuantFormat::Q3_K:
        case QuantFormat::Q4_K:
        case QuantFormat::Q5_K:
        case QuantFormat::Q6_K:
        case QuantFormat::Q8_K:
            return true;
        default:
            return false;
    }
}

bool quant_format_is_exl3_family(QuantFormat fmt) {
    switch (fmt) {
        case QuantFormat::EXL3_1:
        case QuantFormat::EXL3_1_5:
        case QuantFormat::EXL3_2:
        case QuantFormat::EXL3_2_5:
        case QuantFormat::EXL3_3:
        case QuantFormat::EXL3_3_5:
        case QuantFormat::EXL3_4:
        case QuantFormat::EXL3_5:
        case QuantFormat::EXL3_6:
        case QuantFormat::EXL3_7:
        case QuantFormat::EXL3_8:
        case QuantFormat::EXL3R_1:
        case QuantFormat::EXL3R_2:
        case QuantFormat::EXL3R_3:
        case QuantFormat::EXL3R_4:
        case QuantFormat::EXL3R_5:
        case QuantFormat::EXL3R_6:
        case QuantFormat::EXL3R_7:
        case QuantFormat::EXL3R_8:
            return true;
        default:
            return false;
    }
}

bool quant_format_is_stq_family(QuantFormat fmt) {
    const uint16_t t = quant_format_type(fmt);
    return t >= 192 && t <= 212;
}

bool quant_block_geometry(QuantFormat fmt, int& elems, int& bytes) {
    switch (fmt) {
        case QuantFormat::F32: elems = 1; bytes = 4; return true;
        case QuantFormat::F16:
        case QuantFormat::BF16: elems = 1; bytes = 2; return true;
        case QuantFormat::F8_E4M3:
        case QuantFormat::I8: elems = 1; bytes = 1; return true;
        case QuantFormat::Q4_0: elems = 32; bytes = 18; return true;
        case QuantFormat::Q4_1: elems = 32; bytes = 20; return true;
        case QuantFormat::Q5_0: elems = 32; bytes = 22; return true;
        case QuantFormat::Q5_1: elems = 32; bytes = 24; return true;
        case QuantFormat::Q8_0: elems = 32; bytes = 34; return true;
        case QuantFormat::Q8_1: elems = 32; bytes = 36; return true;
        case QuantFormat::Q2_K: elems = 256; bytes = 84; return true;
        case QuantFormat::Q3_K: elems = 256; bytes = 110; return true;
        case QuantFormat::Q4_K: elems = 256; bytes = 144; return true;
        case QuantFormat::Q5_K: elems = 256; bytes = 176; return true;
        case QuantFormat::Q6_K: elems = 256; bytes = 210; return true;
        case QuantFormat::Q8_K: elems = 256; bytes = 292; return true;
        case QuantFormat::IQ2_XXS: elems = 256; bytes = 66; return true;
        case QuantFormat::IQ2_XS: elems = 256; bytes = 74; return true;
        case QuantFormat::IQ3_XXS: elems = 256; bytes = 98; return true;
        case QuantFormat::IQ1_S: elems = 256; bytes = 50; return true;
        case QuantFormat::IQ4_NL: elems = 32; bytes = 18; return true;
        case QuantFormat::IQ3_S: elems = 256; bytes = 110; return true;
        case QuantFormat::IQ2_S: elems = 256; bytes = 82; return true;
        case QuantFormat::IQ4_XS: elems = 256; bytes = 136; return true;
        case QuantFormat::IQ1_M: elems = 256; bytes = 56; return true;
        case QuantFormat::MXFP4: elems = 32; bytes = 17; return true;
        case QuantFormat::NVFP4: elems = 64; bytes = 36; return true;
        case QuantFormat::Q2_0: elems = 64; bytes = 18; return true;
        case QuantFormat::NVFP4_PLANES: elems = 64; bytes = 36; return true;
        case QuantFormat::MXFP8: elems = 128; bytes = 132; return true;
        case QuantFormat::EXL3R_1: case QuantFormat::EXL3R_2: case QuantFormat::EXL3R_3: case QuantFormat::EXL3R_4:
        case QuantFormat::EXL3R_5: case QuantFormat::EXL3R_6: case QuantFormat::EXL3R_7: case QuantFormat::EXL3R_8: {
            const int k = quant_format_type(fmt) - 180;  // 1 .. 8
            elems = 160;
            bytes = 2 + 20 * k;
            return true;
        }
        default:
            // Unknown, engine-only Q8P planes, EXL3/STQ blobs (geometry depends on tensor width), and TQ/Q1 types.
            return false;
    }
}

const char* kv_format_name(KvFormat fmt) {
    switch (fmt) {
        case KvFormat::F32: return "f32";
        case KvFormat::F16: return "fp16";
        case KvFormat::FP8: return "fp8";
        case KvFormat::INT8: return "int8";
        case KvFormat::NVFP4: return "nvfp4";
        case KvFormat::K8V4: return "k8v4";
        case KvFormat::K8V5: return "k8v5";
        case KvFormat::Zha: return "zha";
    }
    return "?";
}

std::optional<KvFormat> kv_format_from_name(std::string_view name) {
    struct Entry {
        const char* name;
        KvFormat fmt;
    };
    static constexpr Entry kEntries[] = {
        {"f32", KvFormat::F32},   {"fp16", KvFormat::F16},   {"fp8", KvFormat::FP8},   {"int8", KvFormat::INT8},
        {"nvfp4", KvFormat::NVFP4}, {"k8v4", KvFormat::K8V4}, {"k8v5", KvFormat::K8V5},
        // Parsing is not acceptance: callers must check an explicit KvFormatCaps (Zha is opt-in).
        {"zha", KvFormat::Zha},
    };
    for (const Entry& e : kEntries) {
        if (name == e.name) return e.fmt;
    }
    return std::nullopt;
}

}  // namespace basalt::backend
