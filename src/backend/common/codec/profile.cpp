// src/backend/common/codec/profile.cpp - capability profile and old-GPU quant/KV support matrix.
#include "backend/common/codec/codec.hpp"

#include <sstream>
#include <string>
#include <vector>

namespace basalt::backend::codec {

const char* arch_family_name(ArchFamily family) {
    switch (family) {
        case ArchFamily::Unknown: return "unknown";
        case ArchFamily::Pascal: return "pascal";
        case ArchFamily::Volta: return "volta";
        case ArchFamily::Turing: return "turing";
        case ArchFamily::Ampere: return "ampere";
    }
    return "?";
}

CodecProfile profile_from_caps(const DeviceCaps& caps) {
    CodecProfile p;
    p.tensor_f16 = caps.tensor_core_f16;
    p.tensor_i8 = caps.tensor_core_i8;
    p.tensor_fp8 = caps.tensor_core_fp8;
    p.tensor_fp4 = caps.tensor_core_fp4;
    p.dp4a = caps.dp4a;
    p.repack_target = QuantFormat::Q8_0;

    if (caps.kind == BackendKind::Cuda) {
        const int cc = caps.cc_major * 10 + caps.cc_minor;
        switch (cc) {
            case 60:
                p.family = ArchFamily::Pascal;
                p.dp4a = false;  // sm_60 has no dp4a
                break;
            case 61:
                p.family = ArchFamily::Pascal;
                p.dp4a = true;
                break;
            case 70:
            case 72:
                p.family = ArchFamily::Volta;
                p.dp4a = true;
                break;
            case 75:
                p.family = ArchFamily::Turing;
                p.dp4a = true;
                break;
            case 80:
            case 86:
                p.family = ArchFamily::Ampere;
                p.dp4a = true;
                // Ampere sm_80/sm_86 have no FP8/FP4 tensor core instructions.
                p.tensor_fp8 = false;
                p.tensor_fp4 = false;
                break;
            default:
                p.family = ArchFamily::Unknown;  // capability-driven (e.g. future backend or out-of-scope CC)
                break;
        }
    }
    return p;
}

namespace {

bool valid_role(TensorRole role) {
    switch (role) {
        case TensorRole::Dense:
        case TensorRole::ExpertGateUp:
        case TensorRole::ExpertDown:
        case TensorRole::Router:
        case TensorRole::Head:
        case TensorRole::Embedding:
        case TensorRole::Norm:
        case TensorRole::SideTable:
        case TensorRole::Vision:
            return true;
    }
    return false;
}

bool is_standard_gguf_block(QuantFormat fmt) {
    switch (fmt) {
        case QuantFormat::Q4_0:
        case QuantFormat::Q4_1:
        case QuantFormat::Q5_0:
        case QuantFormat::Q5_1:
        case QuantFormat::Q8_0:
        case QuantFormat::Q2_K:
        case QuantFormat::Q3_K:
        case QuantFormat::Q4_K:
        case QuantFormat::Q5_K:
        case QuantFormat::Q6_K:
        case QuantFormat::IQ4_NL:
        case QuantFormat::IQ4_XS:
        case QuantFormat::Q2_0:
            return true;
        default:
            return false;
    }
}

const char* role_name(TensorRole role) {
    switch (role) {
        case TensorRole::Dense: return "dense";
        case TensorRole::ExpertGateUp: return "expert-gate-up";
        case TensorRole::ExpertDown: return "expert-down";
        case TensorRole::Router: return "router";
        case TensorRole::Head: return "head";
        case TensorRole::Embedding: return "embedding";
        case TensorRole::Norm: return "norm";
        case TensorRole::SideTable: return "side-table";
        case TensorRole::Vision: return "vision";
    }
    return "?";
}

}  // namespace

SupportLevel support_level(const CodecProfile& profile, QuantFormat fmt, TensorRole role) {
    if (fmt == QuantFormat::Unknown || !valid_role(role)) return SupportLevel::None;

    // Ampere generic backend has no GPU vision encoder/decoder stage (CPU vision only); do not advertise a
    // support level that no Ampere op can realize.
    if (role == TensorRole::Vision && profile.family == ArchFamily::Ampere) return SupportLevel::None;

    // Element types are consumable on every target (fp32/fp16 compute or conversion in the backend kernels).
    switch (fmt) {
        case QuantFormat::F32:
        case QuantFormat::F16:
        case QuantFormat::BF16:
            return SupportLevel::Native;
        default:
            break;
    }
    if (role == TensorRole::Norm) return SupportLevel::None;  // Norm weights must be float; never silently quantize

    // Standard GGUF block formats.
    // Ampere: only Q8_0 has a dedicated sm86 tensor-core kernel path (rows >= 8 mma.m16n8k32); every other GGUF
    // block format goes through the generic on-the-fly software decoder in the Ampere backend, so it is Decode
    // (never Native, matching src/backend/arch/ampere/codec_ampere.cpp). Turing/Volta/sm61 remain Native, sm60
    // Decode (no dp4a).
    if (is_standard_gguf_block(fmt)) {
        if (profile.family == ArchFamily::Ampere)
            return fmt == QuantFormat::Q8_0 ? SupportLevel::Native : SupportLevel::Decode;
        const bool native = profile.family != ArchFamily::Pascal || profile.dp4a;
        if (profile.family == ArchFamily::Unknown) return (profile.dp4a || profile.tensor_i8 || profile.tensor_f16)
                                                               ? SupportLevel::Native
                                                               : SupportLevel::Decode;
        return native ? SupportLevel::Native : SupportLevel::Decode;
    }

    switch (fmt) {
        case QuantFormat::I8: {
            if (profile.family == ArchFamily::Pascal && !profile.dp4a) return SupportLevel::Decode;
            return (profile.tensor_i8 || profile.dp4a) ? SupportLevel::Native : SupportLevel::Decode;
        }
        case QuantFormat::F8_E4M3:
            return profile.tensor_fp8 ? SupportLevel::Native : SupportLevel::Decode;
        case QuantFormat::MXFP8:
            if (profile.family == ArchFamily::Pascal) return SupportLevel::Repack;
            return profile.tensor_fp8 ? SupportLevel::Native : SupportLevel::Decode;
        case QuantFormat::MXFP4:
            if (profile.family == ArchFamily::Pascal) return SupportLevel::Decode;
            return profile.tensor_fp4 ? SupportLevel::Native : SupportLevel::Decode;
        case QuantFormat::NVFP4:
            switch (profile.family) {
                case ArchFamily::Ampere:
                    // Ampere sm_80/sm_86 has tensor_core_fp4=false (no FP4 tensor cores, no hardware E2M1 cvt);
                    // NVFP4 is consumed only by the generic software decode kernels in the Ampere backend.
                    return SupportLevel::Decode;
                case ArchFamily::Turing:
                case ArchFamily::Volta:
                    return SupportLevel::Decode;
                case ArchFamily::Pascal:
                    return SupportLevel::Repack;
                case ArchFamily::Unknown:
                    return profile.tensor_fp4 ? SupportLevel::Native : SupportLevel::Decode;
            }
            return SupportLevel::Decode;
        case QuantFormat::NVFP4_PLANES:
            switch (profile.family) {
                case ArchFamily::Ampere:
                    // The Ampere backend does not implement the whole-matrix plane layout (NVFP4_PLANES) at all;
                    // keeping this None matches src/backend/arch/ampere/codec_ampere.cpp (no silent wrong route).
                    return SupportLevel::None;
                case ArchFamily::Turing:
                case ArchFamily::Volta:
                    return SupportLevel::Decode;
                case ArchFamily::Pascal:
                    return SupportLevel::Repack;
                case ArchFamily::Unknown:
                    return profile.tensor_fp4 ? SupportLevel::Native : SupportLevel::Decode;
            }
            return SupportLevel::Decode;

        // Activation-only, engine-only, unsupported IQ/TQ/Q1 and tensor-dependent trellis families: clear refusal.
        case QuantFormat::Unknown:
        case QuantFormat::Q8_1:
        case QuantFormat::Q8_K:
        case QuantFormat::Q8P:
        case QuantFormat::IQ1_S:
        case QuantFormat::IQ1_M:
        case QuantFormat::IQ2_XXS:
        case QuantFormat::IQ2_XS:
        case QuantFormat::IQ2_S:
        case QuantFormat::IQ3_XXS:
        case QuantFormat::IQ3_S:
        case QuantFormat::TQ1_0:
        case QuantFormat::TQ2_0:
        case QuantFormat::Q1_0:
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
        case QuantFormat::EXL3R_8: {
            const uint16_t t = quant_format_type(fmt);
            if (t >= 192 && t <= 212) return SupportLevel::None;  // STQ_P1_N24 .. N64
            return SupportLevel::None;
        }
        default:
            break;
    }
    return SupportLevel::None;
}

bool supports_kv(const CodecProfile& profile, KvFormat fmt) {
    (void)profile;
    switch (fmt) {
        case KvFormat::F32:
        case KvFormat::F16:
        case KvFormat::INT8:
            return true;
        case KvFormat::K8V5:  // donor layout; no old-GPU backend implements it yet (T4 refuses it too)
        case KvFormat::FP8:
        case KvFormat::NVFP4:
        case KvFormat::K8V4:
            return false;
    }
    return false;
}

bool scalar_decoder_available(QuantFormat fmt) {
    switch (fmt) {
        case QuantFormat::F32:
        case QuantFormat::F16:
        case QuantFormat::BF16:
        case QuantFormat::I8:
        case QuantFormat::F8_E4M3:
        case QuantFormat::Q4_0:
        case QuantFormat::Q4_1:
        case QuantFormat::Q5_0:
        case QuantFormat::Q5_1:
        case QuantFormat::Q8_0:
        case QuantFormat::Q8_1:
        case QuantFormat::Q2_K:
        case QuantFormat::Q3_K:
        case QuantFormat::Q4_K:
        case QuantFormat::Q5_K:
        case QuantFormat::Q6_K:
        case QuantFormat::Q8_K:
        case QuantFormat::IQ4_NL:
        case QuantFormat::IQ4_XS:
        case QuantFormat::Q2_0:
        case QuantFormat::MXFP4:
        case QuantFormat::NVFP4:
        case QuantFormat::NVFP4_PLANES:
        case QuantFormat::MXFP8:
            return true;
        default:
            return false;
    }
}

std::vector<QuantFormat> all_formats() {
    return {
        QuantFormat::F32,          QuantFormat::F16,          QuantFormat::Q4_0,         QuantFormat::Q4_1,
        QuantFormat::Q5_0,         QuantFormat::Q5_1,         QuantFormat::Q8_0,         QuantFormat::Q8_1,
        QuantFormat::Q2_K,         QuantFormat::Q3_K,         QuantFormat::Q4_K,         QuantFormat::Q5_K,
        QuantFormat::Q6_K,         QuantFormat::Q8_K,         QuantFormat::IQ2_XXS,      QuantFormat::IQ2_XS,
        QuantFormat::IQ3_XXS,      QuantFormat::IQ1_S,        QuantFormat::IQ4_NL,       QuantFormat::IQ3_S,
        QuantFormat::IQ2_S,        QuantFormat::IQ4_XS,       QuantFormat::I8,           QuantFormat::IQ1_M,
        QuantFormat::BF16,         QuantFormat::TQ1_0,        QuantFormat::TQ2_0,        QuantFormat::MXFP4,
        QuantFormat::NVFP4,        QuantFormat::Q1_0,         QuantFormat::Q2_0,         QuantFormat::F8_E4M3,
        QuantFormat::NVFP4_PLANES, QuantFormat::MXFP8,        QuantFormat::Q8P,          QuantFormat::EXL3_1,
        QuantFormat::EXL3_1_5,     QuantFormat::EXL3_2,       QuantFormat::EXL3_2_5,     QuantFormat::EXL3_3,
        QuantFormat::EXL3_3_5,     QuantFormat::EXL3_4,       QuantFormat::EXL3_5,       QuantFormat::EXL3_6,
        QuantFormat::EXL3_7,       QuantFormat::EXL3_8,       QuantFormat::EXL3R_1,      QuantFormat::EXL3R_2,
        QuantFormat::EXL3R_3,      QuantFormat::EXL3R_4,      QuantFormat::EXL3R_5,      QuantFormat::EXL3R_6,
        QuantFormat::EXL3R_7,      QuantFormat::EXL3R_8,      QuantFormat::STQ_P1_N24,   QuantFormat::STQ_P1_N26,
        QuantFormat::STQ_P1_N28,   QuantFormat::STQ_P1_N30,   QuantFormat::STQ_P1_N32,   QuantFormat::STQ_P1_N34,
        QuantFormat::STQ_P1_N36,   QuantFormat::STQ_P1_N38,   QuantFormat::STQ_P1_N40,   QuantFormat::STQ_P1_N42,
        QuantFormat::STQ_P1_N44,   QuantFormat::STQ_P1_N46,   QuantFormat::STQ_P1_N48,   QuantFormat::STQ_P1_N50,
        QuantFormat::STQ_P1_N52,   QuantFormat::STQ_P1_N54,   QuantFormat::STQ_P1_N56,   QuantFormat::STQ_P1_N58,
        QuantFormat::STQ_P1_N60,   QuantFormat::STQ_P1_N62,   QuantFormat::STQ_P1_N64,
    };
}

std::string matrix_string(const CodecProfile& profile) {
    std::ostringstream out;
    out << "codec profile " << arch_family_name(profile.family) << " (dp4a=" << (profile.dp4a ? 1 : 0)
        << ", tc_f16=" << (profile.tensor_f16 ? 1 : 0) << ", tc_i8=" << (profile.tensor_i8 ? 1 : 0)
        << ", tc_fp8=" << (profile.tensor_fp8 ? 1 : 0) << ", tc_fp4=" << (profile.tensor_fp4 ? 1 : 0)
        << ", repack->" << quant_format_name(profile.repack_target) << ")\n";
    static const TensorRole kRoles[] = {
        TensorRole::Dense,   TensorRole::ExpertGateUp, TensorRole::ExpertDown, TensorRole::Router,
        TensorRole::Head,    TensorRole::Embedding,    TensorRole::Norm,       TensorRole::SideTable,
        TensorRole::Vision,
    };
    for (TensorRole role : kRoles) {
        std::string native, decode, repack;
        for (QuantFormat fmt : all_formats()) {
            switch (support_level(profile, fmt, role)) {
                case SupportLevel::Native:
                    if (!native.empty()) native += ",";
                    native += quant_format_name(fmt);
                    break;
                case SupportLevel::Decode:
                    if (!decode.empty()) decode += ",";
                    decode += quant_format_name(fmt);
                    break;
                case SupportLevel::Repack:
                    if (!repack.empty()) repack += ",";
                    repack += quant_format_name(fmt);
                    break;
                case SupportLevel::None:
                    break;
            }
        }
        out << "  " << role_name(role) << ": native=[" << native << "] decode=[" << decode << "] repack=[" << repack
            << "]\n";
    }
    return out.str();
}

}  // namespace basalt::backend::codec
