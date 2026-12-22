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

namespace {

/// Families whose backends have truthful, fixed support matrices (Pascal/Volta/Turing/Ampere).
bool is_old_backend_family(ArchFamily family) {
    switch (family) {
        case ArchFamily::Pascal:
        case ArchFamily::Volta:
        case ArchFamily::Turing:
        case ArchFamily::Ampere:
            return true;
        case ArchFamily::Unknown:
            return false;
    }
    return false;
}

/// Formats every old-card backend's *_format_is_supported() accepts (excluding activation-only Q8_1/Q8_K and the
/// family-specific NVFP4_PLANES handled separately). Mirrors src/backend/arch/{ampere,turing,volta,pascal}/
/// quant_math.hpp exactly.
bool is_old_backend_supported_format(QuantFormat fmt) {
    switch (fmt) {
        case QuantFormat::F32:
        case QuantFormat::F16:
        case QuantFormat::BF16:
        case QuantFormat::Q8_0:
        case QuantFormat::Q4_0:
        case QuantFormat::Q4_1:
        case QuantFormat::Q5_0:
        case QuantFormat::Q5_1:
        case QuantFormat::Q2_0:
        case QuantFormat::Q2_K:
        case QuantFormat::Q3_K:
        case QuantFormat::Q4_K:
        case QuantFormat::Q5_K:
        case QuantFormat::Q6_K:
        case QuantFormat::IQ4_NL:
        case QuantFormat::IQ4_XS:
        case QuantFormat::IQ2_XXS:
        case QuantFormat::IQ2_XS:
        case QuantFormat::IQ2_S:
        case QuantFormat::IQ3_XXS:
        case QuantFormat::IQ3_S:
        case QuantFormat::NVFP4:
        case QuantFormat::MXFP4:
        case QuantFormat::MXFP8:
        case QuantFormat::I8:
        case QuantFormat::F8_E4M3:
            return true;
        default:
            return false;
    }
}

/// True when the backend has the dedicated int8 path (Q8_0/I8 Native) on this profile. True on Ampere/Turing, on
/// Volta (dp4a, sm_70/sm_72) and Pascal sm_61; false on dp4a-less Pascal sm_60.
bool old_backend_dp4a(ArchFamily family, bool dp4a) {
    return family == ArchFamily::Ampere || family == ArchFamily::Turing || dp4a;
}

}  // namespace

SupportLevel support_level(const CodecProfile& profile, QuantFormat fmt, TensorRole role) {
    if (fmt == QuantFormat::Unknown || !valid_role(role)) return SupportLevel::None;

    // Every old-card backend has no GPU vision encoder/decoder stage (CPU vision only); report None truthfully so
    // no resolver routes vision weights to a stage that does not exist.
    if (role == TensorRole::Vision) return SupportLevel::None;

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

    if (is_old_backend_family(profile.family)) {
        // Aligned with the four backend-local codecs (codec_{ampere,turing,volta,pascal}.cpp). Their truthful split:
        //   Native  - F32/F16/BF16 elements, Q8_0 and I8 (only where a dedicated int8 path exists; sm_60 lacks dp4a)
        //   Decode  - every other supported quantized format (generic on-the-fly software decode), including
        //             K-quants Q2_K..Q6_K, IQ4_NL/IQ4_XS, and the IQ2/IQ3 families (lowbit_decode.hpp); plus Q8_0/I8
        //             on sm_60
        //   Repack  - load-time Q8_0 repack tier: Pascal NVFP4/MXFP8/NVFP4_PLANES; Volta NVFP4_PLANES; and the
        //             scalar-only IQ1_S/IQ1_M families on every old-card family (exact scalar decoders in
        //             reference.cpp, never Native/Decode on device)
        //   None    - everything else, including NVFP4_PLANES on Ampere/Turing (no whole-matrix plane decoder)
        // The IQ Repack tier and Pascal NVFP4 tier are checked before the supported-format list because these
        // formats are not device-decodable row-block formats (the backends special-case them too).
        if (scalar_repack_fallback_format(fmt)) return SupportLevel::Repack;
        if (profile.family == ArchFamily::Pascal &&
            (fmt == QuantFormat::NVFP4 || fmt == QuantFormat::NVFP4_PLANES || fmt == QuantFormat::MXFP8)) {
            return SupportLevel::Repack;
        }
        if (profile.family == ArchFamily::Volta && fmt == QuantFormat::NVFP4_PLANES) return SupportLevel::Repack;
        if (profile.family == ArchFamily::Ampere && fmt == QuantFormat::NVFP4_PLANES) return SupportLevel::None;
        if (profile.family == ArchFamily::Turing && fmt == QuantFormat::NVFP4_PLANES) return SupportLevel::None;

        if (!is_old_backend_supported_format(fmt)) return SupportLevel::None;
        if (fmt == QuantFormat::Q8_0 || fmt == QuantFormat::I8) {
            return old_backend_dp4a(profile.family, profile.dp4a) ? SupportLevel::Native : SupportLevel::Decode;
        }
        // Q4_0/Q4_1/Q5_0/Q5_1/Q2_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_NL/IQ4_XS/NVFP4/MXFP4/MXFP8/F8_E4M3 on non-Pascal
        // families (Pascal NVFP4/MXFP8 already returned Repack above) are software-decoded on the fly.
        return SupportLevel::Decode;
    }

    // Unknown family (future/other backend): capability-driven policy from DeviceCaps flags.
    if (is_standard_gguf_block(fmt)) {
        return (profile.dp4a || profile.tensor_i8 || profile.tensor_f16) ? SupportLevel::Native : SupportLevel::Decode;
    }
    switch (fmt) {
        case QuantFormat::I8:
            return (profile.tensor_i8 || profile.dp4a) ? SupportLevel::Native : SupportLevel::Decode;
        case QuantFormat::F8_E4M3:
            return profile.tensor_fp8 ? SupportLevel::Native : SupportLevel::Decode;
        case QuantFormat::MXFP8:
            return profile.tensor_fp8 ? SupportLevel::Native : SupportLevel::Decode;
        case QuantFormat::MXFP4:
            return profile.tensor_fp4 ? SupportLevel::Native : SupportLevel::Decode;
        case QuantFormat::NVFP4:
            return profile.tensor_fp4 ? SupportLevel::Native : SupportLevel::Decode;
        case QuantFormat::NVFP4_PLANES:
            return profile.tensor_fp4 ? SupportLevel::Native : SupportLevel::Decode;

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
        case QuantFormat::EXL3R_8:
        default:
            break;
    }
    return SupportLevel::None;
}

bool scalar_weight_decoder_available(QuantFormat fmt) {
    switch (fmt) {
        case QuantFormat::Q8_1:
        case QuantFormat::Q8_K:
        case QuantFormat::Q8P:
            return false;
        default:
            return scalar_decoder_available(fmt);
    }
}

bool scalar_repack_fallback_format(QuantFormat fmt) {
    // IQ1 remains scalar-only (load-time Repack to Q8_0); IQ2/IQ3 gained truthful on-device Decode in the old-GPU
    // backends through src/backend/common/lowbit_decode.hpp.
    switch (fmt) {
        case QuantFormat::IQ1_S:
        case QuantFormat::IQ1_M:
            return true;
        default:
            return false;
    }
}

bool can_repack_to(const CodecProfile& profile, QuantFormat fmt, TensorRole role, QuantFormat target) {
    if (fmt == QuantFormat::Unknown || !valid_role(role)) return false;
    if (role == TensorRole::Norm || role == TensorRole::Vision) return false;
    if (!scalar_weight_decoder_available(fmt)) return false;
    if (support_level(profile, fmt, role) == SupportLevel::None && !scalar_repack_fallback_format(fmt)) return false;
    switch (target) {
        case QuantFormat::Q8_0:
        case QuantFormat::F16:
        case QuantFormat::BF16:
        case QuantFormat::F32:
            return true;
        default:
            return false;
    }
}

QuantFormat repack_target_for(const CodecProfile& profile, QuantFormat fmt, TensorRole role) {
    return can_repack_to(profile, fmt, role, profile.repack_target) ? profile.repack_target : QuantFormat::Unknown;
}

FormCapabilities form_capabilities(const CodecProfile& profile, QuantFormat fmt, TensorRole role) {
    FormCapabilities c;
    c.level = support_level(profile, fmt, role);
    c.native = c.level == SupportLevel::Native;
    c.decode = c.level == SupportLevel::Native || c.level == SupportLevel::Decode;
    c.repack_target = repack_target_for(profile, fmt, role);
    c.repack = c.repack_target != QuantFormat::Unknown;
    return c;
}

bool supports_kv(const CodecProfile& profile, KvFormat fmt) {
    // Opt-in capability set: legacy/default profiles advertise only F32/F16/INT8; Zha (and FP8/NVFP4/K8V4/K8V5)
    // require an explicit KvFormatCaps advertisement by a model/backend extension (no generic path acceptance).
    return profile.kv_formats.supports(fmt);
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
        case QuantFormat::IQ1_S:
        case QuantFormat::IQ1_M:
        case QuantFormat::IQ2_XXS:
        case QuantFormat::IQ2_XS:
        case QuantFormat::IQ2_S:
        case QuantFormat::IQ3_XXS:
        case QuantFormat::IQ3_S:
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
