// src/models/qwen4exp/backend_ext.cpp - Qwen4 old-GPU extension table metadata, required-op mask and registration.
//
// The extension ABI is include/basalt/models/qwen4exp/backend_ext.hpp.  In old-GPU builds the table is the portable
// CUDA implementation: Phase 1 glue ops in backend_ext_kernels.cu and the four QSA ops in backend_ext_qsa.cu (all
// every op implemented).  Registration goes through the arch ext_<arch> registries exactly as
// src/models/qwen35/backend_ext.cpp does.  Upstream builds have no old-GPU backends and keep an empty table so
// nothing can be registered there.
#include "basalt/models/qwen4exp/backend_ext.hpp"

#include "basalt/backend/ext.hpp"

#if defined(BASALT_TEGEL_OLDGPU)
#include "backend_ext_internal.hpp"
#if defined(BASALT_TEGEL_PROFILE_LEGACY)
#include "backend/arch/ampere/ext_ampere.hpp"
#include "backend/arch/pascal/ext_pascal.hpp"
#include "backend/arch/turing/ext_turing.hpp"
#include "backend/arch/volta/ext_volta.hpp"
#elif defined(BASALT_TEGEL_PROFILE_MODERN)
#include "backend/arch/ampere/ext_ampere.hpp"
#include "backend/arch/turing/ext_turing.hpp"
#endif
#endif

#include <cstddef>
#include <string>

namespace basalt::models::qwen4exp::backend_ext {
namespace {

// In old-GPU builds the table is the portable CUDA implementation (backend_ext_kernels.cu + backend_ext_qsa.cu);
// upstream builds have no old-GPU backends and keep an empty table so nothing can be registered there.
#if defined(BASALT_TEGEL_OLDGPU)
const Ops& kOps() { return cuda::phase1_ops(); }
#else
const Ops& empty_ops() {
    static const Ops kEmpty{};
    return kEmpty;
}
#endif

}  // namespace

bool linear_format_supported(backend::QuantFormat fmt) {
    switch (fmt) {
        case backend::QuantFormat::F32:
        case backend::QuantFormat::F16:
        case backend::QuantFormat::BF16:
        case backend::QuantFormat::Q8_0:
        case backend::QuantFormat::Q4_K:
        case backend::QuantFormat::Q5_K:
        case backend::QuantFormat::Q6_K:
        case backend::QuantFormat::IQ2_XXS:
        case backend::QuantFormat::IQ2_XS:
        case backend::QuantFormat::IQ2_S:
        case backend::QuantFormat::IQ3_XXS:
        case backend::QuantFormat::IQ3_S:
        case backend::QuantFormat::IQ4_NL:
        case backend::QuantFormat::IQ4_XS:
        case backend::QuantFormat::Q2_0:
            return true;
        default:
            return false;
    }
}

const char* linear_supported_formats() { return "F32/F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ4_NL/IQ4_XS/Q2_0"; }

const char* op_name(OpBit bit) {
    switch (bit) {
        case OpBit::Linear: return "linear";
        case OpBit::RmsNorm: return "rms_norm";
        case OpBit::AddRows: return "add_rows";
        case OpBit::Rope: return "rope";
        case OpBit::HcRead: return "hc_read";
        case OpBit::HcWrite: return "hc_write";
        case OpBit::GdnStep: return "gdn_step";
        case OpBit::GdnChunk: return "gdn_chunk";
        case OpBit::QsaIndexAppend: return "qsa_index_append";
        case OpBit::QsaSelect: return "qsa_select";
        case OpBit::QsaDecodeAttn: return "qsa_decode_attn";
        case OpBit::QsaPromptAttn: return "qsa_prompt_attn";
        case OpBit::PleBlock: return "ple_block";
        case OpBit::SharedExpertGated: return "shared_expert_gated";
        case OpBit::RoutedExperts: return "routed_experts";
        case OpBit::RoutedSum: return "routed_sum";
        case OpBit::RowProducts: return "row_products";
        case OpBit::RowHcOpen: return "row_hc_open";
        case OpBit::RowGdn: return "row_gdn";
        case OpBit::RowGdnKeep: return "row_gdn_keep";
        case OpBit::RowHistoryKeep: return "row_history_keep";
        case OpBit::RowBest: return "row_best";
        case OpBit::RoutedAdd: return "routed_add";
        case OpBit::NormRope: return "norm_rope";
        case OpBit::RowHcRead: return "row_hc_read";
    }
    return nullptr;
}

void append_op_names(uint32_t mask, std::string& out) {
    bool first = true;
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t bit = uint32_t{1} << i;
        if ((mask & bit) == 0) continue;
        const char* name = op_name(static_cast<OpBit>(bit));
        if (!first) out += ", ";
        first = false;
        if (name != nullptr) {
            out += name;
        } else {
            out += "unknown_op_bit_" + std::to_string(i);
        }
    }
}

uint32_t implemented_ops(const Ops* ops) {
    if (ops == nullptr) return 0;
    uint32_t mask = 0;
    if (ops->linear != nullptr) mask |= op_bit(OpBit::Linear);
    if (ops->rms_norm != nullptr) mask |= op_bit(OpBit::RmsNorm);
    if (ops->add_rows != nullptr) mask |= op_bit(OpBit::AddRows);
    if (ops->rope != nullptr) mask |= op_bit(OpBit::Rope);
    if (ops->hc_read != nullptr) mask |= op_bit(OpBit::HcRead);
    if (ops->hc_write != nullptr) mask |= op_bit(OpBit::HcWrite);
    if (ops->gdn_step != nullptr) mask |= op_bit(OpBit::GdnStep);
    if (ops->gdn_chunk != nullptr) mask |= op_bit(OpBit::GdnChunk);
    if (ops->qsa_index_append != nullptr) mask |= op_bit(OpBit::QsaIndexAppend);
    if (ops->qsa_select != nullptr) mask |= op_bit(OpBit::QsaSelect);
    if (ops->qsa_decode_attn != nullptr) mask |= op_bit(OpBit::QsaDecodeAttn);
    if (ops->qsa_prompt_attn != nullptr) mask |= op_bit(OpBit::QsaPromptAttn);
    if (ops->ple_block != nullptr) mask |= op_bit(OpBit::PleBlock);
    if (ops->shared_expert_gated != nullptr) mask |= op_bit(OpBit::SharedExpertGated);
    if (ops->routed_experts != nullptr) mask |= op_bit(OpBit::RoutedExperts);
    if (ops->routed_sum != nullptr) mask |= op_bit(OpBit::RoutedSum);
    if (ops->row_products != nullptr) mask |= op_bit(OpBit::RowProducts);
    if (ops->row_hc_open != nullptr) mask |= op_bit(OpBit::RowHcOpen);
    if (ops->row_gdn != nullptr) mask |= op_bit(OpBit::RowGdn);
    if (ops->row_gdn_keep != nullptr) mask |= op_bit(OpBit::RowGdnKeep);
    if (ops->row_history_keep != nullptr) mask |= op_bit(OpBit::RowHistoryKeep);
    if (ops->row_best != nullptr) mask |= op_bit(OpBit::RowBest);
    if (ops->routed_add != nullptr) mask |= op_bit(OpBit::RoutedAdd);
    if (ops->norm_rope != nullptr) mask |= op_bit(OpBit::NormRope);
    if (ops->row_hc_read != nullptr) mask |= op_bit(OpBit::RowHcRead);
    return mask;
}

uint32_t required_ops(const Geometry& geometry) {
    uint32_t mask = kAllOps;
    if (!geometry.has_ple) mask &= ~op_bit(OpBit::PleBlock);
    if (!geometry.has_experts()) mask &= ~(op_bit(OpBit::SharedExpertGated) | op_bit(OpBit::RoutedExperts) | op_bit(OpBit::RoutedSum) |
                                             op_bit(OpBit::RoutedAdd));
    return mask;
}

backend::Result register_extensions() {
#if defined(BASALT_TEGEL_OLDGPU)
    const Ops& ops = kOps();
    if (implemented_ops(&ops) == 0) {
        return backend::not_implemented(
            "qwen4exp old-GPU extension v1 has no implemented ops yet (refusing to register an unusable table)");
    }
    const backend::ExtensionEntry entries[] = {{"qwen4exp", kVersion, &ops}};
    constexpr std::size_t n = sizeof(entries) / sizeof(entries[0]);
    backend::Result first;
    auto keep = [&](const backend::Result& r) {
        if (!r.ok() && first.ok()) first = r;
    };
    keep(backend::arch::ampere::register_extension_table(entries, n));
    keep(backend::arch::turing::register_extension_table(entries, n));
#if defined(BASALT_TEGEL_PROFILE_LEGACY)
    keep(backend::arch::pascal::register_extension_table(entries, n));
    keep(backend::arch::volta::register_extension_table(entries, n));
#endif
    return first;
#else
    return backend::not_implemented(
        "qwen4exp old-GPU extension: this build has no old-GPU backend registries (upstream profile)");
#endif
}

const Ops* extension_ops() {
#if defined(BASALT_TEGEL_OLDGPU)
    return &kOps();
#else
    return &empty_ops();
#endif
}

}  // namespace basalt::models::qwen4exp::backend_ext
