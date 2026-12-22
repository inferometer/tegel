// src/models/qwen4exp/backend_ext.cpp - Qwen4 old-GPU extension table metadata, required-op mask and registration.
//
// The extension ABI is include/basalt/models/qwen4exp/backend_ext.hpp.  No backend implements Qwen4 ops yet, so
// kOps is all-null and register_extensions() refuses with NotImplemented instead of advertising an empty table
// (the planner's diagnostics then say "no qwen4exp extension v1 registered" and name every missing op).  Once
// archived backends implement ops in this table, registration goes through their ext_<arch> registries exactly as
// src/models/qwen35/backend_ext.cpp does.
#include "basalt/models/qwen4exp/backend_ext.hpp"

#include "basalt/backend/ext.hpp"

#if defined(BASALT_INFERRUM_OLDGPU)
#if defined(BASALT_INFERRUM_PROFILE_LEGACY)
#include "backend/arch/ampere/ext_ampere.hpp"
#include "backend/arch/pascal/ext_pascal.hpp"
#include "backend/arch/turing/ext_turing.hpp"
#include "backend/arch/volta/ext_volta.hpp"
#elif defined(BASALT_INFERRUM_PROFILE_MODERN)
#include "backend/arch/ampere/ext_ampere.hpp"
#include "backend/arch/turing/ext_turing.hpp"
#endif
#endif

#include <cstddef>
#include <string>

namespace basalt::models::qwen4exp::backend_ext {
namespace {

// All function pointers stay null until a backend implements them (see the header's Ops comments).  The table
// itself is process-lifetime static data so registration never holds a dangling pointer.
const Ops kOps{};

}  // namespace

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
    return mask;
}

uint32_t required_ops(const Geometry& geometry) {
    uint32_t mask = kAllOps;
    if (!geometry.has_ple) mask &= ~op_bit(OpBit::PleBlock);
    if (!geometry.has_experts()) mask &= ~op_bit(OpBit::SharedExpertGated);
    return mask;
}

backend::Result register_extensions() {
#if defined(BASALT_INFERRUM_OLDGPU)
    if (implemented_ops(&kOps) == 0) {
        return backend::not_implemented(
            "qwen4exp old-GPU extension v1 has no implemented ops yet (table is all-null; refusing to register "
            "an unusable extension; see include/basalt/models/qwen4exp/backend_ext.hpp)");
    }
    const backend::ExtensionEntry entries[] = {{"qwen4exp", kVersion, &kOps}};
    constexpr std::size_t n = sizeof(entries) / sizeof(entries[0]);
    backend::Result first;
    auto keep = [&](const backend::Result& r) {
        if (!r.ok() && first.ok()) first = r;
    };
    keep(backend::arch::ampere::register_extension_table(entries, n));
    keep(backend::arch::turing::register_extension_table(entries, n));
#if defined(BASALT_INFERRUM_PROFILE_LEGACY)
    keep(backend::arch::pascal::register_extension_table(entries, n));
    keep(backend::arch::volta::register_extension_table(entries, n));
#endif
    return first;
#else
    return backend::not_implemented(
        "qwen4exp old-GPU extension: this build has no old-GPU backend registries (upstream profile)");
#endif
}

const Ops* extension_ops() { return &kOps; }

}  // namespace basalt::models::qwen4exp::backend_ext
