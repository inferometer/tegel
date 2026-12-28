// src/oldgpu/row_types.hpp - the types of an expert's rows that row_experts.hpp reads, for host code too.
#pragma once

#include "basalt/backend/types.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

/// X(name) for each, a QuantFormat. The kernels of the second list are a module of their own.
#define OLDGPU_PLAIN_ROW_FORMATS(X) \
    X(Q8_0) X(Q2_K) X(Q3_K) X(Q4_K) X(Q5_K) X(Q6_K) X(Q4_0) X(Q4_1) X(Q5_0) X(Q5_1) \
    X(IQ2_XXS) X(IQ2_XS) X(IQ2_S) X(IQ3_XXS) X(IQ3_S) X(IQ4_NL) X(IQ4_XS) X(Q2_0) \
    X(IQ1_S) X(IQ1_M) X(F32) X(F16) X(BF16)
#define OLDGPU_FP_ROW_FORMATS(X) X(NVFP4) X(MXFP4) X(MXFP8)
#define OLDGPU_ROW_FORMATS(X) OLDGPU_PLAIN_ROW_FORMATS(X) OLDGPU_FP_ROW_FORMATS(X)

namespace basalt::oldgpu {

/// What row_experts does not read of experts of these ggml types, by its side of the expert; empty when it reads them.
/// NVFP4 goes with itself only, in gated experts. `gate_type`: of a gated expert's gate rows, -1: up_type.
inline std::string experts_refused(int up_type, int down_type, bool gated, int gate_type = -1) {
    using backend::QuantFormat;
    const auto format = [](int type) { return type < 0 || type > 65535 ? QuantFormat::Unknown : backend::quant_format_from_type(static_cast<uint16_t>(type)); };
    const auto read = [&](int type) {
        switch (format(type)) {
#define KNOWN(F) case QuantFormat::F:
            OLDGPU_ROW_FORMATS(KNOWN)
#undef KNOWN
            return true;
            default: return false;
        }
    };
    if (gate_type < 0) gate_type = up_type;
    const bool up = read(up_type) && read(gate_type), down = read(down_type), nvfp4 = format(up_type) == QuantFormat::NVFP4;
    if (up && down && nvfp4 == (format(down_type) == QuantFormat::NVFP4) && nvfp4 == (format(gate_type) == QuantFormat::NVFP4) && (gated || !nvfp4)) return {};
    const auto in = [&](int type) { return " in " + (format(type) == QuantFormat::Unknown ? "ggml type " + std::to_string(type) : std::string(backend::quant_format_name(format(type)))); };
    const std::string ups = gate_type != up_type ? "gate rows" + in(gate_type) + " and up rows" + in(up_type) : (gated ? "gate and up rows" : "ungated up rows") + in(up_type), downs = "down rows" + in(down_type);
    return (up && !down ? downs : down && !up ? ups : ups + " with " + downs) + " are not supported";
}

/// The types row_experts reads, by name: the gate, up and down rows of one gated expert may each have any type of the same group.
inline std::vector<std::vector<std::string>> expert_type_groups() {
    using backend::QuantFormat;
    std::vector<std::pair<int, std::vector<std::string>>> groups;   // a group's first type, for the comparison
    const auto add = [&](int type, const char* name) {
        for (auto& g : groups)
            if (experts_refused(g.first, type, true).empty()) return g.second.push_back(name);
        groups.push_back({type, {name}});
    };
#define ADD(F) add(static_cast<int>(QuantFormat::F), #F);
    OLDGPU_ROW_FORMATS(ADD)
#undef ADD
    std::vector<std::vector<std::string>> out;
    for (auto& g : groups) out.push_back(std::move(g.second));
    return out;
}

}  // namespace basalt::oldgpu
