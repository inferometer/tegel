// src/oldgpu/expert_product.cpp - see expert_product.hpp.
#include "oldgpu/expert_product.hpp"

#include "backend/common/cpu_expert_run.hpp"

#include <algorithm>

namespace basalt::oldgpu {

size_t ExpertShape::largest(bool with_tail) const {
    size_t most = 0;
    for (const ExpertLayer& l : layers) most = std::max(most, l.bytes + (with_tail ? l.tail : 0));
    return most;
}

bool ExpertModel::run_cpu(const Host& h, backend::ActivationKind activation, float cap, const char* who, std::string& err) const {
    constexpr int kRows = 256;
    const ExpertLayer& l = shape_.layers[static_cast<size_t>(h.layer)];
    const size_t k = static_cast<size_t>(shape_.n_used);
    thread_local std::vector<float> ones;
    ones.resize(kRows * k, 1.0f);
    backend::CpuExpertPlan p;
    p.n_embd = shape_.n_in, p.n_ff = shape_.n_ff, p.n_expert = h.count;
    p.gate_up_fmt = backend::quant_format_from_type(static_cast<uint16_t>(l.up_type)), p.down_fmt = backend::quant_format_from_type(static_cast<uint16_t>(l.down_type));
    p.up_weights = h.base + l.up_at;
    p.down_weights = h.base + l.down_at;
    p.up_expert_stride = p.down_expert_stride = static_cast<int64_t>(h.stride);
    if (shape_.gated) p.gate_weights = h.base, p.gate_expert_stride = p.up_expert_stride;
    p.gated = shape_.gated, p.flags = static_cast<uint32_t>(activation), p.relu2_cap = cap;
    for (int r = 0; r < h.rows; r += kRows) {
        const size_t at = static_cast<size_t>(r) * k;
        backend::CpuExpertArgs a;
        a.plan = &p;
        a.rows = std::min(kRows, h.rows - r);
        a.ids = h.place + at;
        if (std::all_of(a.ids, a.ids + static_cast<size_t>(a.rows) * k, [](int32_t i) { return i < 0; })) continue;
        a.x = h.x + static_cast<size_t>(r) * static_cast<size_t>(shape_.n_in);
        a.slot_out = h.out + at * static_cast<size_t>(shape_.n_in);
        a.weights = ones.data();
        a.top_k = shape_.n_used;
        if (const backend::Result res = backend::common::run_cpu_expert(a, who); !res.ok()) {
            err = "the CPU's experts: " + res.message;
            return false;
        }
    }
    return true;
}

}  // namespace basalt::oldgpu
