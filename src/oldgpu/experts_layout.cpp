// src/oldgpu/experts_layout.cpp - see experts_layout.hpp.
#include "oldgpu/experts_layout.hpp"

#include "backend/common/cpu_expert_quant.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "oldgpu/row_experts.hpp"
#include "oldgpu/row_types.hpp"

#include <sstream>
#include <vector>

namespace basalt::oldgpu {

bool read_experts_layout(const std::string& text, const LayoutAsk& ask, ExpertShape& out, std::string& err) {
    const auto fail = [&](const std::string& why) { return err = "experts.layout: " + why, false; };
    if (ask.layers < 1 || ask.n_in < 1 || ask.n_ff < 1 || ask.n_expert < 1 || ask.n_used < 1) return fail("no layers or widths to read it for");
    out = {};
    out.n_in = ask.n_in, out.n_ff = ask.n_ff, out.n_expert = ask.n_expert, out.n_used = ask.n_used, out.gated = ask.gated;
    out.layers.assign(static_cast<size_t>(ask.layers), ExpertLayer{});
    std::vector<bool> seen(static_cast<size_t>(ask.layers), false);
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        long long l = 0, gu = 0, dt = 0, up = -1;
        unsigned long long off = 0, by = 0;
        if (!(ls >> l >> gu >> dt >> off >> by) || gu < 0 || dt < 0 || by == 0) return fail("bad line '" + line + "' (layer gu_type d_type offset blob_bytes)");
        if (!(ls >> up)) up = gu;
        const std::string layer = "layer " + std::to_string(l);
        if (l < 0 || l >= ask.layers) return fail(layer + " is not one of the " + std::to_string(ask.layers) + " layers with experts");
        if (seen[static_cast<size_t>(l)]) return fail(layer + " is listed twice");
        if (up != gu) return fail(layer + "'s gate and up rows have two types (" + std::to_string(gu) + ", " + std::to_string(up) + "): the tier holds one for both");
        if (const std::string why = experts_refused(static_cast<int>(gu), static_cast<int>(dt), ask.gated); !why.empty()) return fail(layer + "'s " + why);
        const auto row_bytes = [](long long type, int cols) { return backend::common::cpu_detail::format_row_bytes(backend::quant_format_from_type(static_cast<uint16_t>(type)), cols); };
        const int64_t up_row = row_bytes(gu, ask.n_in), down_row = row_bytes(dt, ask.n_ff);
        if (up_row <= 0 || down_row <= 0) return fail(layer + ": rows of " + std::to_string(ask.n_in) + " and " + std::to_string(ask.n_ff) + " values are not whole blocks of its types");
        const uint64_t one = static_cast<uint64_t>(ask.n_ff) * static_cast<uint64_t>(up_row);
        const uint64_t want = one * (ask.gated ? 2 : 1) + static_cast<uint64_t>(ask.n_in) * static_cast<uint64_t>(down_row) + scale_tail(static_cast<int>(gu), static_cast<int>(dt));
        if (by != want) return fail(layer + "'s experts have " + std::to_string(by) + " bytes; their matrices take " + std::to_string(want));
        if (off + static_cast<uint64_t>(ask.n_expert) * by > ask.section_bytes) return fail(layer + " reaches past the section's " + std::to_string(ask.section_bytes) + " bytes");
        ExpertLayer& e = out.layers[static_cast<size_t>(l)];
        e.up_type = static_cast<int>(gu), e.down_type = static_cast<int>(dt);
        e.file_at = off, e.bytes = static_cast<size_t>(by);
        e.up_at = ask.gated ? static_cast<size_t>(one) : 0, e.down_at = e.up_at + static_cast<size_t>(one);
        e.tail = prefill::mmq::read_past_bytes(e.down_type, ask.n_ff);
        seen[static_cast<size_t>(l)] = true;
    }
    for (int l = 0; l < ask.layers; ++l)
        if (!seen[static_cast<size_t>(l)]) return fail("no experts for layer " + std::to_string(l));
    return true;
}

}  // namespace basalt::oldgpu
