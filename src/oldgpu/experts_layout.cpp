// src/oldgpu/experts_layout.cpp - see experts_layout.hpp.
#include "oldgpu/experts_layout.hpp"

#include "backend/common/lowbit_geometry.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "oldgpu/row_experts.hpp"
#include "oldgpu/row_types.hpp"

#include <sstream>
#include <vector>

namespace basalt::oldgpu {

namespace {

/// The layer's place in an expert and its bytes checked; `why` continues "layer N's ".
bool layer_of(const ExpertShape& s, int up_type, int down_type, int gate_type, uint64_t file_at, uint64_t blob_bytes, ExpertLayer& out, std::string& why) {
    if (gate_type == up_type || !s.gated) gate_type = -1;
    if (why = experts_refused(up_type, down_type, s.gated, gate_type); !why.empty()) return false;
    const auto whole = [](int type, int cols) {
        const int elems = backend::lowbit::block_elems(backend::quant_format_from_type(static_cast<uint16_t>(type)));
        return elems <= 0 || cols % elems == 0;   // a type without blocks of a fixed count is left to the byte count below
    };
    if (!whole(up_type, s.n_in) || !whole(down_type, s.n_ff) || (gate_type >= 0 && !whole(gate_type, s.n_in)))
        return why = "experts have rows of " + std::to_string(s.n_in) + " and " + std::to_string(s.n_ff) + " values, which are not whole blocks of their types", false;
    const uint64_t up = prefill::mmq::matrix_bytes(up_type, s.n_ff, s.n_in), down = prefill::mmq::matrix_bytes(down_type, s.n_in, s.n_ff);
    const uint64_t gate = !s.gated ? 0 : gate_type < 0 ? up : prefill::mmq::matrix_bytes(gate_type, s.n_ff, s.n_in);
    const uint64_t want = gate + up + down + scale_tail(up_type, down_type);
    if (up == 0 || down == 0 || (s.gated && gate == 0) || blob_bytes != want) return why = "experts have " + std::to_string(blob_bytes) + " bytes; their matrices take " + std::to_string(want), false;
    out.up_type = up_type, out.down_type = down_type;
    out.file_at = file_at, out.bytes = static_cast<size_t>(blob_bytes);
    out.up_at = static_cast<size_t>(gate), out.down_at = out.up_at + static_cast<size_t>(up);
    out.gate_type = gate_type;
    out.tail = prefill::mmq::read_past_bytes(down_type, s.n_ff);
    return true;
}

}  // namespace

bool add_expert_layer(ExpertShape& shape, int number, int up_type, int down_type, uint64_t file_at, uint64_t blob_bytes, std::string& err, int gate_type) {
    ExpertLayer l;
    std::string why;
    if (shape.n_in < 1 || shape.n_ff < 1) return err = "layer " + std::to_string(number) + "'s experts have no widths to check them by", false;
    if (!layer_of(shape, up_type, down_type, gate_type, file_at, blob_bytes, l, why)) return err = "layer " + std::to_string(number) + "'s " + why, false;
    shape.layers.push_back(l);
    return true;
}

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
        if (std::string why; !layer_of(out, static_cast<int>(gu), static_cast<int>(dt), -1, off, by, out.layers[static_cast<size_t>(l)], why)) return fail(layer + "'s " + why);
        if (off + static_cast<uint64_t>(ask.n_expert) * by > ask.section_bytes) return fail(layer + " reaches past the section's " + std::to_string(ask.section_bytes) + " bytes");
        seen[static_cast<size_t>(l)] = true;
    }
    for (int l = 0; l < ask.layers; ++l)
        if (!seen[static_cast<size_t>(l)]) return fail("no experts for layer " + std::to_string(l));
    return true;
}

}  // namespace basalt::oldgpu
