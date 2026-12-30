// src/oldgpu/block_pack.cpp - see block_pack.hpp.
#include "oldgpu/block_pack.hpp"
#include "oldgpu/gqa.hpp"

#include "basalt/backend/types.hpp"

#include <algorithm>
#include <climits>
#include <utility>

namespace basalt::oldgpu {
namespace {

using backend::QuantFormat;

/// The drafter's name of a tensor of the section; empty: not one it reads.
std::string known_as(const std::string& name) {
    static const std::pair<const char*, const char*> kWhole[] = {
        {"fc.weight", "fc.weight"},
        {"hidden_norm.weight", "hidden_norm.weight"},
        {"norm.weight", "norm.weight"},
        {"candidate_selector.hidden_projection.weight", "selector.hidden.weight"},
        {"candidate_selector.predecessor_codebook", "selector.pred"},
        {"candidate_selector.successor_codebook", "selector.succ"},
    };
    static const std::pair<const char*, const char*> kLayer[] = {
        {"self_attn.q_proj.weight", "attn_q.weight"},
        {"self_attn.k_proj.weight", "attn_k.weight"},
        {"self_attn.v_proj.weight", "attn_v.weight"},
        {"self_attn.o_proj.weight", "attn_output.weight"},
        {"self_attn.q_norm.weight", "attn_q_norm.weight"},
        {"self_attn.k_norm.weight", "attn_k_norm.weight"},
        {"mlp.gate_proj.weight", "ffn_gate.weight"},
        {"mlp.up_proj.weight", "ffn_up.weight"},
        {"mlp.down_proj.weight", "ffn_down.weight"},
        {"attention_conv.kernel_projection.weight", "attn_conv.weight"},
        {"attention_conv.base_kernel", "attn_conv.base"},
        {"mlp_conv.kernel_projection.weight", "ffn_conv.weight"},
        {"mlp_conv.base_kernel", "ffn_conv.base"},
        {"input_layernorm.weight", "attn_norm.weight"},
        {"post_attention_layernorm.weight", "post_attention_norm.weight"},
    };
    for (const auto& [theirs, ours] : kWhole)
        if (name == theirs) return ours;
    if (name.rfind("layers.", 0) != 0) return {};
    const size_t dot = name.find('.', 7);
    if (dot == std::string::npos) return {};
    for (const auto& [theirs, ours] : kLayer)
        if (name.compare(dot + 1, std::string::npos, theirs) == 0) return "blk." + name.substr(7, dot - 7) + "." + ours;
    return {};
}

bool whole(const core::Json* v, int& out) {
    if (v == nullptr || v->type != core::Json::Type::Int || v->neg || v->u > static_cast<uint64_t>(INT_MAX)) return false;
    out = static_cast<int>(v->u);
    return true;
}

}  // namespace

bool BlockPack::open(const core::Json& meta, const uint8_t* section, uint64_t bytes, int64_t n_layers, int64_t n_embd, int64_t n_vocab, std::string& err, bool readouts) {
    const core::Json* d = meta.get("dflash2");
    const core::Json* tensors = d != nullptr ? d->get("tensors") : nullptr;
    const core::Json* targets = d != nullptr ? d->get("target_layers") : nullptr;
    const core::Json *theta = d != nullptr ? d->get("rope_theta") : nullptr, *eps = d != nullptr ? d->get("eps") : nullptr, *causal = d != nullptr ? d->get("causal") : nullptr;
    const core::Json* mode = d != nullptr ? d->get("tap_mode") : nullptr;
    Dflash2Shape& s = shape_;
    if (tensors == nullptr || !tensors->is_object() || targets == nullptr || !targets->is_array() || targets->count != targets->items.size() || theta == nullptr ||
        !theta->is_number() || eps == nullptr || !eps->is_number() || causal == nullptr || !whole(d->get("layers"), s.layers) || !whole(d->get("block"), s.block) ||
        !whole(d->get("mask_token_id"), s.mask_id) || !whole(d->get("window"), s.window) || !whole(d->get("heads"), s.n_head) || !whole(d->get("kv_heads"), s.n_kv) ||
        !whole(d->get("head_dim"), s.hd) || !whole(d->get("ff"), s.n_ff) || !whole(d->get("conv_group"), s.conv_group) || !whole(d->get("rank"), s.rank) ||
        !whole(d->get("top_k"), s.top_k))
        return err = "meta.dflash2 lacks a setting or its tensor table", false;
    s.rope_base = static_cast<float>(theta->num()), s.eps = static_cast<float>(eps->num()), s.causal = causal->b;
    s.width = static_cast<int>(n_embd), s.vocab = static_cast<int>(n_vocab), s.taps = static_cast<int>(targets->items.size());
    if (s.block < 2 || s.block > 16 || s.layers < 1 || s.n_kv < 1 || s.n_head % s.n_kv != 0 || s.conv_group < 1 || n_embd % s.conv_group != 0 || s.top_k < 1 ||
        s.window < 1 || s.taps < 1 || s.taps > 32 || s.mask_id >= n_vocab)
        return err = "a drafter of a shape this runtime does not run", false;
    const int group = s.n_head / s.n_kv;
    if (s.hd != gqa::kDim || (group != 4 && group != 8 && group != 16))   // the attention kernels are written for these
        return err = "a drafter with heads of " + std::to_string(s.hd) + " values, " + std::to_string(group) + " to a key head: this runtime has 128 values and 4, 8 or 16", false;
    if (readouts != (mode != nullptr && mode->is_string() && mode->s == "readout")) return err = "a drafter made for another kind of model: its target layers' rows are taken elsewhere", false;
    layers_.clear();
    for (const core::Json& t : targets->items) {
        int layer = 0;
        if (!whole(&t, layer) || layer > n_layers || (!readouts && layer + 1 >= n_layers)) return err = "a target layer outside the model", false;
        if (!readouts) ++layer;   // the layer after a target reads the rows it left
        if (!layers_.empty() && layer <= layers_.back()) return err = "the drafter's target layers are not in rising order", false;
        layers_.push_back(layer);
    }
    records_.clear();
    for (const auto& [name, t] : tensors->members) {
        const std::string ours = known_as(name);
        const core::Json *at = t.get("offset"), *n = t.get("bytes"), *type = t.get("type"), *scale = t.get("scale");
        if (ours.empty()) continue;
        if (at == nullptr || n == nullptr || at->type != core::Json::Type::Int || n->type != core::Json::Type::Int || at->u > bytes || n->u > bytes - at->u)
            return err = name + " lies outside the section", false;
        const std::string kind = type != nullptr && type->is_string() ? type->s : "BF16";
        Record r;
        r.type = static_cast<int>(kind == "BF16" ? QuantFormat::BF16 : kind == "Q8_0" ? QuantFormat::Q8_0 : kind == "NVFP4_PLANES" ? QuantFormat::NVFP4_PLANES : QuantFormat::Unknown);
        if (r.type == static_cast<int>(QuantFormat::Unknown)) return err = name + " is stored as " + kind, false;
        r.at = section + at->u, r.bytes = n->u;
        r.scaled = scale != nullptr && scale->is_number();
        if (r.scaled) r.scale = static_cast<float>(scale->num());
        records_[ours] = r;
    }
    return true;
}

uint64_t BlockPack::host_bytes(const std::string& path) {
    core::ModelFile file;
    std::string err;
    if (!file.open(path, err) || !file.load_meta(err)) return 0;
    const core::Json* d = file.meta().get("dflash2");
    const core::Json* tensors = d != nullptr ? d->get("tensors") : nullptr;
    uint64_t bytes = 0;
    for (const char* name : {"candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"})
        if (const core::Json* t = tensors != nullptr ? tensors->get(name) : nullptr; t != nullptr && t->get("bytes") != nullptr) bytes += t->get("bytes")->u64();
    return std::min(bytes, file.file_bytes());
}

Tensors BlockPack::tensors() const {
    return [this](const std::string& name, PackTensor& out) {
        constexpr int kF32 = static_cast<int>(QuantFormat::F32);
        if (const auto r = records_.find(name); r != records_.end()) return out = {r->second.type, r->second.at, r->second.bytes}, true;
        if (!name.ends_with(".scale")) return false;   // a matrix's scale lies in its record
        const auto r = records_.find(name.substr(0, name.size() - 6) + ".weight");
        if (r == records_.end() || !r->second.scaled) return false;
        return out = {kF32, reinterpret_cast<const uint8_t*>(&r->second.scale), sizeof(float)}, true;
    };
}

}  // namespace basalt::oldgpu
