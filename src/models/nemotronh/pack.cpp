// src/models/nemotronh/pack.cpp - reads the nemotronh pack's meta section and validates the tensor table and experts.
#include "models/nemotronh/pack.hpp"

#include "basalt/artifact/gguf_reader.hpp"   // ggml_type_name, block_geometry

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <initializer_list>
#include <set>
#include <sstream>

namespace basalt::models::nemotronh {
namespace {

using core::Json;

double num_or(const Json* j, double d) { return j && j->is_number() ? j->num() : d; }

std::string shape_text(const std::vector<uint64_t>& s) {
    std::string out = "[";
    for (size_t i = 0; i < s.size(); ++i) out += (i ? ", " : "") + std::to_string(s[i]);
    return out + "]";
}

bool shape_is(const TensorRef& t, std::initializer_list<int64_t> want) {
    std::vector<uint64_t> got = t.shape;
    while (got.size() > want.size() && got.back() == 1) got.pop_back();
    if (got.size() != want.size()) return false;
    size_t i = 0;
    for (int64_t w : want) {
        if (w < 0 || got[i] != (uint64_t) w) return false;
        ++i;
    }
    return true;
}

// Expected payload bytes of a tensor from its type geometry and shape; 0 when the type is unknown or the shape is not
// whole blocks. Trailing singleton dims do not change the element count; dim0 must be whole blocks.
uint64_t payload_bytes_for(int type, const std::vector<uint64_t>& shape, std::string& why) {
    int be = 0, bb = 0;
    if (!block_geometry((uint32_t) type, be, bb) || be <= 0 || bb <= 0) {
        why = "unknown packed type " + std::to_string(type);
        return 0;
    }
    if (shape.empty() || shape[0] == 0) {
        why = "empty shape";
        return 0;
    }
    if (shape[0] % (uint64_t) be != 0) {
        why = "dim 0 " + std::to_string(shape[0]) + " is not whole blocks of " + ggml_type_name((uint32_t) type) +
              " (" + std::to_string(be) + " values)";
        return 0;
    }
    uint64_t elems = 1;
    for (uint64_t d : shape) {
        if (d == 0 || elems > (UINT64_MAX / d)) {
            why = "element count overflows";
            return 0;
        }
        elems *= d;
    }
    if (elems % (uint64_t) be != 0) {
        why = "element count is not whole blocks";
        return 0;
    }
    return elems / (uint64_t) be * (uint64_t) bb;
}

// "layer up_type down_type offset blob [up_type_v7]" lines after "# experts v5"; layers without experts are absent.
bool read_expert_layout(const core::ModelFile& file, const Geometry& g, std::vector<ExpertLayer>& out, std::string& err) {
    std::vector<uint8_t> text;
    if (!file.read("experts.layout", text, err)) return false;
    std::istringstream in(std::string(text.begin(), text.end()));
    std::string line;
    int version = 0;
    bool saw_header = false;
    out.assign((size_t) g.n_layers, ExpertLayer{});
    uint64_t expected_offset = 0;
    std::set<int> seen;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("# experts v", 0) == 0) {
            version = std::atoi(line.c_str() + 11);
            saw_header = true;
            if (version != 5 && version != 7) {
                err = "experts.layout: version " + std::to_string(version) + "; nemotronh reads v5 (up|down blobs)";
                return false;
            }
            continue;
        }
        if (line.empty() || line[0] == '#') continue;
        if (!saw_header) {
            err = "experts.layout: data line before the '# experts v5' header";
            return false;
        }
        std::istringstream ls(line);
        long long l = -1, up = 0, down = 0, up_extra = -1;
        unsigned long long off = 0, by = 0;
        if (!(ls >> l >> up >> down >> off >> by) || (version >= 7 && !(ls >> up_extra)) || l < 0 ||
            l >= g.n_layers || g.kind((int) l) != 'E') {
            err = "experts.layout: bad line '" + line + "' (expected layer up_type down_type offset blob)";
            return false;
        }
        if (version >= 7 && up_extra != up) {
            err = "experts.layout: layer " + std::to_string(l) + "'s two up types differ";
            return false;
        }
        if (!seen.insert((int) l).second) {
            err = "experts.layout: layer " + std::to_string(l) + " is listed twice";
            return false;
        }
        if (up <= 0 || down <= 0) {
            err = "experts.layout: layer " + std::to_string(l) + "'s expert types are not packed";
            return false;
        }
        const int H = g.n_embd, FF = g.n_ff_exp;
        std::string why;
        // up blob is [H][FF], down is [FF][H] (GGUF dim 0 innermost)
        const uint64_t up_bytes = payload_bytes_for((int) up, {(uint64_t) H, (uint64_t) FF}, why);
        if (up_bytes == 0) {
            err = "experts.layout: layer " + std::to_string(l) + " up " + ggml_type_name((uint32_t) up) + ": " + why;
            return false;
        }
        const uint64_t down_bytes = payload_bytes_for((int) down, {(uint64_t) FF, (uint64_t) H}, why);
        if (down_bytes == 0) {
            err = "experts.layout: layer " + std::to_string(l) + " down " + ggml_type_name((uint32_t) down) + ": " + why;
            return false;
        }
        if (by != up_bytes + down_bytes) {
            err = "experts.layout: layer " + std::to_string(l) + "'s blob is " + std::to_string(by) + " bytes; up " +
                  std::to_string(up_bytes) + " + down " + std::to_string(down_bytes) + " come to " +
                  std::to_string(up_bytes + down_bytes);
            return false;
        }
        if (off != expected_offset) {
            err = "experts.layout: layer " + std::to_string(l) + " starts at " + std::to_string(off) +
                  " inside experts, expected " + std::to_string(expected_offset);
            return false;
        }
        ExpertLayer e;
        e.up_type = (int) up;
        e.down_type = (int) down;
        e.offset = off;
        e.blob_bytes = by;
        e.up_bytes = up_bytes;
        e.down_bytes = down_bytes;
        e.listed = true;
        out[(size_t) l] = e;
        expected_offset += by * (uint64_t) g.n_expert;
    }
    if (g.moe_layers() > 0 && !saw_header) {
        err = "experts.layout: missing '# experts v5' header";
        return false;
    }
    for (int l = 0; l < g.n_layers; ++l) {
        const bool want = g.kind(l) == 'E';
        if (out[(size_t) l].listed != want) {
            err = "experts.layout: layer " + std::to_string(l) + " is kind '" + std::string(1, g.kind(l)) +
                  "' but the layout " + (want ? "does not list" : "lists") + " it";
            return false;
        }
    }
    return true;
}

}  // namespace

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    if (std::string e = parse_pack_geometry(meta, p.geo); !e.empty()) {
        err = path + ": " + e;
        return false;
    }
    const Geometry& g = p.geo;
    if (p.file.find("dense") == nullptr && p.file.find("gguf") == nullptr) {
        err = path + ": pack has neither a gguf nor a dense section";
        return false;
    }
    for (const char* side : {"mtp/dense", "mtp/experts", "mtp/dense.index", "vision/mmproj", "hc8"}) {
        if (p.file.find(side) != nullptr) {
            err = path + ": nemotronh packs carry no " + std::string(side) + " section";
            return false;
        }
    }
    // Tokenizer sections: the converted pack carries them; the server and C++ tokenizer load them without the GGUF.
    for (const char* tok : {"tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/token_type.json", "tokenizer/tokenizer.json"}) {
        if (p.file.find(tok) == nullptr) {
            err = path + ": pack lacks " + std::string(tok);
            return false;
        }
    }
    const Json* tj = meta.get("tensors");
    if (!tj || !tj->is_object()) {
        err = path + ": meta has no tensors object";
        return false;
    }
    // Every non-expert tensor, with its offset in the section the meta names (gguf for all of a GGUF-derived pack).
    for (const auto& [name, t] : tj->members) {
        TensorRef r;
        r.name = name;
        r.type = (int) num_or(t.get("type_id"), -1);
        if (r.type < 0) {
            err = path + ": meta.tensors['" + name + "'] has no type_id";
            return false;
        }
        const Json* sh = t.get("shape");
        if (!sh || !sh->is_array() || sh->items.empty()) {
            err = path + ": meta.tensors['" + name + "'] has no shape";
            return false;
        }
        for (const Json& d : sh->items) r.shape.push_back(d.u64());
        r.bytes = (uint64_t) num_or(t.get("bytes"), 0);
        r.section = "gguf";
        if (const Json* s = t.get("section"); s && s->is_string()) r.section = s->s;
        const core::ModelFile::Section* sec = p.file.find(r.section);
        if (!sec) {
            err = path + ": tensor " + name + " names a missing section " + r.section;
            return false;
        }
        const Json* off = t.get("offset");
        if (!off || !off->is_number() || off->neg || r.bytes == 0 || off->u64() > sec->bytes ||
            r.bytes > sec->bytes - off->u64()) {
            err = path + ": tensor " + name + " lies outside its " + r.section + " section";
            return false;
        }
        r.offset = sec->offset + off->u64();
        std::string why;
        const uint64_t want_bytes = payload_bytes_for(r.type, r.shape, why);
        if (want_bytes == 0) {
            err = path + ": tensor " + name + " is " + ggml_type_name((uint32_t) r.type) + " " + shape_text(r.shape) + ": " + why;
            return false;
        }
        if (r.bytes != want_bytes) {
            err = path + ": tensor " + name + " records " + std::to_string(r.bytes) + " bytes; its type and shape come to " +
                  std::to_string(want_bytes);
            return false;
        }
        p.tensors.emplace(name, std::move(r));
    }
    // Expected tensor names, shapes and types: exactly the converter's per-layer plan for this geometry.
    std::set<std::string> expected;
    auto need = [&](const std::string& name, std::initializer_list<int64_t> shape, int f32_only, int type_a, int type_b,
                    bool need_f32) -> bool {
        expected.insert(name);
        const TensorRef* t = p.find(name);
        if (!t) {
            err = path + ": pack lacks tensor " + name;
            return false;
        }
        if (!shape_is(*t, shape)) {
            err = path + ": tensor " + name + " has shape " + shape_text(t->shape) + "; expected " + shape_text(
                      std::vector<uint64_t>(shape.begin(), shape.end()));
            return false;
        }
        if (need_f32 && t->type != 0) {
            err = path + ": tensor " + name + " is " + ggml_type_name((uint32_t) t->type) + "; expected F32";
            return false;
        }
        if (type_a >= 0 && t->type != type_a && t->type != type_b) {
            err = path + ": tensor " + name + " is " + ggml_type_name((uint32_t) t->type) + "; expected " +
                  ggml_type_name((uint32_t) type_a) + (type_b >= 0 ? std::string(" or ") + ggml_type_name((uint32_t) type_b) : std::string());
            return false;
        }
        (void) f32_only;
        return true;
    };
    const int H = g.n_embd, V = g.n_vocab;
    if (!need("token_embd.weight", {H, V}, -1, -1, -1, false) ||
        !need("output.weight", {H, V}, -1, -1, -1, false) ||
        !need("output_norm.weight", {H}, -1, -1, -1, true))
        return false;
    const int IN = g.in_proj_width();
    for (int l = 0; l < g.n_layers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        if (!need(b + "attn_norm.weight", {H}, -1, -1, -1, true)) return false;
        const char k = g.kind(l);
        if (k == 'M') {
            if (!need(b + "ssm_in.weight", {H, IN}, -1, -1, -1, false) ||
                !need(b + "ssm_out.weight", {g.ssm_inner, H}, -1, -1, -1, false) ||
                !need(b + "ssm_conv1d.weight", {g.ssm_conv, g.conv_dim()}, -1, -1, -1, true) ||
                !need(b + "ssm_conv1d.bias", {g.conv_dim()}, -1, -1, -1, true) ||
                !need(b + "ssm_a", {1, g.ssm_heads}, -1, -1, -1, true) ||
                !need(b + "ssm_d", {1, g.ssm_heads}, -1, -1, -1, true) ||
                !need(b + "ssm_dt.bias", {g.ssm_heads}, -1, -1, -1, true) ||
                !need(b + "ssm_norm.weight", {g.ssm_group_size(), g.ssm_groups}, -1, -1, -1, true))
                return false;
        } else if (k == '*') {
            const int Q = g.n_head * g.head_dim, KV = g.n_head_kv * g.head_dim;
            if (!need(b + "attn_q.weight", {H, Q}, -1, -1, -1, false) ||
                !need(b + "attn_k.weight", {H, KV}, -1, -1, -1, false) ||
                !need(b + "attn_v.weight", {H, KV}, -1, -1, -1, false) ||
                !need(b + "attn_output.weight", {Q, H}, -1, -1, -1, false))
                return false;
        } else if (k == '-') {
            const int FF = g.feed_forward[(size_t) l];
            if (!need(b + "ffn_up.weight", {H, FF}, -1, -1, -1, false) ||
                !need(b + "ffn_down.weight", {FF, H}, -1, -1, -1, false))
                return false;
        } else if (k == 'E') {
            if (!need(b + "ffn_gate_inp.weight", {H, g.n_expert}, -1, 0, 30, false) ||
                !need(b + "exp_probs_b.bias", {g.n_expert}, -1, -1, -1, true))
                return false;
            if (g.n_shared > 0) {
                if (!need(b + "ffn_up_shexp.weight", {H, g.n_ff_shexp}, -1, -1, -1, false) ||
                    !need(b + "ffn_down_shexp.weight", {g.n_ff_shexp, H}, -1, -1, -1, false))
                    return false;
            }
            if (g.latent > 0) {
                if (!need(b + "ffn_latent_down.weight", {H, g.latent}, -1, -1, -1, false) ||
                    !need(b + "ffn_latent_up.weight", {g.latent, H}, -1, -1, -1, false))
                    return false;
            }
        }
    }
    for (const char* forbidden : {"ffn_gate_exps.weight", "ffn_gate_shexp.weight", "attn_q_norm.weight", "attn_k_norm.weight"}) {
        for (int l = 0; l < g.n_layers; ++l) {
            const std::string name = "blk." + std::to_string(l) + "." + forbidden;
            if (p.find(name)) {
                err = path + ": tensor " + name + " is not supported by nemotronh (gateless ReLU^2 experts and NoPE "
                      "attention without q/k norm)";
                return false;
            }
        }
    }
    for (const char* forbidden : {"ffn_gate.weight"}) {
        for (int l = 0; l < g.n_layers; ++l) {
            const std::string name = "blk." + std::to_string(l) + "." + forbidden;
            if (p.find(name)) {
                err = path + ": tensor " + name + " is not supported by nemotronh (dense MLP is up/down ReLU^2)";
                return false;
            }
        }
    }
    for (const auto& [name, t] : p.tensors) {
        if (!expected.count(name)) {
            err = path + ": pack carries tensor " + name + " which nemotronh's tensor layout does not include";
            return false;
        }
    }
    // Routed experts: ungated [up | down] blobs in experts.layout v5, only on MoE layers.
    if (g.moe_layers() > 0) {
        p.experts_range = p.file.range("experts");
        if (p.experts_range.empty()) {
            err = path + ": the model has MoE layers but the pack has no experts section";
            return false;
        }
        if (!read_expert_layout(p.file, g, p.experts, err)) {
            err = path + ": " + err;
            return false;
        }
        uint64_t total = 0;
        for (const ExpertLayer& e : p.experts)
            if (e.listed) total += e.blob_bytes * (uint64_t) g.n_expert;
        if (p.experts_range.bytes != total) {
            err = path + ": the experts section is " + std::to_string(p.experts_range.bytes) +
                  " bytes; experts.layout accounts for " + std::to_string(total);
            return false;
        }
    } else {
        p.experts.assign((size_t) g.n_layers, ExpertLayer{});
        if (p.file.find("experts") != nullptr && p.file.find("experts.layout") != nullptr) {
            err = path + ": a dense pack carries an experts section; this model expects expert-bundled packs to use "
                  "nemotron_h_moe";
            return false;
        }
    }
    return true;
}

}  // namespace basalt::models::nemotronh
