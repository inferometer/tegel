// src/models/nemotronh/meta.hpp - what a Nemotron-H / Nemotron Cascade 3 file's metadata says about the model: free of
// the runtime, so a CPU test can check it without linking the model.
//
// The metadata keeps llama.cpp's GGUF prefixes, `nemotron_h_moe.` for the mixture-of-experts releases (Cascade 3 30B-A3B,
// Nemotron 3 Nano / Super) and `nemotron_h.` for the dense hybrid; the converter also accepts the `nemotronh` alias.
// Every layer is one of M (Mamba-2), * (NoPE GQA attention), E (gateless ReLU^2 MoE) or - (dense ReLU^2 MLP). The
// derived `meta.geometry`, `meta.mamba`, `meta.attention`, `meta.router`, `meta.experts` and `meta.activation` sections
// of a .basalt pack are checked against the same rules (tools/convert/arch/nemotronh.py), so a pack whose sections
// disagree is refused instead of running with the wrong math.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/model/adapter.hpp"

#include <cmath>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::nemotronh {

inline constexpr const char* kArch = "nemotronh";             ///< Basalt model id, the pack's meta.arch
inline constexpr const char* kGgufArchMoe = "nemotron_h_moe";  ///< GGUF architecture of the MoE releases
inline constexpr const char* kGgufArchDense = "nemotron_h";    ///< GGUF architecture of the dense releases
/// Nemotron-Labs Cascade 3's 52 blocks: 23 Mamba-2, 23 MoE and 6 NoPE attention layers.
inline constexpr const char* kCascade3Pattern = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";
inline constexpr const char* kCascade3Model = "Nemotron-Labs-Cascade-3-30B-A3B";

/// The model geometry and the routing/mixer semantics the loader must honour.
struct Geometry {
    std::string source_arch;             ///< general.architecture in gguf_kv (nemotron_h_moe or nemotron_h)
    int n_layers = 0;
    int n_embd = 0, n_vocab = 0;
    int64_t context_length = 0;
    float rms_eps = 1e-5f;
    std::string kinds;                   ///< one letter a layer: M, * E or -
    std::vector<int> head_count;         ///< per layer; 0 on non-attention layers
    std::vector<int> head_count_kv;      ///< per layer; 0 on non-attention layers
    std::vector<int> feed_forward;       ///< per layer; 0 on Mamba layers
    // Attention (uniform across the attention layers of the pack)
    int n_head = 0, n_head_kv = 0, head_dim = 0;
    // Mamba-2 (no time-step clamp; dt = softplus(dt_raw + dt_bias))
    int ssm_conv = 0, ssm_state = 0, ssm_groups = 0, ssm_inner = 0, ssm_heads = 0;
    // Routed and shared experts
    int n_expert = 0, n_used = 0, n_ff_exp = 0, n_shared = 0, n_ff_shexp = 0, latent = 0;
    bool expert_norm = true;
    float expert_scale = 1.0f;
    int group_count = 1, group_used = 1;
    bool router_sigmoid = true, router_bias_after_score = true;
    bool experts_gated = false, experts_relu2 = true;
    // Tokenizer metadata
    std::string tokenizer_pre = "pixtral";   ///< normalized pre-tokenizer name (pixtral; source may say tekken)
    bool ignore_merges = true;

    int count(char kind) const {
        int n = 0;
        for (char c : kinds) n += c == kind;
        return n;
    }
    int mamba_layers() const { return count('M'); }
    int attention_layers() const { return count('*'); }
    int moe_layers() const { return count('E'); }
    int dense_layers() const { return count('-'); }
    char kind(int layer) const { return layer >= 0 && layer < (int) kinds.size() ? kinds[(size_t) layer] : '?'; }
    int ssm_head_dim() const { return ssm_heads > 0 ? ssm_inner / ssm_heads : 0; }
    int ssm_group_size() const { return ssm_groups > 0 ? ssm_inner / ssm_groups : 0; }
    int conv_dim() const { return ssm_inner + 2 * ssm_groups * ssm_state; }
    int xbc_width() const { return conv_dim(); }
    int in_proj_width() const { return 2 * ssm_inner + 2 * ssm_groups * ssm_state + ssm_heads; }
    int expert_width() const { return latent > 0 ? latent : n_embd; }
    float attention_scale() const { return head_dim > 0 ? 1.0f / std::sqrt((float) head_dim) : 0.0f; }
    /// Per-layer F32 Mamba state: the scan [heads][head_dim][state] plus the conv history [(conv-1)][conv_dim].
    int64_t mamba_layer_state_bytes() const {
        return ((int64_t) ssm_heads * ssm_head_dim() * ssm_state + (int64_t) (ssm_conv > 0 ? ssm_conv - 1 : 0) * conv_dim()) * 4;
    }
    int64_t mamba_state_bytes() const { return (int64_t) mamba_layers() * mamba_layer_state_bytes(); }
    /// FP16 KV per token across all attention layers: K and V, n_kv heads of head_dim values.
    int64_t kv_bytes_per_token_fp16() const {
        return (int64_t) attention_layers() * 2 * n_head_kv * head_dim * 2;
    }
};

namespace detail {

inline bool string_arch(const std::string& a) {
    return a == kGgufArchMoe || a == kGgufArchDense || a == kArch;
}

inline bool is_pixtral_pre(const std::string& pre) {
    return pre == "pixtral" || pre == "tekken" || pre == "nemotronh";
}

inline std::string normalize_pre(const std::string& pre) {
    return is_pixtral_pre(pre) ? std::string("pixtral") : pre;
}

inline bool positive_int(double v, int64_t& out) {
    if (!(v > 0.0) || !std::isfinite(v) || v > 1e9 || std::floor(v) != v) return false;
    out = (int64_t) v;
    return true;
}

inline bool nonneg_int(double v, int64_t& out) {
    if (!(v >= 0.0) || !std::isfinite(v) || v > 1e9 || std::floor(v) != v) return false;
    out = (int64_t) v;
    return true;
}

inline bool parse_bool(const core::Json* j, bool& out) {
    if (!j) return false;
    if (j->type == core::Json::Type::Bool) { out = j->b; return true; }
    if (j->type == core::Json::Type::Int) { out = j->u != 0; return true; }
    return false;
}

}  // namespace detail

/// The full semantic checks shared by the GGUF metadata and the pack's derived sections.
inline std::string finish_geometry(Geometry& g) {
    if (g.n_layers <= 0) return "block_count is not positive";
    if (g.n_embd <= 0) return "embedding_length is not positive";
    if ((int) g.kinds.size() != g.n_layers)
        return "layer_kinds '" + g.kinds + "' does not describe " + std::to_string(g.n_layers) + " layers";
    for (size_t l = 0; l < g.kinds.size(); ++l) {
        const char k = g.kinds[l];
        if (k != 'M' && k != '*' && k != 'E' && k != '-')
            return "layer " + std::to_string(l) + " kind '" + std::string(1, k) + "' is not M, *, E or -";
    }
    if ((int) g.head_count.size() != g.n_layers || (int) g.head_count_kv.size() != g.n_layers ||
        (int) g.feed_forward.size() != g.n_layers)
        return "per-layer metadata arrays do not have one entry per block_count";
    int n_head = 0, n_kv = 0;
    int mamba = 0, attn = 0, moe = 0, dense = 0;
    for (int l = 0; l < g.n_layers; ++l) {
        const char k = g.kinds[(size_t) l];
        if (g.feed_forward[(size_t) l] < 0 || g.head_count[(size_t) l] < 0 || g.head_count_kv[(size_t) l] < 0)
            return "layer " + std::to_string(l) + " has a negative per-layer dimension";
        if (k == '*') {
            ++attn;
            if (g.head_count[(size_t) l] <= 0 || g.head_count_kv[(size_t) l] <= 0)
                return "layer " + std::to_string(l) + " is attention but its head_count / head_count_kv is zero";
            if (g.head_count_kv[(size_t) l] > g.head_count[(size_t) l])
                return "layer " + std::to_string(l) + " has more KV heads than query heads";
            if (n_head == 0) { n_head = g.head_count[(size_t) l]; n_kv = g.head_count_kv[(size_t) l]; }
            else if (n_head != g.head_count[(size_t) l] || n_kv != g.head_count_kv[(size_t) l])
                return "attention layers disagree on head_count / head_count_kv; this model runs one uniform attention shape";
        } else if (g.head_count_kv[(size_t) l] > 0) {
            return "layer " + std::to_string(l) + " is '" + std::string(1, k) + "' but names attention heads";
        }
        if (k == 'M') {
            ++mamba;
            if (g.feed_forward[(size_t) l] != 0) return "Mamba layer " + std::to_string(l) + " has a feed_forward_length";
        } else if (k == 'E' || k == '-') {
            if (g.feed_forward[(size_t) l] <= 0) return "layer " + std::to_string(l) + " is '" + std::string(1, k) + "' but its feed_forward_length is zero";
            if (k == 'E') ++moe; else ++dense;
        } else if (g.feed_forward[(size_t) l] != 0) {
            return "attention layer " + std::to_string(l) + " also has a feed_forward_length";
        }
    }
    if (mamba <= 0) return "the layer pattern has no Mamba-2 layer (M)";
    if (attn <= 0) return "the layer pattern has no attention layer (*)";
    if (g.head_dim <= 0) return "missing or zero attention.key_length";
    if (n_head % n_kv != 0) return "attention.head_count is not a multiple of attention.head_count_kv";
    g.n_head = n_head;
    g.n_head_kv = n_kv;
    // Mamba-2 geometry
    if (mamba > 0) {
        if (g.ssm_conv <= 0 || g.ssm_state <= 0 || g.ssm_groups <= 0 || g.ssm_inner <= 0 || g.ssm_heads <= 0)
            return "missing or zero Mamba-2 geometry (ssm.conv_kernel/state_size/group_count/inner_size/time_step_rank)";
        if (g.ssm_inner % g.ssm_groups != 0)
            return "ssm.inner_size is not a multiple of ssm.group_count";
        if (g.ssm_inner % g.ssm_heads != 0)
            return "ssm.inner_size is not a multiple of ssm.time_step_rank";
        if (g.ssm_heads % g.ssm_groups != 0)
            return "ssm.time_step_rank is not a multiple of ssm.group_count";
    }
    // MoE geometry and router semantics
    if (moe > 0) {
        if (g.n_expert <= 0) return "the pattern has MoE layers E but expert_count is zero";
        if (g.n_used < 1 || g.n_used > g.n_expert)
            return "router keeps " + std::to_string(g.n_used) + " of " + std::to_string(g.n_expert) + " experts";
        if (g.n_ff_exp <= 0) return "missing or zero expert_feed_forward_length";
        if (g.n_shared < 0 || (g.n_shared > 0 && g.n_ff_shexp <= 0))
            return "expert_shared_count without expert_shared_feed_forward_length";
        if (g.group_count != 1 || g.group_used != 1)
            return "expert_group_count/group_used_count must be 1/1 (Cascade 3 selects across all experts)";
        if (g.latent < 0) return "negative moe_latent_size";
        if (!g.router_bias_after_score) return "router.bias_after_score must be true (selection-only bias)";
        if (!g.router_sigmoid) return "router.score must be sigmoid";
        if (g.experts_gated) return "nemotronh experts are gateless (up + down, ReLU^2)";
        if (!g.experts_relu2) return "experts activation must be relu2";
        if (g.expert_scale <= 0.0f || !std::isfinite(g.expert_scale)) return "expert_weights_scale is not positive";
    } else if (g.source_arch == kGgufArchDense && g.n_expert > 0) {
        return "nemotron_h is the dense architecture; a GGUF with routed experts uses nemotron_h_moe";
    } else if (g.n_expert > 0) {
        return "expert_count is set but the layer pattern has no MoE layer (E)";
    }
    if (dense > 0 && g.source_arch == kGgufArchMoe && g.n_expert == 0)
        return "layer pattern has dense MLP layers (-) without routed experts";
    if (g.source_arch == kGgufArchMoe && g.n_expert > 0 && moe <= 0)
        return "expert_count is set but no layer is E (nemotron_h_moe)";
    // Cascade 3's exact dimensions require its exact 52-layer pattern.
    if (g.source_arch == kGgufArchMoe && g.n_layers == 52 && g.n_embd == 2688 && g.head_dim == 128 &&
        g.n_expert == 128 && g.n_used == 6 && g.n_shared == 1 &&
        g.ssm_conv == 4 && g.ssm_state == 128 && g.ssm_groups == 8 && g.ssm_inner == 4096 && g.ssm_heads == 64) {
        if (g.kinds != kCascade3Pattern)
            return "layer kinds '" + g.kinds + "'; " + kCascade3Model + " is " + kCascade3Pattern;
    }
    for (int l = 0; l < g.n_layers; ++l) {
        if (g.kinds[(size_t) l] == '*') {
            g.head_count[(size_t) l] = g.n_head;
            g.head_count_kv[(size_t) l] = g.n_head_kv;
        } else {
            g.head_count[(size_t) l] = 0;
            g.head_count_kv[(size_t) l] = 0;
        }
    }
    if (!detail::is_pixtral_pre(g.tokenizer_pre))
        return "tokenizer.ggml.pre is '" + g.tokenizer_pre + "'; nemotronh expects pixtral (or the GGUF's legacy tekken label)";
    g.tokenizer_pre = "pixtral";
    g.ignore_merges = true;
    return {};
}

// ------------------------------------------------------------------ GGUF metadata (source file and pack gguf_kv)

inline std::string gguf_source_arch(const GgufFile& g) {
    const MetaValue* a = g.get("general.architecture");
    return a && a->type == MetaType::STRING ? a->s : std::string();
}

inline std::string gguf_prefix(const GgufFile& g) {
    const std::string arch = gguf_source_arch(g);
    if (arch == kGgufArchDense) return std::string(kGgufArchDense) + ".";
    if (arch == kGgufArchMoe) return std::string(kGgufArchMoe) + ".";
    for (const auto& [key, value] : g.metadata()) {
        (void) value;
        if (key.compare(0, std::string(kGgufArchMoe).size() + 1, std::string(kGgufArchMoe) + ".") == 0)
            return std::string(kGgufArchMoe) + ".";
    }
    return std::string(kGgufArchDense) + ".";
}

inline const MetaValue* gguf_key(const GgufFile& g, const char* suffix) {
    return g.get(gguf_prefix(g) + suffix);
}

inline std::string gguf_per_layer(const GgufFile& g, const char* suffix, int n, std::vector<int>& out) {
    const std::string key = gguf_prefix(g) + suffix;
    const MetaValue* v = g.get(key);
    if (!v) return "missing " + key;
    out.assign((size_t) n, 0);
    auto one = [&](const MetaValue& x, int layer) -> std::string {
        int64_t val = 0;
        if (!x.is_num() || !detail::nonneg_int(x.num(), val) || x.type == MetaType::STRING || x.type == MetaType::ARRAY)
            return key + (layer >= 0 ? "[" + std::to_string(layer) + "]" : std::string()) + " is not a non-negative integer";
        if (layer >= 0) out[(size_t) layer] = (int) val;
        else for (int& d : out) d = (int) val;
        return {};
    };
    if (v->type == MetaType::ARRAY) {
        if (v->count != (uint64_t) n || v->items.size() != (size_t) n)
            return key + " lists " + std::to_string(v->count) + " layers, the model has " + std::to_string(n);
        for (int l = 0; l < n; ++l)
            if (std::string e = one(v->items[(size_t) l], l); !e.empty()) return e;
        return {};
    }
    return one(*v, -1);
}

inline std::string parse_gguf_geometry(const GgufFile& g, Geometry& out) {
    out = Geometry{};
    const std::string arch = gguf_source_arch(g);
    if (arch.empty()) return "missing general.architecture";
    if (!detail::string_arch(arch))
        return "architecture is '" + arch + "', this adapter requires '" + kGgufArchMoe + "' or '" + kGgufArchDense + "'";
    const std::string p = gguf_prefix(g);
    out.source_arch = (arch == kGgufArchDense ||
                       (arch == kArch && p.compare(0, std::strlen(kGgufArchDense) + 1, std::string(kGgufArchDense) + ".") == 0))
                          ? kGgufArchDense : kGgufArchMoe;
    auto positive = [&](const char* k, int& into) -> std::string {
        const MetaValue* v = g.get(p + k);
        int64_t n = 0;
        if (!v || v->type == MetaType::STRING || v->type == MetaType::ARRAY || !v->is_num() || !detail::positive_int(v->num(), n))
            return "missing or zero " + p + k;
        into = (int) n;
        return {};
    };
    auto nonneg = [&](const char* k, int& into, bool required) -> std::string {
        const MetaValue* v = g.get(p + k);
        if (!v) return required ? "missing " + p + k : std::string();
        int64_t n = 0;
        if (v->type == MetaType::STRING || v->type == MetaType::ARRAY || !v->is_num() || !detail::nonneg_int(v->num(), n))
            return p + k + " is not a non-negative integer";
        into = (int) n;
        return {};
    };
    if (std::string e = positive("block_count", out.n_layers); !e.empty()) return e;
    if (std::string e = positive("embedding_length", out.n_embd); !e.empty()) return e;
    const int n = out.n_layers;
    const MetaValue* nextn = g.get(p + "nextn_predict_layers");
    if (nextn && nextn->is_num() && nextn->num() > 0)
        return p + "nextn_predict_layers=" + std::to_string((int) nextn->num()) +
               ": nemotronh has no MTP drafter section (the next-n blocks are not converted)";
    const MetaValue* eps = g.get(p + "attention.layer_norm_rms_epsilon");
    if (!eps) eps = g.get(p + "attention.layer_norm_epsilon");
    if (!eps || eps->type == MetaType::STRING || eps->type == MetaType::ARRAY || !eps->is_num() ||
        !(eps->num() > 0.0) || !std::isfinite(eps->num()))
        return "missing or invalid " + p + "attention.layer_norm_rms_epsilon";
    out.rms_eps = (float) eps->num();
    if (const MetaValue* ctx = g.get(p + "context_length"); ctx && ctx->is_num() && ctx->num() >= 0)
        out.context_length = (int64_t) ctx->num();
    if (std::string e = gguf_per_layer(g, "attention.head_count_kv", n, out.head_count_kv); !e.empty()) return e;
    if (std::string e = gguf_per_layer(g, "feed_forward_length", n, out.feed_forward); !e.empty()) return e;
    for (int l = 0; l < n; ++l)
        if (out.head_count_kv[(size_t) l] > 0 && out.feed_forward[(size_t) l] > 0)
            return "layer " + std::to_string(l) + " has both attention.head_count_kv and feed_forward_length";
    bool any_attn = false, any_mamba = false, any_ff = false;
    for (int l = 0; l < n; ++l) {
        any_attn = any_attn || out.head_count_kv[(size_t) l] > 0;
        any_mamba = any_mamba || (out.head_count_kv[(size_t) l] == 0 && out.feed_forward[(size_t) l] == 0);
        any_ff = any_ff || out.feed_forward[(size_t) l] > 0;
    }
    if (any_attn) {
        if (std::string e = gguf_per_layer(g, "attention.head_count", n, out.head_count); !e.empty()) return e;
        int key_len = 0, val_len = 0;
        if (std::string e = positive("attention.key_length", key_len); !e.empty()) return e;
        if (std::string e = positive("attention.value_length", val_len); !e.empty()) return e;
        if (key_len != val_len)
            return "attention.key_length " + std::to_string(key_len) + " and attention.value_length " +
                   std::to_string(val_len) + " differ; nemotronh attention has one head width";
        out.head_dim = key_len;
    } else {
        out.head_count.assign((size_t) n, 0);
    }
    if (any_mamba) {
        if (std::string e = positive("ssm.conv_kernel", out.ssm_conv); !e.empty()) return e;
        if (std::string e = positive("ssm.state_size", out.ssm_state); !e.empty()) return e;
        if (std::string e = positive("ssm.group_count", out.ssm_groups); !e.empty()) return e;
        if (std::string e = positive("ssm.inner_size", out.ssm_inner); !e.empty()) return e;
        if (std::string e = positive("ssm.time_step_rank", out.ssm_heads); !e.empty()) return e;
    }
    if (std::string e = nonneg("expert_count", out.n_expert, false); !e.empty()) return e;
    if (std::string e = nonneg("expert_used_count", out.n_used, false); !e.empty()) return e;
    if (out.n_expert > 0) {
        if (out.n_expert > 0 && (out.n_used < 1 || out.n_used > out.n_expert))
            return "router keeps " + std::to_string(out.n_used) + " of " + std::to_string(out.n_expert) + " experts";
        if (std::string e = positive("expert_feed_forward_length", out.n_ff_exp); !e.empty()) return e;
        if (std::string e = nonneg("expert_shared_count", out.n_shared, false); !e.empty()) return e;
        if (std::string e = nonneg("expert_shared_feed_forward_length", out.n_ff_shexp, false); !e.empty()) return e;
        if (out.n_shared > 0 && out.n_ff_shexp <= 0)
            return "expert_shared_count=" + std::to_string(out.n_shared) + " without expert_shared_feed_forward_length";
        if (std::string e = nonneg("expert_group_count", out.group_count, false); !e.empty()) return e;
        if (std::string e = nonneg("expert_group_used_count", out.group_used, false); !e.empty()) return e;
        if (out.group_count < 0) out.group_count = 0;
        if (out.group_used < 0) out.group_used = 0;
        if (out.group_count == 0) { out.group_count = 1; out.group_used = 1; }
        if (out.group_used == 0) out.group_used = 1;
        if (const MetaValue* wn = g.get(p + "expert_weights_norm"))
            out.expert_norm = wn->type == MetaType::BOOL ? wn->u != 0 : wn->is_num() && wn->num() != 0.0;
        if (const MetaValue* sc = g.get(p + "expert_weights_scale"); sc && sc->is_num())
            out.expert_scale = (float) sc->num();
        else
            out.expert_scale = 1.0f;
        if (std::string e = nonneg("moe_latent_size", out.latent, false); !e.empty()) return e;
    } else if (out.n_used > 0) {
        return "expert_used_count is set but expert_count is zero";
    }
    // Tokenizer metadata (the source GGUF carries tokens; a converted pack's virtual view keeps the same keys).
    if (const MetaValue* pre = g.get("tokenizer.ggml.pre"); pre && pre->type == MetaType::STRING)
        out.tokenizer_pre = pre->s;
    else
        out.tokenizer_pre = "pixtral";
    int vocab_from_meta = 0;
    if (const MetaValue* vs = g.get(p + "vocab_size"); vs && vs->is_num() && vs->num() > 0)
        vocab_from_meta = (int) vs->num();
    int tokens = 0;
    if (const MetaValue* tok = g.get("tokenizer.ggml.tokens"); tok && tok->type == MetaType::ARRAY)
        tokens = (int) tok->count;
    if (tokens > 0 && vocab_from_meta > 0 && tokens != vocab_from_meta)
        return p + "vocab_size=" + std::to_string(vocab_from_meta) + " disagrees with the tokenizer's " +
               std::to_string(tokens) + " tokens";
    out.n_vocab = tokens > 0 ? tokens : vocab_from_meta;
    if (out.n_vocab <= 0) return "cannot read the vocabulary size (tokenizer.ggml.tokens / vocab_size)";
    // Layer kinds: from the per-layer arrays, using the router tensor where the tensor table is available (a metadata-only
    // view has no layer tensors and follows the architecture / expert_count fallback).
    out.kinds.clear();
    bool any_layer_tensor = false;
    for (const TensorInfo& t : g.tensors())
        if (t.name.compare(0, 4, "blk.") == 0) { any_layer_tensor = true; break; }
    const bool moe_arch = arch == kGgufArchMoe || (arch == kArch && out.n_expert > 0);
    for (int l = 0; l < n; ++l) {
        if (out.head_count_kv[(size_t) l] > 0) { out.kinds += '*'; continue; }
        if (out.feed_forward[(size_t) l] > 0) {
            if (!any_layer_tensor) {
                out.kinds += moe_arch ? 'E' : '-';
            } else {
                const bool has_router = g.find("blk." + std::to_string(l) + ".ffn_gate_inp.weight") != nullptr;
                out.kinds += has_router ? 'E' : '-';
            }
            continue;
        }
        out.kinds += 'M';
    }
    if (any_ff && arch == kGgufArchDense && out.kinds.find('E') != std::string::npos)
        return "nemotron_h is the dense architecture; a GGUF with routed experts uses nemotron_h_moe";
    return finish_geometry(out);
}

inline std::string validate_meta(const GgufFile& g) {
    Geometry geo;
    return parse_gguf_geometry(g, geo);
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    Geometry geo;
    const std::string err = parse_gguf_geometry(g, geo);
    model::ModelDesc d;
    d.arch = kArch;
    if (!err.empty()) {
        // Callers validate first; a best-effort description still reports what the keys hold.
        const std::string p = gguf_prefix(g);
        auto u = [&](const char* k) {
            const MetaValue* v = g.get(p + k);
            return v && v->is_num() ? (int64_t) v->num() : (int64_t) 0;
        };
        d.n_layers = u("block_count");
        d.n_embd = u("embedding_length");
        d.n_expert = u("expert_count");
        d.n_expert_used = u("expert_used_count");
        d.n_ff_exp = u("expert_feed_forward_length");
        d.n_expert_shared = u("expert_shared_count");
        d.context_length = u("context_length");
        if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
        return d;
    }
    d.n_layers = geo.n_layers;
    d.n_embd = geo.n_embd;
    d.n_vocab = geo.n_vocab;
    d.n_expert = geo.n_expert;
    d.n_expert_used = geo.n_used;
    d.n_ff_exp = geo.n_ff_exp;
    d.n_expert_shared = geo.n_shared;
    d.context_length = geo.context_length;
    return d;
}

// ------------------------------------------------------------------ .basalt pack meta JSON

namespace detail {

inline const core::Json* member(const core::Json* j, const char* key) {
    return j && j->is_object() ? j->get(key) : nullptr;
}

inline std::string json_positive(const core::Json& obj, const char* key, int& into) {
    const core::Json* j = obj.get(key);
    int64_t v = 0;
    if (!j || !j->is_number() || j->type == core::Json::Type::Bool || !positive_int(j->num(), v))
        return std::string("meta.geometry lacks positive ") + key;
    into = (int) v;
    return {};
}

inline std::string json_nonneg(const core::Json& obj, const char* key, int& into, bool required) {
    const core::Json* j = obj.get(key);
    if (!j) return required ? std::string("meta.geometry lacks ") + key : std::string();
    int64_t v = 0;
    if (!j->is_number() || j->type == core::Json::Type::Bool || !nonneg_int(j->num(), v))
        return std::string("meta.geometry.") + key + " is not a non-negative integer";
    into = (int) v;
    return {};
}

inline std::string json_per_layer(const core::Json& geo, const char* key, int n, std::vector<int>& out) {
    const core::Json* j = geo.get(key);
    if (!j) return std::string("meta.geometry lacks ") + key;
    out.assign((size_t) n, 0);
    auto one = [&](const core::Json& x, int layer) -> std::string {
        int64_t v = 0;
        if (!x.is_number() || x.type == core::Json::Type::Bool || !nonneg_int(x.num(), v))
            return std::string("meta.geometry.") + key + " has a non-integer entry";
        if (layer >= 0) out[(size_t) layer] = (int) v;
        else for (int& d : out) d = (int) v;
        return {};
    };
    if (j->is_array()) {
        if (j->count != (uint64_t) n || j->items.size() != (size_t) n)
            return std::string("meta.geometry.") + key + " lists " + std::to_string(j->count) + " layers, the model has " +
                   std::to_string(n);
        for (int l = 0; l < n; ++l)
            if (std::string e = one(j->items[(size_t) l], l); !e.empty()) return e;
        return {};
    }
    if (!j->is_number() || j->type == core::Json::Type::Bool)
        return std::string("meta.geometry.") + key + " is not a number or array";
    return one(*j, -1);
}

inline bool string_array_is(const core::Json* j, std::initializer_list<const char*> want) {
    if (!j || !j->is_array() || j->count != want.size() || j->items.size() != want.size()) return false;
    size_t i = 0;
    for (const char* w : want) {
        if (!j->items[i].is_string() || j->items[i].s != w) return false;
        ++i;
    }
    return true;
}

inline bool json_int_array_is(const core::Json* j, std::initializer_list<int64_t> want) {
    if (!j || !j->is_array() || j->count != want.size() || j->items.size() != want.size()) return false;
    size_t i = 0;
    for (int64_t w : want) {
        if (!j->items[i].is_number() || j->items[i].type == core::Json::Type::Bool || (int64_t) j->items[i].num() != w)
            return false;
        ++i;
    }
    return true;
}

}  // namespace detail

/// Parses and validates the pack's meta JSON (meta.arch, meta.geometry, the derived semantic sections and tokenizer
/// metadata). Empty error when the pack is a whole nemotronh pack of a layout this model can describe.
inline std::string parse_pack_geometry(const core::Json& meta, Geometry& out) {
    out = Geometry{};
    const core::Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != kArch)
        return "not a nemotronh pack (meta.arch is " + (arch && arch->is_string() ? "'" + arch->s + "'" : std::string("missing")) + ")";
    if (const core::Json* mtp = meta.get("mtp"); mtp && mtp->type != core::Json::Type::Null)
        return "nemotronh packs carry no MTP drafter section (Cascade 3 has no MTP block)";
    if (const core::Json* vis = meta.get("vision"); vis && vis->type != core::Json::Type::Null)
        return "nemotronh packs carry no vision tower section";
    const core::Json* kv = meta.get("gguf_kv");
    if (!kv || !kv->is_object()) return "meta has no gguf_kv object";
    const core::Json* garch = kv->get("general.architecture");
    if (!garch || !garch->is_string() || !detail::string_arch(garch->s))
        return "meta.gguf_kv.general.architecture is not nemotron_h_moe / nemotron_h / nemotronh";
    out.source_arch = garch->s == kGgufArchDense ? kGgufArchDense : kGgufArchMoe;
    const core::Json* geo = meta.get("geometry");
    if (!geo || !geo->is_object()) return "meta has no geometry object";
    if (std::string e = detail::json_positive(*geo, "block_count", out.n_layers); !e.empty()) return e;
    if (std::string e = detail::json_positive(*geo, "embedding_length", out.n_embd); !e.empty()) return e;
    const int n = out.n_layers;
    const core::Json* nextn = geo->get("nextn_predict_layers");
    if (nextn && nextn->is_number() && nextn->num() > 0)
        return "meta.geometry.nextn_predict_layers=" + std::to_string((int) nextn->num()) + "; nemotronh has no MTP section";
    const core::Json* eps = geo->get("attention.layer_norm_rms_epsilon");
    if (!eps) eps = geo->get("attention.layer_norm_epsilon");
    if (!eps || !eps->is_number() || eps->type == core::Json::Type::Bool || !(eps->num() > 0.0) || !std::isfinite(eps->num()))
        return "meta.geometry lacks positive attention.layer_norm_rms_epsilon";
    out.rms_eps = (float) eps->num();
    if (const core::Json* ctx = geo->get("context_length"); ctx && ctx->is_number() && ctx->num() >= 0)
        out.context_length = (int64_t) ctx->num();
    if (std::string e = detail::json_per_layer(*geo, "attention.head_count_kv", n, out.head_count_kv); !e.empty()) return e;
    if (std::string e = detail::json_per_layer(*geo, "feed_forward_length", n, out.feed_forward); !e.empty()) return e;
    bool any_attn = false, any_mamba = false;
    for (int l = 0; l < n; ++l) {
        if (out.head_count_kv[(size_t) l] > 0 && out.feed_forward[(size_t) l] > 0)
            return "layer " + std::to_string(l) + " has both attention.head_count_kv and feed_forward_length";
        any_attn = any_attn || out.head_count_kv[(size_t) l] > 0;
        any_mamba = any_mamba || (out.head_count_kv[(size_t) l] == 0 && out.feed_forward[(size_t) l] == 0);
    }
    if (any_attn) {
        if (std::string e = detail::json_per_layer(*geo, "attention.head_count", n, out.head_count); !e.empty()) return e;
        int key_len = 0, val_len = 0;
        if (std::string e = detail::json_positive(*geo, "attention.key_length", key_len); !e.empty()) return e;
        if (const core::Json* vl = geo->get("attention.value_length")) {
            int64_t v = 0;
            if (!vl->is_number() || vl->type == core::Json::Type::Bool || !detail::positive_int(vl->num(), v))
                return "meta.geometry.attention.value_length is not positive";
            val_len = (int) v;
        } else {
            val_len = key_len;
        }
        if (key_len != val_len) return "attention.key_length and attention.value_length differ";
        out.head_dim = key_len;
    } else {
        out.head_count.assign((size_t) n, 0);
    }
    if (any_mamba) {
        if (std::string e = detail::json_positive(*geo, "ssm.conv_kernel", out.ssm_conv); !e.empty()) return e;
        if (std::string e = detail::json_positive(*geo, "ssm.state_size", out.ssm_state); !e.empty()) return e;
        if (std::string e = detail::json_positive(*geo, "ssm.group_count", out.ssm_groups); !e.empty()) return e;
        if (std::string e = detail::json_positive(*geo, "ssm.inner_size", out.ssm_inner); !e.empty()) return e;
        if (std::string e = detail::json_positive(*geo, "ssm.time_step_rank", out.ssm_heads); !e.empty()) return e;
    }
    if (std::string e = detail::json_nonneg(*geo, "expert_count", out.n_expert, false); !e.empty()) return e;
    if (std::string e = detail::json_nonneg(*geo, "expert_used_count", out.n_used, false); !e.empty()) return e;
    if (out.n_expert > 0) {
        if (out.n_used < 1 || out.n_used > out.n_expert)
            return "router keeps " + std::to_string(out.n_used) + " of " + std::to_string(out.n_expert) + " experts";
        if (std::string e = detail::json_positive(*geo, "expert_feed_forward_length", out.n_ff_exp); !e.empty()) return e;
        if (std::string e = detail::json_nonneg(*geo, "expert_shared_count", out.n_shared, false); !e.empty()) return e;
        if (std::string e = detail::json_nonneg(*geo, "expert_shared_feed_forward_length", out.n_ff_shexp, false); !e.empty()) return e;
        if (out.n_shared > 0 && out.n_ff_shexp <= 0)
            return "expert_shared_count without expert_shared_feed_forward_length";
        if (std::string e = detail::json_nonneg(*geo, "expert_group_count", out.group_count, false); !e.empty()) return e;
        if (std::string e = detail::json_nonneg(*geo, "expert_group_used_count", out.group_used, false); !e.empty()) return e;
        if (out.group_count == 0) { out.group_count = 1; out.group_used = 1; }
        if (out.group_used == 0) out.group_used = 1;
        if (const core::Json* wn = geo->get("expert_weights_norm")) {
            if (!detail::parse_bool(wn, out.expert_norm))
                return "meta.geometry.expert_weights_norm is not a bool";
        }
        if (const core::Json* sc = geo->get("expert_weights_scale"); sc && sc->is_number()) out.expert_scale = (float) sc->num();
        if (std::string e = detail::json_nonneg(*geo, "moe_latent_size", out.latent, false); !e.empty()) return e;
    } else if (out.n_used > 0) {
        return "expert_used_count is set but expert_count is zero";
    }
    const core::Json* kinds = geo->get("layer_kinds");
    if (!kinds || !kinds->is_string()) return "meta.geometry lacks layer_kinds";
    out.kinds = kinds->s;
    if ((int) out.kinds.size() != n)
        return "meta.geometry.layer_kinds '" + out.kinds + "' does not describe " + std::to_string(n) + " layers";
    for (int l = 0; l < n; ++l) {
        const char k = out.kinds[(size_t) l];
        if (out.head_count_kv[(size_t) l] > 0 && k != '*')
            return "layer " + std::to_string(l) + " has attention.head_count_kv but kind '" + std::string(1, k) + "'";
        if (out.head_count_kv[(size_t) l] == 0 && out.feed_forward[(size_t) l] == 0 && k != 'M')
            return "layer " + std::to_string(l) + " has no attention or feed-forward length but kind '" + std::string(1, k) + "'";
        if (out.feed_forward[(size_t) l] > 0 && k != 'E' && k != '-')
            return "layer " + std::to_string(l) + " has feed_forward_length but kind '" + std::string(1, k) + "'";
    }
    // Tokenizer metadata
    if (const core::Json* pre = kv->get("tokenizer.ggml.pre"); pre && pre->is_string()) out.tokenizer_pre = pre->s;
    else out.tokenizer_pre = "pixtral";
    int vocab_size = 0;
    if (const core::Json* vs = geo->get("vocab_size"); vs && vs->is_number() && vs->num() > 0) vocab_size = (int) vs->num();
    int tokens = 0;
    if (const core::Json* tok = kv->get("tokenizer.ggml.tokens"); tok && tok->is_array()) tokens = (int) tok->count;
    if (tokens > 0 && vocab_size > 0 && tokens != vocab_size)
        return "geometry vocab_size " + std::to_string(vocab_size) + " disagrees with the tokenizer's " +
               std::to_string(tokens) + " tokens";
    out.n_vocab = tokens > 0 ? tokens : vocab_size;
    if (out.n_vocab <= 0) return "cannot read the vocabulary size from meta";
    // Derived semantic sections, when present (the converter writes all of them; a missing one falls back to the rules).
    if (const core::Json* m = meta.get("mamba"); m && m->type != core::Json::Type::Null) {
        if (!m->is_object()) return "meta.mamba is not an object";
        if (const core::Json* c = m->get("dt_clamp"); c && c->type != core::Json::Type::Null)
            return "meta.mamba.dt_clamp is not null; nemotronh never clamps the Mamba time step (clamping breaks long context)";
        if (const core::Json* sp = m->get("dt_softplus")) { bool b = false; if (detail::parse_bool(sp, b) && !b) return "meta.mamba.dt_softplus is false"; }
        const auto same_int = [&](const char* k, int want) -> bool {
            const core::Json* j = m->get(k);
            return !j || (j->is_number() && (int) j->num() == want);
        };
        if (!same_int("layers", out.mamba_layers()) || !same_int("heads", out.ssm_heads) || !same_int("head_dim", out.ssm_head_dim()) ||
            !same_int("groups", out.ssm_groups) || !same_int("group_size", out.ssm_group_size()) ||
            !same_int("conv_kernel", out.ssm_conv) || !same_int("conv_dim", out.conv_dim()) ||
            !same_int("state_size", out.ssm_state) || !same_int("inner_size", out.ssm_inner) ||
            !same_int("in_proj_width", out.in_proj_width()))
            return "meta.mamba disagrees with meta.geometry";
        if (const core::Json* sp = m->get("in_proj_split"); sp && !detail::string_array_is(sp, {"z", "xBC", "dt"}))
            return "meta.mamba.in_proj_split must be [z, xBC, dt]";
        if (const core::Json* w = m->get("in_proj_widths"); w && !detail::json_int_array_is(w, {out.ssm_inner, out.xbc_width(), out.ssm_heads}))
            return "meta.mamba.in_proj_widths disagrees with meta.geometry";
        if (const core::Json* sp = m->get("xbc_split"); sp && !detail::string_array_is(sp, {"x", "B", "C"}))
            return "meta.mamba.xbc_split must be [x, B, C]";
        if (const core::Json* w = m->get("xbc_widths"); w && !detail::json_int_array_is(w, {out.ssm_inner, out.ssm_groups * out.ssm_state, out.ssm_groups * out.ssm_state}))
            return "meta.mamba.xbc_widths disagrees with meta.geometry";
    }
    if (const core::Json* a = meta.get("attention"); a && a->type != core::Json::Type::Null) {
        if (!a->is_object()) return "meta.attention is not an object";
        if (const core::Json* nope = a->get("nope"); nope) { bool b = true; if (!detail::parse_bool(nope, b) || !b) return "meta.attention.nope must be true (NoPE)"; }
        if (const core::Json* rope = a->get("rope"); rope && rope->type != core::Json::Type::Null)
            return "meta.attention.rope must be null (NoPE attention has no positional encoding)";
        if (const core::Json* qk = a->get("qk_norm"); qk) { bool b = false; if (!detail::parse_bool(qk, b) || b) return "meta.attention.qk_norm must be false"; }
        if (const core::Json* hd = a->get("head_dim"); hd && hd->is_number() && (int) hd->num() != out.head_dim)
            return "meta.attention.head_dim disagrees with meta.geometry";
    }
    if (out.n_expert > 0) {
        if (const core::Json* r = meta.get("router"); r && r->type != core::Json::Type::Null) {
            if (!r->is_object()) return "meta.router is not an object";
            const core::Json* score = r->get("score");
            if (!score || !score->is_string() || score->s != "sigmoid") return "meta.router.score must be sigmoid";
            const core::Json* bias = r->get("selection_bias");
            if (!bias || !bias->is_string() || bias->s != "exp_probs_b.bias") return "meta.router.selection_bias must be exp_probs_b.bias";
            bool after = false;
            if (!detail::parse_bool(r->get("bias_after_score"), after) || !after)
                return "meta.router.bias_after_score must be true (selection-only bias)";
            bool norm = true;
            if (!detail::parse_bool(r->get("normalize_topk"), norm) || norm != out.expert_norm)
                return "meta.router.normalize_topk disagrees with expert_weights_norm";
            if (const core::Json* sc = r->get("routed_scaling_factor"); sc && sc->is_number() &&
                std::fabs((float) sc->num() - out.expert_scale) > 1e-6f)
                return "meta.router.routed_scaling_factor disagrees with expert_weights_scale";
            const auto same_int = [&](const char* k, int want) -> bool {
                const core::Json* j = r->get(k);
                return !j || (j->is_number() && (int) j->num() == want);
            };
            if (!same_int("top_k", out.n_used) || !same_int("expert_count", out.n_expert) ||
                !same_int("group_count", out.group_count) || !same_int("group_used_count", out.group_used))
                return "meta.router disagrees with meta.geometry";
        }
        if (const core::Json* e = meta.get("experts"); e && e->type != core::Json::Type::Null) {
            if (!e->is_object()) return "meta.experts is not an object";
            bool gated = true;
            if (!detail::parse_bool(e->get("gated"), gated) || gated)
                return "meta.experts.gated must be false (gateless up/down experts)";
            const core::Json* act = e->get("activation");
            if (!act || !act->is_string() || act->s != "relu2") return "meta.experts.activation must be relu2";
            if (!detail::string_array_is(e->get("roles"), {"up", "down"}))
                return "meta.experts.roles must be [up, down]";
            if (const core::Json* order = e->get("blob_order"); order && !detail::string_array_is(order, {"up", "down"}))
                return "meta.experts.blob_order must be [up, down]";
            const auto same_int = [&](const char* k, int want) -> bool {
                const core::Json* j = e->get(k);
                return !j || (j->is_number() && (int) j->num() == want);
            };
            if (!same_int("layers", out.moe_layers()) || !same_int("expert_count", out.n_expert) ||
                !same_int("expert_intermediate", out.n_ff_exp) || !same_int("shared_count", out.n_shared) ||
                !same_int("shared_intermediate", out.n_ff_shexp) || !same_int("latent_size", out.latent))
                return "meta.experts disagrees with meta.geometry";
            bool sg = true;
            if (const core::Json* j = e->get("shared_gated"); j) {
                if (!detail::parse_bool(j, sg) || sg) return "meta.experts.shared_gated must be false";
            }
            if (const core::Json* sa = e->get("shared_activation"); sa && sa->is_string() && sa->s != "relu2")
                return "meta.experts.shared_activation must be relu2";
        }
    }
    if (const core::Json* act = meta.get("activation"); act && act->type != core::Json::Type::Null) {
        if (!act->is_object()) return "meta.activation is not an object";
        auto want = [&](const char* k, const char* v) -> bool {
            const core::Json* j = act->get(k);
            return !j || (j->is_string() && j->s == v);
        };
        if (!want("mamba_gate", "silu") || !want("mamba_conv", "silu") || !want("moe", "relu2") || !want("shared_expert", "relu2"))
            return "meta.activation disagrees with the model's SiLU Mamba / ReLU^2 expert semantics";
    }
    if (out.moe_layers() > 0 && out.source_arch != kGgufArchMoe)
        return "routed-expert layers need general.architecture nemotron_h_moe";
    return finish_geometry(out);
}

}  // namespace basalt::models::nemotronh
