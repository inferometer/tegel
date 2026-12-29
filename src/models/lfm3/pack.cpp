// src/models/lfm3/pack.cpp - see pack.hpp.
#include "models/lfm3/pack.hpp"

#include "basalt/model/pack_json.hpp"

namespace basalt::models::lfm3 {

using core::Json;
using namespace basalt::model::pack_json;

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    const auto fail = [&](const std::string& why) { return err = path + ": " + why, false; };
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "lfm3") return fail("not an lfm3 pack");
    const Json *kv = meta.get("gguf_kv"), *tj = meta.get("tensors");
    if (!kv || !kv->is_object() || !tj || !tj->is_object()) return fail("meta has no gguf_kv / tensors");
    std::string missing;
    const auto key = [&](const char* s) {
        const Json* j = kv->get(std::string("lfm3.") + s);
        if (!j && missing.empty()) missing = std::string("lfm3.") + s;
        return j;
    };
    const auto num = [&](const char* s) { return num_or(key(s), 0.0); };
    Geometry& g = p.geo;
    g.n_layers = (int) num("block_count"), g.n_embd = (int) num("embedding_length"), g.n_ff = (int) num("feed_forward_length");
    g.n_head = (int) num("attention.head_count"), g.hd = (int) num("attention.key_length");
    g.window = (int) num("attention.sliding_window"), g.taps = (int) num("shortconv.l_cache");
    g.eps = (float) num("attention.layer_norm_rms_epsilon");
    g.full_base = (float) num("rope.freq_base"), g.sliding_base = (float) num("rope.freq_base_swa");
    g.full_pairs = (int) num("rope.full_pairs");
    g.context_length = (int64_t) num("context_length");
    const std::vector<int> kv_heads = ints(key("attention.head_count_kv"));
    const std::vector<bool> sliding = bools(key("attention.sliding_window_pattern"));
    if (const Json* t = kv->get("tokenizer.ggml.tokens")) g.n_vocab = (int) t->count;
    if (!missing.empty()) return fail("meta.gguf_kv lacks " + missing);
    if (g.n_layers < 1 || (int) kv_heads.size() != g.n_layers || (int) sliding.size() != g.n_layers) return fail("a layer list that does not name every layer");
    for (int l = 0; l < g.n_layers; ++l) {
        const int heads = kv_heads[(size_t) l];
        if (heads == 0 && sliding[(size_t) l]) return fail("layer " + std::to_string(l) + " is a sliding-window layer without heads");
        if (heads != 0 && g.n_kv != 0 && heads != g.n_kv) return fail("attention layers of different shapes");
        if (heads != 0) g.n_kv = heads;
        g.mixers.push_back(heads == 0 ? Mixer::conv : sliding[(size_t) l] ? Mixer::sliding : Mixer::full);
    }
    const int group = g.n_kv > 0 && g.n_head % g.n_kv == 0 ? g.n_head / g.n_kv : 0;
    if (g.n_vocab < 1 || g.n_embd < 256 || g.n_embd % 256 || g.n_embd > 8192 || g.n_ff < 256 || g.n_ff % 256 || g.taps != 7 || g.hd != 128 || g.window < 1 ||
        (group != 4 && group != 8 && group != 16) || g.full_pairs < 1 || g.full_pairs > g.hd / 2 || !(g.eps > 0.0f) || !(g.full_base > 0.0f) || !(g.sliding_base > 0.0f))
        return fail("an LFM3 layout this engine does not run (heads of 128, 4, 8 or 16 query heads per key head, convolutions of 7 rows)");
    if (kv->get("lfm3.dflash.block_count")) {
        DraftGeometry& d = g.draft;
        d.layers = (int) num("dflash.block_count"), d.block = (int) num("dflash.block_size"), d.mask_id = (int) num("dflash.mask_token_id");
        d.n_head = (int) num("dflash.attention.head_count"), d.n_kv = (int) num("dflash.attention.head_count_kv"), d.hd = (int) num("dflash.attention.key_length");
        d.n_ff = (int) num("dflash.feed_forward_length"), d.conv_group = (int) num("dflash.conv_group");
        d.rank = (int) num("dflash.selector_rank"), d.top_k = (int) num("dflash.selector_top_k");
        d.eps = (float) num("dflash.attention.layer_norm_rms_epsilon"), d.rope_base = (float) num("dflash.rope.freq_base");
        d.targets = ints(key("dflash.target_layers"));
        if (!missing.empty()) return fail("meta.gguf_kv lacks " + missing);
        const int per = d.n_kv > 0 && d.n_head % d.n_kv == 0 ? d.n_head / d.n_kv : 0;
        bool good = d.layers > 0 && d.block >= 2 && d.block <= 32 && d.mask_id >= 0 && d.mask_id < g.n_vocab && d.hd == 128 && (per == 4 || per == 8 || per == 16) && d.n_ff > 0 &&
                    d.conv_group > 0 && g.n_embd % d.conv_group == 0 && d.rank == 256 && d.top_k > 0 && d.top_k <= 16 && !d.targets.empty();
        for (size_t i = 0; i < d.targets.size(); ++i) good = good && d.targets[i] > (i ? d.targets[i - 1] : -1) && d.targets[i] < g.n_layers;
        if (!good) return fail("a drafter this engine does not run");
    }
    for (const auto& [name, t] : tj->members) {
        const Json *type = t.get("type_id"), *off = t.get("offset"), *bytes = t.get("bytes"), *in = t.get("section");
        const std::string section = in && in->is_string() ? in->s : "gguf";
        const core::ModelFile::Section* sec = p.file.find(section);
        if (!sec) return fail("tensor " + name + " names a missing section " + section);
        if (!type || !type->is_number() || !off || !off->is_number() || !bytes || !bytes->is_number() || off->u64() > sec->bytes || bytes->u64() > sec->bytes - off->u64())
            return fail("tensor " + name + " lies outside its section " + section);
        p.tensors.emplace(name, TensorRef{(int) type->num(), sec->offset + off->u64(), bytes->u64()});
    }
    return true;
}

}  // namespace basalt::models::lfm3
