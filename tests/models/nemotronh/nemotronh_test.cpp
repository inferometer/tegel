// tests/models/nemotronh/nemotronh_test.cpp - host tests for the Nemotron-H / Cascade 3 adapter, metadata/geometry
// parsing, converter tensor/expert mapping and the loader's refusals. CPU only; builds a tiny synthetic .basalt pack and metadata-only GGUF fixtures.
#include "basalt/core/loader.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/program/options.hpp"
#include "models/nemotronh/adapter.hpp"
#include "models/nemotronh/meta.hpp"
#include "models/nemotronh/pack.hpp"
#include "pretok_cased.hpp"
#include "../../core/gguf_fixture.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#if defined(BASALT_TEGEL_OLDGPU)
#include "models/nemotronh/oldgpu/model.hpp"
#endif

using namespace basalt;
using namespace basalt::models::nemotronh;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

// ---- tiny .basalt container writer (v3 one-file layout) ------------------------------------------------
struct Section {
    std::string name;
    std::string bytes;
};

std::string json_escape(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\';
        o += c;
    }
    return o;
}

bool write_pack(const std::filesystem::path& path, const std::vector<Section>& sections) {
    const uint64_t header_bytes = core::kHeaderBytes;
    const uint64_t align = core::kSectionAlign;
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    struct Entry { std::string name; uint64_t off = 0, n = 0; };
    std::vector<Entry> entries;
    uint64_t cursor = header_bytes;
    // Header placeholder first; section entries are filled after we know offsets.
    std::string zero_header((size_t) header_bytes, '\0');
    f.write(zero_header.data(), (std::streamsize) zero_header.size());
    for (const Section& s : sections) {
        const uint64_t off = (cursor + align - 1) / align * align;
        f.seekp((std::streamoff) off);
        f.write(s.bytes.data(), (std::streamsize) s.bytes.size());
        entries.push_back({s.name, off, (uint64_t) s.bytes.size()});
        cursor = off + s.bytes.size();
    }
    const uint64_t file_bytes = cursor;
    core::FileHeader h{};
    std::memcpy(h.magic, core::kModelMagic, sizeof h.magic);
    h.version = core::kModelVersion;
    h.n_sections = (uint32_t) entries.size();
    h.file_bytes = file_bytes;
    h.part = 0;
    h.extra_parts = 0;
    std::vector<uint8_t> head((size_t) header_bytes, 0);
    std::memcpy(head.data(), &h, sizeof h);
    for (size_t i = 0; i < entries.size(); ++i) {
        core::SectionEntry e{};
        std::strncpy(e.name, entries[i].name.c_str(), sizeof e.name - 1);
        e.offset = entries[i].off;
        e.bytes = entries[i].n;
        e.part = 0;
        std::memcpy(head.data() + sizeof(core::FileHeader) + i * sizeof(core::SectionEntry), &e, sizeof e);
    }
    f.seekp(0);
    f.write((const char*) head.data(), (std::streamsize) head.size());
    f.close();
    return (bool) f;
}

// The small synthetic geometry: M * E (one of each) at H=64, 2 attn heads / 1 KV, head_dim 16, 4 experts top-2.
constexpr int kH = 64, kV = 4, kFF = 32, kExpert = 4, kUsed = 2;
constexpr int kConv = 4, kState = 4, kGroups = 2, kInner = 32, kHeads = 2, kSsmHeadDim = 16;
constexpr int kHeadDim = 16, kHead = 2, kKv = 1;
constexpr int kConvDim = kInner + 2 * kGroups * kState;                        // 48
constexpr int kInProj = 2 * kInner + 2 * kGroups * kState + kHeads;            // 82

struct TensorSpec {
    std::string name;
    int type = 0;
    std::vector<int> shape;
    uint64_t bytes = 0;
    uint64_t offset = 0;
};

int blocks_of(int type) {
    switch (type) {
        case 0: return 1; case 30: return 1; case 8: return 32; case 20: return 32; default: return 1;
    }
}
int bytes_of(int type) {
    switch (type) {
        case 0: return 4; case 30: return 2; case 8: return 34; case 20: return 18; default: return 4;
    }
}

std::vector<TensorSpec> make_tensors() {
    std::vector<TensorSpec> ts;
    auto add = [&](const std::string& name, int type, std::initializer_list<int> shape) {
        uint64_t elems = 1;
        std::vector<int> sh(shape);
        for (int d : shape) elems *= (uint64_t) d;
        const int be = blocks_of(type), bb = bytes_of(type);
        ts.push_back({name, type, sh, elems / (uint64_t) be * (uint64_t) bb, 0});
    };
    add("token_embd.weight", 8, {kH, kV});
    add("output.weight", 8, {kH, kV});
    add("output_norm.weight", 0, {kH});
    add("blk.0.attn_norm.weight", 0, {kH});
    add("blk.0.ssm_in.weight", 8, {kH, kInProj});
    add("blk.0.ssm_out.weight", 8, {kInner, kH});
    add("blk.0.ssm_conv1d.weight", 0, {kConv, kConvDim});
    add("blk.0.ssm_conv1d.bias", 0, {kConvDim});
    add("blk.0.ssm_a", 0, {1, kHeads});
    add("blk.0.ssm_d", 0, {1, kHeads});
    add("blk.0.ssm_dt.bias", 0, {kHeads});
    add("blk.0.ssm_norm.weight", 0, {kInner / kGroups, kGroups});
    add("blk.1.attn_norm.weight", 0, {kH});
    add("blk.1.attn_q.weight", 8, {kH, kHead * kHeadDim});
    add("blk.1.attn_k.weight", 8, {kH, kKv * kHeadDim});
    add("blk.1.attn_v.weight", 8, {kH, kKv * kHeadDim});
    add("blk.1.attn_output.weight", 8, {kHead * kHeadDim, kH});
    add("blk.2.attn_norm.weight", 0, {kH});
    add("blk.2.ffn_gate_inp.weight", 0, {kH, kExpert});
    add("blk.2.exp_probs_b.bias", 0, {kExpert});
    add("blk.2.ffn_up_shexp.weight", 8, {kH, kFF});
    add("blk.2.ffn_down_shexp.weight", 8, {kFF, kH});
    uint64_t off = 0;
    for (TensorSpec& t : ts) {
        t.offset = off;
        off += t.bytes;
    }
    return ts;
}

std::string make_meta(const std::vector<TensorSpec>& ts, const std::string& kind = "valid") {
    std::ostringstream g, kv, m;
    g << "\"block_count\":3,\"embedding_length\":" << kH << ",\"vocab_size\":" << kV
      << ",\"context_length\":4096,"
      << "\"attention.head_count\":" << kHead << ",\"attention.head_count_kv\":[0," << kKv << ",0],"
      << "\"attention.key_length\":" << kHeadDim << ",\"attention.value_length\":" << kHeadDim << ","
      << "\"attention.layer_norm_rms_epsilon\":1e-5,"
      << "\"rope.dimension_count\":84,\"rope.freq_base\":10000.0,"
      << "\"ssm.conv_kernel\":" << kConv << ",\"ssm.state_size\":" << kState << ",\"ssm.group_count\":" << kGroups
      << ",\"ssm.inner_size\":" << kInner << ",\"ssm.time_step_rank\":" << kHeads << ","
      << "\"feed_forward_length\":[0,0," << kFF << "],"
      << "\"expert_count\":" << kExpert << ",\"expert_used_count\":" << kUsed << ",\"expert_feed_forward_length\":" << kFF
      << ",\"expert_shared_count\":1,\"expert_shared_feed_forward_length\":" << kFF << ","
      << "\"expert_group_count\":1,\"expert_group_used_count\":1,"
      << "\"expert_weights_norm\":true,\"expert_weights_scale\":2.5,\"moe_latent_size\":0,"
      << "\"layer_kinds\":\"M*E\"";
    kv << "\"general.architecture\":\"nemotron_h_moe\","
       << "\"nemotron_h_moe.block_count\":3,\"nemotron_h_moe.embedding_length\":" << kH << ","
       << "\"nemotron_h_moe.attention.head_count\":" << kHead << ","
       << "\"nemotron_h_moe.attention.head_count_kv\":[0," << kKv << ",0],"
       << "\"nemotron_h_moe.feed_forward_length\":[0,0," << kFF << "],"
       << "\"nemotron_h_moe.expert_count\":" << kExpert << ",\"nemotron_h_moe.expert_used_count\":" << kUsed << ","
       << "\"tokenizer.ggml.pre\":\"tekken\","
       << "\"tokenizer.ggml.tokens\":[\"a\",\"b\",\"c\",\"d\"]";
    // gguf_kv needs the metadata arrays/keys for adapter validate on a real virtual view; tests that call validate use
    // the GGUF fixture below. Keep the pack meta sufficient for geometry_from_pack.
    std::ostringstream tjson;
    tjson << "{";
    for (size_t i = 0; i < ts.size(); ++i) {
        const TensorSpec& t = ts[i];
        if (i) tjson << ",";
        tjson << "\"" << json_escape(t.name) << "\":{\"type\":\""
              << (t.type == 0 ? "F32" : t.type == 8 ? "Q8_0" : "?") << "\",\"type_id\":" << t.type
              << ",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) tjson << (d ? "," : "") << t.shape[d];
        tjson << "],\"bytes\":" << t.bytes << ",\"offset\":" << t.offset << "}";
    }
    tjson << "}";
    std::ostringstream out;
    out << "{\"format\":\"basalt\",\"version\":2,\"name\":\"Tiny Nemotron\",\"arch\":\"nemotronh\","
        << "\"gguf_kv\":{" << kv.str() << "},"
        << "\"geometry\":{" << g.str() << "},"
        << "\"mamba\":{\"layers\":1,\"inner_size\":" << kInner << ",\"state_size\":" << kState
        << ",\"conv_kernel\":" << kConv << ",\"time_step_rank\":" << kHeads << ",\"heads\":" << kHeads
        << ",\"head_dim\":" << kSsmHeadDim << ",\"groups\":" << kGroups << ",\"group_size\":" << kInner / kGroups
        << ",\"conv_dim\":" << kConvDim << ",\"in_proj_width\":" << kInProj
        << ",\"in_proj_split\":[\"z\",\"xBC\",\"dt\"],\"in_proj_widths\":[" << kInner << "," << kConvDim << "," << kHeads
        << "],\"xbc_split\":[\"x\",\"B\",\"C\"],\"xbc_widths\":[" << kInner << "," << kGroups * kState << ","
        << kGroups * kState << "],\"dt_softplus\":true,\"dt_clamp\":";
    if (kind == "dt_clamp") out << "0.001";
    else out << "null";
    out << "},\"attention\":{\"nope\":true,\"rope\":null,\"qk_norm\":false,\"head_dim\":" << kHeadDim << "},"
        << "\"router\":{\"score\":\"sigmoid\",\"selection_bias\":\"exp_probs_b.bias\",\"bias_after_score\":"
        << (kind == "bias_before" ? "false" : "true")
        << ",\"normalize_topk\":true,\"routed_scaling_factor\":2.5,\"top_k\":" << kUsed
        << ",\"expert_count\":" << kExpert << ",\"group_count\":1,\"group_used_count\":1},"
        << "\"experts\":{\"gated\":" << (kind == "gated" ? "true" : "false")
        << ",\"activation\":\"relu2\",\"roles\":[\"up\",\"down\"],\"blob_order\":[\"up\",\"down\"],"
        << "\"layers\":1,\"expert_count\":" << kExpert << ",\"expert_intermediate\":" << kFF
        << ",\"shared_count\":1,\"shared_intermediate\":" << kFF
        << ",\"shared_gated\":false,\"shared_activation\":\"relu2\"},"
        << "\"activation\":{\"mamba_gate\":\"silu\",\"mamba_conv\":\"silu\",\"moe\":\"relu2\",\"shared_expert\":\"relu2\"},"
        << "\"mtp\":" << (kind == "mtp" ? "{\"x\":1}" : "null") << ",\"vision\":null,"
        << "\"tensors\":" << tjson.str() << "}";
    return out.str();
}

std::string make_layout(const std::string& kind = "valid") {
    const uint64_t up = (uint64_t) kH * kFF / 32 * 34;
    const uint64_t dn = (uint64_t) kFF * kH / 32 * 34;
    if (kind == "v6") return "# experts v6: layer gu_type d_type offset blob\n2 8 8 0 " + std::to_string(up + dn) + "\n";
    if (kind == "blob") return "# experts v5: layer gu_type d_type offset blob_bytes\n2 8 8 0 " + std::to_string(up + dn - 1) + "\n";
    if (kind == "missing") return "# experts v5: layer gu_type d_type offset blob_bytes\n";
    return "# experts v5: layer gu_type d_type offset blob_bytes\n2 8 8 0 " + std::to_string(up + dn) + "\n";
}

std::string make_experts(const std::string& kind = "valid") {
    const uint64_t up = (uint64_t) kH * kFF / 32 * 34;
    const uint64_t dn = (uint64_t) kFF * kH / 32 * 34;
    uint64_t total = (up + dn) * kExpert;
    if (kind == "short") total -= 1;
    return std::string((size_t) total, '\0');
}

std::string build_pack(const std::filesystem::path& path, const std::string& kind = "valid",
                       bool drop_tensor = false, bool wrong_router_type = false, bool extra_tensor = false) {
    std::vector<TensorSpec> ts = make_tensors();
    if (drop_tensor) {
        ts.erase(std::remove_if(ts.begin(), ts.end(), [](const TensorSpec& t) { return t.name == "blk.0.ssm_d"; }), ts.end());
        uint64_t off = 0;
        for (TensorSpec& t : ts) { t.offset = off; off += t.bytes; }
    }
    if (wrong_router_type) {
        for (TensorSpec& t : ts)
            if (t.name == "blk.2.ffn_gate_inp.weight") { t.type = 8; t.bytes = (uint64_t) kH * kExpert / 32 * 34; }
        uint64_t off = 0;
        for (TensorSpec& t : ts) { t.offset = off; off += t.bytes; }
    }
    std::string meta = make_meta(ts, kind);
    if (extra_tensor) {
        const std::string needle = "\"tensors\":{";
        const std::string extra = "\"blk.2.ffn_gate_shexp.weight\":{\"type\":\"Q8_0\",\"type_id\":8,\"shape\":[64,32],\"bytes\":2176,\"offset\":0},";
        meta.insert(meta.find(needle) + needle.size(), extra);
    }
    uint64_t gguf_bytes = 0;
    for (const TensorSpec& t : ts) gguf_bytes = std::max(gguf_bytes, t.offset + t.bytes);
    if (extra_tensor) gguf_bytes = std::max<uint64_t>(gguf_bytes, 2176);
    std::vector<Section> sections = {
        {"meta", meta},
        {"gguf", std::string((size_t) gguf_bytes, '\0')},
        {"experts", make_experts(kind == "experts_short" ? "short" : "valid")},
        {"experts.layout", make_layout(kind == "layout_v6" ? "v6" : kind == "layout_blob" ? "blob" : kind == "layout_missing" ? "missing" : "valid")},
        {"tokenizer/vocab.json", "{}"},
        {"tokenizer/merges.txt", ""},
        {"tokenizer/token_type.json", "[]"},
        {"tokenizer/tokenizer.json", "{\"pre\": \"pixtral\"}"},
        {"tokenizer/chat_template.jinja", "{{ messages }}"},
    };
    return write_pack(path, sections) ? std::string() : std::string("write failed");
}

}  // namespace

int main() {
    // ---------------- metadata parsing (GgufFile, Cascade 3 release numbers)
    {
        const std::string p = "nemotron_h_moe.";
        const std::string pat = kCascade3Pattern;
        std::vector<uint64_t> kv(52), ff(52);
        for (size_t i = 0; i < 52; ++i) {
            kv[i] = pat[i] == '*' ? 2 : 0;
            ff[i] = (pat[i] == 'E' || pat[i] == '-') ? 1856 : 0;
        }
        const auto dir = std::filesystem::temp_directory_path() / "basalt_nemotronh_test";
        std::filesystem::create_directories(dir);
        // The metadata-only GGUF fixture writes u32 scalars (the parser accepts any numeric metadata type); the
        // float-valued scale and eps are checked through the pack-geometry path below.
        const std::vector<fixture::Kv> gg_md = {
            fixture::str("general.architecture", "nemotron_h_moe"),
            fixture::u32(p + "block_count", 52), fixture::u32(p + "embedding_length", 2688),
            fixture::u32(p + "vocab_size", 4), fixture::u32(p + "context_length", 1048576),
            fixture::u32(p + "attention.head_count", 32),
            fixture::u32arr(p + "attention.head_count_kv", kv),
            fixture::u32(p + "attention.key_length", 128), fixture::u32(p + "attention.value_length", 128),
            fixture::u32(p + "attention.layer_norm_rms_epsilon", 1),
            fixture::u32arr(p + "feed_forward_length", ff),
            fixture::u32(p + "ssm.conv_kernel", 4), fixture::u32(p + "ssm.state_size", 128),
            fixture::u32(p + "ssm.group_count", 8), fixture::u32(p + "ssm.inner_size", 4096),
            fixture::u32(p + "ssm.time_step_rank", 64),
            fixture::u32(p + "expert_count", 128), fixture::u32(p + "expert_used_count", 6),
            fixture::u32(p + "expert_feed_forward_length", 1856), fixture::u32(p + "expert_shared_count", 1),
            fixture::u32(p + "expert_shared_feed_forward_length", 3712),
            fixture::u32(p + "expert_group_count", 1), fixture::u32(p + "expert_group_used_count", 1),
            fixture::u32(p + "expert_weights_scale", 3), fixture::u32(p + "expert_weights_norm", 1),
            fixture::u32(p + "rope.dimension_count", 84),   // unused llama.cpp default; must be accepted
            fixture::str("tokenizer.ggml.pre", "tekken"),
        };
        fixture::write(dir / "cascade3.gguf", gg_md, {});
        const GgufFile gg((dir / "cascade3.gguf").string());
        Geometry g;
        const std::string err = parse_gguf_geometry(gg, g);
        check(err.empty(), "Cascade 3 metadata parses");
        if (!err.empty()) std::printf("  err: %s\n", err.c_str());
        check(g.n_layers == 52 && g.n_embd == 2688 && g.kinds == kCascade3Pattern, "52-layer M/E/* pattern");
        check(g.mamba_layers() == 23 && g.moe_layers() == 23 && g.attention_layers() == 6, "23 Mamba-2, 23 MoE, 6 attention");
        check(g.n_head == 32 && g.n_head_kv == 2 && g.head_dim == 128, "GQA heads 32/2 x 128 NoPE");
        check(g.ssm_conv == 4 && g.ssm_state == 128 && g.ssm_groups == 8 && g.ssm_inner == 4096 && g.ssm_heads == 64,
              "Mamba-2 geometry 64 heads x 64, groups 8, state 128, conv 4");
        check(g.ssm_head_dim() == 64 && g.ssm_group_size() == 512 && g.conv_dim() == 6144 && g.in_proj_width() == 10304,
              "derived Mamba widths (conv_dim 6144, in_proj 10304)");
        check(g.mamba_state_bytes() == 23ll * (64ll * 64 * 128 + 3 * 6144) * 4, "Mamba state = 46 MiB + conv history");
        check(g.kv_bytes_per_token_fp16() == 6144, "fp16 KV = 6 KiB per token");
        check(g.n_expert == 128 && g.n_used == 6 && g.n_shared == 1, "experts 128 top-6 plus shared");
        check(g.tokenizer_pre == "pixtral" && g.ignore_merges, "tekken source label normalizes to pixtral + ignore_merges");
        check(std::fabs(g.attention_scale() - 1.0f / std::sqrt(128.0f)) < 1e-7f, "NoPE attention scale 1/sqrt(128)");
        const model::ModelDesc d = describe_meta(gg);
        check(d.arch == "nemotronh" && d.n_layers == 52 && d.n_embd == 2688 && d.n_expert == 128 && d.n_expert_used == 6 &&
                  d.n_ff_exp == 1856 && d.n_expert_shared == 1 && d.context_length == 1048576,
              "describe_meta reports the release geometry");
        check(d.n_vocab == 4, "describe_meta reads vocab from tokenizer.ggml.tokens");

        // refusals
        {
            std::vector<fixture::Kv> bad = gg_md;
            for (fixture::Kv& k : bad)
                if (k.key == p + "attention.head_count_kv") k.arr[0] = 2;   // layer 0 becomes attention: wrong pattern
            fixture::write(dir / "bad_pattern.gguf", bad, {});
            const std::string e = validate_meta(GgufFile((dir / "bad_pattern.gguf").string()));
            check(has(e, "layer kinds"), "Cascade 3 dimensions refuse a different layer pattern");
        }
        {
            std::vector<fixture::Kv> bad = gg_md;
            bad.push_back(fixture::u32(p + "nextn_predict_layers", 1));
            fixture::write(dir / "bad_mtp.gguf", bad, {});
            check(has(validate_meta(GgufFile((dir / "bad_mtp.gguf").string())), "nextn_predict_layers"),
                  "a named next-n block is refused (no MTP section)");
        }
        {
            std::vector<fixture::Kv> bad = gg_md;
            for (fixture::Kv& k : bad) if (k.key == p + "expert_used_count") k.u = 200;
            fixture::write(dir / "bad_router.gguf", bad, {});
            check(has(validate_meta(GgufFile((dir / "bad_router.gguf").string())), "router keeps"),
                  "router top-k above expert_count is refused");
        }
        {
            std::vector<fixture::Kv> bad = gg_md;
            for (fixture::Kv& k : bad) if (k.key == p + "ssm.state_size") k.u = 0;
            fixture::write(dir / "bad_ssm.gguf", bad, {});
            check(has(validate_meta(GgufFile((dir / "bad_ssm.gguf").string())), "ssm.state_size"),
                  "missing Mamba state size is refused");
        }
        // dense nemotron_h: M - * (no experts)
        {
            const std::string dp = "nemotron_h.";
            std::vector<fixture::Kv> dm = {
                fixture::str("general.architecture", "nemotron_h"),
                fixture::u32(dp + "block_count", 3), fixture::u32(dp + "embedding_length", 64),
                fixture::u32(dp + "vocab_size", 4), fixture::u32(dp + "attention.head_count", 2),
                fixture::u32arr(dp + "attention.head_count_kv", {0, 0, 2}),
                fixture::u32(dp + "attention.key_length", 16), fixture::u32(dp + "attention.value_length", 16),
                fixture::u32(dp + "attention.layer_norm_rms_epsilon", 1),
                fixture::u32arr(dp + "feed_forward_length", {0, 32, 0}),
                fixture::u32(dp + "ssm.conv_kernel", 4), fixture::u32(dp + "ssm.state_size", 4),
                fixture::u32(dp + "ssm.group_count", 2), fixture::u32(dp + "ssm.inner_size", 32),
                fixture::u32(dp + "ssm.time_step_rank", 2),
            };
            fixture::write(dir / "dense.gguf", dm, {});
            Geometry dg;
            const std::string de = parse_gguf_geometry(GgufFile((dir / "dense.gguf").string()), dg);
            check(de.empty() && dg.kinds == "M-*" && dg.moe_layers() == 0, "dense nemotron_h M-* parses with no experts");
            dm.push_back(fixture::u32(dp + "expert_count", 4));
            dm.push_back(fixture::u32(dp + "expert_used_count", 2));
            dm.push_back(fixture::u32(dp + "expert_feed_forward_length", 32));
            fixture::write(dir / "dense_bad.gguf", dm, {});
            check(has(parse_gguf_geometry(GgufFile((dir / "dense_bad.gguf").string()), dg), "dense architecture"),
                  "expert_count on the dense nemotron_h architecture is refused");
        }
        // tmp clean
        (void) dir;
    }

    // ---------------- synthetic pack + tensor/expert mapping + plan semantics + refusal
    const auto dir = std::filesystem::temp_directory_path() / "basalt_nemotronh_test";
    std::filesystem::create_directories(dir);
    const std::string pack_path = (dir / "tiny.basalt").string();
    check(build_pack(pack_path).empty(), "synthetic pack written");
    {
        Pack p;
        std::string err;
        const bool ok = open_pack(pack_path, p, err);
        check(ok, "open_pack validates the converter layout");
        if (!ok) std::printf("  open_pack: %s\n", err.c_str());
        if (ok) {
            const Geometry& g = p.geo;
            check(g.n_layers == 3 && g.kinds == "M*E" && g.mamba_layers() == 1 && g.moe_layers() == 1, "synthetic geometry");
            check(p.find("blk.2.ffn_gate_inp.weight") && p.find("blk.2.exp_probs_b.bias") &&
                      p.find("blk.2.ffn_up_shexp.weight") && p.find("blk.2.ffn_down_shexp.weight"),
                  "router/bias/shared-expert tensor names are mapped");
            check(p.find("blk.0.ssm_in.weight") && p.find("blk.0.ssm_conv1d.weight") && p.find("blk.0.ssm_norm.weight") &&
                      p.find("blk.0.ssm_a") && p.find("blk.0.ssm_d") && p.find("blk.0.ssm_dt.bias"),
                  "Mamba tensor names are mapped");
            check(p.find("blk.1.attn_q.weight") && p.find("blk.1.attn_output.weight") &&
                      !p.find("blk.1.attn_q_norm.weight"),
                  "NoPE attention tensor names are mapped without q/k norm");
            check(p.experts.size() == 3 && p.experts[2].listed && !p.experts[0].listed && !p.experts[1].listed,
                  "experts only on the E layer");
            check(p.experts[2].up_type == 8 && p.experts[2].down_type == 8 && p.experts[2].blob_bytes == 4352 &&
                      p.experts[2].up_bytes == 2176 && p.experts[2].down_bytes == 2176,
                  "expert blob [up|down] is 2176 + 2176 bytes of Q8_0");
            check(p.experts_range.bytes == 4352ull * kExpert, "experts section = n_expert blobs");

        }
    }
    // refusal cases on mutated packs
    auto refused_pack = [&](const char* name, const char* kind, bool drop, bool router_type, bool extra, const char* want) {
        const std::string path = (dir / (std::string(name) + ".basalt")).string();
        check(build_pack(path, kind, drop, router_type, extra).empty(), (std::string(name) + ": pack written").c_str());
        Pack p;
        std::string err;
        const bool ok = open_pack(path, p, err);
        check(!ok && has(err, want), want);
        if (ok) std::printf("  unexpectedly opened %s\n", name);
        else if (!has(err, want)) std::printf("  err was: %s\n", err.c_str());
    };
    refused_pack("dt_clamp", "dt_clamp", false, false, false, "dt_clamp");
    refused_pack("bias_before", "bias_before", false, false, false, "bias_after_score");
    refused_pack("gated", "gated", false, false, false, "gated");
    refused_pack("mtp", "mtp", false, false, false, "MTP");
    refused_pack("layout_v6", "layout_v6", false, false, false, "version 6");
    refused_pack("layout_blob", "layout_blob", false, false, false, "blob");
    refused_pack("layout_missing", "layout_missing", false, false, false, "does not list");
    refused_pack("experts_short", "experts_short", false, false, false, "experts section");
    refused_pack("drop_tensor", "valid", true, false, false, "lacks tensor blk.0.ssm_d");
    refused_pack("router_type", "valid", false, true, false, "expected F32 or BF16");
    refused_pack("extra_tensor", "valid", false, false, true, "ffn_gate_shexp");

    // ---------------- adapter answers and clean loader refusal
    {
        std::unique_ptr<model::ModelAdapter> a = models::nemotronh::make_adapter();
        check(a != nullptr, "make_adapter returns an adapter");
        if (a) {
            check(std::string(a->arch()) == "nemotronh", "adapter reports the Basalt id nemotronh");
            check(model::find_adapter("nemotron_h_moe") && model::find_adapter("nemotron_h"),
                  "adapter registers the nemotron_h_moe and nemotron_h aliases");
            if (!model::find_adapter("nemotronh")) model::register_adapter(std::move(a));
            const model::ModelAdapter* ad = model::find_adapter("nemotronh");
            check(ad != nullptr, "adapter registered under nemotronh");
            if (ad) {
                const auto pi = ad->pretokenizer();
                check(std::string(pi.name) == "pixtral" && pi.split == &program::tokenizer::pretok_pixtral && pi.ignore_merges,
                      "pixtral pre-tokenizer with single_digit split and ignore_merges");
                const auto pres = ad->pretokenizers();
                check(pres.size() == 3 && pres[0].name == std::string("pixtral") && pres[1].name == std::string("tekken") &&
                          pres[2].name == std::string("nemotronh") && pres[1].split == &program::tokenizer::pretok_pixtral &&
                          pres[1].ignore_merges,
                      "pretokenizers() registers pixtral, tekken and nemotronh");
                const auto tn = ad->token_names();
                check(tn.eos.size() == 2 && tn.eos[0] == "<|im_end|>" && tn.eos[1] == "</s>" &&
                          tn.turn == "<|im_start|>" && tn.reply_role == "assistant" && tn.system_role == "system",
                      "ChatML tokens: <|im_end|>/</s>, <|im_start|>, assistant/system");
                check(ad->tokenizer_spec().vocab_key == "tokenizer.ggml.tokens" &&
                          ad->tokenizer_spec().chat_format == "nemotronh", "tokenizer spec");
                const auto gm = ad->gpu_modes();
#if defined(BASALT_TEGEL_OLDGPU)
                check(gm.peer == 0 && gm.split == 2 && gm.tensor == 0 && ad->max_slots() == 1, "one card or a split over two, one slot");
#else
                check(gm.peer == 0 && gm.split == 0 && gm.tensor == 0 && ad->max_slots() == 1, "one card, one slot");
#endif
                const auto kf = ad->kv_formats();
                check(kf.size() == 1 && std::string(kf[0].name) == "fp16", "--kv fp16 only");
                const auto tf = ad->tool_form();
                check(tf.call_open == "<tool_call>\n" && tf.fn_open == "<function=" && tf.param_open == "<parameter=",
                      "Qwen-family <tool_call><function=...> tool form");
                check(tf.after_calls == "\n", "a line break may stand between the last call and the turn's end");
                // finish_flags: kv validation
                auto o = ad->make_options();
                o->model = pack_path;
                o->kv = "int8";
                check(ad->finish_flags(*o).value_or(0) == 2, "an unsupported --kv is refused");
                o->kv = "fp16";
                check(!ad->finish_flags(*o), "--kv fp16 is taken");
                // adapter validate/describe via a pack virtual view (GgufFile over meta.gguf_kv needs full metadata;
                // here validate_meta is exercised by the metadata tests above and pack parser).
            }
        }
#if defined(BASALT_TEGEL_OLDGPU)
        {   // a chat stored under one division of the layers between two cards comes back under another
            const models::nemotronh::oldgpu::MambaShape shape{1, 1};
            constexpr int kLayers = 7;
            const size_t s = static_cast<size_t>(shape.scan_floats()), h = static_cast<size_t>(shape.conv_floats());
            std::vector<float> scan(kLayers * s), history(kLayers * h);
            for (size_t i = 0; i < scan.size(); ++i) scan[i] = static_cast<float>(i / s);
            for (size_t i = 0; i < history.size(); ++i) history[i] = static_cast<float>(100 + i / h);
            const auto packed = [&](int cut) {
                std::vector<core::DeviceRegion> r;
                models::nemotronh::oldgpu::Stage::state_regions(scan.data(), history.data(), cut, shape, r);
                models::nemotronh::oldgpu::Stage::state_regions(scan.data() + static_cast<size_t>(cut) * s, history.data() + static_cast<size_t>(cut) * h, kLayers - cut, shape, r);
                std::vector<uint8_t> bytes;
                for (const core::DeviceRegion& x : r) bytes.insert(bytes.end(), static_cast<const uint8_t*>(x.dev), static_cast<const uint8_t*>(x.dev) + x.bytes);
                return bytes;
            };
            const std::vector<uint8_t> one = packed(kLayers);
            bool same = one.size() == (scan.size() + history.size()) * 4;
            for (int cut = 0; cut < kLayers; ++cut) same = same && packed(cut) == one;
            check(same, "the running state's bytes are the same wherever the layers are divided");
        }
        // pre-device flag refusals (no CUDA contact in host tests)
        {
            model::LoadRequest req;
            req.paths = {pack_path};
            models::nemotronh::oldgpu::Model m;
            core::LoadPlan reads;
            std::vector<std::unique_ptr<model::ModelSession>> sessions;
            check(m.plan(model::LoadRequest{}, reads, sessions).status == model::Status::Error,
                  "no model path is an error");
            model::LoadRequest vis = req;
            vis.vision = true;
            check(m.plan(vis, reads, sessions).status == model::Status::Error, "--vision is refused (text-only model)");
            model::LoadRequest dr = req;
            dr.draft = true;
            check(m.plan(dr, reads, sessions).status == m.plan(req, reads, sessions).status,
                  "asking for a pack's drafter changes nothing: this one has none, and its windows hold lookup drafts");
            model::LoadRequest slots = req;
            slots.sessions = 2;
            check(m.plan(slots, reads, sessions).status == model::Status::Refused, "two slots are refused (one slot)");
            check(m.plan(req, reads, sessions).status == model::Status::NotImplemented, "sizes the kernels do not have are refused");
        }
#endif
    }


    // ---------------- real Cascade 3 geometry
    {
        Geometry c3;
        c3.source_arch = kGgufArchMoe;
        c3.n_layers = 52;
        c3.kinds = kCascade3Pattern;
        c3.n_embd = 2688;
        c3.n_vocab = 131072;
        c3.context_length = 1048576;
        c3.rms_eps = 1e-5f;
        c3.n_head = 32;
        c3.n_head_kv = 2;
        c3.head_dim = 128;
        c3.ssm_conv = 4;
        c3.ssm_state = 128;
        c3.ssm_groups = 8;
        c3.ssm_inner = 4096;
        c3.ssm_heads = 64;
        c3.n_expert = 128;
        c3.n_used = 6;
        c3.n_ff_exp = 1856;
        c3.n_shared = 1;
        c3.n_ff_shexp = 3712;
        c3.latent = 0;
        c3.expert_norm = true;
        c3.expert_scale = 2.5f;
        c3.group_count = 1;
        c3.group_used = 1;
        c3.router_sigmoid = true;
        c3.router_bias_after_score = true;
        c3.experts_gated = false;
        c3.experts_relu2 = true;
        c3.tokenizer_pre = "pixtral";
        c3.ignore_merges = true;
        check(c3.mamba_layers() == 23 && c3.moe_layers() == 23 && c3.attention_layers() == 6 &&
                  c3.in_proj_width() == 10304 && c3.conv_dim() == 6144 &&
                  c3.mamba_layer_state_bytes() == 2170880 && c3.mamba_state_bytes() == 23ll * 2170880,
              "Cascade 3 state layout: 2,170,880 B per Mamba layer, 49,930,240 B total scan+conv state");
        ExpertLayer c3el;
        c3el.listed = true;
        c3el.up_type = 2;   // Q4_0
        c3el.down_type = 2;
        c3el.offset = 0;
        c3el.up_bytes = (uint64_t) 2688 * 1856 / 32 * 18;
        c3el.down_bytes = c3el.up_bytes;
        c3el.blob_bytes = c3el.up_bytes + c3el.down_bytes;
        check(c3el.blob_bytes == 5612544, "Cascade 3 Q4_0 expert blob is 5,612,544 B ([up|down])");
    }

    std::filesystem::remove_all(dir);
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
