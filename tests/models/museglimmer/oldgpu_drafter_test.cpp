// tests/models/museglimmer/oldgpu_drafter_test.cpp - a small made-up drafter as its public files hold it: the matrices in Q4_K with
// the convolutions and the selector in Q4_K, BF16 or Q8_0, or all in NVFP4 planes and BF16. Each is planned as it would be loaded, and its codebooks' rows
// have the values of the plain decoders. And the forms of a token embedding. No device.
#include "basalt/artifact/dequant.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "models/museglimmer/oldgpu/stage.hpp"
#include "oldgpu/dflash2.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

namespace {
using namespace basalt::models::museglimmer;
using basalt::oldgpu::Codebook, basalt::oldgpu::Dflash2;

constexpr int kF32 = 0, kQ8_0 = 8, kQ4_K = 12, kBf16 = 30, kPlanes = static_cast<int>(basalt::backend::QuantFormat::NVFP4_PLANES);
constexpr int E = 256, kVocab = 300, kRank = 256;

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) ++failures, std::printf("FAIL %s\n", what.c_str());
}

uint64_t row_bytes(int type, uint64_t n) { return type == kF32 ? 4 * n : type == kBf16 ? 2 * n : type == kQ8_0 ? n / 32 * 34 : type == kPlanes ? n / 64 * 36 : n / 256 * 144; }

struct Made {
    Pack pack;
    std::vector<uint8_t> file;
    void add(const std::string& name, int type, uint64_t n_in, uint64_t n_out) {
        TensorRef t;
        t.name = "dflash." + name, t.type = type, t.shape = {n_in, n_out}, t.offset = file.size(), t.bytes = row_bytes(type, n_in) * n_out;
        file.resize(file.size() + (t.bytes + 31) / 32 * 32);
        pack.tensors[t.name] = t;
        if (type == kPlanes) add(name.substr(0, name.rfind('.')) + ".scale", kF32, 1, 1);
    }
};

/// One layer, 2 heads, 1 K/V head; the NVFP4 release's pack has a feature projection a layer.
Made made(int convs, int selector, int rest = kQ4_K) {
    Made m;
    Geometry& g = m.pack.geo;
    g.n_embd = E, g.n_vocab = kVocab;
    DraftGeometry& d = g.draft;
    d.layers = 1, d.block = 16, d.n_head = 2, d.n_kv = 1, d.hd = 128, d.n_ff = 512, d.window = 64, d.conv_kernel = 2, d.conv_group = 16, d.rank = kRank, d.top_k = 16, d.rope_base = 5e5f;
    if (rest != kPlanes) m.add("fc.weight", rest, 5 * E, E);
    for (int j = 0; rest == kPlanes && j < 5; ++j) m.add("fc." + std::to_string(j) + ".weight", rest, E, E);
    m.add("hidden_norm.weight", kF32, E, 1), m.add("norm.weight", kF32, E, 1);
    m.add("selector.hidden.weight", selector, E, kRank);
    m.add("selector.pred", selector, kRank, kVocab), m.add("selector.succ", selector, kRank, kVocab);
    const std::string b = "blk.0.";
    m.add(b + "attn_q.weight", rest, E, 256), m.add(b + "attn_k.weight", rest, E, 128), m.add(b + "attn_v.weight", rest, E, 128), m.add(b + "attn_output.weight", rest, 256, E);
    m.add(b + "ffn_gate.weight", rest, E, 512), m.add(b + "ffn_up.weight", rest, E, 512), m.add(b + "ffn_down.weight", rest, 512, E);
    m.add(b + "attn_conv.weight", convs, E, 64), m.add(b + "ffn_conv.weight", convs, E, 64);
    m.add(b + "attn_norm.weight", kF32, E, 1), m.add(b + "post_attention_norm.weight", kF32, E, 1);
    m.add(b + "attn_q_norm.weight", kF32, 128, 1), m.add(b + "attn_k_norm.weight", kF32, 128, 1);
    m.add(b + "attn_conv.base", kF32, 4 * E, 1), m.add(b + "ffn_conv.base", kF32, 4 * E, 1);
    std::mt19937 rng(3);
    for (uint8_t& v : m.file) v = static_cast<uint8_t>(rng());
    const TensorRef& t = *m.pack.find("dflash.selector.pred");   // scales that are numbers
    for (uint64_t at = t.offset; at < t.offset + t.bytes; at += selector == kBf16 ? 2 : selector == kQ8_0 ? 34 : 144) {
        const uint16_t h = selector == kBf16 ? static_cast<uint16_t>(0x3C00 + rng() % 512) : basalt::kernels::f16_from_f32(0.01f * static_cast<float>(1 + rng() % 9));
        std::memcpy(m.file.data() + at, &h, 2);
        if (selector == kQ4_K) std::memcpy(m.file.data() + at + 2, &h, 2);
    }
    return m;
}

bool planned(const Made& m, uint64_t& bytes, std::string& err, uint64_t* context = nullptr) {
    const DraftGeometry& g = m.pack.geo.draft;
    Dflash2::Setup s;
    basalt::oldgpu::Dflash2Shape& sh = s.shape;
    sh.layers = g.layers, sh.block = g.block, sh.n_head = g.n_head, sh.n_kv = g.n_kv, sh.hd = g.hd, sh.n_ff = g.n_ff, sh.window = g.window;
    sh.conv_group = g.conv_group, sh.rank = g.rank, sh.top_k = g.top_k, sh.taps = kTaps, sh.rope_base = g.rope_base, sh.width = E, sh.vocab = kVocab;
    s.pack = [all = oldgpu::tensors(m.pack, m.file.data())](const std::string& name, basalt::oldgpu::PackTensor& out) { return all("dflash." + name, out); };
    s.context = 256, s.chunk = 64;
    return Dflash2::need(s, bytes, err, context);
}

void codebook(int type) {
    const Made m = made(type, type);
    const std::string name = "type " + std::to_string(type);
    Codebook c;
    std::string err;
    const auto pack = oldgpu::tensors(m.pack, m.file.data());
    check(c.open(pack, "dflash.selector.pred", kVocab, kRank, err), name + ": " + err);
    const uint8_t* w = m.file.data() + m.pack.find("dflash.selector.pred")->offset;
    bool same = true;
    for (int token = 0; token < kVocab; ++token) {
        float got[kRank], want[kRank];
        c.row(token, got);
        const uint8_t* row = w + static_cast<size_t>(token) * row_bytes(type, kRank);
        if (type == kBf16) basalt::dequantize_bf16(row, want, kRank);
        if (type == kQ4_K) basalt::dequantize_q4_K(row, want);
        for (int i = 0; type == kQ8_0 && i < kRank; i += 32) basalt::dequantize_q8_0(row + i / 32 * 34, want + i);
        same = same && std::memcmp(got, want, sizeof got) == 0;
    }
    check(same, name + ": a codebook's rows have the decoder's bits");
    check(!c.open(pack, "dflash.selector.pred", kVocab + 1, kRank, err), name + ": a codebook of another size is refused");
}

/// Rows of int8 with the scale 0.5 beside them are read, and refused before a request when the scale is not there.
void embedding() {
    constexpr int kInt8 = static_cast<int>(basalt::backend::QuantFormat::I8);
    Pack p;
    p.geo.n_embd = E, p.geo.n_vocab = kVocab;
    std::vector<uint8_t> file(static_cast<size_t>(E * kVocab + 4));
    for (size_t i = 0; i < file.size(); ++i) file[i] = static_cast<uint8_t>(i * 7);
    const float scale = 0.5f;
    std::memcpy(file.data() + E * kVocab, &scale, 4);
    const auto add = [&](const std::string& name, int type, uint64_t offset, uint64_t bytes) {
        TensorRef t;
        t.name = name, t.type = type, t.offset = offset, t.bytes = bytes;
        p.tensors[name] = t;
    };
    std::string err;
    check(!oldgpu::embedding_known(p, file.data(), err), "a pack without an embedding is refused");
    add("token_embd.weight", kInt8, 0, E * kVocab);
    check(!oldgpu::embedding_known(p, file.data(), err) && err.find("token_embd.scale") != std::string::npos, "an embedding without its scale is refused: " + err);
    add("token_embd.scale", kF32, E * kVocab, 4);
    check(oldgpu::embedding_known(p, file.data(), err), "int8 rows with a scale: " + err);
    const int32_t token = 5;
    float got[E];
    bool same = oldgpu::embedding_rows(p, file.data(), &token, 1, got, err);
    for (int i = 0; i < E; ++i) same = same && got[i] == 0.5f * static_cast<float>(static_cast<int8_t>(file[static_cast<size_t>(token * E + i)]));
    check(same, "a token's row has the codes times the scale: " + err);
    add("token_embd.weight", kQ4_K, 0, row_bytes(kQ4_K, E) * kVocab);
    check(!oldgpu::embedding_known(p, file.data(), err), "an embedding in Q4_K is refused");
    add("token_embd.weight", kBf16, 0, 2 * E * kVocab - 2);
    check(!oldgpu::embedding_known(p, file.data(), err), "a BF16 embedding of another size is refused");
}

/// NVFP4 planes hold more rows than the vocabulary, up to whole tiles of 128.
void filled_up() {
    namespace planes = basalt::kernels::nvfp4p;
    constexpr int64_t rows = 384;
    constexpr float kE2m1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f}, scale = 0.25f;
    std::vector<uint8_t> file(planes::bytes(rows, E) + 4);
    const size_t scales = planes::scale_offset(rows, E);
    std::mt19937 rng(5);
    for (size_t i = 0; i < file.size(); ++i) file[i] = static_cast<uint8_t>(i < scales ? rng() : 0x20 + rng() % 0x40);
    std::memcpy(file.data() + planes::bytes(rows, E), &scale, 4);
    Pack p;
    p.geo.n_embd = E, p.geo.n_vocab = kVocab;
    TensorRef t;
    t.name = "token_embd.weight", t.type = kPlanes, t.shape = {E, rows}, t.bytes = planes::bytes(rows, E);
    p.tensors[t.name] = t;
    t.name = "token_embd.scale", t.type = kF32, t.shape = {1}, t.offset = planes::bytes(rows, E), t.bytes = 4;
    p.tensors[t.name] = t;
    std::string err;
    check(oldgpu::embedding_known(p, file.data(), err), "planes with rows after the vocabulary: " + err);
    for (const int32_t token : {0, 130, kVocab - 1}) {
        float got[E];
        bool same = oldgpu::embedding_rows(p, file.data(), &token, 1, got, err);
        for (int64_t i = 0; i < E; ++i) {
            const uint8_t s = file[scales + static_cast<size_t>(planes::scale_index(token, i / 16, E))], c = file[static_cast<size_t>(token * E / 2 + i / 2)] >> i % 2 * 4 & 15;
            const float want = std::ldexp(1.0f + static_cast<float>(s & 7) / 8.0f, (s >> 3) - 7) * kE2m1[c & 7] * scale;
            same = same && got[i] == (c & 8 ? -want : want);
        }
        check(same, "planes: the row of token " + std::to_string(token) + ": " + err);
    }
    p.tensors["token_embd.weight"].shape = {E, rows + 128};
    check(!oldgpu::embedding_known(p, file.data(), err), "planes with another tile of rows than the vocabulary needs are refused");
}

}  // namespace

int main() {
    std::string err;
    uint64_t q4 = 0, bf16 = 0, q8 = 0, none = 0, rings = 0, longer = 0;
    check(planned(made(kQ4_K, kQ4_K), q4, err, &rings), "all in Q4_K: " + err);
    check(planned(made(kBf16, kBf16), bf16, err), "convolutions and selector in BF16: " + err);
    check(planned(made(kQ8_0, kQ8_0), q8, err), "convolutions and selector in Q8_0: " + err);
    check(q4 < bf16, "the plan counts the wider matrices");
    check(planned(made(kBf16, kBf16, kPlanes), none, err), "in the NVFP4 release's form: " + err);
    Made wide = made(kQ4_K, kQ4_K);
    const DraftGeometry was = wide.pack.geo.draft;
    wide.pack.geo.draft.window += 1024;
    check(planned(wide, none, err, &longer), "a longer window: " + err);
    const uint64_t scratch = oldgpu::attend_scratch_bytes(was.block, was.window + 1024 + was.block, was.n_kv) - oldgpu::attend_scratch_bytes(was.block, was.window + was.block, was.n_kv);
    constexpr uint64_t kMore = 1024 * 128 * 2 * 2;
    check(none - q4 - scratch == kMore, "the plan counts the rings once");
    check(longer - rings == kMore, "and names them, for a model that keeps a copy");
    check(!planned(made(kQ4_K, 99), none, err) && err.find("selector") != std::string::npos, "an unknown type is refused by the tensor's name: " + err);
    for (const int type : {kQ4_K, kBf16, kQ8_0}) codebook(type);
    embedding();
    filled_up();
    std::printf("museglimmer oldgpu drafter: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
