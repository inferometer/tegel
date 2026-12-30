// src/models/mistral5/oldgpu/drafter_test.cpp - which drafter files the model takes, and that one is planned without a card: a small
// made-up drafter in a pack of its own. No device. `drafter_test PACK DRAFTER` plans real files in the same way.
#include "models/mistral5/oldgpu/drafter.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using namespace basalt::models::mistral5;
using basalt::models::mistral5::oldgpu::Drafter;

namespace {

constexpr int E = 256, kVocab = 4096, kLayers = 6;   // the sublayers M-M*E-, so 0, 2 and 3 are mixers
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) ++failures, std::printf("FAILED: %s\n", what.c_str());
}

struct TempDir {
    fs::path path = fs::temp_directory_path() / ("tegel-drafter-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    TempDir() { fs::create_directories(path); }
    ~TempDir() { std::error_code ignored; fs::remove_all(path, ignored); }
};

/// The drafter's section and the records of it, every tensor BF16.
struct Made {
    std::string section, records;
    void add(const std::string& name, int64_t values) {
        records += (records.empty() ? "\"" : ",\"") + name + "\":{\"type\":\"BF16\",\"offset\":" + std::to_string(section.size()) + ",\"bytes\":" + std::to_string(2 * values) + "}";
        section.resize((section.size() + static_cast<size_t>(2 * values) + 255) / 256 * 256);
    }
};
Made made(int taps, int width) {
    Made m;
    m.add("fc.weight", int64_t{width} * width * taps), m.add("hidden_norm.weight", width), m.add("norm.weight", width);
    m.add("candidate_selector.hidden_projection.weight", 256 * width);
    m.add("candidate_selector.predecessor_codebook", kVocab * 256), m.add("candidate_selector.successor_codebook", kVocab * 256);
    const auto l = [&](const char* name, int64_t n) { m.add(std::string("layers.0.") + name, n); };
    l("self_attn.q_proj.weight", 512 * width), l("self_attn.k_proj.weight", 128 * width), l("self_attn.v_proj.weight", 128 * width), l("self_attn.o_proj.weight", 512 * width);
    l("self_attn.q_norm.weight", 128), l("self_attn.k_norm.weight", 128), l("input_layernorm.weight", width), l("post_attention_layernorm.weight", width);
    l("mlp.gate_proj.weight", 512 * width), l("mlp.up_proj.weight", 512 * width), l("mlp.down_proj.weight", 512 * width);
    for (const char* conv : {"attention_conv", "mlp_conv"}) l((std::string(conv) + ".kernel_projection.weight").c_str(), width / 4 * width), l((std::string(conv) + ".base_kernel").c_str(), 4 * width);
    return m;
}

std::string write(const fs::path& path, const std::vector<std::pair<std::string, std::string>>& sections) {
    using namespace basalt::core;
    std::string file(static_cast<size_t>(kHeaderBytes), '\0');
    FileHeader h{};
    std::memcpy(h.magic, kModelMagic, 8);
    h.version = kModelVersion, h.n_sections = static_cast<uint32_t>(sections.size());
    for (size_t i = 0; i < sections.size(); ++i) {
        file.resize((file.size() + kSectionAlign - 1) / kSectionAlign * kSectionAlign);
        SectionEntry e{};
        std::memcpy(e.name, sections[i].first.data(), sections[i].first.size());
        e.offset = file.size(), e.bytes = sections[i].second.size();
        std::memcpy(file.data() + sizeof h + i * sizeof e, &e, sizeof e);
        file += sections[i].second;
    }
    h.file_bytes = file.size();
    std::memcpy(file.data(), &h, sizeof h);
    std::ofstream(path, std::ios::binary).write(file.data(), static_cast<std::streamsize>(file.size()));
    return path.string();
}

/// A drafter's pack that reads `targets`; `mode`: its tap_mode, or none.
std::string drafter(const fs::path& path, const std::vector<int>& targets, const std::string& mode, const std::vector<int32_t>& list, int width = E) {
    const Made m = made(static_cast<int>(targets.size()), width);
    std::string of;
    for (const int t : targets) of += (of.empty() ? "" : ",") + std::to_string(t);
    const std::string meta = R"({"format":"basalt","version":2,"dflash2":{"layers":1,"block":16,"mask_token_id":9,"target_layers":[)" + of +
                             R"(],"window":2048,"causal":true,"heads":4,"kv_heads":1,"head_dim":128,"ff":512,"rope_theta":10000.0,"eps":1e-06,"conv_group":16,"rank":256,"top_k":16)" +
                             (mode.empty() ? "" : R"(,"tap_mode":")" + mode + "\"") + R"(,"tensors":{)" + m.records + "}}}";
    std::vector<std::pair<std::string, std::string>> sections{{"dflash2", m.section}, {"meta", meta}};
    if (!list.empty()) sections.emplace_back("mtp/draft_vocab", std::string(reinterpret_cast<const char*>(list.data()), list.size() * 4));
    return write(path, sections);
}

int plan_files(const char* pack_path, const char* path) {
    Pack pack;
    Drafter d;
    std::string err;
    if (!open_pack(pack_path, pack, err) || !d.find(path, pack, err)) return std::printf("%s\n", err.c_str()), 1;
    for (const int chunk : {512, 1024, 8192}) {
        Drafter one;
        uint64_t bytes = 0, context = 0;
        if (!one.find(path, pack, err) || !one.need(chunk, 262144, 1, bytes, context, err)) return std::printf("%s\n", err.c_str()), 1;
        std::printf("chunks of %d: %.1f MiB on the card, %.1f of them for a checkpoint's copy of its context, %d listed tokens\n", chunk, static_cast<double>(bytes) / 1048576.0,
                    static_cast<double>(context) / 1048576.0, one.listed());
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 3) return plan_files(argv[1], argv[2]);
    const TempDir dir;
    Pack pack;
    std::string err;
    pack.geo.pattern = "M-M*E-";
    check(parse_pattern(pack.geo.pattern, pack.geo.blocks, pack.geo.n_moe, err), "the pattern: " + err);
    pack.geo.n_embd = E, pack.geo.n_vocab = kVocab;
    TensorRef head;
    head.name = "output", head.type = basalt::oldgpu::kQ8, head.bytes = basalt::oldgpu::matrix_bytes(head.type, kVocab, E);
    pack.tensors[head.name] = head;
    const std::vector<int32_t> list{5, 9, 4095, 70};
    int files = 0;
    const auto name = [&] { return dir.path / (std::to_string(files++) + ".basalt"); };

    const std::string good = drafter(name(), {0, 3, kLayers}, "readout", list);
    {
        Drafter d;
        check(d.find(good, pack, err) && d.listed() == 4 && !d.form().empty(), "a drafter that reads two mixers and the head's rows: " + err);
        uint64_t one = 0, context = 0;
        check(d.need(8192, 16384, 1, one, context, err), "its plan: " + err);
        check(context == uint64_t{2} * 2304 * 128 * 2, "a copy of its context: " + std::to_string(context));
        Drafter e;
        uint64_t three = 0;
        check(e.find(good, pack, err) && e.need(8192, 16384, 3, three, context, err) && three == one + 2 * context, "a copy more for each further conversation");
        const uint64_t weights = uint64_t{2} * (3 * E * E + 256 * E) + uint64_t{2} * E * (512 + 128 + 128 + 512 + 3 * 512 + 2 * E / 4);
        check(one > weights + context + (4 + 4096) * uint64_t{272} && one < 64u << 20, "its bytes: " + std::to_string(one));
    }
    const auto refused = [&](const std::string& path, const std::string& word, const std::string& what) {
        Drafter d;
        err.clear();
        check(!d.find(path, pack, err) && err.find(word) != std::string::npos && err.find(path) == 0, what + ": " + err);
    };
    refused(drafter(name(), {1, 3}, "readout", list), "layer 1 has no mixer", "a target layer that is an MLP");
    refused(drafter(name(), {0, kLayers + 1}, "readout", list), "outside the model", "a target layer the model lacks");
    refused(drafter(name(), {0, 3}, "", list), "another kind of model", "a drafter that reads layers' outputs");
    refused(drafter(name(), {0, 3}, "readout", {}), "mtp/draft_vocab", "a drafter without a list of tokens");
    refused(drafter(name(), {0, 3}, "readout", {5, kVocab}), "token 4096", "a list for another vocabulary");
    refused(write(name(), {{"meta", R"({"format":"basalt","version":2})"}}), "no DFlash 2", "a pack without a block drafter");
    {   // its tensors are another model's
        Drafter d;
        uint64_t bytes = 0, context = 0;
        const std::string wide = drafter(name(), {0, 3}, "readout", list, 2 * E);
        check(d.find(wide, pack, err) && !d.need(8192, 16384, 1, bytes, context, err) && !err.empty(), "a drafter of another width is refused by its plan: " + err);
    }
    std::printf("mistral5 oldgpu drafter: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
