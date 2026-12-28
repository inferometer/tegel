// tests/models/museglimmer/oldgpu_tower_parity.cpp - the vision tower of oldgpu/tower.hpp on the card against the same steps
// on the CPU, with a small synthetic tower in Q8_0: a picture that spans several windows and more rows than a product takes
// at once, and a video group of two frames with its 2 x 2 pool. FP32 products must agree to rounding; the rounded products
// of a long prompt must stay close. 77: no card. With --file GGUF it reads the release's projector file instead (CPU only),
// and with --raw too it writes a picture's rows for a comparison with llama.cpp's.
#include "basalt/artifact/gguf_reader.hpp"
#include "models/museglimmer/oldgpu/tower.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

using basalt::models::museglimmer::oldgpu::Tower;
using basalt::oldgpu::PackTensor;

std::mt19937 rng(20261229);
std::map<std::string, std::vector<uint8_t>> held;
std::map<std::string, int> types;

void f32(const std::string& name, size_t n, float mid, float spread) {
    std::vector<uint8_t>& b = held[name];
    b.resize(n * 4);
    std::uniform_real_distribution<float> d(-spread, spread);
    for (size_t i = 0; i < n; ++i) {
        const float v = mid + d(rng);
        std::memcpy(&b[i * 4], &v, 4);
    }
    types[name] = 0;
}

// [n_out][n_in] in Q8_0: blocks of an FP16 scale and 32 int8
void q8(const std::string& name, int n_out, int n_in) {
    std::vector<uint8_t>& b = held[name];
    const size_t blocks = static_cast<size_t>(n_out) * static_cast<size_t>(n_in) / 32;
    b.resize(blocks * 34);
    std::uniform_int_distribution<int> v(-127, 127), s(0, 1);
    for (size_t i = 0; i < blocks; ++i) {
        const uint16_t scale = s(rng) ? 0x1000 : 0x0c00;   // 2^-11, 2^-12
        std::memcpy(&b[i * 34], &scale, 2);
        for (int j = 0; j < 32; ++j) b[i * 34 + 2 + static_cast<size_t>(j)] = static_cast<uint8_t>(static_cast<int8_t>(v(rng)));
    }
    types[name] = 8;
}

bool tensors(const std::string& name, PackTensor& out) {
    const auto it = held.find(name);
    if (it == held.end()) return false;
    out.type = types[name], out.at = it->second.data(), out.bytes = it->second.size();
    return true;
}

Tower::Rgb frame(int w, int h) {
    Tower::Rgb f;
    f.w = w, f.h = h, f.px.resize(static_cast<size_t>(w) * h * 3);
    std::uniform_int_distribution<int> d(0, 255);
    for (uint8_t& p : f.px) p = static_cast<uint8_t>(d(rng));
    return f;
}

int failed = 0;

void compare(const char* what, const std::vector<float>& ref, const std::vector<float>& got, int width, double most, double least_cos) {
    if (ref.size() != got.size() || ref.empty()) {
        std::printf("FAILED %s: %zu rows' values against %zu\n", what, got.size(), ref.size());
        ++failed;
        return;
    }
    double worst = 0, low = 1;
    for (size_t r = 0; r < ref.size() / static_cast<size_t>(width); ++r) {
        double ab = 0, aa = 0, bb = 0;
        for (int c = 0; c < width; ++c) {
            const double a = ref[r * width + c], b = got[r * width + c];
            worst = std::max(worst, std::fabs(a - b));
            ab += a * b, aa += a * a, bb += b * b;
        }
        low = std::min(low, ab / std::sqrt(aa * bb));
    }
    const bool ok = worst <= most && low >= least_cos && std::isfinite(worst);
    std::printf("%s %s: %zu rows, largest difference %.3g (limit %.3g), lowest cosine %.6f (limit %.4f)\n", ok ? "ok" : "FAILED", what,
                ref.size() / static_cast<size_t>(width), worst, most, low, least_cos);
    failed += !ok;
}

}  // namespace

// --file GGUF: the release's projector file itself, read as the runtime reads it, and one small picture through the CPU steps:
// the names, types and sizes fit, and the rows come out finite with a mean square of 1. No card.
int real_file(const char* path, int w, int h, const char* raw, const char* out, bool card = false, bool alone = false) {
    std::unique_ptr<basalt::GgufFile> f;
    try {
        f = std::make_unique<basalt::GgufFile>(path);
    } catch (const std::exception& e) {
        return std::printf("FAILED %s\n", e.what()), 1;
    }
    const basalt::oldgpu::Tensors all = [&](const std::string& name, PackTensor& out) {
        const basalt::TensorInfo* t = f->find(name);
        if (t == nullptr) return false;
        out.type = static_cast<int>(t->type), out.at = f->tensor_data(*t), out.bytes = basalt::tensor_payload_bytes(*t);
        return out.bytes != 0;
    };
    const auto number = [&](const std::string& key) {
        const basalt::MetaValue* v = f->get(key);
        return v != nullptr && v->is_num() ? v->num() : 0.0;
    };
    Tower::Geometry g;
    std::string err;
    if (!Tower::geometry(all, number, 6656, 1e-5f, g, err)) return std::printf("FAILED geometry: %s\n", err.c_str()), 1;
    Tower tower;
    const int threads = w > 0 ? std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 8, 32) : 2;
    if (!tower.open(g, all, card, card, false, threads, err)) return std::printf("FAILED open: %s\n", err.c_str()), 1;
    if (w > 0) {   // a raw RGB picture of whole cells
        Tower::Rgb a;
        a.w = w, a.h = h, a.px.resize(static_cast<size_t>(w) * h * 3);
        std::FILE* in = std::fopen(raw, "rb");
        if (in == nullptr || std::fread(a.px.data(), 1, a.px.size(), in) != a.px.size()) return std::printf("FAILED to read %s\n", raw), 1;
        std::fclose(in);
        std::vector<float> rows;
        if (!alone && !tower.on_host(a, nullptr, 1, rows, err)) return std::printf("FAILED on the CPU: %s\n", err.c_str()), 1;
        const int32_t head[2] = {static_cast<int32_t>(rows.size() / 6656), 6656};
        std::FILE* o = std::fopen(out, "wb");
        if (o == nullptr) return std::printf("FAILED to write %s\n", out), 1;
        std::fwrite(head, sizeof head, 1, o), std::fwrite(rows.data(), 4, rows.size(), o), std::fclose(o);
        std::printf("wrote %d rows\n", head[0]);
        if (!card) return 0;
        // the same picture on the card with the file's weights: both kinds of products against the CPU rows, and the time of
        // a second pass (the first one brings the kernels up)
        const uint64_t bytes = tower.region_bytes((w / 14) * (h / 14));
        void* region = nullptr;
        if (cudaMalloc(&region, bytes) != cudaSuccess) return std::printf("no card memory for %llu bytes\n", static_cast<unsigned long long>(bytes)), 77;
        for (const bool cores : {false, true}) {
            std::vector<float> got;
            double ms = 0;
            for (int pass = 0; pass < 2; ++pass) {
                const auto t0 = std::chrono::steady_clock::now();
                if (!tower.on_card(a, nullptr, 1, static_cast<uint8_t*>(region), cores, got, err)) return std::printf("FAILED on the card: %s\n", err.c_str()), 1;
                ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
            std::printf("%d x %d, %d patches, %s: %.0f ms, region %.0f MiB\n", w, h, (w / 14) * (h / 14), cores ? "rounded products" : "FP32 products", ms,
                        static_cast<double>(bytes) / 1048576.0);
            if (!alone) compare(cores ? "the file's tower, a prompt's rounded products" : "the file's tower, FP32 products", rows, got, 6656, cores ? 2.0 : 0.05, cores ? 0.98 : 0.9995);
        }
        tower.done();
        cudaFree(region);
        return failed ? 1 : 0;
    }
    const Tower::Rgb a = frame(56, 84);
    std::vector<float> rows;
    if (!tower.on_host(a, nullptr, 1, rows, err)) return std::printf("FAILED on the CPU: %s\n", err.c_str()), 1;
    double sq = 0;
    bool finite = true;
    for (const float v : rows) sq += static_cast<double>(v) * v, finite = finite && std::isfinite(v);
    const double mean = sq / static_cast<double>(rows.size());
    const bool ok = finite && rows.size() == 6u * 6656u && std::fabs(mean - 1.0) < 1e-3;
    std::printf("%s the file's tower: %d layers of %d, %zu values for 6 cells, mean square %.6f\n", ok ? "ok" : "FAILED", g.layers, g.width, rows.size(), mean);
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--file") return real_file(argv[2], 0, 0, nullptr, nullptr);
    // --file GGUF --raw W H IN.rgb OUT.bin: a raw picture through the CPU steps, its rows written as two int32 and FP32, to
    // compare the layout with llama.cpp's encoder for the same file (its clip_image_encode on the same values)
    if (argc == 8 && std::string(argv[1]) == "--file" && std::string(argv[3]) == "--raw")
        return real_file(argv[2], std::atoi(argv[4]), std::atoi(argv[5]), argv[6], argv[7]);
    // the same with a ninth word "card": the picture then also runs on the card, against those CPU rows, with its time
    // "time" in its place: the card alone, no CPU rows and no comparison, for a trace or a time of a large picture
    if (argc == 9 && std::string(argv[1]) == "--file" && std::string(argv[3]) == "--raw" && (std::string(argv[8]) == "card" || std::string(argv[8]) == "time"))
        return real_file(argv[2], std::atoi(argv[4]), std::atoi(argv[5]), argv[6], argv[7], true, std::string(argv[8]) == "time");
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards < 1) return std::printf("no card\n"), 77;
    Tower::Geometry g;
    g.layers = 3, g.heads = 4, g.width = 384, g.ff = 640, g.proj_hidden = 256, g.text_width = 512, g.grid = 32;   // widths of whole 128s, as the FP32 products ask
    g.full = {false, true, false};
    g.video_pool = 2;
    const int W = g.width, F = g.ff, P = g.proj_hidden, E = g.text_width;
    f32("v.patch_embd.weight", static_cast<size_t>(W) * 588, 0.f, 0.05f);
    f32("v.patch_embd.weight.1", static_cast<size_t>(W) * 588, 0.f, 0.05f);
    f32("v.position_embd.weight", static_cast<size_t>(g.grid) * g.grid * W, 0.f, 0.5f);
    for (const char* n : {"v.pre_ln", "v.post_ln"}) f32(std::string(n) + ".weight", W, 1.f, 0.2f), f32(std::string(n) + ".bias", W, 0.f, 0.1f);
    for (int l = 0; l < g.layers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        for (const char* n : {"ln1", "ln2"}) f32(p + n + ".weight", W, 1.f, 0.2f), f32(p + n + ".bias", W, 0.f, 0.1f);
        for (const char* n : {"attn_q", "attn_k", "attn_v", "attn_out"}) q8(p + n + ".weight", W, W), f32(p + n + ".bias", W, 0.f, 0.1f);
        q8(p + "ffn_up.weight", F, W), f32(p + "ffn_up.bias", F, 0.f, 0.1f);
        q8(p + "ffn_down.weight", W, F), f32(p + "ffn_down.bias", W, 0.f, 0.1f);
    }
    q8("mm.0.weight", P, 4 * W), q8("mm.1.weight", P, P), q8("mm.2.weight", E, P);

    Tower tower;
    std::string err;
    if (!tower.open(g, tensors, true, true, false, 8, err)) return std::printf("FAILED open: %s\n", err.c_str()), 1;
    struct Case {
        const char* name;
        int w, h, pool;
        bool pair;
    };
    // 48 x 40 patches: four windows, 1,920 rows; 12 x 4: one short window; a video group of two frames, pooled 2 x 2
    for (const Case& c : {Case{"picture 672 x 560", 672, 560, 1, false}, Case{"picture 168 x 56", 168, 56, 1, false}, Case{"video group 672 x 560", 672, 560, 2, true}}) {
        const Tower::Rgb a = frame(c.w, c.h), b = frame(c.w, c.h);
        std::vector<float> ref, exact, rounded;
        if (!tower.on_host(a, c.pair ? &b : nullptr, c.pool, ref, err)) return std::printf("FAILED %s on the CPU: %s\n", c.name, err.c_str()), 1;
        const uint64_t bytes = tower.region_bytes((c.w / 14) * (c.h / 14));
        void* region = nullptr;
        if (cudaMalloc(&region, bytes) != cudaSuccess) return std::printf("no card memory for %llu bytes\n", static_cast<unsigned long long>(bytes)), 77;
        const bool ran = tower.on_card(a, c.pair ? &b : nullptr, c.pool, static_cast<uint8_t*>(region), false, exact, err) &&
                         tower.on_card(a, c.pair ? &b : nullptr, c.pool, static_cast<uint8_t*>(region), true, rounded, err);
        tower.done();
        cudaFree(region);
        if (!ran) return std::printf("FAILED %s on the card: %s\n", c.name, err.c_str()), 1;
        const int cells = (c.w / (28 * c.pool)) * (c.h / (28 * c.pool));
        if (static_cast<int>(ref.size()) != cells * E) std::printf("FAILED %s: %zu values for %d cells\n", c.name, ref.size(), cells), ++failed;
        compare((std::string(c.name) + ", FP32 products").c_str(), ref, exact, E, 2e-3, 0.99999);
        compare((std::string(c.name) + ", a prompt's rounded products").c_str(), ref, rounded, E, 0.2, 0.995);
    }
    std::printf("%s\n", failed ? "FAILED" : "all ok");
    return failed ? 1 : 0;
}
