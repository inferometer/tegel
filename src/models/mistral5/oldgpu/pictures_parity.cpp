// src/models/mistral5/oldgpu/pictures_parity.cpp - the image encoder of cards without FP8 tensor cores against the host:
// its attention and rotary kernels against plain loops in double, and a small tower written as a projector file through
// the card's encoder, the CPU's and the plain reference, on every visible card. Exit 77: no card. With --host only the
// CPU's encoder against the plain reference, which needs none.
#include "models/mistral5/oldgpu/pictures.hpp"
#include "models/mistral5/oldgpu/pictures_kernels.hpp"

#include "basalt/core/device.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <thread>
#include <cstdlib>
#include <string>
#include <vector>

namespace {
using namespace basalt::models::mistral5;
using basalt::models::mistral5::oldgpu::Pictures;
namespace og = basalt::models::mistral5::oldgpu;

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) ++failures;
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

std::mt19937 rng(11);
std::vector<float> normal(size_t n, float s = 1.0f) {
    std::normal_distribution<float> d(0.0f, s);
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}

template <class T>
struct Dev {
    T* p = nullptr;
    size_t n;
    explicit Dev(size_t count) : n(count) {
        if (cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)) != cudaSuccess) std::printf("out of device memory\n"), std::exit(1);
    }
    explicit Dev(const std::vector<T>& v) : Dev(v.size()) { cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice); }
    Dev(const Dev&) = delete;
    ~Dev() { cudaFree(p); }
    std::vector<T> host() const {
        std::vector<T> v(n);
        cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
        return v;
    }
};

struct Diff {
    double worst = 0.0, most = 0.0;   // the largest difference, the largest reference value
    double rel() const { return most > 0.0 ? worst / most : worst; }
};
Diff diff(const std::vector<float>& got, const std::vector<float>& want) {
    Diff d;
    if (got.size() != want.size()) return d.worst = INFINITY, d;
    for (size_t i = 0; i < got.size(); ++i) {
        const double e = std::fabs(static_cast<double>(got[i]) - want[i]);
        d.worst = std::isfinite(e) ? std::max(d.worst, e) : INFINITY;
        d.most = std::max(d.most, std::fabs(static_cast<double>(want[i])));
    }
    return d;
}
void close(const std::vector<float>& got, const std::vector<float>& want, double tol, const std::string& what) {
    const Diff d = diff(got, want);
    char line[256];
    std::snprintf(line, sizeof line, "%s: largest difference %.3g of values up to %.3g (%.3g of them, at most %.3g)", what.c_str(), d.worst, d.most, d.rel(), tol);
    expect(d.rel() <= tol, line);
}

// ---- the kernels

void attention(int heads, int hd, int n, int qb) {
    const int W = heads * hd;
    const std::vector<float> q = normal(static_cast<size_t>(n) * W, 0.4f), k = normal(q.size(), 0.4f), v = normal(q.size());
    const float scale = 1.f / std::sqrt(static_cast<float>(hd));
    std::vector<float> want(q.size());
    std::vector<double> sc(static_cast<size_t>(n));
    for (int h = 0; h < heads; ++h)
        for (int a = 0; a < n; ++a) {
            double m = -INFINITY, sum = 0.0;
            for (int j = 0; j < n; ++j) {
                double s = 0.0;
                for (int i = 0; i < hd; ++i) s += static_cast<double>(q[static_cast<size_t>(a) * W + h * hd + i]) * k[static_cast<size_t>(j) * W + h * hd + i];
                sc[static_cast<size_t>(j)] = s * scale, m = std::max(m, s * scale);
            }
            for (int j = 0; j < n; ++j) sum += sc[static_cast<size_t>(j)] = std::exp(sc[static_cast<size_t>(j)] - m);
            for (int d = 0; d < hd; ++d) {
                double o = 0.0;
                for (int j = 0; j < n; ++j) o += sc[static_cast<size_t>(j)] * v[static_cast<size_t>(j) * W + h * hd + d];
                want[static_cast<size_t>(a) * W + h * hd + d] = static_cast<float>(o / sum);
            }
        }
    Dev<float> dq(q), dk(k), dv(v), out(q.size()), scores(static_cast<size_t>(heads) * qb * n);
    for (int q0 = 0; q0 < n; q0 += qb) og::p_attend(dq.p, dk.p, dv.p, n, q0, std::min(qb, n - q0), heads, hd, scale, scores.p, out.p, nullptr);
    cudaDeviceSynchronize();
    close(out.host(), want, 1e-5, "attention, " + std::to_string(heads) + " heads of " + std::to_string(hd) + ", " + std::to_string(n) + " rows, " + std::to_string(qb) + " queries a launch");
}

void rotary(int heads, int hd, int gx, int gy, float theta) {
    const int W = heads * hd, n = gx * gy, half = hd / 2;
    const std::vector<float> q = normal(static_cast<size_t>(n) * W), k = normal(q.size());
    std::vector<float> wq = q, wk = k;
    for (int r = 0; r < n; ++r)
        for (int j = 0; j < W / 2; ++j) {
            const int i = j % half, m = i < half / 2 ? 2 * i : 2 * (i - half / 2) + 1;
            const double ang = static_cast<double>(i < half / 2 ? r / gx : r % gx) * static_cast<double>(static_cast<float>(std::pow(static_cast<double>(theta), -2.0 * m / hd)));
            for (std::vector<float>* t : {&wq, &wk}) {
                float* row = t->data() + static_cast<size_t>(r) * W;
                const double a = row[2 * j], b = row[2 * j + 1];
                row[2 * j] = static_cast<float>(a * std::cos(ang) - b * std::sin(ang));
                row[2 * j + 1] = static_cast<float>(a * std::sin(ang) + b * std::cos(ang));
            }
        }
    Dev<float> dq(q), dk(k);
    og::p_rope(dq.p, dk.p, n, gx, heads, hd, theta, nullptr);
    cudaDeviceSynchronize();
    const std::string grid = std::to_string(gx) + " x " + std::to_string(gy);
    close(dq.host(), wq, 1e-5, "rotary queries, grid " + grid);
    close(dk.host(), wk, 1e-5, "rotary keys, grid " + grid);
}

// ---- a small tower as a projector file

struct Gguf {
    std::string kv, dir, data;
    uint64_t n_kv = 0, n_tensors = 0;
    template <class T>
    static void put(std::string& s, T v) { s.append(reinterpret_cast<const char*>(&v), sizeof v); }
    static void str(std::string& s, const std::string& v) { put<uint64_t>(s, v.size()), s += v; }
    void text(const std::string& key, const std::string& v) { str(kv, key), put<uint32_t>(kv, 8), str(kv, v), ++n_kv; }
    void u32(const std::string& key, uint32_t v) { str(kv, key), put<uint32_t>(kv, 4), put(kv, v), ++n_kv; }
    void f32(const std::string& key, float v) { str(kv, key), put<uint32_t>(kv, 6), put(kv, v), ++n_kv; }
    void three(const std::string& key, float v) {
        str(kv, key), put<uint32_t>(kv, 9), put<uint32_t>(kv, 6), put<uint64_t>(kv, 3), ++n_kv;
        for (int i = 0; i < 3; ++i) put(kv, v);
    }
    /// `dims` in ggml's order, the first the contiguous one; `as_bf16`: stored as BF16, else F32 (BF16 values either way).
    void tensor(const std::string& name, const std::vector<uint64_t>& dims, const std::vector<float>& values, bool as_bf16) {
        str(dir, name), put<uint32_t>(dir, static_cast<uint32_t>(dims.size()));
        for (uint64_t d : dims) put(dir, d);
        put<uint32_t>(dir, as_bf16 ? 30 : 0), put<uint64_t>(dir, data.size());
        for (float f : values) {
            if (as_bf16) {
                uint32_t u;
                std::memcpy(&u, &f, 4);
                put<uint16_t>(data, static_cast<uint16_t>(u >> 16));
            } else {
                put(data, f);
            }
        }
        data.resize((data.size() + 31) / 32 * 32, '\0');
        ++n_tensors;
    }
    bool write(const std::string& path) const {
        std::string head;
        put<uint32_t>(head, 0x46554747u), put<uint32_t>(head, 3), put(head, n_tensors), put(head, n_kv);
        head += kv, head += dir;
        head.resize((head.size() + 31) / 32 * 32, '\0');
        std::ofstream o(path, std::ios::binary);
        o.write(head.data(), static_cast<std::streamsize>(head.size()));
        o.write(data.data(), static_cast<std::streamsize>(data.size()));
        return static_cast<bool>(o);
    }
};

/// Values BF16 holds exactly.
std::vector<float> weights(size_t n, float s, float mean = 0.f) {
    std::vector<float> v = normal(n, s);
    for (float& f : v) {
        f += mean;
        uint32_t u;
        std::memcpy(&u, &f, 4);
        u &= 0xffff0000u;
        std::memcpy(&f, &u, 4);
    }
    return v;
}

constexpr int kW = 256, kHeads = 2, kF = 512, kLayers = 3, kE = 96, kPatch = 14, kImage = 224;

bool write_tower(const std::string& path) {
    Gguf g;
    g.text("general.architecture", "clip");
    g.text("clip.projector_type", "pixtral");
    g.u32("clip.vision.projection_dim", kE), g.u32("clip.vision.image_size", kImage), g.u32("clip.vision.patch_size", kPatch);
    g.u32("clip.vision.embedding_length", kW), g.u32("clip.vision.feed_forward_length", kF), g.u32("clip.vision.block_count", kLayers);
    g.u32("clip.vision.attention.head_count", kHeads), g.u32("clip.vision.spatial_merge_size", 2);
    g.f32("clip.vision.attention.layer_norm_epsilon", 1e-5f), g.f32("clip.rope.freq_base", 10000.f);
    g.three("clip.vision.image_mean", 0.5f), g.three("clip.vision.image_std", 0.25f);
    const auto lin = [&](const std::string& name, int n_in, int n_out, bool as_bf16 = true) {
        g.tensor(name, {static_cast<uint64_t>(n_in), static_cast<uint64_t>(n_out)}, weights(static_cast<size_t>(n_in) * n_out, 1.f / std::sqrt(static_cast<float>(n_in))), as_bf16);
    };
    const auto norm = [&](const std::string& name) { g.tensor(name, {kW}, weights(kW, 0.1f, 1.f), false); };
    lin("mm.patch_merger.weight", 4 * kW, kW, false);
    norm("mm.input_norm.weight");
    g.tensor("v.token_embd.img_break", {kE}, weights(kE, 1.f), false);
    norm("v.pre_ln.weight");
    g.tensor("v.patch_embd.weight", {kPatch, kPatch, 3, kW}, weights(static_cast<size_t>(kW) * 3 * kPatch * kPatch, 0.05f), false);
    for (int l = 0; l < kLayers; ++l) {
        const std::string b = "v.blk." + std::to_string(l) + ".";
        lin(b + "attn_k.weight", kW, kW), lin(b + "attn_out.weight", kW, kW), lin(b + "attn_q.weight", kW, kW), lin(b + "attn_v.weight", kW, kW);
        norm(b + "ln1.weight");
        lin(b + "ffn_gate.weight", kW, kF), lin(b + "ffn_down.weight", kF, kW), lin(b + "ffn_up.weight", kW, kF);
        norm(b + "ln2.weight");
    }
    lin("mm.1.weight", kW, kE), lin("mm.2.weight", kE, kE);
    return g.write(path);
}

void tower(const Pictures& host_pics, const std::string& path) {
    Pictures pics;
    std::string err;
    if (!pics.open(basalt::core::FileRange(path), kE, 4, err)) return expect(false, "opening the tower: " + err);
    // A product's input rows are FP16 on a card with FP16 tensor cores (11 bits), so the rows differ from the CPU's by a
    // few thousandths after three layers; a card without them and the CPU differ by the order of their sums alone.
    const bool half = basalt::core::device_tensor_cores();
    const double tol = half ? 5e-3 : 1e-4;
    std::vector<void*> lent;
    int asked = 0;
    const Pictures::Room room = [&](uint64_t bytes) {
        void* p = nullptr;
        ++asked;
        if (cudaMalloc(&p, bytes) != cudaSuccess) return static_cast<uint8_t*>(nullptr);
        cudaMemset(p, 0xff, bytes);   // nothing the encoder reads may be what the room held before
        lent.push_back(p);
        return static_cast<uint8_t*>(p);
    };
    for (const auto& [cols, rows] : {std::pair{7, 5}, std::pair{3, 2}, std::pair{8, 8}}) {
        ImagePlan p;
        p.cols = cols, p.rows = rows;
        const std::vector<float> planar = normal(static_cast<size_t>(3) * p.w() * p.h());
        std::vector<float> card, cpu;
        const int before = asked;
        const bool ok = pics.encode(planar, p, room, card, err) && host_pics.encode_host(planar, p, false, cpu, err);
        const std::string name = std::to_string(cols) + " x " + std::to_string(rows) + " cells";
        if (!ok) { expect(false, name + ": " + err); continue; }
        expect(pics.borrowed() >= pics.region_bytes(p) && card.size() == static_cast<size_t>(cols) * rows * kE, name + ": encoded on the card in the room it asked for");
        if (cols == 3) expect(asked == before, name + ": a smaller picture stays in the region of the larger");
        close(card, cpu, tol, name + ", card against CPU" + (half ? " (FP16 inputs)" : " (FP32 inputs)"));
    }
    pics.done();
    {   // without room the CPU encodes, and gives its own rows
        ImagePlan p;
        p.cols = 4, p.rows = 3;
        const std::vector<float> planar = normal(static_cast<size_t>(3) * p.w() * p.h());
        std::vector<float> a, b;
        const bool ok = pics.encode(planar, p, [](uint64_t) { return static_cast<uint8_t*>(nullptr); }, a, err) && host_pics.encode_host(planar, p, false, b, err);
        expect(ok && pics.borrowed() == 0 && a == b, "no room: the CPU encodes the picture");
    }
    for (void* p : lent) cudaFree(p);
}

void host_against_plain(const Pictures& pics) {
    std::string err;
    for (const auto& [cols, rows] : {std::pair{5, 3}, std::pair{2, 6}}) {
        ImagePlan p;
        p.cols = cols, p.rows = rows;
        const std::vector<float> planar = normal(static_cast<size_t>(3) * p.w() * p.h());
        std::vector<float> fast, plain;
        if (!pics.encode_host(planar, p, false, fast, err) || !pics.encode_host(planar, p, true, plain, err)) { expect(false, err); continue; }
        close(fast, plain, 2e-5, std::to_string(cols) + " x " + std::to_string(rows) + " cells, CPU encoder against plain loops in double");
    }
}

/// A projector file (llama.cpp's, the release's weights) with rows of `width`: the card's encoder against the CPU's.
void real_tower(const std::string& path, int width) {
    Pictures pics;
    std::string err;
    if (!pics.open(basalt::core::FileRange(path), width, static_cast<int>(std::max(1u, std::thread::hardware_concurrency() / 2)), err))
        return expect(false, "opening " + path + ": " + err);
    void* lent = nullptr;
    const Pictures::Room room = [&](uint64_t bytes) {
        if (lent == nullptr && cudaMalloc(&lent, bytes) != cudaSuccess) lent = nullptr;
        return static_cast<uint8_t*>(lent);
    };
    for (const auto& [cols, rows] : {std::pair{12, 9}, std::pair{6, 4}}) {
        ImagePlan p;
        p.cols = cols, p.rows = rows;
        const std::vector<float> planar = normal(static_cast<size_t>(3) * p.w() * p.h());
        std::vector<float> card, cpu;
        const std::string name = std::to_string(cols) + " x " + std::to_string(rows) + " cells, the release's tower";
        if (!pics.encode(planar, p, room, card, err) || !pics.encode_host(planar, p, false, cpu, err)) { expect(false, name + ": " + err); continue; }
        expect(pics.borrowed() > 0, name + ": encoded on the card (" + std::to_string(pics.borrowed() >> 20) + " MiB borrowed)");
        close(card, cpu, 2e-2, name + ", card against CPU");
    }
    pics.done();
    cudaFree(lent);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 2 && std::string(argv[1]) != "--host") {   // PROJECTOR.gguf WIDTH: the release's weights on card 0
        if (cudaSetDevice(0) != cudaSuccess) return std::printf("no CUDA device\n"), 77;
        real_tower(argv[1], std::atoi(argv[2]));
        std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
        return failures ? 1 : 0;
    }
    const bool host_only = argc > 1 && std::string(argv[1]) == "--host";
    int devices = 0;
    if (!host_only && (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)) return std::printf("no CUDA device\n"), 77;
    const std::string path = (std::filesystem::temp_directory_path() / ("mistral5_pictures_parity." + std::to_string(static_cast<long long>(std::random_device{}())) + ".gguf")).string();
    if (!write_tower(path)) return std::printf("cannot write %s\n", path.c_str()), 1;
    {
        if (!host_only) cudaSetDevice(0);
        Pictures pics;
        std::string err;
        if (!pics.open(basalt::core::FileRange(path), kE, 4, err)) {
            expect(false, "opening the tower: " + err);
        } else {
            std::printf("the CPU encoder\n");
            host_against_plain(pics);
            for (int d = 0; d < devices; ++d) {
                cudaSetDevice(d);
                cudaDeviceProp prop{};
                cudaGetDeviceProperties(&prop, d);
                std::printf("card %d: %s (sm_%d%d)\n", d, prop.name, prop.major, prop.minor);
                attention(16, 128, 70, 70);
                attention(2, 128, 300, 256);
                attention(4, 64, 37, 16);
                rotary(16, 128, 6, 4, 10000.f);
                rotary(2, 64, 5, 9, 10000.f);
                tower(pics, path);
            }
        }
    }
    std::filesystem::remove(path);
    std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
