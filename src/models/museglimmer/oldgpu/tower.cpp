// src/models/museglimmer/oldgpu/tower.cpp - see tower.hpp.
#include "models/museglimmer/oldgpu/tower.hpp"

#include "backend/common/lowbit_decode.hpp"
#include "backend/common/lowbit_geometry.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/long_work.hpp"
#include "basalt/log.hpp"
#include "cpu_pool.hpp"
#include "gemm_cpu.hpp"
#include "models/museglimmer/oldgpu/tower_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace basalt::models::museglimmer::oldgpu {

namespace {

namespace lowbit = backend::lowbit;
using basalt::oldgpu::good;
using basalt::oldgpu::PackTensor;
using basalt::oldgpu::Tensors;

constexpr int kF32 = 0, kWindow = 32, kPiece = basalt::oldgpu::Dense::kPiece;
constexpr int kHead = tower::kHead, kPatchRow = tower::kPatchRow;
constexpr uint64_t kAlign = 256;

uint64_t aligned(uint64_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

float gelu_erf(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752440f)); }

// The release's values that the projector file does not hold (meta-models/Muse-Glimmer-1.5-30B: config.json's vision_config
// and processor_config.json, read on 29 Dec 2026).
constexpr int kReleaseLayers = 50;
bool release_full(int layer) { return layer % 4 == 3 || layer == kReleaseLayers - 1; }   // layer_types' full_attention
constexpr float kRopeTheta = 10000.0f;
constexpr int kMaxImageTokens = 4096, kMaxFrameTokens = 256, kVideoFrames = 600, kVideoPool = 2;   // video_compression_ratio 4
constexpr double kVideoFps = 2.0;

// one axis's two bilinear taps (tower_kernels.cu's taps, in the same float steps)
void taps(int i, int size, int side, int t[2], float w[2]) {
    const float src = (static_cast<float>(i) + 0.5f) * static_cast<float>(side) / static_cast<float>(size) - 0.5f;
    const float fl = std::floor(src);
    for (int o = 0; o < 2; ++o) {
        const int raw = static_cast<int>(fl) + o;
        const float d = std::fabs(src - fl - static_cast<float>(o));
        w[o] = std::max(1.0f - d, 0.0f) * (raw >= 0 && raw <= side - 1 ? 1.0f : 0.0f);
        t[o] = std::clamp(raw, 0, side - 1);
    }
}

void layer_norm(const float* x, const float* w, const float* b, float* y, int W, float eps) {
    float s = 0.f;
    for (int c = 0; c < W; ++c) s += x[c];
    const float mean = s / static_cast<float>(W);
    float q = 0.f;
    for (int c = 0; c < W; ++c) q += (x[c] - mean) * (x[c] - mean);
    const float inv = 1.0f / std::sqrt(q / static_cast<float>(W) + eps);
    for (int c = 0; c < W; ++c) y[c] = (x[c] - mean) * inv * w[c] + b[c];
}

}  // namespace

/// A frame's rows and what its attention reads: shared by the CPU and the card.
struct Tower::Plan {
    int gh = 0, gw = 0, n = 0, cells = 0, pool = 1;
    std::vector<int32_t> order, at;          ///< window order's raster patches, and each raster patch's row
    std::vector<int32_t> window, whole;      ///< [n][2]: a row's keys in a window layer, in a full one
    std::vector<int32_t> window_blocks, whole_blocks;   ///< [count][4]: up to 64 query rows and their keys' rows (tower_kernels.hpp's attend_cores)
};

Tower::Tower() = default;

Tower::~Tower() {
    done();
    if (stream_ != nullptr) cudaStreamDestroy(stream_);
    if (copies_ != nullptr) cudaStreamDestroy(copies_);
    for (cudaEvent_t e : {ready_[0], ready_[1], free_[0], free_[1]})
        if (e != nullptr) cudaEventDestroy(e);
    if (image_ != nullptr) {
        if (image_pinned_) cudaFreeHost(image_);
        else delete[] image_;
    }
}

bool Tower::geometry(const Tensors& file, const std::function<double(const std::string&)>& number, int text_width, float text_eps, Geometry& g, std::string& err) {
    const std::string A = "clip.vision.";
    g.layers = static_cast<int>(number(A + "block_count"));
    g.width = static_cast<int>(number(A + "embedding_length"));
    g.ff = static_cast<int>(number(A + "feed_forward_length"));
    g.heads = static_cast<int>(number(A + "attention.head_count"));
    g.eps = static_cast<float>(number(A + "attention.layer_norm_epsilon"));
    g.patch = static_cast<int>(number(A + "patch_size"));
    g.merge = static_cast<int>(number(A + "spatial_merge_size"));
    g.temporal = 2;
    g.text_width = text_width, g.text_eps = text_eps;
    PackTensor table, fc1;
    if (!file("v.position_embd.weight", table) || !file("mm.0.weight", fc1) || !file("v.patch_embd.weight.1", fc1) || g.width < 1)
        return err = "the projector is not Muse Glimmer's (v.position_embd.weight, v.patch_embd.weight.1, mm.0.weight)", false;
    for (g.grid = 1; static_cast<uint64_t>(g.grid + 1) * (g.grid + 1) * static_cast<uint64_t>(g.width) * 4 <= table.bytes; ++g.grid) {}
    g.proj_hidden = 0;
    PackTensor fc2;   // [hidden][hidden], whatever its type: the hidden width from its count of values
    if (file("mm.1.weight", fc2)) {
        const auto type = static_cast<backend::QuantFormat>(fc2.type);
        int elems = 1, bytes = 4;
        const uint64_t values = fc2.type == kF32 ? fc2.bytes / 4 : fc2.type == basalt::oldgpu::kBf16 ? fc2.bytes / 2
                                : lowbit::geometry(type, elems, bytes) ? fc2.bytes / static_cast<uint64_t>(bytes) * static_cast<uint64_t>(elems) : 0;
        g.proj_hidden = static_cast<int>(std::llround(std::sqrt(static_cast<double>(values))));
    }
    g.theta = kRopeTheta;
    g.full.assign(static_cast<size_t>(std::max(g.layers, 0)), false);
    for (int l = 0; l < g.layers; ++l) g.full[static_cast<size_t>(l)] = release_full(l);
    g.max_image_tokens = kMaxImageTokens, g.max_frame_tokens = kMaxFrameTokens, g.video_max_frames = kVideoFrames, g.video_pool = kVideoPool, g.video_fps = kVideoFps;
    if (g.layers != kReleaseLayers || g.heads < 1 || g.width != g.heads * kHead || g.width % 128 || g.ff % 128 || g.patch != 14 || g.merge != 2 || g.proj_hidden < 128 ||
        g.proj_hidden % 128 || text_width % 128 || static_cast<uint64_t>(g.grid) * g.grid * static_cast<uint64_t>(g.width) * 4 != table.bytes)
        return err = "a Muse Glimmer vision tower this runtime does not run: it knows the release's 50 layers of 96-wide heads, 14-pixel patches and a 2 x 2 merge", false;
    return true;
}

bool Tower::stage(const Tensors& file, const std::string& name, int n_out, int n_in, uint64_t& used, Staged& out, std::string& err) {
    basalt::oldgpu::Memory find;
    find.counting = true;
    if (!find.find(file, name, n_out, n_in, out.m, err)) return false;
    out.file = out.m.w, out.stored = out.m.type, out.bytes = basalt::oldgpu::matrix_bytes(out.m.type, n_out, n_in);
    if (!basalt::oldgpu::find_top(out.file, out.m)) return err = name + ": its values span more than the FP16 products hold", false;
    out.m.w = nullptr;
    dense_room_.need(out.m.type, n_in);
    out.at = used;
    used += aligned(out.bytes + out.m.tail);
    return true;
}

bool Tower::vector(const Tensors& file, const std::string& name, int n, std::vector<float>& out, std::string& err) const {
    PackTensor t;
    if (!file(name, t) || t.type != kF32 || t.bytes != static_cast<uint64_t>(n) * 4) return err = "the projector's " + name + " is missing or not F32[" + std::to_string(n) + "]", false;
    out.resize(static_cast<size_t>(n));
    std::memcpy(out.data(), t.at, t.bytes);
    return true;
}

void Tower::widen(const Staged& s, std::vector<float>& out) const {
    const size_t n = static_cast<size_t>(s.m.n_out) * static_cast<size_t>(s.m.n_in);
    out.resize(n);
    const auto type = static_cast<backend::QuantFormat>(s.stored);
    int elems = 1, bytes = 4;
    if (s.stored != kF32 && s.stored != basalt::oldgpu::kBf16) lowbit::geometry(type, elems, bytes);
    const uint8_t* from = s.file;
    basalt::vision::vision_parallel_for(s.m.n_out, threads_, [&](int r0, int r1) {
        for (size_t i = static_cast<size_t>(r0) * static_cast<size_t>(s.m.n_in); i < static_cast<size_t>(r1) * static_cast<size_t>(s.m.n_in); ++i)
            out[i] = s.stored == kF32 ? lowbit::bits_f32(lowbit::ld32(from + 4 * i)) : s.stored == basalt::oldgpu::kBf16 ? lowbit::bf16_to_f32(lowbit::ld16(from + 2 * i))
                     : lowbit::decode_elem(type, from + i / static_cast<size_t>(elems) * static_cast<size_t>(bytes), static_cast<int>(i % static_cast<size_t>(elems)));
    });
}

bool Tower::open(const Geometry& g, const Tensors& file, bool on_card, bool pinned, bool half_cores, int threads, std::string& err) {
    g_ = g;
    threads_ = std::max(1, threads), card_ = on_card, half_cores_ = half_cores;
    half_attention_ = on_card && core::device_tensor_cores();
    const int W = g.width, F = g.ff, P = g.proj_hidden, E = g.text_width;
    // the patch embedding: frame 0's taps, then frame 1's, each [W][3][14][14]
    PackTensor p0, p1;
    const uint64_t taps_bytes = static_cast<uint64_t>(W) * (kPatchRow / 2) * 4;
    if (!file("v.patch_embd.weight", p0) || !file("v.patch_embd.weight.1", p1) || p0.type != kF32 || p1.type != kF32 || p0.bytes != taps_bytes || p1.bytes != taps_bytes)
        return err = "the projector's patch embedding is not F32[" + std::to_string(W) + "][3][14][14] twice", false;
    patch_w_.resize(static_cast<size_t>(W) * kPatchRow);
    for (int o = 0; o < W; ++o) {
        std::memcpy(&patch_w_[static_cast<size_t>(o) * kPatchRow], p0.at + static_cast<size_t>(o) * (kPatchRow / 2) * 4, static_cast<size_t>(kPatchRow / 2) * 4);
        std::memcpy(&patch_w_[static_cast<size_t>(o) * kPatchRow + kPatchRow / 2], p1.at + static_cast<size_t>(o) * (kPatchRow / 2) * 4, static_cast<size_t>(kPatchRow / 2) * 4);
    }
    if (!vector(file, "v.position_embd.weight", g.grid * g.grid * W, table_, err) || !vector(file, "v.pre_ln.weight", W, pre_w_, err) ||
        !vector(file, "v.pre_ln.bias", W, pre_b_, err) || !vector(file, "v.post_ln.weight", W, post_w_, err) || !vector(file, "v.post_ln.bias", W, post_b_, err))
        return false;
    layers_.assign(static_cast<size_t>(g.layers), {});
    vectors_.assign(static_cast<size_t>(g.layers), {});
    slice_ = 0;
    for (int l = 0; l < g.layers; ++l) {
        Layer& L = layers_[static_cast<size_t>(l)];
        const std::string p = "v.blk." + std::to_string(l) + ".";
        uint64_t used = 0;
        if (!stage(file, p + "attn_q.weight", W, W, used, L.q, err) || !stage(file, p + "attn_k.weight", W, W, used, L.k, err) ||
            !stage(file, p + "attn_v.weight", W, W, used, L.v, err) || !stage(file, p + "attn_out.weight", W, W, used, L.o, err) ||
            !stage(file, p + "ffn_up.weight", F, W, used, L.up, err) || !stage(file, p + "ffn_down.weight", W, F, used, L.down, err))
            return false;
        L.vectors = used;
        std::vector<float>& all = vectors_[static_cast<size_t>(l)];
        const std::pair<const char*, int> names[10] = {{"ln1.weight", W}, {"ln1.bias", W}, {"ln2.weight", W}, {"ln2.bias", W}, {"attn_q.bias", W},
                                                       {"attn_k.bias", W}, {"attn_v.bias", W}, {"attn_out.bias", W}, {"ffn_up.bias", F}, {"ffn_down.bias", W}};
        for (const auto& [name, n] : names) {
            std::vector<float> one;
            if (!vector(file, p + name, n, one, err)) return false;
            all.insert(all.end(), one.begin(), one.end());
        }
        slice_ = std::max(slice_, used + aligned(all.size() * 4));
    }
    for (Staged* s : {&fc1_, &fc2_, &proj_}) {
        uint64_t used = 0;
        const bool ok = s == &fc1_ ? stage(file, "mm.0.weight", P, 4 * W, used, *s, err) : s == &fc2_ ? stage(file, "mm.1.weight", P, P, used, *s, err) : stage(file, "mm.2.weight", E, P, used, *s, err);
        if (!ok) return false;
        slice_ = std::max(slice_, used);
    }
    for (int j = 0; j < 24; ++j) inv_freq_[j] = 1.0f / std::pow(g.theta, static_cast<float>(2 * j) / 48.0f);
    dense_room_.rows = kPiece, dense_room_.half_cores = half_cores;
    if (!card_) return true;
    // the image the card reads: a slice a layer, the matrices where the products find them with zeros behind
    image_bytes_ = (static_cast<uint64_t>(g.layers) + 3) * slice_;
    void* locked = nullptr;
    if (pinned && cudaHostAlloc(&locked, image_bytes_, cudaHostAllocPortable) == cudaSuccess) {
        image_ = static_cast<uint8_t*>(locked), image_pinned_ = true;
    } else {
        (void) cudaGetLastError();
        image_ = new (std::nothrow) uint8_t[image_bytes_];
        if (image_ == nullptr) return err = "no RAM for the vision tower's weights (" + std::to_string(image_bytes_ >> 20) + " MiB)", false;
        if (pinned) basalt::log::warn("basalt vision", "the driver locks no RAM for the vision tower: its layers cross the bus from pageable memory");
    }
    basalt::vision::vision_parallel_for(g.layers + 3, threads_, [&](int l0, int l1) {
        for (int l = l0; l < l1; ++l) {
            uint8_t* const at = image_ + static_cast<uint64_t>(l) * slice_;
            std::memset(at, 0, slice_);
            if (l < g.layers) {
                const Layer& L = layers_[static_cast<size_t>(l)];
                for (const Staged* s : {&L.q, &L.k, &L.v, &L.o, &L.up, &L.down}) std::memcpy(at + s->at, s->file, s->bytes);
                std::memcpy(at + L.vectors, vectors_[static_cast<size_t>(l)].data(), vectors_[static_cast<size_t>(l)].size() * 4);
            } else {
                const Staged* s = l == g.layers ? &fc1_ : l == g.layers + 1 ? &fc2_ : &proj_;
                std::memcpy(at + s->at, s->file, s->bytes);
            }
        }
    });
    for (cudaEvent_t* e : {&ready_[0], &ready_[1], &free_[0], &free_[1]})
        if (!good(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "an event", err)) return false;
    return good(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "a stream", err) &&
           good(cudaStreamCreateWithFlags(&copies_, cudaStreamNonBlocking), "a stream", err);
}

// ---- a frame's plan ------------------------------------------------------------------------------------------------------

bool Tower::plan(const Rgb& a, const Rgb* b, int pool, Plan& p, std::string& err) const {
    const int cell = 28 * pool;
    if (!opened()) return err = "started without --vision", false;
    if (pool < 1 || a.w % cell || a.h % cell || a.w < cell || a.h < cell || (b && (b->w != a.w || b->h != a.h)))
        return err = "a frame of whole " + std::to_string(cell) + "-pixel cells, both frames of one size", false;
    p.gh = a.h / 14, p.gw = a.w / 14, p.n = p.gh * p.gw, p.pool = pool, p.cells = p.n / (4 * pool * pool);
    if (p.n > g_.max_patches()) return err = "a picture past the tower's largest", false;
    std::vector<int> windows;
    vision::window_order(p.gh, p.gw, kWindow, p.order, windows);
    p.at.resize(static_cast<size_t>(p.n));
    for (int i = 0; i < p.n; ++i) p.at[static_cast<size_t>(p.order[static_cast<size_t>(i)])] = i;
    p.window.resize(static_cast<size_t>(p.n) * 2), p.whole.resize(static_cast<size_t>(p.n) * 2);
    int at = 0;
    for (const int len : windows) {
        for (int i = at; i < at + len; ++i) p.window[static_cast<size_t>(i) * 2] = at, p.window[static_cast<size_t>(i) * 2 + 1] = at + len;
        at += len;
    }
    for (int i = 0; i < p.n; ++i) p.whole[static_cast<size_t>(i) * 2] = 0, p.whole[static_cast<size_t>(i) * 2 + 1] = p.n;
    const auto blocks = [](std::vector<int32_t>& to, int k0, int k1) {
        for (int q = k0; q < k1; q += tower::kQueryRows) to.insert(to.end(), {q, std::min(q + tower::kQueryRows, k1), k0, k1});
    };
    at = 0;
    for (const int len : windows) blocks(p.window_blocks, at, at + len), at += len;
    blocks(p.whole_blocks, 0, p.n);
    return true;
}

// ---- on the CPU ----------------------------------------------------------------------------------------------------------

bool Tower::on_host(const Rgb& a, const Rgb* b, int pool, std::vector<float>& out, std::string& err) const {
    Plan p;
    if (!plan(a, b, pool, p, err)) return false;
    const int W = g_.width, F = g_.ff, P = g_.proj_hidden, E = g_.text_width, H = g_.heads, n = p.n, T = threads_;
    const auto each = [&](int count, const auto& fn) {
        basalt::vision::vision_parallel_for(count, T, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) fn(r);
        });
    };
    // the patch rows and their embedding
    std::vector<float> rows(static_cast<size_t>(n) * kPatchRow), e(static_cast<size_t>(n) * W), x(static_cast<size_t>(n) * W);
    const Rgb& second = b != nullptr ? *b : a;
    each(n, [&](int r) {
        const int py = r / p.gw, px = r % p.gw, wide = p.gw * 14;
        for (int i = 0; i < kPatchRow; ++i) {
            const int t = i / 588, rem = i % 588, c = rem / 196, y = (rem / 14) % 14, xx = rem % 14;
            const float v = (t ? second : a).px[(static_cast<size_t>(py * 14 + y) * wide + px * 14 + xx) * 3 + c];
            rows[static_cast<size_t>(r) * kPatchRow + i] = (v - 127.5f) / 127.5f;
        }
    });
    basalt::vision::gemm_f32w(rows.data(), patch_w_.data(), e.data(), n, W, kPatchRow, T);
    each(n, [&](int i) {
        const int r = p.order[static_cast<size_t>(i)];
        int ta[2], tb[2];
        float wa[2], wb[2];
        taps(r / p.gw, p.gh, g_.grid, ta, wa);   // the patch's own row and column (tower_kernels.hpp's embed)
        taps(r % p.gw, p.gw, g_.grid, tb, wb);
        std::vector<float> row(static_cast<size_t>(W));
        for (int c = 0; c < W; ++c) {
            float pos = 0.f;
            for (int u = 0; u < 2; ++u)
                for (int v = 0; v < 2; ++v) pos += table_[(static_cast<size_t>(ta[u]) * g_.grid + tb[v]) * W + c] * (wa[u] * wb[v]);
            row[static_cast<size_t>(c)] = e[static_cast<size_t>(r) * W + c] + pos;
        }
        layer_norm(row.data(), pre_w_.data(), pre_b_.data(), &x[static_cast<size_t>(i) * W], W, g_.eps);
    });
    std::vector<float> h(static_cast<size_t>(n) * W), q(h.size()), k(h.size()), v(h.size()), att(h.size()), tmp(h.size()), up(static_cast<size_t>(n) * F), w;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHead));
    for (int l = 0; l < g_.layers; ++l) {
        basalt::core::long_work();   // minutes for a large picture: a server that waits hears that it goes on
        const Layer& L = layers_[static_cast<size_t>(l)];
        const float* vec = vectors_[static_cast<size_t>(l)].data();
        const float *ln1w = vec, *ln1b = vec + W, *ln2w = vec + 2 * W, *ln2b = vec + 3 * W, *bq = vec + 4 * W, *bk = vec + 5 * W, *bv = vec + 6 * W, *bo = vec + 7 * W,
                    *bup = vec + 8 * W, *bdown = bup + F;
        each(n, [&](int i) { layer_norm(&x[static_cast<size_t>(i) * W], ln1w, ln1b, &h[static_cast<size_t>(i) * W], W, g_.eps); });
        widen(L.q, w), basalt::vision::gemm_f32w(h.data(), w.data(), q.data(), n, W, W, T);
        widen(L.k, w), basalt::vision::gemm_f32w(h.data(), w.data(), k.data(), n, W, W, T);
        widen(L.v, w), basalt::vision::gemm_f32w(h.data(), w.data(), v.data(), n, W, W, T);
        each(n, [&](int i) {
            const int r = p.order[static_cast<size_t>(i)], prow = r / p.gw, pcol = r % p.gw;
            float *qi = &q[static_cast<size_t>(i) * W], *ki = &k[static_cast<size_t>(i) * W], *vi = &v[static_cast<size_t>(i) * W];
            for (int c = 0; c < W; ++c) vi[c] += bv[c];
            for (int part = 0; part < 2; ++part) {
                float* const d = part == 0 ? qi : ki;
                const float* const bias = part == 0 ? bq : bk;
                for (int hd = 0; hd < H; ++hd)
                    for (int j = 0; j < 48; ++j) {
                        const int at = hd * kHead + 2 * j;   // the file's pairs lie side by side (tower_kernels.hpp)
                        const float aa = d[at] + bias[at], bb = d[at + 1] + bias[at + 1];
                        const float ang = static_cast<float>(j < 24 ? pcol + 1 : prow + 1) * inv_freq_[j % 24];
                        const float sn = std::sin(ang), cs = std::cos(ang);
                        d[at] = aa * cs - bb * sn, d[at + 1] = bb * cs + aa * sn;
                    }
            }
        });
        const std::vector<int32_t>& range = g_.full[static_cast<size_t>(l)] ? p.whole : p.window;
        each(n, [&](int i) {
            const int k0 = range[static_cast<size_t>(i) * 2], k1 = range[static_cast<size_t>(i) * 2 + 1];
            std::vector<float> s(static_cast<size_t>(k1 - k0));
            for (int hd = 0; hd < H; ++hd) {
                const float* qi = &q[static_cast<size_t>(i) * W + hd * kHead];
                float top = -INFINITY;
                for (int j = k0; j < k1; ++j) {
                    const float* kj = &k[static_cast<size_t>(j) * W + hd * kHead];
                    float d = 0.f;
                    for (int c = 0; c < kHead; ++c) d += qi[c] * kj[c];
                    s[static_cast<size_t>(j - k0)] = d * scale;
                    top = std::max(top, d * scale);
                }
                double sum = 0.0, acc[kHead] = {};
                for (int j = k0; j < k1; ++j) {
                    const double wgt = std::exp(static_cast<double>(s[static_cast<size_t>(j - k0)] - top));
                    const float* vj = &v[static_cast<size_t>(j) * W + hd * kHead];
                    sum += wgt;
                    for (int c = 0; c < kHead; ++c) acc[c] += wgt * vj[c];
                }
                for (int c = 0; c < kHead; ++c) att[static_cast<size_t>(i) * W + hd * kHead + c] = static_cast<float>(acc[c] / sum);
            }
        });
        widen(L.o, w), basalt::vision::gemm_f32w(att.data(), w.data(), tmp.data(), n, W, W, T);
        each(n, [&](int i) {
            for (int c = 0; c < W; ++c) x[static_cast<size_t>(i) * W + c] += tmp[static_cast<size_t>(i) * W + c] + bo[c];
            layer_norm(&x[static_cast<size_t>(i) * W], ln2w, ln2b, &h[static_cast<size_t>(i) * W], W, g_.eps);
        });
        widen(L.up, w), basalt::vision::gemm_f32w(h.data(), w.data(), up.data(), n, F, W, T);
        each(n, [&](int i) {
            for (int c = 0; c < F; ++c) up[static_cast<size_t>(i) * F + c] = gelu_erf(up[static_cast<size_t>(i) * F + c] + bup[c]);
        });
        widen(L.down, w), basalt::vision::gemm_f32w(up.data(), w.data(), tmp.data(), n, W, F, T);
        each(n, [&](int i) {
            for (int c = 0; c < W; ++c) x[static_cast<size_t>(i) * W + c] += tmp[static_cast<size_t>(i) * W + c] + bdown[c];
        });
    }
    // the last norm, the video pool and the 2 x 2 shuffle, then the adapter
    const int m = p.cells, pw = p.gw / pool, ph = p.gh / pool;
    std::vector<float> sh(static_cast<size_t>(m) * 4 * W);
    each(ph * pw, [&](int cellp) {
        const int pr = cellp / pw, pc = cellp % pw, mm = (pr / 2) * (pw / 2) + pc / 2, qq = (pr % 2) * 2 + pc % 2;
        std::vector<float> acc(static_cast<size_t>(W)), one(static_cast<size_t>(W));
        for (int dy = 0; dy < pool; ++dy)
            for (int dx = 0; dx < pool; ++dx) {
                layer_norm(&x[static_cast<size_t>(p.at[static_cast<size_t>((pr * pool + dy) * p.gw + pc * pool + dx)]) * W], post_w_.data(), post_b_.data(), one.data(), W, g_.eps);
                for (int c = 0; c < W; ++c) acc[static_cast<size_t>(c)] = dy == 0 && dx == 0 ? one[static_cast<size_t>(c)] : acc[static_cast<size_t>(c)] + one[static_cast<size_t>(c)];
            }
        const float mean = 1.0f / static_cast<float>(pool * pool);
        for (int c = 0; c < W; ++c) sh[static_cast<size_t>(mm) * 4 * W + static_cast<size_t>(c) * 4 + qq] = pool == 1 ? acc[static_cast<size_t>(c)] : acc[static_cast<size_t>(c)] * mean;
    });
    std::vector<float> a1(static_cast<size_t>(m) * P), a2(a1.size());
    widen(fc1_, w), basalt::vision::gemm_f32w(sh.data(), w.data(), a1.data(), m, P, 4 * W, T);
    for (float& f : a1) f = gelu_erf(f);
    widen(fc2_, w), basalt::vision::gemm_f32w(a1.data(), w.data(), a2.data(), m, P, P, T);
    for (float& f : a2) f = gelu_erf(f);
    out.resize(static_cast<size_t>(m) * E);
    widen(proj_, w), basalt::vision::gemm_f32w(a2.data(), w.data(), out.data(), m, E, P, T);
    each(m, [&](int r) {
        float* y = &out[static_cast<size_t>(r) * E];
        float s = 0.f;
        for (int c = 0; c < E; ++c) s += y[c] * y[c];
        const float inv = 1.0f / std::sqrt(s / static_cast<float>(E) + g_.text_eps);
        for (int c = 0; c < E; ++c) y[c] *= inv;
    });
    return true;
}

// ---- on the card ---------------------------------------------------------------------------------------------------------

namespace {
/// The region of a frame of n patches: every buffer's place in it.
struct Carve {
    uint64_t slice, slice2, patch_w, table, norms, inv, order, at, window, whole, window_blocks, whole_blocks, rgb, x, att, big, h, c, bytes;
    size_t big_floats;
};
Carve carve(const vision::Geometry& g, uint64_t slice_bytes, int n) {
    Carve r{};
    uint64_t o = 0;
    const auto take = [&](uint64_t b) {
        const uint64_t at = o;
        o += aligned(b);
        return at;
    };
    const uint64_t W = static_cast<uint64_t>(g.width), F = static_cast<uint64_t>(g.ff), P = static_cast<uint64_t>(g.proj_hidden), E = static_cast<uint64_t>(g.text_width);
    const uint64_t N = static_cast<uint64_t>(n), m = N / 4, piece = std::min<uint64_t>(N, kPiece);
    r.slice = take(slice_bytes + 4096), r.slice2 = take(slice_bytes + 4096);   // two places: the layer that runs, the next one's on its way
    r.patch_w = take(W * kPatchRow * 4);
    r.table = take(static_cast<uint64_t>(g.grid) * g.grid * W * 4);
    r.norms = take(4 * W * 4);
    r.inv = take(24 * 4);
    r.order = take(N * 4), r.at = take(N * 4), r.window = take(N * 8), r.whole = take(N * 8);
    r.window_blocks = take(N * 16), r.whole_blocks = take(N * 16);                    // a block has a row at least
    r.rgb = take(2 * N * 14 * 14 * 3);
    r.x = take(N * W * 4);
    r.att = take(std::max(N * W, m * 4 * W) * 4);                       // the attention's rows; the embedding; the shuffled rows
    r.big_floats = static_cast<size_t>(std::max({3 * N * W, N * static_cast<uint64_t>(kPatchRow), m * (2 * P + E)}));
    r.big = take(r.big_floats * 4);                                     // q, k, v; the patch rows; the adapter's rows
    r.h = take(piece * std::max(W, F) * 4);                             // a piece's rows on their way into a product
    r.c = take(piece * std::max(3 * W, F) * 4);                         // and out of it
    r.bytes = o;
    return r;
}
}  // namespace

uint64_t Tower::region_bytes(int patches) const { return carve(g_, slice_, patches).bytes; }
uint64_t Tower::beside_bytes() const { return dense_room_.bytes() + (4ull << 20); }

void Tower::done() {
    if (region_ == nullptr && !dense_) return;
    if (copies_ != nullptr) cudaStreamSynchronize(copies_);
    if (stream_ != nullptr) cudaStreamSynchronize(stream_);
    dense_.reset();
    region_ = nullptr, region_patches_ = 0;
}

bool Tower::encode(const Rgb& a, const Rgb* b, int pool, const Room& room, std::vector<float>& rows, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto ms = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
    const int n = (a.w / 14) * (a.h / 14), cells = n / (4 * pool * pool);
    last_on_card_ = false;
    if (card_ && image_ != nullptr && n > 0 && region_patches_ < n) {
        done();
        // a region no smaller than a usual picture's, so that a request's pictures share one
        for (const int want : {std::max(n, 4096), n}) {
            uint8_t* at = room ? room(region_bytes(want)) : nullptr;
            if (at == nullptr) continue;
            region_ = at, region_patches_ = want;
            break;
        }
    }
    if (region_ != nullptr && region_patches_ >= n) {
        if (!on_card(a, b, pool, region_, true, rows, err)) return false;
        last_on_card_ = true;
        basalt::log::info("basalt vision", "picture of %d tokens encoded on the card in %.0f ms, %.0f MiB borrowed", cells, ms(),
                          static_cast<double>(region_bytes(region_patches_) + beside_bytes()) / 1048576.0);
        return true;
    }
    if (!on_host(a, b, pool, rows, err)) return false;
    basalt::log::info("basalt vision", "picture of %d tokens encoded on the CPU in %.0f ms", cells, ms());
    return true;
}

bool Tower::on_card(const Rgb& a, const Rgb* b, int pool, uint8_t* base, bool cores, std::vector<float>& out, std::string& err) {
    Plan p;
    if (!plan(a, b, pool, p, err)) return false;
    if (image_ == nullptr || stream_ == nullptr) return err = "the tower was opened for the CPU alone", false;
    const int W = g_.width, F = g_.ff, P = g_.proj_hidden, E = g_.text_width, H = g_.heads, n = p.n, m = p.cells;
    const int cap = region_patches_ >= n ? region_patches_ : n;   // a test's own region is the frame's
    const Carve r = carve(g_, slice_, cap);
    cudaStream_t s = stream_;
    if (!dense_) {
        dense_ = std::make_unique<basalt::oldgpu::Dense>();
        if (!dense_->open(dense_room_, err)) return dense_.reset(), false;
    }
    const auto F32 = [&](uint64_t at) { return reinterpret_cast<float*>(base + at); };
    const auto I32 = [&](uint64_t at) { return reinterpret_cast<int32_t*>(base + at); };
    const auto up = [&](uint64_t at, const void* from, size_t bytes, const char* what) { return good(cudaMemcpyAsync(base + at, from, bytes, cudaMemcpyHostToDevice, s), what, err); };
    const size_t frame = static_cast<size_t>(n) * 14 * 14 * 3;
    std::vector<float> norms;
    for (const std::vector<float>* v : {&pre_w_, &pre_b_, &post_w_, &post_b_}) norms.insert(norms.end(), v->begin(), v->end());
    // pageable sources are copied before each call returns
    if (!up(r.patch_w, patch_w_.data(), patch_w_.size() * 4, "the tower's weights") || !up(r.table, table_.data(), table_.size() * 4, "the tower's weights") ||
        !up(r.norms, norms.data(), norms.size() * 4, "the tower's weights") || !up(r.inv, inv_freq_, sizeof inv_freq_, "the tower's tables") ||
        !up(r.order, p.order.data(), p.order.size() * 4, "the window order") || !up(r.at, p.at.data(), p.at.size() * 4, "the window order") ||
        !up(r.window, p.window.data(), p.window.size() * 4, "the windows") || !up(r.whole, p.whole.data(), p.whole.size() * 4, "the windows") ||
        !up(r.window_blocks, p.window_blocks.data(), p.window_blocks.size() * 4, "the windows") || !up(r.whole_blocks, p.whole_blocks.data(), p.whole_blocks.size() * 4, "the windows") ||
        !up(r.rgb, a.px.data(), frame, "the picture") || (b != nullptr && !up(r.rgb + frame, b->px.data(), frame, "the picture")))
        return false;
    float *x = F32(r.x), *att = F32(r.att), *big = F32(r.big), *h = F32(r.h), *c = F32(r.c);
    const float* norm = F32(r.norms);
    // a slice of the image into the region, and a staged matrix as it lies there
    // Slice i lies in place i % 2. Its copy is queued a slice ahead on the copies' stream, behind the end of the layer that
    // read that place last; the kernels of slice i wait for it. So a layer's weights cross the bus while the layer before runs.
    const int slices = g_.layers + 3;
    uint64_t place = r.slice;   // of the slice at work
    const auto send = [&](int i) {
        const int at = i % 2;
        return (i < 2 || good(cudaStreamWaitEvent(copies_, free_[at], 0), "a layer of the tower", err)) &&
               good(cudaMemcpyAsync(base + (at ? r.slice2 : r.slice), image_ + static_cast<uint64_t>(i) * slice_, slice_, cudaMemcpyHostToDevice, copies_), "a layer of the tower", err) &&
               good(cudaEventRecord(ready_[at], copies_), "a layer of the tower", err);
    };
    const auto fetch = [&](int i) {   // before the kernels of slice i are queued
        if (i > 0 && !good(cudaEventRecord(free_[(i - 1) % 2], s), "a layer of the tower", err)) return false;   // slice i - 1 is through
        if (i == 0 && !send(0)) return false;
        if (i + 1 < slices && !send(i + 1)) return false;
        place = i % 2 ? r.slice2 : r.slice;
        return good(cudaStreamWaitEvent(s, ready_[i % 2], 0), "a layer of the tower", err);
    };
    const auto here = [&](const Staged& st) {
        Matrix mt = st.m;
        mt.w = base + place + st.at;
        dense_->load(mt);
        return mt;
    };
    tower::patch_rows(base + r.rgb, base + r.rgb + (b != nullptr ? frame : 0), p.gw, n, big, s);
    tower::product(big, F32(r.patch_w), att, n, W, kPatchRow, s);
    tower::embed(att, I32(r.order), F32(r.table), g_.grid, norm, norm + W, x, n, W, p.gh, p.gw, g_.eps, s);
    float *q = big, *k = big + static_cast<size_t>(n) * W, *v = k + static_cast<size_t>(n) * W;
    for (int l = 0; l < g_.layers; ++l) {
        const Layer& L = layers_[static_cast<size_t>(l)];
        if (!fetch(l)) return false;
        const float* vec = F32(place + L.vectors);
        const float *ln1w = vec, *ln1b = vec + W, *ln2w = vec + 2 * W, *ln2b = vec + 3 * W, *bq = vec + 4 * W, *bk = vec + 5 * W, *bv = vec + 6 * W, *bo = vec + 7 * W,
                    *bup = vec + 8 * W, *bdown = bup + F;
        const Matrix mq = here(L.q), mk = here(L.k), mv = here(L.v), mo = here(L.o), mup = here(L.up), mdown = here(L.down);
        for (int r0 = 0; r0 < n; r0 += kPiece) {
            const int rc = std::min(kPiece, n - r0);
            tower::layer_norm(x + static_cast<size_t>(r0) * W, ln1w, ln1b, h, rc, W, W, g_.eps, s);
            if (!dense_->run(s, mq, h, c, rc, cores, err, false, 3 * W) || !dense_->run(s, mk, h, c + W, rc, cores, err, true, 3 * W) ||
                !dense_->run(s, mv, h, c + 2 * W, rc, cores, err, true, 3 * W))
                return false;
            tower::turn(c, bq, bk, bv, I32(r.order), F32(r.inv), p.gw, r0, rc, H, q, k, v, s);
        }
        const bool full = g_.full[static_cast<size_t>(l)];
        if (cores && half_attention_)   // a picture's own arithmetic on cards with FP16 tensor cores; a test's FP32 products keep FP32 here too
            tower::attend_cores(q, k, v, I32(full ? r.whole_blocks : r.window_blocks), static_cast<int>((full ? p.whole_blocks : p.window_blocks).size() / 4), H, att, s);
        else
            tower::attend(q, k, v, I32(full ? r.whole : r.window), n, H, att, s);
        for (int r0 = 0; r0 < n; r0 += kPiece) {
            const int rc = std::min(kPiece, n - r0);
            if (!dense_->run(s, mo, att + static_cast<size_t>(r0) * W, c, rc, cores, err)) return false;
            tower::add_bias(x + static_cast<size_t>(r0) * W, c, bo, rc, W, W, s);
        }
        for (int r0 = 0; r0 < n; r0 += kPiece) {
            const int rc = std::min(kPiece, n - r0);
            tower::layer_norm(x + static_cast<size_t>(r0) * W, ln2w, ln2b, h, rc, W, W, g_.eps, s);
            if (!dense_->run(s, mup, h, c, rc, cores, err)) return false;
            tower::gelu(c, bup, rc, F, s);
            if (!dense_->run(s, mdown, c, h, rc, cores, err)) return false;
            tower::add_bias(x + static_cast<size_t>(r0) * W, h, bdown, rc, W, W, s);
        }
    }
    // the last norm, the pool and the shuffle into att; the adapter's three products through big
    tower::pool_shuffle(x, I32(r.at), norm + 2 * W, norm + 3 * W, p.gh, p.gw, pool, W, g_.eps, att, s);
    float *a1 = big, *a2 = big + static_cast<size_t>(m) * P, *y = a2 + static_cast<size_t>(m) * P;
    const auto adapt = [&](int slice, const Staged& st, const float* in, float* to, bool act) {
        if (!fetch(g_.layers + slice)) return false;
        const Matrix mt = here(st);
        for (int r0 = 0; r0 < m; r0 += kPiece) {
            const int rc = std::min(kPiece, m - r0);
            if (!dense_->run(s, mt, in + static_cast<size_t>(r0) * mt.n_in, to + static_cast<size_t>(r0) * mt.n_out, rc, cores, err)) return false;
        }
        if (act) tower::gelu(to, nullptr, m, mt.n_out, s);
        return true;
    };
    if (!adapt(0, fc1_, att, a1, true) || !adapt(1, fc2_, a1, a2, true) || !adapt(2, proj_, a2, y, false)) return false;
    tower::rms(y, m, E, g_.text_eps, s);
    out.resize(static_cast<size_t>(m) * E);
    return good(cudaMemcpyAsync(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost, s), "the picture's rows", err) &&
           good(cudaStreamSynchronize(s), "the vision tower", err) && good(cudaGetLastError(), "the vision tower's kernels", err);
}

}  // namespace basalt::models::museglimmer::oldgpu
