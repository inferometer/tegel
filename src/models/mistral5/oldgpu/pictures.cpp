// src/models/mistral5/oldgpu/pictures.cpp - see pictures.hpp. The graph is that of Basalt's image encoder
// (src/models/mistral5/vision.cpp, MIT) and of llama.cpp's pixtral projector (tools/mtmd/models/pixtral.cpp, MIT), whose
// tensor names the file has: mm.input_norm is the norm before the merger, mm.patch_merger the 2x2 merge, mm.1 and mm.2
// the adapter, ffn_gate the product SiLU is taken of and ffn_up the one it multiplies.
#include "models/mistral5/oldgpu/pictures.hpp"

#include "backend/common/mx_gemm.hpp"
#include "basalt/core/long_work.hpp"
#include "basalt/kernels/cpu/cpu_quota.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/vision/mmproj.hpp"
#include "models/mistral5/oldgpu/pictures_kernels.hpp"
#include "vision/cpu_pool.hpp"
#include "vision/gemm_cpu.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>

namespace basalt::models::mistral5::oldgpu {

namespace {

namespace mx = basalt::backend::mx;

constexpr uint32_t kF32 = 0, kF16 = 1, kBf16 = 30;
constexpr int kCell = 28;                          // pixels a merged cell spans (14-pixel patches, 2x2)
constexpr int kMostQueries = 256;                  // the attention's query rows a launch, at most
constexpr uint64_t kScoreBytes = 64ull << 20;      // its scores, where that leaves 16 rows or more
constexpr uint64_t kSlack = 2ull << 20;            // behind a buffer's last matrix: a product's tile may read past its rows

uint64_t align(uint64_t v) { return (v + 255) & ~255ull; }
int pad32(int v) { return (v + 31) / 32 * 32; }

float bf16_value(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// To the nearest BF16, ties to even.
uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) return static_cast<uint16_t>(u >> 16);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float half_value(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16, man = h & 0x3ffu;
    const int exp = (h >> 10) & 31;
    if (exp == 0) return std::ldexp(static_cast<float>(man), -24) * (sign ? -1.f : 1.f);
    const uint32_t u = sign | (exp == 31 ? 0x7f800000u : static_cast<uint32_t>(exp + 112) << 23) | (man << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

bool cuda_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

/// A matrix [n_out][n_in] of BF16 rows at `at` of its buffer.
struct Mat {
    uint64_t at = 0;
    int n_out = 0, n_in = 0, top = 0;
    uint64_t bytes() const { return static_cast<uint64_t>(n_out) * n_in * 2; }
};

struct LayerMats {
    Mat q, k, v, out, gate, up, down;
    uint64_t ln1 = 0, ln2 = 0;
};

}  // namespace

struct Pictures::Impl {
    int W = 0, F = 0, E = 0, heads = 0, hd = 0, patch = 0, image = 0, layers = 0, threads = 1;
    int patch_ld = 0;        // a patch row's values, padded to whole 32s
    float theta = 1e4f, eps = 1e-5f;
    // the globals, then every layer's slice: the same offsets in a slice for every layer, the tops each layer's own
    Mat g_patch, g_merger, g_in, g_out;
    uint64_t g_ln_pre = 0, g_norm = 0, g_bytes = 0;
    LayerMats slice;
    uint64_t slice_bytes = 0;
    std::vector<std::array<int, 7>> tops;   // by layer: q, k, v, out, gate, up, down
    uint8_t* host = nullptr;
    uint64_t host_bytes = 0;
    bool pinned = false;
    std::vector<float> img_break;

    ~Impl() {
        if (host == nullptr) return;
        if (pinned) cudaFreeHost(host);
        else platform::free_aligned(host);
    }

    const uint8_t* layer_host(int l) const { return host + g_bytes + static_cast<uint64_t>(l) * slice_bytes; }
    LayerMats layer(int l) const {
        LayerMats m = slice;
        const std::array<int, 7>& t = tops[static_cast<size_t>(l)];
        m.q.top = t[0], m.k.top = t[1], m.v.top = t[2], m.out.top = t[3], m.gate.top = t[4], m.up.top = t[5], m.down.top = t[6];
        return m;
    }
    int queries(int n) const {
        const uint64_t fit = kScoreBytes / (static_cast<uint64_t>(heads) * static_cast<uint64_t>(n) * 4);
        return std::min(n, static_cast<int>(std::clamp<uint64_t>(fit, 16, kMostQueries)));
    }

    /// The work buffers of n patches, carved in order.
    struct Region {
        float *x, *h, *q, *k, *v, *big;
        uint64_t big_floats;
        uint16_t* scratch;
        uint8_t* globals;
        uint8_t* layer[2];
        uint64_t bytes;
    };
    Region carve(uint8_t* base, int n) const {
        Region r{};
        uint64_t o = 0;
        const auto take = [&](uint64_t b) {
            uint8_t* p = base ? base + o : nullptr;
            o += align(b);
            return p;
        };
        const uint64_t N = static_cast<uint64_t>(n), row = N * static_cast<uint64_t>(W) * 4;
        r.x = reinterpret_cast<float*>(take(row));
        r.h = reinterpret_cast<float*>(take(row));
        r.q = reinterpret_cast<float*>(take(row));
        r.k = reinterpret_cast<float*>(take(row));
        r.v = reinterpret_cast<float*>(take(row));
        // the picture and its patch rows; the scores of a launch; gate and up of the MLP's rows; the merge's input; the adapter's rows
        uint64_t big = N * static_cast<uint64_t>(3 * patch * patch + patch_ld);
        big = std::max(big, static_cast<uint64_t>(heads) * static_cast<uint64_t>(queries(n)) * N);
        big = std::max(big, static_cast<uint64_t>(std::min(n, kMostQueries)) * 2 * static_cast<uint64_t>(F));
        big = std::max(big, N * static_cast<uint64_t>(W));
        big = std::max(big, N / 4 * 2 * static_cast<uint64_t>(E));
        r.big_floats = big;
        r.big = reinterpret_cast<float*>(take(big * 4));
        // a product's input rows in FP16: the widest are a stream's, the MLP's and the adapter's
        const uint64_t halves = std::max({N * static_cast<uint64_t>(W), big / 2, N / 4 * static_cast<uint64_t>(E)});
        r.scratch = reinterpret_cast<uint16_t*>(take(halves * 2));
        r.globals = take(g_bytes + kSlack);
        r.layer[0] = take(slice_bytes + kSlack);
        r.layer[1] = take(slice_bytes + kSlack);
        r.bytes = o;
        return r;
    }

    bool stage(const vision::Mmproj& mp, std::string& err);
    bool on_card(const std::vector<float>& planar, const ImagePlan& p, uint8_t* base, std::vector<float>& out, std::string& err) const;
    void on_host(const std::vector<float>& planar, const ImagePlan& p, bool plain, std::vector<float>& out) const;
};

// ---- staging

bool Pictures::Impl::stage(const vision::Mmproj& mp, std::string& err) {
    const int pp = 3 * patch * patch;
    patch_ld = pad32(pp);
    uint64_t o = 0;
    const auto mat = [&](Mat& m, int n_out, int n_in) {
        m.at = o, m.n_out = n_out, m.n_in = n_in;
        o += align(m.bytes());
    };
    const auto vec = [&](uint64_t& at) {
        at = o;
        o += align(static_cast<uint64_t>(W) * 4);
    };
    mat(g_patch, W, patch_ld), vec(g_ln_pre), vec(g_norm), mat(g_merger, W, 4 * W), mat(g_in, E, W), mat(g_out, E, E);
    g_bytes = o;
    o = 0;
    mat(slice.q, W, W), mat(slice.k, W, W), mat(slice.v, W, W), mat(slice.out, W, W);
    mat(slice.gate, F, W), mat(slice.up, F, W), mat(slice.down, W, F);
    vec(slice.ln1), vec(slice.ln2);
    slice_bytes = o;
    host_bytes = g_bytes + static_cast<uint64_t>(layers) * slice_bytes;
    if (cudaHostAlloc(reinterpret_cast<void**>(&host), host_bytes, cudaHostAllocPortable) == cudaSuccess) {
        pinned = true;
    } else {
        (void) cudaGetLastError();
        host = static_cast<uint8_t*>(platform::alloc_aligned(host_bytes, 4096));
        if (host == nullptr) return err = "no memory for the image encoder's weights", false;
        log::warn("basalt vision", "cannot pin %.0f MiB for the image encoder's weights, they wait in pageable memory", static_cast<double>(host_bytes) / 1048576.0);
    }
    std::memset(host, 0, host_bytes);
    int64_t rounded = 0;
    // A matrix [n_out][n_in] of the file, its rows as they lie (ggml's first axis is the contiguous one), into BF16 rows
    // m.n_in wide. The release's weights are BF16, so its F32 tensors convert without a change; an FP16 file rounds.
    const auto matrix = [&](const std::string& name, uint8_t* base, Mat& m, int n_in) {
        const vision::TensorRef* t = mp.find(name);
        const int64_t want = static_cast<int64_t>(m.n_out) * n_in;
        if (t == nullptr || t->elems() != want || (t->type != kF32 && t->type != kF16 && t->type != kBf16))
            return err = "the projector's " + name + " is missing or not of the encoder's shape", false;
        uint16_t* dst = reinterpret_cast<uint16_t*>(base + m.at);
        for (int r = 0; r < m.n_out; ++r)
            for (int c = 0; c < n_in; ++c) {
                const size_t i = static_cast<size_t>(r) * n_in + c;
                uint16_t b;
                if (t->type == kBf16) {
                    b = static_cast<const uint16_t*>(t->data)[i];
                } else {
                    const float f = t->type == kF32 ? static_cast<const float*>(t->data)[i] : half_value(static_cast<const uint16_t*>(t->data)[i]);
                    b = to_bf16(f);
                    rounded += bf16_value(b) != f;
                }
                dst[static_cast<size_t>(r) * m.n_in + c] = b;
            }
        mx::Bf16 w{dst, m.n_out, m.n_in, 0};
        mx::bf16_top(dst, w);
        m.top = w.top;
        return true;
    };
    const auto vector = [&](const std::string& name, uint8_t* to, int n) {
        const vision::TensorRef* t = mp.find(name);
        if (t == nullptr || t->elems() != n || (t->type != kF32 && t->type != kF16 && t->type != kBf16))
            return err = "the projector's " + name + " is missing or not of the encoder's shape", false;
        float* dst = reinterpret_cast<float*>(to);
        for (int i = 0; i < n; ++i)
            dst[i] = t->type == kF32 ? static_cast<const float*>(t->data)[i]
                     : t->type == kBf16 ? bf16_value(static_cast<const uint16_t*>(t->data)[i]) : half_value(static_cast<const uint16_t*>(t->data)[i]);
        return true;
    };
    for (const char* other : {"mm.1.bias", "mm.2.bias", "v.patch_embd.bias", "v.position_embd.weight", "v.class_embd"})
        if (mp.find(other) != nullptr) return err = std::string("the projector has ") + other + ", which this encoder does not read", false;
    // the patch convolution [W][3][patch][patch] is a product over a patch's values (channel, row, column)
    if (!matrix("v.patch_embd.weight", host, g_patch, pp) || !vector("v.pre_ln.weight", host + g_ln_pre, W) ||
        !vector("mm.input_norm.weight", host + g_norm, W) || !matrix("mm.patch_merger.weight", host, g_merger, 4 * W) ||
        !matrix("mm.1.weight", host, g_in, W) || !matrix("mm.2.weight", host, g_out, E))
        return false;
    tops.resize(static_cast<size_t>(layers));
    for (int l = 0; l < layers; ++l) {
        uint8_t* base = host + g_bytes + static_cast<uint64_t>(l) * slice_bytes;
        const std::string b = "v.blk." + std::to_string(l) + ".";
        LayerMats m = slice;
        if (!matrix(b + "attn_q.weight", base, m.q, W) || !matrix(b + "attn_k.weight", base, m.k, W) || !matrix(b + "attn_v.weight", base, m.v, W) ||
            !matrix(b + "attn_out.weight", base, m.out, W) || !matrix(b + "ffn_gate.weight", base, m.gate, W) ||
            !matrix(b + "ffn_up.weight", base, m.up, W) || !matrix(b + "ffn_down.weight", base, m.down, F) ||
            !vector(b + "ln1.weight", base + m.ln1, W) || !vector(b + "ln2.weight", base + m.ln2, W))
            return false;
        tops[static_cast<size_t>(l)] = {m.q.top, m.k.top, m.v.top, m.out.top, m.gate.top, m.up.top, m.down.top};
    }
    if (const vision::TensorRef* t = mp.find("v.token_embd.img_break"); t != nullptr && t->type == kF32 && t->elems() == E)
        img_break.assign(static_cast<const float*>(t->data), static_cast<const float*>(t->data) + E);
    if (rounded > 0)
        log::warn("basalt vision", "%lld of the projector's weights are not BF16 values and were rounded to them: the BF16 projector file has the release's own",
                  static_cast<long long>(rounded));
    return true;
}

Pictures::Pictures() = default;
Pictures::~Pictures() = default;

bool Pictures::open(const core::FileRange& section, int width, int threads, std::string& err) {
    if (section.empty() || section.size() == 0) {
        err = "the pack has no vision tower (section vision/mmproj): attach one with tools/convert/convert.py --mmproj FILE --into PACK";
        return false;
    }
    vision::Mmproj mp;
    if (!mp.open(section, err, "pixtral")) return false;
    const vision::Hparams& hp = mp.hp();
    auto m = std::make_unique<Impl>();
    m->W = hp.embd, m->F = hp.ffn, m->E = hp.proj, m->heads = hp.heads, m->hd = hp.embd / hp.heads;
    m->patch = hp.patch, m->image = hp.image_size, m->layers = hp.layers, m->threads = kernels::cpu::threads_in_quota(threads);
    m->eps = hp.eps;
    if (hp.rope_theta > 0.f) m->theta = hp.rope_theta;
    if (hp.proj != width) {
        err = "the vision tower's rows are " + std::to_string(hp.proj) + " wide, the model's " + std::to_string(width);
        return false;
    }
    if (hp.patch * hp.merge != kCell || hp.merge != 2 || hp.image_size < kCell || m->W % 32 || m->F % 32 || m->E % 32 || m->hd % 4 || m->hd > kPictureHeadDim) {
        err = "an image encoder of another patch, merge, width or head size";
        return false;
    }
    if (!m->stage(mp, err)) return false;
    impl_ = std::move(m);
    return true;
}

uint64_t Pictures::host_bytes() const { return impl_ ? impl_->host_bytes : 0; }
int Pictures::image_size() const { return impl_ ? impl_->image : 0; }
const std::vector<float>& Pictures::img_break() const {
    static const std::vector<float> none;
    return impl_ ? impl_->img_break : none;
}
// with room for the buffers to begin at a multiple of 256 bytes, wherever the region does
uint64_t Pictures::region_bytes(const ImagePlan& p) const { return impl_ ? impl_->carve(nullptr, p.cols * p.rows * 4).bytes + 256 : 0; }

void Pictures::done() {
    at_ = nullptr;
    have_ = 0;
}

bool Pictures::encode(const std::vector<float>& planar, const ImagePlan& p, const Room& room, std::vector<float>& rows, std::string& err) {
    if (!impl_) { err = "started without --vision"; return false; }
    const Impl& m = *impl_;
    const int side = (m.image - 1) / kCell + 1, tokens = p.cols * p.rows;
    if (p.cols < 1 || p.rows < 1 || p.cols > side || p.rows > side || planar.size() != static_cast<size_t>(3) * p.w() * p.h()) {
        err = "a picture outside the encoder's plan";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const auto ms = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
    const uint64_t need = region_bytes(p);
    if (room && have_ < need) {
        done();
        if ((at_ = room(need)) != nullptr) have_ = need;
    }
    if (at_ != nullptr && have_ >= need) {
        if (!m.on_card(planar, p, at_, rows, err)) { err = "the vision encoder failed: " + err; return false; }
        borrowed_ = have_;
        log::info("basalt vision", "picture of %d tokens encoded on the card in %.0f ms, %.0f MiB borrowed", tokens, ms(), static_cast<double>(have_) / 1048576.0);
        return true;
    }
    borrowed_ = 0;
    m.on_host(planar, p, false, rows);
    log::info("basalt vision", "picture of %d tokens encoded on the CPU in %.0f ms", tokens, ms());
    return true;
}

bool Pictures::encode_host(const std::vector<float>& planar, const ImagePlan& p, bool plain, std::vector<float>& rows, std::string& err) const {
    if (!impl_ || p.cols < 1 || p.rows < 1 || planar.size() != static_cast<size_t>(3) * p.w() * p.h()) {
        err = "a picture outside the encoder's plan";
        return false;
    }
    impl_->on_host(planar, p, plain, rows);
    return true;
}

// ---- the card

bool Pictures::Impl::on_card(const std::vector<float>& planar, const ImagePlan& p, uint8_t* base, std::vector<float>& out, std::string& err) const {
    const int gx = p.cols * 2, gy = p.rows * 2, n = gx * gy, nm = n / 4, pp = 3 * patch * patch;
    const Region r = carve(base + (256 - reinterpret_cast<uintptr_t>(base) % 256) % 256, n);
    cudaStream_t s = nullptr, cs = nullptr;
    cudaEvent_t ready[2] = {}, freed[2] = {};
    bool ok = cuda_ok(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream", err) &&
              cuda_ok(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "stream", err);
    for (int i = 0; ok && i < 2; ++i)
        ok = cuda_ok(cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming), "event", err) &&
             cuda_ok(cudaEventCreateWithFlags(&freed[i], cudaEventDisableTiming), "event", err);
    // y [rows][m.n_out] = x [rows][m.n_in] . m^T, the matrix in `buf` on the card
    const auto product = [&](const uint8_t* buf, const Mat& m, const float* x, float* y, int rows) {
        const mx::Bf16 w{reinterpret_cast<const uint16_t*>(buf + m.at), m.n_out, m.n_in, m.top};
        return ok && (ok = mx::bf16_batch(s, w, x, y, rows, r.scratch, err));
    };
    const auto fetch = [&](int l) {   // layer l into buffer l % 2 on the copy stream, once the layer before it there is done
        const int b = l & 1;
        if (l >= 2) cudaStreamWaitEvent(cs, freed[b], 0);
        ok = ok && cuda_ok(cudaMemcpyAsync(r.layer[b], layer_host(l), slice_bytes, cudaMemcpyHostToDevice, cs), "streaming a layer", err);
        cudaEventRecord(ready[b], cs);
    };
    try {
        if (ok) {
            ok = cuda_ok(cudaMemsetAsync(r.globals + g_bytes, 0, kSlack, s), "the encoder's weights", err) &&
                 cuda_ok(cudaMemsetAsync(r.layer[0] + slice_bytes, 0, kSlack, s), "the encoder's weights", err) &&
                 cuda_ok(cudaMemsetAsync(r.layer[1] + slice_bytes, 0, kSlack, s), "the encoder's weights", err) &&
                 cuda_ok(cudaMemcpyAsync(r.globals, host, g_bytes, cudaMemcpyHostToDevice, s), "the encoder's weights", err);
            if (layers > 0) fetch(0);
            if (layers > 1) fetch(1);
            // the picture in the big buffer, its patch rows behind it; the pixels stay FP32 through their product
            float* rowsf = r.big + static_cast<size_t>(n) * pp;
            ok = ok && cuda_ok(cudaMemcpyAsync(r.big, planar.data(), planar.size() * 4, cudaMemcpyHostToDevice, s), "the picture", err);
            if (ok) {
                p_patches(r.big, gx, gy, patch, patch_ld, rowsf, s);
                const mx::Bf16 w{reinterpret_cast<const uint16_t*>(r.globals + g_patch.at), W, patch_ld, g_patch.top};
                ok = mx::bf16_rows(s, w, rowsf, r.q, n, err);
            }
            if (ok) p_rms(r.q, reinterpret_cast<const float*>(r.globals + g_ln_pre), n, W, eps, r.x, s);
        }
        const float scale = 1.f / std::sqrt(static_cast<float>(hd));
        const int qb = queries(n), chunk = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(n), r.big_floats / (2 * static_cast<uint64_t>(F))));
        for (int l = 0; ok && l < layers; ++l) {
            const int b = l & 1;
            cudaStreamWaitEvent(s, ready[b], 0);
            const uint8_t* L = r.layer[b];
            const LayerMats m = layer(l);
            p_rms(r.x, reinterpret_cast<const float*>(L + m.ln1), n, W, eps, r.h, s);
            if (!product(L, m.q, r.h, r.q, n) || !product(L, m.k, r.h, r.k, n) || !product(L, m.v, r.h, r.v, n)) break;
            p_rope(r.q, r.k, n, gx, heads, hd, theta, s);
            for (int q0 = 0; q0 < n; q0 += qb) p_attend(r.q, r.k, r.v, n, q0, std::min(qb, n - q0), heads, hd, scale, r.big, r.h, s);
            if (!product(L, m.out, r.h, r.q, n)) break;
            p_add(r.x, r.q, static_cast<int64_t>(n) * W, s);
            p_rms(r.x, reinterpret_cast<const float*>(L + m.ln2), n, W, eps, r.h, s);
            // the MLP a chunk of rows at a time: gate, then up behind it
            for (int r0 = 0; ok && r0 < n; r0 += chunk) {
                const int rc = std::min(chunk, n - r0);
                float* gate = r.big;
                float* up = r.big + static_cast<size_t>(rc) * F;
                if (!product(L, m.gate, r.h + static_cast<size_t>(r0) * W, gate, rc) || !product(L, m.up, r.h + static_cast<size_t>(r0) * W, up, rc)) break;
                p_swiglu(gate, up, static_cast<int64_t>(rc) * F, gate, s);
                if (!product(L, m.down, gate, r.q + static_cast<size_t>(r0) * W, rc)) break;
            }
            if (!ok) break;
            p_add(r.x, r.q, static_cast<int64_t>(n) * W, s);
            cudaEventRecord(freed[b], s);
            if (l + 2 < layers) fetch(l + 2);
        }
        if (ok) {
            // the 2x2 merge, then the adapter: gelu(x . in^T) . out^T
            p_rms(r.x, reinterpret_cast<const float*>(r.globals + g_norm), n, W, eps, r.h, s);
            p_unfold2(r.h, gx, gy, W, r.big, s);
            float* a = r.big;
            float* y = r.big + static_cast<size_t>(nm) * E;
            if (product(r.globals, g_merger, r.big, r.q, nm) && product(r.globals, g_in, r.q, a, nm)) {
                p_gelu(a, static_cast<int64_t>(nm) * E, s);
                product(r.globals, g_out, a, y, nm);
            }
            out.resize(static_cast<size_t>(nm) * E);
            ok = ok && cuda_ok(cudaMemcpyAsync(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost, s), "the rows", err) &&
                 cuda_ok(cudaStreamSynchronize(s), "the encoder", err);
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    if (s) cudaStreamSynchronize(s);
    if (cs) cudaStreamSynchronize(cs);
    for (int i = 0; i < 2; ++i) {
        if (ready[i]) cudaEventDestroy(ready[i]);
        if (freed[i]) cudaEventDestroy(freed[i]);
    }
    if (s) cudaStreamDestroy(s);
    if (cs) cudaStreamDestroy(cs);
    return ok;
}

// ---- the CPU

namespace {

/// The host's operations: with the pool and the CPU encoder's products, or plain loops with sums in double.
struct HostOps {
    int threads = 1;
    bool plain = false;

    // y [rows][n_out] = x [rows][n_in] . w^T
    void product(const uint16_t* w, int n_out, int n_in, const float* x, float* y, int rows) const {
        if (!plain) return vision::gemm_bf16w(x, w, y, rows, n_out, n_in, threads, false);
        for (int r = 0; r < rows; ++r)
            for (int o = 0; o < n_out; ++o) {
                double a = 0.0;
                for (int i = 0; i < n_in; ++i) a += static_cast<double>(x[static_cast<size_t>(r) * n_in + i]) * bf16_value(w[static_cast<size_t>(o) * n_in + i]);
                y[static_cast<size_t>(r) * n_out + o] = static_cast<float>(a);
            }
    }
    static void rms(const float* x, const float* w, int rows, int n, float eps, float* out) {
        for (int r = 0; r < rows; ++r) {
            const float* xr = x + static_cast<size_t>(r) * n;
            double ss = 0.0;
            for (int i = 0; i < n; ++i) ss += static_cast<double>(xr[i]) * xr[i];
            const float inv = 1.f / std::sqrt(static_cast<float>(ss / n) + eps);
            for (int i = 0; i < n; ++i) out[static_cast<size_t>(r) * n + i] = xr[i] * inv * w[i];
        }
    }
    static void rope(float* q, float* k, int rows, int gx, int heads, int hd, float theta) {
        const int W = heads * hd, half = hd / 2;
        for (int r = 0; r < rows; ++r) {
            const float y = static_cast<float>(r / gx), x = static_cast<float>(r % gx);
            for (int j = 0; j < W / 2; ++j) {
                const int i = j % half, m = i < half / 2 ? 2 * i : 2 * (i - half / 2) + 1;
                const float f = static_cast<float>(std::pow(static_cast<double>(theta), -2.0 * m / hd));
                const float ang = (i < half / 2 ? y : x) * f, sn = std::sin(ang), cs = std::cos(ang);
                for (float* t : {q, k}) {
                    float* row = t + static_cast<size_t>(r) * W;
                    const float a = row[2 * j], b = row[2 * j + 1];
                    row[2 * j] = a * cs - b * sn;
                    row[2 * j + 1] = a * sn + b * cs;
                }
            }
        }
    }
    // out [n][heads * hd] = softmax(scale q k^T) v, head by head
    void attend(const float* q, const float* k, const float* v, int n, int heads, int hd, float scale, float* out) const {
        const int W = heads * hd;
        if (plain) {
            std::vector<double> sc(static_cast<size_t>(n));
            for (int h = 0; h < heads; ++h)
                for (int a = 0; a < n; ++a) {
                    const float* qr = q + static_cast<size_t>(a) * W + static_cast<size_t>(h) * hd;
                    double m = -INFINITY, sum = 0.0;
                    for (int j = 0; j < n; ++j) {
                        const float* kr = k + static_cast<size_t>(j) * W + static_cast<size_t>(h) * hd;
                        double s = 0.0;
                        for (int i = 0; i < hd; ++i) s += static_cast<double>(qr[i]) * kr[i];
                        sc[static_cast<size_t>(j)] = s * scale;
                        m = std::max(m, s * scale);
                    }
                    for (int j = 0; j < n; ++j) sum += sc[static_cast<size_t>(j)] = std::exp(sc[static_cast<size_t>(j)] - m);
                    for (int d = 0; d < hd; ++d) {
                        double o = 0.0;
                        for (int j = 0; j < n; ++j) o += sc[static_cast<size_t>(j)] * v[static_cast<size_t>(j) * W + static_cast<size_t>(h) * hd + d];
                        out[static_cast<size_t>(a) * W + static_cast<size_t>(h) * hd + d] = static_cast<float>(o / sum);
                    }
                }
            return;
        }
        // a head's queries and keys as rows of their own, its values by columns: two products a block of queries
        const int qb = std::min(n, kMostQueries);
        std::vector<float> qh(static_cast<size_t>(n) * hd), kh(qh.size()), vt(qh.size()), sc(static_cast<size_t>(qb) * n), o(static_cast<size_t>(qb) * hd);
        for (int h = 0; h < heads; ++h) {
            for (int j = 0; j < n; ++j) {
                const size_t at = static_cast<size_t>(j) * W + static_cast<size_t>(h) * hd;
                std::memcpy(&qh[static_cast<size_t>(j) * hd], q + at, static_cast<size_t>(hd) * 4);
                std::memcpy(&kh[static_cast<size_t>(j) * hd], k + at, static_cast<size_t>(hd) * 4);
                for (int d = 0; d < hd; ++d) vt[static_cast<size_t>(d) * n + j] = v[at + d];
            }
            for (int q0 = 0; q0 < n; q0 += qb) {
                const int rows = std::min(qb, n - q0);
                vision::gemm_f32w(&qh[static_cast<size_t>(q0) * hd], kh.data(), sc.data(), rows, n, hd, threads);
                vision::vision_parallel_for(rows, threads, [&](int lo, int hi) {
                    for (int a = lo; a < hi; ++a) {
                        float* row = &sc[static_cast<size_t>(a) * n];
                        float m = -INFINITY, sum = 0.f;
                        for (int j = 0; j < n; ++j) m = std::max(m, row[j] *= scale);
                        for (int j = 0; j < n; ++j) sum += row[j] = std::exp(row[j] - m);
                        const float inv = 1.f / sum;
                        for (int j = 0; j < n; ++j) row[j] *= inv;
                    }
                });
                vision::gemm_f32w(sc.data(), vt.data(), o.data(), rows, hd, n, threads);
                for (int a = 0; a < rows; ++a)
                    std::memcpy(out + static_cast<size_t>(q0 + a) * W + static_cast<size_t>(h) * hd, &o[static_cast<size_t>(a) * hd], static_cast<size_t>(hd) * 4);
            }
        }
    }
};

float gelu(float v) { return 0.5f * v * (1.f + std::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v))); }

}  // namespace

void Pictures::Impl::on_host(const std::vector<float>& planar, const ImagePlan& p, bool plain, std::vector<float>& out) const {
    const int gx = p.cols * 2, gy = p.rows * 2, n = gx * gy, nm = n / 4, per = patch * patch, pp = 3 * per;
    const int PW = gx * patch, PH = gy * patch;
    const HostOps ops{threads, plain};
    const auto mat = [](const uint8_t* buf, const Mat& m) { return reinterpret_cast<const uint16_t*>(buf + m.at); };
    const auto vec = [](const uint8_t* buf, uint64_t at) { return reinterpret_cast<const float*>(buf + at); };
    const size_t row = static_cast<size_t>(n) * W;
    std::vector<float> x(row), h(row), q(row), k(row), v(row), t(row);
    {
        std::vector<float> rows(static_cast<size_t>(n) * patch_ld, 0.f);
        for (int r = 0; r < n; ++r)
            for (int i = 0; i < pp; ++i) {
                const int c = i / per, ky = (i % per) / patch, kx = i % patch;
                rows[static_cast<size_t>(r) * patch_ld + i] = planar[(static_cast<size_t>(c) * PH + (r / gx) * patch + ky) * PW + (r % gx) * patch + kx];
            }
        ops.product(mat(host, g_patch), W, patch_ld, rows.data(), t.data(), n);
        HostOps::rms(t.data(), vec(host, g_ln_pre), n, W, eps, x.data());
    }
    const float scale = 1.f / std::sqrt(static_cast<float>(hd));
    std::vector<float> gate(static_cast<size_t>(n) * F), up(gate.size());
    for (int l = 0; l < layers; ++l) {
        const uint8_t* L = layer_host(l);
        HostOps::rms(x.data(), vec(L, slice.ln1), n, W, eps, h.data());
        ops.product(mat(L, slice.q), W, W, h.data(), q.data(), n);
        ops.product(mat(L, slice.k), W, W, h.data(), k.data(), n);
        ops.product(mat(L, slice.v), W, W, h.data(), v.data(), n);
        HostOps::rope(q.data(), k.data(), n, gx, heads, hd, theta);
        ops.attend(q.data(), k.data(), v.data(), n, heads, hd, scale, h.data());
        ops.product(mat(L, slice.out), W, W, h.data(), t.data(), n);
        for (size_t i = 0; i < row; ++i) x[i] += t[i];
        HostOps::rms(x.data(), vec(L, slice.ln2), n, W, eps, h.data());
        ops.product(mat(L, slice.gate), F, W, h.data(), gate.data(), n);
        ops.product(mat(L, slice.up), F, W, h.data(), up.data(), n);
        for (size_t i = 0; i < gate.size(); ++i) gate[i] = gate[i] / (1.f + std::exp(-gate[i])) * up[i];
        ops.product(mat(L, slice.down), W, F, gate.data(), t.data(), n);
        for (size_t i = 0; i < row; ++i) x[i] += t[i];
        if (!plain) core::long_work();   // a large picture takes minutes here: whoever waits hears that it goes on
    }
    HostOps::rms(x.data(), vec(host, g_norm), n, W, eps, h.data());
    std::vector<float> merged(static_cast<size_t>(nm) * 4 * W), a(static_cast<size_t>(nm) * E);
    for (int mr = 0; mr < nm; ++mr) {
        const int by = mr / (gx / 2), bx = mr % (gx / 2);
        for (int i = 0; i < 4 * W; ++i) {
            const int c = i / 4, ky = (i % 4) / 2, kx = i % 2;
            merged[static_cast<size_t>(mr) * 4 * W + i] = h[(static_cast<size_t>(2 * by + ky) * gx + 2 * bx + kx) * W + c];
        }
    }
    ops.product(mat(host, g_merger), W, 4 * W, merged.data(), t.data(), nm);
    ops.product(mat(host, g_in), E, W, t.data(), a.data(), nm);
    for (float& f : a) f = gelu(f);
    out.resize(static_cast<size_t>(nm) * E);
    ops.product(mat(host, g_out), E, E, a.data(), out.data(), nm);
}

}  // namespace basalt::models::mistral5::oldgpu
