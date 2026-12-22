// src/models/qwen35/backend_ext.cpp - qwen35 dense extension table (v2): per-arch registration + host scalar reference.
//
// The extension table itself is a pure POD of function pointers (include/basalt/dense/backend_ext.hpp); the CUDA
// launchers live in backend_ext_kernels.cu.  Registration goes through each compiled old-GPU backend's plan-time
// extension registry (ext_ampere / ext_turing / ext_pascal / ext_volta) so models never edit arch-owned kernel dirs.
#include "models/qwen35/backend_ext_internal.hpp"

#include "basalt/backend/ext.hpp"

#if defined(BASALT_INFERRUM_PROFILE_LEGACY)
#include "backend/arch/ampere/ext_ampere.hpp"
#include "backend/arch/pascal/ext_pascal.hpp"
#include "backend/arch/turing/ext_turing.hpp"
#include "backend/arch/volta/ext_volta.hpp"
#elif defined(BASALT_INFERRUM_PROFILE_MODERN)
#include "backend/arch/ampere/ext_ampere.hpp"
#include "backend/arch/turing/ext_turing.hpp"
#endif

#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::models::qwen35::backend_ext {
namespace {

const dense::backend_ext::Ops kOps{
    &detail::cuda_gdn_step,
    &detail::cuda_gdn_chunk,
    &detail::cuda_embed_rows,
    &detail::cuda_rms_norm,
    &detail::cuda_add_rows,
    // v2: this table implements the qwen35 upstream GDN conventions (both gate/scale modes via MixerPlan flags,
    // upstream state layout [S][h_v][S] then conv history [C][3]).
    dense::backend_ext::kGdnConventionsQwen35All,
    &detail::cuda_load_mapped,
    &detail::cuda_store_mapped,
    &detail::cuda_wait_flag,
    &detail::cuda_signal_flag,
};

const backend::ExtensionEntry kEntries[] = {
    {"qwen35", dense::backend_ext::kVersion, &kOps},
    {"qwen35moe", dense::backend_ext::kVersion, &kOps},
};

float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float silu(float x) { return x * sigmoid(x); }

float dot(const float* a, const float* b, int n) {
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) acc = std::fma(a[i], b[i], acc);
    return acc;
}

}  // namespace

basalt::backend::Result register_extensions() {
#if defined(BASALT_INFERRUM_PROFILE_LEGACY) || defined(BASALT_INFERRUM_PROFILE_MODERN)
    constexpr std::size_t n = sizeof(kEntries) / sizeof(kEntries[0]);
    backend::Result first;
#if defined(BASALT_INFERRUM_PROFILE_LEGACY)
    const backend::Result r_amp = backend::arch::ampere::register_extension_table(kEntries, n);
    const backend::Result r_vol = backend::arch::volta::register_extension_table(kEntries, n);
    const backend::Result r_tur = backend::arch::turing::register_extension_table(kEntries, n);
    const backend::Result r_pas = backend::arch::pascal::register_extension_table(kEntries, n);
    const backend::Result* results[] = {&r_amp, &r_vol, &r_tur, &r_pas};
#else
    const backend::Result r_amp = backend::arch::ampere::register_extension_table(kEntries, n);
    const backend::Result r_tur = backend::arch::turing::register_extension_table(kEntries, n);
    const backend::Result* results[] = {&r_amp, &r_tur};
#endif
    for (const backend::Result* r : results) {
        if (!r->ok() && first.ok()) first = *r;
    }
    return first;
#else
    return backend::not_implemented(
        "qwen35 dense extension: this build has no old-GPU backend registries (upstream profile)");
#endif
}

const dense::backend_ext::Ops* extension_ops() { return &kOps; }

basalt::backend::Result host_gdn_forward(const HostGdnInputs& in) {
    auto fail = [](std::string m) { return backend::error(std::move(m)); };
    if (in.rows <= 0 || in.n_embd <= 0 || in.h_k <= 0 || in.h_v <= 0 || in.S <= 0)
        return fail("host gdn: invalid rows/geometry");
    if (in.x == nullptr || in.qkv_w == nullptr || in.z_w == nullptr || in.a_w == nullptr || in.b_w == nullptr ||
        in.out_w == nullptr || in.conv_w == nullptr || in.dt == nullptr || in.ssm_a == nullptr ||
        in.gamma == nullptr || in.state == nullptr || in.out == nullptr)
        return fail("host gdn: null buffer (x/weights/dt/ssm_a/gamma/state/out required)");

    const int H = in.n_embd, hk = in.h_k, hv = in.h_v, S = in.S;
    const int C = (2 * hk + hv) * S;
    const int VD = hv * S;
    const float rsqrtS = 1.0f / std::sqrt(static_cast<float>(S));
    float* state = in.state;
    float* history = in.state + static_cast<size_t>(S) * hv * S;

    std::vector<float> qkv(static_cast<size_t>(in.rows) * C);
    std::vector<float> z(static_cast<size_t>(in.rows) * VD);
    std::vector<float> gate(static_cast<size_t>(in.rows) * hv);
    std::vector<float> beta(static_cast<size_t>(in.rows) * hv);
    std::vector<float> o(static_cast<size_t>(in.rows) * VD);

    for (int t = 0; t < in.rows; ++t) {
        const float* xt = in.x + static_cast<size_t>(t) * H;
        // projections
        for (int c = 0; c < C; ++c)
            qkv[static_cast<size_t>(t) * C + c] = dot(xt, in.qkv_w + static_cast<size_t>(c) * H, H);
        for (int v = 0; v < VD; ++v)
            z[static_cast<size_t>(t) * VD + v] = dot(xt, in.z_w + static_cast<size_t>(v) * H, H);
        for (int h = 0; h < hv; ++h) {
            const float al = dot(xt, in.a_w + static_cast<size_t>(h) * H, H) + in.dt[h];
            const float bl = dot(xt, in.b_w + static_cast<size_t>(h) * H, H);
            const float sc = in.direct_scale ? in.ssm_a[h] : std::exp(in.ssm_a[h]);
            gate[static_cast<size_t>(t) * hv + h] = softplus(al) * sc;
            beta[static_cast<size_t>(t) * hv + h] = sigmoid(bl);
        }
        // conv1d + SiLU (updates history with the raw input of this row)
        for (int c = 0; c < C; ++c) {
            float& raw = qkv[static_cast<size_t>(t) * C + c];
            const float* w = in.conv_w + static_cast<size_t>(c) * 4;
            float* h = history + static_cast<size_t>(c) * 3;
            const float sum = h[0] * w[0] + h[1] * w[1] + h[2] * w[2] + raw * w[3];
            const float raw_copy = raw;
            raw = sum / (1.0f + std::exp(-sum));
            h[0] = h[1];
            h[1] = h[2];
            h[2] = raw_copy;
        }
        // q/k L2 norm (absolute floor eps, upstream dense)
        float* row = qkv.data() + static_cast<size_t>(t) * C;
        for (int h = 0; h < 2 * hk; ++h) {
            float* head = row + static_cast<size_t>(h) * S;
            float ss = 0.0f;
            for (int i = 0; i < S; ++i) ss = std::fma(head[i], head[i], ss);
            const float inv = 1.0f / std::sqrt(ss + in.eps);
            for (int i = 0; i < S; ++i) head[i] *= inv;
        }
        // recurrence per value head (key head = value head % h_k), upstream state layout [S][h_v][S]
        for (int h = 0; h < hv; ++h) {
            const int kh = h % hk;
            const float decay = std::exp(gate[static_cast<size_t>(t) * hv + h]);
            const float be = beta[static_cast<size_t>(t) * hv + h];
            const float* qh = row + static_cast<size_t>(kh) * S;
            const float* khp = row + static_cast<size_t>(hk + kh) * S;
            const float* vh = row + static_cast<size_t>(2 * hk + h) * S;
            for (int j = 0; j < S; ++j) {
                float sk = 0.0f;
                for (int i = 0; i < S; ++i)
                    sk = std::fma(state[(static_cast<size_t>(i) * hv + h) * S + j], khp[i], sk);
                const float delta = (vh[j] - decay * sk) * be;
                float osum = 0.0f;
                for (int i = 0; i < S; ++i) {
                    const size_t idx = (static_cast<size_t>(i) * hv + h) * S + j;
                    const float ns = std::fma(decay, state[idx], khp[i] * delta);
                    state[idx] = ns;
                    osum = std::fma(ns, qh[i], osum);
                }
                o[(static_cast<size_t>(t) * hv + h) * S + j] = osum * rsqrtS;
            }
        }
        // closing gated RMSNorm per value head
        for (int h = 0; h < hv; ++h) {
            const size_t base = (static_cast<size_t>(t) * hv + h) * S;
            float ss = 0.0f;
            for (int j = 0; j < S; ++j) ss = std::fma(o[base + j], o[base + j], ss);
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(S) + in.eps);
            for (int j = 0; j < S; ++j) {
                const float zv = z[static_cast<size_t>(t) * VD + h * S + j];
                const float act = in.silu_gate ? silu(zv) : sigmoid(zv);
                o[base + j] = o[base + j] * inv * in.gamma[j] * act;
            }
        }
        // output projection
        float* out_t = in.out + static_cast<size_t>(t) * H;
        const float* yt = o.data() + static_cast<size_t>(t) * VD;
        for (int h = 0; h < H; ++h) out_t[h] = dot(yt, in.out_w + static_cast<size_t>(h) * VD, VD);
    }
    return {};
}

}  // namespace basalt::models::qwen35::backend_ext
