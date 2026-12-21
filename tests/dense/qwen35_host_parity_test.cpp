// tests/dense/qwen35_host_parity_test.cpp - host scalar parity checks for the qwen35 dense GDN extension reference.
//
// The CUDA extension kernels cannot run on this host-only test (no GPU): host_gdn_forward in
// src/models/qwen35/backend_ext.cpp implements the same convention sequentially and is checked here against an
// independently written upstream-formula reference (different accumulation loop order), plus chunk-vs-row-step
// equivalence and the alternate sigmoid/exp conventions.  GPU numeric parity is covered separately on hardware.
#include "basalt/models/qwen35/backend_ext.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using basalt::backend::Result;
using basalt::models::qwen35::backend_ext::HostGdnInputs;

namespace {

int fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++fails;
    }
}

// Independent upstream-formula reference for host_gdn_forward parity (computed in a different loop order).
struct RefGdnResult {
    std::vector<float> out;
    std::vector<float> state;
};

RefGdnResult upstream_ref_gdn(const HostGdnInputs& in) {
    const int rows = in.rows, H = in.n_embd, hk = in.h_k, hv = in.h_v, S = in.S;
    const int C = (2 * hk + hv) * S, VD = hv * S;
    RefGdnResult res;
    res.out.assign(static_cast<size_t>(rows) * H, 0.0f);
    res.state = std::vector<float>(in.state, in.state + static_cast<size_t>(S) * hv * S + static_cast<size_t>(C) * 3);
    float* state = res.state.data();
    float* history = state + static_cast<size_t>(S) * hv * S;
    std::vector<float> qkv(static_cast<size_t>(rows) * C), z(static_cast<size_t>(rows) * VD);
    std::vector<float> pre_conv(static_cast<size_t>(rows) * C, 0.0f);
    std::vector<float> gate(static_cast<size_t>(rows) * hv), beta(static_cast<size_t>(rows) * hv);
    auto softplus_ref = [](float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); };
    auto sig_ref = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    auto dot_ref = [](const float* a, const float* b, int n) {
        double acc = 0.0;
        for (int i = 0; i < n; ++i) acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        return static_cast<float>(acc);
    };
    for (int t = 0; t < rows; ++t) {
        const float* xt = in.x + static_cast<size_t>(t) * H;
        for (int c = 0; c < C; ++c)
            pre_conv[static_cast<size_t>(t) * C + c] = dot_ref(xt, in.qkv_w + static_cast<size_t>(c) * H, H);
        for (int v = 0; v < VD; ++v)
            z[static_cast<size_t>(t) * VD + v] = dot_ref(xt, in.z_w + static_cast<size_t>(v) * H, H);
        for (int h = 0; h < hv; ++h) {
            const float a_logit = dot_ref(xt, in.a_w + static_cast<size_t>(h) * H, H) + in.dt[h];
            const float b_logit = dot_ref(xt, in.b_w + static_cast<size_t>(h) * H, H);
            gate[static_cast<size_t>(t) * hv + h] =
                softplus_ref(a_logit) * (in.direct_scale ? in.ssm_a[h] : std::exp(in.ssm_a[h]));
            beta[static_cast<size_t>(t) * hv + h] = sig_ref(b_logit);
        }
    }
    // upstream gdn_conv_hist_kernel style: history of last 3 raw inputs at end; conv_silu for each token/channel.
    std::vector<float> hist0 = std::vector<float>(history, history + static_cast<size_t>(C) * 3);
    for (int c = 0; c < C; ++c) {
        const float* w = in.conv_w + static_cast<size_t>(c) * 4;
        for (int t = 0; t < rows; ++t) {
            float win[3];
            for (int j = 0; j < 3; ++j) {
                const int src = t + j;
                win[j] = src < 3 ? hist0[static_cast<size_t>(c) * 3 + src]
                                 : pre_conv[static_cast<size_t>(src - 3) * C + c];
            }
            const float xin = pre_conv[static_cast<size_t>(t) * C + c];
            const float sum = win[0] * w[0] + win[1] * w[1] + win[2] * w[2] + xin * w[3];
            qkv[static_cast<size_t>(t) * C + c] = sum / (1.0f + std::exp(-sum));
        }
        float last[3];
        for (int k = 0; k < 3; ++k) {
            const int src = rows + k - 3;
            if (src >= 0) last[k] = pre_conv[static_cast<size_t>(src) * C + c];
            else last[k] = hist0[static_cast<size_t>(c) * 3 + (src + 3)];
        }
        history[static_cast<size_t>(c) * 3 + 0] = last[0];
        history[static_cast<size_t>(c) * 3 + 1] = last[1];
        history[static_cast<size_t>(c) * 3 + 2] = last[2];
    }
    for (int t = 0; t < rows; ++t) {
        float* row = qkv.data() + static_cast<size_t>(t) * C;
        for (int h = 0; h < 2 * hk; ++h) {
            float ss = 0.0f;
            for (int i = 0; i < S; ++i) ss += row[static_cast<size_t>(h) * S + i] * row[static_cast<size_t>(h) * S + i];
            const float inv = 1.0f / std::sqrt(ss + in.eps);
            for (int i = 0; i < S; ++i) row[static_cast<size_t>(h) * S + i] *= inv;
        }
        std::vector<float> y(static_cast<size_t>(VD));
        for (int h = 0; h < hv; ++h) {
            const int kh = h % hk;
            const float decay = std::exp(gate[static_cast<size_t>(t) * hv + h]);
            const float be = beta[static_cast<size_t>(t) * hv + h];
            for (int j = 0; j < S; ++j) {
                const float vj = row[static_cast<size_t>(2 * hk + h) * S + j];
                float kv = 0.0f;
                for (int i = 0; i < S; ++i)
                    kv += state[(static_cast<size_t>(i) * hv + h) * S + j] * row[static_cast<size_t>(hk + kh) * S + i];
                const float delta = (vj - decay * kv) * be;
                float o_j = 0.0f;
                for (int i = 0; i < S; ++i) {
                    const size_t idx = (static_cast<size_t>(i) * hv + h) * S + j;
                    const float ns = decay * state[idx] + row[static_cast<size_t>(hk + kh) * S + i] * delta;
                    state[idx] = ns;
                    o_j += ns * row[static_cast<size_t>(kh) * S + i];
                }
                y[static_cast<size_t>(h) * S + j] = o_j / std::sqrt(static_cast<float>(S));
            }
        }
        for (int h = 0; h < hv; ++h) {
            float ss = 0.0f;
            for (int j = 0; j < S; ++j) ss += y[static_cast<size_t>(h) * S + j] * y[static_cast<size_t>(h) * S + j];
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(S) + in.eps);
            for (int j = 0; j < S; ++j) {
                const float zv = z[static_cast<size_t>(t) * VD + h * S + j];
                const float act = in.silu_gate ? zv * sig_ref(zv) : sig_ref(zv);
                y[static_cast<size_t>(h) * S + j] =
                    y[static_cast<size_t>(h) * S + j] * inv * in.gamma[j] * act;
            }
        }
        for (int o = 0; o < H; ++o)
            res.out[static_cast<size_t>(t) * H + o] = dot_ref(y.data(), in.out_w + static_cast<size_t>(o) * VD, VD);
    }
    return res;
}

void fill_pseudo(std::vector<float>& v, uint32_t seed, float scale) {
    uint32_t x = seed;
    for (float& f : v) {
        x = x * 1664525u + 1013904223u;
        f = (static_cast<float>((x >> 8) & 0xFFFFu) / 32768.0f - 1.0f) * scale;
    }
}

void test_host_gdn_parity() {
    using namespace basalt::models::qwen35::backend_ext;
    const int rows = 3, H = 8, hk = 2, hv = 4, S = 128;
    const int C = (2 * hk + hv) * S, VD = hv * S;
    HostGdnInputs in;
    in.rows = rows; in.n_embd = H; in.h_k = hk; in.h_v = hv; in.S = S; in.eps = 1e-6f;
    in.silu_gate = true; in.direct_scale = true;
    std::vector<float> x(rows * H), qkv_w(C * H), z_w(VD * H), a_w(hv * H), b_w(hv * H), out_w(H * VD);
    std::vector<float> conv_w(C * 4), dt(hv), ssm_a(hv), gamma(S);
    std::vector<float> state0(static_cast<size_t>(S) * hv * S + static_cast<size_t>(C) * 3);
    fill_pseudo(x, 1, 0.5f);
    fill_pseudo(qkv_w, 2, 0.05f);
    fill_pseudo(z_w, 3, 0.05f);
    fill_pseudo(a_w, 4, 0.05f);
    fill_pseudo(b_w, 5, 0.05f);
    fill_pseudo(out_w, 6, 0.05f);
    fill_pseudo(conv_w, 7, 0.2f);
    fill_pseudo(dt, 8, 0.2f);
    fill_pseudo(ssm_a, 9, 0.5f);
    for (int h = 0; h < hv; ++h) ssm_a[h] = -0.2f - 0.1f * h;  // negative decay gate like upstream packs
    fill_pseudo(gamma, 10, 0.1f);
    for (int j = 0; j < S; ++j) gamma[j] += 1.0f;
    fill_pseudo(state0, 11, 0.02f);
    in.x = x.data(); in.qkv_w = qkv_w.data(); in.z_w = z_w.data(); in.a_w = a_w.data();
    in.b_w = b_w.data(); in.out_w = out_w.data(); in.conv_w = conv_w.data();
    in.dt = dt.data(); in.ssm_a = ssm_a.data(); in.gamma = gamma.data();
    std::vector<float> out(rows * H), state = state0;
    in.out = out.data(); in.state = state.data();

    HostGdnInputs ref_in = in;
    std::vector<float> ref_out(rows * H);
    ref_in.state = state0.data();
    ref_in.out = ref_out.data();
    const RefGdnResult ref = upstream_ref_gdn(ref_in);
    const Result r = host_gdn_forward(in);
    check(r.ok(), "host_gdn_forward succeeds on synthetic F32 layer");
    if (!r.ok()) { std::printf("  reason: %s\n", r.message.c_str()); return; }
    float max_out = 0.0f, max_state = 0.0f;
    for (size_t i = 0; i < out.size(); ++i) max_out = std::fmax(max_out, std::fabs(out[i] - ref.out[i]));
    for (size_t i = 0; i < state.size(); ++i) max_state = std::fmax(max_state, std::fabs(state[i] - ref.state[i]));
    check(max_out < 2e-4f, "host gdn output matches independent upstream reference");
    check(max_state < 2e-4f, "host gdn state/history matches independent upstream reference");
    if (max_out >= 2e-4f || max_state >= 2e-4f)
        std::printf("  max_out=%g max_state=%g\n", max_out, max_state);

    // Chunk semantics: one rows=3 call must equal three rows=1 calls on the same initial state.
    std::vector<float> step_out(rows * H), step_state = state0;
    HostGdnInputs st = in;
    st.rows = 1;
    st.state = step_state.data();
    for (int t = 0; t < rows; ++t) {
        st.x = x.data() + static_cast<size_t>(t) * H;
        st.out = step_out.data() + static_cast<size_t>(t) * H;
        const Result sr = host_gdn_forward(st);
        check(sr.ok(), "host_gdn_forward one-row step succeeds");
    }
    float max_step_out = 0.0f, max_step_state = 0.0f;
    for (size_t i = 0; i < out.size(); ++i) max_step_out = std::fmax(max_step_out, std::fabs(step_out[i] - out[i]));
    for (size_t i = 0; i < state.size(); ++i) max_step_state = std::fmax(max_step_state, std::fabs(step_state[i] - state[i]));
    check(max_step_out < 1e-5f && max_step_state < 1e-5f,
          "host gdn chunk and row-by-row step give the same output/state/history");

    // Sigmoid closing gate + exp(ssm_a) scale convention (non-qwen35 mode) still matches the reference.
    HostGdnInputs alt = in;
    alt.silu_gate = false;
    alt.direct_scale = false;
    std::vector<float> alt_ssm(hv);
    for (int h = 0; h < hv; ++h) alt_ssm[h] = -0.5f - 0.25f * h;  // exp still decays
    alt.ssm_a = alt_ssm.data();
    std::vector<float> alt_out(rows * H), alt_state = state0;
    alt.out = alt_out.data(); alt.state = alt_state.data();
    check(host_gdn_forward(alt).ok(), "host_gdn_forward sigmoid/exp mode succeeds");
    {
        HostGdnInputs saved = in;
        saved.silu_gate = false; saved.direct_scale = false;
        saved.ssm_a = alt_ssm.data();
        std::vector<float> saved_out(rows * H);
        saved.state = state0.data();
        saved.out = saved_out.data();
        const RefGdnResult ref2 = upstream_ref_gdn(saved);
        float mo = 0.0f, ms = 0.0f;
        for (size_t i = 0; i < alt_out.size(); ++i) mo = std::fmax(mo, std::fabs(alt_out[i] - ref2.out[i]));
        for (size_t i = 0; i < alt_state.size(); ++i) ms = std::fmax(ms, std::fabs(alt_state[i] - ref2.state[i]));
        check(mo < 2e-4f && ms < 2e-4f, "host gdn sigmoid/exp mode matches reference");
    }
    // Invalid input refusal.
    HostGdnInputs bad = in;
    bad.qkv_w = nullptr;
    check(!host_gdn_forward(bad).ok(), "host_gdn_forward refuses null weights");
}



}  // namespace

int run_qwen35_host_parity_tests() {
    test_host_gdn_parity();
    return fails;
}
