// tests/backend/gpu_parity_common.hpp - shared helpers and host references for the old-GPU CUDA parity test.
// Included by gpu_parity_test.cu (device/codec/ffn/router) and gpu_parity_stages.cpp (moe/attention/mamba).
#pragma once

#include "basalt/backend/backend.hpp"
#include "basalt/backend/cuda/probe.hpp"
#include "basalt/backend/device.hpp"
#include "basalt/backend/plan.hpp"
#include "basalt/backend/stages/attention.hpp"
#include "basalt/backend/stages/ffn.hpp"
#include "basalt/backend/stages/head.hpp"
#include "basalt/backend/stages/mixer.hpp"
#include "basalt/backend/stages/moe.hpp"
#include "basalt/backend/stages/quant.hpp"

#include "backend/common/codec/codec.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using namespace basalt::backend;

namespace gp {

inline int g_fail = 0;
inline int g_checks = 0;

inline bool expect(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("FAIL: %s\n", what.c_str());
    }
    return ok;
}

inline bool cu(cudaError_t e, const char* what) {
    ++g_checks;
    if (e != cudaSuccess) {
        ++g_fail;
        std::printf("FAIL: CUDA %s: %s (code %d)\n", what, cudaGetErrorString(e), static_cast<int>(e));
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

struct DevBuf {
    void* p = nullptr;
    size_t bytes = 0;
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() {
        if (p != nullptr) (void)cudaFree(p);
    }
    bool alloc(size_t n) {
        if (p != nullptr) {
            (void)cudaFree(p);
            p = nullptr;
        }
        bytes = n == 0 ? 256 : ((n + 255u) & ~size_t(255u));
        return cu(cudaMalloc(&p, bytes), "cudaMalloc");
    }
    bool upload(const void* src, size_t n, const char* what = "H2D copy") {
        if (p == nullptr && !alloc(n)) return false;
        return cu(cudaMemcpy(p, src, n, cudaMemcpyHostToDevice), what);
    }
    bool download(void* dst, size_t n, const char* what = "D2H copy") const {
        return cu(cudaMemcpy(dst, p, n, cudaMemcpyDeviceToHost), what);
    }
};

template <class T>
inline bool upload_vec(DevBuf& b, const std::vector<T>& v, const char* what = "H2D") {
    return b.upload(v.data(), v.size() * sizeof(T), what);
}

template <class T>
inline bool download_vec(const DevBuf& b, std::vector<T>& v, const char* what = "D2H") {
    return b.download(v.data(), v.size() * sizeof(T), what);
}

inline Scratch as_scratch(DevBuf& b) { return Scratch{b.p, b.bytes}; }
inline Stream as_stream(cudaStream_t s) { return Stream::from_native(static_cast<void*>(s)); }

using Vf = std::vector<float>;

inline Vf pattern(size_t n, int seed, float step = 0.125f) {
    Vf v(n);
    for (size_t i = 0; i < n; ++i) {
        int k = static_cast<int>((i * 7u + static_cast<size_t>(seed) * 13u + (i / 11u) * 3u) % 19u) - 9;
        v[i] = static_cast<float>(k) * step;
    }
    return v;
}

inline double silu_d(double x) { return x / (1.0 + std::exp(-x)); }

inline Vf matmul_ptr_ref(const float* W, int out_dim, int in_dim, const float* X, int rows) {
    Vf Y(static_cast<size_t>(rows) * out_dim, 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int o = 0; o < out_dim; ++o) {
            double acc = 0.0;
            for (int j = 0; j < in_dim; ++j)
                acc += static_cast<double>(W[static_cast<size_t>(o) * in_dim + j]) *
                       static_cast<double>(X[static_cast<size_t>(r) * in_dim + j]);
            Y[static_cast<size_t>(r) * out_dim + o] = static_cast<float>(acc);
        }
    }
    return Y;
}

inline Vf matmul_ref(const Vf& W, int out_dim, int in_dim, const Vf& X, int rows) {
    return matmul_ptr_ref(W.data(), out_dim, in_dim, X.data(), rows);
}

inline Vf rmsnorm_ref(const Vf& X, int rows, int cols, const float* w, float eps) {
    Vf Y(X.size());
    for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (int j = 0; j < cols; ++j) {
            const double v = X[static_cast<size_t>(r) * cols + j];
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / cols + eps);
        for (int j = 0; j < cols; ++j) {
            double v = X[static_cast<size_t>(r) * cols + j] * inv;
            if (w != nullptr) v *= w[j];
            Y[static_cast<size_t>(r) * cols + j] = static_cast<float>(v);
        }
    }
    return Y;
}

inline bool compare_f32(const char* label, const Vf& got, const Vf& ref, double tol) {
    bool size_ok = got.size() == ref.size();
    double max_abs = 0.0;
    int worst = -1;
    if (size_ok) {
        for (size_t i = 0; i < got.size(); ++i) {
            const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
            const double dd = std::isfinite(d) ? d : std::numeric_limits<double>::infinity();
            if (dd > max_abs || !std::isfinite(dd)) {
                max_abs = dd;
                worst = static_cast<int>(i);
            }
        }
    } else {
        max_abs = std::numeric_limits<double>::infinity();
    }
    const bool ok = size_ok && max_abs <= tol;
    std::printf("[%s] max_abs=%.6g tol=%.3g %s\n", label, max_abs, tol, ok ? "PASS" : "FAIL");
    if (!ok) {
        ++g_fail;
        if (worst >= 0)
            std::printf("  worst idx=%d got=%.8g ref=%.8g (n=%zu/%zu)\n", worst, got[worst], ref[worst],
                        got.size(), ref.size());
        else
            std::printf("  size mismatch got=%zu ref=%zu\n", got.size(), ref.size());
    }
    ++g_checks;
    return ok;
}

inline bool compare_i32(const char* label, const std::vector<int32_t>& got, const std::vector<int32_t>& ref) {
    int mismatches = 0;
    size_t n = got.size() < ref.size() ? got.size() : ref.size();
    for (size_t i = 0; i < n; ++i)
        if (got[i] != ref[i]) ++mismatches;
    mismatches += static_cast<int>(got.size() > ref.size() ? got.size() - ref.size() : ref.size() - got.size());
    const bool ok = mismatches == 0;
    std::printf("[%s] ids_mismatches=%d %s\n", label, mismatches, ok ? "PASS" : "FAIL");
    if (!ok) {
        ++g_fail;
        for (size_t i = 0; i < n && i < 16; ++i)
            if (got[i] != ref[i]) std::printf("  idx=%zu got=%d ref=%d\n", i, got[i], ref[i]);
    }
    ++g_checks;
    return ok;
}

inline bool resolve_plan(Device& dev, const WeightView& view, TensorRole role, WeightPlan& out, const char* label,
                  bool expect_native = true) {
    FormRequest req;
    req.source = view;
    req.role = role;
    FormChoice choice;
    Result r = resolve_weight(dev, req, choice);
    if (!r.ok() || (expect_native && choice.action != FormAction::Native)) {
        ++g_fail;
        std::printf("FAIL: resolve_weight %s: %s action=%s\n", label, r.message.c_str(),
                    form_action_name(choice.action));
        ++g_checks;
        return false;
    }
    out = choice.plan;
    ++g_checks;
    return true;
}

inline bool resolve_f32(Device& dev, const Vf& host, int rows, int cols, WeightPlan& out, const char* label,
                 TensorRole role = TensorRole::Dense) {
    WeightView v;
    v.data = host.data();
    v.fmt = QuantFormat::F32;
    v.rows = rows;
    v.cols = cols;
    v.row_bytes = static_cast<int64_t>(cols) * 4;
    return resolve_plan(dev, v, role, out, label);
}

inline bool resolve_bf16(Device& dev, const std::vector<uint16_t>& bits, int rows, int cols, WeightPlan& out,
                  const char* label) {
    WeightView v;
    v.data = bits.data();
    v.fmt = QuantFormat::BF16;
    v.rows = rows;
    v.cols = cols;
    v.row_bytes = static_cast<int64_t>(cols) * 2;
    return resolve_plan(dev, v, TensorRole::Dense, out, label);
}

inline bool resolve_q8(Device& dev, const std::vector<uint8_t>& bytes, int rows, int cols, WeightPlan& out,
                const char* label) {
    WeightView v;
    v.data = bytes.data();
    v.fmt = QuantFormat::Q8_0;
    v.rows = rows;
    v.cols = cols;
    v.row_bytes = static_cast<int64_t>(cols / 32) * 34;
    return resolve_plan(dev, v, TensorRole::Dense, out, label);
}

inline void release_plan(Device& dev, WeightPlan& p) {
    if (p.backend_tag != 0 || p.data != nullptr || p.repacked != nullptr) release_weight(dev, p);
}

inline bool prepare_plan(Device& dev, StagePlan& sp, bool captured, const char* label) {
    CapturePolicy policy;
    policy.mode = captured ? RunMode::Captured : RunMode::Eager;
    policy.strict = true;
    Result r = prepare_stage_plan(dev, sp, policy, Stream{});
    if (!r.ok()) {
        ++g_fail;
        ++g_checks;
        std::printf("FAIL: prepare_stage_plan %s: %s\n", label, r.message.c_str());
        return false;
    }
    ++g_checks;
    return true;
}

template <class Fn>
inline bool run_captured(cudaStream_t stream, Fn&& fn, const char* label) {
    cudaStreamSynchronize(stream);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    const cudaError_t beg = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    if (!cu(beg, label)) return false;
    Result r = fn(as_stream(stream));
    if (!r.ok()) {
        (void)cudaStreamEndCapture(stream, &graph);
        if (graph != nullptr) (void)cudaGraphDestroy(graph);
        ++g_fail;
        ++g_checks;
        std::printf("FAIL: captured op %s returned %s: %s\n", label, status_name(r.status), r.message.c_str());
        return false;
    }
    cudaError_t e = cudaStreamEndCapture(stream, &graph);
    if (!cu(e, label)) {
        if (graph != nullptr) (void)cudaGraphDestroy(graph);
        return false;
    }
    e = cudaGraphInstantiateWithFlags(&exec, graph, 0);
    if (!cu(e, label)) {
        (void)cudaGraphDestroy(graph);
        return false;
    }
    e = cudaGraphLaunch(exec, stream);
    if (!cu(e, label)) {
        (void)cudaGraphExecDestroy(exec);
        (void)cudaGraphDestroy(graph);
        return false;
    }
    e = cudaStreamSynchronize(stream);
    (void)cu(e, label);
    (void)cudaGraphExecDestroy(exec);
    (void)cudaGraphDestroy(graph);
    return e == cudaSuccess;
}

// Q8_0 matrix helper: fp16 scale 1/16, int8 codes -4..4; returned host values are the decoded weights.
inline std::vector<uint8_t> make_q8_matrix(int rows, int cols, int seed, Vf& decoded, float scale = 0.0625f) {
    const int blocks = cols / 32;
    std::vector<uint8_t> bytes(static_cast<size_t>(rows) * blocks * 34);
    decoded.assign(static_cast<size_t>(rows) * cols, 0.0f);
    const uint16_t d_bits = codec::f32_to_fp16(scale);
    const float d_dec = codec::fp16_to_f32(d_bits);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            uint8_t* blk = bytes.data() + (static_cast<size_t>(r) * blocks + b) * 34;
            blk[0] = static_cast<uint8_t>(d_bits & 0xFF);
            blk[1] = static_cast<uint8_t>(d_bits >> 8);
            for (int i = 0; i < 32; ++i) {
                const int c = b * 32 + i;
                const int q = static_cast<int>((r * 5 + c * 3 + seed * 7 + (c / 17) * 2) % 9) - 4;
                blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
                decoded[static_cast<size_t>(r) * cols + c] = static_cast<float>(q) * d_dec;
            }
        }
    }
    return bytes;
}

inline Vf q8_act_quant_ref(const Vf& X, int rows, int cols) {
    Vf out = X;
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < cols / 32; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i)
                amax = std::fmax(amax, std::fabs(X[static_cast<size_t>(r) * cols + b * 32 + i]));
            const float sc = amax > 0.0f ? amax / 127.0f : 0.0f;
            const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
            for (int i = 0; i < 32; ++i) {
                const size_t idx = static_cast<size_t>(r) * cols + b * 32 + i;
                float q = std::round(X[idx] * inv);
                if (q > 127.0f) q = 127.0f;
                if (q < -127.0f) q = -127.0f;
                out[idx] = q * sc;
            }
        }
    }
    return out;
}


inline double softplus_host(double x) { return x > 20.0 ? x : std::log1p(std::exp(x)); }
inline double sigmoid_host(double x) { return 1.0 / (1.0 + std::exp(-x)); }
inline double gelu_host(double x) { return 0.5 * x * (1.0 + std::erf(x * 0.70710678118654752440)); }

inline double act_gated_host(ActivationKind act, double g, double u, float clamp, float gate_sc, float up_sc) {
    if (gate_sc > 0.0f) g = gate_sc * std::tanh(g / gate_sc);
    if (up_sc > 0.0f) u = up_sc * std::tanh(u / up_sc);
    if (clamp > 0.0f) {
        if (g > clamp) g = clamp;
        if (u > clamp) u = clamp;
        if (u < -clamp) u = -clamp;
    }
    switch (act) {
        case ActivationKind::SwiGLU:
        case ActivationKind::SiLU: return silu_d(g) * u;
        case ActivationKind::GELU: return gelu_host(g) * u;
        case ActivationKind::GELUApprox: {
            const double c = 0.7978845608028654;
            const double gg = 0.5 * g * (1.0 + std::tanh(c * (g + 0.044715 * g * g * g)));
            return gg * u;
        }
        case ActivationKind::ReLU2: {
            const double r = g > 0.0 ? g : 0.0;
            return r * r * u;
        }
        case ActivationKind::Identity: return g * u;
    }
    return silu_d(g) * u;
}

inline double act_ungated_host(ActivationKind act, double u, float clamp) {
    if (clamp > 0.0f) {
        if (u > clamp) u = clamp;
        if (u < -clamp) u = -clamp;
    }
    switch (act) {
        case ActivationKind::ReLU2: return u > 0.0 ? u * u : 0.0;
        case ActivationKind::GELU: return gelu_host(u);
        case ActivationKind::GELUApprox: {
            const double c = 0.7978845608028654;
            return 0.5 * u * (1.0 + std::tanh(c * (u + 0.044715 * u * u * u)));
        }
        case ActivationKind::SiLU: return silu_d(u);
        case ActivationKind::Identity: return u;
        default: return 0.0;
    }
}

struct MoeRefInputs {
    int n_embd = 0, n_ff = 0, n_expert = 0, top_k = 0, rows = 0;
    Vf routerW, x;
    bool has_shared = true;
    bool shared_gated = true;
    Vf shared_gate, shared_up, shared_down;
    bool gated = true;
    bool expert_split = false;  // gated split gate+up instead of fused gate_up
    Vf expert_gate_up;          // [n_expert][2*n_ff][n_embd] when gated && !split
    Vf expert_gate;             // [n_expert][n_ff][n_embd] when gated && split
    Vf expert_up;               // [n_expert][n_ff][n_embd] when ungated or split
    Vf expert_down;             // [n_expert][n_embd][n_ff]
    ActivationKind act = ActivationKind::SwiGLU;
    float clamp = 0.0f;
    float gate_softcap = 0.0f;
    float up_softcap = 0.0f;
    float shared_clamp = 0.0f;
    RouterScore router_score = RouterScore::Softmax;
    float router_softcap = 0.0f;
    bool router_normalize = true;
    float router_routed_scale = 1.0f;
    bool has_router_bias = false;
    Vf router_bias;
};

inline void moe_host_ref(const MoeRefInputs& in, Vf& out, std::vector<int32_t>& ids, Vf& weights) {
    const Vf logits = matmul_ref(in.routerW, in.n_expert, in.n_embd, in.x, in.rows);
    ids.assign(static_cast<size_t>(in.rows) * in.top_k, -1);
    weights.assign(static_cast<size_t>(in.rows) * in.top_k, 0.0f);
    out.assign(static_cast<size_t>(in.rows) * in.n_embd, 0.0f);
    for (int r = 0; r < in.rows; ++r) {
        std::vector<double> score(in.n_expert);
        for (int e = 0; e < in.n_expert; ++e) {
            double v = logits[static_cast<size_t>(r) * in.n_expert + e];
            if (in.has_router_bias) v += in.router_bias[e];
            if (in.router_softcap > 0.0f) v = in.router_softcap * std::tanh(v / in.router_softcap);
            if (in.router_score == RouterScore::Softmax) {
                score[e] = v;
            } else if (in.router_score == RouterScore::Sigmoid) {
                score[e] = sigmoid_host(v);
            } else {
                score[e] = std::sqrt(softplus_host(v));
            }
        }
        if (in.router_score == RouterScore::Softmax) {
            double mx = score[0];
            for (int e = 1; e < in.n_expert; ++e) mx = std::fmax(mx, score[e]);
            double sum = 0.0;
            for (int e = 0; e < in.n_expert; ++e) {
                score[e] = std::exp(score[e] - mx);
                sum += score[e];
            }
            for (int e = 0; e < in.n_expert; ++e) score[e] /= sum;
        }
        std::vector<int> used;
        double wsum = 0.0;
        for (int k = 0; k < in.top_k; ++k) {
            int best = -1;
            for (int e = 0; e < in.n_expert; ++e) {
                if (std::find(used.begin(), used.end(), e) != used.end()) continue;
                if (best < 0 || score[e] > score[best]) best = e;
            }
            used.push_back(best);
            ids[static_cast<size_t>(r) * in.top_k + k] = best;
            weights[static_cast<size_t>(r) * in.top_k + k] = static_cast<float>(score[best] * in.router_routed_scale);
            wsum += score[best];
        }
        if (in.router_normalize && wsum > 0.0)
            for (int k = 0; k < in.top_k; ++k)
                weights[static_cast<size_t>(r) * in.top_k + k] = static_cast<float>(
                    score[used[static_cast<size_t>(k)]] / wsum * in.router_routed_scale);
        const float* xr = in.x.data() + static_cast<size_t>(r) * in.n_embd;
        auto run_ffn = [&](const float* gate, const float* up, const float* down, bool gated, ActivationKind act,
                           float clamp, float gate_sc, float up_sc) {
            Vf h(in.n_ff, 0.0f);
            for (int f = 0; f < in.n_ff; ++f) {
                double u = 0.0;
                for (int j = 0; j < in.n_embd; ++j)
                    u += static_cast<double>(up[static_cast<size_t>(f) * in.n_embd + j]) * xr[j];
                if (gated) {
                    double g = 0.0;
                    for (int j = 0; j < in.n_embd; ++j)
                        g += static_cast<double>(gate[static_cast<size_t>(f) * in.n_embd + j]) * xr[j];
                    h[f] = static_cast<float>(act_gated_host(act, g, u, clamp, gate_sc, up_sc));
                } else {
                    if (up_sc > 0.0f) u = up_sc * std::tanh(u / up_sc);
                    h[f] = static_cast<float>(act_ungated_host(act, u, clamp));
                }
            }
            Vf y(in.n_embd, 0.0f);
            for (int o = 0; o < in.n_embd; ++o) {
                double acc = 0.0;
                for (int f = 0; f < in.n_ff; ++f)
                    acc += static_cast<double>(down[static_cast<size_t>(o) * in.n_ff + f]) * h[f];
                y[o] = static_cast<float>(acc);
            }
            return y;
        };
        if (in.has_shared) {
            Vf sh = run_ffn(in.shared_gate.data(), in.shared_up.data(), in.shared_down.data(), in.shared_gated,
                            in.act, in.shared_clamp, 0.0f, 0.0f);
            for (int o = 0; o < in.n_embd; ++o) out[static_cast<size_t>(r) * in.n_embd + o] += sh[o];
        }
        for (int k = 0; k < in.top_k; ++k) {
            const int e = ids[static_cast<size_t>(r) * in.top_k + k];
            const float w = weights[static_cast<size_t>(r) * in.top_k + k];
            const float* up;
            const float* gate = nullptr;
            if (in.gated) {
                if (in.expert_split) {
                    const size_t stride = static_cast<size_t>(in.n_ff) * in.n_embd;
                    gate = in.expert_gate.data() + static_cast<size_t>(e) * stride;
                    up = in.expert_up.data() + static_cast<size_t>(e) * stride;
                } else {
                    const size_t stride = static_cast<size_t>(2 * in.n_ff) * in.n_embd;
                    const float* blob = in.expert_gate_up.data() + static_cast<size_t>(e) * stride;
                    gate = blob;
                    up = blob + static_cast<size_t>(in.n_ff) * in.n_embd;
                }
            } else {
                const size_t stride = static_cast<size_t>(in.n_ff) * in.n_embd;
                up = in.expert_up.data() + static_cast<size_t>(e) * stride;
            }
            const float* down = in.expert_down.data() + static_cast<size_t>(e) * in.n_embd * in.n_ff;
            Vf rv = run_ffn(gate, up, down, in.gated, in.act, in.clamp, in.gate_softcap, in.up_softcap);
            for (int o = 0; o < in.n_embd; ++o)
                out[static_cast<size_t>(r) * in.n_embd + o] += w * rv[o];
        }
    }
}


}  // namespace gp
