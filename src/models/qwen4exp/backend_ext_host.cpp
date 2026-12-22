// src/models/qwen4exp/backend_ext_host.cpp - host scalar reference for the Qwen4 old-GPU extension ops.
//
// Mirrors backend_ext_kernels.cu's arithmetic (and its validation/refusals) on host buffers.  Kept independent of
// CUDA and of the Blackwell Qwen4 kernels; the formula documentation lives in include/basalt/models/qwen4exp/
// backend_ext.hpp.  Tests compare these functions against independent explicit references.
#include "basalt/models/qwen4exp/backend_ext_host.hpp"

#include "models/qwen4exp/backend_ext_matrix.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::backend_ext::host {
namespace {

using backend::Result;
using detail::MatView;

Result fail(std::string msg) { return backend::error(std::move(msg)); }
Result refused(std::string msg) { return backend::refused(std::move(msg)); }

bool valid_eps(float eps) { return std::isfinite(eps) && eps >= 0.0f; }

bool view_of(const Matrix& m, MatView& out, std::string& why, const char* what) {
    return detail::make_mat_view(m.data, m.fmt, m.rows, m.cols, m.row_bytes, out, why, what);
}

bool view_ok(const Matrix& m, MatView& out, const char* what, Result& err) {
    std::string why;
    if (view_of(m, out, why, what)) return true;
    err = refused(why);
    return false;
}

float dot_row(const MatView& m, int64_t r, const float* x) {
    return math::dot_row(detail::row_ptr(m, r), m.fmt, m.cols, x);
}

/// Element at flat index `idx` of a row-major [rows][cols] matrix (row = idx / cols, col = idx % cols), decoding
/// each element from its row.  Used for 1-D-like tensors stored as [hc][n_embd], [1][n_embd] or [n_embd][1].
float flat_elem(const MatView& m, int64_t idx) {
    const int64_t r = idx / m.cols;
    const int64_t c = idx - r * m.cols;
    return math::load_elem(detail::row_ptr(m, r), m.fmt, c);
}

bool dot_flat(const MatView& m, const float* x, int64_t count, float& out) {
    if (m.rows * m.cols != count) return false;
    float acc = 0.0f;
    for (int64_t i = 0; i < count; ++i) acc = fmaf(flat_elem(m, i), x[i], acc);
    out = acc;
    return true;
}

}  // namespace

Result linear(const Matrix& weight, const float* x, float* out, int rows) {
    MatView w;
    Result err;
    if (!view_ok(weight, w, "linear", err)) return err;
    if (rows < 0) return fail("qwen4exp host linear: negative rows");
    if (rows == 0) return {};
    if (x == nullptr || out == nullptr) return fail("qwen4exp host linear: null x/out");
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<int64_t>(r) * w.cols;
        float* yr = out + static_cast<int64_t>(r) * w.rows;
        for (int64_t o = 0; o < w.rows; ++o) yr[o] = dot_row(w, o, xr);
    }
    return {};
}

Result rms_norm(const float* x, const float* gamma, float* out, int rows, int cols, float eps) {
    if (rows < 0) return fail("qwen4exp host rms_norm: negative rows");
    if (cols <= 0) return fail("qwen4exp host rms_norm: cols must be positive");
    if (!valid_eps(eps)) return fail("qwen4exp host rms_norm: eps must be finite and non-negative");
    if (rows == 0) return {};
    if (x == nullptr || gamma == nullptr || out == nullptr)
        return fail("qwen4exp host rms_norm: null x/gamma/out");
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<int64_t>(r) * cols;
        float* yr = out + static_cast<int64_t>(r) * cols;
        float sum = 0.0f;
        for (int c = 0; c < cols; ++c) sum += xr[c] * xr[c];
        const float inv = math::rsqrt_f32(sum / static_cast<float>(cols) + eps);
        for (int c = 0; c < cols; ++c) yr[c] = (inv * xr[c]) * gamma[c];
    }
    return {};
}

Result add_rows(const float* src, float* acc, int64_t count) {
    if (count < 0) return fail("qwen4exp host add_rows: negative count");
    if (count == 0) return {};
    if (src == nullptr || acc == nullptr) return fail("qwen4exp host add_rows: null src/acc");
    for (int64_t i = 0; i < count; ++i) acc[i] += src[i];
    return {};
}

Result rope(float* x, const int32_t* pos, const float* cos_tab, const float* sin_tab, int rows, int head_dim,
            int n_rot, int max_pos) {
    if (rows < 0) return fail("qwen4exp host rope: negative rows");
    if (head_dim <= 0 || n_rot <= 0 || (n_rot & 1) != 0 || n_rot > head_dim)
        return fail("qwen4exp host rope: head_dim/n_rot invalid (n_rot must be even and <= head_dim)");
    if (rows == 0) return {};
    if (x == nullptr || pos == nullptr || cos_tab == nullptr || sin_tab == nullptr)
        return fail("qwen4exp host rope: null x/pos/cos/sin");
    const int half = n_rot / 2;
    for (int r = 0; r < rows; ++r) {
        const int32_t p = pos[r];
        if (p < 0 || (max_pos > 0 && p >= max_pos)) return fail("qwen4exp host rope: row position out of range");
        float* row = x + static_cast<int64_t>(r) * head_dim;
        const float* ctab = cos_tab + static_cast<int64_t>(p) * half;
        const float* stab = sin_tab + static_cast<int64_t>(p) * half;
        for (int i = 0; i < half; ++i) {
            const float a = row[i];
            const float b = row[i + half];
            const float c = ctab[i];
            const float s = stab[i];
            row[i] = a * c - b * s;
            row[i + half] = a * s + b * c;
        }
    }
    return {};
}

Result hc_read(const HcWeights& w, const HcReadArgs& a) {
    if (w.hc <= 0 || w.n_embd <= 0 || w.hc_lr <= 0) return fail("qwen4exp host hc_read: invalid hc/n_embd/hc_lr");
    if (!valid_eps(w.eps)) return fail("qwen4exp host hc_read: eps must be finite and non-negative");
    const int64_t hc = w.hc, N = w.n_embd, LR = w.hc_lr, D = hc * N;
    MatView norm, down, up, inject;
    std::string why;
    if (!view_of(w.norm, norm, why, "hc norm")) return refused(why);
    if (!view_of(w.down, down, why, "hc down")) return refused(why);
    if (!view_of(w.up, up, why, "hc up")) return refused(why);
    const bool has_inject = w.inject.data != nullptr || w.inject.fmt != backend::QuantFormat::Unknown ||
                            w.inject.rows != 0 || w.inject.cols != 0;
    if (has_inject && !view_of(w.inject, inject, why, "hc inject")) return refused(why);
    if (norm.rows * norm.cols != D) return fail("qwen4exp host hc_read: norm must hold hc*n_embd elements");
    if (down.rows != LR || down.cols != D) return fail("qwen4exp host hc_read: down shape must be [hc_lr][hc*n_embd]");
    if (up.rows != D || up.cols != LR) return fail("qwen4exp host hc_read: up shape must be [hc*n_embd][hc_lr]");
    if (has_inject) {
        if (inject.rows != hc || inject.cols != D)
            return fail("qwen4exp host hc_read: inject shape must be [hc][hc*n_embd]");
        if (a.inject_out == nullptr) {
            // allowed: inject present but caller does not want the logits
        }
    } else if (a.inject_out != nullptr) {
        return fail("qwen4exp host hc_read: inject_out requested but plan has no inject weights");
    }
    if (a.rows < 0) return fail("qwen4exp host hc_read: negative rows");
    if (a.rows == 0) return {};
    if (a.R == nullptr || a.mixed == nullptr || a.lo == nullptr || a.rs == nullptr)
        return fail("qwen4exp host hc_read: null R/mixed/lo/rs");
    if (a.apply && (a.bo_prev == nullptr || a.inj_prev == nullptr))
        return fail("qwen4exp host hc_read: apply needs bo_prev and inj_prev");
    std::vector<float> xn(static_cast<size_t>(D));
    std::vector<float> norm_flat(static_cast<size_t>(D));
    for (int64_t i = 0; i < D; ++i) norm_flat[static_cast<size_t>(i)] = flat_elem(norm, i);
    for (int64_t t = 0; t < a.rows; ++t) {
        float* rt = a.R + t * D;
        const float* bot = a.bo_prev != nullptr ? a.bo_prev + t * N : nullptr;
        const float* injt = a.inj_prev != nullptr ? a.inj_prev + t * hc : nullptr;
        for (int64_t c = 0; c < hc; ++c) {
            const float gw = a.apply ? 2.0f * math::sigmoid(injt[c] / static_cast<float>(hc)) : 0.0f;
            float sum_sq = 0.0f;
            for (int64_t d = 0; d < N; ++d) {
                const int64_t i = c * N + d;
                const float rv = a.apply ? fmaf(bot[d], gw, rt[i]) : rt[i];
                rt[i] = rv;
                sum_sq += rv * rv;
            }
            const float rs = math::rsqrt_f32(sum_sq / static_cast<float>(N) + w.eps);
            a.rs[t * hc + c] = rs;
            for (int64_t d = 0; d < N; ++d) {
                const int64_t i = c * N + d;
                xn[static_cast<size_t>(i)] = rt[i] * norm_flat[static_cast<size_t>(i)] * rs;
            }
        }
        if (a.inject_out != nullptr) {
            for (int64_t c = 0; c < hc; ++c)
                a.inject_out[t * hc + c] = dot_row(inject, c, xn.data());
        }
        float* lot = a.lo + t * LR;
        for (int64_t k = 0; k < LR; ++k) {
            const float acc = dot_row(down, k, xn.data());
            const float x = acc / static_cast<float>(hc);
            lot[k] = math::silu(x);
        }
        float* mixedt = a.mixed + t * N;
        for (int64_t d = 0; d < N; ++d) {
            float s = 0.0f;
            for (int64_t c = 0; c < hc; ++c) {
                const float x = xn[static_cast<size_t>(c * N + d)];
                const float up_val = dot_row(up, c * N + d, lot);
                s += x * math::sigmoid(up_val);
            }
            mixedt[d] = s / static_cast<float>(hc);
        }
    }
    return {};
}

Result hc_write(const HcWriteArgs& a) {
    if (a.rows < 0) return fail("qwen4exp host hc_write: negative rows");
    if (a.hc <= 0 || a.n_embd <= 0) return fail("qwen4exp host hc_write: invalid hc/n_embd");
    if (a.rows == 0) return {};
    if (a.R == nullptr || a.bo == nullptr || a.inj == nullptr)
        return fail("qwen4exp host hc_write: null R/bo/inj");
    const int64_t hc = a.hc, N = a.n_embd, D = hc * N;
    for (int64_t t = 0; t < a.rows; ++t) {
        for (int64_t c = 0; c < hc; ++c) {
            const float gw = 2.0f * math::sigmoid(a.inj[t * hc + c] / static_cast<float>(hc));
            for (int64_t d = 0; d < N; ++d) {
                const int64_t i = c * N + d;
                a.R[t * D + i] += a.bo[t * N + d] * gw;
            }
        }
    }
    return {};
}

Result gdn(const GdnWeights& w, const GdnArgs& a) {
    if (w.n_embd <= 0 || w.conv_channels <= 0 || w.k_heads <= 0 || w.v_heads <= 0 || w.state_size <= 0 ||
        w.conv_kernel < 2)
        return fail("qwen4exp host gdn: invalid geometry");
    if (w.v_heads % w.k_heads != 0) return fail("qwen4exp host gdn: v_heads must be a multiple of k_heads");
    if (w.k_heads * w.state_size > std::numeric_limits<int>::max() / 2) return fail("qwen4exp host gdn: overflow");
    const int64_t S = w.state_size, HK = w.k_heads, HV = w.v_heads;
    const int64_t V = HV * S, C = w.conv_channels, K = w.conv_kernel, H = K - 1;
    if (C != (2 * HK + HV) * S) return fail("qwen4exp host gdn: conv_channels != (2*k_heads + v_heads)*state_size");
    if (!valid_eps(w.eps)) return fail("qwen4exp host gdn: eps must be finite and non-negative");
    MatView qkv, gate, out, alpha, beta, conv;
    std::string why;
    if (!view_of(w.qkv, qkv, why, "gdn qkv")) return refused(why);
    if (!view_of(w.gate, gate, why, "gdn gate")) return refused(why);
    if (!view_of(w.out, out, why, "gdn out")) return refused(why);
    if (!view_of(w.alpha, alpha, why, "gdn alpha")) return refused(why);
    if (!view_of(w.beta, beta, why, "gdn beta")) return refused(why);
    if (!view_of(w.conv, conv, why, "gdn conv")) return refused(why);
    if (qkv.rows != C || qkv.cols != w.n_embd) return fail("qwen4exp host gdn: qkv shape must be [conv_channels][n_embd]");
    if (gate.rows != V || gate.cols != w.n_embd) return fail("qwen4exp host gdn: gate shape must be [v_heads*S][n_embd]");
    if (out.rows != w.n_embd || out.cols != V) return fail("qwen4exp host gdn: out shape must be [n_embd][v_heads*S]");
    if (alpha.rows != HV || alpha.cols != w.n_embd || beta.rows != HV || beta.cols != w.n_embd)
        return fail("qwen4exp host gdn: alpha/beta shape must be [v_heads][n_embd]");
    if (conv.rows != C || conv.cols != K) return fail("qwen4exp host gdn: conv shape must be [conv_channels][conv_kernel]");
    if (w.norm_w == nullptr || w.dt_bias == nullptr || w.ssm_a == nullptr)
        return fail("qwen4exp host gdn: null norm_w/dt_bias/ssm_a");
    if (a.rows < 0) return fail("qwen4exp host gdn: negative rows");
    if (a.rows == 0) return {};
    if (a.x == nullptr || a.out == nullptr || a.state == nullptr)
        return fail("qwen4exp host gdn: null x/out/state");

    std::vector<float> conv_w(static_cast<size_t>(C * K));
    for (int64_t c = 0; c < C; ++c)
        for (int64_t k = 0; k < K; ++k) conv_w[static_cast<size_t>(c * K + k)] = math::load_elem(detail::row_ptr(conv, c), conv.fmt, k);
    std::vector<float> qkv_v(static_cast<size_t>(C)), z(static_cast<size_t>(V)), h(static_cast<size_t>(C));
    std::vector<float> alpha_v(static_cast<size_t>(HV)), beta_v(static_cast<size_t>(HV));
    std::vector<float> gate_v(static_cast<size_t>(HV)), beta_act(static_cast<size_t>(HV));
    std::vector<float> o(static_cast<size_t>(V)), y(static_cast<size_t>(V));
    float* state = a.state;
    float* hist = state + static_cast<int64_t>(S) * HV * S;

    for (int64_t t = 0; t < a.rows; ++t) {
        const float* xt = a.x + t * w.n_embd;
        for (int64_t c = 0; c < C; ++c) qkv_v[static_cast<size_t>(c)] = dot_row(qkv, c, xt);
        for (int64_t v = 0; v < V; ++v) z[static_cast<size_t>(v)] = dot_row(gate, v, xt);
        for (int64_t hh = 0; hh < HV; ++hh) {
            alpha_v[static_cast<size_t>(hh)] = dot_row(alpha, hh, xt);
            beta_v[static_cast<size_t>(hh)] = dot_row(beta, hh, xt);
        }
        // conv + SiLU + history update, then L2 norm on the first 2*k_heads heads (q then k).
        for (int64_t c = 0; c < C; ++c) {
            float sum = 0.0f;
            float* histc = hist + c * H;
            for (int64_t k = 0; k < H; ++k)
                sum = fmaf(histc[k], conv_w[static_cast<size_t>(c * K + k)], sum);
            const float raw = qkv_v[static_cast<size_t>(c)];
            sum = fmaf(raw, conv_w[static_cast<size_t>(c * K + H)], sum);
            for (int64_t k = 0; k + 1 < H; ++k) histc[k] = histc[k + 1];
            histc[H - 1] = raw;
            h[static_cast<size_t>(c)] = math::silu(sum);
        }
        for (int64_t hd = 0; hd < 2 * HK; ++hd) {
            float* base = h.data() + hd * S;
            float ss = 0.0f;
            for (int64_t i = 0; i < S; ++i) ss += base[i] * base[i];
            const float inv = math::rsqrt_f32(ss + w.eps);
            for (int64_t i = 0; i < S; ++i) base[i] *= inv;
        }
        for (int64_t hh = 0; hh < HV; ++hh) {
            gate_v[static_cast<size_t>(hh)] =
                math::softplus(alpha_v[static_cast<size_t>(hh)] + w.dt_bias[hh]) * w.ssm_a[hh];
            beta_act[static_cast<size_t>(hh)] = math::sigmoid(beta_v[static_cast<size_t>(hh)]);
        }
        const float rsqrt_s = math::rsqrt_f32(static_cast<float>(S));
        for (int64_t hh = 0; hh < HV; ++hh) {
            const int64_t kh = hh % HK;
            const float decay = math::exp_f32(gate_v[static_cast<size_t>(hh)]);
            const float be = beta_act[static_cast<size_t>(hh)];
            const float* qh = h.data() + kh * S;
            const float* khp = h.data() + (HK + kh) * S;
            const float* vh = h.data() + (2 * HK + hh) * S;
            for (int64_t j = 0; j < S; ++j) {
                float sk = 0.0f;
                for (int64_t i = 0; i < S; ++i)
                    sk = fmaf(state[(i * HV + hh) * S + j], khp[i], sk);
                const float delta = (vh[j] - decay * sk) * be;
                float osum = 0.0f;
                for (int64_t i = 0; i < S; ++i) {
                    const int64_t idx = (i * HV + hh) * S + j;
                    const float ns = fmaf(decay, state[idx], khp[i] * delta);
                    state[idx] = ns;
                    osum = fmaf(ns, qh[i], osum);
                }
                o[static_cast<size_t>(hh * S + j)] = osum * rsqrt_s;
            }
        }
        for (int64_t hh = 0; hh < HV; ++hh) {
            const int64_t base = hh * S;
            float ss = 0.0f;
            for (int64_t j = 0; j < S; ++j) ss += o[static_cast<size_t>(base + j)] * o[static_cast<size_t>(base + j)];
            const float scale = math::rsqrt_f32(ss / static_cast<float>(S) + w.eps);
            for (int64_t j = 0; j < S; ++j) {
                const float zv = z[static_cast<size_t>(base + j)];
                const float act = w.gate_silu ? math::silu(zv) : math::sigmoid(zv);
                y[static_cast<size_t>(base + j)] =
                    ((o[static_cast<size_t>(base + j)] * scale) * w.norm_w[j]) * act;
            }
        }
        float* ot = a.out + t * w.n_embd;
        for (int64_t d = 0; d < w.n_embd; ++d) ot[d] = dot_row(out, d, y.data());
    }
    return {};
}

Result ple_block(const PleWeights& w, const PleArgs& a) {
    if (w.hc <= 0 || w.n_embd <= 0 || w.conv_kernel < 2 || w.dilation <= 0)
        return fail("qwen4exp host ple_block: invalid hc/n_embd/conv_kernel/dilation");
    if (w.norm_key == nullptr || w.norm_query == nullptr || w.norm_conv == nullptr)
        return fail("qwen4exp host ple_block: null norm_key/norm_query/norm_conv");
    const int64_t hc = w.hc, N = w.n_embd, D = hc * N, K = w.conv_kernel;
    const int64_t dil = w.dilation, hist_rows = (K - 1) * dil;
    MatView key, value, conv;
    std::string why;
    if (!view_of(w.key, key, why, "ple key")) return refused(why);
    if (!view_of(w.value, value, why, "ple value")) return refused(why);
    if (!view_of(w.conv, conv, why, "ple conv")) return refused(why);
    if (key.rows != D || key.cols != N) return fail("qwen4exp host ple_block: key shape must be [hc*n_embd][n_embd]");
    if (value.rows != N || value.cols != N) return fail("qwen4exp host ple_block: value shape must be [n_embd][n_embd]");
    if (conv.rows != D || conv.cols != K) return fail("qwen4exp host ple_block: conv shape must be [hc*n_embd][conv_kernel]");
    if (a.rows < 0) return fail("qwen4exp host ple_block: negative rows");
    if (a.rows == 0) return {};
    if (a.emb == nullptr || a.R == nullptr || a.hist_rows == nullptr)
        return fail("qwen4exp host ple_block: null emb/R/hist_rows");

    std::vector<float> conv_w(static_cast<size_t>(D * K));
    for (int64_t c = 0; c < D; ++c)
        for (int64_t k = 0; k < K; ++k) conv_w[static_cast<size_t>(c * K + k)] = math::load_elem(detail::row_ptr(conv, c), conv.fmt, k);
    std::vector<float> key_p(static_cast<size_t>(D)), value_p(static_cast<size_t>(N));
    std::vector<float> key_n(static_cast<size_t>(D)), query_n(static_cast<size_t>(D));
    std::vector<float> gated(static_cast<size_t>(D)), normalized(static_cast<size_t>(D)), gate(static_cast<size_t>(hc));
    const float eps = 1e-6f;
    const float inv_sqrt_n = math::rsqrt_f32(static_cast<float>(N));

    auto grouped_norm = [&](const float* in, const float* gamma, float* out) {
        for (int64_t c = 0; c < hc; ++c) {
            const float* src = in + c * N;
            float* dst = out + c * N;
            const float* gam = gamma + c * N;
            float ss = 0.0f;
            for (int64_t d = 0; d < N; ++d) ss += src[d] * src[d];
            const float scale = math::rsqrt_f32(ss / static_cast<float>(N) + eps);
            for (int64_t d = 0; d < N; ++d) dst[d] = (scale * src[d]) * gam[d];
        }
    };

    for (int64_t t = 0; t < a.rows; ++t) {
        const float* emb = a.emb + t * N;
        float* hidden = a.R + t * D;
        for (int64_t r = 0; r < D; ++r) key_p[static_cast<size_t>(r)] = dot_row(key, r, emb);
        for (int64_t r = 0; r < N; ++r) value_p[static_cast<size_t>(r)] = dot_row(value, r, emb);
        grouped_norm(key_p.data(), w.norm_key, key_n.data());
        grouped_norm(hidden, w.norm_query, query_n.data());
        for (int64_t c = 0; c < hc; ++c) {
            float sum = 0.0f;
            for (int64_t d = 0; d < N; ++d)
                sum = fmaf(key_n[static_cast<size_t>(c * N + d)], query_n[static_cast<size_t>(c * N + d)], sum);
            const float s = sum * inv_sqrt_n;
            const float mag = math::sqrt_f32(std::fabs(s) > 1e-6f ? std::fabs(s) : 1e-6f);
            const float sign = s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
            gate[static_cast<size_t>(c)] = math::sigmoid(sign * mag);
            for (int64_t d = 0; d < N; ++d)
                gated[static_cast<size_t>(c * N + d)] = value_p[static_cast<size_t>(d)] * gate[static_cast<size_t>(c)];
        }
        grouped_norm(gated.data(), w.norm_conv, normalized.data());
        for (int64_t c = 0; c < D; ++c) {
            float sum = 0.0f;
            float* histc = a.hist_rows + c * hist_rows;
            for (int64_t k = 0; k < K - 1; ++k)
                sum = fmaf(histc[k * dil], conv_w[static_cast<size_t>(c * K + k)], sum);
            const float norm_c = normalized[static_cast<size_t>(c)];
            sum = fmaf(norm_c, conv_w[static_cast<size_t>(c * K + (K - 1))], sum);
            hidden[c] = hidden[c] + (gated[static_cast<size_t>(c)] + math::silu(sum));
            for (int64_t r = 0; r + 1 < hist_rows; ++r) histc[r] = histc[r + 1];
            histc[hist_rows - 1] = norm_c;
        }
    }
    return {};
}

Result shared_expert_gated(const SharedExpertWeights& w, const float* x, float* out, int rows) {
    if (w.n_embd <= 0 || w.n_ff <= 0) return fail("qwen4exp host shared_expert_gated: invalid n_embd/n_ff");
    MatView gate, up, down, gate_vec;
    std::string why;
    if (!view_of(w.gate, gate, why, "shared gate")) return refused(why);
    if (!view_of(w.up, up, why, "shared up")) return refused(why);
    if (!view_of(w.down, down, why, "shared down")) return refused(why);
    if (!view_of(w.gate_vec, gate_vec, why, "shared gate_vec")) return refused(why);
    if (gate.rows != w.n_ff || gate.cols != w.n_embd)
        return fail("qwen4exp host shared_expert_gated: gate shape must be [n_ff][n_embd]");
    if (up.rows != w.n_ff || up.cols != w.n_embd)
        return fail("qwen4exp host shared_expert_gated: up shape must be [n_ff][n_embd]");
    if (down.rows != w.n_embd || down.cols != w.n_ff)
        return fail("qwen4exp host shared_expert_gated: down shape must be [n_embd][n_ff]");
    if (gate_vec.rows * gate_vec.cols != w.n_embd)
        return fail("qwen4exp host shared_expert_gated: gate_vec must hold n_embd elements");
    if (rows < 0) return fail("qwen4exp host shared_expert_gated: negative rows");
    if (rows == 0) return {};
    if (x == nullptr || out == nullptr) return fail("qwen4exp host shared_expert_gated: null x/out");
    std::vector<float> h(static_cast<size_t>(w.n_ff));
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<int64_t>(r) * w.n_embd;
        float gate_dot = 0.0f;
        if (!dot_flat(gate_vec, xr, w.n_embd, gate_dot))
            return fail("qwen4exp host shared_expert_gated: gate_vec dot failed");
        const float g = math::sigmoid(gate_dot);
        for (int64_t f = 0; f < w.n_ff; ++f) {
            const float gv = dot_row(gate, f, xr);
            const float uv = dot_row(up, f, xr);
            h[static_cast<size_t>(f)] = math::silu(gv) * uv;
        }
        float* yr = out + static_cast<int64_t>(r) * w.n_embd;
        for (int64_t d = 0; d < w.n_embd; ++d) yr[d] = dot_row(down, d, h.data()) * g;
    }
    return {};
}

}  // namespace basalt::models::qwen4exp::backend_ext::host
