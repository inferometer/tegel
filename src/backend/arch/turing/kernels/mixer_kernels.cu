// src/backend/arch/turing/kernels/mixer_kernels.cu - generic Gated DeltaNet (GDN) mixer stage for Turing (sm_75).
// Uses only sm_75-safe scalar/shuffle math (no cp.async/TMA/cluster/BF16/FP8/FP4); the sequential recurrence is a
// correctness-first fallback. Donor Turing GDN prompt/tensor-core kernels (Wixely/Basalt-Turing turing/gdn_prompt.cu,
// hicaonmb/basalt-turing gdn_tc_prompt.cuh) are candidates for a later extension/fast path.
//
// Contract (documented for T5/Qwen4/Qwen35; mirrors upstream include/basalt/models/qwen4exp/kernels/gdn.hpp):
//   qkv weight: [channels][n_embd], channels = (2*h_k + h_v) * S, layout q (h_k heads) | k (h_k heads) | v (h_v)
//   conv weight: [channels][4] in ggml-native layout (row c, tap 0..3); SiLU applied after conv1d
//   q/k: gdn_l2_norm over S (x / sqrt(sum(x^2)+1e-6)); q additionally scaled by 1/sqrt(S)
//   z (or gate) weight: [h_v*S][n_embd]; a weight: [h_v][n_embd]; b weight: [h_v][n_embd]
//   gate = softplus(a @ x + dt_bias) * exp(a_log) (a_log optional, default 1), beta = sigmoid(b @ x)
//   state layout: conv_state [3][channels] (oldest first) then recurrence [S][h_v][S] (i, h, j) j fastest
//   recurrence: dec=exp(gate); st=state*dec; sk=sum_i st*k; d=(v-sk)*beta; st+=k*d; o=sum_i st*q
//   closing norm: rms_norm(o, S) * norm_w * sigmoid(z); out weight [n_embd][h_v*S]
//   q head h_v uses key head h_v % h_k (modulo pairing, gdn.hpp's idx[h] = h % h_k).
#include "../turing.hpp"

#include "cvt_turing.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace basalt::backend::arch::turing {
namespace {

__device__ __forceinline__ float gdn_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

struct ConvMatDev {
    const uint8_t* w;
    QuantFormat fmt;
    int64_t row_bytes;
    int block_elems;
    int block_bytes;
    bool element;
};

__device__ __forceinline__ float conv_weight(const ConvMatDev& c, int64_t channel, int tap) {
    const uint8_t* row = c.w + channel * c.row_bytes;
    if (c.element) return tur_decode_elem(c.fmt, row + static_cast<int64_t>(tap) * c.block_bytes, 0);
    const int blk = tap / c.block_elems;
    const int elem = tap % c.block_elems;
    return tur_decode_elem(c.fmt, row + static_cast<int64_t>(blk) * c.block_bytes, elem);
}

struct GdnConvDev {
    float* qkv_work;        // [rows][channels]
    float* conv_state;      // [3][channels] oldest first
    int64_t channels;
    int rows;
    ConvMatDev conv;
};

__global__ void __launch_bounds__(256) gdn_conv_silu_kernel(GdnConvDev d) {
    const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= d.channels) return;
    float w[4];
    for (int i = 0; i < 4; ++i) w[i] = conv_weight(d.conv, c, i);
    float* st = d.conv_state;
    for (int t = 0; t < d.rows; ++t) {
        const float xin = d.qkv_work[static_cast<int64_t>(t) * d.channels + c];
        const float sum = st[0 * d.channels + c] * w[0] + st[1 * d.channels + c] * w[1] +
                          st[2 * d.channels + c] * w[2] + xin * w[3];
        st[0 * d.channels + c] = st[1 * d.channels + c];
        st[1 * d.channels + c] = st[2 * d.channels + c];
        st[2 * d.channels + c] = xin;
        d.qkv_work[static_cast<int64_t>(t) * d.channels + c] = sum / (1.0f + expf(-sum));
    }
}

struct GdnL2Dev {
    float* qkv_work;
    int rows;
    int channels;
    int h_k;
    int S;
};

// q/k L2 norm (absolute squared-norm floor 1e-6, no mean), q scaled by 1/sqrt(S).
__global__ void __launch_bounds__(128) gdn_l2_norm_kernel(GdnL2Dev d) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= d.rows) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    float* rowp = d.qkv_work + static_cast<int64_t>(row) * d.channels;
    const float qscale = rsqrtf(static_cast<float>(d.S));
    for (int h = warp; h < 2 * d.h_k; h += 4) {
        float* base = rowp + static_cast<int64_t>(h) * d.S;
        float ss = 0.0f;
        for (int i = lane; i < d.S; i += 32) {
            const float v = base[i];
            ss += v * v;
        }
        ss = gdn_warp_sum(ss);
        const float inv = rsqrtf(ss + 1e-6f) * (h < d.h_k ? qscale : 1.0f);
        for (int i = lane; i < d.S; i += 32) base[i] *= inv;
    }
}

__global__ void gdn_gate_kernel(const float* __restrict__ alpha_logits, const float* __restrict__ beta_logits,
                                const float* __restrict__ dt_bias, const float* __restrict__ a_log,
                                float* __restrict__ gate, float* __restrict__ beta, int64_t total, int h_v) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int h = static_cast<int>(i % h_v);
    const float al = alpha_logits[i] + (dt_bias != nullptr ? dt_bias[h] : 0.0f);
    const float sa = a_log != nullptr ? expf(a_log[h]) : 1.0f;
    gate[i] = tur_softplus(al) * sa;
    beta[i] = tur_sigmoid(beta_logits[i]);
}

struct GdnRecDev {
    float* state;           // [S][h_v][S] (i,h,j)
    const float* qkv;       // [rows][channels] after conv+norm
    const float* gate;      // [rows][h_v]
    const float* beta;      // [rows][h_v]
    float* o;               // [rows][h_v*S]
    int rows;
    int channels;
    int h_k;
    int h_v;
    int S;
};

__global__ void __launch_bounds__(128) gdn_recurrence_kernel(GdnRecDev d) {
    const int h = static_cast<int>(blockIdx.x);
    if (h >= d.h_v) return;
    const int kh = h % d.h_k;
    const int S = d.S;
    const int h_v = d.h_v;
    for (int j = threadIdx.x; j < S; j += blockDim.x) {
        for (int t = 0; t < d.rows; ++t) {
            const float decay = expf(d.gate[static_cast<int64_t>(t) * h_v + h]);
            const float* rowp = d.qkv + static_cast<int64_t>(t) * d.channels;
            const float* q = rowp + static_cast<int64_t>(kh) * S;
            const float* k = rowp + static_cast<int64_t>(d.h_k) * S + static_cast<int64_t>(kh) * S;
            const float* v = rowp + static_cast<int64_t>(2 * d.h_k) * S + static_cast<int64_t>(h) * S;
            float sk = 0.0f;
            for (int i = 0; i < S; ++i) {
                const int64_t idx = (static_cast<int64_t>(i) * h_v + h) * S + j;
                const float st = d.state[idx] * decay;
                d.state[idx] = st;
                sk += st * k[i];
            }
            const float dv = (v[j] - sk) * d.beta[static_cast<int64_t>(t) * h_v + h];
            float osum = 0.0f;
            for (int i = 0; i < S; ++i) {
                const int64_t idx = (static_cast<int64_t>(i) * h_v + h) * S + j;
                const float nv = d.state[idx] + k[i] * dv;
                d.state[idx] = nv;
                osum += nv * q[i];
            }
            d.o[static_cast<int64_t>(t) * h_v * S + static_cast<int64_t>(h) * S + j] = osum;
        }
    }
}

struct GdnOutNormDev {
    const float* o;
    const float* z;
    const float* norm_w;      // fp32 [S] (takes precedence)
    const void* norm_data;    // MixerPlan.norm WeightPlan device buffer (F32/F16/BF16 flat [S])
    QuantFormat norm_fmt;
    float* y;
    int rows;
    int h_v;
    int S;
};

__device__ __forceinline__ float gdn_norm_weight(const GdnOutNormDev& d, int j) {
    if (d.norm_w != nullptr) return d.norm_w[j];
    if (d.norm_data == nullptr) return 1.0f;
    switch (d.norm_fmt) {
        case QuantFormat::F32:
            return reinterpret_cast<const float*>(d.norm_data)[j];
        case QuantFormat::F16:
            return tur_fp16_to_f32(reinterpret_cast<const uint16_t*>(d.norm_data)[j]);
        case QuantFormat::BF16:
            return tur_bf16_to_f32(reinterpret_cast<const uint16_t*>(d.norm_data)[j]);
        default:
            return 1.0f;
    }
}

__global__ void __launch_bounds__(128) gdn_out_norm_kernel(GdnOutNormDev d) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= d.rows) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int h = warp; h < d.h_v; h += 4) {
        const int64_t base = (static_cast<int64_t>(row) * d.h_v + h) * d.S;
        float ss = 0.0f;
        for (int j = lane; j < d.S; j += 32) {
            const float v = d.o[base + j];
            ss += v * v;
        }
        ss = gdn_warp_sum(ss);
        const float inv = rsqrtf(ss / static_cast<float>(d.S) + 1e-6f);
        for (int j = lane; j < d.S; j += 32) {
            float v = d.o[base + j] * inv;
            v *= gdn_norm_weight(d, j);
            const float zv = d.z[base + j];
            d.y[base + j] = v * (1.0f / (1.0f + expf(-zv)));
        }
    }
}

GemmLaunchArgs weight_gemm(const void* w, QuantFormat fmt, int64_t row_bytes, const float* scales, int64_t out_dim,
                           int64_t in_dim) {
    GemmLaunchArgs g;
    g.weight = w;
    g.fmt = fmt;
    g.row_bytes = row_bytes;
    g.scales = scales;
    g.out_dim = out_dim;
    g.in_dim = in_dim;
    return g;
}

unsigned ceil_div_u(unsigned a, unsigned b) { return (a + b - 1) / b; }

}  // namespace

Result launch_gdn_mixer(void* stream, const MixerLaunchArgs& a) {
    const MixerShape& s = a.shape;
    if (a.x == nullptr || a.out == nullptr || a.rows <= 0) return error("turing mixer: invalid x/out/rows");
    if (a.qkv_w == nullptr || a.z_w == nullptr || a.a_w == nullptr || a.b_w == nullptr || a.conv_w == nullptr ||
        a.out_w == nullptr) {
        return error("turing mixer: missing weight pointer");
    }
    if (s.kind != MixerKind::Gdn || s.n_embd <= 0 || s.head_dim <= 0 || s.n_head <= 0 || s.conv_width != 4) {
        return error("turing mixer: invalid GDN shape");
    }
    const int S = s.head_dim;
    const int h_v = s.n_head;
    if (S > 512) return error("turing mixer: head_dim > 512 not supported");
    const int channels = s.inner_size > 0 ? s.inner_size : 3 * h_v * S;
    if (channels % S != 0) return error("turing mixer: inner_size not a multiple of head_dim");
    const int h_k = (channels / S - h_v) / 2;
    if (h_k <= 0 || 2 * h_k + h_v != channels / S) return error("turing mixer: invalid qkv head geometry");
    const int value_dim = h_v * S;
    if (a.qkv_work == nullptr || a.z_work == nullptr || a.gate_work == nullptr || a.beta_work == nullptr ||
        a.o_work == nullptr) {
        return error("turing mixer: scratch partitions are null");
    }
    const int64_t state_floats = static_cast<int64_t>(3) * channels + static_cast<int64_t>(S) * h_v * S;
    if (a.state == nullptr || a.state_bytes < state_floats * 4) {
        return refused("turing mixer: state buffer missing or smaller than " +
                       std::to_string(state_floats * 4) + " bytes");
    }
    float* conv_state = static_cast<float*>(a.state);
    float* rec_state = conv_state + static_cast<int64_t>(3) * channels;

    // 1) projections.
    GemmLaunchArgs g = weight_gemm(a.qkv_w, a.qkv_fmt, a.qkv_row_bytes, a.qkv_scales, a.qkv_rows, a.qkv_cols);
    g.x = a.x;
    g.x_stride = s.n_embd;
    g.out = a.qkv_work;
    g.out_stride = channels;
    g.rows = a.rows;
    Result r = launch_gemm(stream, g);
    if (!r.ok()) return r;
    g = weight_gemm(a.z_w, a.z_fmt, a.z_row_bytes, a.z_scales, a.z_rows, a.z_cols);
    g.x = a.x;
    g.x_stride = s.n_embd;
    g.out = a.z_work;
    g.out_stride = value_dim;
    g.rows = a.rows;
    r = launch_gemm(stream, g);
    if (!r.ok()) return r;
    g = weight_gemm(a.a_w, a.a_fmt, a.a_row_bytes, a.a_scales, a.a_rows, a.a_cols);
    g.x = a.x;
    g.x_stride = s.n_embd;
    g.out = a.gate_work;
    g.out_stride = h_v;
    g.rows = a.rows;
    r = launch_gemm(stream, g);
    if (!r.ok()) return r;
    g = weight_gemm(a.b_w, a.b_fmt, a.b_row_bytes, a.b_scales, a.b_rows, a.b_cols);
    g.x = a.x;
    g.x_stride = s.n_embd;
    g.out = a.beta_work;
    g.out_stride = h_v;
    g.rows = a.rows;
    r = launch_gemm(stream, g);
    if (!r.ok()) return r;

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    // 2) conv1d + SiLU (sequential across rows per channel, updates conv_state).
    ConvMatDev conv{};
    conv.w = static_cast<const uint8_t*>(a.conv_w);
    conv.fmt = a.conv_fmt;
    int ce = 0, cb = 0;
    if (!tur_format_geometry(a.conv_fmt, ce, cb)) return error("turing mixer: invalid conv format");
    conv.block_elems = ce;
    conv.block_bytes = cb;
    conv.element = tur_format_is_element(a.conv_fmt);
    conv.row_bytes = a.conv_row_bytes > 0 ? a.conv_row_bytes : tur_format_row_bytes(a.conv_fmt, 4);
    GdnConvDev cdev{a.qkv_work, conv_state, channels, a.rows, conv};
    gdn_conv_silu_kernel<<<static_cast<unsigned>(ceil_div_u(static_cast<unsigned>(channels), 256)), 256, 0, st>>>(cdev);
    r = check_launch(stream, "gdn_conv_silu");
    if (!r.ok()) return r;

    // 3) q/k L2 norm.
    GdnL2Dev l2{a.qkv_work, a.rows, channels, h_k, S};
    gdn_l2_norm_kernel<<<static_cast<unsigned>(a.rows), 128, 0, st>>>(l2);
    r = check_launch(stream, "gdn_l2_norm");
    if (!r.ok()) return r;

    // 4) gate/beta.
    const int64_t gh_total = static_cast<int64_t>(a.rows) * h_v;
    gdn_gate_kernel<<<static_cast<unsigned>(ceil_div_u(static_cast<unsigned>(gh_total), 256)), 256, 0, st>>>(
        a.gate_work, a.beta_work, a.dt_bias, a.a_log, a.gate_work, a.beta_work, gh_total, h_v);
    r = check_launch(stream, "gdn_gate");
    if (!r.ok()) return r;

    // 5) recurrence.
    GdnRecDev rec{rec_state, a.qkv_work, a.gate_work, a.beta_work, a.o_work, a.rows, channels, h_k, h_v, S};
    gdn_recurrence_kernel<<<static_cast<unsigned>(h_v), 128, 0, st>>>(rec);
    r = check_launch(stream, "gdn_recurrence");
    if (!r.ok()) return r;

    // 6) closing norm * sigmoid(z).
    if (a.norm_data != nullptr && a.norm_fmt != QuantFormat::F32 && a.norm_fmt != QuantFormat::F16 &&
        a.norm_fmt != QuantFormat::BF16) {
        return refused("turing mixer: norm WeightPlan format must be F32/F16/BF16");
    }
    GdnOutNormDev on{a.o_work, a.z_work, a.norm_w, a.norm_data, a.norm_fmt, a.o_work, a.rows, h_v, S};
    gdn_out_norm_kernel<<<static_cast<unsigned>(a.rows), 128, 0, st>>>(on);
    r = check_launch(stream, "gdn_out_norm");
    if (!r.ok()) return r;

    // 7) output projection.
    g = weight_gemm(a.out_w, a.out_fmt, a.out_row_bytes, a.out_scales, a.out_rows, a.out_cols);
    g.x = a.o_work;
    g.x_stride = value_dim;
    g.out = a.out;
    g.out_stride = s.n_embd;
    g.rows = a.rows;
    return launch_gemm(stream, g);
}

}  // namespace basalt::backend::arch::turing
