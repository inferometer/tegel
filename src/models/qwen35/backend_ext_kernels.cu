// src/models/qwen35/backend_ext_kernels.cu - portable CUDA kernels for the qwen35 dense extension (v1).
//
// Plain sm_60+ compatible code (no arch intrinsics, no cp.async/clusters/TMA, no bf16/fp16 hardware types): every
// quantized weight is decoded with bit operations, warp reductions use __shfl_down_sync/__shfl_xor_sync, and all
// launches are pure enqueues on the caller's stream (graph-capture safe; no allocation, sync or host readback).
//
// Implemented ops (dense::backend_ext::Ops):
//   * gdn_step / gdn_chunk: upstream dense GDN semantics (see include/basalt/dense/backend_ext.hpp):
//       qkv/z/a/b projections -> conv1d+SiLU+history -> q/k L2 norm(eps) -> gate=softplus(a@x+dt)*scale,
//       beta=sigmoid(b@x) -> decay=exp(gate), delta=(v - decay*(state.k))*beta, state=decay*state+k*delta,
//       out=(state.q)*rsqrt(S), closing gated RMSNorm(o,S,eps)*gamma*act(z), out projection.
//     State layout [S][h_v][S] FP32 then conv history [C][3] (upstream dense), advanced in place.  The extension
//     reuses the T4 MixerArgs scratch layout: [rows][C], [rows][VD], [rows][h_v], [rows][h_v], [rows][VD].
//   * embed_rows / rms_norm / add_rows: the greedy glue kernels the dense adapter otherwise borrows from upstream.
//
// Formats: matrix weights accept Q8_0 (blocks of 34 bytes: fp16 scale + 32 int8), F32, F16, BF16 and F8_E4M3 with
// optional device FP32 row scales (WeightPlan.scales).  Other formats are refused before launch with a clear error.
#include "models/qwen35/backend_ext_internal.hpp"

#include "backend/common/lowbit_decode.hpp"
#include "basalt/backend/stages/mixer.hpp"
#include "basalt/backend/types.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>

namespace basalt::models::qwen35::backend_ext::detail {
namespace {

using backend::QuantFormat;
using backend::Result;

constexpr uint32_t kFlagGateSilu = dense::backend_ext::kMixerFlagGdnGateSilu;
constexpr uint32_t kFlagScaleDirect = dense::backend_ext::kMixerFlagGdnScaleDirect;

uint64_t align256(uint64_t v) { return (v + 255ull) & ~255ull; }

const char* cuda_err_text(cudaError_t e) {
    const char* s = cudaGetErrorString(e);
    return s != nullptr ? s : "unknown CUDA error";
}

Result launch_check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return {};
    return backend::error(std::string("qwen35 dense extension ") + what + ": " + cuda_err_text(e));
}

Result arg_error(std::string m) { return backend::error(std::move(m)); }

/// Host-side descriptor of one resolved dense matrix weight (device memory).
struct MatView {
    const uint8_t* data = nullptr;
    QuantFormat fmt = QuantFormat::Unknown;
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t row_bytes = 0;
    const float* scales = nullptr;
};

bool make_mat(const backend::WeightPlan& p, const char* what, MatView& out, Result& err) {
    const QuantFormat fmt = p.device_fmt != QuantFormat::Unknown ? p.device_fmt : p.source_fmt;
    if (p.data == nullptr || p.rows <= 0 || p.cols <= 0) {
        err = arg_error(std::string("qwen35 gdn: ") + what + " is not populated/device-resident");
        return false;
    }
    int elems = 0, bytes = 0;
    if (!backend::lowbit::geometry(fmt, elems, bytes)) {
        err = backend::refused(std::string("qwen35 gdn: unsupported weight format for ") + what + ": " +
                               backend::quant_format_name(fmt));
        return false;
    }
    // Every matrix row must contain whole format blocks: the Q8_0 fast path truncates cols / 32 blocks and the
    // generic block decoders would read a partial trailing block otherwise.  Planner validation refuses this too;
    // repeat it here for direct extension callers (T5/backend contract: block formats require cols % elems == 0).
    if (p.cols % elems != 0) {
        err = backend::refused(std::string("qwen35 gdn: ") + what + " columns " + std::to_string(p.cols) +
                               " are not a multiple of the " + backend::quant_format_name(fmt) + " block size " +
                               std::to_string(elems));
        return false;
    }
    const int64_t expected_rb = (p.cols / elems) * bytes;
    const int64_t rb = p.row_bytes;
    if (rb < 0 || (rb > 0 && rb < expected_rb)) {
        err = arg_error(std::string("qwen35 gdn: ") + what + " row_bytes " + std::to_string(rb) +
                        " is smaller than the row width " + std::to_string(expected_rb));
        return false;
    }
    out.data = static_cast<const uint8_t*>(p.data);
    out.fmt = fmt;
    out.rows = p.rows;
    out.cols = p.cols;
    out.row_bytes = rb > 0 ? rb : expected_rb;
    out.scales = static_cast<const float*>(p.scales);
    return true;
}

// ---- device decode helpers -------------------------------------------------------------------------------------

__device__ __forceinline__ float fp16_to_f32_dev(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (man == 0) {
            f = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((man & 0x400u) == 0) {
                man <<= 1;
                --exp;
            }
            man &= 0x3FFu;
            f = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (man << 13);
    } else {
        f = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    return __uint_as_float(f);
}

__device__ __forceinline__ float bf16_to_f32_dev(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

// Matches include/basalt/artifact/dequant.hpp E4M3 (0x7F/0xFF NaN codes decode to 0).
__device__ __forceinline__ float e4m3_to_f32_dev(uint8_t b) {
    const int sign = (b >> 7) & 1;
    const int e = (b >> 3) & 0xF;
    const int m = b & 7;
    if (e == 15 && m == 7) return 0.0f;
    float v;
    if (e == 0) {
        v = static_cast<float>(m) * 0.001953125f;  // 2^-9
    } else {
        // (8 + m) * 2^(e - 10)
        const uint32_t bits = static_cast<uint32_t>(e - 10 + 127) << 23;
        v = static_cast<float>(8 + m) * __uint_as_float(bits);
    }
    return sign ? -v : v;
}

struct GemmArgs {
    const uint8_t* w;
    QuantFormat fmt;
    int64_t rows;
    int64_t cols;
    int64_t row_bytes;
    const float* scales;
    const float* x;
    int64_t x_stride;
    float* out;
    int64_t out_stride;
    int64_t n_tokens;
    int block_elems;
    int block_bytes;
    bool element;
    bool row_scales_format;
};

__device__ __forceinline__ float warp_sum_down(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

// y[t][o] = sum_k W[o][k] * x[t][k]; 4 warps per block, each warp 4 token rows x 1 output row.
__global__ void __launch_bounds__(128) gdn_gemm_kernel(GemmArgs a) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t o = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    if (o >= a.rows) return;
    const int64_t t0 = static_cast<int64_t>(blockIdx.y) * 4;
    const uint8_t* row = a.w + o * a.row_bytes;
    float row_scale = 1.0f;
    float global_scale = 1.0f;
    if (a.scales != nullptr) {
        if (a.row_scales_format) row_scale = a.scales[o];
        else global_scale = a.scales[0];
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const auto load_x = [&](int t, int64_t k) -> float {
        return t < 4 && (t0 + t) < a.n_tokens ? a.x[(t0 + t) * a.x_stride + k] : 0.0f;
    };
    if (a.element) {
        const int eb = a.block_bytes;
        for (int64_t k = lane; k < a.cols; k += 32) {
            const float wv = backend::lowbit::decode_elem(a.fmt, row + k * eb, 0) * row_scale * global_scale;
            for (int t = 0; t < 4; ++t) {
                if ((t0 + t) < a.n_tokens) acc[t] = fmaf(wv, load_x(t, k), acc[t]);
            }
        }
    } else if (a.fmt == QuantFormat::Q8_0) {
        const int64_t nblocks = a.cols / 32;
        for (int64_t b = 0; b < nblocks; ++b) {
            const uint8_t* bp = row + b * 34;
            const uint16_t dbits = static_cast<uint16_t>(bp[0] | (static_cast<uint16_t>(bp[1]) << 8));
            const float d = fp16_to_f32_dev(dbits) * global_scale;
            const int8_t q = static_cast<int8_t>(bp[2 + lane]);
            const float wv = d * static_cast<float>(q);
            const int64_t k = b * 32 + lane;
            for (int t = 0; t < 4; ++t) {
                if ((t0 + t) < a.n_tokens) acc[t] = fmaf(wv, load_x(t, k), acc[t]);
            }
        }
    } else {
        const int64_t nblocks = a.cols / a.block_elems;   // launch validation requires whole blocks
        for (int64_t b = 0; b < nblocks; ++b) {
            const uint8_t* bp = row + b * a.block_bytes;
            const int64_t base = b * a.block_elems;
            for (int i = lane; i < a.block_elems; i += 32) {
                const int64_t k = base + i;
                if (k >= a.cols) break;
                const float wv = backend::lowbit::decode_elem(a.fmt, bp, i) * global_scale;
                for (int t = 0; t < 4; ++t) {
                    if ((t0 + t) < a.n_tokens) acc[t] = fmaf(wv, load_x(t, k), acc[t]);
                }
            }
        }
    }
    for (int t = 0; t < 4; ++t) {
        const float sum = warp_sum_down(acc[t]);
        if (lane == 0 && (t0 + t) < a.n_tokens) a.out[(t0 + t) * a.out_stride + o] = sum;
    }
}

Result gemm_launch(const MatView& m, const float* x, int64_t x_stride, float* out, int64_t out_stride, int rows,
                   cudaStream_t s, const char* what) {
    if (rows <= 0) return arg_error(std::string("qwen35 gdn: invalid row count for ") + what);
    if (m.data == nullptr || x == nullptr || out == nullptr || m.rows <= 0 || m.cols <= 0)
        return arg_error(std::string("qwen35 gdn: invalid gemm arguments for ") + what);
    if (x_stride < m.cols || out_stride < m.rows)
        return arg_error(std::string("qwen35 gdn: gemm strides too small for ") + what);
    int elems = 0, bytes = 0;
    if (!backend::lowbit::geometry(m.fmt, elems, bytes))
        return backend::refused(std::string("qwen35 gdn: no block geometry for ") + what + " format " +
                                backend::quant_format_name(m.fmt));
    if (m.cols % elems != 0)
        return backend::refused(std::string("qwen35 gdn: ") + what + " columns " + std::to_string(m.cols) +
                                " are not a multiple of the " + backend::quant_format_name(m.fmt) + " block size " +
                                std::to_string(elems));
    const int64_t expected_rb = (m.cols / elems) * bytes;
    if (m.row_bytes < expected_rb)
        return arg_error(std::string("qwen35 gdn: ") + what + " row_bytes " + std::to_string(m.row_bytes) +
                         " is smaller than the row width " + std::to_string(expected_rb));
    const bool element = m.fmt == QuantFormat::F32 || m.fmt == QuantFormat::F16 || m.fmt == QuantFormat::BF16 ||
                         m.fmt == QuantFormat::F8_E4M3 || m.fmt == QuantFormat::I8;
    const bool row_scales = m.fmt == QuantFormat::F8_E4M3 || m.fmt == QuantFormat::I8;
    GemmArgs a{m.data, m.fmt, m.rows, m.cols, m.row_bytes, m.scales, x, x_stride, out, out_stride, rows,
               elems, bytes, element, row_scales};
    const dim3 grid(static_cast<unsigned>((m.rows + 3) / 4), static_cast<unsigned>((rows + 3) / 4));
    gdn_gemm_kernel<<<grid, 128, 0, s>>>(a);
    return launch_check(what);
}

// ---- GDN kernels -----------------------------------------------------------------------------------------------

struct ConvArgs {
    float* qkv;             // [rows][C] raw projections, overwritten with conv+SiLU
    float* history;         // [C][3] oldest..newest raw inputs, updated to the last 3
    const uint8_t* conv_w;  // [C][4] F32/F16/BF16 element format
    QuantFormat conv_fmt;
    int64_t conv_row_bytes;
    int rows;
    int C;
};

__device__ __forceinline__ float conv_weight_at(const ConvArgs& a, int c, int tap) {
    const uint8_t* row = a.conv_w + static_cast<int64_t>(c) * a.conv_row_bytes;
    if (a.conv_fmt == QuantFormat::F32) return reinterpret_cast<const float*>(row)[tap];
    if (a.conv_fmt == QuantFormat::F16) return fp16_to_f32_dev(reinterpret_cast<const uint16_t*>(row)[tap]);
    if (a.conv_fmt == QuantFormat::BF16) return bf16_to_f32_dev(reinterpret_cast<const uint16_t*>(row)[tap]);
    return 0.0f;
}

__global__ void __launch_bounds__(256) gdn_conv_silu_kernel(ConvArgs a) {
    const int64_t c64 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c64 >= a.C) return;
    const int c = static_cast<int>(c64);
    const float w0 = conv_weight_at(a, c, 0);
    const float w1 = conv_weight_at(a, c, 1);
    const float w2 = conv_weight_at(a, c, 2);
    const float w3 = conv_weight_at(a, c, 3);
    float* h = a.history + c * 3;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    for (int t = 0; t < a.rows; ++t) {
        float* p = a.qkv + static_cast<int64_t>(t) * a.C + c;
        const float raw = *p;
        const float sum = h0 * w0 + h1 * w1 + h2 * w2 + raw * w3;
        *p = sum / (1.0f + __expf(-sum));
        h0 = h1;
        h1 = h2;
        h2 = raw;
    }
    h[0] = h0;
    h[1] = h1;
    h[2] = h2;
}

struct QkNormArgs {
    float* qkv;   // [rows][C], q (h_k heads) then k (h_k heads) at head_size S each
    int rows;
    int C;
    int h_k;
    int S;
    float eps;
};

__global__ void __launch_bounds__(32) gdn_qk_l2norm_kernel(QkNormArgs a) {
    const int row = static_cast<int>(blockIdx.y);
    const int head = static_cast<int>(blockIdx.x);  // [0, 2*h_k): q heads then k heads
    if (row >= a.rows) return;
    const int lane = threadIdx.x & 31;
    float* base = a.qkv + static_cast<int64_t>(row) * a.C + static_cast<int64_t>(head) * a.S;
    float ss = 0.0f;
    for (int i = lane; i < a.S; i += 32) ss = fmaf(base[i], base[i], ss);
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    const float inv = rsqrtf(ss + a.eps);
    for (int i = lane; i < a.S; i += 32) base[i] *= inv;
}

struct GateArgs {
    float* alpha;      // [rows][h_v] raw a@x in, gate out
    float* beta;       // [rows][h_v] raw b@x in, beta out
    const float* dt;   // [h_v] or null
    const float* ssm_a;// [h_v] (direct scale) or null for exp mode default 1
    int rows;
    int h_v;
    uint32_t flags;
};

__global__ void __launch_bounds__(256) gdn_gate_kernel(GateArgs a) {
    const int64_t total = static_cast<int64_t>(a.rows) * a.h_v;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int h = static_cast<int>(i % a.h_v);
    const float al = a.alpha[i] + (a.dt != nullptr ? a.dt[h] : 0.0f);
    float scale;
    if ((a.flags & kFlagScaleDirect) != 0) {
        scale = a.ssm_a != nullptr ? a.ssm_a[h] : 1.0f;
    } else {
        scale = a.ssm_a != nullptr ? __expf(a.ssm_a[h]) : 1.0f;
    }
    const float sp = al > 20.0f ? al : log1pf(__expf(al));
    a.alpha[i] = sp * scale;
    a.beta[i] = 1.0f / (1.0f + __expf(-a.beta[i]));
}

struct RecurrenceArgs {
    float* state;        // [S][h_v][S] (i, h, j) then conv history [C][3] (untouched here)
    const float* qkv;    // [rows][C] conv+SiLU and q/k L2-normalized
    const float* gate;   // [rows][h_v]
    const float* beta;   // [rows][h_v]
    float* out;          // [rows][h_v*S] raw recurrence output * rsqrt(S)
    int rows;
    int C;
    int h_k;
    int h_v;
    int S;
    float rsqrt_s;
};

__global__ void gdn_recurrence_kernel(RecurrenceArgs a) {
    const int h = static_cast<int>(blockIdx.x);
    if (h >= a.h_v) return;
    const int kh = h % a.h_k;
    const int S = a.S;
    const int hv = a.h_v;
    for (int j = threadIdx.x; j < S; j += blockDim.x) {
        for (int t = 0; t < a.rows; ++t) {
            const float decay = __expf(a.gate[static_cast<int64_t>(t) * hv + h]);
            const float be = a.beta[static_cast<int64_t>(t) * hv + h];
            const float* row = a.qkv + static_cast<int64_t>(t) * a.C;
            const float* qh = row + kh * S;
            const float* khp = row + (a.h_k + kh) * S;
            const float v = row[(2 * a.h_k + h) * S + j];
            float sk = 0.0f;
            for (int i = 0; i < S; ++i) {
                const int64_t idx = (static_cast<int64_t>(i) * hv + h) * S + j;
                sk = fmaf(a.state[idx], khp[i], sk);
            }
            const float delta = (v - decay * sk) * be;
            float osum = 0.0f;
            for (int i = 0; i < S; ++i) {
                const int64_t idx = (static_cast<int64_t>(i) * hv + h) * S + j;
                const float ns = fmaf(decay, a.state[idx], khp[i] * delta);
                a.state[idx] = ns;
                osum = fmaf(ns, qh[i], osum);
            }
            a.out[(static_cast<int64_t>(t) * hv + h) * S + j] = osum * a.rsqrt_s;
        }
    }
}

struct OutNormArgs {
    float* y;          // [rows][h_v*S] recurrence output in, closing norm output out
    const float* z;    // [rows][h_v*S]
    const float* gamma;// [S] or null
    int rows;
    int h_v;
    int S;
    float eps;
    uint32_t flags;
};

__global__ void __launch_bounds__(128) gdn_out_norm_kernel(OutNormArgs a) {
    __shared__ float red[128];
    const int64_t bh = static_cast<int64_t>(blockIdx.x);
    const int row = static_cast<int>(bh / a.h_v);
    const int h = static_cast<int>(bh % a.h_v);
    if (row >= a.rows) return;
    const size_t base = (static_cast<size_t>(row) * a.h_v + h) * a.S;
    float ss = 0.0f;
    for (int j = threadIdx.x; j < a.S; j += blockDim.x) {
        const float v = a.y[base + j];
        ss = fmaf(v, v, ss);
    }
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / static_cast<float>(a.S) + a.eps);
    for (int j = threadIdx.x; j < a.S; j += blockDim.x) {
        const float v = a.y[base + j] * inv;
        const float gam = a.gamma != nullptr ? a.gamma[j] : 1.0f;
        const float zv = a.z[base + j];
        const float act = (a.flags & kFlagGateSilu) != 0 ? zv / (1.0f + __expf(-zv)) : 1.0f / (1.0f + __expf(-zv));
        a.y[base + j] = v * gam * act;
    }
}

Result gdn_forward_impl(backend::Device& /*device*/, const backend::MixerPlan& plan, const backend::MixerArgs& args,
                        const dense::backend_ext::GdnArgs& gdn, const char* which) {
    (void) which;
    if (plan.shape.kind != backend::MixerKind::Gdn) return arg_error("qwen35 gdn: MixerPlan is not Gdn");
    const int H = plan.shape.n_embd;
    const int hv = plan.shape.n_head;
    const int S = plan.shape.head_dim;
    if (H <= 0 || hv <= 0 || S <= 0) return arg_error("qwen35 gdn: invalid MixerShape");
    if (plan.shape.conv_width != 4) return arg_error("qwen35 gdn: MixerShape.conv_width must be 4");
    if (plan.shape.state_size != S) return arg_error("qwen35 gdn: MixerShape.state_size must equal head_dim");
    if (plan.shape.inner_size < 0) return arg_error("qwen35 gdn: MixerShape.inner_size must not be negative");
    const int C = plan.shape.inner_size > 0 ? plan.shape.inner_size : 3 * hv * S;
    if (C <= 0 || C % S != 0) return arg_error("qwen35 gdn: inner_size is not a positive multiple of head_dim");
    const int hk = (C / S - hv) / 2;
    if (hk <= 0 || 2 * hk + hv != C / S)
        return arg_error("qwen35 gdn: inner_size must equal (2*h_k + h_v)*head_dim");
    if (args.rows <= 0 || args.x == nullptr || args.out == nullptr)
        return arg_error("qwen35 gdn: invalid rows/x/out");
    if (args.scratch.data == nullptr) return arg_error("qwen35 gdn: scratch data is null");
    if (plan.dt_bias == nullptr || plan.a_log == nullptr || plan.norm_w == nullptr)
        return arg_error("qwen35 gdn: MixerPlan dt_bias/a_log(norm ssm_a)/norm_w must be populated");
    if (plan.conv.data == nullptr) return arg_error("qwen35 gdn: conv weight is not populated");
    float* state = static_cast<float*>(args.state != nullptr ? args.state : plan.state);
    if (state == nullptr) return arg_error("qwen35 gdn: state buffer is null");
    const int64_t state_bytes = (static_cast<int64_t>(S) * hv * S + static_cast<int64_t>(C) * 3) * 4;
    if (plan.state_bytes <= 0)
        return arg_error("qwen35 gdn: MixerPlan.state_bytes must be nonzero (need " + std::to_string(state_bytes) +
                         " bytes for the upstream GDN state layout)");
    if (plan.state_bytes < state_bytes)
        return arg_error("qwen35 gdn: MixerPlan.state_bytes too small for the upstream GDN state layout (need " +
                         std::to_string(state_bytes) + " bytes)");
    if (plan.state_bytes != state_bytes)
        return arg_error("qwen35 gdn: MixerPlan.state_bytes must equal the upstream GDN state size (" +
                         std::to_string(state_bytes) + " bytes)");

    // Weight views.
    MatView qkv_w, z_w, a_w, b_w, out_w;
    Result err;
    if (!make_mat(plan.qkv, "qkv", qkv_w, err)) return err;
    if (!make_mat(plan.z, "z", z_w, err)) return err;
    if (!make_mat(plan.a, "a", a_w, err)) return err;
    if (!make_mat(plan.b, "b", b_w, err)) return err;
    if (!make_mat(plan.out, "out", out_w, err)) return err;
    if (qkv_w.rows != C || qkv_w.cols != H) return arg_error("qwen35 gdn: qkv weight shape mismatch");
    if (z_w.rows != hv * S || z_w.cols != H) return arg_error("qwen35 gdn: z weight shape mismatch");
    if (a_w.rows != hv || a_w.cols != H) return arg_error("qwen35 gdn: a weight shape mismatch");
    if (b_w.rows != hv || b_w.cols != H) return arg_error("qwen35 gdn: b weight shape mismatch");
    if (out_w.rows != H || out_w.cols != hv * S) return arg_error("qwen35 gdn: out weight shape mismatch");
    if (plan.conv.rows != C || plan.conv.cols != 4) return arg_error("qwen35 gdn: conv weight shape mismatch");
    const QuantFormat conv_fmt =
        plan.conv.device_fmt != QuantFormat::Unknown ? plan.conv.device_fmt : plan.conv.source_fmt;
    if (conv_fmt != QuantFormat::F32 && conv_fmt != QuantFormat::F16 && conv_fmt != QuantFormat::BF16)
        return backend::refused("qwen35 gdn: conv weight format must be F32/F16/BF16");
    const int64_t conv_expected_rb = conv_fmt == QuantFormat::F32 ? 16 : 8;
    const int64_t conv_rb = plan.conv.row_bytes;
    if (conv_rb < 0 || (conv_rb > 0 && conv_rb < conv_expected_rb))
        return arg_error("qwen35 gdn: conv row_bytes " + std::to_string(conv_rb) +
                         " is smaller than the row width " + std::to_string(conv_expected_rb));
    const int64_t conv_stride = conv_rb > 0 ? conv_rb : conv_expected_rb;

    // Scratch layout (matches the T4 MixerArgs scratch contract).
    const uint64_t r = static_cast<uint64_t>(args.rows);
    const uint64_t o_qkv = 0;
    const uint64_t o_z = align256(r * static_cast<uint64_t>(C) * 4);
    const uint64_t o_gate = o_z + align256(r * static_cast<uint64_t>(hv) * S * 4);
    const uint64_t o_beta = o_gate + align256(r * static_cast<uint64_t>(hv) * 4);
    const uint64_t o_work = o_beta + align256(r * static_cast<uint64_t>(hv) * 4);
    const uint64_t need = o_work + r * static_cast<uint64_t>(hv) * S * 4;   // last section needs no trailing padding
    if (args.scratch.bytes < need)
        return arg_error("qwen35 gdn: scratch too small (need " + std::to_string(need) + " bytes)");
    uint8_t* base = static_cast<uint8_t*>(args.scratch.data);
    float* qkv = reinterpret_cast<float*>(base + o_qkv);
    float* z = reinterpret_cast<float*>(base + o_z);
    float* gate = reinterpret_cast<float*>(base + o_gate);
    float* beta = reinterpret_cast<float*>(base + o_beta);
    float* o = reinterpret_cast<float*>(base + o_work);

    const cudaStream_t s = static_cast<cudaStream_t>(args.stream.handle);
    const int rows = args.rows;
    const int VD = hv * S;
    Result pr;
    pr = gemm_launch(qkv_w, args.x, H, qkv, C, rows, s, "qkv projection");
    if (!pr.ok()) return pr;
    pr = gemm_launch(z_w, args.x, H, z, VD, rows, s, "z projection");
    if (!pr.ok()) return pr;
    pr = gemm_launch(a_w, args.x, H, gate, hv, rows, s, "a projection");
    if (!pr.ok()) return pr;
    pr = gemm_launch(b_w, args.x, H, beta, hv, rows, s, "b projection");
    if (!pr.ok()) return pr;

    float* history = state + static_cast<size_t>(S) * hv * S;
    ConvArgs ca{qkv, history, static_cast<const uint8_t*>(plan.conv.data), conv_fmt, conv_stride, rows, C};
    gdn_conv_silu_kernel<<<static_cast<unsigned>((C + 255) / 256), 256, 0, s>>>(ca);
    pr = launch_check("conv_silu");
    if (!pr.ok()) return pr;

    const dim3 norm_grid(static_cast<unsigned>(2 * hk), static_cast<unsigned>(rows));
    gdn_qk_l2norm_kernel<<<norm_grid, 32, 0, s>>>(QkNormArgs{qkv, rows, C, hk, S, gdn.eps});
    pr = launch_check("qk_l2norm");
    if (!pr.ok()) return pr;

    const int64_t gh_total = static_cast<int64_t>(rows) * hv;
    gdn_gate_kernel<<<static_cast<unsigned>((gh_total + 255) / 256), 256, 0, s>>>(
        GateArgs{gate, beta, plan.dt_bias, plan.a_log, rows, hv, plan.flags});
    pr = launch_check("gate_beta");
    if (!pr.ok()) return pr;

    gdn_recurrence_kernel<<<static_cast<unsigned>(hv), 128, 0, s>>>(
        RecurrenceArgs{state, qkv, gate, beta, o, rows, C, hk, hv, S, 1.0f / std::sqrt(static_cast<float>(S))});
    pr = launch_check("recurrence");
    if (!pr.ok()) return pr;

    const unsigned norm_blocks = static_cast<unsigned>(static_cast<int64_t>(rows) * hv);
    gdn_out_norm_kernel<<<norm_blocks, 128, 0, s>>>(
        OutNormArgs{o, z, plan.norm_w, rows, hv, S, gdn.eps, plan.flags});
    pr = launch_check("closing_norm");
    if (!pr.ok()) return pr;

    pr = gemm_launch(out_w, o, VD, args.out, H, rows, s, "out projection");
    if (!pr.ok()) return pr;
    return {};
}

// ---- glue kernels ----------------------------------------------------------------------------------------------

struct EmbedArgs {
    const int32_t* tokens;
    const uint16_t* table;
    float* out;
    int rows;
    int cols;
};

__global__ void __launch_bounds__(256) embed_rows_kernel(EmbedArgs a) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(a.rows) * a.cols;
    if (idx >= total) return;
    const int r = static_cast<int>(idx / a.cols);
    const int c = static_cast<int>(idx % a.cols);
    const int32_t tok = a.tokens[r];
    const uint16_t bits = a.table[static_cast<int64_t>(tok) * a.cols + c];
    a.out[idx] = bf16_to_f32_dev(bits);
}

struct NormArgs {
    const float* x;
    const float* w;
    float* out;
    int rows;
    int cols;
    float eps;
};

__global__ void __launch_bounds__(256) rms_norm_kernel(NormArgs a) {
    __shared__ float red[256];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= a.rows) return;
    const float* xr = a.x + static_cast<int64_t>(row) * a.cols;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < a.cols; c += blockDim.x) ss = fmaf(xr[c], xr[c], ss);
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / static_cast<float>(a.cols) + a.eps);
    float* yr = a.out + static_cast<int64_t>(row) * a.cols;
    for (int c = threadIdx.x; c < a.cols; c += blockDim.x) yr[c] = xr[c] * inv * a.w[c];
}

struct AddArgs {
    const float* src;
    float* acc;
    int64_t count;
};

__global__ void __launch_bounds__(256) add_rows_kernel(AddArgs a) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < a.count) a.acc[i] += a.src[i];
}

}  // namespace

// ---- cross-card layer-split hand-off kernels ------------------------------------------------------------------

__global__ void wait_flag_kernel(const volatile uint32_t* flag, uint32_t value) {
    while (*flag < value) {
    }
    __threadfence_system();
}

__global__ void signal_flag_kernel(volatile uint32_t* flag, uint32_t value) {
    __threadfence_system();
    *flag = value;
    __threadfence_system();
}

__global__ void load_mapped_kernel(float* __restrict__ dst, const volatile float* __restrict__ src, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void store_mapped_kernel(volatile float* __restrict__ dst, const float* __restrict__ src, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
    __threadfence_system();
}

// ---- exported extension entry points ---------------------------------------------------------------------------

Result cuda_gdn_step(backend::Device& device, const backend::MixerPlan& plan, const backend::MixerArgs& args,
                     const dense::backend_ext::GdnArgs& gdn) {
    return gdn_forward_impl(device, plan, args, gdn, "step");
}

Result cuda_gdn_chunk(backend::Device& device, const backend::MixerPlan& plan, const backend::MixerArgs& args,
                      const dense::backend_ext::GdnArgs& gdn) {
    return gdn_forward_impl(device, plan, args, gdn, "chunk");
}

Result cuda_embed_rows(backend::Device& /*device*/, const int32_t* tokens_dev, const void* bf16_table, int rows,
                       int cols, float* out, backend::Stream stream) {
    if (rows < 0 || cols < 0) return arg_error("qwen35 dense extension embed_rows: negative rows/cols");
    if (rows == 0) return {};
    if (tokens_dev == nullptr || bf16_table == nullptr || out == nullptr || cols <= 0)
        return arg_error("qwen35 dense extension embed_rows: null/invalid arguments");
    const cudaStream_t s = static_cast<cudaStream_t>(stream.handle);
    const int64_t total = static_cast<int64_t>(rows) * cols;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    embed_rows_kernel<<<blocks, 256, 0, s>>>(
        EmbedArgs{tokens_dev, static_cast<const uint16_t*>(bf16_table), out, rows, cols});
    return launch_check("embed_rows");
}

Result cuda_rms_norm(backend::Device& /*device*/, const float* x, const float* w, float* out, int rows, int cols,
                     float eps, backend::Stream stream) {
    if (rows < 0 || cols < 0) return arg_error("qwen35 dense extension rms_norm: negative rows/cols");
    if (rows == 0) return {};
    if (cols == 0 || x == nullptr || w == nullptr || out == nullptr)
        return arg_error("qwen35 dense extension rms_norm: null/invalid arguments");
    const cudaStream_t s = static_cast<cudaStream_t>(stream.handle);
    rms_norm_kernel<<<static_cast<unsigned>(rows), 256, 0, s>>>(NormArgs{x, w, out, rows, cols, eps});
    return launch_check("rms_norm");
}

Result cuda_add_rows(backend::Device& /*device*/, const float* src, float* acc, int64_t count,
                     backend::Stream stream) {
    if (count < 0) return arg_error("qwen35 dense extension add_rows: negative count");
    if (count == 0) return {};
    if (src == nullptr || acc == nullptr) return arg_error("qwen35 dense extension add_rows: null arguments");
    const cudaStream_t s = static_cast<cudaStream_t>(stream.handle);
    const unsigned blocks = static_cast<unsigned>((count + 255) / 256);
    add_rows_kernel<<<blocks, 256, 0, s>>>(AddArgs{src, acc, count});
    return launch_check("add_rows");
}

Result cuda_load_mapped(backend::Device& /*device*/, float* dst, const float* src_mapped, int64_t count,
                        backend::Stream stream) {
    if (count < 0) return arg_error("qwen35 dense extension load_mapped: negative count");
    if (count == 0) return {};
    if (dst == nullptr || src_mapped == nullptr)
        return arg_error("qwen35 dense extension load_mapped: null arguments");
    const cudaStream_t s = static_cast<cudaStream_t>(stream.handle);
    const unsigned blocks = static_cast<unsigned>((count + 255) / 256);
    load_mapped_kernel<<<blocks, 256, 0, s>>>(dst, reinterpret_cast<const volatile float*>(src_mapped), count);
    return launch_check("load_mapped");
}

Result cuda_store_mapped(backend::Device& /*device*/, float* dst_mapped, const float* src, int64_t count,
                         backend::Stream stream) {
    if (count < 0) return arg_error("qwen35 dense extension store_mapped: negative count");
    if (count == 0) return {};
    if (dst_mapped == nullptr || src == nullptr)
        return arg_error("qwen35 dense extension store_mapped: null arguments");
    const cudaStream_t s = static_cast<cudaStream_t>(stream.handle);
    const unsigned blocks = static_cast<unsigned>((count + 255) / 256);
    store_mapped_kernel<<<blocks, 256, 0, s>>>(reinterpret_cast<volatile float*>(dst_mapped), src, count);
    return launch_check("store_mapped");
}

Result cuda_wait_flag(backend::Device& /*device*/, const uint32_t* flag, uint32_t value, backend::Stream stream) {
    if (flag == nullptr) return arg_error("qwen35 dense extension wait_flag: null flag");
    const cudaStream_t s = static_cast<cudaStream_t>(stream.handle);
    wait_flag_kernel<<<1, 1, 0, s>>>(reinterpret_cast<const volatile uint32_t*>(flag), value);
    return launch_check("wait_flag");
}

Result cuda_signal_flag(backend::Device& /*device*/, uint32_t* flag, uint32_t value, backend::Stream stream) {
    if (flag == nullptr) return arg_error("qwen35 dense extension signal_flag: null flag");
    const cudaStream_t s = static_cast<cudaStream_t>(stream.handle);
    signal_flag_kernel<<<1, 1, 0, s>>>(reinterpret_cast<volatile uint32_t*>(flag), value);
    return launch_check("signal_flag");
}

}  // namespace basalt::models::qwen35::backend_ext::detail
