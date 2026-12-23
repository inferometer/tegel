// src/models/qwen4exp/backend_ext_kernels.cu - portable CUDA kernels for the Qwen4 old-GPU extension (Phase 1).
//
// Plain sm_60+ compatible CUDA (no tensor-core intrinsics, no TMA/clusters/cp.async, no architecture-specific
// conversions): matrix products go through backend_ext_gemm.cu, the kernels here do the steps between them, and every
// launch is a pure enqueue on the caller's stream (capture-safe; no allocation, no synchronization, no host
// readback).  The QSA entries in the op table are implemented in backend_ext_qsa.cu.
#include "basalt/models/qwen4exp/backend_ext.hpp"

#include "backend/common/expert_math.hpp"
#include "models/qwen4exp/backend_ext_gemm.hpp"
#include "models/qwen4exp/backend_ext_prompt.hpp"
#include "models/qwen4exp/backend_ext_internal.hpp"
#include "models/qwen4exp/backend_ext_matrix.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace basalt::models::qwen4exp::backend_ext {
namespace {

using math::QuantFormat;
using detail::MatView;
using backend::Result;

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kPleMaxHc = 16;

Result err(const std::string& msg) { return backend::error("qwen4exp extension: " + msg); }
Result refused(const std::string& msg) { return backend::refused("qwen4exp extension: " + msg); }

Result launch_check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return {};
    return err(std::string(what) + ": " + cudaGetErrorString(e));
}

bool valid_eps(float eps) { return std::isfinite(eps) && eps >= 0.0f; }

bool view_of(const backend::WeightPlan& plan, MatView& out, const char* what, Result& failure) {
    std::string why;
    if (detail::make_plan_view(plan, out, why, what)) return true;
    failure = refused(why);
    return false;
}

/// Block-wide sum for a 256-thread block; returns the total on every thread.  The final eight warp sums are added
/// by thread 0 in a fixed order (no masked shuffle out of range; all 32 lanes of each warp take part in the first
/// reduction).
__device__ __forceinline__ float block_sum_256(float v) {
    __shared__ float s[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    if (lane == 0) s[warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) total += s[w];
        s[0] = total;
    }
    __syncthreads();
    const float total = s[0];
    __syncthreads();
    return total;
}

__device__ __forceinline__ float flat_elem(MatView m, int64_t idx) {
    const int64_t r = idx / m.cols;
    const int64_t c = idx - r * m.cols;
    return math::load_elem(m.data + r * m.row_bytes, m.fmt, c);
}

/// Block-uniform check that a launch grid fits; returns false with an error on overflow.
bool grid_blocks(int64_t total, int threads, unsigned& blocks, Result& failure, const char* what) {
    if (total < 0) {
        failure = err(std::string(what) + ": negative element count");
        return false;
    }
    const int64_t per = std::max(1, threads);
    const int64_t n = (total + per - 1) / per;
    if (n > std::numeric_limits<unsigned>::max()) {
        failure = err(std::string(what) + ": launch would exceed CUDA grid dimension");
        return false;
    }
    blocks = static_cast<unsigned>(n);
    return true;
}

// ---- linear ---------------------------------------------------------------------------------------------------

Result linear_op(backend::Device&, const LinearPlan& plan, const LinearArgs& args) {
    MatView w;
    Result e;
    if (!view_of(plan.weight, w, "linear weight", e)) return e;
    if (plan.in_cols != w.cols || plan.out_rows != w.rows)
        return err("linear: LinearPlan in_cols/out_rows do not match the weight shape");
    if (args.rows < 0) return err("linear: negative rows");
    if (args.rows == 0) return {};
    if (args.x == nullptr || args.out == nullptr) return err("linear: null x/out");
    return cuda::gemm(static_cast<cudaStream_t>(args.stream.handle), w, args.x, args.out, args.rows, "linear");
}

// ---- rms_norm / add_rows / rope -------------------------------------------------------------------------------

__global__ void rms_norm_kernel(const float* x, const float* gamma, float* out, int64_t cols, float eps) {
    const int64_t r = blockIdx.x;
    const float* xr = x + r * cols;
    float* yr = out + r * cols;
    float part = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) part += xr[c] * xr[c];
    const float ss = block_sum_256(part);
    const float inv = math::rsqrt_f32(ss / static_cast<float>(cols) + eps);
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) yr[c] = (inv * xr[c]) * gamma[c];
}

Result rms_norm_op(backend::Device&, const RmsNormArgs& args) {
    if (args.rows < 0) return err("rms_norm: negative rows");
    if (args.cols <= 0) return err("rms_norm: cols must be positive");
    if (!valid_eps(args.eps)) return err("rms_norm: eps must be finite and non-negative");
    if (args.rows == 0) return {};
    if (args.x == nullptr || args.gamma == nullptr || args.out == nullptr)
        return err("rms_norm: null x/gamma/out");
    if (args.cols > std::numeric_limits<int>::max()) return err("rms_norm: cols overflow");
    Result e;
    unsigned blocks = 0;
    if (!grid_blocks(args.rows, 1, blocks, e, "rms_norm")) return e;
    const int64_t cols64 = args.cols;
    rms_norm_kernel<<<blocks, kThreads, 0, static_cast<cudaStream_t>(args.stream.handle)>>>(
        args.x, args.gamma, args.out, cols64, args.eps);
    return launch_check("rms_norm");
}

__global__ void add_rows_kernel(const float* src, float* acc, int64_t count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) acc[i] += src[i];
}

Result add_rows_op(backend::Device&, const AddRowsArgs& args) {
    if (args.count < 0) return err("add_rows: negative count");
    if (args.count == 0) return {};
    if (args.src == nullptr || args.acc == nullptr) return err("add_rows: null src/acc");
    Result e;
    unsigned blocks = 0;
    if (!grid_blocks(args.count, kThreads, blocks, e, "add_rows")) return e;
    add_rows_kernel<<<blocks, kThreads, 0, static_cast<cudaStream_t>(args.stream.handle)>>>(args.src, args.acc,
                                                                                             args.count);
    return launch_check("add_rows");
}

__global__ void rope_kernel(float* x, const int32_t* pos, const float* cos_tab, const float* sin_tab, int head_dim,
                            int n_rot, int64_t total_pairs) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total_pairs) return;
    const int half = n_rot / 2;
    const int64_t r = i / half;
    const int pair = static_cast<int>(i - r * half);
    const int p = pos[r];
    float* row = x + r * head_dim;
    const float a = row[pair];
    const float b = row[pair + half];
    const float c = cos_tab[static_cast<int64_t>(p) * half + pair];
    const float s = sin_tab[static_cast<int64_t>(p) * half + pair];
    row[pair] = a * c - b * s;
    row[pair + half] = a * s + b * c;
}

Result rope_op(backend::Device&, const RopeArgs& args) {
    if (args.rows < 0) return err("rope: negative rows");
    if (args.head_dim <= 0) return err("rope: head_dim must be positive");
    if (args.n_rot <= 0 || (args.n_rot & 1) != 0 || args.n_rot > args.head_dim)
        return err("rope: n_rot must be positive, even and <= head_dim");
    if (args.rows == 0) return {};
    if (args.x == nullptr || args.pos_dev == nullptr || args.cos_tab == nullptr || args.sin_tab == nullptr)
        return err("rope: null x/pos/cos/sin");
    const int64_t total = static_cast<int64_t>(args.rows) * (args.n_rot / 2);
    Result e;
    unsigned blocks = 0;
    if (!grid_blocks(total, kThreads, blocks, e, "rope")) return e;
    rope_kernel<<<blocks, kThreads, 0, static_cast<cudaStream_t>(args.stream.handle)>>>(
        args.x, args.pos_dev, args.cos_tab, args.sin_tab, args.head_dim, args.n_rot, total);
    return launch_check("rope");
}

// ---- hyper-connections ----------------------------------------------------------------------------------------

__global__ void hc_write_kernel(float* R, const float* bo, const float* inj, int64_t rows, int64_t hc, int64_t n_embd) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = rows * hc * n_embd;
    if (i >= total) return;
    const int64_t d = i % n_embd;
    const int64_t tc = i / n_embd;
    const int64_t c = tc % hc;
    const int64_t t = tc / hc;
    const float gw = 2.0f * math::sigmoid(inj[t * hc + c] / static_cast<float>(hc));
    R[i] += bo[t * n_embd + d] * gw;
}

Result hc_write_op(backend::Device&, const HcWriteArgs& args) {
    if (args.rows < 0) return err("hc_write: negative rows");
    if (args.hc <= 0 || args.n_embd <= 0) return err("hc_write: invalid hc/n_embd");
    if (args.rows == 0) return {};
    if (args.R == nullptr || args.bo == nullptr || args.inj == nullptr)
        return err("hc_write: null R/bo/inj");
    Result e;
    unsigned blocks = 0;
    if (!grid_blocks(static_cast<int64_t>(args.rows) * args.hc * args.n_embd, kThreads, blocks, e, "hc_write")) return e;
    hc_write_kernel<<<blocks, kThreads, 0, static_cast<cudaStream_t>(args.stream.handle)>>>(
        args.R, args.bo, args.inj, args.rows, args.hc, args.n_embd);
    return launch_check("hc_write");
}

struct HcNormKernelArgs {
    MatView norm;
    float* R;
    const float* bo_prev;
    const float* inj_prev;
    bool apply;
    float* rs;
    int64_t hc, n_embd, D;
    float eps;
};

__global__ void hc_norm_kernel(HcNormKernelArgs a) {
    const int64_t t = blockIdx.x;
    const int64_t c = blockIdx.y;
    const float gw = a.apply ? 2.0f * math::sigmoid(a.inj_prev[t * a.hc + c] / static_cast<float>(a.hc)) : 0.0f;
    float* rt = a.R + t * a.D + c * a.n_embd;
    const float* bot = a.apply ? a.bo_prev + t * a.n_embd : nullptr;
    float part = 0.0f;
    for (int64_t d = threadIdx.x; d < a.n_embd; d += blockDim.x) {
        const float rv = a.apply ? fmaf(bot[d], gw, rt[d]) : rt[d];
        if (a.apply) rt[d] = rv;
        part += rv * rv;
    }
    const float ss = block_sum_256(part);
    const float rs = math::rsqrt_f32(ss / static_cast<float>(a.n_embd) + a.eps);
    if (threadIdx.x == 0) a.rs[t * a.hc + c] = rs;
}

/// xn[t][c][d] = R[t][c][d] * norm[c][d] * rs[t][c].
__global__ void hc_scale_kernel(MatView norm, const float* R, const float* rs, float* xn, int64_t hc, int64_t n_embd,
                                int64_t total) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t D = hc * n_embd;
    const int64_t t = i / D;
    const int64_t idx = i - t * D;
    xn[i] = R[i] * flat_elem(norm, idx) * rs[t * hc + idx / n_embd];
}

__global__ void hc_lo_kernel(float* lo, float inv_hc, int64_t total) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) lo[i] = math::silu(lo[i] * inv_hc);
}

/// mixed[t][d] = sum_c xn[t][c][d] * sigmoid(up[t][c][d]) / hc.
__global__ void hc_mix_kernel(const float* xn, const float* up, float* mixed, int64_t hc, int64_t n_embd, float inv_hc,
                              int64_t total) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t t = i / n_embd;
    const int64_t d = i - t * n_embd;
    float s = 0.0f;
    for (int64_t c = 0; c < hc; ++c) {
        const int64_t at = (t * hc + c) * n_embd + d;
        s += xn[at] * math::sigmoid(up[at]);
    }
    mixed[i] = s * inv_hc;
}

Result hc_read_op(backend::Device&, const HcPlan& plan, const HcReadArgs& args) {
    if (plan.hc <= 0 || plan.n_embd <= 0 || plan.hc_lr <= 0) return err("hc_read: invalid hc/n_embd/hc_lr");
    if (!valid_eps(plan.eps)) return err("hc_read: eps must be finite and non-negative");
    MatView norm, down, up, inject;
    Result e;
    if (!view_of(plan.norm, norm, "hc norm weight", e)) return e;
    if (!view_of(plan.down, down, "hc down weight", e)) return e;
    if (!view_of(plan.up, up, "hc up weight", e)) return e;
    const bool has_inject = plan.inject.data != nullptr || plan.inject.source_fmt != QuantFormat::Unknown ||
                            plan.inject.device_fmt != QuantFormat::Unknown || plan.inject.rows != 0 ||
                            plan.inject.cols != 0;
    if (has_inject && !view_of(plan.inject, inject, "hc inject weight", e)) return e;
    const int64_t hc = plan.hc, N = plan.n_embd, LR = plan.hc_lr, D = hc * N;
    if (norm.rows * norm.cols != D) return err("hc_read: norm must hold hc*n_embd elements");
    if (down.rows != LR || down.cols != D) return err("hc_read: down shape must be [hc_lr][hc*n_embd]");
    if (up.rows != D || up.cols != LR) return err("hc_read: up shape must be [hc*n_embd][hc_lr]");
    if (has_inject) {
        if (inject.rows != hc || inject.cols != D) return err("hc_read: inject shape must be [hc][hc*n_embd]");
    } else if (args.inject_out != nullptr) {
        return err("hc_read: inject_out requested but plan has no inject weights");
    }
    if (args.rows < 0) return err("hc_read: negative rows");
    if (args.rows == 0) return {};
    if (args.R == nullptr || args.mixed == nullptr || args.lo == nullptr || args.rs == nullptr)
        return err("hc_read: null R/mixed/lo/rs");
    if (args.apply && (args.bo_prev == nullptr || args.inj_prev == nullptr))
        return err("hc_read: apply needs bo_prev and inj_prev");
    if (args.rows > 2147483647LL || hc > 65535) return err("hc_read: rows/hc exceed grid limits");
    const uint64_t need = hc_scratch_bytes(args.rows, hc, N);
    if (args.scratch.data == nullptr || args.scratch.bytes < need)
        return err("hc_read: scratch too small/absent (needs " + std::to_string(need) + " bytes)");
    const int64_t rows = args.rows;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    float* xn = static_cast<float*>(args.scratch.data);
    float* upv = xn + rows * D;
    unsigned scale_blocks = 0, lo_blocks = 0, mix_blocks = 0;
    if (!grid_blocks(rows * D, kThreads, scale_blocks, e, "hc_read scale")) return e;
    if (!grid_blocks(rows * LR, kThreads, lo_blocks, e, "hc_read lo")) return e;
    if (!grid_blocks(rows * N, kThreads, mix_blocks, e, "hc_read mix")) return e;

    cudaStream_t stream = static_cast<cudaStream_t>(args.stream.handle);
    HcNormKernelArgs na{norm, args.R, args.bo_prev, args.inj_prev, args.apply, args.rs, hc, N, D, plan.eps};
    hc_norm_kernel<<<dim3(static_cast<unsigned>(rows), static_cast<unsigned>(hc)), kThreads, 0, stream>>>(na);
    hc_scale_kernel<<<scale_blocks, kThreads, 0, stream>>>(norm, args.R, args.rs, xn, hc, N, rows * D);
    if (Result r = launch_check("hc_read norm"); !r.ok()) return r;
    if (Result r = cuda::gemm(stream, down, xn, args.lo, rows, "hc_read down"); !r.ok()) return r;
    if (has_inject && args.inject_out != nullptr)
        if (Result r = cuda::gemm(stream, inject, xn, args.inject_out, rows, "hc_read inject"); !r.ok()) return r;
    hc_lo_kernel<<<lo_blocks, kThreads, 0, stream>>>(args.lo, inv_hc, rows * LR);
    if (Result r = cuda::gemm(stream, up, args.lo, upv, rows, "hc_read up"); !r.ok()) return r;
    hc_mix_kernel<<<mix_blocks, kThreads, 0, stream>>>(xn, upv, args.mixed, hc, N, inv_hc, rows * N);
    return launch_check("hc_read mix");
}

// ---- Qwen4 GDN ------------------------------------------------------------------------------------------------

constexpr int64_t kMaxConvKernel = 8;
constexpr int64_t kMaxGdnState = 256;   ///< the recurrence holds 34 rows of it in shared memory

/// Per channel over the rows in order: h = silu(conv(history, raw)); the history advances.  In place on qkv.
__global__ void gdn_conv_kernel(MatView conv, float* qkv, float* hist, int64_t rows, int64_t C, int64_t K) {
    const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int64_t H = K - 1;
    const uint8_t* cw = conv.data + c * conv.row_bytes;
    float w[kMaxConvKernel], h[kMaxConvKernel];
    for (int64_t k = 0; k < K; ++k) w[k] = math::load_elem(cw, conv.fmt, k);
    for (int64_t k = 0; k < H; ++k) h[k] = hist[c * H + k];
    for (int64_t t = 0; t < rows; ++t) {
        const float raw = qkv[t * C + c];
        float sum = 0.0f;
        for (int64_t k = 0; k < H; ++k) sum = fmaf(h[k], w[k], sum);
        sum = fmaf(raw, w[H], sum);
        for (int64_t k = 0; k + 1 < H; ++k) h[k] = h[k + 1];
        h[H - 1] = raw;
        qkv[t * C + c] = math::silu(sum);
    }
    for (int64_t k = 0; k < H; ++k) hist[c * H + k] = h[k];
}

/// L2 norm of the q and k heads, one warp per (row, head).
__global__ void gdn_qk_norm_kernel(float* qkv, int64_t C, int64_t S, int64_t heads, int64_t total, float eps) {
    const int64_t item = static_cast<int64_t>(blockIdx.x) * kWarps + (threadIdx.x >> 5);
    if (item >= total) return;
    const int lane = threadIdx.x & 31;
    const int64_t t = item / heads;
    float* base = qkv + t * C + (item - t * heads) * S;
    float part = 0.0f;
    for (int64_t j = lane; j < S; j += 32) part += base[j] * base[j];
    for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xFFFFFFFFu, part, off);
    const float inv = math::rsqrt_f32(__shfl_sync(0xFFFFFFFFu, part, 0) + eps);
    for (int64_t j = lane; j < S; j += 32) base[j] *= inv;
}

struct GdnRecurrenceArgs {
    const float* qkv;
    const float* alpha;
    const float* beta;
    const float* dt_bias;
    const float* ssm_a;
    float* state;
    float* y;
    int64_t rows, C, HK, HV, S;
};

constexpr int kGdnColumns = 32;   ///< state columns of a block

/// One block per 32 state columns of a value head, one thread per column; the rows run in order.  The columns are
/// independent, so a block holds its own in shared memory for all the rows.
__global__ void gdn_recurrence_kernel(GdnRecurrenceArgs a) {
    extern __shared__ float smem[];
    const int64_t hh = blockIdx.y;
    const int c = threadIdx.x;
    const int j = static_cast<int>(blockIdx.x) * kGdnColumns + c;
    const int S = static_cast<int>(a.S);
    const int64_t HK = a.HK, HV = a.HV, kh = hh % HK, step = HV * a.S;
    float* s_q = smem;
    float* s_k = smem + S;
    float* st = smem + 2 * S + c;   // [S][kGdnColumns]
    float* col = a.state + hh * S + j;
    const bool live = j < S;
    const float inv_sqrt_s = math::rsqrt_f32(static_cast<float>(S));
    if (live)
        for (int r = 0; r < S; ++r) st[r * kGdnColumns] = col[r * step];
    for (int64_t t = 0; t < a.rows; ++t) {
        const float* row = a.qkv + t * a.C;
        for (int r = c; r < S; r += kGdnColumns) {
            s_q[r] = row[kh * S + r];
            s_k[r] = row[(HK + kh) * S + r];
        }
        __syncthreads();
        if (live) {
            const float v = row[(2 * HK + hh) * S + j];
            const float gate = math::softplus(a.alpha[t * HV + hh] + a.dt_bias[hh]) * a.ssm_a[hh];
            const float decay = math::exp_f32(gate);
            const float be = math::sigmoid(a.beta[t * HV + hh]);
            float sk = 0.0f;
#pragma unroll 8
            for (int r = 0; r < S; ++r) sk = fmaf(st[r * kGdnColumns], s_k[r], sk);
            const float delta = (v - decay * sk) * be;
            float osum = 0.0f;
#pragma unroll 8
            for (int r = 0; r < S; ++r) {
                const float ns = fmaf(decay, st[r * kGdnColumns], s_k[r] * delta);
                st[r * kGdnColumns] = ns;
                osum = fmaf(ns, s_q[r], osum);
            }
            a.y[(t * HV + hh) * S + j] = osum * inv_sqrt_s;
        }
        __syncthreads();
    }
    if (live)
        for (int r = 0; r < S; ++r) col[r * step] = st[r * kGdnColumns];
}

/// y = rms_norm(y head) * norm_w * act(z), one warp per (row, value head).
__global__ void gdn_close_kernel(float* y, const float* z, const float* norm_w, int64_t S, int64_t total, bool gate_silu,
                                 float eps) {
    const int64_t item = static_cast<int64_t>(blockIdx.x) * kWarps + (threadIdx.x >> 5);
    if (item >= total) return;
    const int lane = threadIdx.x & 31;
    float* yh = y + item * S;
    const float* zh = z + item * S;
    float part = 0.0f;
    for (int64_t j = lane; j < S; j += 32) part += yh[j] * yh[j];
    for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xFFFFFFFFu, part, off);
    const float scale = math::rsqrt_f32(__shfl_sync(0xFFFFFFFFu, part, 0) / static_cast<float>(S) + eps);
    for (int64_t j = lane; j < S; j += 32) {
        const float act = gate_silu ? math::silu(zh[j]) : math::sigmoid(zh[j]);
        yh[j] = ((yh[j] * scale) * norm_w[j]) * act;
    }
}

Result gdn_forward(backend::Device&, const GdnPlan& plan, const GdnArgs& args) {
    if (plan.n_embd <= 0 || plan.conv_channels <= 0 || plan.k_heads <= 0 || plan.v_heads <= 0 ||
        plan.state_size <= 0 || plan.state_size > kMaxGdnState || plan.conv_kernel < 2 || plan.conv_kernel > kMaxConvKernel)
        return err("gdn: invalid geometry");
    if (plan.v_heads % plan.k_heads != 0) return err("gdn: v_heads must be a multiple of k_heads");
    const int64_t S = plan.state_size, HK = plan.k_heads, HV = plan.v_heads;
    const int64_t V = HV * S, C = plan.conv_channels, K = plan.conv_kernel;
    if (C != (2 * HK + HV) * S) return err("gdn: conv_channels != (2*k_heads + v_heads)*state_size");
    if (!valid_eps(plan.eps)) return err("gdn: eps must be finite and non-negative");
    MatView qkv, gate, out, alpha, beta, conv;
    Result e;
    if (!view_of(plan.qkv, qkv, "gdn qkv", e)) return e;
    if (!view_of(plan.gate, gate, "gdn gate", e)) return e;
    if (!view_of(plan.out, out, "gdn out", e)) return e;
    if (!view_of(plan.alpha, alpha, "gdn alpha", e)) return e;
    if (!view_of(plan.beta, beta, "gdn beta", e)) return e;
    if (!view_of(plan.conv, conv, "gdn conv", e)) return e;
    if (qkv.rows != C || qkv.cols != plan.n_embd) return err("gdn: qkv shape mismatch");
    if (gate.rows != V || gate.cols != plan.n_embd) return err("gdn: gate shape mismatch");
    if (out.rows != plan.n_embd || out.cols != V) return err("gdn: out shape mismatch");
    if (alpha.rows != HV || alpha.cols != plan.n_embd || beta.rows != HV || beta.cols != plan.n_embd)
        return err("gdn: alpha/beta shape mismatch");
    if (conv.rows != C || conv.cols != K) return err("gdn: conv shape mismatch");
    if (plan.norm_w == nullptr || plan.dt_bias == nullptr || plan.ssm_a == nullptr)
        return err("gdn: null norm_w/dt_bias/ssm_a");
    if (args.rows < 0) return err("gdn: negative rows");
    if (args.rows == 0) return {};
    if (args.x == nullptr || args.out == nullptr || args.state == nullptr)
        return err("gdn: null x/out/state");
    const uint64_t need = gdn_scratch_bytes(args.rows, C, HV, S);
    if (args.scratch.data == nullptr || args.scratch.bytes < need)
        return err("gdn: scratch too small/absent (needs " + std::to_string(need) + " bytes)");
    const int64_t rows = args.rows;
    cudaStream_t stream = static_cast<cudaStream_t>(args.stream.handle);
    float* qkv_buf = static_cast<float*>(args.scratch.data);
    float* z_buf = qkv_buf + rows * C;
    float* y_buf = z_buf + rows * V;
    float* alpha_buf = y_buf + rows * V;
    float* beta_buf = alpha_buf + rows * HV;
    if (Result r = cuda::gemm(stream, qkv, args.x, qkv_buf, rows, "gdn qkv"); !r.ok()) return r;
    if (Result r = cuda::gemm(stream, gate, args.x, z_buf, rows, "gdn gate"); !r.ok()) return r;
    if (Result r = cuda::gemm(stream, alpha, args.x, alpha_buf, rows, "gdn alpha"); !r.ok()) return r;
    if (Result r = cuda::gemm(stream, beta, args.x, beta_buf, rows, "gdn beta"); !r.ok()) return r;
    unsigned conv_blocks = 0, norm_blocks = 0, close_blocks = 0;
    if (!grid_blocks(C, kThreads, conv_blocks, e, "gdn conv")) return e;
    if (!grid_blocks(rows * 2 * HK, kWarps, norm_blocks, e, "gdn norm")) return e;
    if (!grid_blocks(rows * HV, kWarps, close_blocks, e, "gdn close")) return e;
    gdn_conv_kernel<<<conv_blocks, kThreads, 0, stream>>>(conv, qkv_buf, args.state + S * HV * S, rows, C, K);
    gdn_qk_norm_kernel<<<norm_blocks, kThreads, 0, stream>>>(qkv_buf, C, S, 2 * HK, rows * 2 * HK, plan.eps);
    GdnRecurrenceArgs ra{qkv_buf, alpha_buf, beta_buf, plan.dt_bias, plan.ssm_a, args.state, y_buf, rows, C, HK, HV, S};
    const dim3 grid(static_cast<unsigned>((S + kGdnColumns - 1) / kGdnColumns), static_cast<unsigned>(HV));
    gdn_recurrence_kernel<<<grid, kGdnColumns, static_cast<size_t>((2 + kGdnColumns) * S) * sizeof(float), stream>>>(ra);
    gdn_close_kernel<<<close_blocks, kThreads, 0, stream>>>(y_buf, z_buf, plan.norm_w, S, rows * HV, plan.gate_silu,
                                                            plan.eps);
    if (Result r = launch_check("gdn"); !r.ok()) return r;
    return cuda::gemm(stream, out, y_buf, args.out, rows, "gdn out");
}

Result gdn_step_op(backend::Device& d, const GdnPlan& plan, const GdnArgs& args) { return gdn_forward(d, plan, args); }
Result gdn_chunk_op(backend::Device& d, const GdnPlan& plan, const GdnArgs& args) { return gdn_forward(d, plan, args); }

// ---- PLE ------------------------------------------------------------------------------------------------------

struct PleKernelArgs {
    MatView conv;
    float* key_rows;          ///< [rows][D] key projection
    const float* value_rows;  ///< [rows][n_embd] value projection
    const float* norm_key;
    const float* norm_query;
    const float* norm_conv;
    float* R;
    float* hist_rows;
    float* scratch;
    int64_t rows, hc, n_embd, D, conv_kernel, dilation, hist_count;
};

__global__ void ple_kernel(PleKernelArgs a) {
    const int tid = threadIdx.x;
    const int64_t N = a.n_embd, D = a.D, K = a.conv_kernel, H = a.hist_count, HC = a.hc;
    const float eps = 1e-6f;
    const float inv_sqrt_n = math::rsqrt_f32(static_cast<float>(N));
    float* query_buf = a.scratch;
    float* gated_buf = query_buf + D;
    float* normalized_buf = gated_buf + D;
    __shared__ float s_gate[kPleMaxHc];

    for (int64_t t = 0; t < a.rows; ++t) {
        float* key_buf = a.key_rows + t * D;
        const float* value_buf = a.value_rows + t * N;
        float* hidden = a.R + t * D;
        // query_buf = grouped_norm(hidden, norm_query) (copy hidden first).
        for (int64_t i = tid; i < D; i += blockDim.x) query_buf[i] = hidden[i];
        __syncthreads();
        // grouped_norm of key_buf and query_buf, one block reduction per stream.
        for (int64_t c = 0; c < HC; ++c) {
            float part = 0.0f;
            for (int64_t d = tid; d < N; d += blockDim.x) {
                const float kv = key_buf[c * N + d];
                part += kv * kv;
            }
            float ss = block_sum_256(part);
            float scale = math::rsqrt_f32(ss / static_cast<float>(N) + eps);
            for (int64_t d = tid; d < N; d += blockDim.x)
                key_buf[c * N + d] = (scale * key_buf[c * N + d]) * a.norm_key[c * N + d];
            __syncthreads();
            part = 0.0f;
            for (int64_t d = tid; d < N; d += blockDim.x) {
                const float qv = query_buf[c * N + d];
                part += qv * qv;
            }
            ss = block_sum_256(part);
            scale = math::rsqrt_f32(ss / static_cast<float>(N) + eps);
            for (int64_t d = tid; d < N; d += blockDim.x)
                query_buf[c * N + d] = (scale * query_buf[c * N + d]) * a.norm_query[c * N + d];
            __syncthreads();
        }
        // gate[c] = sigmoid(sign(s) * sqrt(max(|s|, 1e-6))), s = (key . query) / sqrt(N).
        for (int64_t c = 0; c < HC; ++c) {
            float part = 0.0f;
            for (int64_t d = tid; d < N; d += blockDim.x)
                part = fmaf(key_buf[c * N + d], query_buf[c * N + d], part);
            const float sum = block_sum_256(part);
            if (tid == 0) {
                const float s = sum * inv_sqrt_n;
                const float mag = math::sqrt_f32(fabsf(s) > 1e-6f ? fabsf(s) : 1e-6f);
                const float sign = s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
                s_gate[c] = math::sigmoid(sign * mag);
            }
            __syncthreads();
        }
        for (int64_t idx = tid; idx < D; idx += blockDim.x) {
            const int64_t c = idx / N;
            gated_buf[idx] = value_buf[idx - c * N] * s_gate[c];
        }
        __syncthreads();
        // normalized = grouped_norm(gated, norm_conv).
        for (int64_t c = 0; c < HC; ++c) {
            float part = 0.0f;
            for (int64_t d = tid; d < N; d += blockDim.x) {
                const float gv = gated_buf[c * N + d];
                part += gv * gv;
            }
            const float ss = block_sum_256(part);
            const float scale = math::rsqrt_f32(ss / static_cast<float>(N) + eps);
            for (int64_t d = tid; d < N; d += blockDim.x)
                normalized_buf[c * N + d] = (scale * gated_buf[c * N + d]) * a.norm_conv[c * N + d];
            __syncthreads();
        }
        // conv + residual + history advance per channel.
        for (int64_t ch = tid; ch < D; ch += blockDim.x) {
            const uint8_t* cw = a.conv.data + ch * a.conv.row_bytes;
            float sum = 0.0f;
            float* hist = a.hist_rows + ch * H;
            for (int64_t k = 0; k < K - 1; ++k)
                sum = fmaf(hist[k * a.dilation], math::load_elem(cw, a.conv.fmt, k), sum);
            const float norm_c = normalized_buf[ch];
            sum = fmaf(norm_c, math::load_elem(cw, a.conv.fmt, K - 1), sum);
            hidden[ch] = hidden[ch] + (gated_buf[ch] + math::silu(sum));
            for (int64_t r = 0; r + 1 < H; ++r) hist[r] = hist[r + 1];
            hist[H - 1] = norm_c;
        }
        __syncthreads();
    }
}

Result ple_block_op(backend::Device&, const PlePlan& plan, const PleArgs& args) {
    if (plan.hc <= 0 || plan.n_embd <= 0 || plan.conv_kernel < 2 || plan.dilation <= 0)
        return err("ple_block: invalid hc/n_embd/conv_kernel/dilation");
    if (plan.hc > kPleMaxHc) return err("ple_block: hc exceeds the portable kernel limit (16)");
    const int64_t dilation = plan.dilation;
    if (plan.history_rows < 0) return err("ple_block: negative history_rows");
    const int64_t hist_count = plan.history_rows > 0 ? plan.history_rows : (plan.conv_kernel - 1) * dilation;
    if (hist_count != (plan.conv_kernel - 1) * dilation)
        return err("ple_block: history_rows must equal (conv_kernel-1)*dilation");
    const int64_t HC = plan.hc, N = plan.n_embd, D = HC * N, K = plan.conv_kernel;
    MatView key, value, conv;
    Result e;
    if (!view_of(plan.key, key, "ple key", e)) return e;
    if (!view_of(plan.value, value, "ple value", e)) return e;
    if (!view_of(plan.conv, conv, "ple conv", e)) return e;
    if (key.rows != D || key.cols != N) return err("ple_block: key shape must be [hc*n_embd][n_embd]");
    if (value.rows != N || value.cols != N) return err("ple_block: value shape must be [n_embd][n_embd]");
    if (conv.rows != D || conv.cols != K) return err("ple_block: conv shape must be [hc*n_embd][conv_kernel]");
    if (plan.norm_key == nullptr || plan.norm_query == nullptr || plan.norm_conv == nullptr)
        return err("ple_block: null norm pointers");
    if (args.rows < 0) return err("ple_block: negative rows");
    if (args.rows == 0) return {};
    if (args.emb == nullptr || args.R == nullptr || args.hist_rows == nullptr)
        return err("ple_block: null emb/R/hist_rows");
    const uint64_t need = ple_scratch_bytes(args.rows, HC, N);
    if (args.scratch.data == nullptr || args.scratch.bytes < need)
        return err("ple_block: scratch too small/absent (needs " + std::to_string(need) + " bytes)");
    cudaStream_t stream = static_cast<cudaStream_t>(args.stream.handle);
    const int64_t rows = args.rows;
    float* key_rows = static_cast<float*>(args.scratch.data);
    float* value_rows = key_rows + rows * D;
    if (Result r = cuda::gemm(stream, key, args.emb, key_rows, rows, "ple key"); !r.ok()) return r;
    if (Result r = cuda::gemm(stream, value, args.emb, value_rows, rows, "ple value"); !r.ok()) return r;
    PleKernelArgs ka{conv,   key_rows,       value_rows,        plan.norm_key, plan.norm_query, plan.norm_conv,
                     args.R, args.hist_rows, value_rows + rows * N, rows,      HC,              N,
                     D,      K,              dilation,          hist_count};
    ple_kernel<<<1, kThreads, 0, static_cast<cudaStream_t>(args.stream.handle)>>>(ka);
    return launch_check("ple_block");
}

// ---- gated shared expert -------------------------------------------------------------------------------------

__global__ void swiglu_kernel(float* gate, const float* up, int64_t total) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) gate[i] = math::silu(gate[i]) * up[i];
}

__global__ void row_gate_kernel(float* y, const float* g, int64_t n_embd, int64_t total) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) y[i] *= math::sigmoid(g[i / n_embd]);
}

Result shared_expert_gated_op(backend::Device&, const SharedExpertGatedPlan& plan,
                              const SharedExpertGatedArgs& args) {
    if (plan.n_embd <= 0 || plan.n_ff <= 0) return err("shared_expert_gated: invalid n_embd/n_ff");
    MatView gate, up, down, gv;
    Result e;
    if (!view_of(plan.gate, gate, "shared gate", e)) return e;
    if (!view_of(plan.up, up, "shared up", e)) return e;
    if (!view_of(plan.down, down, "shared down", e)) return e;
    if (!view_of(plan.gate_vec, gv, "shared gate_vec", e)) return e;
    if (gate.rows != plan.n_ff || gate.cols != plan.n_embd) return err("shared_expert_gated: gate shape mismatch");
    if (up.rows != plan.n_ff || up.cols != plan.n_embd) return err("shared_expert_gated: up shape mismatch");
    if (down.rows != plan.n_embd || down.cols != plan.n_ff) return err("shared_expert_gated: down shape mismatch");
    if (gv.rows * gv.cols != plan.n_embd) return err("shared_expert_gated: gate_vec must hold n_embd elements");
    if (args.rows < 0) return err("shared_expert_gated: negative rows");
    if (args.rows == 0) return {};
    if (args.x == nullptr || args.out == nullptr) return err("shared_expert_gated: null x/out");
    const uint64_t need = shared_expert_scratch_bytes(args.rows, plan.n_ff);
    if (args.scratch.data == nullptr || args.scratch.bytes < need)
        return err("shared_expert_gated: scratch too small/absent (needs " + std::to_string(need) + " bytes)");
    // The gate vector may be stored [1][n_embd] or [n_embd][1]; one contiguous row either way.
    if (gv.rows != 1) {
        if (math::block_elems(gv.fmt) != 1 || gv.row_bytes != math::block_bytes(gv.fmt) * gv.cols)
            return err("shared_expert_gated: gate_vec is not one contiguous row");
        gv.row_bytes *= gv.rows;
        gv.cols *= gv.rows;
        gv.rows = 1;
    }
    const int64_t rows = args.rows, F = plan.n_ff, N = plan.n_embd;
    cudaStream_t stream = static_cast<cudaStream_t>(args.stream.handle);
    float* h = static_cast<float*>(args.scratch.data);
    float* u = h + rows * F;
    float* g = u + rows * F;
    unsigned act_blocks = 0, out_blocks = 0;
    if (!grid_blocks(rows * F, kThreads, act_blocks, e, "shared_expert_gated")) return e;
    if (!grid_blocks(rows * N, kThreads, out_blocks, e, "shared_expert_gated")) return e;
    if (Result r = cuda::gemm(stream, gate, args.x, h, rows, "shared gate"); !r.ok()) return r;
    if (Result r = cuda::gemm(stream, up, args.x, u, rows, "shared up"); !r.ok()) return r;
    if (Result r = cuda::gemm(stream, gv, args.x, g, rows, "shared gate_vec"); !r.ok()) return r;
    swiglu_kernel<<<act_blocks, kThreads, 0, stream>>>(h, u, rows * F);
    if (Result r = cuda::gemm(stream, down, h, args.out, rows, "shared down"); !r.ok()) return r;
    row_gate_kernel<<<out_blocks, kThreads, 0, stream>>>(args.out, g, N, rows * N);
    return launch_check("shared_expert_gated");
}

// ---- routed experts resident on the card ------------------------------------------------------------------------

/// h[i][j] = silu(gu[i][j]) * gu[i][ff + j].
__global__ void expert_act_kernel(const float* gu, float* h, int64_t ff, int64_t total) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t item = i / ff, j = i - item * ff;
    const float* g = gu + item * 2 * ff;
    h[i] = backend::expert_math::silu(g[j]) * g[ff + j];
}

__global__ void routed_sum_kernel(RoutedSumArgs a, int64_t total) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t r = i / a.n_embd, d = i - r * a.n_embd;
    float sum = 0.0f;
    for (int k = 0; k < a.top_k; ++k) {
        const int64_t at = r * a.top_k + k;
        const int32_t s = a.src[at];
        const float v = s >= 0 ? a.card[static_cast<int64_t>(s) * a.n_embd + d] : a.host[at * a.n_embd + d];
        sum = fmaf(a.weights[at], v, sum);
    }
    a.out[i] = sum;
}

Result routed_experts_op(backend::Device&, const RoutedExpertsPlan& plan, const RoutedExpertsArgs& args) {
    if (args.n_items == 0) return {};
    if (args.n_items < 0 || plan.n_embd <= 0 || plan.n_ff <= 0) return err("routed_experts: invalid geometry");
    if (args.x == nullptr || args.items == nullptr || args.out == nullptr) return err("routed_experts: null x/items/out");
    if (!math::format_supported(plan.gate_up_fmt) || !math::format_supported(plan.down_fmt))
        return refused("routed_experts: unsupported expert format");
    const int64_t n = args.n_items, F = plan.n_ff, N = plan.n_embd;
    const uint64_t need = routed_experts_scratch_bytes(n, F);
    if (args.scratch.data == nullptr || args.scratch.bytes < need)
        return err("routed_experts: scratch too small/absent (needs " + std::to_string(need) + " bytes)");
    cudaStream_t stream = static_cast<cudaStream_t>(args.stream.handle);
    float* gu = static_cast<float*>(args.scratch.data);
    float* h = gu + n * 2 * F;
    unsigned blocks = 0;
    Result e;
    if (!grid_blocks(n * F, kThreads, blocks, e, "routed_experts")) return e;
    const cuda::ItemMatrix mg{plan.gate_up_fmt, 0, 2 * F, N};
    const cuda::ItemMatrix md{plan.down_fmt, 2 * F * math::row_bytes(plan.gate_up_fmt, N), N, F};
    if (Result r = cuda::gemm_items(stream, mg, args.items, n, args.in_runs, args.x, true, gu, "routed gate/up"); !r.ok()) return r;
    expert_act_kernel<<<blocks, kThreads, 0, stream>>>(gu, h, F, n * F);
    if (Result r = launch_check("routed_experts"); !r.ok()) return r;
    return cuda::gemm_items(stream, md, args.items, n, args.in_runs, h, false, args.out, "routed down");
}

Result routed_sum_op(backend::Device&, const RoutedSumArgs& args) {
    if (args.rows == 0) return {};
    if (args.rows < 0 || args.top_k <= 0 || args.n_embd <= 0) return err("routed_sum: invalid geometry");
    if (args.weights == nullptr || args.src == nullptr || args.out == nullptr || args.card == nullptr || args.host == nullptr)
        return err("routed_sum: null argument");
    unsigned blocks = 0;
    Result e;
    const int64_t total = static_cast<int64_t>(args.rows) * args.n_embd;
    if (!grid_blocks(total, kThreads, blocks, e, "routed_sum")) return e;
    routed_sum_kernel<<<blocks, kThreads, 0, static_cast<cudaStream_t>(args.stream.handle)>>>(args, total);
    return launch_check("routed_sum");
}

// ---- Phase 1 op table -----------------------------------------------------------------------------------------

}  // namespace

namespace cuda {
namespace {
const Ops& portable_ops() {
    static const Ops ops{
        &linear_op,    &rms_norm_op,     &add_rows_op,    &rope_op,
        &hc_read_op,   &hc_write_op,     &gdn_step_op,    &gdn_chunk_op,
        &qsa_index_append_op, &qsa_select_op, &qsa_decode_attn_op, &qsa_prompt_attn_op,
        &ple_block_op, &shared_expert_gated_op, &routed_experts_op, &routed_sum_op,
        &prompt_products_op, &prompt_experts_op,
    };
    return ops;
}
}  // namespace

const Ops& phase1_ops() { return portable_ops(); }
}  // namespace cuda

}  // namespace basalt::models::qwen4exp::backend_ext
