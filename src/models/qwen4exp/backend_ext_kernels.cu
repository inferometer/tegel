// src/models/qwen4exp/backend_ext_kernels.cu - portable CUDA kernels for the Qwen4 old-GPU extension (Phase 1).
//
// Plain sm_60+ compatible CUDA (no tensor-core intrinsics, no TMA/clusters/cp.async, no architecture-specific
// conversions): every weight is decoded element-wise with backend_ext_math.cuh's format decoders, reductions use
// __shfl_down_sync/shared memory, and every launch is a pure enqueue on the caller's stream (capture-safe; no
// allocation, no synchronization, no host readback).  Correctness-first scalar kernels; Phase 3 replaces the hot
// paths with tuned GEMM/MoE kernels.  The QSA entries in the op table are implemented in backend_ext_qsa.cu.
#include "basalt/models/qwen4exp/backend_ext.hpp"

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

/// One matrix row dotted with x by a full warp; the result is valid on lane 0.
__device__ __forceinline__ float warp_dot_row(MatView m, int64_t row, const float* x) {
    const int lane = threadIdx.x & 31;
    const uint8_t* rp = m.data + row * m.row_bytes;
    float acc = 0.0f;
    for (int64_t k = lane; k < m.cols; k += 32) acc = fmaf(math::load_elem(rp, m.fmt, k), x[k], acc);
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    return acc;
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

__global__ void linear_kernel(MatView w, const float* x, float* out, int64_t rows) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = rows * w.rows;
    if (i >= total) return;
    const int64_t r = i / w.rows;
    const int64_t o = i - r * w.rows;
    out[i] = math::dot_row(w.data + o * w.row_bytes, w.fmt, w.cols, x + r * w.cols);
}

Result linear_op(backend::Device&, const LinearPlan& plan, const LinearArgs& args) {
    MatView w;
    Result e;
    if (!view_of(plan.weight, w, "linear weight", e)) return e;
    if (plan.in_cols != w.cols || plan.out_rows != w.rows)
        return err("linear: LinearPlan in_cols/out_rows do not match the weight shape");
    if (args.rows < 0) return err("linear: negative rows");
    if (args.rows == 0) return {};
    if (args.x == nullptr || args.out == nullptr) return err("linear: null x/out");
    unsigned blocks = 0;
    if (!grid_blocks(static_cast<int64_t>(args.rows) * w.rows, kThreads, blocks, e, "linear")) return e;
    linear_kernel<<<blocks, kThreads, 0, static_cast<cudaStream_t>(args.stream.handle)>>>(w, args.x, args.out,
                                                                                           args.rows);
    return launch_check("linear");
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

struct HcDownKernelArgs {
    MatView down;
    MatView inject;
    MatView norm;
    const float* R;
    const float* rs;
    float* lo;
    float* inject_out;
    int64_t hc, n_embd, D, lr;
    float inv_hc;
};

__global__ void hc_down_kernel(HcDownKernelArgs a) {
    const int64_t t = blockIdx.x;
    const int64_t out_row = blockIdx.y;
    const bool is_inject = out_row >= a.lr;
    const int64_t row = is_inject ? out_row - a.lr : out_row;
    const MatView w = is_inject ? a.inject : a.down;
    const uint8_t* wr = w.data + row * w.row_bytes;
    float part = 0.0f;
    for (int64_t idx = threadIdx.x; idx < a.D; idx += blockDim.x) {
        const int64_t c = idx / a.n_embd;
        const float nv = flat_elem(a.norm, idx);
        const float xn = a.R[t * a.D + idx] * nv * a.rs[t * a.hc + c];
        part = fmaf(math::load_elem(wr, w.fmt, idx), xn, part);
    }
    const float acc = block_sum_256(part);
    if (threadIdx.x == 0) {
        if (is_inject) {
            if (a.inject_out != nullptr) a.inject_out[t * a.hc + row] = acc;
        } else {
            a.lo[t * a.lr + row] = math::silu(acc * a.inv_hc);
        }
    }
}

struct HcUpKernelArgs {
    MatView up;
    MatView norm;
    const float* R;
    const float* rs;
    const float* lo;
    float* mixed;
    int64_t hc, n_embd, D, lr;
    float inv_hc;
};

__global__ void hc_up_kernel(HcUpKernelArgs a, int64_t total) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t t = i / a.n_embd;
    const int64_t d = i - t * a.n_embd;
    const float* lot = a.lo + t * a.lr;
    float s = 0.0f;
    for (int64_t c = 0; c < a.hc; ++c) {
        const int64_t idx = c * a.n_embd + d;
        const float xn = a.R[t * a.D + idx] * flat_elem(a.norm, idx) * a.rs[t * a.hc + c];
        const int64_t urow = c * a.n_embd + d;
        const float uv = math::dot_row(a.up.data + urow * a.up.row_bytes, a.up.fmt, a.lr, lot);
        s += xn * math::sigmoid(uv);
    }
    a.mixed[i] = s * a.inv_hc;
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
    const bool want_inject = has_inject && args.inject_out != nullptr;
    const int64_t down_rows = LR + (want_inject ? hc : 0);
    if (down_rows > 65535) return err("hc_read: down/inject output count exceeds grid.y limit");
    const int64_t total = args.rows * N;
    unsigned up_blocks = 0;
    if (!grid_blocks(total, kThreads, up_blocks, e, "hc_read up")) return e;

    cudaStream_t stream = static_cast<cudaStream_t>(args.stream.handle);
    HcNormKernelArgs na{norm, args.R, args.bo_prev, args.inj_prev, args.apply, args.rs, hc, N, D, plan.eps};
    hc_norm_kernel<<<dim3(static_cast<unsigned>(args.rows), static_cast<unsigned>(hc)), kThreads, 0, stream>>>(na);
    if (Result r = launch_check("hc_read norm"); !r.ok()) return r;

    HcDownKernelArgs da{down, inject, norm, args.R, args.rs, args.lo, args.inject_out, hc, N, D, LR,
                        1.0f / static_cast<float>(hc)};
    hc_down_kernel<<<dim3(static_cast<unsigned>(args.rows), static_cast<unsigned>(down_rows)), kThreads, 0,
                     stream>>>(da);
    if (Result r = launch_check("hc_read down"); !r.ok()) return r;

    HcUpKernelArgs ua{up, norm, args.R, args.rs, args.lo, args.mixed, hc, N, D, LR, 1.0f / static_cast<float>(hc)};
    hc_up_kernel<<<up_blocks, kThreads, 0, stream>>>(ua, total);
    return launch_check("hc_read up");
}

// ---- Qwen4 GDN ------------------------------------------------------------------------------------------------

struct GdnKernelArgs {
    MatView qkv, gate, out, alpha, beta, conv;
    const float* norm_w;
    const float* dt_bias;
    const float* ssm_a;
    const float* x;
    float* out_ptr;
    float* state;
    float* scratch;
    int64_t rows, n_embd, conv_channels, k_heads, v_heads, S, conv_kernel;
    bool gate_silu;
    float eps;
};

__global__ void gdn_kernel(GdnKernelArgs a) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t HK = a.k_heads, HV = a.v_heads, S = a.S, N = a.n_embd, C = a.conv_channels;
    const int64_t V = HV * S, K = a.conv_kernel, H = K - 1;
    float* qkv_buf = a.scratch;
    float* z_buf = qkv_buf + C;
    float* alpha_buf = z_buf + V;
    float* beta_buf = alpha_buf + HV;
    float* gate_buf = beta_buf + HV;
    float* y_buf = gate_buf + HV;
    float* hist = a.state + S * HV * S;
    const float inv_sqrt_s = math::rsqrt_f32(static_cast<float>(S));

    for (int64_t t = 0; t < a.rows; ++t) {
        const float* xt = a.x + t * N;
        for (int64_t row = warp; row < C; row += kWarps) {
            const float v = warp_dot_row(a.qkv, row, xt);
            if (lane == 0) qkv_buf[row] = v;
        }
        for (int64_t row = warp; row < V; row += kWarps) {
            const float v = warp_dot_row(a.gate, row, xt);
            if (lane == 0) z_buf[row] = v;
        }
        for (int64_t row = warp; row < HV; row += kWarps) {
            const float va = warp_dot_row(a.alpha, row, xt);
            const float vb = warp_dot_row(a.beta, row, xt);
            if (lane == 0) {
                alpha_buf[row] = va;
                beta_buf[row] = vb;
            }
        }
        __syncthreads();

        // conv + SiLU + history shift; raw projection kept for the history.
        for (int64_t c = tid; c < C; c += blockDim.x) {
            float sum = 0.0f;
            float* hc = hist + c * H;
            const uint8_t* cw = a.conv.data + c * a.conv.row_bytes;
            for (int64_t k = 0; k < H; ++k)
                sum = fmaf(hc[k], math::load_elem(cw, a.conv.fmt, k), sum);
            const float raw = qkv_buf[c];
            sum = fmaf(raw, math::load_elem(cw, a.conv.fmt, H), sum);
            for (int64_t k = 0; k + 1 < H; ++k) hc[k] = hc[k + 1];
            hc[H - 1] = raw;
            qkv_buf[c] = math::silu(sum);
        }
        __syncthreads();
        // L2 norm of the first 2*k_heads heads of S channels (q then k).
        for (int64_t head = warp; head < 2 * HK; head += kWarps) {
            float* base = qkv_buf + head * S;
            float part = 0.0f;
            for (int64_t j = lane; j < S; j += 32) part += base[j] * base[j];
            for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xFFFFFFFFu, part, off);
            const float inv = math::rsqrt_f32(__shfl_sync(0xFFFFFFFFu, part, 0) + a.eps);
            for (int64_t j = lane; j < S; j += 32) base[j] *= inv;
        }
        for (int64_t hh = tid; hh < HV; hh += blockDim.x) {
            gate_buf[hh] = math::softplus(alpha_buf[hh] + a.dt_bias[hh]) * a.ssm_a[hh];
            beta_buf[hh] = math::sigmoid(beta_buf[hh]);
        }
        __syncthreads();
        // Recurrence: each thread owns one (value head, output column) state column.
        for (int64_t col = tid; col < V; col += blockDim.x) {
            const int64_t hh = col / S;
            const int64_t j = col - hh * S;
            const int64_t kh = hh % HK;
            const float decay = math::exp_f32(gate_buf[hh]);
            const float be = beta_buf[hh];
            const float* qh = qkv_buf + kh * S;
            const float* khp = qkv_buf + (HK + kh) * S;
            const float v = qkv_buf[(2 * HK + hh) * S + j];
            float sk = 0.0f;
            for (int64_t r = 0; r < S; ++r) sk = fmaf(a.state[(r * HV + hh) * S + j], khp[r], sk);
            const float delta = (v - decay * sk) * be;
            float osum = 0.0f;
            for (int64_t r = 0; r < S; ++r) {
                const int64_t idx = (r * HV + hh) * S + j;
                const float ns = fmaf(decay, a.state[idx], khp[r] * delta);
                a.state[idx] = ns;
                osum = fmaf(ns, qh[r], osum);
            }
            y_buf[col] = osum * inv_sqrt_s;
        }
        __syncthreads();
        // Closing norm rmsnorm(o, S, eps) * norm_w * act(z), per value head.
        for (int64_t hh = warp; hh < HV; hh += kWarps) {
            float* yh = y_buf + hh * S;
            const float* zh = z_buf + hh * S;
            float part = 0.0f;
            for (int64_t j = lane; j < S; j += 32) part += yh[j] * yh[j];
            for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xFFFFFFFFu, part, off);
            const float scale = math::rsqrt_f32(__shfl_sync(0xFFFFFFFFu, part, 0) / static_cast<float>(S) + a.eps);
            for (int64_t j = lane; j < S; j += 32) {
                const float zv = zh[j];
                const float act = a.gate_silu ? math::silu(zv) : math::sigmoid(zv);
                yh[j] = ((yh[j] * scale) * a.norm_w[j]) * act;
            }
        }
        __syncthreads();
        for (int64_t d = warp; d < N; d += kWarps) {
            const float v = warp_dot_row(a.out, d, y_buf);
            if (lane == 0) a.out_ptr[t * N + d] = v;
        }
        __syncthreads();
    }
}

Result gdn_forward(backend::Device&, const GdnPlan& plan, const GdnArgs& args) {
    if (plan.n_embd <= 0 || plan.conv_channels <= 0 || plan.k_heads <= 0 || plan.v_heads <= 0 ||
        plan.state_size <= 0 || plan.conv_kernel < 2)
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
    const uint64_t need = gdn_scratch_bytes(C, HV, S);
    if (args.scratch.data == nullptr || args.scratch.bytes < need)
        return err("gdn: scratch too small/absent (needs " + std::to_string(need) + " bytes)");
    GdnKernelArgs ka{qkv,      gate,       out,       alpha,    beta,      conv,
                     plan.norm_w, plan.dt_bias, plan.ssm_a, args.x,  args.out,  args.state,
                     static_cast<float*>(args.scratch.data), args.rows, plan.n_embd, C, HK, HV, S, K,
                     plan.gate_silu, plan.eps};
    gdn_kernel<<<1, kThreads, 0, static_cast<cudaStream_t>(args.stream.handle)>>>(ka);
    return launch_check("gdn");
}

Result gdn_step_op(backend::Device& d, const GdnPlan& plan, const GdnArgs& args) { return gdn_forward(d, plan, args); }
Result gdn_chunk_op(backend::Device& d, const GdnPlan& plan, const GdnArgs& args) { return gdn_forward(d, plan, args); }

// ---- PLE ------------------------------------------------------------------------------------------------------

struct PleKernelArgs {
    MatView key, value, conv;
    const float* norm_key;
    const float* norm_query;
    const float* norm_conv;
    const float* emb;
    float* R;
    float* hist_rows;
    float* scratch;
    int64_t rows, hc, n_embd, D, conv_kernel, dilation, hist_count;
};

__global__ void ple_kernel(PleKernelArgs a) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t N = a.n_embd, D = a.D, K = a.conv_kernel, H = a.hist_count, HC = a.hc;
    const float eps = 1e-6f;
    const float inv_sqrt_n = math::rsqrt_f32(static_cast<float>(N));
    float* key_buf = a.scratch;
    float* query_buf = key_buf + D;
    float* gated_buf = query_buf + D;
    float* normalized_buf = gated_buf + D;
    float* value_buf = normalized_buf + D;
    __shared__ float s_gate[kPleMaxHc];

    for (int64_t t = 0; t < a.rows; ++t) {
        const float* emb = a.emb + t * N;
        float* hidden = a.R + t * D;
        for (int64_t row = warp; row < D; row += kWarps) {
            const float v = warp_dot_row(a.key, row, emb);
            if (lane == 0) key_buf[row] = v;
        }
        for (int64_t row = warp; row < N; row += kWarps) {
            const float v = warp_dot_row(a.value, row, emb);
            if (lane == 0) value_buf[row] = v;
        }
        __syncthreads();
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
    const uint64_t need = ple_scratch_bytes(HC, N);
    if (args.scratch.data == nullptr || args.scratch.bytes < need)
        return err("ple_block: scratch too small/absent (needs " + std::to_string(need) + " bytes)");
    PleKernelArgs ka{key,       value,         conv,        plan.norm_key, plan.norm_query, plan.norm_conv,
                     args.emb,  args.R,         args.hist_rows, static_cast<float*>(args.scratch.data),
                     args.rows, HC,            N,           D,             K,              dilation,
                     hist_count};
    ple_kernel<<<1, kThreads, 0, static_cast<cudaStream_t>(args.stream.handle)>>>(ka);
    return launch_check("ple_block");
}

// ---- gated shared expert -------------------------------------------------------------------------------------

struct SharedKernelArgs {
    MatView gate, up, down, gate_vec;
    const float* x;
    float* out;
    float* scratch;
    int64_t rows, n_embd, n_ff;
};

__global__ void shared_expert_kernel(SharedKernelArgs a) {
    const int64_t r = blockIdx.x;
    if (r >= a.rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t N = a.n_embd, F = a.n_ff;
    const float* xr = a.x + r * N;
    float* yr = a.out + r * N;
    float* h = a.scratch + r * F;
    float part = 0.0f;
    for (int64_t i = tid; i < N; i += blockDim.x) part = fmaf(flat_elem(a.gate_vec, i), xr[i], part);
    const float gdot = block_sum_256(part);
    const float g = math::sigmoid(gdot);
    for (int64_t f = warp; f < F; f += kWarps) {
        const float gv = warp_dot_row(a.gate, f, xr);
        const float uv = warp_dot_row(a.up, f, xr);
        if (lane == 0) h[f] = math::silu(gv) * uv;
    }
    __syncthreads();
    for (int64_t d = warp; d < N; d += kWarps) {
        const float v = warp_dot_row(a.down, d, h);
        if (lane == 0) yr[d] = v * g;
    }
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
    if (args.rows > 2147483647LL) return err("shared_expert_gated: rows exceed grid limit");
    SharedKernelArgs ka{gate,     up,          down,     gv,       args.x, args.out,
                        static_cast<float*>(args.scratch.data), args.rows, plan.n_embd, plan.n_ff};
    shared_expert_kernel<<<static_cast<unsigned>(args.rows), kThreads, 0,
                           static_cast<cudaStream_t>(args.stream.handle)>>>(ka);
    return launch_check("shared_expert_gated");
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
        &ple_block_op, &shared_expert_gated_op,
    };
    return ops;
}
}  // namespace

const Ops& phase1_ops() { return portable_ops(); }
}  // namespace cuda

}  // namespace basalt::models::qwen4exp::backend_ext
