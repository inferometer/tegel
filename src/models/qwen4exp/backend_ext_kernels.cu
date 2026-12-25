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
#include "models/qwen4exp/backend_ext_reduce.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace basalt::models::qwen4exp::backend_ext {
namespace {

using math::QuantFormat;
using cuda::block_sum_256;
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
    float* xn;
    int64_t hc, n_embd, D;
    float eps;
};

/// One block per (row, stream): R takes the pending write, then xn[t][c][d] = R[t][c][d] * norm[c][d] * rs[t][c].  The
/// block keeps the stream it read, so the residual is read once.
__global__ void hc_norm_kernel(HcNormKernelArgs a) {
    extern __shared__ float r[];   // [n_embd]
    const int64_t t = blockIdx.x;
    const int64_t c = blockIdx.y;
    const float gw = a.apply ? 2.0f * math::sigmoid(a.inj_prev[t * a.hc + c] / static_cast<float>(a.hc)) : 0.0f;
    float* rt = a.R + t * a.D + c * a.n_embd;
    const float* bot = a.apply ? a.bo_prev + t * a.n_embd : nullptr;
    float part = 0.0f;
    for (int64_t d = threadIdx.x; d < a.n_embd; d += blockDim.x) {
        const float rv = a.apply ? fmaf(bot[d], gw, rt[d]) : rt[d];
        if (a.apply) rt[d] = rv;
        r[d] = rv;
        part += rv * rv;
    }
    const float ss = block_sum_256(part);
    const float rs = math::rsqrt_f32(ss / static_cast<float>(a.n_embd) + a.eps);
    if (threadIdx.x == 0) a.rs[t * a.hc + c] = rs;
    float* xn = a.xn + t * a.D + c * a.n_embd;
    for (int64_t d = threadIdx.x; d < a.n_embd; d += blockDim.x) xn[d] = r[d] * flat_elem(a.norm, c * a.n_embd + d) * rs;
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
    down.as_bf16 = up.as_bf16 = inject.as_bf16 = plan.as_bf16;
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
    unsigned lo_blocks = 0, mix_blocks = 0;
    if (!grid_blocks(rows * LR, kThreads, lo_blocks, e, "hc_read lo")) return e;
    if (!grid_blocks(rows * N, kThreads, mix_blocks, e, "hc_read mix")) return e;

    cudaStream_t stream = static_cast<cudaStream_t>(args.stream.handle);
    HcNormKernelArgs na{norm, args.R, args.bo_prev, args.inj_prev, args.apply, args.rs, xn, hc, N, D, plan.eps};
    hc_norm_kernel<<<dim3(static_cast<unsigned>(rows), static_cast<unsigned>(hc)), kThreads,
                     static_cast<size_t>(N) * sizeof(float), stream>>>(na);
    if (Result r = launch_check("hc_read norm"); !r.ok()) return r;
    if (Result r = cuda::gemm(stream, down, xn, args.lo, rows, "hc_read down"); !r.ok()) return r;
    if (has_inject && args.inject_out != nullptr)
        if (Result r = cuda::gemm(stream, inject, xn, args.inject_out, rows, "hc_read inject", &down); !r.ok()) return r;
    hc_lo_kernel<<<lo_blocks, kThreads, 0, stream>>>(args.lo, inv_hc, rows * LR);
    if (Result r = cuda::gemm(stream, up, args.lo, upv, rows, "hc_read up"); !r.ok()) return r;
    hc_mix_kernel<<<mix_blocks, kThreads, 0, stream>>>(xn, upv, args.mixed, hc, N, inv_hc, rows * N);
    return launch_check("hc_read mix");
}

// ---- Qwen4 GDN ------------------------------------------------------------------------------------------------

constexpr int kGdnConv = 4;           ///< the convolution length the kernel is built for
constexpr int64_t kGdnState = 128;   ///< the state size the recurrence is built for

/// Per channel over the rows in order: h = silu(conv(history, raw)); the history advances.  In place on qkv.  A thread
/// has a channel, so it reads kAhead rows at once: they, not the arithmetic, take the time.
__global__ void gdn_conv_kernel(MatView conv, float* qkv, float* hist, int64_t rows, int64_t C) {
    constexpr int kAhead = 8, H = kGdnConv - 1;
    const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const uint8_t* cw = conv.data + c * conv.row_bytes;
    float w[kGdnConv], h[H + kAhead];   // the last H raw rows, then the rows being read
#pragma unroll
    for (int k = 0; k < kGdnConv; ++k) w[k] = math::load_elem(cw, conv.fmt, k);
#pragma unroll
    for (int k = 0; k < H; ++k) h[k] = hist[c * H + k];
    const auto step = [&]<int N>(int64_t t) {
#pragma unroll
        for (int n = 0; n < N; ++n) h[H + n] = qkv[(t + n) * C + c];
#pragma unroll
        for (int n = 0; n < N; ++n) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < kGdnConv; ++k) sum = fmaf(h[n + k], w[k], sum);
            qkv[(t + n) * C + c] = math::silu(sum);
        }
#pragma unroll
        for (int k = 0; k < H; ++k) h[k] = h[k + N];
    };
    int64_t t = 0;
    for (; t + kAhead <= rows; t += kAhead) step.template operator()<kAhead>(t);
    for (; t < rows; ++t) step.template operator()<1>(t);
#pragma unroll
    for (int k = 0; k < H; ++k) hist[c * H + k] = h[k];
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

/// One block per kGdnColumns state columns of a value head, one thread per column; the rows run in order.  A thread keeps
/// its column in registers for all the rows.  Each row walks the column once: the step that updates an element also adds
/// it to the row's output sum and to the next row's k . S, so three chains share the latency of one.  The rows ahead are
/// read early: q and k into a shared ring, v, alpha and beta into registers.
template <int S>
__global__ void gdn_recurrence_kernel(GdnRecurrenceArgs a) {
    __shared__ float4 ring[4][2][S / 4];   // [row % 4][k, q]
    const int c = threadIdx.x, hh = blockIdx.y, j = static_cast<int>(blockIdx.x) * kGdnColumns + c;
    const int HV = static_cast<int>(a.HV), step = HV * S, rows = static_cast<int>(a.rows);
    const int64_t kh = hh % a.HK;
    float* col = a.state + hh * S + j;
    const float inv_sqrt_s = math::rsqrt_f32(static_cast<float>(a.S));
    const float dt = a.dt_bias[hh], sa = a.ssm_a[hh];
    struct Ahead { float k[S / kGdnColumns], q[S / kGdnColumns]; };
    const auto fetch = [&](int t) {
        Ahead h;
        const float* row = a.qkv + min(t, rows - 1) * a.C;
#pragma unroll
        for (int i = 0; i < S / kGdnColumns; ++i) h.k[i] = row[(a.HK + kh) * S + c + kGdnColumns * i], h.q[i] = row[kh * S + c + kGdnColumns * i];
        return h;
    };
    const auto keep = [&](int t, const Ahead& h) {
#pragma unroll
        for (int i = 0; i < S / kGdnColumns; ++i) {
            reinterpret_cast<float*>(ring[t & 3][0])[c + kGdnColumns * i] = h.k[i];
            reinterpret_cast<float*>(ring[t & 3][1])[c + kGdnColumns * i] = h.q[i];
        }
    };
    struct Row { float v, alpha, beta; };
    const auto inputs = [&](int t) {
        t = min(t, rows - 1);
        return Row{a.qkv[t * a.C + (2 * a.HK + hh) * S + j], a.alpha[t * a.HV + hh], a.beta[t * a.HV + hh]};
    };
    float st[S];
#pragma unroll
    for (int r = 0; r < S; ++r) st[r] = col[r * step];
    Row in = inputs(0);
    {
        const Ahead h0 = fetch(0), h1 = fetch(1);
        keep(0, h0), keep(1, h1);
    }
    __syncthreads();
    float sk = 0.0f;
#pragma unroll
    for (int r = 0; r < S; r += 4) {
        const float4 e = ring[0][0][r / 4];
        sk = fmaf(st[r], e.x, sk), sk = fmaf(st[r + 1], e.y, sk), sk = fmaf(st[r + 2], e.z, sk), sk = fmaf(st[r + 3], e.w, sk);
    }
    for (int t = 0; t < rows; ++t) {
        const Ahead ahead = fetch(t + 2);
        const Row next = inputs(t + 1);
        const float decay = math::exp_f32(math::softplus(in.alpha + dt) * sa);
        const float delta = (in.v - decay * sk) * math::sigmoid(in.beta);
        const float4 *k = ring[t & 3][0], *q = ring[t & 3][1], *kn = ring[(t + 1) & 3][0];
        float osum = 0.0f;
        sk = 0.0f;
#pragma unroll
        for (int r = 0; r < S; r += 4) {
            const float4 kt = k[r / 4], qt = q[r / 4], nt = kn[r / 4];
            const auto one = [&](int u, float ke, float qe, float ne) {
                const float ns = fmaf(decay, st[r + u], ke * delta);
                st[r + u] = ns;
                osum = fmaf(ns, qe, osum);
                sk = fmaf(ns, ne, sk);
            };
            one(0, kt.x, qt.x, nt.x), one(1, kt.y, qt.y, nt.y), one(2, kt.z, qt.z, nt.z), one(3, kt.w, qt.w, nt.w);
        }
        a.y[(static_cast<int64_t>(t) * HV + hh) * S + j] = osum * inv_sqrt_s;
        in = next;
        keep(t + 2, ahead);
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < S; ++r) col[r * step] = st[r];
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
        plan.conv_kernel <= 0)
        return err("gdn: invalid geometry");
    if (plan.state_size != kGdnState) return refused("gdn: only a state size of 128 is supported");
    if (plan.conv_kernel != kGdnConv) return refused("gdn: only a convolution over 4 rows is supported");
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
    gdn_conv_kernel<<<conv_blocks, kThreads, 0, stream>>>(conv, qkv_buf, args.state + S * HV * S, rows, C);
    gdn_qk_norm_kernel<<<norm_blocks, kThreads, 0, stream>>>(qkv_buf, C, S, 2 * HK, rows * 2 * HK, plan.eps);
    GdnRecurrenceArgs ra{qkv_buf, alpha_buf, beta_buf, plan.dt_bias, plan.ssm_a, args.state, y_buf, rows, C, HK, HV, S};
    const dim3 grid(static_cast<unsigned>(kGdnState / kGdnColumns), static_cast<unsigned>(HV));
    gdn_recurrence_kernel<kGdnState><<<grid, kGdnColumns, 0, stream>>>(ra);
    gdn_close_kernel<<<close_blocks, kThreads, 0, stream>>>(y_buf, z_buf, plan.norm_w, S, rows * HV, plan.gate_silu,
                                                            plan.eps);
    if (Result r = launch_check("gdn"); !r.ok()) return r;
    return cuda::gemm(stream, out, y_buf, args.out, rows, "gdn out");
}

Result gdn_step_op(backend::Device& d, const GdnPlan& plan, const GdnArgs& args) { return gdn_forward(d, plan, args); }
Result gdn_chunk_op(backend::Device& d, const GdnPlan& plan, const GdnArgs& args) { return gdn_forward(d, plan, args); }

// ---- tables from the host --------------------------------------------------------------------------------------

__global__ void fetch_table_kernel(uint32_t* dst, const uint32_t* host, int64_t words) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < words) dst[i] = host[i];
}

Result fetch_table_words(cudaStream_t stream, uint32_t* dst, const uint32_t* host, int64_t words) {
    if (words == 0) return {};
    fetch_table_kernel<<<static_cast<unsigned>((words + kThreads - 1) / kThreads), kThreads, 0, stream>>>(dst, host, words);
    return launch_check("fetch_table");
}

// ---- PLE ------------------------------------------------------------------------------------------------------

struct PleKernelArgs {
    MatView conv;
    float* gated;             ///< [rows][D] key projection in, gated values out
    const float* value_rows;  ///< [rows][n_embd] value projection
    const float* norm_key;
    const float* norm_query;
    const float* norm_conv;
    float* R;
    float* hist_rows;
    float* normalized;        ///< [rows][D] the convolution's input
    int64_t rows, hc, n_embd, D, conv_kernel, dilation, hist_count;
};

/// y = (rms scale of x * x) * gamma for one stream of a row, over a block.  A thread reads kAhead elements at once.
__device__ void ple_norm(const float* x, const float* gamma, float* y, int64_t N) {
    constexpr int kAhead = 8;
    const auto each = [&](auto&& step) {
        for (int64_t d0 = threadIdx.x; d0 < N; d0 += kAhead * kThreads) step(d0);
    };
    const auto read = [&](float (&v)[kAhead], const float* from, int64_t d0) {
#pragma unroll
        for (int u = 0; u < kAhead; ++u) v[u] = d0 + u * kThreads < N ? from[d0 + u * kThreads] : 0.0f;
    };
    float part = 0.0f;
    each([&](int64_t d0) {
        float v[kAhead];
        read(v, x, d0);
#pragma unroll
        for (int u = 0; u < kAhead; ++u) part += v[u] * v[u];
    });
    const float scale = math::rsqrt_f32(block_sum_256(part) / static_cast<float>(N) + 1e-6f);
    each([&](int64_t d0) {
        float v[kAhead], g[kAhead];
        read(v, x, d0), read(g, gamma, d0);
#pragma unroll
        for (int u = 0; u < kAhead; ++u)
            if (d0 + u * kThreads < N) y[d0 + u * kThreads] = (scale * v[u]) * g[u];
    });
    __syncthreads();
}

/// A block a row and stream: the gated values and their norm, the convolution's input.
__global__ void ple_gate_kernel(PleKernelArgs a) {
    const int tid = threadIdx.x;
    const int64_t t = blockIdx.y, N = a.n_embd, at = blockIdx.x * N;
    float* key = a.gated + t * a.D;
    float* query = a.normalized + t * a.D;
    const float* value = a.value_rows + t * N;
    const float inv_sqrt_n = math::rsqrt_f32(static_cast<float>(N));
    __shared__ float s_gate;
    ple_norm(key + at, a.norm_key + at, key + at, N);
    ple_norm(a.R + t * a.D + at, a.norm_query + at, query + at, N);
    // gate = sigmoid(sign(s) * sqrt(max(|s|, 1e-6))), s = (key . query) / sqrt(N).
    float part = 0.0f;
    for (int64_t d = tid; d < N; d += blockDim.x) part = fmaf(key[at + d], query[at + d], part);
    const float sum = block_sum_256(part);
    if (tid == 0) {
        const float s = sum * inv_sqrt_n;
        const float mag = math::sqrt_f32(fabsf(s) > 1e-6f ? fabsf(s) : 1e-6f);
        s_gate = math::sigmoid((s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f)) * mag);
    }
    __syncthreads();
    for (int64_t d = tid; d < N; d += blockDim.x) key[at + d] = value[d] * s_gate;
    __syncthreads();
    ple_norm(key + at, a.norm_conv + at, query + at, N);
}

/// A block a row and kThreads channels: the convolution over the rows before, from the history where there are none.
__global__ void ple_conv_kernel(PleKernelArgs a) {
    const int64_t ch = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (ch >= a.D) return;
    const uint8_t* w = a.conv.data + ch * a.conv.row_bytes;
    float sum = 0.0f;
    for (int64_t k = 0; k < a.conv_kernel; ++k) {
        const int64_t row = t + k * a.dilation - a.hist_count;
        const float x = row < 0 ? a.hist_rows[ch * a.hist_count + a.hist_count + row] : a.normalized[row * a.D + ch];
        sum = fmaf(x, math::load_elem(w, a.conv.fmt, k), sum);
    }
    const int64_t i = t * a.D + ch;
    a.R[i] = a.R[i] + (a.gated[i] + math::silu(sum));
}

__global__ void ple_history_kernel(PleKernelArgs a) {
    const int64_t ch = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x, H = a.hist_count;
    if (ch >= a.D) return;
    float* hist = a.hist_rows + ch * H;
    for (int64_t r = 0; r < H; ++r) hist[r] = r + a.rows < H ? hist[r + a.rows] : a.normalized[(r + a.rows - H) * a.D + ch];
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
    if (args.rows < 0 || args.rows > 65535) return err("ple_block: rows outside 0..65535");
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
    const unsigned lanes = static_cast<unsigned>((D + kThreads - 1) / kThreads);
    ple_gate_kernel<<<dim3(static_cast<unsigned>(HC), static_cast<unsigned>(rows)), kThreads, 0, stream>>>(ka);
    ple_conv_kernel<<<dim3(lanes, static_cast<unsigned>(rows)), kThreads, 0, stream>>>(ka);
    ple_history_kernel<<<lanes, kThreads, 0, stream>>>(ka);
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

/// Four neighbouring values a thread, so the row's tables are read once for all four.
__global__ void routed_add_kernel(RoutedAddArgs a, int32_t total) {
    const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= total) return;
    const int32_t width = a.n_embd / 4, j = i / width, d = i - j * width;
    float4* acc = reinterpret_cast<float4*>(a.acc) + static_cast<int64_t>(a.rows[j]) * width + d;
    const float4* const v = reinterpret_cast<const float4*>(a.v) + d;
    float4 sum = *acc;
    const int32_t end = a.bounds[j + 1];
    for (int32_t k = a.bounds[j]; k < end; ++k) {
        const float w = a.weights[k];
        const float4 x = v[static_cast<int64_t>(a.items[k]) * width];
        sum.x = fmaf(w, x.x, sum.x);
        sum.y = fmaf(w, x.y, sum.y);
        sum.z = fmaf(w, x.z, sum.z);
        sum.w = fmaf(w, x.w, sum.w);
    }
    *acc = sum;
}

Result routed_add_op(backend::Device&, const RoutedAddArgs& args) {
    if (args.n_rows == 0) return {};
    if (args.n_rows < 0 || args.n_embd <= 0 || args.n_embd % 4 != 0) return err("routed_add: invalid geometry");
    if (args.v == nullptr || args.rows == nullptr || args.bounds == nullptr || args.items == nullptr || args.weights == nullptr ||
        args.acc == nullptr)
        return err("routed_add: null argument");
    unsigned blocks = 0;
    Result e;
    const int64_t total = static_cast<int64_t>(args.n_rows) * (args.n_embd / 4);
    if (total > INT32_MAX) return err("routed_add: too many rows");
    if (!grid_blocks(total, kThreads, blocks, e, "routed_add")) return e;
    routed_add_kernel<<<blocks, kThreads, 0, static_cast<cudaStream_t>(args.stream.handle)>>>(args, static_cast<int32_t>(total));
    return launch_check("routed_add");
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
        &row_products_op, &row_hc_open_op, &row_gdn_op, &row_gdn_keep_op, &row_history_keep_op, &row_best_op, &routed_add_op,
        &norm_rope_op, &row_hc_read_op,
    };
    return ops;
}
}  // namespace

Result fetch_table(cudaStream_t stream, void* dst, const void* host, size_t bytes) {
    return fetch_table_words(stream, static_cast<uint32_t*>(dst), static_cast<const uint32_t*>(host), static_cast<int64_t>(bytes / 4));
}

const Ops& phase1_ops() { return portable_ops(); }
}  // namespace cuda

}  // namespace basalt::models::qwen4exp::backend_ext
