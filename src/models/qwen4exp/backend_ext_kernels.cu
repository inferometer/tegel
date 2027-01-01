// src/models/qwen4exp/backend_ext_kernels.cu - portable CUDA kernels for the Qwen4 old-GPU extension (Phase 1).
//
// Plain sm_60+ compatible CUDA (no tensor-core intrinsics, no TMA/clusters/cp.async, no architecture-specific
// conversions): matrix products go through backend_ext_gemm.cu, the kernels here do the steps between them, and every
// launch is a pure enqueue on the caller's stream (capture-safe; no allocation, no synchronization, no host
// readback).  The QSA entries in the op table are implemented in backend_ext_qsa.cu.
#include "basalt/backend/device.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/models/qwen4exp/backend_ext.hpp"

#include "backend/common/expert_math.hpp"
#include "oldgpu/gdn_chunk.hpp"
#include "models/qwen4exp/backend_ext_gemm.hpp"
#include "models/qwen4exp/backend_ext_hc_chunk.hpp"
#include "models/qwen4exp/backend_ext_prompt.hpp"
#include "models/qwen4exp/backend_ext_internal.hpp"
#include "models/qwen4exp/backend_ext_matrix.hpp"
#include "models/qwen4exp/backend_ext_pair.cuh"
#include "models/qwen4exp/backend_ext_reduce.cuh"
#include "oldgpu/load_kernels.hpp"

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
    MatView before;
    if (args.before != nullptr && !view_of(args.before->weight, before, "linear weight before", e)) return e;
    return cuda::gemm(static_cast<cudaStream_t>(args.stream.handle), w, args.x, args.out, args.rows, "linear", args.before != nullptr ? &before : nullptr);
}

// ---- rms_norm / add_rows --------------------------------------------------------------------------------------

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
    uint16_t* half;   ///< takes xn in FP16 in place of `xn`, when not null
    int64_t hc, n_embd, D;
    float eps;
    // hc_norm_row_kernel's: HcReadArgs has them too
    RoutedAddArgs sum;
    float* kept;
    const float* bo_kept;
    const float* inj_kept;
};

/// One block per (row, stream): R takes the pending write, then xn[t][c][d] = R[t][c][d] * norm[c][d] * rs[t][c], in FP32 or
/// rounded to FP16.  The block keeps the stream it read, so the residual is read once.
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
    const int64_t at = t * a.D + c * a.n_embd;
    for (int64_t d = threadIdx.x; d < a.n_embd; d += blockDim.x) {
        const float v = r[d] * flat_elem(a.norm, c * a.n_embd + d) * rs;
        if (a.half != nullptr) a.half[at + d] = __half_as_ushort(__float2half_rn(basalt::kernels::half_held(v)));
        else a.xn[at + d] = v;
    }
}

constexpr int kHcNormPer = 8;   ///< values of a stream a thread of hc_norm_row_kernel holds: streams of 2,048

/// The same for a row's streams in one block, 256 threads a stream, with FP32 norm weights: a thread keeps its values in
/// registers between the two passes, and the sums are added in hc_norm_kernel's order, so the bits are its bits.
/// kSum: the pending write's last experts are added first, as routed_add_kernel does it, two values a thread; with `kept` the residual is
/// left for the next read, which takes both writes (kBoth).
template <bool kSum, bool kBoth>
__global__ void __launch_bounds__(1024) hc_norm_row_kernel(HcNormKernelArgs a) {
    __shared__ float sums[4][8];
    const int64_t t = blockIdx.x;
    const int c = threadIdx.x >> 8, g = threadIdx.x & 255, lane = threadIdx.x & 31, warp = g >> 5;
    const float gw = a.apply ? 2.0f * math::sigmoid(a.inj_prev[t * a.hc + c] / static_cast<float>(a.hc)) : 0.0f;
    float* rt = a.R + t * a.D + c * a.n_embd;
    const float* bot = a.apply ? a.bo_prev + t * a.n_embd : nullptr;
    const float* norm = reinterpret_cast<const float*>(a.norm.data) + c * a.n_embd;
    if constexpr (kSum) {
        __shared__ float2 whole[1024];
        const int i = threadIdx.x;
        float2 s = reinterpret_cast<const float2*>(bot)[i];
        if (a.sum.gate != nullptr) {
            const float gate = math::sigmoid(a.sum.gate[t]);
            s = make_float2(s.x * gate, s.y * gate);
        }
        const float2* const v = reinterpret_cast<const float2*>(a.sum.v) + i;
        const int32_t end = a.sum.bounds[t + 1];
        for (int32_t k = a.sum.bounds[t]; k < end; ++k) {
            const float w = a.sum.weights[k];
            const float2 x = v[static_cast<int64_t>(a.sum.items[k]) * 1024];
            s = make_float2(fmaf(w, x.x, s.x), fmaf(w, x.y, s.y));
        }
        whole[i] = s;
        if (a.kept != nullptr) reinterpret_cast<float2*>(a.kept + t * a.n_embd)[i] = s;
        __syncthreads();
        bot = reinterpret_cast<const float*>(whole);
    }
    float r[kHcNormPer], part = 0.0f;
#pragma unroll
    for (int k = 0; k < kHcNormPer; ++k) r[k] = rt[g + k * 256];
    if (a.apply) {
        float b[kHcNormPer];
#pragma unroll
        for (int k = 0; k < kHcNormPer; ++k) b[k] = bot[g + k * 256];
        if constexpr (kBoth) {
            const float first = 2.0f * math::sigmoid(a.inj_kept[t * a.hc + c] / static_cast<float>(a.hc));
            const float* const before = a.bo_kept + t * a.n_embd;
#pragma unroll
            for (int k = 0; k < kHcNormPer; ++k) r[k] = fmaf(before[g + k * 256], first, r[k]);
        }
#pragma unroll
        for (int k = 0; k < kHcNormPer; ++k) r[k] = fmaf(b[k], gw, r[k]);
        if (!kSum || a.kept == nullptr)
#pragma unroll
            for (int k = 0; k < kHcNormPer; ++k) rt[g + k * 256] = r[k];
    }
#pragma unroll
    for (int k = 0; k < kHcNormPer; ++k) {
        const float rv = r[k];
        part += rv * rv;
    }
    for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xFFFFFFFFu, part, off);
    if (lane == 0) sums[c][warp] = part;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += sums[c][w];
    const float rs = math::rsqrt_f32(total / static_cast<float>(a.n_embd) + a.eps);
    if (g == 0) a.rs[t * a.hc + c] = rs;
    const int64_t at = t * a.D + c * a.n_embd;
#pragma unroll
    for (int k = 0; k < kHcNormPer; ++k) {
        const float v = r[k] * norm[g + k * 256] * rs;
        if (a.half != nullptr) a.half[at + g + k * 256] = __half_as_ushort(__float2half_rn(basalt::kernels::half_held(v)));
        else a.xn[at + g + k * 256] = v;
    }
}

__global__ void hc_lo_kernel(float* lo, float inv_hc, int64_t total) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) lo[i] = math::silu(lo[i] * inv_hc);
}

/// The same for rows that hold the inject product's values behind lo's: both go to their own places.
__global__ void hc_lo_split_kernel(const float* both, float* lo, float* inject, int64_t lr, int64_t hc, float inv_hc, int64_t total) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t t = i / (lr + hc), c = i - t * (lr + hc);
    if (c < lr) lo[t * lr + c] = math::silu(both[i] * inv_hc);
    else inject[t * hc + c - lr] = both[i];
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

/// The plans whose long chunks take hc_norm_row_kernel.
bool hc_by_row(const HcPlan& plan) {
    MatView norm;
    Result e;
    return plan.hc == 4 && plan.n_embd == 256 * kHcNormPer && view_of(plan.norm, norm, "hc norm weight", e) && norm.fmt == QuantFormat::F32;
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
    // a long prompt on FP16 tensor cores: the normalized rows in FP16, the weights as they lie
    const bool bf16 = down.fmt == QuantFormat::BF16 && up.fmt == QuantFormat::BF16 &&
                      (reinterpret_cast<uintptr_t>(down.data) | reinterpret_cast<uintptr_t>(up.data) | reinterpret_cast<uintptr_t>(has_inject ? inject.data : nullptr)) % 16 == 0;
    const bool cores = cuda::prompt_hc_cores() && cuda::hc_chunk_covers(hc, N, LR, bf16) && (bf16 || (down.fmt == QuantFormat::Q8_0 && up.fmt == QuantFormat::Q6_K)) &&
                       (!has_inject || inject.fmt == down.fmt) && down.row_bytes == math::row_bytes(down.fmt, D) &&
                       up.row_bytes == math::row_bytes(up.fmt, LR) && (!has_inject || inject.row_bytes == down.row_bytes);
    HcNormKernelArgs na{norm, args.R, args.bo_prev, args.inj_prev, args.apply, args.rs, xn, cores ? reinterpret_cast<uint16_t*>(xn) : nullptr, hc, N, D, plan.eps, {}, args.kept, args.bo_kept, args.inj_kept};
    if (args.sum != nullptr) {
        const RoutedAddArgs& s = na.sum = *args.sum;
        if (!args.apply || args.bo_kept != nullptr || !cuda::prompt_hc_sums(plan) || s.v == nullptr || s.bounds == nullptr || s.items == nullptr || s.weights == nullptr) return err("hc_read: a sum it cannot take");
        hc_norm_row_kernel<true, false><<<static_cast<unsigned>(rows), static_cast<unsigned>(hc) * 256, 0, stream>>>(na);
    } else if (args.kept != nullptr || args.bo_kept != nullptr) {
        if (args.kept != nullptr || !args.apply || args.inj_kept == nullptr || !cuda::prompt_hc_sums(plan)) return err("hc_read: a kept write it cannot take");
        hc_norm_row_kernel<false, true><<<static_cast<unsigned>(rows), static_cast<unsigned>(hc) * 256, 0, stream>>>(na);
    } else if (cuda::prompt_hc_sums(plan))
        hc_norm_row_kernel<false, false><<<static_cast<unsigned>(rows), static_cast<unsigned>(hc) * 256, 0, stream>>>(na);
    else
        hc_norm_kernel<<<dim3(static_cast<unsigned>(rows), static_cast<unsigned>(hc)), kThreads,
                         static_cast<size_t>(N) * sizeof(float), stream>>>(na);
    if (Result r = launch_check("hc_read norm"); !r.ok()) return r;
    if (cores) {
        const bool injects = has_inject && args.inject_out != nullptr;
        const uint16_t* half = bf16 ? nullptr : cuda::prompt_hc_half(stream, down.data, has_inject ? inject.data : nullptr, up.data, hc, N, LR, rows);
        cuda::hc_chunk_products(stream, {down.data, injects ? inject.data : nullptr, up.data, na.half, args.lo, injects ? args.inject_out : nullptr, args.mixed, upv,
                                         static_cast<int>(rows), static_cast<int>(hc), static_cast<int>(N), static_cast<int>(LR), cuda::prompt_hc_tall(), bf16, half});
        return launch_check("hc_read on the cores");
    }
    if (has_inject && args.inject_out != nullptr && cuda::prompt_hc_in_one(down, inject, rows)) {
        MatView both = down;
        both.rows = LR + hc;
        if (Result r = cuda::prompt_product(stream, both, xn, upv, rows, nullptr); !r.ok()) return r;
        unsigned split_blocks = 0;
        if (!grid_blocks(rows * both.rows, kThreads, split_blocks, e, "hc_read split")) return e;
        hc_lo_split_kernel<<<split_blocks, kThreads, 0, stream>>>(upv, args.lo, args.inject_out, LR, hc, inv_hc, rows * both.rows);
    } else {
        if (Result r = cuda::gemm(stream, down, xn, args.lo, rows, "hc_read down"); !r.ok()) return r;
        if (has_inject && args.inject_out != nullptr)
            if (Result r = cuda::gemm(stream, inject, xn, args.inject_out, rows, "hc_read inject", &down); !r.ok()) return r;
        hc_lo_kernel<<<lo_blocks, kThreads, 0, stream>>>(args.lo, inv_hc, rows * LR);
    }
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
    if (Result r = cuda::gemm(stream, gate, args.x, z_buf, rows, "gdn gate", &qkv); !r.ok()) return r;
    if (!cuda::prompt_bf16_two(stream, alpha, beta, args.x, alpha_buf, beta_buf, rows)) {
        if (Result r = cuda::gemm(stream, alpha, args.x, alpha_buf, rows, "gdn alpha"); !r.ok()) return r;
        if (Result r = cuda::gemm(stream, beta, args.x, beta_buf, rows, "gdn beta"); !r.ok()) return r;
    }
    unsigned conv_blocks = 0, norm_blocks = 0;
    if (!grid_blocks(C, kThreads, conv_blocks, e, "gdn conv")) return e;
    if (!grid_blocks(rows * 2 * HK, kWarps, norm_blocks, e, "gdn norm")) return e;
    if (cuda::prompt_gdn_chunks() && basalt::oldgpu::gdn_chunk_covers(static_cast<int>(S), static_cast<int>(HK), static_cast<int>(HV)) && K == 4) {
        static_assert(gdn_scratch_bytes(16, 64 * 128, 32, 128) - gdn_scratch_bytes(0, 64 * 128, 32, 128) ==
                          16 * (64 * 128 + 2 * 32 * 128 + 2 * 32) * 4 + basalt::oldgpu::gdn_chunk_bytes(16, 16, 32),
                      "the scratch holds the chunks' packets");
        uint8_t* work = reinterpret_cast<uint8_t*>(beta_buf + rows * HV);
        work += (256 - reinterpret_cast<uintptr_t>(work) % 256) % 256;
        // the convolution and the norm of q and k run inside
        basalt::oldgpu::gdn_chunk_solve(stream, {qkv_buf, conv.data, conv.fmt, conv.row_bytes, args.state + S * HV * S, plan.eps, alpha_buf, beta_buf, plan.dt_bias, plan.ssm_a, args.state, y_buf, work,
                                       static_cast<int>(rows), static_cast<int>(HK), static_cast<int>(HV)});
    } else {
        gdn_conv_kernel<<<conv_blocks, kThreads, 0, stream>>>(conv, qkv_buf, args.state + S * HV * S, rows, C);
        gdn_qk_norm_kernel<<<norm_blocks, kThreads, 0, stream>>>(qkv_buf, C, S, 2 * HK, rows * 2 * HK, plan.eps);
        GdnRecurrenceArgs ra{qkv_buf, alpha_buf, beta_buf, plan.dt_bias, plan.ssm_a, args.state, y_buf, rows, C, HK, HV, S};
        const dim3 grid(static_cast<unsigned>(kGdnState / kGdnColumns), static_cast<unsigned>(HV));
        gdn_recurrence_kernel<kGdnState><<<grid, kGdnColumns, 0, stream>>>(ra);
    }
    const bool rounded = cuda::prompt_round_gdn(stream, out, y_buf, z_buf, plan.norm_w, rows, plan.gate_silu, plan.eps);
    if (!rounded) cuda::gdn_close(stream, y_buf, z_buf, plan.norm_w, rows * HV, plan.gate_silu, plan.eps);
    if (Result r = launch_check("gdn"); !r.ok()) return r;
    return rounded ? cuda::prompt_rounded_product(stream, out, args.out, rows) : cuda::gemm(stream, out, y_buf, args.out, rows, "gdn out");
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

/// The key and value rows: a few by the row products, which have the bits of gemm out of the prompt arithmetic.  Before sm_70
/// only: on newer cards nobody timed it.
Result ple_products(backend::Device& device, const PleArgs& args, const MatView& key, const MatView& value, float* key_rows, float* value_rows) {
    if (device.caps().cc_major < 7 && args.rows <= kRowTokens && !cuda::prompt_arithmetic()) {
        const auto product = [&](const MatView& w, float* out) {
            RowProduct p;
            p.data = w.data, p.fmt = w.fmt, p.row_bytes = w.row_bytes;
            p.rows = p.out_stride = static_cast<int>(w.rows);
            p.cols = p.x_stride = static_cast<int>(w.cols);
            p.x = args.emb, p.out = out, p.tokens = args.rows;
            return p;
        };
        const RowProduct both[] = {product(key, key_rows), product(value, value_rows)};
        if (Result r = cuda::row_products_op(device, {both, 2, args.stream}); r.ok() || r.status != backend::Status::Refused) return r;
    }
    const auto stream = static_cast<cudaStream_t>(args.stream.handle);
    if (Result r = cuda::gemm(stream, key, args.emb, key_rows, args.rows, "ple key"); !r.ok()) return r;
    return cuda::gemm(stream, value, args.emb, value_rows, args.rows, "ple value");
}

Result ple_block_op(backend::Device& device, const PlePlan& plan, const PleArgs& args) {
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
    if (Result r = ple_products(device, args, key, value, key_rows, value_rows); !r.ok()) return r;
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
    float* g = args.gate != nullptr ? args.gate : u + rows * F;
    unsigned out_blocks = 0;
    if (!grid_blocks(rows * N, kThreads, out_blocks, e, "shared_expert_gated")) return e;
    if (Result r = cuda::gemm(stream, gate, args.x, h, rows, "shared gate"); !r.ok()) return r;
    if (Result r = cuda::gemm(stream, up, args.x, u, rows, "shared up", &gate); !r.ok()) return r;
    if (Result r = cuda::gemm(stream, gv, args.x, g, rows, "shared gate_vec"); !r.ok()) return r;
    const bool rounded = cuda::prompt_round_swiglu(stream, down, h, u, rows);
    if (!rounded) cuda::swiglu(stream, h, u, rows * F);
    if (Result r = rounded ? cuda::prompt_rounded_product(stream, down, args.out, rows) : cuda::gemm(stream, down, h, args.out, rows, "shared down"); !r.ok()) return r;
    if (args.gate == nullptr) row_gate_kernel<<<out_blocks, kThreads, 0, stream>>>(args.out, g, N, rows * N);
    return launch_check("shared_expert_gated");
}

// ---- a prompt's routes ---------------------------------------------------------------------------------------------
//
// The host took 4 ms a layer for 8,192 rows while the card waited.  A warp has a row: a lane keeps every 32nd logit.  The
// result must be router_topk_rows()'s, which takes the host library's FP64 exponentials.  FP64 took 0.56 ms for 8,192 rows on an
// RTX A4000, so the card computes in pairs of FP32 values (backend_ext_pair.cuh) and settles a row only where their error cannot
// change a float; the host gets the others.  That the card routes a prompt's rows is Basalt's (route_kernel,
// src/models/qwen4exp/prefill/kernels_body_moe.inc, Basalt-Ampere 4aaccf2ab, MIT), which does it in FP32; written new for the
// host's bits.

constexpr int kRouteLane = 16;   // logits a lane: 512 experts, or 8 of them: 256
constexpr int kRouteTop = 32;    // one chosen expert a lane
constexpr float kRouteFinite = std::numeric_limits<float>::max();
constexpr int kRouteNone = std::numeric_limits<int>::max();

/// The margin of a chosen expert's chance, for each unit its score lies below the best one, and one more: four times the bound
/// of the pairs' exponential, whose worst error, with the product, was 0.6 of that bound.
constexpr float kRouteExpError = 0x1p-44f;
/// The margin of one over the sum of a row's exponentials and of a chance over the chosen ones' sum: four times the worst
/// error of 360,000 rows of 256 and 512 random scores.
constexpr float kRouteSumError = 0x1p-43f;

template <class T>
__device__ __forceinline__ T warp_from(T v, int lane) {
    return __shfl_sync(0xffffffffu, v, lane);
}

__device__ __forceinline__ pair::Pair warp_from(pair::Pair v, int lane) {
    return {__shfl_sync(0xffffffffu, v.h, lane), __shfl_sync(0xffffffffu, v.l, lane)};
}

__device__ __forceinline__ pair::Pair warp_sum(pair::Pair v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = pair::add(v, {__shfl_xor_sync(0xffffffffu, v.h, m), __shfl_xor_sync(0xffffffffu, v.l, m)});
    return v;
}

template <int REG>
__global__ void route_rows_kernel(RouteRowsArgs a) {
    const int row = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= a.rows) return;
    const int lane = static_cast<int>(threadIdx.x) & 31, k = a.top_k;
    const float* const l = a.logits + static_cast<int64_t>(row) * a.n_expert;
    float v[REG];
    pair::Pair e[REG];
    bool host = lane == a.lone_lane;   // the row is left to the host: a lane's own word until the warp asks all of them
    float most = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        v[i] = l[lane + i * 32];
        host = host || !(fabsf(v[i]) <= kRouteFinite);
        most = fmaxf(most, v[i]);
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, m));
    pair::Pair sum{0.0f, 0.0f};
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        e[i] = pair::exp_of_difference(v[i], most);
        sum = pair::add(sum, e[i]);
    }
    float inv = 0.0f;
    const bool scaled = pair::settles(pair::quotient(1.0f, warp_sum(sum)), kRouteSumError, inv);
    host = host || !scaled;

    // the k highest logits, the lower expert first among equals: lane j keeps the j-th
    uint32_t taken = 0;
    float score = 0.0f, p = 0.0f;
    int32_t expert = 0;
    for (int rank = 0; rank < k; ++rank) {
        float best = -INFINITY;
        int at = -1;
#pragma unroll
        for (int i = 0; i < REG; ++i)
            if ((taken >> i & 1u) == 0 && (at < 0 || v[i] > best)) best = v[i], at = i;
        int ex = at < 0 ? kRouteNone : lane + at * 32;
        const pair::Pair mine = at < 0 ? pair::Pair{0.0f, 0.0f} : e[at];
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, m);
            const int there = __shfl_xor_sync(0xffffffffu, ex, m);
            if (other > best || (other == best && there < ex)) best = other, ex = there;
        }
        const int owner = ex & 31;
        if (owner == lane) taken |= 1u << (ex >> 5);
        const pair::Pair chance = pair::times(warp_from(mine, owner), inv);
        if (rank == lane) {
            score = best, expert = ex;
            const bool certain = pair::settles(chance, kRouteExpError * (1.0f + (most - best)), p);
            host = host || !certain;
        }
    }
    // the host looks again at experts whose scores are this close to the last one chosen, with a margin of half this one
    const float least = warp_from(score, k - 1);
    const float near = least - 2e-6f * (1.0f + fabsf(least) + (most - least));
    int close = 0;
#pragma unroll
    for (int i = 0; i < REG; ++i) close += static_cast<int>(v[i] >= near);
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) close += __shfl_xor_sync(0xffffffffu, close, m);
    // by every lane: `host` differs between the lanes here (a lane's own rounding check), and a shuffle that some of them skip
    // behind || is never answered: the kernel then stands still on cards from sm_70 on
    const float last = warp_from(p, k - 1);
    host = host || close > k || last < 1e-30f;

    // in the order of p, the lower expert first among equals
    int place = 0;
    for (int j = 0; j < k; ++j) {
        const float pj = warp_from(p, j);
        const int32_t ej = warp_from(expert, j);
        place += static_cast<int>(pj > p || (pj == p && ej < expert));
    }
    float w = 0.0f;
    int32_t id = 0;
    for (int j = 0; j < k; ++j) {
        const float pj = warp_from(p, j);
        const int32_t ej = warp_from(expert, j);
        if (warp_from(place, j) == lane) w = pj, id = ej;
    }
    if (a.renorm) {
        pair::Pair s{0.0f, 0.0f};
        for (int j = 0; j < k; ++j) s = pair::add(s, {warp_from(w, j), 0.0f});
        const bool certain = lane >= k || pair::settles(pair::quotient(w, s), kRouteSumError, w);
        host = host || !certain || s.h < 0x1p-13f;   // the host's sum is at least 2^-14
    }
    host = __any_sync(0xffffffffu, static_cast<int>(host)) != 0;
    // `host` is the whole warp's word from here on.  The row's logits go with the routes, while there is room.
    if (host && a.spill.count != nullptr) {
        int slot = lane == 0 ? atomicAdd(a.spill.count, 1) : 0;
        slot = warp_from(slot, 0);
        if (slot < a.spill.rows) {
            if (lane == 0) a.spill.row[slot] = row;
#pragma unroll
            for (int i = 0; i < REG; ++i) a.spill.logits[static_cast<int64_t>(slot) * a.n_expert + lane + i * 32] = v[i];
        }
    }
    if (lane >= k) return;
    a.ids[static_cast<int64_t>(row) * k + lane] = host && lane == 0 ? kRouteOnHost : id;
    a.weights[static_cast<int64_t>(row) * k + lane] = w;
}

Result route_rows_op(backend::Device&, const RouteRowsArgs& args) {
    if (args.rows == 0) return {};
    if (args.rows < 0 || args.n_expert <= 0 || args.top_k <= 0 || args.top_k > args.n_expert) return err("route_rows: invalid geometry");
    if (args.logits == nullptr || args.ids == nullptr || args.weights == nullptr) return err("route_rows: null argument");
    if (args.spill.count != nullptr && (args.spill.row == nullptr || args.spill.logits == nullptr || args.spill.rows < 0)) return err("route_rows: invalid spill");
    if ((args.n_expert != 32 * 8 && args.n_expert != 32 * kRouteLane) || args.top_k > kRouteTop)
        return backend::not_implemented("qwen4exp extension: route_rows: 256 or 512 experts, others are routed on the host");
    const auto stream = static_cast<cudaStream_t>(args.stream.handle);
    const unsigned blocks = static_cast<unsigned>((args.rows + kWarps - 1) / kWarps);
    if (args.n_expert == 32 * 8) route_rows_kernel<8><<<blocks, kThreads, 0, stream>>>(args);
    else route_rows_kernel<kRouteLane><<<blocks, kThreads, 0, stream>>>(args);
    return launch_check("route_rows");
}

// ---- the sums of the routed experts ------------------------------------------------------------------------------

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
    if (a.gate != nullptr) {
        const float g = math::sigmoid(a.gate[a.rows[j]]);
        sum = make_float4(sum.x * g, sum.y * g, sum.z * g, sum.w * g);
    }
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
        &linear_op,    &rms_norm_op,     &add_rows_op,
        &hc_read_op,   &hc_write_op,     &gdn_step_op,    &gdn_chunk_op,
        &qsa_index_append_op, &qsa_select_op, &qsa_decode_attn_op, &qsa_prompt_attn_op,
        &ple_block_op, &shared_expert_gated_op, &routed_sum_op,
        &prompt_products_op, &prompt_experts_op,
        &row_products_op, &row_hc_open_op, &row_gdn_op, &row_gdn_keep_op, &row_history_keep_op, &row_best_op, &routed_add_op,
        &norm_rope_op, &row_hc_read_op, &route_rows_op,
    };
    return ops;
}
}  // namespace

Result fetch_table(cudaStream_t stream, void* dst, const void* host, size_t bytes) {
    return fetch_table_words(stream, static_cast<uint32_t*>(dst), static_cast<const uint32_t*>(host), static_cast<int64_t>(bytes / 4));
}

void gdn_close(cudaStream_t stream, float* y, const float* z, const float* norm_w, int64_t heads, bool gate_silu, float eps) {
    gdn_close_kernel<<<static_cast<unsigned>((heads + kWarps - 1) / kWarps), kThreads, 0, stream>>>(y, z, norm_w, kGdnState, heads, gate_silu, eps);
}

void swiglu(cudaStream_t stream, float* gate, const float* up, int64_t total) {
    swiglu_kernel<<<static_cast<unsigned>((total + kThreads - 1) / kThreads), kThreads, 0, stream>>>(gate, up, total);
}

bool prompt_hc_sums(const HcPlan& plan) { return prompt_arithmetic() && hc_by_row(plan); }

const Ops& phase1_ops() { return portable_ops(); }

void load_block_kernels() {
    oldgpu::load_kernels(rms_norm_kernel, hc_norm_kernel, hc_norm_row_kernel<false, false>, hc_norm_row_kernel<true, false>, hc_norm_row_kernel<false, true>, hc_lo_kernel, hc_mix_kernel, hc_write_kernel, gdn_conv_kernel,
                         gdn_qk_norm_kernel, gdn_recurrence_kernel<kGdnState>, gdn_close_kernel, fetch_table_kernel, ple_gate_kernel,
                         ple_conv_kernel, ple_history_kernel, swiglu_kernel, row_gate_kernel, routed_add_kernel, route_rows_kernel<8>, route_rows_kernel<kRouteLane>);
}

}  // namespace cuda

}  // namespace basalt::models::qwen4exp::backend_ext
