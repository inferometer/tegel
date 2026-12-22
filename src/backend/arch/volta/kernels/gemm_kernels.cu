// src/backend/arch/volta/kernels/gemm_kernels.cu - generic quant GEMM/MMVQ fallback + norm/activation kernels for
// Volta (sm_70/sm_72).
//
// Paths (both are correctness-first generic fallbacks; this backend emits no tensor-core tiles yet even though Volta
// has FP16 HMMA/WMMA hardware):
//   1. gemm_generic_kernel: warp-dot GEMM over any supported format (element F32/F16/BF16/I8/F8_E4M3 or block
//      formats Q4_0..Q6_K/IQ4_NL/IQ4_XS/Q2_0/NVFP4/MXFP4/MXFP8), decoding each weight element on the fly in scalar
//      code. F16 weights decode through the native half conversion (`__half2float`, F2F on sm_70/72); BF16/FP8/FP4
//      are exact software tables in quant_math.hpp. 4 output rows x 4 token rows per 128-thread block (one warp per
//      row). FP32 accumulation throughout (no half2 arithmetic).
//   2. gemm_int8_warp_kernel: Q8_0 / I8 weights with in_dim % 32 == 0 use one warp per (output row, token row),
//      quantizing the activation row per 32-value block and running a 4x int8 dot. Volta has `__dp4a`
//      (`dp4a.s32.s32`, 4x int8 MAC per lane; sm_61+ instruction): the helper below emits `__dp4a` on sm_70/sm_72
//      and keeps an exact scalar byte-product fallback only for non-device/host passes. It is the int8 GEMV/GEMM
//      fallback on both cards (SupportLevel::Native Q8_0/I8 on sm_70/sm_72). Volta has no INT8 tensor-core IMMA
//      (that is Turing sm_75+), so dp4a is the only int8 dot instruction here.
//
// Attribution: structure adapted from the Inferrum Ampere backend's kernels/gemm_kernels.cu (T4, fork-owned) and
// the Inferrum Pascal backend's kernels/gemm_kernels.cu (T7, fork-owned), whose generic warp-dot path follows the
// Basalt/ggml block decoders and 2TimesMeta/basalt-sm86-port's sm86 fallback concepts (MIT). The sm86
// `mma.sync.aligned.m16n8k32` branch is removed and replaced by the dp4a warp path described above; the dp4a
// instruction is the sm_61+ `__dp4a` intrinsic (also used by chris83-dev/lapilli-v100's `volta_compat.cuh` dp4a
// helpers and documented in its `docs/v100.md` as the V100 integer dot path). No donor code is copied verbatim.
#include "../volta.hpp"

#include "vol_cvt.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace basalt::backend::arch::volta {
namespace {

/// Weight element decode used by the generic kernels: F16 uses the native half conversion, everything else the
/// shared scalar table decoders.
__device__ __forceinline__ float decode_weight_elem(QuantFormat fmt, const uint8_t* blk, int idx) {
    if (fmt == QuantFormat::F16) {
        const __half h = __ushort_as_half(vol_rd16(blk + idx * 2));
        return __half2float(h);
    }
    return vol_decode_elem(fmt, blk, idx);
}

struct GemmDev {
    const uint8_t* w;
    QuantFormat fmt;
    int64_t out_dim;
    int64_t in_dim;
    int64_t row_bytes;
    int block_elems;
    int block_bytes;
    int64_t nblocks;
    bool element;
    const float* scales;
    bool row_scales_format;
    const float* x;
    int64_t x_stride;
    float* out;
    int64_t out_stride;
    const float* bias;
    const float* residual;
    float out_scale;
    float softcap;
    bool out_bf16;
    int rows;
};

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ void store_epilogue(const GemmDev& g, int64_t row, int64_t o, float acc, int lane) {
    float v = acc;
    if (g.scales != nullptr && g.row_scales_format) v *= g.scales[o];
    if (g.bias != nullptr) v += g.bias[o];
    if (g.residual != nullptr) v += g.residual[row * g.out_stride + o];
    v *= g.out_scale;
    if (g.softcap > 0.0f) v = g.softcap * tanhf(v / g.softcap);
    if (lane == 0) {
        if (g.out_bf16) {
            reinterpret_cast<uint16_t*>(g.out)[row * g.out_stride + o] = vol_f32_to_bf16(v);
        } else {
            g.out[row * g.out_stride + o] = v;
        }
    }
}

// Generic warp dot: 4 output rows per block (one warp each), 4 token rows per grid.y tile. Weight values are
// decoded once per (warp, k position) and reused across the 4 token rows. All lanes stay converged at warp_sum.
__global__ void __launch_bounds__(128) gemm_generic_kernel(GemmDev g) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t o = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    if (o >= g.out_dim) return;
    const int64_t t0 = static_cast<int64_t>(blockIdx.y) * 4;
    const int nvalid = static_cast<int>(min(static_cast<int64_t>(4), static_cast<int64_t>(g.rows) - t0));
    if (nvalid <= 0) return;
    const uint8_t* wrow = g.w + static_cast<int64_t>(o) * g.row_bytes;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float* xrow[4];
    for (int t = 0; t < 4; ++t) xrow[t] = g.x + (t < nvalid ? (t0 + t) : t0) * g.x_stride;
    float global_scale = 1.0f;
    if (g.scales != nullptr && !g.row_scales_format) global_scale = g.scales[0];
    if (g.element) {
        const int eb = g.block_bytes;
        for (int64_t j = lane; j < g.in_dim; j += 32) {
            // Per-row scales (I8/F8_E4M3) are applied once in store_epilogue.
            const float wv = decode_weight_elem(g.fmt, wrow + j * eb, 0);
            const int nt = nvalid;
            for (int t = 0; t < nt; ++t) acc[t] += wv * xrow[t][j];
        }
    } else {
        for (int64_t b = 0; b < g.nblocks; ++b) {
            const uint8_t* bp = wrow + b * g.block_bytes;
            const int64_t base = b * g.block_elems;
            for (int i = lane; i < g.block_elems; i += 32) {
                const int64_t j = base + i;
                if (j >= g.in_dim) break;
                const float wv = vol_decode_elem(g.fmt, bp, i) * global_scale;
                const int nt = nvalid;
                for (int t = 0; t < nt; ++t) acc[t] += wv * xrow[t][j];
            }
        }
    }
    for (int t = 0; t < nvalid; ++t) {
        const float sum = warp_sum(acc[t]);
        store_epilogue(g, t0 + t, o, sum, lane);
    }
}

// ---- int8 (Q8_0 / I8) warp GEMV/GEMM: __dp4a (Volta has the instruction; no int8 tensor cores) ---------------
//
// Four 8-lane groups per warp each process one 32-element k-block per loop iteration (group g handles block
// base + g, lane-in-group sub owns elements 4*sub .. 4*sub+3). The per-block activation scale is derived from the
// 8-lane group's amax with xor shuffles (masks 1/2/4 stay inside the group; the full-warp mask and uniform loop keep
// all 32 lanes active at every shuffle so Volta's shfl.sync semantics hold). After the uniform loop the four
// groups' partial sums reduce across the warp.

struct Int8GemmDev {
    const uint8_t* w;
    bool is_q8;                        // true: Q8_0 blocks (34 B: fp16 d + 32 int8), false: raw I8 bytes
    int64_t out_dim;
    int64_t in_dim;                    // multiple of 32 (host-enforced)
    int64_t row_bytes;
    const float* scales;               // Q8_0: optional global scale [1]; I8: optional row scales [out_dim]
    const float* x;
    int64_t x_stride;
    float* out;
    int64_t out_stride;
    const float* bias;
    const float* residual;
    float out_scale;
    float softcap;
    bool out_bf16;
    int rows;
};

__device__ __forceinline__ int vol_dp4a_ss(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    // Non-device/host pass only: exact same 4-byte signed dot with scalar integer multiplies. Every Volta cubin
    // (sm_70/sm_72) satisfies __CUDA_ARCH__ >= 700 and takes the __dp4a branch above.
    const int a0 = static_cast<int>(static_cast<int8_t>(a & 0xFF));
    const int a1 = static_cast<int>(static_cast<int8_t>((a >> 8) & 0xFF));
    const int a2 = static_cast<int>(static_cast<int8_t>((a >> 16) & 0xFF));
    const int a3 = static_cast<int>(static_cast<int8_t>((a >> 24) & 0xFF));
    const int b0 = static_cast<int>(static_cast<int8_t>(b & 0xFF));
    const int b1 = static_cast<int>(static_cast<int8_t>((b >> 8) & 0xFF));
    const int b2 = static_cast<int>(static_cast<int8_t>((b >> 16) & 0xFF));
    const int b3 = static_cast<int>(static_cast<int8_t>((b >> 24) & 0xFF));
    return c + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
#endif
}

__device__ __forceinline__ int quant_i8(float v, float inv) {
    float q = roundf(v * inv);
    if (q > 127.0f) q = 127.0f;
    if (q < -127.0f) q = -127.0f;
    return static_cast<int>(static_cast<int8_t>(q));
}

__global__ void __launch_bounds__(128) gemm_int8_warp_kernel(Int8GemmDev g) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t o = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    if (o >= g.out_dim) return;
    const int t = static_cast<int>(blockIdx.y);
    if (t >= g.rows) return;

    const int group = lane >> 3;  // 0..3: k-block slot inside the 4-block iteration
    const int sub = lane & 7;     // 0..7: 4-byte lane inside the 32-element block
    const int64_t nblocks = g.in_dim >> 5;
    const uint8_t* wrow = g.w + static_cast<int64_t>(o) * g.row_bytes;
    const float* xrow = g.x + static_cast<int64_t>(t) * g.x_stride;

    float acc = 0.0f;
    for (int64_t base = 0; base < nblocks; base += 4) {
        const int64_t kb = base + group;
        const bool active = kb < nblocks;
        float xv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t wq = 0;
        float wscale = 1.0f;
        if (active) {
            const int64_t j0 = kb * 32 + sub * 4;
            xv[0] = xrow[j0 + 0];
            xv[1] = xrow[j0 + 1];
            xv[2] = xrow[j0 + 2];
            xv[3] = xrow[j0 + 3];
            if (g.is_q8) {
                const uint8_t* blk = wrow + kb * 34;
                wscale = vol_fp16_to_f32(vol_rd16(blk));
                wq = vol_rd32(blk + 2 + sub * 4);
            } else {
                wq = vol_rd32(wrow + kb * 32 + sub * 4);
            }
        }
        // Per-32-block activation abs-max across the 8 lanes of this group (xor masks 1,2,4 never cross the group).
        float amax = fmaxf(fmaxf(fabsf(xv[0]), fabsf(xv[1])), fmaxf(fabsf(xv[2]), fabsf(xv[3])));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        const float xs = amax > 0.0f ? amax / 127.0f : 0.0f;
        const float xinv = xs > 0.0f ? 1.0f / xs : 0.0f;
        const uint32_t x0 = static_cast<uint32_t>(static_cast<uint8_t>(quant_i8(xv[0], xinv)));
        const uint32_t x1 = static_cast<uint32_t>(static_cast<uint8_t>(quant_i8(xv[1], xinv)));
        const uint32_t x2 = static_cast<uint32_t>(static_cast<uint8_t>(quant_i8(xv[2], xinv)));
        const uint32_t x3 = static_cast<uint32_t>(static_cast<uint8_t>(quant_i8(xv[3], xinv)));
        const uint32_t xq = x0 | (x1 << 8) | (x2 << 16) | (x3 << 24);
        if (active) {
            const int dot = vol_dp4a_ss(static_cast<int>(wq), static_cast<int>(xq), 0);
            acc += static_cast<float>(dot) * wscale * xs;
        }
    }
    // All 32 lanes converge here after the uniform block loop.
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        float v = acc;
        if (g.scales != nullptr) v *= g.is_q8 ? g.scales[0] : g.scales[o];
        if (g.bias != nullptr) v += g.bias[o];
        if (g.residual != nullptr) v += g.residual[static_cast<int64_t>(t) * g.out_stride + o];
        v *= g.out_scale;
        if (g.softcap > 0.0f) v = g.softcap * tanhf(v / g.softcap);
        if (g.out_bf16) {
            reinterpret_cast<uint16_t*>(g.out)[static_cast<int64_t>(t) * g.out_stride + o] = vol_f32_to_bf16(v);
        } else {
            g.out[static_cast<int64_t>(t) * g.out_stride + o] = v;
        }
    }
}

__global__ void __launch_bounds__(128) rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                      float* __restrict__ out, int64_t rows, int64_t cols,
                                                      int64_t x_stride, int64_t out_stride, float eps) {
    __shared__ float red[128];
    const int64_t row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const float* xr = x + row * x_stride;
    float ss = 0.0f;
    for (int64_t j = tid; j < cols; j += blockDim.x) {
        const float v = xr[j];
        ss += v * v;
    }
    red[tid] = ss;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    const float mean = red[0] / static_cast<float>(cols);
    const float inv = rsqrtf(mean + eps);
    float* orow = out + row * out_stride;
    for (int64_t j = tid; j < cols; j += blockDim.x) {
        float v = xr[j] * inv;
        if (w != nullptr) v *= w[j];
        orow[j] = v;
    }
}

__global__ void activation_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                  float* __restrict__ out, int64_t count, ActivationKind act, float clamp,
                                  float gate_softcap, float up_softcap, bool ungated) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    if (ungated) {
        // Gate-less experts/shared expert: activation_single(up); gate and gate_softcap are unused.
        float u = up[i];
        if (up_softcap > 0.0f) u = up_softcap * tanhf(u / up_softcap);
        out[i] = vol_activation_ungated(act, u, clamp);
        return;
    }
    float g = gate[i];
    float u = up != nullptr ? up[i] : 1.0f;
    if (gate_softcap > 0.0f) g = gate_softcap * tanhf(g / gate_softcap);
    if (up_softcap > 0.0f) u = up_softcap * tanhf(u / up_softcap);
    out[i] = vol_activation(act, g, u, clamp);
}

__global__ void gate_mul_kernel(const float* __restrict__ attn, const float* __restrict__ gate,
                                float* __restrict__ out, int rows, int n_head, int head_dim, int gate_stride,
                                const float* __restrict__ gate_bias) {
    const int64_t total = static_cast<int64_t>(rows) * n_head * head_dim;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int d = static_cast<int>(i % head_dim);
    const int64_t t = i / head_dim;
    const int h = static_cast<int>(t % n_head);
    const int64_t r = t / n_head;
    float g = gate[r * gate_stride + static_cast<int64_t>(h) * 2 * head_dim + head_dim + d];
    if (gate_bias != nullptr) g += gate_bias[d];
    out[i] = attn[i] * (1.0f / (1.0f + expf(-g)));
}

unsigned ceil_div_u(unsigned a, unsigned b) { return (a + b - 1) / b; }

}  // namespace

Result launch_gemm(void* stream, const GemmLaunchArgs& a) {
    if (a.weight == nullptr || a.x == nullptr || a.out == nullptr) {
        return error("volta gemm: weight/x/out pointer is null");
    }
    if (!vol_format_is_supported(a.fmt)) {
        return refused(std::string("volta gemm: unsupported weight format ") + quant_format_name(a.fmt));
    }
    if (a.out_dim <= 0 || a.in_dim <= 0 || a.rows <= 0) return error("volta gemm: invalid dims");
    int elems = 0, bytes = 0;
    if (!vol_format_geometry(a.fmt, elems, bytes)) return error("volta gemm: no block geometry");
    const bool element = vol_format_is_element(a.fmt);
    const int64_t row_bytes = a.row_bytes > 0 ? a.row_bytes : vol_format_row_bytes(a.fmt, a.in_dim);
    if (row_bytes <= 0) return error("volta gemm: invalid row_bytes");

    // Q8_0 / I8 warp int8 path (__dp4a on sm_70/sm_72); requires 32-value blocks.
    if ((a.fmt == QuantFormat::Q8_0 || a.fmt == QuantFormat::I8) && (a.in_dim % 32) == 0 && a.out_dim >= 1 &&
        a.rows <= 65535) {
        if (a.fmt == QuantFormat::Q8_0) {
            const int64_t expect = (a.in_dim / 32) * 34;
            if (row_bytes < expect) return error("volta gemm: Q8_0 row_bytes smaller than packed blocks");
        } else if (row_bytes < a.in_dim) {
            return error("volta gemm: I8 row_bytes smaller than cols");
        }
        Int8GemmDev ig{};
        ig.w = static_cast<const uint8_t*>(a.weight);
        ig.is_q8 = a.fmt == QuantFormat::Q8_0;
        ig.out_dim = a.out_dim;
        ig.in_dim = a.in_dim;
        ig.row_bytes = row_bytes;
        ig.scales = a.scales;
        ig.x = a.x;
        ig.x_stride = a.x_stride > 0 ? a.x_stride : a.in_dim;
        ig.out = a.out;
        ig.out_stride = a.out_stride > 0 ? a.out_stride : a.out_dim;
        ig.bias = a.bias;
        ig.residual = a.residual;
        ig.out_scale = a.out_scale;
        ig.softcap = a.softcap;
        ig.out_bf16 = a.out_bf16;
        ig.rows = a.rows;
        const dim3 grid(static_cast<unsigned>((a.out_dim + 3) / 4), static_cast<unsigned>(a.rows));
        gemm_int8_warp_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(ig);
        return check_launch(stream, "gemm_int8_warp");
    }

    GemmDev g{};
    g.w = static_cast<const uint8_t*>(a.weight);
    g.fmt = a.fmt;
    g.out_dim = a.out_dim;
    g.in_dim = a.in_dim;
    g.row_bytes = row_bytes;
    g.block_elems = elems;
    g.block_bytes = bytes;
    g.nblocks = element ? 0 : (a.in_dim + elems - 1) / elems;
    g.element = element;
    g.scales = a.scales;
    g.row_scales_format = element && vol_format_uses_row_scales(a.fmt);
    g.x = a.x;
    g.x_stride = a.x_stride > 0 ? a.x_stride : a.in_dim;
    g.out = a.out;
    g.out_stride = a.out_stride > 0 ? a.out_stride : a.out_dim;
    g.bias = a.bias;
    g.residual = a.residual;
    g.out_scale = a.out_scale;
    g.softcap = a.softcap;
    g.out_bf16 = a.out_bf16;
    g.rows = a.rows;
    const dim3 grid(static_cast<unsigned>((a.out_dim + 3) / 4), static_cast<unsigned>((a.rows + 3) / 4));
    gemm_generic_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(g);
    return check_launch(stream, "gemm");
}

Result launch_rmsnorm(void* stream, const NormLaunchArgs& a) {
    if (a.x == nullptr || a.out == nullptr || a.rows <= 0 || a.cols <= 0) {
        return error("volta rmsnorm: invalid args");
    }
    const int64_t xs = a.x_stride > 0 ? a.x_stride : a.cols;
    const int64_t os = a.out_stride > 0 ? a.out_stride : a.cols;
    rmsnorm_kernel<<<static_cast<unsigned>(a.rows), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        a.x, a.weight, a.out, a.rows, a.cols, xs, os, a.eps > 0.0f ? a.eps : 1e-6f);
    return check_launch(stream, "rmsnorm");
}

Result launch_activation(void* stream, const ActivationLaunchArgs& a) {
    if (a.out == nullptr || a.count <= 0) return error("volta activation: invalid args");
    if (a.ungated) {
        if (a.up == nullptr || !vol_activation_ungated_supported(a.act)) {
            return error("volta activation: ungated mode needs up and an ungated activation kind");
        }
        if (a.gate_softcap != 0.0f) return error("volta activation: gate_softcap set in ungated mode");
    } else if (a.gate == nullptr) {
        return error("volta activation: invalid args");
    }
    const unsigned blocks = ceil_div_u(static_cast<unsigned>((a.count + 255) / 256), 1);
    activation_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(a.gate, a.up, a.out, a.count, a.act,
                                                                              a.clamp, a.gate_softcap, a.up_softcap,
                                                                              a.ungated);
    return check_launch(stream, "activation");
}

Result launch_gate_mul(void* stream, const float* attn, const float* gate, float* out, int rows, int n_head,
                       int head_dim, int gate_stride, const float* gate_bias) {
    if (attn == nullptr || gate == nullptr || out == nullptr || rows <= 0 || n_head <= 0 || head_dim <= 0) {
        return error("volta gate_mul: invalid args");
    }
    const int64_t total = static_cast<int64_t>(rows) * n_head * head_dim;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    gate_mul_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(attn, gate, out, rows, n_head, head_dim,
                                                                            gate_stride, gate_bias);
    return check_launch(stream, "gate_mul");
}

}  // namespace basalt::backend::arch::volta
