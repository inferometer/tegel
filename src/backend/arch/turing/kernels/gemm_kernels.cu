// src/backend/arch/turing/kernels/gemm_kernels.cu - generic quant GEMM/MMVQ fallback + norm/activation kernels
// and Turing-specific Q8_0/I8 and F16 tensor-core paths (sm_75).
//
// The generic warp-dot path decodes supported block formats on the fly inside a warp-dot tile (4 output rows x 4
// token rows per 128-thread block) and is the correctness fallback for every stage and every format. Turing-specific
// accelerations (no cp.async, no sm_80+ mma shapes, no BF16/FP8/FP4 hardware):
//   * Q8_0/I8 prompt GEMM (rows >= 8, in_dim % 32 == 0): 64x64 tile with the Ampere/2TimesMeta sm86 tile structure,
//     but its m16n8k32 s8 MMA is lowered to four sm_75 IMMA `mma.sync.aligned.m8n8k16` calls (kernels/turing_mma.cuh,
//     register mapping from jackhax/basalt PR #2991 `turing_mma.cuh` / llama.cpp ggml-cuda Turing branch, MIT).
//   * Q8_0/I8 small-row GEMV (rows < 8, in_dim % 32 == 0): one warp per output row, int8 activations quantized per
//     32-element block and multiplied with `__dp4a` (Turing dp4a int8 dot).
//   * F16 prompt GEMM (rows >= 8, in_dim % 16 == 0): 64x64 tile using an m16n8k16-shaped FP16 fragment lowered to
//     two sm_75 HMMA `mma.sync.aligned.m16n8k8` instructions (jackhax `turing_mma_f16`, Wixely half_mma.cuh).
// All other formats (including software-decoded NVFP4/MXFP4/MXFP8/F8_E4M3/K-quants/IQ4) use the generic warp-dot
// path.
#include "../turing.hpp"

#include "cvt_turing.cuh"
#include "turing_mma.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace basalt::backend::arch::turing {
namespace {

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
            reinterpret_cast<uint16_t*>(g.out)[row * g.out_stride + o] = tur_f32_to_bf16(v);
        } else {
            g.out[row * g.out_stride + o] = v;
        }
    }
}

// Generic warp dot: 4 output rows per block (one warp each), 4 token rows per grid.y tile. Weight values are
// decoded once per (warp, k position) and reused across the 4 token rows. Valid on sm_75: pure scalar/shuffle math.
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
    float row_scale = 1.0f;
    if (g.scales != nullptr) {
        if (g.row_scales_format)
            row_scale = g.scales[o];
        else
            global_scale = g.scales[0];
    }
    if (g.element) {
        const int eb = g.block_bytes;
        for (int64_t j = lane; j < g.in_dim; j += 32) {
            const float wv = tur_decode_elem(g.fmt, wrow + j * eb, 0) * row_scale;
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
                const float wv = tur_decode_elem(g.fmt, bp, i) * global_scale;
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
        out[i] = tur_activation_ungated(act, u, clamp);
        return;
    }
    float g = gate[i];
    float u = up != nullptr ? up[i] : 1.0f;
    if (gate_softcap > 0.0f) g = gate_softcap * tanhf(g / gate_softcap);
    if (up_softcap > 0.0f) u = up_softcap * tanhf(u / up_softcap);
    out[i] = tur_activation(act, g, u, clamp);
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

// ---- Turing Q8_0 / I8 tensor-core prompt GEMM (m8n8k16 IMMA lowering) ----------------------------------------
//
// Tile structure adapted from the T4 Ampere backend's gemm_mma_q8_i8_kernel (itself adapted from
// 2TimesMeta/basalt-sm86-port's q8_gemm.cu/i8_gemm.cu sm86 branches and giocom/basalt-3060X2, MIT). The sm_80
// m16n8k32 s8 MMA is replaced by the four-instruction sm_75 m8n8k16 lowering in kernels/turing_mma.cuh
// (jackhax/basalt PR #2991 `turing_mma.cuh`, MIT; llama.cpp ggml-cuda Turing branch). No cp.async is used; shared
// memory is staged with ordinary loads/__syncthreads (sm_75 has no cp.async).

struct MmaGemmDev {
    const uint8_t* w;
    QuantFormat fmt;                 // Q8_0 or I8
    int64_t out_dim;
    int64_t in_dim;
    int64_t row_bytes;
    const float* scales;             // Q8_0: optional global scale; I8: optional row scales [out_dim]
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

__global__ void __launch_bounds__(128) gemm_mma_q8_i8_kernel(MmaGemmDev g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    __shared__ __align__(16) int8_t sa[64][32];
    __shared__ __align__(16) int8_t sb[64][32];
    __shared__ float a_scale[64];
    __shared__ float w_scale[64];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;   // 0..1
    const int wn = warp & 1;    // 0..1
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int t0 = static_cast<int>(blockIdx.y) * 64;
    const int r0 = static_cast<int>(blockIdx.x) * 64;
    const int k_blocks = static_cast<int>(g.in_dim >> 5);
    const bool is_q8 = g.fmt == QuantFormat::Q8_0;
    const int64_t w_row_bytes = g.row_bytes;

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.0f;

    for (int kb = 0; kb < k_blocks; ++kb) {
        const int k0 = kb * 32;
        // Load weight tile B: one 16-byte chunk per thread (64 rows x 2 chunks = 128 threads).
        {
            const int row = tid >> 1;
            const int half = tid & 1;
            const int orow = r0 + row;
            int4 val = make_int4(0, 0, 0, 0);
            float ws = 1.0f;
            if (orow < g.out_dim) {
                const uint8_t* wrow = g.w + static_cast<int64_t>(orow) * w_row_bytes;
                if (is_q8) {
                    const uint8_t* blk = wrow + static_cast<int64_t>(kb) * 34;
                    // Q8_0 scales are 2-byte fp16 headers, so the int8 payload is not 16-byte aligned;
                    // assemble the staged tile with byte-safe 4-byte loads.
                    const uint8_t* q = blk + 2 + half * 16;
                    val = make_int4(static_cast<int>(tur_rd32(q)), static_cast<int>(tur_rd32(q + 4)),
                                    static_cast<int>(tur_rd32(q + 8)), static_cast<int>(tur_rd32(q + 12)));
                    ws = tur_fp16_to_f32(tur_rd16(blk));
                    if (g.scales != nullptr) ws *= g.scales[0];
                } else {
                    val = *reinterpret_cast<const int4*>(wrow + k0 + half * 16);
                    ws = g.scales != nullptr ? g.scales[orow] : 1.0f;
                }
            }
            *reinterpret_cast<int4*>(&sb[row][half * 16]) = val;
            w_scale[row] = ws;
        }
        // Quantize activation tile A: first 64 threads, one token row each (amax -> int8 per 32-block).
        if (tid < 64) {
            const int row = tid;
            const int trow = t0 + row;
            float vals[32];
            float amax = 0.0f;
            if (trow < g.rows) {
                const float* xr = g.x + static_cast<int64_t>(trow) * g.x_stride + k0;
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    vals[i] = xr[i];
                    const float a = fabsf(vals[i]);
                    if (a > amax) amax = a;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 32; ++i) vals[i] = 0.0f;
            }
            const float sc = amax > 0.0f ? amax / 127.0f : 0.0f;
            const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
            a_scale[row] = sc;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                float q = roundf(vals[i] * inv);
                if (q > 127.0f) q = 127.0f;
                if (q < -127.0f) q = -127.0f;
                sa[row][i] = static_cast<int8_t>(q);
            }
        }
        __syncthreads();

        unsigned af[2][4], bf[4][2];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int m0 = wm * 32 + mt * 16 + group;
            af[mt][0] = *reinterpret_cast<const unsigned*>(&sa[m0][4 * tig]);
            af[mt][1] = *reinterpret_cast<const unsigned*>(&sa[m0 + 8][4 * tig]);
            af[mt][2] = *reinterpret_cast<const unsigned*>(&sa[m0][16 + 4 * tig]);
            af[mt][3] = *reinterpret_cast<const unsigned*>(&sa[m0 + 8][16 + 4 * tig]);
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int n0 = wn * 32 + nt * 8 + group;
            bf[nt][0] = *reinterpret_cast<const unsigned*>(&sb[n0][4 * tig]);
            bf[nt][1] = *reinterpret_cast<const unsigned*>(&sb[n0][16 + 4 * tig]);
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int tm0 = wm * 32 + mt * 16 + group;
            const float as0 = a_scale[tm0];
            const float as1 = a_scale[tm0 + 8];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int d[4] = {0, 0, 0, 0};
                tur_mma_s8_m16n8k32(d, af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[nt][0], bf[nt][1]);
                const int rn = wn * 32 + nt * 8 + 2 * tig;
                const float ws0 = w_scale[rn];
                const float ws1 = w_scale[rn + 1];
                acc[mt][nt][0] += static_cast<float>(d[0]) * (as0 * ws0);
                acc[mt][nt][1] += static_cast<float>(d[1]) * (as0 * ws1);
                acc[mt][nt][2] += static_cast<float>(d[2]) * (as1 * ws0);
                acc[mt][nt][3] += static_cast<float>(d[3]) * (as1 * ws1);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int tm0 = t0 + wm * 32 + mt * 16 + group;
        const int tm1 = tm0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int rn = r0 + wn * 32 + nt * 8 + 2 * tig;
            if (rn >= g.out_dim) continue;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int tr = (e < 2) ? tm0 : tm1;
                const int col = rn + (e & 1);
                if (tr >= g.rows || col >= g.out_dim) continue;
                float v = acc[mt][nt][e];
                if (g.bias != nullptr) v += g.bias[col];
                if (g.residual != nullptr) v += g.residual[static_cast<int64_t>(tr) * g.out_stride + col];
                v *= g.out_scale;
                if (g.softcap > 0.0f) v = g.softcap * tanhf(v / g.softcap);
                if (g.out_bf16) {
                    reinterpret_cast<uint16_t*>(g.out)[static_cast<int64_t>(tr) * g.out_stride + col] =
                        tur_f32_to_bf16(v);
                } else {
                    g.out[static_cast<int64_t>(tr) * g.out_stride + col] = v;
                }
            }
        }
    }
#endif
}

// ---- Turing Q8_0 / I8 dp4a GEMV (rows < 8) -------------------------------------------------------------------
//
// One warp per output row, up to 4 token rows per block. Each warp iteration handles 128 k values = four 32-value
// Q8_0/I8 blocks: lanes in each 8-lane subgroup (sb = lane/8, w = lane%8) hold 4 consecutive values of block
// kb*4+sb. Activations are quantized to int8 per 32-value block (same amax/127 rule as the MMA path) and dotted
// with the 4 int8 weight bytes through `__dp4a` (Turing int8 dot). Lanewise partial products are scaled by the
// block's weight scale (Q8_0 fp16 d, plus optional global scale; or I8 row scale) and x block scale, then summed
// across the warp in fp32.

struct Dp4aGemmDev {
    const uint8_t* w;
    QuantFormat fmt;                 // Q8_0 or I8
    int64_t out_dim;
    int64_t in_dim;                  // multiple of 32
    int64_t row_bytes;
    const float* scales;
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

__global__ void __launch_bounds__(128) gemm_dp4a_q8_i8_kernel(Dp4aGemmDev g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t o = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    if (o >= g.out_dim) return;
    const int64_t t0 = static_cast<int64_t>(blockIdx.y) * 4;
    const int nvalid = static_cast<int>(min(static_cast<int64_t>(4), static_cast<int64_t>(g.rows) - t0));
    if (nvalid <= 0) return;
    const bool is_q8 = g.fmt == QuantFormat::Q8_0;
    const uint8_t* wrow = g.w + static_cast<int64_t>(o) * g.row_bytes;
    const int nblocks = static_cast<int>(g.in_dim >> 5);
    const int n_chunks = (nblocks + 3) >> 2;
    const float row_scale = (!is_q8 && g.scales != nullptr) ? g.scales[o] : 1.0f;
    const float global_scale = (is_q8 && g.scales != nullptr) ? g.scales[0] : 1.0f;
    const int sub = lane >> 3;   // 0..3: which of the four 32-value blocks in this chunk
    const int w = lane & 7;      // 0..7: which 4-value group inside the 32-value block
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float* xrow[4];
    for (int t = 0; t < 4; ++t) xrow[t] = g.x + (t < nvalid ? (t0 + t) : t0) * g.x_stride;

    for (int kc = 0; kc < n_chunks; ++kc) {
        const int b = kc * 4 + sub;
        const bool valid = b < nblocks;
        uint32_t w4 = 0;
        float wscale = 0.0f;
        if (valid) {
            if (is_q8) {
                const uint8_t* blk = wrow + static_cast<int64_t>(b) * 34;
                wscale = tur_fp16_to_f32(tur_rd16(blk)) * global_scale;
                const uint8_t* q = blk + 2 + 4 * w;
                w4 = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 8) |
                     (static_cast<uint32_t>(q[2]) << 16) | (static_cast<uint32_t>(q[3]) << 24);
            } else {
                wscale = row_scale;
                const uint8_t* q = wrow + static_cast<int64_t>(b) * 32 + 4 * w;
                w4 = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 8) |
                     (static_cast<uint32_t>(q[2]) << 16) | (static_cast<uint32_t>(q[3]) << 24);
            }
        }
        const int64_t k0 = static_cast<int64_t>(b) * 32 + 4 * w;
        int dot[4] = {0, 0, 0, 0};
        float xscale[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        // All 32 lanes execute the shuffles with the full mask; width=8 keeps the per-32-value-block amax inside
        // each 8-lane subgroup. Lanes whose block is out of range (tail chunk) carry zeros and wscale=0.
        for (int t = 0; t < nvalid; ++t) {
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (valid) {
                const float* xp = xrow[t] + k0;
                v0 = xp[0];
                v1 = xp[1];
                v2 = xp[2];
                v3 = xp[3];
            }
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float o2 = __shfl_xor_sync(0xFFFFFFFFu, amax, off, 8);
                if (o2 > amax) amax = o2;
            }
            const float sc = amax > 0.0f ? amax / 127.0f : 0.0f;
            const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
            auto quant = [&](float v) -> uint32_t {
                float q = roundf(v * inv);
                if (q > 127.0f) q = 127.0f;
                if (q < -127.0f) q = -127.0f;
                return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
            };
            const uint32_t x4 = quant(v0) | (quant(v1) << 8) | (quant(v2) << 16) | (quant(v3) << 24);
            xscale[t] = sc;
            if (valid) dot[t] = __dp4a(static_cast<int>(w4), static_cast<int>(x4), 0);
        }
        for (int t = 0; t < nvalid; ++t) acc[t] += static_cast<float>(dot[t]) * wscale * xscale[t];
    }

    for (int t = 0; t < nvalid; ++t) {
        float total = acc[t];
        for (int off = 16; off > 0; off >>= 1) total += __shfl_down_sync(0xFFFFFFFFu, total, off);
        if (lane != 0 || (t0 + t) >= g.rows) continue;
        const int64_t row = t0 + t;
        float v = total;
        if (g.bias != nullptr) v += g.bias[o];
        if (g.residual != nullptr) v += g.residual[row * g.out_stride + o];
        v *= g.out_scale;
        if (g.softcap > 0.0f) v = g.softcap * tanhf(v / g.softcap);
        if (g.out_bf16) {
            reinterpret_cast<uint16_t*>(g.out)[row * g.out_stride + o] = tur_f32_to_bf16(v);
        } else {
            g.out[row * g.out_stride + o] = v;
        }
    }
#endif
}

// ---- Turing F16 HMMA prompt GEMM (m16n8k16-shaped tile lowered to two m16n8k8) -------------------------------

struct MmaF16Dev {
    const uint8_t* w;                // F16 row-major [out_dim][in_dim]
    int64_t out_dim;
    int64_t in_dim;                  // multiple of 16
    int64_t row_bytes;
    const float* scales;             // optional global scale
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

__global__ void __launch_bounds__(128) gemm_mma_f16_kernel(MmaF16Dev g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    __shared__ __align__(16) __half sa[64][16];
    __shared__ __align__(16) __half sb[64][16];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int t0 = static_cast<int>(blockIdx.y) * 64;
    const int r0 = static_cast<int>(blockIdx.x) * 64;
    const int k_steps = static_cast<int>(g.in_dim >> 4);
    const float clamp = 65504.0f;
    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.0f;

    for (int ks = 0; ks < k_steps; ++ks) {
        const int k0 = ks * 16;
        // Stage 64 weight rows x 16 halfs (128 threads x 8 halfs), synchronous copies (no cp.async on sm_75).
        {
            const int row = tid >> 1;
            const int half = tid & 1;
            const int orow = r0 + row;
            const int kk = k0 + half * 8;
            const uint16_t* wrow = orow < g.out_dim
                                       ? reinterpret_cast<const uint16_t*>(g.w +
                                                                           static_cast<int64_t>(orow) * g.row_bytes)
                                       : nullptr;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint16_t v = wrow != nullptr ? wrow[kk + i] : 0;
                *reinterpret_cast<uint16_t*>(&sb[row][half * 8 + i]) = v;
            }
        }
        // Stage 64 token rows x 16 floats converted to half.
        {
            const int row = tid >> 1;
            const int half = tid & 1;
            const int trow = t0 + row;
            const int kk = k0 + half * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = 0.0f;
                if (trow < g.rows) {
                    v = g.x[static_cast<int64_t>(trow) * g.x_stride + kk + i];
                    if (v > clamp) v = clamp;
                    if (v < -clamp) v = -clamp;
                }
                sa[row][half * 8 + i] = __float2half_rn(v);
            }
        }
        __syncthreads();

        unsigned af[2][4], bf[4][2];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int m0 = wm * 32 + mt * 16 + group;
            af[mt][0] = *reinterpret_cast<const unsigned*>(&sa[m0][2 * tig]);
            af[mt][1] = *reinterpret_cast<const unsigned*>(&sa[m0 + 8][2 * tig]);
            af[mt][2] = *reinterpret_cast<const unsigned*>(&sa[m0][8 + 2 * tig]);
            af[mt][3] = *reinterpret_cast<const unsigned*>(&sa[m0 + 8][8 + 2 * tig]);
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int n0 = wn * 32 + nt * 8 + group;
            bf[nt][0] = *reinterpret_cast<const unsigned*>(&sb[n0][2 * tig]);
            bf[nt][1] = *reinterpret_cast<const unsigned*>(&sb[n0][8 + 2 * tig]);
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                unsigned a[4] = {af[mt][0], af[mt][1], af[mt][2], af[mt][3]};
                tur_mma_f16_m16n8k16(acc[mt][nt], a, bf[nt][0], bf[nt][1]);
            }
        }
        __syncthreads();
    }

    const float gs = g.scales != nullptr ? g.scales[0] : 1.0f;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int tm0 = t0 + wm * 32 + mt * 16 + group;
        const int tm1 = tm0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int rn = r0 + wn * 32 + nt * 8 + 2 * tig;
            if (rn >= g.out_dim) continue;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int tr = (e < 2) ? tm0 : tm1;
                const int col = rn + (e & 1);
                if (tr >= g.rows || col >= g.out_dim) continue;
                float v = acc[mt][nt][e] * gs;
                if (g.bias != nullptr) v += g.bias[col];
                if (g.residual != nullptr) v += g.residual[static_cast<int64_t>(tr) * g.out_stride + col];
                v *= g.out_scale;
                if (g.softcap > 0.0f) v = g.softcap * tanhf(v / g.softcap);
                if (g.out_bf16) {
                    reinterpret_cast<uint16_t*>(g.out)[static_cast<int64_t>(tr) * g.out_stride + col] =
                        tur_f32_to_bf16(v);
                } else {
                    g.out[static_cast<int64_t>(tr) * g.out_stride + col] = v;
                }
            }
        }
    }
#endif
}

unsigned ceil_div_u(unsigned a, unsigned b) { return (a + b - 1) / b; }

}  // namespace

Result launch_gemm(void* stream, const GemmLaunchArgs& a) {
    if (a.weight == nullptr || a.x == nullptr || a.out == nullptr) {
        return error("turing gemm: weight/x/out pointer is null");
    }
    if (!tur_format_is_supported(a.fmt)) {
        return refused(std::string("turing gemm: unsupported weight format ") + quant_format_name(a.fmt));
    }
    if (a.out_dim <= 0 || a.in_dim <= 0 || a.rows <= 0) return error("turing gemm: invalid dims");
    int elems = 0, bytes = 0;
    if (!tur_format_geometry(a.fmt, elems, bytes)) return error("turing gemm: no block geometry");
    const bool element = tur_format_is_element(a.fmt);
    GemmDev g{};
    g.w = static_cast<const uint8_t*>(a.weight);
    g.fmt = a.fmt;
    g.out_dim = a.out_dim;
    g.in_dim = a.in_dim;
    g.row_bytes = a.row_bytes > 0 ? a.row_bytes : tur_format_row_bytes(a.fmt, a.in_dim);
    if (g.row_bytes <= 0) return error("turing gemm: invalid row_bytes");
    g.block_elems = elems;
    g.block_bytes = bytes;
    g.nblocks = element ? 0 : (a.in_dim + elems - 1) / elems;
    g.element = element;
    g.scales = a.scales;
    g.row_scales_format = element && tur_format_uses_row_scales(a.fmt);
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
    cudaStream_t s = static_cast<cudaStream_t>(stream);

    // Q8_0 / I8 tensor-core prompt path: 64x64 tile, IMMA m8n8k16 lowering.
    if ((a.fmt == QuantFormat::Q8_0 || a.fmt == QuantFormat::I8) && a.rows >= 8 && (a.in_dim % 32) == 0) {
        MmaGemmDev m{};
        m.w = static_cast<const uint8_t*>(a.weight);
        m.fmt = a.fmt;
        m.out_dim = a.out_dim;
        m.in_dim = a.in_dim;
        m.row_bytes = g.row_bytes;
        m.scales = a.scales;
        m.x = a.x;
        m.x_stride = g.x_stride;
        m.out = a.out;
        m.out_stride = g.out_stride;
        m.bias = a.bias;
        m.residual = a.residual;
        m.out_scale = a.out_scale;
        m.softcap = a.softcap;
        m.out_bf16 = a.out_bf16;
        m.rows = a.rows;
        if (a.fmt == QuantFormat::Q8_0) {
            const int64_t expect = (a.in_dim / 32) * 34;
            if (g.row_bytes < expect) return error("turing gemm: Q8_0 row_bytes smaller than packed blocks");
        } else if (g.row_bytes < a.in_dim) {
            return error("turing gemm: I8 row_bytes smaller than cols");
        }
        const dim3 grid(static_cast<unsigned>((a.out_dim + 63) / 64), static_cast<unsigned>((a.rows + 63) / 64));
        gemm_mma_q8_i8_kernel<<<grid, 128, 0, s>>>(m);
        return check_launch(stream, "gemm_mma_q8_i8");
    }
    // Q8_0 / I8 small-row dp4a GEMV.
    if ((a.fmt == QuantFormat::Q8_0 || a.fmt == QuantFormat::I8) && a.rows < 8 && (a.in_dim % 32) == 0) {
        Dp4aGemmDev d{};
        d.w = static_cast<const uint8_t*>(a.weight);
        d.fmt = a.fmt;
        d.out_dim = a.out_dim;
        d.in_dim = a.in_dim;
        d.row_bytes = g.row_bytes;
        d.scales = a.scales;
        d.x = a.x;
        d.x_stride = g.x_stride;
        d.out = a.out;
        d.out_stride = g.out_stride;
        d.bias = a.bias;
        d.residual = a.residual;
        d.out_scale = a.out_scale;
        d.softcap = a.softcap;
        d.out_bf16 = a.out_bf16;
        d.rows = a.rows;
        if (a.fmt == QuantFormat::Q8_0) {
            const int64_t expect = (a.in_dim / 32) * 34;
            if (g.row_bytes < expect) return error("turing gemm: Q8_0 row_bytes smaller than packed blocks");
        } else if (g.row_bytes < a.in_dim) {
            return error("turing gemm: I8 row_bytes smaller than cols");
        }
        const dim3 grid(static_cast<unsigned>((a.out_dim + 3) / 4), static_cast<unsigned>((a.rows + 3) / 4));
        gemm_dp4a_q8_i8_kernel<<<grid, 128, 0, s>>>(d);
        return check_launch(stream, "gemm_dp4a_q8_i8");
    }
    // F16 HMMA m16n8k8 (m16n8k16-shaped tile lowered to two m16n8k8).
    if (a.fmt == QuantFormat::F16 && a.rows >= 8 && (a.in_dim % 16) == 0) {
        if (g.row_bytes < a.in_dim * 2) return error("turing gemm: F16 row_bytes smaller than cols*2");
        MmaF16Dev m{};
        m.w = static_cast<const uint8_t*>(a.weight);
        m.out_dim = a.out_dim;
        m.in_dim = a.in_dim;
        m.row_bytes = g.row_bytes;
        m.scales = a.scales;
        m.x = a.x;
        m.x_stride = g.x_stride;
        m.out = a.out;
        m.out_stride = g.out_stride;
        m.bias = a.bias;
        m.residual = a.residual;
        m.out_scale = a.out_scale;
        m.softcap = a.softcap;
        m.out_bf16 = a.out_bf16;
        m.rows = a.rows;
        const dim3 grid(static_cast<unsigned>((a.out_dim + 63) / 64), static_cast<unsigned>((a.rows + 63) / 64));
        gemm_mma_f16_kernel<<<grid, 128, 0, s>>>(m);
        return check_launch(stream, "gemm_mma_f16");
    }
    const dim3 grid(static_cast<unsigned>((a.out_dim + 3) / 4), static_cast<unsigned>((a.rows + 3) / 4));
    gemm_generic_kernel<<<grid, 128, 0, s>>>(g);
    return check_launch(stream, "gemm");
}

Result launch_rmsnorm(void* stream, const NormLaunchArgs& a) {
    if (a.x == nullptr || a.out == nullptr || a.rows <= 0 || a.cols <= 0) {
        return error("turing rmsnorm: invalid args");
    }
    const int64_t xs = a.x_stride > 0 ? a.x_stride : a.cols;
    const int64_t os = a.out_stride > 0 ? a.out_stride : a.cols;
    rmsnorm_kernel<<<static_cast<unsigned>(a.rows), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        a.x, a.weight, a.out, a.rows, a.cols, xs, os, a.eps > 0.0f ? a.eps : 1e-6f);
    return check_launch(stream, "rmsnorm");
}

Result launch_activation(void* stream, const ActivationLaunchArgs& a) {
    if (a.out == nullptr || a.count <= 0) return error("turing activation: invalid args");
    if (a.ungated) {
        if (a.up == nullptr || !tur_activation_ungated_supported(a.act)) {
            return error("turing activation: ungated mode needs up and an ungated activation kind");
        }
        if (a.gate_softcap != 0.0f) return error("turing activation: gate_softcap set in ungated mode");
    } else if (a.gate == nullptr) {
        return error("turing activation: invalid args");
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
        return error("turing gate_mul: invalid args");
    }
    const int64_t total = static_cast<int64_t>(rows) * n_head * head_dim;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    gate_mul_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(attn, gate, out, rows, n_head, head_dim,
                                                                            gate_stride, gate_bias);
    return check_launch(stream, "gate_mul");
}

}  // namespace basalt::backend::arch::turing
