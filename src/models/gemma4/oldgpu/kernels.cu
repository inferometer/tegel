// src/models/gemma4/oldgpu/kernels.cu - see kernels.hpp. One block a row for the glue (sums in row_math.hpp's order), one
// block a head for prepare(). attend() is in attend.cu.
#include "models/gemma4/oldgpu/kernels.hpp"

#include "models/gemma4/oldgpu/row_math.hpp"
#include "oldgpu/warp_sums.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::models::gemma4::oldgpu {
namespace {

using basalt::backend::expert_math::fma32;
using row::kHeadLanes;
using row::kLanes;

void launched(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("gemma4 ") + what + ": " + cudaGetErrorString(e));
}

/// The block's sum of every thread's v in row_math.hpp's order; `warp` is shared memory, a value a warp. Every thread gets it.
__device__ __forceinline__ float block_total(float v, float* warp) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) warp[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.0f;
    for (int i = 0; i < static_cast<int>(blockDim.x) / 32; ++i) s += warp[i];
    __syncthreads();   // before `warp` is written again
    return s;
}

// ---- glue ---------------------------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(kLanes) norm_kernel(const float* __restrict__ x, const float* __restrict__ w, int n, float eps, float* __restrict__ out) {
    __shared__ float warp[kLanes / 32];
    const float* in = x + static_cast<size_t>(blockIdx.x) * n;
    float* to = out + static_cast<size_t>(blockIdx.x) * n;
    const float inv = row::inv_rms(block_total(row::lane_squares(in, n, threadIdx.x, kLanes), warp), n, eps);
    for (int i = threadIdx.x; i < n; i += kLanes) {
        const float t = in[i] * inv;
        to[i] = w != nullptr ? t * w[i] : t;
    }
}

__global__ void __launch_bounds__(kLanes) after_attention_kernel(AfterAttention a, int n) {
    __shared__ float warp[kLanes / 32];
    const size_t at = static_cast<size_t>(blockIdx.x) * n;
    float* x = a.x + at;
    const float* y = a.y + at;
    const float iy = row::inv_rms(block_total(row::lane_squares(y, n, threadIdx.x, kLanes), warp), n, a.eps);
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += kLanes) {
        const float v = fma32(y[i] * iy, a.w_post[i], x[i]);
        x[i] = v;
        s = fma32(v, v, s);
    }
    const float ix = row::inv_rms(block_total(s, warp), n, a.eps);
    for (int i = threadIdx.x; i < n; i += kLanes) {
        const float t = x[i] * ix;
        if (a.mlp_in != nullptr) a.mlp_in[at + i] = t * a.ffn_norm[i];
        if (a.router_in != nullptr) a.router_in[at + i] = t;
        if (a.expert_in != nullptr) a.expert_in[at + i] = t * a.pre_ffw2[i];
    }
}

__global__ void gelu_mul_kernel(const float* __restrict__ gate, const float* __restrict__ up, int64_t count, float* __restrict__ out) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) out[i] = basalt::backend::expert_math::gelu_tanh(gate[i]) * up[i];
}

__global__ void softcap_kernel(float* __restrict__ x, int64_t count, float cap) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) x[i] = basalt::backend::expert_math::softcap(x[i], cap);
}

__global__ void __launch_bounds__(kLanes) router_kernel(const float* __restrict__ w, const float* __restrict__ x, int n_expert, int n, float* __restrict__ out) {
    __shared__ float warp[kLanes / 32];
    const float total = block_total(row::lane_dot(w + static_cast<size_t>(blockIdx.x) * n, x + static_cast<size_t>(blockIdx.y) * n, n, threadIdx.x, kLanes), warp);
    if (threadIdx.x == 0) out[static_cast<size_t>(blockIdx.y) * n_expert + blockIdx.x] = total;
}

/// The same sums for many rows: a block has a tile of 8 rows and 4 experts, reads a row once for the four, and folds the
/// lanes' 32 sums together. Every sum has router_kernel's terms and order.
constexpr int kTileRows = 8, kTileExperts = 4, kManyRows = 32;
__global__ void __launch_bounds__(kLanes) router_tile_kernel(const float* __restrict__ w, const float* __restrict__ x, int rows, int n_expert, int n, float* __restrict__ out) {
    constexpr int kSums = kTileRows * kTileExperts;
    static_assert(kSums == 32, "a lane ends with one row and expert");
    __shared__ float warp[kLanes / 32][32];
    const int lane = threadIdx.x & 31, r0 = blockIdx.y * kTileRows, e0 = blockIdx.x * kTileExperts;
    float s[kSums] = {};
    for (int i = threadIdx.x; i < n; i += kLanes) {
        float xv[kTileRows], wv[kTileExperts];
#pragma unroll
        for (int r = 0; r < kTileRows; ++r) xv[r] = x[static_cast<size_t>(min(r0 + r, rows - 1)) * n + i];
#pragma unroll
        for (int e = 0; e < kTileExperts; ++e) wv[e] = w[static_cast<size_t>(min(e0 + e, n_expert - 1)) * n + i];
#pragma unroll
        for (int r = 0; r < kTileRows; ++r)
#pragma unroll
            for (int e = 0; e < kTileExperts; ++e) s[r * kTileExperts + e] = fma32(wv[e], xv[r], s[r * kTileExperts + e]);
    }
    basalt::oldgpu::warp_scatter_sum<kSums>(s, lane);
    warp[threadIdx.x >> 5][lane] = s[0];
    __syncthreads();
    const int r = r0 + lane / kTileExperts, e = e0 + lane % kTileExperts;
    if (threadIdx.x >= 32 || r >= rows || e >= n_expert) return;
    float total = 0.0f;
    for (int i = 0; i < kLanes / 32; ++i) total += warp[i][lane];
    out[static_cast<size_t>(r) * n_expert + e] = total;
}

__global__ void __launch_bounds__(kLanes) ffn_end_kernel(FfnEnd f, int n) {
    __shared__ float warp[kLanes / 32];
    const size_t at = static_cast<size_t>(blockIdx.x) * n;
    float* x = f.x + at;
    const float* mlp = f.mlp + at;
    const float* routed = f.routed != nullptr ? f.routed + at : nullptr;
    float i1 = 0.0f, i2 = 0.0f;
    if (routed != nullptr) {
        i1 = row::inv_rms(block_total(row::lane_squares(mlp, n, threadIdx.x, kLanes), warp), n, f.eps);
        i2 = row::inv_rms(block_total(row::lane_squares(routed, n, threadIdx.x, kLanes), warp), n, f.eps);
    }
    const auto m_of = [&](int i) { return routed != nullptr ? row::ffn_sum(mlp[i], i1, f.n1[i], routed[i], i2, f.n2[i]) : mlp[i]; };
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += kLanes) {
        const float m = m_of(i);
        s = fma32(m, m, s);
    }
    const float i3 = row::inv_rms(block_total(s, warp), n, f.eps);
    const float scalar = f.scalar[0];
    s = 0.0f;
    for (int i = threadIdx.x; i < n; i += kLanes) {
        const float v = fma32(m_of(i) * i3, f.n_post[i], x[i]) * scalar;
        x[i] = v;
        s = fma32(v, v, s);
    }
    if (f.next == nullptr) return;
    const float i4 = row::inv_rms(block_total(s, warp), n, f.eps);
    for (int i = threadIdx.x; i < n; i += kLanes) f.next[at + i] = (x[i] * i4) * f.next_w[i];
}

unsigned blocks_of(int64_t count, int threads) { return static_cast<unsigned>((count + threads - 1) / threads); }

// ---- attention ----------------------------------------------------------------------------------------------------------

// grid (item, row): the query heads, then the key heads, then a window layer's value heads. A thread holds the pairs
// (i, i + hd / 2) for i = t, t + 128, ...
__global__ void __launch_bounds__(kHeadLanes) prepare_kernel(Prepare p, int items) {
    __shared__ float warp[kHeadLanes / 32];
    const LayerShape& sh = p.sh;
    const int item = blockIdx.x + (p.cells_only ? sh.n_head : 0), r = blockIdx.y, t = threadIdx.x;
    if (item >= items) return;
    const int hd = sh.hd, h = hd / 2;
    const int64_t pos = p.pos0 + r;
    const float* x;
    const float* w = nullptr;
    int head = item, kind = 0;   // 0: a query, 1: a key, 2: a value
    if (item < sh.n_head) {
        x = p.q + (static_cast<size_t>(r) * sh.n_head + head) * hd, w = p.q_norm;
    } else if (item < sh.n_head + sh.n_kv) {
        kind = 1, head = item - sh.n_head;
        x = p.k + (static_cast<size_t>(r) * sh.n_kv + head) * hd, w = sh.one ? nullptr : p.k_norm;
    } else {
        kind = 2, head = item - sh.n_head - sh.n_kv;
        x = p.v + (static_cast<size_t>(r) * sh.n_kv + head) * hd;
    }
    float s = 0.0f;
    for (int i = t; i < h; i += kHeadLanes) {
        s = fma32(x[i], x[i], s);
        s = fma32(x[i + h], x[i + h], s);
    }
    const float inv = row::inv_rms(block_total(s, warp), hd, p.eps);
    const bool turns = kind == 0 || (kind == 1 && !sh.one);
    const int64_t at = kind == 0 && p.turn_at >= 0 ? p.turn_at : pos;
    const float2* lo = reinterpret_cast<const float2*>(p.rope.lo) + static_cast<size_t>(at & 255) * h;
    const float2* hi = reinterpret_cast<const float2*>(p.rope.hi) + static_cast<size_t>(at >> 8) * h;
    const size_t cell = static_cast<size_t>(pos % p.kv.cap);
    __half* to16 = kind == 0 ? nullptr : reinterpret_cast<__half*>(kind == 1 && !sh.one ? p.kv.k : p.kv.v) + (cell * sh.n_kv + head) * hd;
    float* to32 = kind == 0 ? p.q_out + (static_cast<size_t>(r) * sh.n_head + head) * hd : nullptr;
    for (int i = t; i < h; i += kHeadLanes) {
        float a = x[i] * inv, b = x[i + h] * inv;
        if (w != nullptr) a *= w[i], b *= w[i + h];
        if (turns && i < sh.rot) {
            float c, sn;
            row::angle(hi[i].x, hi[i].y, lo[i].x, lo[i].y, c, sn);
            row::turn(a, b, c, sn);
        }
        if (kind == 0) to32[i] = a, to32[i + h] = b;
        else to16[i] = __float2half_rn(a), to16[i + h] = __float2half_rn(b);
    }
}

}  // namespace

bool shape_known(const LayerShape& sh, const char*& why) {
    const int group = sh.n_kv > 0 ? sh.n_head / sh.n_kv : 0;
    why = nullptr;
    if (sh.hd != 256 && sh.hd != 512) why = "heads of 256 or 512 values";
    else if (sh.n_kv < 1 || sh.n_head != group * sh.n_kv || (group != 1 && group != 2 && group != 4 && group != 8)) why = "1, 2, 4 or 8 query heads a key head";
    else if (sh.rot < 0 || sh.rot > sh.hd / 2) why = "at most hd / 2 rotated pairs";
    return why == nullptr;
}

void norm_rows(const float* x, const float* w, int rows, int n, float eps, float* out, void* stream) {
    if (rows <= 0) return;
    norm_kernel<<<static_cast<unsigned>(rows), kLanes, 0, static_cast<cudaStream_t>(stream)>>>(x, w, n, eps, out);
    launched("norm_rows");
}

void after_attention(const AfterAttention& a, int rows, int n, void* stream) {
    if (rows <= 0) return;
    after_attention_kernel<<<static_cast<unsigned>(rows), kLanes, 0, static_cast<cudaStream_t>(stream)>>>(a, n);
    launched("after_attention");
}

void gelu_mul(const float* gate, const float* up, int64_t count, float* out, void* stream) {
    if (count <= 0) return;
    gelu_mul_kernel<<<blocks_of(count, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(gate, up, count, out);
    launched("gelu_mul");
}

void softcap_values(float* x, int64_t count, float cap, void* stream) {
    if (count <= 0) return;
    softcap_kernel<<<blocks_of(count, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(x, count, cap);
    launched("softcap_values");
}

void router_logits(const float* w, const float* x, int rows, int n_expert, int n, float* out, void* stream) {
    if (rows <= 0) return;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (rows < kManyRows) router_kernel<<<dim3(static_cast<unsigned>(n_expert), static_cast<unsigned>(rows)), kLanes, 0, st>>>(w, x, n_expert, n, out);
    else router_tile_kernel<<<dim3(blocks_of(n_expert, kTileExperts), blocks_of(rows, kTileRows)), kLanes, 0, st>>>(w, x, rows, n_expert, n, out);
    launched("router_logits");
}

void ffn_end(const FfnEnd& f, int rows, int n, void* stream) {
    if (rows <= 0) return;
    ffn_end_kernel<<<static_cast<unsigned>(rows), kLanes, 0, static_cast<cudaStream_t>(stream)>>>(f, n);
    launched("ffn_end");
}

void prepare(const Prepare& p, int rows, void* stream) {
    if (rows <= 0) return;
    const char* why = nullptr;
    if (!shape_known(p.sh, why)) throw std::invalid_argument(std::string("gemma4 prepare: this runtime has ") + why);
    const int items = p.q_only ? p.sh.n_head : p.sh.n_head + p.sh.n_kv + (p.sh.one ? 0 : p.sh.n_kv);
    prepare_kernel<<<dim3(static_cast<unsigned>(items - (p.cells_only ? p.sh.n_head : 0)), static_cast<unsigned>(rows)), kHeadLanes, 0, static_cast<cudaStream_t>(stream)>>>(p, items);
    launched("prepare");
}

}  // namespace basalt::models::gemma4::oldgpu
