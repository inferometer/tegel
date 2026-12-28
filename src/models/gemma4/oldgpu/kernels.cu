// src/models/gemma4/oldgpu/kernels.cu - see kernels.hpp. One block a row for the glue (sums in row_math.hpp's order), one
// block a head for prepare(), one block a (part of the keys, key head, row) for attend().
#include "models/gemma4/oldgpu/kernels.hpp"

#include "models/gemma4/oldgpu/row_math.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::models::gemma4::oldgpu {
namespace {

using basalt::backend::expert_math::exp_any;
using basalt::backend::expert_math::fma32;
using row::kHeadLanes;
using row::kLanes;
using row::kParts;
using row::kTile;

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
    const int item = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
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

// grid (part, row * n_kv + key head), 256 threads: thread t is key t of each tile for the scores and the dims t, t + 256
// for the weighted sum of values. Per query head of the group it keeps the running maximum M, the sum L of exp(score - M)
// and the sum A of exp(score - M) * V over the part's tiles in rising order, and leaves {M, L, A[hd]} in scratch.
template <int HD, int G>
__global__ void __launch_bounds__(kTile) attend_kernel(Attend a, int np, float* __restrict__ scratch) {
    constexpr int H = HD / 2, DT = HD / kTile;
    __shared__ float q_s[G * HD];
    __shared__ float kn_s[HD];
    __shared__ float p_s[G * kTile];
    __shared__ float top_s[G * (kTile / 32)];
    __shared__ float warp[kTile / 32];
    const LayerShape& sh = a.sh;
    const int t = threadIdx.x, part = blockIdx.x;
    const int r = blockIdx.y / sh.n_kv, h = blockIdx.y % sh.n_kv;
    const row::Parts parts = row::parts_of(a.pos0 + r, a.seen, sh.window);
    if (part >= parts.n) return;
    const float* q = a.q + (static_cast<size_t>(r) * sh.n_head + static_cast<size_t>(h) * G) * HD;
    for (int i = t; i < G * HD; i += kTile) q_s[i] = q[i];
    if (sh.one)
        for (int i = t; i < HD; i += kTile) kn_s[i] = a.k_norm[i];
    __syncthreads();
    float M[G], L[G], A[G][DT];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        M[g] = -INFINITY, L[g] = 0.0f;
#pragma unroll
        for (int d = 0; d < DT; ++d) A[g][d] = 0.0f;
    }
    const __half* K = reinterpret_cast<const __half*>(sh.one ? a.kv.v : a.kv.k);
    const __half* V = reinterpret_cast<const __half*>(a.kv.v);
    const int64_t tile0 = (parts.part0 + part) * parts.per;
    for (int ti = 0; ti < parts.per; ++ti) {
        const int64_t base = (tile0 + ti) * kTile;
        if (base > parts.last || base + kTile - 1 < parts.first) continue;   // the same for every thread
        const int64_t cell0 = base % a.kv.cap;
        const int64_t kp = base + t;
        const bool valid = kp >= parts.first && kp <= parts.last;
        float s[G];
#pragma unroll
        for (int g = 0; g < G; ++g) s[g] = 0.0f;
        if (valid) {
            int64_t cell = cell0 + t;
            if (cell >= a.kv.cap) cell -= a.kv.cap;
            const __half* key = K + (cell * sh.n_kv + h) * HD;
            const float2* lo = reinterpret_cast<const float2*>(a.rope.lo) + static_cast<size_t>(kp & 255) * H;
            const float2* hi = reinterpret_cast<const float2*>(a.rope.hi) + static_cast<size_t>(kp >> 8) * H;
            for (int i = 0; i < H; ++i) {
                float ka = __half2float(key[i]), kb = __half2float(key[i + H]);
                if (sh.one) {
                    ka *= kn_s[i], kb *= kn_s[i + H];
                    if (i < sh.rot) {
                        float c, sn;
                        row::angle(hi[i].x, hi[i].y, lo[i].x, lo[i].y, c, sn);
                        row::turn(ka, kb, c, sn);
                    }
                }
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    s[g] = fma32(q_s[g * HD + i], ka, s[g]);
                    s[g] = fma32(q_s[g * HD + i + H], kb, s[g]);
                }
            }
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float m = valid ? s[g] : -INFINITY;
#pragma unroll
            for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            if ((t & 31) == 0) top_s[g * (kTile / 32) + (t >> 5)] = m;
        }
        __syncthreads();
        float f[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float m = top_s[g * (kTile / 32)];
#pragma unroll
            for (int w = 1; w < kTile / 32; ++w) m = fmaxf(m, top_s[g * (kTile / 32) + w]);
            const float top = fmaxf(M[g], m);
            f[g] = M[g] == -INFINITY ? 0.0f : exp_any(M[g] - top);
            M[g] = top;
            p_s[g * kTile + t] = valid ? exp_any(s[g] - top) : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < G; ++g) L[g] = fma32(L[g], f[g], block_total(p_s[g * kTile + t], warp));
        const int j0 = parts.first > base ? static_cast<int>(parts.first - base) : 0;
        const int j1 = parts.last < base + kTile - 1 ? static_cast<int>(parts.last - base) : kTile - 1;
#pragma unroll
        for (int d = 0; d < DT; ++d) {
            float acc[G];
#pragma unroll
            for (int g = 0; g < G; ++g) acc[g] = A[g][d] * f[g];
            for (int j = j0; j <= j1; ++j) {
                int64_t cell = cell0 + j;
                if (cell >= a.kv.cap) cell -= a.kv.cap;
                const float v = __half2float(V[(cell * sh.n_kv + h) * HD + t + d * kTile]);
#pragma unroll
                for (int g = 0; g < G; ++g) acc[g] = fma32(p_s[g * kTile + j], v, acc[g]);
            }
#pragma unroll
            for (int g = 0; g < G; ++g) A[g][d] = acc[g];
        }
        __syncthreads();   // before the next tile writes p_s and top_s
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        float* out = scratch + ((static_cast<size_t>(r) * sh.n_head + static_cast<size_t>(h) * G + g) * np + part) * (HD + 2);
        if (t == 0) out[0] = M[g], out[1] = L[g];
#pragma unroll
        for (int d = 0; d < DT; ++d) out[2 + t + d * kTile] = A[g][d];
    }
}

// grid (row * n_head): a row's parts joined in rising order, each part's weight exp(M_part - M) computed once.
__global__ void __launch_bounds__(kTile) join_kernel(Attend a, int np, const float* __restrict__ scratch) {
    __shared__ float wt[kParts];
    __shared__ float total;
    const LayerShape& sh = a.sh;
    const int hd = sh.hd;
    const int r = blockIdx.x / sh.n_head;
    const row::Parts parts = row::parts_of(a.pos0 + r, a.seen, sh.window);
    const float* part = scratch + static_cast<size_t>(blockIdx.x) * np * (hd + 2);
    float* out = a.out + static_cast<size_t>(blockIdx.x) * hd;
    if (threadIdx.x == 0) {
        float M = -INFINITY;
        for (int c = 0; c < parts.n; ++c) M = fmaxf(M, part[static_cast<size_t>(c) * (hd + 2)]);
        float L = 0.0f;
        for (int c = 0; c < parts.n; ++c) {
            const float m = part[static_cast<size_t>(c) * (hd + 2)];
            wt[c] = m == -INFINITY ? 0.0f : exp_any(m - M);
            L = fma32(part[static_cast<size_t>(c) * (hd + 2) + 1], wt[c], L);
        }
        total = L;
    }
    __syncthreads();
    for (int d = threadIdx.x; d < hd; d += kTile) {
        float A = 0.0f;
        for (int c = 0; c < parts.n; ++c) A = fma32(part[static_cast<size_t>(c) * (hd + 2) + 2 + d], wt[c], A);
        out[d] = parts.n > 0 ? A / total : 0.0f;
    }
}

template <int HD>
void launch_attend(const Attend& a, int np, const dim3& grid, float* scratch, cudaStream_t s) {
    switch (a.sh.n_head / a.sh.n_kv) {
        case 1: attend_kernel<HD, 1><<<grid, kTile, 0, s>>>(a, np, scratch); break;
        case 2: attend_kernel<HD, 2><<<grid, kTile, 0, s>>>(a, np, scratch); break;
        case 4: attend_kernel<HD, 4><<<grid, kTile, 0, s>>>(a, np, scratch); break;
        default: attend_kernel<HD, 8><<<grid, kTile, 0, s>>>(a, np, scratch); break;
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
    router_kernel<<<dim3(static_cast<unsigned>(n_expert), static_cast<unsigned>(rows)), kLanes, 0, static_cast<cudaStream_t>(stream)>>>(w, x, n_expert, n, out);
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
    prepare_kernel<<<dim3(static_cast<unsigned>(items), static_cast<unsigned>(rows)), kHeadLanes, 0, static_cast<cudaStream_t>(stream)>>>(p, items);
    launched("prepare");
}

int attend_parts(const Attend& a, int rows) {
    int n = 0;
    for (int r = 0; r < rows; ++r) n = std::max(n, row::parts_of(a.pos0 + r, a.seen, a.sh.window).n);
    return n;
}

size_t attend_scratch_floats(int rows, int n_head, int hd, int parts) {
    return static_cast<size_t>(rows) * static_cast<size_t>(n_head) * static_cast<size_t>(std::max(parts, 1)) * static_cast<size_t>(hd + 2);
}

void attend(const Attend& a, int rows, float* scratch, void* stream) {
    if (rows <= 0) return;
    const char* why = nullptr;
    if (!shape_known(a.sh, why)) throw std::invalid_argument(std::string("gemma4 attend: this runtime has ") + why);
    if (a.kv.cap < kTile) throw std::invalid_argument("gemma4 attend: a cache of fewer than 256 cells");
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int np = attend_parts(a, rows);
    if (np > 0) {
        const dim3 grid(static_cast<unsigned>(np), static_cast<unsigned>(rows * a.sh.n_kv));
        if (a.sh.hd == 256) launch_attend<256>(a, np, grid, scratch, s);
        else launch_attend<512>(a, np, grid, scratch, s);
        launched("attend");
    }
    join_kernel<<<static_cast<unsigned>(rows * a.sh.n_head), kTile, 0, s>>>(a, std::max(np, 1), scratch);
    launched("attend's join");
}

}  // namespace basalt::models::gemma4::oldgpu
