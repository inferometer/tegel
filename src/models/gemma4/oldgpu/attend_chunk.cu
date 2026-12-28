// src/models/gemma4/oldgpu/attend_chunk.cu - a prompt chunk's attention on FP16 tensor cores (sm_75 and later): see
// attend_chunk() in kernels.hpp.
//
// attend() gives every row blocks of its own, so a chunk's rows each read all their keys again: a window layer's row
// reads 8.2 MB of cells in the 26B (8 key heads x 1,024 keys x two caches of 512 B), a full layer's row 2 KB a position
// of depth and key head. Here a block takes QB queries of one key head (64 of 256 values or 32 of 512: 32 or 4 rows of
// the 26B) and walks their keys once, kStep at a time on the grid of positions, with the softmax kept running:
//   scores   a warp 16 queries against 8 keys, 8 values of the head a product, the keys read from the cells as they lie
//            (a full layer's keys derived from its values as they are read: K = rope(V * k_norm), in FP32, rounded once)
//   softmax  the threads of a query (8 or 16 neighbours of a warp) over the step's keys: the running maximum, the sum of
//            the weights as the cores will read them, and the factor that fades what was summed before
//   values   a warp 16 queries' sums over 64 values of the head, 8 keys a product
// Queries, a full layer's derived keys and the softmax weights are rounded to FP16; every sum is FP32. The products are
// m16n8k8, eight terms each, as in src/oldgpu/attend_cores.cu (the instruction and the fragments' layout follow it; the
// kernel's plan does not: no staging of keys or values, heads of 256 and 512 values, a window's ring, keys from values).
// A query's steps, its keys' places on the grid and the order of its sums do not depend on the rows beside it.
//
// The idea of one pass over the keys for a block of queries with a running softmax: FlashAttention (Dao et al.), as
// Basalt's attn_prompt and Tegel's Muse and Inkling kernels use it (MIT).
#include "models/gemma4/oldgpu/kernels.hpp"

#include "basalt/core/device.hpp"
#include "models/gemma4/oldgpu/row_math.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::gemma4::oldgpu {
namespace {

using basalt::backend::expert_math::exp_any;
using basalt::backend::expert_math::fma32;

constexpr int kThreads = 512, kWarps = kThreads / 32;
constexpr int kCells = 2048;   ///< queries of a block times keys of a step

__device__ __forceinline__ uint32_t pack(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t pair(uint16_t lo, uint16_t hi) { return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16); }

/// c [16][8] += a [16][8] b [8][8] on FP16 tensor cores, sums in FP32. Lane (g, l) = (lane / 4, lane % 4) holds
/// a0 = a[g][2l, 2l+1], a1 = a[g+8][2l, 2l+1], b = b[2l, 2l+1][g], c = {c[g][2l], c[g][2l+1], c[g+8][2l], c[g+8][2l+1]}.
/// Below sm_75 this is empty, and the kernel over it is never launched.
__device__ __forceinline__ void product(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
#if __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
#endif
}

/// grid (key head, block of QB queries of that key head), 512 threads. Query i of a key head's [rows][group] is row
/// i / group's head `key head * group + i % group`.
template <int HD, int QB>
__global__ void __launch_bounds__(kThreads) chunk_kernel(Attend a, int rows) {
    constexpr int H = HD / 2;
    constexpr int kStep = kCells / QB;          // keys of a step: 32 or 64
    constexpr int kPerQuery = kThreads / QB;    // a query's threads in the softmax: 8 or 16 neighbours of a warp
    constexpr int kMine = kStep / kPerQuery;    // keys of a step a thread has there
    constexpr int kQueryParts = QB / 16;        // a warp has 16 queries
    constexpr int kKeyParts = kStep / 8;        // and 8 keys of a step for the scores,
    constexpr int kValueParts = kWarps / kQueryParts;   // or its share of the head's values for the sums
    constexpr int kTiles = HD / kValueParts / 8;        // of 8 values each
    static_assert(kQueryParts * kKeyParts == kWarps && kTiles == 8 && kMine == 4, "16 warps divide a step's scores and a head's values");
    __shared__ __align__(16) uint16_t q_s[QB * HD];     // 32 KB: the queries in FP16
    __shared__ __align__(16) float p_s[QB * kStep];     // 8 KB: a step's scores
    __shared__ __align__(16) uint16_t w_s[QB * kStep];  // 4 KB: its weights in FP16
    __shared__ float fade_s[QB], sum_s[QB];
    __shared__ float kn_s[HD];

    const LayerShape& sh = a.sh;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, g = lane >> 2, l = lane & 3;
    const int kvh = blockIdx.x, group = sh.n_head / sh.n_kv, all = rows * group, first = blockIdx.y * QB;
    const auto place = [&](int i) { return (static_cast<size_t>(i / group) * sh.n_head + static_cast<size_t>(kvh) * group + i % group) * HD; };
    /// The last key query i sees, and the first.
    const auto last_of = [&](int i) { return a.seen >= 0 ? a.seen : a.pos0 + i / group; };
    const auto first_of = [&](int64_t last) { return sh.window > 0 && last - sh.window + 1 > 0 ? last - sh.window + 1 : int64_t{0}; };

    for (int i = t; i < QB * HD; i += kThreads) {
        const int qi = i / HD;
        q_s[i] = __half_as_ushort(__float2half_rn(first + qi < all ? a.q[place(first + qi) + i % HD] : 0.0f));
    }
    if (sh.one)
        for (int i = t; i < HD; i += kThreads) kn_s[i] = a.k_norm[i];

    // the block's keys: from the first query's first to the last query's last; a key outside them is read as the nearest inside
    const int64_t k_begin = first_of(last_of(first)), k_end = last_of(min(first + QB, all) - 1);
    // in the softmax a thread has one query, whose keys it masks
    const int mine = t / kPerQuery, share = t % kPerQuery;
    const bool live = first + mine < all;
    const int64_t my_last = last_of(first + min(mine, all - 1 - first)), my_first = first_of(my_last);
    float top = -INFINITY, sum = 0.0f;
    // for the scores a warp has 16 queries and 8 keys of the step; for the sums 16 queries and 64 values of the head
    const int qp = warp % kQueryParts, kp = warp / kQueryParts, vp = warp / kQueryParts;
    const uint16_t* K = static_cast<const uint16_t*>(sh.one ? a.kv.v : a.kv.k);
    const uint16_t* V = static_cast<const uint16_t*>(a.kv.v);
    const size_t cell_values = static_cast<size_t>(sh.n_kv) * HD, head_at = static_cast<size_t>(kvh) * HD;
    float o[kTiles][4] = {};   // [16 queries][8 values] a tile
    __syncthreads();

    for (int64_t k0 = k_begin / kStep * kStep; k0 <= k_end; k0 += kStep) {
        const int64_t cell0 = k0 % a.kv.cap;
        /// The cell of key k0 + i of the step, i in [0, kStep): the nearest of the block's keys.
        const auto cell_of = [&](int i, int64_t& key) {
            key = min(max(k0 + i, k_begin), k_end);
            int64_t c = cell0 + (key - k0);
            if (c >= a.kv.cap) c -= a.kv.cap;
            return static_cast<size_t>(c);
        };
        // ---- scores ----
        {
            int64_t key = 0;
            const uint16_t* row = K + cell_of(kp * 8 + g, key) * cell_values + head_at;
            const uint16_t *q0 = q_s + (qp * 16 + g) * HD, *q1 = q0 + 8 * HD;
            const float2* lo = reinterpret_cast<const float2*>(a.rope.lo) + static_cast<size_t>(key & 255) * H;
            const float2* hi = reinterpret_cast<const float2*>(a.rope.hi) + static_cast<size_t>(key >> 8) * H;
            float acc[4] = {};
#pragma unroll 4
            for (int d0 = 0; d0 < HD; d0 += 8) {
                const int d = d0 + 2 * l;
                uint32_t b;
                if (!sh.one) {
                    b = *reinterpret_cast<const uint32_t*>(row + d);
                } else {
                    // K = rope(V * k_norm): value i turns with value i + H by the key's angle, for i < rot
                    float x[2];
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int at = d + e, i = at < H ? at : at - H;
                        x[e] = __half2float(__ushort_as_half(row[at])) * kn_s[at];
                        if (i < sh.rot) {
                            const float other = __half2float(__ushort_as_half(row[at < H ? at + H : i])) * kn_s[at < H ? at + H : i];
                            float c, s;
                            row::angle(hi[i].x, hi[i].y, lo[i].x, lo[i].y, c, s);
                            x[e] = at < H ? fma32(x[e], c, -(other * s)) : fma32(x[e], c, other * s);
                        }
                    }
                    b = pack(x[0], x[1]);
                }
                product(acc, *reinterpret_cast<const uint32_t*>(q0 + d), *reinterpret_cast<const uint32_t*>(q1 + d), b);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) p_s[(qp * 16 + g + (i / 2) * 8) * kStep + kp * 8 + 2 * l + i % 2] = acc[i];
        }
        __syncthreads();
        // ---- softmax ----
        {
            float e[kMine], high = -INFINITY;
#pragma unroll
            for (int i = 0; i < kMine; ++i) {
                const int64_t key = k0 + share * kMine + i;
                e[i] = live && key >= my_first && key <= my_last ? p_s[mine * kStep + share * kMine + i] : -INFINITY;
                high = fmaxf(high, e[i]);
            }
#pragma unroll
            for (int x = kPerQuery / 2; x; x >>= 1) high = fmaxf(high, __shfl_xor_sync(0xffffffffu, high, x));
            const float next = fmaxf(top, high);
            // what was summed before fades by exp(top - next); nothing was, or nothing changes
            const float fade = top == -INFINITY ? 0.0f : next == top ? 1.0f : exp_any(top - next);
            float more = 0.0f;
#pragma unroll
            for (int i = 0; i < kMine; ++i) {
                const __half w = __float2half_rn(e[i] == -INFINITY ? 0.0f : exp_any(e[i] - next));
                w_s[mine * kStep + share * kMine + i] = __half_as_ushort(w);
                more += __half2float(w);   // the sum of the weights the cores multiply by
            }
#pragma unroll
            for (int x = kPerQuery / 2; x; x >>= 1) more += __shfl_xor_sync(0xffffffffu, more, x);
            sum = fma32(sum, fade, more), top = next;
            if (share == 0) fade_s[mine] = fade;
        }
        __syncthreads();
        // ---- values ----
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float f = fade_s[qp * 16 + g + (i / 2) * 8];
#pragma unroll
            for (int j = 0; j < kTiles; ++j) o[j][i] *= f;
        }
#pragma unroll 2
        for (int ks = 0; ks < kStep; ks += 8) {
            const uint16_t *w0 = w_s + (qp * 16 + g) * kStep + ks + 2 * l, *w1 = w0 + 8 * kStep;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(w0), a1 = *reinterpret_cast<const uint32_t*>(w1);
            int64_t key = 0;
            const uint16_t* v0 = V + cell_of(ks + 2 * l, key) * cell_values + head_at + vp * (8 * kTiles) + g;
            const uint16_t* v1 = V + cell_of(ks + 2 * l + 1, key) * cell_values + head_at + vp * (8 * kTiles) + g;
#pragma unroll
            for (int j = 0; j < kTiles; ++j) product(o[j], a0, a1, pair(v0[j * 8], v1[j * 8]));
        }
        __syncthreads();   // before the next step writes the scores, the weights and the fades
    }
    if (share == 0) sum_s[mine] = sum;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int qi = qp * 16 + g + (i / 2) * 8;
        if (first + qi >= all) continue;
        float* out = a.out + place(first + qi) + vp * (8 * kTiles) + 2 * l + i % 2;
        const float total = sum_s[qi];
#pragma unroll
        for (int j = 0; j < kTiles; ++j) out[j * 8] = total > 0.0f ? o[j][i] / total : 0.0f;
    }
}

}  // namespace

bool attend_cores() { return core::device_tensor_cores(); }

void attend_chunk(const Attend& a, int rows, void* stream) {
    if (rows <= 0) return;
    const char* why = nullptr;
    if (!shape_known(a.sh, why)) throw std::invalid_argument(std::string("gemma4 attend_chunk: this runtime has ") + why);
    if (!attend_cores()) throw std::invalid_argument("gemma4 attend_chunk: a card without FP16 tensor cores");
    if (a.kv.cap < 256) throw std::invalid_argument("gemma4 attend_chunk: a cache of fewer than 256 cells");
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int all = rows * (a.sh.n_head / a.sh.n_kv);
    if (a.sh.hd == 256) chunk_kernel<256, 64><<<dim3(static_cast<unsigned>(a.sh.n_kv), static_cast<unsigned>((all + 63) / 64)), kThreads, 0, s>>>(a, rows);
    else chunk_kernel<512, 32><<<dim3(static_cast<unsigned>(a.sh.n_kv), static_cast<unsigned>((all + 31) / 32)), kThreads, 0, s>>>(a, rows);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("gemma4 attend_chunk: ") + cudaGetErrorString(e));
}

}  // namespace basalt::models::gemma4::oldgpu
