// src/models/mistral5/oldgpu/kernels.cu - see kernels.hpp.
#include "models/mistral5/oldgpu/kernels.hpp"

#include "models/mistral5/oldgpu/attend_part.hpp"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5::oldgpu {
namespace {

constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int kHeads = kSdsaMaxHeads, kIdxHeads = 4;
constexpr int kChunk = kAttendKeys;   ///< keys a block takes

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

/// Sums N values (a power of two, at most 32) over the warp, each into its own lanes: lane l ends with the sum of value
/// l * N / 32 in v[0].
template <int N, int O = 16>
__device__ __forceinline__ void warp_scatter_sum(float* v, int lane) {
    if constexpr (N > 1) {
        constexpr int H = N / 2;
        const bool up = lane & O;
#pragma unroll
        for (int i = 0; i < H; ++i) {
            const float mine = up ? v[i + H] : v[i], theirs = up ? v[i] : v[i + H];
            v[i] = mine + __shfl_xor_sync(0xffffffffu, theirs, O);
        }
        warp_scatter_sum<H, O / 2>(v, lane);
    } else if constexpr (O > 0) {
        v[0] += __shfl_xor_sync(0xffffffffu, v[0], O);
        warp_scatter_sum<1, O / 2>(v, lane);
    }
}

// ---- cache rows -------------------------------------------------------------------------------------------------------

__global__ void kv_store_kernel(const float* __restrict__ k, const float* __restrict__ v, int64_t ld,
                                uint16_t* __restrict__ kv) {
    const int t = threadIdx.x;
    const size_t r = blockIdx.x;
    const __half a = __float2half_rn(k[r * ld + t]), b = __float2half_rn(v[r * ld + t]);
    kv[r * 2 * kSdsaHeadDim + t] = __half_as_ushort(a);
    kv[r * 2 * kSdsaHeadDim + kSdsaHeadDim + t] = __half_as_ushort(b);
}

__device__ __forceinline__ float pow2_scale(float amax) {
    const uint32_t b = __float_as_uint(amax / 448.0f);
    return amax == 0.0f ? 0.0f : __uint_as_float((b + 0x7FFFFFu) & 0x7F800000u);
}
__device__ __forceinline__ uint8_t to_e4m3(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}
/// Four E4M3 codes as floats.
__device__ __forceinline__ float4 e4m3x4(uint32_t c) {
    const uint32_t lo = (c & 0xffu) | ((c & 0xff00u) << 8), hi = ((c >> 16) & 0xffu) | ((c >> 8) & 0xff0000u);
    const uint32_t a = ((lo & 0x00800080u) << 8) | ((lo & 0x007f007fu) << 7);
    const uint32_t b = ((hi & 0x00800080u) << 8) | ((hi & 0x007f007fu) << 7);
    const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&a));
    const float2 y = __half22float2(*reinterpret_cast<const __half2*>(&b));
    return make_float4(x.x * 256.0f, x.y * 256.0f, y.x * 256.0f, y.y * 256.0f);
}

/// Rounds the warp's 128 values to E4M3 with one power-of-two scale: the lane's codes, and the scale.
__device__ __forceinline__ uint32_t fp8_round(const float (&v)[4], float& scale) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) a = fmaxf(a, fabsf(v[i]));
    scale = pow2_scale(warp_max(a));
    const float inv = scale == 0.0f ? 0.0f : 1.0f / scale;
    uint32_t c = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) c |= static_cast<uint32_t>(to_e4m3(v[i] * inv)) << (8 * i);
    return c;
}

/// Block per row: warp 0 the key's layernorm and codes, warps 1.. a query head each. Lane l holds values 4l..4l+3.
__global__ void idx_prepare_kernel(const float* __restrict__ q, const float* __restrict__ k, int64_t ld_k,
                                   const float* __restrict__ w, int64_t ld_w, const float* __restrict__ kn, const float* __restrict__ kb, float eps, int heads,
                                   float head_scale, uint8_t* __restrict__ idx, float* __restrict__ qf,
                                   float* __restrict__ qw) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t r = blockIdx.x;
    float v[4], scale;
    if (warp == 0) {
        const float* x = k + r * ld_k;
        float s = 0.f, var = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = x[4 * lane + i], s += v[i];
        const float mean = warp_sum(s) / static_cast<float>(kIdxDim);
#pragma unroll
        for (int i = 0; i < 4; ++i) var += (v[i] - mean) * (v[i] - mean);
        const float inv = 1.0f / sqrtf(warp_sum(var) / static_cast<float>(kIdxDim) + eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = (v[i] - mean) * inv * kn[4 * lane + i] + kb[4 * lane + i];
        uint32_t* row = reinterpret_cast<uint32_t*>(idx + r * kIdxRowBytes);
        row[lane] = fp8_round(v, scale);
        if (lane == 0) reinterpret_cast<float*>(row)[kIdxDim / 4] = scale;
        return;
    }
    const size_t h = r * heads + (warp - 1);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = q[h * kIdxDim + 4 * lane + i];
    reinterpret_cast<float4*>(qf + h * kIdxDim)[lane] = e4m3x4(fp8_round(v, scale));
    if (lane == 0) qw[h] = w[r * ld_w + (warp - 1)] * scale * head_scale;
}

// ---- indexer scores ---------------------------------------------------------------------------------------------------

/// A block scores kChunk keys for J rows, a warp a key at a time.
template <int J>
__global__ void idx_scores_kernel(const float* __restrict__ qf, const float* __restrict__ qw,
                                  const int32_t* __restrict__ pos, int rows, int64_t keys, const uint8_t* __restrict__ idx,
                                  float* __restrict__ scores, int64_t ld) {
    constexpr int Q = J * kIdxHeads;
    __shared__ float4 q[Q][kIdxDim / 4];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int r0 = blockIdx.y * J;
    for (int i = t; i < Q * kIdxDim / 4; i += kThreads) {
        const int h = i / (kIdxDim / 4), r = min(r0 + h / kIdxHeads, rows - 1);
        q[h][i % (kIdxDim / 4)] =
            reinterpret_cast<const float4*>(qf + (static_cast<size_t>(r) * kIdxHeads + h % kIdxHeads) * kIdxDim)[i % (kIdxDim / 4)];
    }
    // the lane's (row, head) once the products are summed over the warp
    const int mine = lane * Q / 32, row = r0 + mine / kIdxHeads;
    const bool live = row < rows;
    const float weight = qw[static_cast<size_t>(min(row, rows - 1)) * kIdxHeads + mine % kIdxHeads];
    const int64_t last = pos[min(row, rows - 1)];
    const bool writer = lane % (128 / Q) == 0;
    __syncthreads();
    for (int64_t key = static_cast<int64_t>(blockIdx.x) * kChunk + warp; key < min(keys, (static_cast<int64_t>(blockIdx.x) + 1) * kChunk);
         key += kWarps) {
        const uint32_t* kr = reinterpret_cast<const uint32_t*>(idx + static_cast<size_t>(key) * kIdxRowBytes);
        const float4 k = e4m3x4(kr[lane]);
        const float ks = reinterpret_cast<const float*>(kr)[kIdxDim / 4];
        float d[Q];
#pragma unroll
        for (int h = 0; h < Q; ++h) {
            const float4 a = q[h][lane];
            d[h] = fmaf(a.w, k.w, fmaf(a.z, k.z, fmaf(a.y, k.y, a.x * k.x)));
        }
        warp_scatter_sum<Q>(d, lane);
        // the four heads of a row sit in neighbouring groups of 32 / Q lanes
        float s = weight * fmaxf(d[0], 0.0f);
        s += __shfl_xor_sync(0xffffffffu, s, 32 / Q);
        s += __shfl_xor_sync(0xffffffffu, s, 64 / Q);
        if (writer && live) scores[static_cast<size_t>(row) * ld + key] = key <= last ? s * ks : -INFINITY;
    }
}

// ---- attention --------------------------------------------------------------------------------------------------------

__device__ __forceinline__ int64_t key_at(const int32_t* sel, int64_t i) { return sel ? sel[i] : i; }

__global__ void attend_kernel(const float* __restrict__ q, int64_t ld_q, const int32_t* __restrict__ pos,
                              const int32_t* __restrict__ sel, int top_k, float scale, const uint16_t* __restrict__ kv,
                              int chunks, AttendPart* __restrict__ parts) {
    __shared__ float4 sq[kHeads][kSdsaHeadDim / 4];
    __shared__ __align__(16) float p[kChunk][kHeads];
    __shared__ int32_t at[kChunk];
    __shared__ float sm[kHeads], sl[kHeads];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const size_t r = blockIdx.y;
    const int64_t n_keys = static_cast<int64_t>(pos[r]) + 1, k0 = static_cast<int64_t>(blockIdx.x) * kChunk;
    const int32_t* list = n_keys > top_k ? sel + r * top_k : nullptr;
    const int n = static_cast<int>(min(min(n_keys, static_cast<int64_t>(top_k)) - k0, static_cast<int64_t>(kChunk)));
    if (n <= 0) return;
#pragma unroll
    for (int i = 0; i < kHeads * kSdsaHeadDim / 4 / kThreads; ++i) {
        const int j = i * kThreads + t;
        sq[j / (kSdsaHeadDim / 4)][j % (kSdsaHeadDim / 4)] = reinterpret_cast<const float4*>(q + r * ld_q)[j];
    }
    if (t < n) at[t] = static_cast<int32_t>(key_at(list, k0 + t));
    __syncthreads();

    // scores: a warp a key, lane l the key's values 8l..8l+7
    for (int i = warp; i < n; i += kWarps) {
        const uint4 raw = reinterpret_cast<const uint4*>(kv + static_cast<size_t>(at[i]) * 2 * kSdsaHeadDim)[lane];
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
        const float2 a = __half22float2(h2[0]), b = __half22float2(h2[1]), c = __half22float2(h2[2]), d = __half22float2(h2[3]);
        float s[kHeads];
#pragma unroll
        for (int h = 0; h < kHeads; ++h) {
            const float4 x = sq[h][2 * lane], y = sq[h][2 * lane + 1];
            s[h] = fmaf(x.w, b.y, fmaf(x.z, b.x, fmaf(x.y, a.y, x.x * a.x)));
            s[h] = fmaf(y.w, d.y, fmaf(y.z, d.x, fmaf(y.y, c.y, fmaf(y.x, c.x, s[h]))));
        }
        warp_scatter_sum<kHeads>(s, lane);
        if ((lane & 1) == 0) p[i][lane >> 1] = s[0] * scale;
    }
    __syncthreads();
    // softmax: head h on threads 16 i + h
    {
        const int h = t % kHeads;
        float top = -INFINITY, sum = 0.0f;
        for (int i = t / kHeads; i < n; i += kThreads / kHeads) top = fmaxf(top, p[i][h]);
        // a head's 16 threads are 16 apart: two lanes of each warp
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 16));
        __shared__ float part_max[kWarps][kHeads];
        if (lane < kHeads) part_max[warp][lane] = top;
        __syncthreads();
        top = -INFINITY;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) top = fmaxf(top, part_max[w][h]);
        for (int i = t / kHeads; i < n; i += kThreads / kHeads) {
            const float e = __expf(p[i][h] - top);
            p[i][h] = e;
            sum += e;
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 16);
        __syncthreads();
        if (lane < kHeads) part_max[warp][lane] = sum;
        __syncthreads();
        if (t < kHeads) {
            float l = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) l += part_max[w][t];
            sm[t] = top, sl[t] = l;
        }
    }
    __syncthreads();
    // values: thread t owns value t of every head
    float o[kHeads];
#pragma unroll
    for (int h = 0; h < kHeads; ++h) o[h] = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float v = __half2float(__ushort_as_half(kv[(static_cast<size_t>(at[i]) * 2 + 1) * kSdsaHeadDim + t]));
#pragma unroll
        for (int g = 0; g < kHeads / 4; ++g) {
            const float4 w = reinterpret_cast<const float4*>(p[i])[g];
            o[4 * g] = fmaf(w.x, v, o[4 * g]);
            o[4 * g + 1] = fmaf(w.y, v, o[4 * g + 1]);
            o[4 * g + 2] = fmaf(w.z, v, o[4 * g + 2]);
            o[4 * g + 3] = fmaf(w.w, v, o[4 * g + 3]);
        }
    }
    AttendPart& out = parts[r * chunks + blockIdx.x];
    if (t < kHeads) out.m[t] = sm[t], out.l[t] = sl[t];
#pragma unroll
    for (int h = 0; h < kHeads; ++h) out.o[h][t] = o[h];
}

/// A block a (head, row): the chunks' states in order.
__global__ void merge_kernel(const int32_t* __restrict__ pos, int top_k, int chunks, const AttendPart* __restrict__ parts,
                             float* __restrict__ out) {
    const int h = blockIdx.x, t = threadIdx.x;
    const size_t r = blockIdx.y;
    const int64_t n = min(static_cast<int64_t>(pos[r]) + 1, static_cast<int64_t>(top_k));
    const int used = static_cast<int>((n + kChunk - 1) / kChunk);
    const AttendPart* p = parts + r * chunks;
    float top = -INFINITY, l = 0.0f, o = 0.0f;
    for (int c = 0; c < used; ++c) top = fmaxf(top, p[c].m[h]);
    for (int c = 0; c < used; ++c) {
        const float f = __expf(p[c].m[h] - top);
        l = fmaf(f, p[c].l[h], l);
        o = fmaf(f, p[c].o[h][t], o);
    }
    out[(r * kHeads + h) * kSdsaHeadDim + t] = o / l;
}

// ---- router and layernorm ---------------------------------------------------------------------------------------------

__global__ void route_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int n, int k, float scale,
                             int32_t* __restrict__ ids, float* __restrict__ weights) {
    const size_t r = blockIdx.x;
    const int t = threadIdx.x;
    float key[2], sig[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int e = t + i * kThreads;
        sig[i] = e < n ? 1.0f / (1.0f + __expf(-logits[r * n + e])) : 0.0f;
        key[i] = e < n ? sig[i] + bias[e] : -INFINITY;
    }
    __shared__ float best[kWarps], picked[16];
    __shared__ int who[kWarps];
    for (int j = 0; j < k; ++j) {
        const float mine = fmaxf(key[0], key[1]);
        const float top = warp_max(mine);
        int at = mine == top ? (key[0] == top ? t : t + kThreads) : 1 << 20;
#pragma unroll
        for (int o = 16; o; o >>= 1) at = min(at, __shfl_xor_sync(0xffffffffu, at, o));
        if ((t & 31) == 0) best[t >> 5] = top, who[t >> 5] = at;
        __syncthreads();
        float b = best[0];
        int w = who[0];
#pragma unroll
        for (int i = 1; i < kWarps; ++i)
            if (best[i] > b || (best[i] == b && who[i] < w)) b = best[i], w = who[i];
        __syncthreads();
        if (w % kThreads == t) {
            picked[j] = sig[w / kThreads];
            key[w / kThreads] = -INFINITY;
            ids[r * k + j] = w;
        }
        __syncthreads();
    }
    if (t >= k) return;
    float sum = 0.0f;
    for (int j = 0; j < k; ++j) sum += picked[j];
    weights[r * k + t] = picked[t] / (sum + 1e-20f) * scale;
}

__device__ float block_sum(float v, float* part) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < kWarps; ++i) s += part[i];
    __syncthreads();
    return s;
}

__global__ void layernorm_kernel(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
                                 int n, float eps, float* __restrict__ out) {
    constexpr int kMax = 16;
    __shared__ float part[kWarps];
    const float* xr = x + static_cast<size_t>(blockIdx.x) * n;
    float v[kMax], s = 0.0f, q = 0.0f;
    const int m = n / kThreads;
    for (int i = 0; i < m; ++i) v[i] = xr[threadIdx.x + i * kThreads], s += v[i];
    const float mean = block_sum(s, part) / static_cast<float>(n);
    for (int i = 0; i < m; ++i) q += (v[i] - mean) * (v[i] - mean);
    const float inv = 1.0f / sqrtf(block_sum(q, part) / static_cast<float>(n) + eps);
    for (int i = 0; i < m; ++i) {
        const int c = threadIdx.x + i * kThreads;
        out[static_cast<size_t>(blockIdx.x) * n + c] = (v[i] - mean) * inv * w[c] + b[c];
    }
}

// ---- the routed experts' sum ------------------------------------------------------------------------------------------

__global__ void combine_kernel(const float* __restrict__ e, const float* __restrict__ host, const uint8_t* __restrict__ off,
                               const float* __restrict__ w, int k, int width, const float* __restrict__ norm, float eps,
                               float* __restrict__ out) {
    const size_t r = blockIdx.x;
    constexpr int kMax = 4;   ///< values a thread holds
    const int t = threadIdx.x;
    float s[kMax], sq = 0.0f;
#pragma unroll
    for (int i = 0; i < kMax; ++i) s[i] = 0.0f;
    for (int j = 0; j < k; ++j) {
        const size_t p = r * k + j;
        const float* x = (off[p] ? host : e) + p * width;
        const float wj = w[p];
        for (int i = 0, c = t; c < width; ++i, c += kThreads) s[i] = fmaf(wj, x[c], s[i]);
    }
#pragma unroll
    for (int i = 0; i < kMax; ++i) sq = fmaf(s[i], s[i], sq);
    __shared__ float part[kWarps];
    const float inv = 1.0f / sqrtf(block_sum(sq, part) / static_cast<float>(width) + eps);
    for (int i = 0, c = t; c < width; ++i, c += kThreads) out[r * width + c] = s[i] * inv * norm[c];
}

__global__ void move_rows_kernel(const float* __restrict__ from, float* __restrict__ to, const int32_t* __restrict__ dst, int width) {
    const size_t r = blockIdx.x, d = dst ? dst[r] : r;
    for (int c = threadIdx.x; c < width; c += kThreads) to[d * width + c] = from[r * width + c];
}

int chunks_of(int64_t keys) { return static_cast<int>((keys + kChunk - 1) / kChunk); }

}  // namespace

void kv_store(const float* k, const float* v, int64_t ld, int64_t pos0, int rows, const Cache& c, void* stream) {
    if (rows <= 0) return;
    kv_store_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(k, v, ld, c.kv + static_cast<size_t>(pos0) * 2 * kSdsaHeadDim);
    check("kv_store");
}

void idx_prepare(const float* q, const float* k, int64_t ld_k, const float* w, int64_t ld_w, const float* k_norm,
                 const float* k_bias, float eps, int64_t pos0, int rows, int heads, float head_scale, const Cache& c, float* qf, float* qw, void* stream) {
    if (rows <= 0) return;
    idx_prepare_kernel<<<rows, (1 + heads) * 32, 0, (cudaStream_t) stream>>>(
        q, k, ld_k, w, ld_w, k_norm, k_bias, eps, heads, head_scale, c.idx + static_cast<size_t>(pos0) * kIdxRowBytes, qf, qw);
    check("idx_prepare");
}

void idx_scores(const float* qf, const float* qw, const int32_t* pos, int rows, int64_t keys, const Cache& c, float* scores,
                int64_t ld, bool prompt, void* stream) {
    if (rows <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const unsigned x = static_cast<unsigned>(chunks_of(keys));
    static const bool cores = has_prompt_attend();
    if (prompt && cores) prompt_scores(qf, qw, pos, rows, keys, c.idx, scores, ld, stream);
    else if (rows == 1) idx_scores_kernel<1><<<dim3(x, 1), kThreads, 0, s>>>(qf, qw, pos, rows, keys, c.idx, scores, ld);
    else idx_scores_kernel<8><<<dim3(x, (rows + 7) / 8), kThreads, 0, s>>>(qf, qw, pos, rows, keys, c.idx, scores, ld);
    check("idx_scores");
}

size_t attend_scratch_bytes(int rows, int64_t keys) { return static_cast<size_t>(rows) * chunks_of(keys) * sizeof(AttendPart); }

void attend(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int top_k, float scale,
            const Cache& c, int64_t keys, void* scratch, float* out, bool prompt, void* stream) {
    if (rows <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const int chunks = chunks_of(std::min<int64_t>(keys, top_k));
    AttendPart* parts = static_cast<AttendPart*>(scratch);
    static const bool cores = has_prompt_attend();
    if (prompt && cores) prompt_attend_parts(q, ld_q, pos, sel, rows, top_k, scale, c.kv, chunks, parts, stream);
    else attend_kernel<<<dim3(chunks, rows), kThreads, 0, s>>>(q, ld_q, pos, sel, top_k, scale, c.kv, chunks, parts);
    merge_kernel<<<dim3(kHeads, rows), kThreads, 0, s>>>(pos, top_k, chunks, parts, out);
    check("attend");
}

void route(const float* logits, const float* bias, int rows, int n_expert, int k, float scale, int32_t* ids, float* weights,
           void* stream) {
    if (rows <= 0) return;
    if (n_expert > 2 * kThreads || k > 16) throw std::runtime_error("mistral5 route: too many experts");
    route_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(logits, bias, n_expert, k, scale, ids, weights);
    check("route");
}

void layernorm(const float* x, const float* w, const float* b, int rows, int n, float eps, float* out, void* stream) {
    if (rows <= 0) return;
    if (n % kThreads != 0 || n > 16 * kThreads) throw std::runtime_error("mistral5 layernorm: unsupported width");
    layernorm_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, w, b, n, eps, out);
    check("layernorm");
}

void latent_combine_split(const float* e, const float* host, const uint8_t* off, const float* w, int rows, int k, int width,
                          const float* norm, float eps, float* out, void* stream) {
    if (rows <= 0) return;
    if (width > 4 * kThreads) throw std::runtime_error("mistral5 latent_combine: too wide");
    combine_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(e, host, off, w, k, width, norm, eps, out);
    check("latent_combine");
}

void move_rows(const float* from, float* to, const int32_t* dst, int rows, int width, void* stream) {
    if (rows <= 0) return;
    move_rows_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(from, to, dst, width);
    check("move_rows");
}

}  // namespace basalt::models::mistral5::oldgpu
