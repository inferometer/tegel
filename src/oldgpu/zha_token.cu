// src/oldgpu/zha_token.cu - a written token's attention through the index.
// Adapted from zha_exact_dec_group_kernel, zha_tail_dec_kernel and zha_join_kernel of PolyStrata #336 (zha.cuh), to the
// lists, bits and rows of zha_kernels.hpp.
#include "oldgpu/zha.cuh"

namespace basalt::oldgpu::zha {
namespace {

constexpr int kWarps = 4;
constexpr int kLanesRow = 8, kLaneValues = kDim / kLanesRow;   ///< of a warp's four rows of values at a time

/// A row's keys times the three queries, from 4-bit codes, or below from 8-bit ones.
__device__ __forceinline__ void add4(const Rows4& rows, size_t row, const float (&q)[kPer][kDim], float (&s)[kPer]) {
    float d[kScales];
    scales_of(rows.kd + row * kScales, d);
#pragma unroll
    for (int b = 0; b < kScales; ++b) {
        const uint4 u = reinterpret_cast<const uint4*>(rows.k + row * kCodes)[b];
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
        float part[kPer] = {};
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const float x = code4(w[k], n);
#pragma unroll
                for (int h = 0; h < kPer; ++h) part[h] += x * q[h][32 * b + 8 * k + n];
            }
#pragma unroll
        for (int h = 0; h < kPer; ++h) s[h] += part[h] * d[b];
    }
}
__device__ __forceinline__ void add8(const Ring8& ring, size_t row, const float (&q)[kPer][kDim], float (&s)[kPer]) {
    float d[kScales];
    scales_of(ring.kd + row * kScales, d);
#pragma unroll
    for (int b = 0; b < kScales; ++b) {
        float part[kPer] = {};
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint4 u = reinterpret_cast<const uint4*>(ring.k + row * kDim)[2 * b + half];
            const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int k = 0; k < 4; ++k)
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const float x = code8(w[k], n);
#pragma unroll
                    for (int h = 0; h < kPer; ++h) part[h] += x * q[h][32 * b + 16 * half + 4 * k + n];
                }
        }
#pragma unroll
        for (int h = 0; h < kPer; ++h) s[h] += part[h] * d[b];
    }
}

struct Token {
    const float *q, *rel, *table, *sinks;
    float* out;
    int64_t pos;
    int heads, chunks, n_rel, extent;   ///< heads: of keys and values
    float* part;
};
constexpr int kParts = kTokenExact + kTokenTail;
__device__ __forceinline__ float* part_of(const Token& a, int head, int part) { return a.part + (static_cast<size_t>(head) * kParts + part) * kPartFloats; }

/// The chosen chunks and the recent keys of a key/value head's three queries, blockIdx.y of kTokenExact parts of them: a warp a
/// chunk at a time, two keys a lane.
__global__ void __launch_bounds__(kWarps * 32) token_exact_kernel(Token a, Rows4 pool, Ring8 ring, const int* __restrict__ list, const int* __restrict__ place) {
    __shared__ float q[kPer][kDim], rel[kPer][16], tops[kWarps][kPer], sums[kWarps][kPer], outs[kWarps][kPer][kDim];
    const int g = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5;
    for (int i = t; i < kPer * kDim; i += blockDim.x) q[i / kDim][i % kDim] = a.q[(static_cast<size_t>(g) * kPer + i / kDim) * kDim + i % kDim] * kQueryScale;
    for (int i = t; i < kPer * a.n_rel; i += blockDim.x) rel[i / a.n_rel][i % a.n_rel] = a.rel[(static_cast<size_t>(g) * kPer + i / a.n_rel) * a.n_rel + i % a.n_rel];
    __syncthreads();
    int64_t first = 0;
    far_chunks(a.pos, &first);
    list += g * kListInts, place += g * (kMost + 1);
    const int listed = list[0], c_ring = static_cast<int>(first / kChunk);
    const int items = listed + static_cast<int>(a.pos / kChunk) - c_ring + 1, each = (items + kTokenExact - 1) / kTokenExact;
    const int from = blockIdx.y * each, to = min(items, from + each);
    const int sub = lane / kLanesRow, col = lane % kLanesRow;   // for the values: row `sub` of four, its values [16 col, + 16)
    float top[kPer], sum[kPer], o[kPer][kLaneValues];
#pragma unroll
    for (int h = 0; h < kPer; ++h) {
        top[h] = -INFINITY, sum[h] = 0.0f;
#pragma unroll
        for (int i = 0; i < kLaneValues; ++i) o[h][i] = 0.0f;
    }
    for (int it = from + w; it < to; it += kWarps) {
        const bool recent = it >= listed;
        const int c = recent ? c_ring + it - listed : list[1 + it];
        const int64_t j0 = static_cast<int64_t>(c) * kChunk;
        const int keys = static_cast<int>(min(static_cast<int64_t>(kChunk), a.pos + 1 - j0));
        // a chunk's rows lie one after the other, in the ring too, whose cells are whole chunks
        const size_t base = recent ? static_cast<size_t>(j0 % ring.cells) * a.heads + g : (static_cast<size_t>(g) * kPool + place[it]) * kChunk;
        const size_t step = recent ? a.heads : 1;
        float s[2][kPer];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int j = lane + 32 * half;
            float x[kPer] = {};
            if (j < keys) {
                if (recent) add8(ring, base + j * step, q, x);
                else add4(pool, base + j * step, q, x);
                const int64_t back = a.pos - (j0 + j);
                if (back < a.extent) {
                    const float* row = a.table + back * a.n_rel;
                    for (int k = 0; k < a.n_rel; ++k) {
                        const float y = row[k];
#pragma unroll
                        for (int h = 0; h < kPer; ++h) x[h] += rel[h][k] * y;
                    }
                }
            }
#pragma unroll
            for (int h = 0; h < kPer; ++h) s[half][h] = j < keys ? x[h] : -INFINITY;
        }
#pragma unroll
        for (int h = 0; h < kPer; ++h) {
            const float now = fmaxf(top[h], warp_max(fmaxf(s[0][h], s[1][h]))), fade = top[h] == -INFINITY ? 0.0f : expf(top[h] - now);
            s[0][h] = expf(s[0][h] - now), s[1][h] = expf(s[1][h] - now);
            sum[h] = sum[h] * fade + warp_sum(s[0][h] + s[1][h]);
#pragma unroll
            for (int i = 0; i < kLaneValues; ++i) o[h][i] *= fade;
            top[h] = now;
        }
        for (int j = 0; j < kChunk; j += 4) {
            float weight[kPer];
#pragma unroll
            for (int h = 0; h < kPer; ++h) weight[h] = __shfl_sync(0xffffffffu, j < 32 ? s[0][h] : s[1][h], (j & 31) + sub);
            if (j + sub >= keys) continue;
            const size_t row = base + (j + sub) * step;
            uint32_t code[4];
            float d;
            if (recent) {
                const uint4 u = reinterpret_cast<const uint4*>(ring.v + row * kDim)[col];
                code[0] = u.x, code[1] = u.y, code[2] = u.z, code[3] = u.w, d = half_of(ring.vd[row * kScales + col / 2]);
            } else {
                const uint2 u = reinterpret_cast<const uint2*>(pool.v + row * kCodes)[col];
                code[0] = u.x, code[1] = u.y, d = half_of(pool.vd[row * kScales + col / 2]);
            }
#pragma unroll
            for (int i = 0; i < kLaneValues; ++i) {
                const float v = (recent ? code8(code[i / 4], i % 4) : code4(code[i / 8], i % 8)) * d;
#pragma unroll
                for (int h = 0; h < kPer; ++h) o[h][i] += weight[h] * v;
            }
        }
    }
#pragma unroll
    for (int h = 0; h < kPer; ++h) {
        if (lane == 0) tops[w][h] = top[h], sums[w][h] = sum[h];
#pragma unroll
        for (int i = 0; i < kLaneValues; ++i) {   // the four rows' sums of a value
            float x = o[h][i];
#pragma unroll
            for (int l = kLanesRow; l < 32; l <<= 1) x += __shfl_xor_sync(0xffffffffu, x, l);
            if (sub == 0) outs[w][h][kLaneValues * col + i] = x;
        }
    }
    __syncthreads();
    if (w >= kPer) return;   // a warp a query from here
    float high = -INFINITY, all = 0.0f, y[4] = {};
#pragma unroll
    for (int k = 0; k < kWarps; ++k) high = fmaxf(high, tops[k][w]);
#pragma unroll
    for (int k = 0; k < kWarps; ++k) {
        if (tops[k][w] == -INFINITY) continue;
        const float f = expf(tops[k][w] - high);
        all += sums[k][w] * f;
#pragma unroll
        for (int i = 0; i < 4; ++i) y[i] += outs[k][w][4 * lane + i] * f;
    }
    float* to_part = part_of(a, g * kPer + w, blockIdx.y);
#pragma unroll
    for (int i = 0; i < 4; ++i) to_part[4 * lane + i] = y[i];
    if (lane == 0) to_part[kDim] = high, to_part[kDim + 1] = all;
}

/// The far chunks not chosen, each as one key: the values of its best summary, weighed by its score. blockIdx.x: the query head.
__global__ void __launch_bounds__(kWarps * 32) token_tail_kernel(Token a, const float* __restrict__ score, const uint8_t* __restrict__ ref, const uint32_t* __restrict__ bits, Sums sums) {
    __shared__ float tops[kWarps], weights[kWarps], outs[kWarps][kDim];
    const int head = blockIdx.x, g = head / kPer, t = threadIdx.x, lane = t & 31, w = t >> 5;
    score += static_cast<size_t>(head) * a.chunks, ref += static_cast<size_t>(head) * a.chunks, bits += static_cast<size_t>(g) * (a.chunks / 32);
    int64_t first = 0;
    const int n = far_chunks(a.pos, &first), each = (n + kTokenTail - 1) / kTokenTail;
    const int from = 1 + blockIdx.y * each, to = min(n + 1, from + each);
    float high = -INFINITY;
    for (int c = from + t; c < to; c += blockDim.x)
        if (!bit(bits, c)) high = fmaxf(high, score[c]);
    high = warp_max(high);
    if (lane == 0) tops[w] = high;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < kWarps; ++k) high = fmaxf(high, tops[k]);
    const int sub = lane / kLanesRow, col = lane % kLanesRow;
    float all = 0.0f, o[kLaneValues];
#pragma unroll
    for (int i = 0; i < kLaneValues; ++i) o[i] = 0.0f;
    if (high != -INFINITY)
        for (int c0 = from + 32 * w; c0 < to; c0 += blockDim.x) {
            const int c = c0 + lane;
            const bool live = c < to && !bit(bits, c);
            const float mine = live ? expf(score[c] - high) : 0.0f;
            const int best = live ? ref[c] : 0;
            all += mine;
            for (int j = 0; j < 32; j += 4) {
                const float weight = __shfl_sync(0xffffffffu, mine, j + sub);
                const int r = __shfl_sync(0xffffffffu, best, j + sub);
                if (weight == 0.0f) continue;
                const size_t row = (static_cast<size_t>(g) * a.chunks + c0 + j + sub) * kRefs + r;
                const uint2 u = reinterpret_cast<const uint2*>(sums.at.v + row * kCodes)[col];
                const float f = weight * half_of(sums.at.vd[row * kScales + col / 2]);
#pragma unroll
                for (int i = 0; i < kLaneValues; ++i) o[i] += f * code4(i < 8 ? u.x : u.y, i % 8);
            }
        }
    all = warp_sum(all);
    if (lane == 0) weights[w] = all;
#pragma unroll
    for (int i = 0; i < kLaneValues; ++i) {
        float x = o[i];
#pragma unroll
        for (int l = kLanesRow; l < 32; l <<= 1) x += __shfl_xor_sync(0xffffffffu, x, l);
        if (sub == 0) outs[w][kLaneValues * col + i] = x;
    }
    __syncthreads();
    float* to_part = part_of(a, head, kTokenExact + blockIdx.y);
    float x = 0.0f;
#pragma unroll
    for (int k = 0; k < kWarps; ++k) x += outs[k][t];
    to_part[t] = x;
    if (t == 0) to_part[kDim] = high, to_part[kDim + 1] = weights[0] + weights[1] + weights[2] + weights[3];
}

/// A block a query head, a thread a value.
__global__ void __launch_bounds__(kDim) join_kernel(Token a) {
    const int head = blockIdx.x, t = threadIdx.x;
    const float sink = a.sinks != nullptr ? a.sinks[head] : -INFINITY;
    float high = sink;
    for (int p = 0; p < kParts; ++p) high = fmaxf(high, part_of(a, head, p)[kDim]);
    float all = a.sinks != nullptr ? expf(sink - high) : 0.0f, x = 0.0f;
    for (int p = 0; p < kParts; ++p) {
        const float* from = part_of(a, head, p);
        if (from[kDim] == -INFINITY) continue;
        const float f = expf(from[kDim] - high);
        all += from[kDim + 1] * f, x += from[t] * f;
    }
    a.out[static_cast<size_t>(head) * kDim + t] = x / all;
}

}  // namespace

void token_attention(const Feed& f, int row, const Shape& s, const Ring8& ring, const Sums& sums, const Pool& p, const float* score, const uint8_t* ref,
                     const uint32_t* bits, const int* list, const int* place, float* part, cudaStream_t st) {
    const size_t at = static_cast<size_t>(row) * s.n_head();
    Token a{};
    a.q = f.q + at * kDim, a.rel = f.rel != nullptr ? f.rel + at * s.n_rel : nullptr, a.table = f.table, a.sinks = f.sinks != nullptr ? f.sinks + at : nullptr;
    a.out = f.out + at * kDim, a.pos = f.pos + row, a.heads = s.kv_heads, a.chunks = s.chunks(), a.part = part;
    if (f.rel != nullptr) a.n_rel = s.n_rel, a.extent = s.extent;
    const unsigned heads = static_cast<unsigned>(s.n_head());
    token_tail_kernel<<<dim3(heads, kTokenTail), kWarps * 32, 0, st>>>(a, score, ref, bits, sums);
    token_exact_kernel<<<dim3(static_cast<unsigned>(s.kv_heads), kTokenExact), kWarps * 32, 0, st>>>(a, p.at, ring, list, place);
    join_kernel<<<heads, kDim, 0, st>>>(a);
    check("a token's attention");
}

}  // namespace basalt::oldgpu::zha
