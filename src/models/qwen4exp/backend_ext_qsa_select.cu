// src/models/qwen4exp/backend_ext_qsa_select.cu - the choice of cells of the Qwen4 old-GPU QSA extension ops
// (qsa_index_append, qsa_select).  Plain sm_60+ compatible CUDA.  Exact semantics and layouts are documented in
// include/basalt/models/qwen4exp/backend_ext.hpp.
//
// qsa_select_cores_kernel is written new for RTX 20 and RTX 30 after the idea of Basalt-Ampere's block_scores_bf16_kernel
// (src/models/qwen4exp/kernels/qsa_select_scores.cuh, 4aaccf2ab, itself adapted from NInfer's indexer_score_tile,
// Apache-2.0: see THIRD_PARTY_LICENSES): a block holds a tile of queries as tensor-core fragments and walks the pooled
// keys in stages, the next stage read under this one's products.
//
// The choice in two passes (qsa_select_band_kernel) is Basalt's idea (include/basalt/models/qwen4exp/kernels/qsa_two_pass.hpp
// and src/models/qwen4exp/kernels/qsa_select_two_pass.cuh, Basalt-Ampere 4aaccf2ab, MIT, see THIRD_PARTY_LICENSES): score
// every block cheaply, bound the error, score again exactly the blocks whose bound reaches the cut.  Written new: the cheap
// scores are FP16 where Basalt's are TF32, which RTX 20 does not have, and the bound is one number a row.
#include "basalt/core/device.hpp"
#include "models/qwen4exp/backend_ext_cores.cuh"
#include "models/qwen4exp/backend_ext_qsa.cuh"

namespace basalt::models::qwen4exp::backend_ext {
namespace {

// ---- qsa_index_append ------------------------------------------------------------------------------------------

struct QsaIndexKernelArgs {
    const float* raw_k;
    const int32_t* pos_dev;
    int32_t pos_base;
    const float* gamma;
    float eps;
    float* tail;
    float* dead;
    float* pooled;
    int64_t pooled_stride;
    int32_t* block_pos;
    const float* cos_tab;
    const float* sin_tab;
    int64_t rows;
    int64_t idx_dim;
    int64_t idx_block;
    int64_t n_rot;
    int64_t max_cells;
};

__global__ void qsa_index_append_kernel(QsaIndexKernelArgs a) {
    __shared__ float red[8];
    const int64_t D = a.idx_dim;
    const int64_t R = a.idx_block;
    const int64_t half = a.n_rot / 2;
    const float inv_r = 1.0f / static_cast<float>(R);
    const int tid = threadIdx.x;

    for (int64_t row = 0; row < a.rows; ++row) {
        const int64_t cell = a.pos_dev != nullptr ? static_cast<int64_t>(a.pos_dev[row]) : row;
        if (cell < 0 || cell >= a.max_cells) continue;
        const int64_t slot = cell % R;
        const bool first = (cell == 0);
        const bool complete = (slot == R - 1);

        if (slot < R - 1) {
            for (int64_t d = tid; d < D; d += blockDim.x) {
                const float raw = a.raw_k[row * D + d];
                a.tail[slot * D + d] = fp16_bits_to_f32(f32_to_fp16(raw));
            }
        }
        if (!first && !complete) {
            __syncthreads();
            continue;
        }

        auto incoming_at = [&](int64_t d) -> float {
            const float raw = a.raw_k[row * D + d];
            return fp16_bits_to_f32(f32_to_fp16(raw));
        };
        auto mean_at = [&](int64_t d) -> float {
            if (first) {
                const float incoming = incoming_at(d);
                float sum = incoming;
                for (int64_t j = 1; j < R; ++j) sum += incoming;
                return sum * inv_r;
            }
            float sum = 0.0f;
            for (int64_t j = 0; j < R - 1; ++j) sum += a.tail[j * D + d];
            sum += incoming_at(d);
            return sum * inv_r;
        };

        float part = 0.0f;
        for (int64_t d = tid; d < D; d += blockDim.x) {
            const float m = mean_at(d);
            part += m * m;
        }
        const float ss = block_sum_256_qsa(part, red);
        const float scale = rsqrt_f32(ss / static_cast<float>(D) + a.eps);

        const int64_t block = complete ? cell / R : 0;
        const int64_t rot_pos = complete ? static_cast<int64_t>(a.pos_base) + block * R : 0;
        float* dst = first ? a.pooled : a.pooled + block * a.pooled_stride;

        for (int64_t d = tid; d < D; d += blockDim.x) {
            if (d < a.n_rot) continue;
            const float y = (scale * mean_at(d)) * a.gamma[d];
            dst[d] = y;
            if (first) a.dead[d] = y;
        }
        for (int64_t i = tid; i < half; i += blockDim.x) {
            const float av = (scale * mean_at(i)) * a.gamma[i];
            const float bv = (scale * mean_at(i + half)) * a.gamma[i + half];
            const float c = a.cos_tab[rot_pos * half + i];
            const float s = a.sin_tab[rot_pos * half + i];
            float oa = 0.0f, ob = 0.0f;
            rope_neox_pair(av, bv, c, s, oa, ob);
            dst[i] = oa;
            dst[i + half] = ob;
            if (first) {
                a.dead[i] = oa;
                a.dead[i + half] = ob;
            }
        }
        if (!first) {
            float* spare = a.pooled + (block + 1) * a.pooled_stride;
            for (int64_t d = tid; d < D; d += blockDim.x) spare[d] = a.dead[d];
            if (tid == 0) a.block_pos[0] = static_cast<int32_t>(rot_pos);
        }
        __syncthreads();
    }
}

// The appends of a chunk whose rows are the cells a.first_cell, a.first_cell + 1, ...: one block of threads pools one
// block of cells that ends inside the chunk, with the sums in the order of qsa_index_append_kernel, so the bits are
// its bits.  After Basalt's native_qsa_indexer_append_batch (src/models/qwen4exp/kernels/native_qsa_indexer.cu,
// Basalt-Ampere 4aaccf2ab, MIT, see THIRD_PARTY_LICENSES): the idea of a chunk's appends in three launches; written
// new for this kernel's state.
__global__ void qsa_index_pool_blocks_kernel(QsaIndexKernelArgs a, int64_t first_cell) {
    __shared__ float red[8];
    const int64_t D = a.idx_dim;
    const int64_t R = a.idx_block;
    const int64_t half = a.n_rot / 2;
    const float inv_r = 1.0f / static_cast<float>(R);
    const int tid = threadIdx.x;
    const int64_t block = first_cell / R + blockIdx.x;
    // a cell before the chunk is in the tail, where its append left it
    auto mean_at = [&](int64_t d) -> float {
        float sum = 0.0f;
        for (int64_t j = 0; j < R; ++j) {
            const int64_t row = block * R + j - first_cell;
            sum += row < 0 ? a.tail[j * D + d] : fp16_bits_to_f32(f32_to_fp16(a.raw_k[row * D + d]));
        }
        return sum * inv_r;
    };
    float part = 0.0f;
    for (int64_t d = tid; d < D; d += blockDim.x) {
        const float m = mean_at(d);
        part += m * m;
    }
    const float ss = block_sum_256_qsa(part, red);
    const float scale = rsqrt_f32(ss / static_cast<float>(D) + a.eps);
    const int64_t rot_pos = static_cast<int64_t>(a.pos_base) + block * R;
    float* dst = a.pooled + block * a.pooled_stride;
    for (int64_t d = tid; d < D; d += blockDim.x) {
        if (d < a.n_rot) continue;
        dst[d] = (scale * mean_at(d)) * a.gamma[d];
    }
    for (int64_t i = tid; i < half; i += blockDim.x) {
        const float av = (scale * mean_at(i)) * a.gamma[i];
        const float bv = (scale * mean_at(i + half)) * a.gamma[i + half];
        float oa = 0.0f, ob = 0.0f;
        rope_neox_pair(av, bv, a.cos_tab[rot_pos * half + i], a.sin_tab[rot_pos * half + i], oa, ob);
        dst[i] = oa;
        dst[i + half] = ob;
    }
}

// What the chunk's appends leave behind them: the tail's cells, the dead key after the last pooled block (`pooled`
// of them, 0 for none) and that block's position.  Runs after the blocks kernel, which reads the tail of before.
__global__ void qsa_index_tail_kernel(QsaIndexKernelArgs a, int64_t first_cell, int64_t pooled) {
    const int64_t D = a.idx_dim;
    const int64_t R = a.idx_block;
    const int tid = threadIdx.x;
    for (int64_t row = a.rows > R ? a.rows - R : 0; row < a.rows; ++row) {
        const int64_t slot = (first_cell + row) % R;
        if (slot == R - 1) continue;
        for (int64_t d = tid; d < D; d += blockDim.x) a.tail[slot * D + d] = fp16_bits_to_f32(f32_to_fp16(a.raw_k[row * D + d]));
    }
    if (pooled <= 0) return;
    const int64_t last = first_cell / R + pooled - 1;
    float* spare = a.pooled + (last + 1) * a.pooled_stride;
    for (int64_t d = tid; d < D; d += blockDim.x) spare[d] = a.dead[d];
    if (tid == 0) a.block_pos[0] = static_cast<int32_t>(static_cast<int64_t>(a.pos_base) + last * R);
}

// ---- qsa_select ------------------------------------------------------------------------------------------------

struct QsaSelectKernelArgs {
    const float* q_idx;
    const float* pooled;
    int64_t pooled_stride;
    const float* dead;
    const int32_t* steps;
    int32_t* ids;
    int64_t rows;
    int64_t idx_dim;
    int64_t idx_heads;
    int64_t idx_block;
    int64_t max_blocks;
    int64_t cap;
};

constexpr int kIndexKeys = 4, kIndexHeads = 4, kIndexSteps = 4;   ///< keys of a warp, heads and elements of a lane read at once
constexpr int64_t kScoreTile = 8 * kIndexKeys;                    ///< pooled keys one block scores
constexpr int kScoreRows = 8;                                     ///< rows of a chunk it scores them for
constexpr int kIndexDots = kIndexKeys * kIndexHeads;
static_assert(kIndexDots == 16, "warp_sums fills a warp's five lane bits with sixteen sums");

/// a where the lane's bit is set, else b: the bits of one of them.
__device__ __forceinline__ float lane_pick(uint32_t set, float a, float b) {
    return __uint_as_float((__float_as_uint(a) & set) | (__float_as_uint(b) & ~set));
}

/// A step of warp_sums: the sums of 2 N registers, each in both lanes of a pair that `2 * off` apart, move into N.
template <int N>
__device__ __forceinline__ void warp_sums_step(const float (&v)[2 * N], float (&out)[N], int lane, int off) {
    const uint32_t upper = (lane & 2 * off) ? ~0u : 0u;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        out[i] = lane_pick(upper, v[2 * i + 1], v[2 * i]);
        out[i] += __shfl_xor_sync(0xFFFFFFFFu, out[i], off);
    }
}

/// The warp's sums of 16 values a lane, each the sum that xor shuffles over 16, 8, 4, 2, 1 lanes give it alone, bit for
/// bit: after a step a sum stands in both lanes of a pair, so from then on two share a register.  Sum i ends in sum_lane(i).
__device__ __forceinline__ float warp_sums(float (&v)[kIndexDots], int lane) {
    float v8[8], v4[4], v2[2], v1[1];
#pragma unroll
    for (int i = 0; i < kIndexDots; ++i) v[i] += __shfl_xor_sync(0xFFFFFFFFu, v[i], 16);
    warp_sums_step<8>(v, v8, lane, 8);
    warp_sums_step<4>(v8, v4, lane, 4);
    warp_sums_step<2>(v4, v2, lane, 2);
    warp_sums_step<1>(v2, v1, lane, 1);
    return v1[0];
}

__device__ __forceinline__ int sum_lane(int i) { return (i >> 3 & 1) << 1 | (i >> 2 & 1) << 2 | (i >> 1 & 1) << 3 | (i & 1) << 4; }

/// The score of a pooled key: the sum over the heads of its positive products.  A warp has every eighth key of the tile
/// and holds its keys while the block's rows pass: the rows of a chunk read a long context's keys once for kScoreRows.
template <int R>
__global__ void qsa_select_scores_kernel(QsaSelectKernelArgs a, float* scores) {
    const int row0 = static_cast<int>(blockIdx.y) * R, rows = static_cast<int>(a.rows);
    const int64_t first = blockIdx.x * kScoreTile + (threadIdx.x >> 5);
    int deepest = -1;   // the unfinished block of the row with the most cells
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int32_t* st = a.steps + (r == 0 ? row0 : min(row0 + r, rows - 1)) * kQsaStepCount;   // the first row exists
        if ((st[kQsaStepNBid] >= 0) & (st[kQsaStepNKv] > 0)) deepest = max(deepest, st[kQsaStepNBid]);
    }
    if (first > min(static_cast<int64_t>(deepest), a.max_blocks - 1)) return;   // most blocks of a short context end here
    const int64_t last = min(static_cast<int64_t>(deepest), a.max_blocks) - 1;   // the last pooled key a row reads
    const int lane = threadIdx.x & 31, D = static_cast<int>(a.idx_dim), H = static_cast<int>(a.idx_heads);
    const int mine = lane & (kIndexKeys - 1);   // the key whose score the lane collects
    int from_lane[kIndexHeads];
#pragma unroll
    for (int h = 0; h < kIndexHeads; ++h) from_lane[h] = sum_lane(mine * kIndexHeads + h);
    // Elements past the head's width are zeros in keys and queries: such a product changes at most the sign of a zero sum,
    // and only sums above zero count.
    float key[kIndexKeys][kIndexSteps], dead[kIndexSteps];
#pragma unroll
    for (int u = 0; u < kIndexSteps; ++u) dead[u] = lane + 32 * u < D ? a.dead[lane + 32 * u] : 0.0f;
#pragma unroll
    for (int k = 0; k < kIndexKeys; ++k) {
        const bool tail = R == 1 && first + 8 * k == deepest;   // a row alone has its dead key from the start
        const float* from = tail ? a.dead : a.pooled + max(min(first + 8 * k, last), int64_t{0}) * a.pooled_stride;
#pragma unroll
        for (int u = 0; u < kIndexSteps; ++u) key[k][u] = (tail || last >= 0) && lane + 32 * u < D ? from[lane + 32 * u] : 0.0f;
    }
    for (int64_t row = row0; row < row0 + R && row < a.rows; ++row) {
        const int32_t* st = a.steps + row * kQsaStepCount;
        const int64_t n_kv = st[kQsaStepNKv];
        const int64_t n_bid = st[kQsaStepNBid];
        if (n_bid < 0 || n_kv <= 0) continue;
        const int64_t bmax = n_bid < a.max_blocks ? n_bid : a.max_blocks - 1;
        if (first > bmax) continue;
        // the row's unfinished block has the dead key: it takes that key's place while the row passes
        const int64_t tail = n_bid - first;
        const bool swap = R > 1 && tail >= 0 && tail < 8 * kIndexKeys && tail % 8 == 0;
        const auto dead_in = [&] {
#pragma unroll
            for (int k = 0; k < kIndexKeys; ++k)
#pragma unroll
                for (int u = 0; u < kIndexSteps; ++u) {
                    const float was = key[k][u];
                    if (tail == 8 * k) key[k][u] = dead[u], dead[u] = was;
                }
        };
        if (swap) dead_in();
        float score = 0.0f;
        for (int h0 = 0; h0 < H; h0 += kIndexHeads) {
            float dot[kIndexDots];
#pragma unroll
            for (int h = 0; h < kIndexHeads; ++h) {
                const float* from = a.q_idx + (row * H + min(h0 + h, H - 1)) * D;
                float q[kIndexSteps];
#pragma unroll
                for (int u = 0; u < kIndexSteps; ++u) q[u] = lane + 32 * u < D ? from[lane + 32 * u] : 0.0f;
#pragma unroll
                for (int k = 0; k < kIndexKeys; ++k) {
                    float d = 0.0f;
#pragma unroll
                    for (int u = 0; u < kIndexSteps; ++u) d = fmaf(key[k][u], q[u], d);
                    dot[k * kIndexHeads + h] = d;
                }
            }
            const float sums = warp_sums(dot, lane);
#pragma unroll
            for (int h = 0; h < kIndexHeads; ++h) {
                const float sum = __shfl_sync(0xFFFFFFFFu, sums, from_lane[h]);
                if (h0 + h < H && sum > 0.0f) score += sum;
            }
        }
        const int64_t b = first + 8 * mine;
        if (lane < kIndexKeys && b <= bmax) scores[row * a.max_blocks + b] = b == n_bid && n_kv % a.idx_block != 0 ? score + 1e9f : score;
        if (swap) dead_in();
    }
}

// ---- a chunk's scores on the FP16 tensor cores --------------------------------------------------------------------

constexpr int kCoreDim = 128, kCoreHeads = 4;        ///< the index head it is written for
constexpr int kCoreQueries = 32, kCoreKeys = 32;     ///< rows of a block, pooled keys of a stage
constexpr int kCoreWalk = 8;                         ///< stages a block walks when every pooled key is read
constexpr int kCoreLd = kCoreDim + 8;                ///< a key's halves: eight neighbouring keys reach different banks

/// The blocks a row scores from pooled keys: the finished ones.
__device__ __forceinline__ int finished_blocks(const QsaSelectKernelArgs& a, int64_t row) {
    if (row >= a.rows) return 0;
    const int32_t* st = a.steps + row * kQsaStepCount;
    if (st[kQsaStepNBid] < 0 || st[kQsaStepNKv] <= 0) return 0;
    return static_cast<int>(min(static_cast<int64_t>(st[kQsaStepNBid]), a.max_blocks));
}

/// The scores of a chunk's rows against the finished blocks, with the query and the pooled key each rounded once to FP16
/// and their products summed in FP32 by the tensor cores, sixteen values at a time as two steps of eight, which RTX 20
/// and RTX 30 both have: a head's sum has the same bits on either.  Then, as the exact kernel, the sum over the heads of
/// the positive ones, here (0 + 1) + (2 + 3).  A warp has four rows' four heads as the products' sixteen rows; block
/// (x, y) has rows 32 y on and every gridDim.x-th stage of 32 keys from stage x on.
__global__ void __launch_bounds__(256) qsa_select_cores_kernel(QsaSelectKernelArgs a, float* scores) {
    __shared__ __align__(16) uint16_t stage[2][kCoreKeys][kCoreLd];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, gid = lane >> 2, tid = lane & 3;
    const int64_t row0 = static_cast<int64_t>(blockIdx.y) * kCoreQueries;
    int deepest = finished_blocks(a, row0 + lane);   // of the block's rows
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) deepest = max(deepest, __shfl_xor_sync(0xFFFFFFFFu, deepest, off));
    const int64_t first = static_cast<int64_t>(blockIdx.x) * kCoreKeys, stride = static_cast<int64_t>(gridDim.x) * kCoreKeys;
    if (first >= deepest) return;
    uint32_t q[kCoreDim / 16][4];
    int64_t row[2];
    int blocks[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = gid + 8 * half;   // the products' row: (row of the warp, head)
        row[half] = row0 + warp * 4 + (r >> 2);
        blocks[half] = finished_blocks(a, row[half]);
        const float* from = a.q_idx + (min(row[half], a.rows - 1) * kCoreHeads + (r & 3)) * kCoreDim + 2 * tid;
#pragma unroll
        for (int j = 0; j < kCoreDim / 8; ++j) {
            const float2 v = *reinterpret_cast<const float2*>(from + 8 * j);
            q[j / 2][2 * (j & 1) + half] = cuda::cores::halves_within(v.x, v.y);
        }
    }
    constexpr int kReads = kCoreKeys * kCoreDim / 4 / 256;   // four values each
    float4 next[kReads];
    const auto fetch = [&](int64_t b0) {
#pragma unroll
        for (int i = 0; i < kReads; ++i) {
            const int e = i * 256 + t, key = e / (kCoreDim / 4), at = e % (kCoreDim / 4) * 4;
            next[i] = b0 + key < deepest ? *reinterpret_cast<const float4*>(a.pooled + (b0 + key) * a.pooled_stride + at) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    const auto put = [&](int to) {
#pragma unroll
        for (int i = 0; i < kReads; ++i) {
            const int e = i * 256 + t, key = e / (kCoreDim / 4), at = e % (kCoreDim / 4) * 4;
            *reinterpret_cast<uint2*>(stage[to][key] + at) = make_uint2(cuda::cores::halves_within(next[i].x, next[i].y), cuda::cores::halves_within(next[i].z, next[i].w));
        }
    };
    fetch(first);
    put(0);
    __syncthreads();
    int at_stage = 0;
    for (int64_t b0 = first; b0 < deepest; b0 += stride, at_stage ^= 1) {
        const bool more = b0 + stride < deepest;
        if (more) fetch(b0 + stride);
        float sum[kCoreKeys / 8][4];
#pragma unroll
        for (int n = 0; n < kCoreKeys / 8; ++n) sum[n][0] = sum[n][1] = sum[n][2] = sum[n][3] = 0.0f;
#pragma unroll
        for (int j = 0; j < kCoreDim / 16; ++j)
#pragma unroll
            for (int n = 0; n < kCoreKeys / 8; ++n) {
                const uint16_t* k = stage[at_stage][n * 8 + gid] + 16 * j + 2 * tid;
                cuda::cores::product(sum[n], q[j], *reinterpret_cast<const uint32_t*>(k), *reinterpret_cast<const uint32_t*>(k + 8));
            }
#pragma unroll
        for (int n = 0; n < kCoreKeys / 8; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float v = fmaxf(sum[n][i], 0.0f);
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);    // the head beside it
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);    // the other pair
                const int64_t b = b0 + n * 8 + 2 * tid + (i & 1);
                if ((gid & 3) == 0 && b < blocks[i >> 1]) scores[row[i >> 1] * a.max_blocks + b] = v;
            }
        if (more) put(at_stage ^ 1);
        __syncthreads();
    }
}

/// A lane's elements of a row's query heads, for warp_score.
__device__ __forceinline__ void lane_query(const QsaSelectKernelArgs& a, int64_t row, int lane, float (&q)[kCoreHeads][kCoreDim / 32]) {
#pragma unroll
    for (int h = 0; h < kCoreHeads; ++h)
#pragma unroll
        for (int u = 0; u < kCoreDim / 32; ++u) q[h][u] = a.q_idx[(row * kCoreHeads + h) * kCoreDim + lane + 32 * u];
}

/// The score of one key with the bits of qsa_select_scores_kernel, by a warp, in every lane.
__device__ __forceinline__ float warp_score(const float* key, const float (&q)[kCoreHeads][kCoreDim / 32], int lane) {
    float k[kCoreDim / 32], score = 0.0f;
#pragma unroll
    for (int u = 0; u < kCoreDim / 32; ++u) k[u] = key[lane + 32 * u];
#pragma unroll
    for (int h = 0; h < kCoreHeads; ++h) {
        float d = 0.0f;
#pragma unroll
        for (int u = 0; u < kCoreDim / 32; ++u) d = fmaf(k[u], q[h][u], d);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, off);
        if (d > 0.0f) score += d;
    }
    return score;
}

/// The unfinished block's score for the rows of qsa_select_cores_kernel, from the dead key and with the exact kernel's
/// bits: a warp a row.
__global__ void qsa_select_tail_kernel(QsaSelectKernelArgs a, float* scores) {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (row >= a.rows) return;
    const int32_t* st = a.steps + row * kQsaStepCount;
    const int64_t n_kv = st[kQsaStepNKv], n_bid = st[kQsaStepNBid];
    if (n_bid < 0 || n_kv <= 0 || n_bid >= a.max_blocks) return;
    const int lane = threadIdx.x & 31;
    float q[kCoreHeads][kCoreDim / 32];
    lane_query(a, row, lane, q);
    const float score = warp_score(a.dead, q, lane);
    if (lane == 0) scores[row * a.max_blocks + n_bid] = n_kv % a.idx_block != 0 ? score + 1e9f : score;
}

constexpr int kBandThreads = 256;
constexpr int kBandLook = 8;   ///< scores a thread looks at before the block scores the listed ones
constexpr int64_t kBandFrom = 1;   ///< cells from which two passes have been seen to win

/// The exact scores of the blocks near a row's cut, over the scores of qsa_select_cores_kernel, after a choice from those.
///
/// How far a cheap score S1 is from the exact one S.  Rounding to FP16 moves a value x by at most 2^-11 |x| + 2^-25, and
/// no value here is past FP16's range (a query with such a value has an infinite bound).  For a head's query q and a key
/// k of length at most K, with q', k' the rounded ones: q.k - q'.k' = q.(k - k') + (q - q').k', within
/// 2^-11 |q| K (2 + 2^-11) + 2^-25 sqrt(128) (|q| + K) (1 + 2^-11).  The cores' sixteen steps are taken to be within 16 ulps
/// each of the absolute sum of their nine addends (Basalt's allowance), 2^-15 |q'| |k'| in all, and the exact sum's fused
/// products and five additions are within 2^-20 |q| K.  Taking a head's positive part moves no two numbers apart, and each
/// sum over the heads is within 2^-22 of the sum of |q| K.  So, with A the sum of the heads' |q|,
///     |S - S1| <= E = ((2^-10 + 2^-14) K A + 2^-25 sqrt(128) (A + 4 K)) (1 + 2^-10),
/// the last factor for the rounding of A and E themselves.
///
/// The cut.  A choice takes the blocks whose key is above T and then those at T in block order, T the largest key at or
/// above which the cells reach the width.  Let T1 be the lowest cheap score among the blocks the first choice took.  Those
/// blocks hold the width and have S >= T1 - E, so T >= T1 - E; the blocks with S > T1 + E have S1 > T1 and do not hold
/// the width, so T <= T1 + E.  A block with S1 > T1 + 2 E is above T and one with S1 < T1 - 2 E below it, by its cheap
/// score as by its exact one; every other block, so every block at T, gets its exact score here.  The choice from the
/// mixed scores is then the choice from the exact ones.  The unfinished block's score is exact from the start.
__global__ void __launch_bounds__(kBandThreads) qsa_select_band_kernel(QsaSelectKernelArgs a, float* scores, float key_norm) {
    __shared__ uint32_t list[kBandThreads * kBandLook], s_listed;
    __shared__ float s_square[kCoreHeads], s_most[kCoreHeads], s_least[kBandThreads / 32];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int32_t* st = a.steps + row * kQsaStepCount;
    const int n_kv = st[kQsaStepNKv], n_bid = st[kQsaStepNBid], width = st[kQsaStepWidth];
    if (n_bid < 0 || n_kv <= 0 || width <= 0 || width > a.cap || n_kv <= width) return;   // no score decides such a row
    const int blocks = static_cast<int>(min(static_cast<int64_t>(n_bid), a.max_blocks)), size = static_cast<int>(a.idx_block);
    float* sc = scores + row * a.max_blocks;
    const int32_t* took = a.ids + row * a.cap;
    float q[kCoreHeads][kCoreDim / 32];
    lane_query(a, row, lane, q);

    // The lengths of the query heads and their largest value, a warp a head; the lowest score taken.
    float least = INFINITY;
    for (int j = tid; j < width; j += kBandThreads) least = fminf(least, sc[took[j] / size]);
    float square = 0.0f, most = 0.0f;
#pragma unroll
    for (int u = 0; u < kCoreDim / 32; ++u) {
        const float v = q[warp % kCoreHeads][u];
        square = fmaf(v, v, square);
        most = fmaxf(most, fabsf(v));   // a NaN shows in the square
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        least = fminf(least, __shfl_xor_sync(0xFFFFFFFFu, least, off));
        square += __shfl_xor_sync(0xFFFFFFFFu, square, off);
        most = fmaxf(most, __shfl_xor_sync(0xFFFFFFFFu, most, off));
    }
    if (lane == 0) {
        s_least[warp] = least;
        if (warp < kCoreHeads) s_square[warp] = square, s_most[warp] = most;
    }
    if (tid == 0) s_listed = 0u;
    __syncthreads();
    double length = 0.0, cut = INFINITY;
    bool held = true;   // FP16 holds every value of the query
#pragma unroll
    for (int h = 0; h < kCoreHeads; ++h) length += sqrt(static_cast<double>(s_square[h])), held = held && s_most[h] <= cuda::cores::kMost;
#pragma unroll
    for (int w = 0; w < kBandThreads / 32; ++w) cut = fmin(cut, static_cast<double>(s_least[w]));
    const double K = static_cast<double>(key_norm);
    const double bound = held ? ((0x1p-10 + 0x1p-14) * K * length + 0x1p-25 * 11.32 * (length + 4.0 * K)) * (1.0 + 0x1p-10) : INFINITY;
    const double below = cut - 2.0 * bound, above = cut + 2.0 * bound;

    for (int base = 0; base < blocks; base += kBandThreads * kBandLook) {
#pragma unroll
        for (int k = 0; k < kBandLook; ++k) {
            const int b = base + k * kBandThreads + tid;
            if (b >= blocks) continue;
            const double s = static_cast<double>(sc[b]);
            if (!(s < below || s > above)) list[atomicAdd(&s_listed, 1u)] = static_cast<uint32_t>(b);   // a NaN on either side lists it
        }
        __syncthreads();
        const int listed = static_cast<int>(s_listed);
        for (int i = warp; i < listed; i += kBandThreads / 32) {
            const uint32_t b = list[i];
            const float score = warp_score(a.pooled + static_cast<int64_t>(b) * a.pooled_stride, q, lane);
            if (lane == 0) sc[b] = score;
        }
        __syncthreads();
        if (tid == 0) s_listed = 0u;
        __syncthreads();
    }
}

constexpr int kTopkThreads = 256;
constexpr int kDeepThreads = 512;        ///< one multiprocessor does the choice: a pass is as short as its threads are many
constexpr int kGroupWords = 1025;        ///< a bit a group of a row: a context of 1,048,576 cells
constexpr int kLiveGroups = 1280;        ///< groups whose blocks the choice reads
constexpr int kLiveWords = kLiveGroups * kQsaSelectGroup / 32;
constexpr int kTopkHeld = 1024;          ///< blocks near the cut, and blocks that get cells, that a row keeps in shared memory
static_assert(kLiveWords <= kDeepThreads, "a thread counts a mask word");

/// The sum of v over the threads before this one; every thread of the block calls it. `warps`: shared, one a warp.
template <int Warps>
__device__ __forceinline__ uint32_t sum_before(uint32_t v, uint32_t* warps) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    uint32_t sum = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t below = __shfl_up_sync(0xFFFFFFFFu, sum, off);
        if (lane >= off) sum += below;
    }
    if (lane == 31) warps[warp] = sum;
    __syncthreads();
    sum -= v;
#pragma unroll
    for (int w = 0; w < Warps; ++w) sum += w < warp ? warps[w] : 0u;
    __syncthreads();
    return sum;
}

/// The width best blocks' cells of a row, in block order.  It reads every score seven times, which few cells do sooner
/// than the steps of the deep launch.
__global__ void qsa_select_topk_kernel(QsaSelectKernelArgs a, const float* scores) {
    __shared__ uint32_t hist[kTopkThreads];
    __shared__ uint32_t warps[2][kTopkThreads / 32], s_low, s_span, s_above;
    const int64_t row = blockIdx.x;
    if (row >= a.rows) return;
    const int tid = threadIdx.x;
    const int32_t* st = a.steps + row * kQsaStepCount;
    const int n_kv = st[kQsaStepNKv], n_bid = st[kQsaStepNBid], width = st[kQsaStepWidth];
    if (n_bid < 0 || n_kv <= 0 || width <= 0 || width > a.cap) return;
    int32_t* out = a.ids + row * a.cap;
    if (n_kv <= width) {
        for (int j = tid; j < n_kv; j += kTopkThreads) out[j] = j;
        return;
    }
    const float* sc = scores + row * a.max_blocks;
    const int size = static_cast<int>(a.idx_block), blocks = min(n_bid + 1, static_cast<int>(min(a.max_blocks, static_cast<int64_t>(INT32_MAX))));
    const auto cells = [&](int b) { return static_cast<uint32_t>(b < n_bid ? size : n_kv - n_bid * size); };
    // The keys' range: bins over it spread the keys, where the digits of a float would send most of them to one bin.
    uint32_t low = UINT32_MAX, high = 0u;
    for (int b = tid; b < blocks; b += kTopkThreads) {
        const uint32_t key = order_key(sc[b]);
        low = min(low, key), high = max(high, key);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        low = min(low, __shfl_xor_sync(0xFFFFFFFFu, low, off));
        high = max(high, __shfl_xor_sync(0xFFFFFFFFu, high, off));
    }
    if (tid == 0) s_low = UINT32_MAX, s_span = 0u, s_above = 0u;
    __syncthreads();
    if ((tid & 31) == 0) atomicMin(&s_low, low), atomicMax(&s_span, high);
    __syncthreads();
    if (tid == 0) s_span -= s_low;

    // The width-th largest key lies in [s_low, s_low + s_span], below s_above cells: each pass keeps one bin of the range.
    int shift;
    do {
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t from = s_low, span = s_span, before = s_above;
        shift = max(24 - __clz(span), 0);
        for (int b = tid; b < blocks; b += kTopkThreads) {
            const uint32_t at = order_key(sc[b]) - from;
            if (at <= span) atomicAdd(&hist[at >> shift], cells(b));
        }
        __syncthreads();
        const int bin = kTopkThreads - 1 - tid;   // the larger keys belong to the threads before
        const uint32_t n = hist[bin], want = static_cast<uint32_t>(width);
        const uint32_t above = before + sum_before<kTopkThreads / 32>(n, warps[0]);
        if (above < want && above + n >= want) {
            const uint32_t begin = static_cast<uint32_t>(bin) << shift;
            s_low = from + begin;
            s_span = min(span - begin, (1u << shift) - 1u);
            s_above = above;
        }
        if (bin == 0 && above + n < want) s_low = s_span = s_above = 0u;   // fewer cells than the width: every one
        __syncthreads();
    } while (shift > 0);

    // Every cell above the threshold is taken, and the first ones at it until the width is full, in block order: a warp owns a
    // run of blocks.  Only the last block may have fewer cells than the others, and none comes after it.
    const uint32_t threshold = s_low, quota = static_cast<uint32_t>(width) - s_above, lower = (1u << (tid & 31)) - 1u;
    const int warp = tid >> 5, steps = (blocks + kTopkThreads - 1) / kTopkThreads, first = warp * 32 * steps + (tid & 31);
    uint32_t above = 0, equal = 0;   // cells before the warp's step
    const auto walk = [&](bool emit) {
        for (int i = 0; i < steps; ++i) {
            const int b = first + 32 * i;
            const uint32_t key = b < blocks ? order_key(sc[b]) : 0u;
            const uint32_t over = __ballot_sync(0xFFFFFFFFu, b < blocks && key > threshold), at = __ballot_sync(0xFFFFFFFFu, b < blocks && key == threshold);
            if (emit && b < blocks && key >= threshold) {
                const uint32_t o = above + __popc(over & lower) * size, e = equal + __popc(at & lower) * size;
                for (uint32_t c = 0; c < cells(b); ++c) {
                    if (key > threshold) out[o + c + min(e, quota)] = b * size + static_cast<int>(c);
                    else if (e + c < quota) out[o + e + c] = b * size + static_cast<int>(c);
                }
            }
            above += __popc(over) * size, equal += __popc(at) * size;
        }
    };
    walk(false);
    if ((tid & 31) == 0) warps[0][warp] = above, warps[1][warp] = equal;
    __syncthreads();
    above = equal = 0;
#pragma unroll
    for (int w = 0; w < kTopkThreads / 32; ++w)
        if (w < warp) above += warps[0][w], equal += warps[1][w];
    walk(true);
}

/// The largest key of each group of blocks: the deep choice reads these first.
__global__ void qsa_select_maxima_kernel(QsaSelectKernelArgs a, const float* scores, uint32_t* maxima) {
    const int64_t row = blockIdx.y, group = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t* st = a.steps + row * kQsaStepCount;
    const int64_t n_kv = st[kQsaStepNKv], n_bid = st[kQsaStepNBid];
    if (n_bid < 0 || n_kv <= 0) return;
    const int64_t blocks = min(n_bid + 1, a.max_blocks), first = group * kQsaSelectGroup;
    if (first >= blocks) return;
    const float* sc = scores + row * a.max_blocks;
    uint32_t most = 0u;
#pragma unroll
    for (int k = 0; k < kQsaSelectGroup; ++k)
        if (first + k < blocks) most = max(most, order_key(sc[first + k]));
    maxima[row * ((a.max_blocks + kQsaSelectGroup - 1) / kQsaSelectGroup) + group] = most;
}

/// The same choice for many cells.  The threshold is not below the largest key of the need-th best group, when need blocks
/// hold the width: only groups at or above that bound are listed, and the scores of their blocks alone are read.  The cut
/// is settled in shared memory and the cells are written from a bit a listed block.
__global__ void qsa_select_deep_kernel(QsaSelectKernelArgs a, const float* scores, const uint32_t* maxima) {
    __shared__ uint32_t hist[kDeepThreads], up[kGroupWords], tie[kGroupWords], up_before[kGroupWords], tie_before[kGroupWords];
    __shared__ uint32_t live[kLiveGroups], over[kLiveWords], at[kLiveWords], over_before[kLiveWords], at_before[kLiveWords];
    __shared__ uint32_t held_key[kTopkHeld], held_slot[kTopkHeld];
    __shared__ uint32_t warps[kDeepThreads / 32], s_low, s_high, s_span, s_above, s_fits, s_held, s_live;
    const int64_t row = blockIdx.x;
    if (row >= a.rows) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int32_t* st = a.steps + row * kQsaStepCount;
    const int n_kv = st[kQsaStepNKv], n_bid = st[kQsaStepNBid], width = st[kQsaStepWidth];
    if (n_bid < 0 || n_kv <= 0 || width <= 0 || width > a.cap) return;
    int32_t* out = a.ids + row * a.cap;
    if (n_kv <= width) {
        for (int j = tid; j < n_kv; j += kDeepThreads) out[j] = j;
        return;
    }
    const float* sc = scores + row * a.max_blocks;
    const uint32_t* mx = maxima + row * ((a.max_blocks + kQsaSelectGroup - 1) / kQsaSelectGroup);
    const int size = static_cast<int>(a.idx_block), blocks = min(n_bid + 1, static_cast<int>(min(a.max_blocks, static_cast<int64_t>(INT32_MAX))));
    const int groups = (blocks + kQsaSelectGroup - 1) / kQsaSelectGroup, group_words = (groups + 31) / 32;
    const uint32_t need = static_cast<uint32_t>((width + size - 1) / size + 1);   // blocks that hold the width, a short one among them
    const uint32_t lower = (1u << lane) - 1u;
    const auto cells = [&](int b) { return static_cast<uint32_t>(b < n_bid ? size : n_kv - n_bid * size); };
    const auto block_of = [&](uint32_t slot) { return static_cast<int>(live[slot / kQsaSelectGroup] * kQsaSelectGroup + slot % kQsaSelectGroup); };

    // The range of the maxima: bins over it spread the keys, where the digits of a float would send most of them to one bin.
    uint32_t low = UINT32_MAX, high = 0u;
    for (int g = tid; g < groups; g += kDeepThreads) low = min(low, mx[g]), high = max(high, mx[g]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        low = min(low, __shfl_xor_sync(0xFFFFFFFFu, low, off));
        high = max(high, __shfl_xor_sync(0xFFFFFFFFu, high, off));
    }
    if (tid == 0) s_low = UINT32_MAX, s_high = 0u, s_above = 0u, s_held = 0u;
    __syncthreads();
    if (lane == 0) atomicMin(&s_low, low), atomicMax(&s_high, high);
    __syncthreads();
    if (tid == 0) s_span = s_high - s_low;

    // The wanted key lies in [s_low, s_low + s_span], below s_above units: a pass keeps one bin of the range.  It counts
    // the groups by their maxima, or the cells of the listed blocks, or of the blocks held in shared memory.
    enum { kMaxima, kListed, kHeld };
    const auto narrow = [&](int what) {
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t from = s_low, span = s_span, before = s_above;
        const int shift = max(23 - __clz(span), 0);
        const int n = what == kMaxima ? groups : what == kListed ? static_cast<int>(s_live) * kQsaSelectGroup : static_cast<int>(s_held);
        for (int i = tid; i < n; i += kDeepThreads) {
            uint32_t key = 0u, weight = 1u;
            if (what == kMaxima) {
                key = mx[i];
            } else {
                const int b = block_of(what == kListed ? i : held_slot[i]);
                if (b >= blocks) continue;
                key = what == kListed ? order_key(sc[b]) : held_key[i];
                weight = cells(b);
            }
            const uint32_t pos = key - from;
            if (pos <= span) atomicAdd(&hist[pos >> shift], weight);
        }
        __syncthreads();
        const int bin = kDeepThreads - 1 - tid;   // the larger keys belong to the threads before
        const uint32_t count = hist[bin], want = what == kMaxima ? need : static_cast<uint32_t>(width);
        const uint32_t above = before + sum_before<kDeepThreads / 32>(count, warps);
        if (above < want && above + count >= want) {
            const uint32_t begin = static_cast<uint32_t>(bin) << shift;
            s_low = from + begin;
            s_span = min(span - begin, (1u << shift) - 1u);
            s_above = above;
            // what the next step keeps: the groups from this bin up, or the bin's blocks (one more than its full ones at most)
            s_fits = what == kMaxima ? above + count <= static_cast<uint32_t>(kLiveGroups)
                                     : count / static_cast<uint32_t>(size) < static_cast<uint32_t>(kTopkHeld);
        }
        if (bin == 0 && above + count < want) s_low = s_span = s_above = 0u, s_fits = 1u;   // fewer than wanted: every one
        __syncthreads();
    };
    do narrow(kMaxima);
    while (s_span > 0u && !s_fits);

    // The groups above the bin, and the bin's own.  A bin of one key may hold any number of groups: the first `need` of
    // them in block order hold every cell that can be taken at that key.
    const uint32_t bound = s_low, bound_span = s_span, ties = bound_span > 0u ? UINT32_MAX : need;
    for (int w = warp; w < group_words; w += kDeepThreads / 32) {
        const int g = 32 * w + lane;
        const uint32_t key = g < groups ? mx[g] : 0u;
        const uint32_t above = __ballot_sync(0xFFFFFFFFu, g < groups && key > bound + bound_span);
        const uint32_t in = __ballot_sync(0xFFFFFFFFu, g < groups && key - bound <= bound_span);
        if (lane == 0) up[w] = above, tie[w] = in;
    }
    __syncthreads();
    {
        const int run = (group_words + kDeepThreads - 1) / kDeepThreads, begin = min(tid * run, group_words), end = min(begin + run, group_words);
        uint32_t n_up = 0, n_tie = 0;
        for (int w = begin; w < end; ++w) n_up += __popc(up[w]), n_tie += __popc(tie[w]);
        n_up = sum_before<kDeepThreads / 32>(n_up, warps), n_tie = sum_before<kDeepThreads / 32>(n_tie, warps);
        for (int w = begin; w < end; ++w) {
            up_before[w] = n_up, tie_before[w] = n_tie;
            n_up += __popc(up[w]), n_tie += __popc(tie[w]);
        }
        if (tid == kDeepThreads - 1) s_live = n_up + min(n_tie, ties);
    }
    __syncthreads();
    for (int w = warp; w < group_words; w += kDeepThreads / 32) {
        const uint32_t u = up_before[w] + __popc(up[w] & lower), t = tie_before[w] + __popc(tie[w] & lower);
        if (up[w] >> lane & 1u) live[u + min(t, ties)] = 32 * w + lane;
        else if ((tie[w] >> lane & 1u) && t < ties) live[u + t] = 32 * w + lane;
    }
    __syncthreads();

    // The same narrowing over the listed blocks' cells, from the bound up.  A slot is a block of a listed group.
    const int slots = static_cast<int>(s_live) * kQsaSelectGroup, slot_words = (slots + 31) / 32;
    if (tid == 0) s_span = s_high - s_low, s_above = 0u;
    for (int w = tid; w < slot_words; w += kDeepThreads) over[w] = at[w] = 0u;
    do narrow(kListed);
    while (s_span > 0u && !s_fits);

    // A bit a block above the bin; the bin's own blocks go to shared memory.  A bin of one key is the threshold.
    const uint32_t bin_low = s_low, bin_span = s_span;
    for (int i = tid; i < slots; i += kDeepThreads) {
        const int b = block_of(i);
        if (b >= blocks) continue;
        const uint32_t key = order_key(sc[b]), bit = 1u << (i & 31);
        if (key > bin_low + bin_span) {
            atomicOr(&over[i >> 5], bit);
        } else if (key - bin_low <= bin_span) {
            if (bin_span == 0u) {
                atomicOr(&at[i >> 5], bit);
            } else {
                const uint32_t to = atomicAdd(&s_held, 1u);
                held_key[to] = key, held_slot[to] = i;
            }
        }
    }
    __syncthreads();
    while (s_span > 0u) narrow(kHeld);
    const uint32_t threshold = s_low, quota = static_cast<uint32_t>(width) - s_above;
    for (int i = tid; i < static_cast<int>(s_held); i += kDeepThreads) {
        const uint32_t key = held_key[i], slot = held_slot[i];
        if (key >= threshold) atomicOr(key > threshold ? &over[slot >> 5] : &at[slot >> 5], 1u << (slot & 31));
    }
    __syncthreads();

    // Every cell above the threshold is taken, and the first ones at it until the width is full, in block order.  Only the
    // last block may have fewer cells than the others, and none comes after it.  A thread counts a mask word.
    const uint32_t served = (quota + size - 1) / size;   // blocks at the threshold that get cells
    {
        const uint32_t n_over = tid < slot_words ? __popc(over[tid]) : 0u, n_at = tid < slot_words ? __popc(at[tid]) : 0u;
        const uint32_t o = sum_before<kDeepThreads / 32>(n_over, warps), e = sum_before<kDeepThreads / 32>(n_at, warps);
        if (tid < slot_words) over_before[tid] = o, at_before[tid] = e;
        if (tid == kDeepThreads - 1) s_held = o + n_over + min(e + n_at, served);
    }
    __syncthreads();
    // The blocks that get cells, listed in block order: a thread writes one of them, since a warp waits for each write.
    uint32_t* const list = held_key;
    const auto before = [&](uint32_t slot, uint32_t& o, uint32_t& e) {
        const uint32_t w = slot >> 5, below = (1u << (slot & 31)) - 1u;
        o = over_before[w] + __popc(over[w] & below), e = at_before[w] + __popc(at[w] & below);
    };
    for (int i = tid; i < slots; i += kDeepThreads) {
        uint32_t o, e;
        before(i, o, e);
        if (over[i >> 5] >> (i & 31) & 1u) list[o + min(e, served)] = i;
        else if ((at[i >> 5] >> (i & 31) & 1u) && e < served) list[o + e] = i;
    }
    __syncthreads();
    for (uint32_t r = tid; r < s_held; r += kDeepThreads) {
        const uint32_t slot = list[r];
        const int b = block_of(slot);
        uint32_t o, e;
        before(slot, o, e);
        o *= size, e *= size;
        for (uint32_t c = 0; c < cells(b); ++c) {
            if (over[slot >> 5] >> (slot & 31) & 1u) out[o + c + min(e, quota)] = b * size + static_cast<int>(c);
            else if (e + c < quota) out[o + e + c] = b * size + static_cast<int>(c);
        }
    }
}

// ---- host launchers -------------------------------------------------------------------------------------------

bool shape_index_ok(const QsaShape& s, std::string& why) {
    if (s.idx_dim <= 0) { why = "idx_dim must be positive"; return false; }
    if (s.idx_block < 2) { why = "idx_block must be >= 2"; return false; }
    if (s.n_rot <= 0 || (s.n_rot & 1) != 0 || s.n_rot > s.idx_dim) {
        why = "n_rot must be positive, even and <= idx_dim";
        return false;
    }
    return true;
}

bool shape_select_ok(const QsaShape& s, std::string& why) {
    if (s.idx_dim <= 0 || s.idx_dim > 32 * kIndexSteps) { why = "idx_dim must be 1 to 128"; return false; }
    if (s.idx_n_head <= 0) { why = "idx_n_head must be positive"; return false; }
    if (s.idx_block < 2) { why = "idx_block must be >= 2"; return false; }
    if (s.idx_top_k <= 0) { why = "idx_top_k must be positive"; return false; }
    return true;
}

}  // namespace

namespace cuda {

Result qsa_index_append_op(backend::Device&, const QsaIndexPlan& plan, const QsaIndexArgs& args) {
    std::string why;
    if (!shape_index_ok(plan.shape, why)) return err("qsa_index_append: " + why);
    if (!valid_eps_positive(plan.eps)) return err("qsa_index_append: eps must be finite and > 0");
    if (args.buffers.max_cells <= 0) return err("qsa_index_append: max_cells must be positive");
    if (args.buffers.pooled_stride < plan.shape.idx_dim)
        return err("qsa_index_append: pooled_stride must be >= idx_dim");
    if (args.pos_base < 0) return err("qsa_index_append: pos_base must be >= 0");
    if (static_cast<int64_t>(args.pos_base) + args.buffers.max_cells > std::numeric_limits<int32_t>::max())
        return err("qsa_index_append: pos_base + max_cells overflows int32");
    if (args.rows < 0) return err("qsa_index_append: negative rows");
    if (args.rows == 0) return {};
    if (args.raw_k == nullptr || plan.idx_k_norm == nullptr || args.cos_tab == nullptr || args.sin_tab == nullptr)
        return err("qsa_index_append: null raw_k/idx_k_norm/cos_tab/sin_tab");
    if (args.buffers.tail == nullptr || args.buffers.dead == nullptr || args.buffers.pooled == nullptr ||
        args.buffers.block_pos == nullptr)
        return err("qsa_index_append: null tail/dead/pooled/block_pos");

    QsaIndexKernelArgs ka{args.raw_k,
                          args.pos_dev,
                          args.pos_base,
                          plan.idx_k_norm,
                          plan.eps,
                          args.buffers.tail,
                          args.buffers.dead,
                          args.buffers.pooled,
                          args.buffers.pooled_stride,
                          args.buffers.block_pos,
                          args.cos_tab,
                          args.sin_tab,
                          args.rows,
                          plan.shape.idx_dim,
                          plan.shape.idx_block,
                          plan.shape.n_rot,
                          args.buffers.max_cells};
    const cudaStream_t stream = static_cast<cudaStream_t>(args.stream.handle);
    const int64_t block = plan.shape.idx_block, c0 = args.first_cell;
    if (c0 >= 0 && block > 1 && args.rows > block && c0 + args.rows <= args.buffers.max_cells) {
        if (c0 == 0) {   // the first cell's own key, which the dead key keeps
            QsaIndexKernelArgs one = ka;
            one.rows = 1;
            qsa_index_append_kernel<<<1, 256, 0, stream>>>(one);
        }
        const int64_t pooled = (c0 + args.rows) / block - c0 / block;
        if (pooled > 0) qsa_index_pool_blocks_kernel<<<static_cast<unsigned>(pooled), 256, 0, stream>>>(ka, c0);
        qsa_index_tail_kernel<<<1, 256, 0, stream>>>(ka, c0, pooled);
    } else {
        qsa_index_append_kernel<<<1, 256, 0, stream>>>(ka);
    }
    return launch_check("qsa_index_append");
}

/// The cell count from which the deep launch has been seen to win: on sm_75 and sm_86 a row alone from 20,000 cells and
/// the rows of a chunk, which share the card, from 65,000; on sm_61 a row alone from 65,000 (a chunk was not timed there).
static int64_t deep_from(int rows) {
    int device = 0, major = 0;
    if (cudaGetDevice(&device) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess)
        return INT64_MAX;
    if (major >= 7) return rows == 1 ? 20000 : 65000;
    return rows == 1 ? 65000 : INT64_MAX;
}

Result qsa_select_op(backend::Device&, const QsaSelectPlan& plan, const QsaSelectArgs& args) {
    std::string why;
    if (!shape_select_ok(plan.shape, why)) return err("qsa_select: " + why);
    if (args.rows < 0) return err("qsa_select: negative rows");
    if (args.max_blocks <= 0) return err("qsa_select: max_blocks must be positive");
    if (args.cap <= 0) return err("qsa_select: cap must be positive");
    if (args.pooled_stride < plan.shape.idx_dim)
        return err("qsa_select: pooled_stride must be >= idx_dim");
    if (args.rows == 0) return {};
    if (args.q_idx == nullptr || args.pooled == nullptr || args.dead == nullptr || args.steps == nullptr ||
        args.ids == nullptr)
        return err("qsa_select: null q_idx/pooled/dead/steps/ids");
    float* scores = const_cast<float*>(args.scores);
    if (scores == nullptr) {
        const uint64_t need = qsa_select_scratch_bytes(args.rows, args.max_blocks);
        if (args.scratch.data == nullptr || args.scratch.bytes < need)
            return err("qsa_select: scores is null and scratch too small/absent (needs " + std::to_string(need) +
                       " bytes)");
        scores = static_cast<float*>(args.scratch.data);
    }
    if (args.rows > 65535) return err("qsa_select: rows exceed grid dimension");
    QsaSelectKernelArgs ka{args.q_idx,
                           args.pooled,
                           args.pooled_stride,
                           args.dead,
                           args.steps,
                           args.ids,
                           args.rows,
                           plan.shape.idx_dim,
                           plan.shape.idx_n_head,
                           plan.shape.idx_block,
                           args.max_blocks,
                           args.cap};
    cudaStream_t stream = static_cast<cudaStream_t>(args.stream.handle);
    const unsigned tiles = static_cast<unsigned>((args.max_blocks + kScoreTile - 1) / kScoreTile);
    // Both launches choose the same cells, so the host's count picks one and a wrong count costs time only: what the deep
    // one keeps (a bit a group, a list of the groups it reads, a list of the blocks that get cells) is sized by max_blocks
    // and cap.  Rows beyond that, and rows without room for the maxima, take the other one.
    const auto choose = [&] {
        const int64_t groups = (args.max_blocks + kQsaSelectGroup - 1) / kQsaSelectGroup, need = args.cap / plan.shape.idx_block + 2;
        const uint64_t scores_bytes = (static_cast<uint64_t>(args.rows) * static_cast<uint64_t>(args.max_blocks) * 4ull + 255ull) & ~255ull;
        const bool room = args.scratch.data != nullptr && args.scratch.bytes >= qsa_select_scratch_bytes(args.rows, args.max_blocks);
        if (room && groups <= 32 * kGroupWords && 2 * need <= kLiveGroups && need <= kTopkHeld && args.cells >= deep_from(args.rows)) {
            uint32_t* maxima = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(args.scratch.data) + scores_bytes);
            const dim3 across(static_cast<unsigned>((groups + 255) / 256), static_cast<unsigned>(args.rows));
            qsa_select_maxima_kernel<<<across, 256, 0, stream>>>(ka, scores, maxima);
            qsa_select_deep_kernel<<<static_cast<unsigned>(args.rows), kDeepThreads, 0, stream>>>(ka, scores, maxima);
        } else {
            qsa_select_topk_kernel<<<static_cast<unsigned>(args.rows), kTopkThreads, 0, stream>>>(ka, scores);
        }
    };
    const bool twice = plan.key_norm > 0.0f && plan.key_norm <= cuda::cores::kMost && args.rows > 1 && args.cells >= kBandFrom;
    if ((plan.cores || twice) && plan.shape.idx_dim == kCoreDim && plan.shape.idx_n_head == kCoreHeads && args.pooled_stride % 4 == 0 &&
        reinterpret_cast<uintptr_t>(args.pooled) % 16 == 0 && reinterpret_cast<uintptr_t>(args.q_idx) % 8 == 0 && core::device_tensor_cores()) {
        const dim3 grid(static_cast<unsigned>((args.max_blocks + kCoreKeys * kCoreWalk - 1) / (kCoreKeys * kCoreWalk)), static_cast<unsigned>((args.rows + kCoreQueries - 1) / kCoreQueries));
        qsa_select_cores_kernel<<<grid, 256, 0, stream>>>(ka, scores);
        qsa_select_tail_kernel<<<static_cast<unsigned>((args.rows + 7) / 8), 256, 0, stream>>>(ka, scores);
        if (twice) {
            choose();
            qsa_select_band_kernel<<<static_cast<unsigned>(args.rows), kBandThreads, 0, stream>>>(ka, scores, plan.key_norm);
        }
    } else if (args.rows == 1) qsa_select_scores_kernel<1><<<tiles, 256, 0, stream>>>(ka, scores);
    else qsa_select_scores_kernel<kScoreRows><<<dim3(tiles, static_cast<unsigned>((args.rows + kScoreRows - 1) / kScoreRows)), 256, 0, stream>>>(ka, scores);
    if (Result r = launch_check("qsa_select scores"); !r.ok()) return r;
    choose();
    return launch_check("qsa_select topk");
}

void load_qsa_select_kernels() {
    oldgpu::load_kernels(qsa_index_append_kernel, qsa_index_pool_blocks_kernel, qsa_index_tail_kernel, qsa_select_scores_kernel<1>, qsa_select_scores_kernel<kScoreRows>, qsa_select_cores_kernel, qsa_select_tail_kernel, qsa_select_band_kernel, qsa_select_topk_kernel,
                         qsa_select_maxima_kernel, qsa_select_deep_kernel);
}

}  // namespace cuda

}  // namespace basalt::models::qwen4exp::backend_ext
