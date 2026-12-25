// src/models/qwen4exp/backend_ext_qsa.cu - portable CUDA kernels for the Qwen4 old-GPU QSA extension ops
// (qsa_index_append, qsa_select, qsa_decode_attn, qsa_prompt_attn).  Plain sm_60+ compatible CUDA (no tensor-core
// intrinsics, no cp.async/TMA/clusters, no allocations or host synchronization); correctness-first scalar kernels.
// Exact semantics and layouts are documented in include/basalt/models/qwen4exp/backend_ext.hpp.
#include "basalt/models/qwen4exp/backend_ext.hpp"

#include "models/qwen4exp/backend_ext_internal.hpp"
#include "models/qwen4exp/backend_ext_math.cuh"
#include "models/qwen4exp/backend_ext_prompt.hpp"
#include "models/qwen4exp/backend_ext_prompt_qsa.hpp"
#include "oldgpu/load_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>

namespace basalt::models::qwen4exp::backend_ext {
namespace {

using backend::Result;
using math::abs_f32;
using math::clamp_half_finite;
using math::f32_to_fp16;
using math::finite_f32;
using math::fp16_bits_to_f32;
using math::max_f32;
using math::order_key;
using math::q8_group_code;
using math::q8_group_quant;
using math::rope_neox_pair;
using math::rsqrt_f32;

Result err(const std::string& msg) { return backend::error("qwen4exp extension: " + msg); }
Result refused(const std::string& msg) { return backend::refused("qwen4exp extension: " + msg); }

Result launch_check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return {};
    return err(std::string(what) + ": " + cudaGetErrorString(e));
}

bool valid_eps_nonneg(float eps) { return finite_f32(eps) && eps >= 0.0f; }
bool valid_eps_positive(float eps) { return finite_f32(eps) && eps > 0.0f; }

bool grid_blocks(int64_t total, unsigned& blocks, Result& failure, const char* what) {
    if (total < 0) {
        failure = err(std::string(what) + ": negative launch work size");
        return false;
    }
    const int64_t n = (total + 255) / 256;
    if (n > std::numeric_limits<int32_t>::max()) {
        failure = err(std::string(what) + ": launch would exceed CUDA grid dimension");
        return false;
    }
    blocks = static_cast<unsigned>(n);
    return true;
}

__device__ __forceinline__ float block_sum_256_qsa(float v, float* red) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) total += red[w];
        red[0] = total;
    }
    __syncthreads();
    const float total = red[0];
    __syncthreads();
    return total;
}

// ---- norm_rope --------------------------------------------------------------------------------------------------

constexpr int kNormThreads = 256;

struct NormRopeKernelArgs {
    NormRopeArgs a;
    int end[3];   ///< one past each set's last block
};

/// A block a vector, a thread an element.
__global__ void norm_rope_kernel(NormRopeKernelArgs k) {
    __shared__ float red[8], turned[kNormThreads];
    int i = 0;
    while (static_cast<int>(blockIdx.x) >= k.end[i]) ++i;
    const NormRopeSet& s = k.a.sets[i];
    const int64_t v = static_cast<int64_t>(blockIdx.x) - (i > 0 ? k.end[i - 1] : 0);
    const int tid = threadIdx.x, half = k.a.n_rot / 2;
    const float x = tid < s.cols ? s.x[v * s.stride + tid] : 0.0f, gamma = tid < s.cols ? s.gamma[tid] : 0.0f;
    const float square = __fmul_rn(x, x);   // rounded, as rms_norm has it: the compiler would fuse it with the sum
    const float inv = rsqrt_f32(block_sum_256_qsa(square, red) / static_cast<float>(s.cols) + k.a.eps);
    const float y = (inv * x) * gamma;
    turned[tid] = y;
    __syncthreads();
    float* out = s.out + v * s.cols;
    if (tid >= k.a.n_rot) {
        if (tid < s.cols) out[tid] = y;
    } else if (tid < half) {
        const int64_t at = static_cast<int64_t>(s.pos[v]) * half + tid;
        const float c = k.a.cos_tab[at], d = k.a.sin_tab[at], b = turned[tid + half];
        out[tid] = fmaf(y, c, -__fmul_rn(b, d));          // the products rope fuses, named: left to the compiler
        out[tid + half] = fmaf(b, c, __fmul_rn(y, d));    // the second one came out the other way round here
    }
}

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

// ---- KV append helpers -----------------------------------------------------------------------------------------

struct QsaAppendF16Args {
    const float* new_k;
    const float* new_v;
    const int32_t* page_table;
    const int32_t* steps;
    uint16_t* k_pool;
    uint16_t* v_pool;
    int64_t rows;
    int64_t n_head_kv;
    int64_t head_dim;
    int64_t page_size;
};

__global__ void qsa_append_f16_kernel(QsaAppendF16Args a) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = a.rows * a.n_head_kv * a.head_dim;
    if (i >= total) return;
    const int64_t d = i % a.head_dim;
    const int64_t t = i / a.head_dim;
    const int64_t h = t % a.n_head_kv;
    const int64_t r = t / a.n_head_kv;
    const int32_t* st = a.steps + r * kQsaStepCount;
    if (st[kQsaStepWidth] <= 0) return;
    const int64_t pos = st[kQsaStepPos];
    if (pos < 0) return;
    const int64_t page = a.page_table[pos / a.page_size];
    if (page < 0) return;
    const int64_t row = (page * a.n_head_kv + h) * a.page_size + (pos % a.page_size);
    const int64_t src = (r * a.n_head_kv + h) * a.head_dim + d;
    a.k_pool[row * a.head_dim + d] = f32_to_fp16(clamp_half_finite(a.new_k[src]));
    a.v_pool[row * a.head_dim + d] = f32_to_fp16(clamp_half_finite(a.new_v[src]));
}

struct QsaAppendInt8Args {
    const float* new_k;
    const float* new_v;
    const int32_t* page_table;
    const int32_t* steps;
    int8_t* k_q;
    int8_t* v_q;
    uint16_t* k_scale;
    uint16_t* v_scale;
    int64_t rows;
    int64_t n_head_kv;
    int64_t head_dim;
    int64_t page_size;
};

__global__ void qsa_append_int8_kernel(QsaAppendInt8Args a) {
    const int64_t t = threadIdx.x;  // 0..63
    const int64_t groups = a.head_dim / 64;
    int64_t idx = blockIdx.x;
    const int side = static_cast<int>(idx & 1);
    idx >>= 1;
    const int64_t g = idx % groups;
    idx /= groups;
    const int64_t h = idx % a.n_head_kv;
    const int64_t r = idx / a.n_head_kv;
    if (r >= a.rows) return;
    const int32_t* st = a.steps + r * kQsaStepCount;
    if (st[kQsaStepWidth] <= 0) return;
    const int64_t pos = st[kQsaStepPos];
    if (pos < 0) return;
    const int64_t page = a.page_table[pos / a.page_size];
    if (page < 0) return;
    const int64_t row = (page * a.n_head_kv + h) * a.page_size + (pos % a.page_size);
    const float* src = (side ? a.new_v : a.new_k) + (r * a.n_head_kv + h) * a.head_dim + g * 64;
    const float x = clamp_half_finite(src[t]);

    __shared__ float s_max[2];
    float m = abs_f32(x);
    for (int off = 16; off > 0; off >>= 1) m = max_f32(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
    if ((t & 31) == 0) s_max[t >> 5] = m;
    __syncthreads();
    const float amax = max_f32(s_max[0], s_max[1]);
    const auto qg = q8_group_quant(amax);
    const int8_t code = q8_group_code(x, qg);
    (side ? a.v_q : a.k_q)[row * a.head_dim + g * 64 + t] = code;
    if (t == 0) (side ? a.v_scale : a.k_scale)[row * groups + g] = qg.sbits;
}

// ---- attention ------------------------------------------------------------------------------------------------

struct QsaAttnKernelArgs {
    const float* q;
    const float* q_full;
    const float* new_k;
    const float* new_v;
    const int32_t* ids;
    const int32_t* steps;
    const uint16_t* k_pool;
    const uint16_t* v_pool;
    const int8_t* k_q;
    const int8_t* v_q;
    const uint16_t* k_scale;
    const uint16_t* v_scale;
    const int32_t* page_table;
    float* attn;
    float* attn_gated;
    float* tiles;  // [rows * n_head][n_tiles][record]: the cells' scores, then head_dim weighted values, maximum, weight sum
    int64_t record;
    int64_t n_tiles;
    int64_t rows;
    int64_t n_head;
    int64_t n_head_kv;
    int64_t group;
    int64_t head_dim;
    int64_t page_size;
    int64_t cap;
};

/// Heads one block reads the pool for, elements of a row a thread holds, cells a thread reads at once.
constexpr int kAttnHeads = 4, kAttnDims = 8, kAttnAhead = 8;
constexpr int kScoreCells = 8 * kAttnAhead;   ///< cells of a score block
constexpr int kFewCells = 8 * kAttnAhead;     ///< up to here a head is one launch and its join

/// The physical row of selected cell j of token `row` for KV head `kv`, or -1.
__device__ __forceinline__ int32_t pool_row(const QsaAttnKernelArgs& a, int row, int kv, int j) {
    const int32_t cell = a.ids[static_cast<int64_t>(row) * static_cast<int>(a.cap) + j], size = static_cast<int32_t>(a.page_size);
    if (cell < 0) return -1;
    const int32_t at = cell / size, page = a.page_table[at];
    return page < 0 ? -1 : (page * static_cast<int32_t>(a.n_head_kv) + kv) * size + cell - at * size;
}

/// The head set of a block and the tile records of its heads.
struct AttnHeads {
    int row, kv, first, count, width;
    __device__ __forceinline__ explicit AttnHeads(const QsaAttnKernelArgs& a) {
        const int group = static_cast<int>(a.group), n_kv = static_cast<int>(a.n_head_kv), sets = (group + kAttnHeads - 1) / kAttnHeads;
        const int rest = static_cast<int>(blockIdx.y) / sets, set = static_cast<int>(blockIdx.y) - rest * sets;
        row = rest / n_kv, kv = rest - row * n_kv;
        first = kv * group + set * kAttnHeads;
        count = min(kAttnHeads, (kv + 1) * group - first);
        width = min(a.steps[row * kQsaStepCount + kQsaStepWidth], static_cast<int32_t>(a.cap));
    }
    __device__ __forceinline__ float* record(const QsaAttnKernelArgs& a, int h, int tile) const {
        return a.tiles + (static_cast<int64_t>(row * static_cast<int>(a.n_head) + first + h) * static_cast<int>(a.n_tiles) + tile) * static_cast<int>(a.record);
    }
};

/// N elements of a pool row as stored, read whole. `at` gives them as FP32, a non-finite INT8 scale as 0.
template <bool Int8, int N>
struct PoolValues;
template <int N>
struct PoolValues<false, N> {
    uint32_t w[N / 2] = {};
    __device__ __forceinline__ void read(const uint16_t* f16, const int8_t*, const uint16_t*, int64_t at) {
        using Words = std::conditional_t<N == 8, uint4, uint2>;
        const Words v = *reinterpret_cast<const Words*>(f16 + at);
        w[0] = v.x, w[1] = v.y;
        if constexpr (N == 8) w[2] = v.z, w[3] = v.w;
    }
    __device__ __forceinline__ float at(int i) const {
        return __half2float(__ushort_as_half(static_cast<uint16_t>(w[i >> 1] >> (16 * (i & 1)))));
    }
};
template <int N>
struct PoolValues<true, N> {
    uint32_t w[N / 4] = {};
    float scale = 0.0f;
    __device__ __forceinline__ void read(const uint16_t*, const int8_t* q8, const uint16_t* scales, int64_t at) {
        const uint2 v = *reinterpret_cast<const uint2*>(q8 + at);
        const float sc = __half2float(__ushort_as_half(scales[at / 64]));
        w[0] = v.x, w[1] = v.y, scale = finite_f32(sc) ? sc : 0.0f;
    }
    __device__ __forceinline__ float at(int i) const { return static_cast<float>(static_cast<int8_t>(w[i >> 2] >> (8 * (i & 3)))) * scale; }
};

/// Every 32nd element of a pool's row, from the lane's own on: read as stored, then as FP32, a non-finite INT8 scale as 0.
template <bool Int8>
struct LaneValues {
    int32_t code[kAttnDims];
    uint32_t scale[Int8 ? kAttnDims / 2 : 1];   ///< one for 64 elements
    __device__ __forceinline__ void read(const uint16_t* f16, const int8_t* q8, const uint16_t* scales, int64_t prow, int D, int lane) {
#pragma unroll
        for (int u = 0; u < kAttnDims; ++u) {
            const int64_t i = prow * D + min(lane + 32 * u, D - 1);
            if constexpr (Int8) code[u] = q8[i];
            else code[u] = f16[i];
        }
        if constexpr (Int8)
#pragma unroll
            for (int g = 0; g < kAttnDims / 2; ++g) scale[g] = scales[prow * (D / 64) + min(g, D / 64 - 1)];
    }
    __device__ __forceinline__ float at(int u) const {
        if constexpr (!Int8) return __half2float(__ushort_as_half(static_cast<uint16_t>(code[u])));
        const float sc = __half2float(__ushort_as_half(static_cast<uint16_t>(scale[Int8 ? u / 2 : 0])));
        return finite_f32(sc) ? static_cast<float>(code[u]) * sc : 0.0f;
    }
};

/// The sums over the warp of 2 Off values a lane, sum i on lane i for Off = 16: lanes at distance 16, 8, 4, 2, 1, each step
/// folding two halves of the sums into one shuffle.
template <int Off>
__device__ __forceinline__ float warp_sums(const float (&s)[2 * Off]) {
    const bool high = (threadIdx.x & Off) != 0;
    float t[Off];
#pragma unroll
    for (int i = 0; i < Off; ++i) t[i] = (high ? s[i + Off] : s[i]) + __shfl_xor_sync(0xFFFFFFFFu, high ? s[i] : s[i + Off], Off);
    if constexpr (Off == 1) return t[0];
    else return warp_sums<Off / 2>(t);
}

/// The scores of kScoreCells selected cells for a block's heads, into their tile records.  A warp reads the keys of
/// kAttnAhead cells at once, a lane every 32nd element; a branch around a read would make the warp wait for each cell.
template <bool Int8>
__global__ void qsa_attn_scores_kernel(QsaAttnKernelArgs a) {
    constexpr int kSteps = kAttnDims;   // a row of at most 32 * kAttnDims elements
    const AttnHeads heads(a);
    const int lane = threadIdx.x & 31, D = static_cast<int>(a.head_dim);
    const int cell0 = static_cast<int>(blockIdx.x) * kScoreCells + (threadIdx.x >> 5) * kAttnAhead;
    if (cell0 >= heads.width) return;
    const int mine = cell0 + (lane & (kAttnAhead - 1));
    const int32_t prow = mine < heads.width ? pool_row(a, heads.row, heads.kv, mine) : -1;
    LaneValues<Int8> key[kAttnAhead];
    float q[kAttnHeads][kSteps], s[32];
#pragma unroll
    for (int c = 0; c < kAttnAhead; ++c) {
        const int32_t r = max(__shfl_sync(0xFFFFFFFFu, prow, c), 0);   // a cell without a row reads row 0; its score is not used
        key[c].read(a.k_pool, a.k_q, a.k_scale, r, D, lane);
    }
#pragma unroll
    for (int h = 0; h < kAttnHeads; ++h) {
        const float* from = a.q + (heads.row * a.n_head + heads.first + min(h, heads.count - 1)) * a.head_dim;
#pragma unroll
        for (int u = 0; u < kSteps; ++u) q[h][u] = from[min(lane + 32 * u, D - 1)];
    }
#pragma unroll
    for (int h = 0; h < kAttnHeads; ++h)
#pragma unroll
        for (int u = 0; u < kSteps; ++u) q[h][u] = lane + 32 * u < D ? q[h][u] : 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) s[i] = 0.0f;
#pragma unroll
    for (int c = 0; c < kAttnAhead; ++c)
#pragma unroll
        for (int u = 0; u < kSteps; ++u) {
            const float k = lane + 32 * u < D ? key[c].at(u) : 0.0f;
#pragma unroll
            for (int h = 0; h < kAttnHeads; ++h) s[h * kAttnAhead + c] = fmaf(k, q[h][u], s[h * kAttnAhead + c]);
        }
    const float dot = warp_sums<16>(s);
    const int h = lane / kAttnAhead;
    if (h < heads.count && mine < heads.width)
        heads.record(a, h, mine / static_cast<int>(kQsaAttnTile))[mine % static_cast<int>(kQsaAttnTile)] = prow >= 0 ? dot * rsqrt_f32(static_cast<float>(D)) : -INFINITY;
}

/// One tile of the selected cells for a block's heads: a softmax over the tile, normalised by its own maximum.  A warp
/// owns every eighth cell and a thread kAttnDims elements of its rows.  The record's scores give way to the result.
template <bool Int8>
__global__ void qsa_attn_tile_kernel(QsaAttnKernelArgs a) {
    constexpr int kTile = static_cast<int>(kQsaAttnTile), kWarps = 8, kBatches = kTile / kWarps / kAttnAhead;
    __shared__ float weight[kAttnHeads][kTile];
    __shared__ float acc[kWarps][kAttnHeads][32 * kAttnDims];
    __shared__ float red[kAttnHeads][kWarps];
    __shared__ int32_t rows_of[kTile];
    const AttnHeads heads(a);
    const int tile = static_cast<int>(blockIdx.x), cells = min(heads.width - tile * kTile, kTile);
    if (cells <= 0) return;
    const int D = static_cast<int>(a.head_dim), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, d0 = lane * kAttnDims;

    float w[kAttnHeads], m[kAttnHeads];
#pragma unroll
    for (int h = 0; h < kAttnHeads; ++h) w[h] = h < heads.count && tid < cells ? heads.record(a, h, tile)[tid] : -INFINITY;
    rows_of[tid] = tid < cells ? pool_row(a, heads.row, heads.kv, tile * kTile + tid) : -1;
    __syncthreads();

    using Values = PoolValues<Int8, kAttnDims>;
    const auto read = [&](Values (&v)[kAttnAhead], int batch) {
#pragma unroll
        for (int c = 0; c < kAttnAhead; ++c) {
            const int32_t r = max(rows_of[(batch * kAttnAhead + c) * kWarps + warp], 0);   // no row: row 0, not used
            v[c].read(a.v_pool, a.v_q, a.v_scale, static_cast<int64_t>(r) * D + min(d0, D - kAttnDims));
        }
    };
    Values now[kAttnAhead], next[kAttnAhead];
    read(now, 0);
#pragma unroll
    for (int h = 0; h < kAttnHeads; ++h) {
        m[h] = w[h];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) m[h] = max_f32(m[h], __shfl_xor_sync(0xFFFFFFFFu, m[h], off));
        if (lane == 0) red[h][warp] = m[h];
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < kAttnHeads; ++h) {
#pragma unroll
        for (int k = 0; k < kWarps; ++k) m[h] = max_f32(m[h], red[h][k]);
        w[h] = tid >= cells || m[h] == -INFINITY ? 0.0f : math::exp_f32(w[h] - m[h]);
        weight[h][tid] = w[h];
    }
    __syncthreads();

    float sum[kAttnHeads][kAttnDims] = {};
#pragma unroll 1
    for (int b = 0; b < kBatches; ++b) {
        if (b + 1 < kBatches) read(next, b + 1);
#pragma unroll
        for (int c = 0; c < kAttnAhead; ++c) {
            const bool live = rows_of[(b * kAttnAhead + c) * kWarps + warp] >= 0;
            float v[kAttnDims];
#pragma unroll
            for (int i = 0; i < kAttnDims; ++i) v[i] = live ? now[c].at(i) : 0.0f;
#pragma unroll
            for (int h = 0; h < kAttnHeads; ++h) {
                const float p = weight[h][(b * kAttnAhead + c) * kWarps + warp];
#pragma unroll
                for (int i = 0; i < kAttnDims; ++i) sum[h][i] = fmaf(p, v[i], sum[h][i]);
            }
            now[c] = next[c];
        }
    }
#pragma unroll
    for (int h = 0; h < kAttnHeads; ++h)
#pragma unroll
        for (int i = 0; i < kAttnDims; ++i) acc[warp][h][d0 + i] = sum[h][i];
#pragma unroll
    for (int h = 0; h < kAttnHeads; ++h) {   // the weights' sum: lanes at distance 16, 8, 4, 2, 1, then the warps in order
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) w[h] += __shfl_down_sync(0xFFFFFFFFu, w[h], off);
        if (lane == 0) red[h][warp] = w[h];
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < kAttnHeads; ++h) {
        if (h >= heads.count) break;
        float* out = heads.record(a, h, tile);
        float v = 0.0f, l = 0.0f;
#pragma unroll
        for (int k = 0; k < kWarps; ++k) v += acc[k][h][tid];
        if (tid < D) out[tid] = v;
        if (tid != h) continue;
#pragma unroll
        for (int k = 0; k < kWarps; ++k) l += red[h][k];
        out[D] = m[h], out[D + 1] = l;
    }
}

/// The record of a head's only tile, of at most kFewCells cells, in one launch: the scores and sums of the two kernels above
/// in their order, a block a head.
template <bool Int8>
__global__ void qsa_attn_few_kernel(QsaAttnKernelArgs a) {
    constexpr int kWarps = 8, kSteps = kAttnDims;
    __shared__ float weight[kFewCells], acc[kWarps][32 * kAttnDims], red[kWarps];
    __shared__ int32_t rows_of[kFewCells];
    const int head = static_cast<int>(blockIdx.x), n_head = static_cast<int>(a.n_head), row = head / n_head, D = static_cast<int>(a.head_dim);
    const int kv = (head - row * n_head) / static_cast<int>(a.group), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int cells = min(min(a.steps[row * kQsaStepCount + kQsaStepWidth], static_cast<int32_t>(a.cap)), kFewCells);
    if (cells <= 0) return;
    if (tid < kFewCells) rows_of[tid] = tid < cells ? pool_row(a, row, kv, tid) : -1;
    __syncthreads();

    LaneValues<Int8> key[kAttnAhead], val[kAttnAhead];
    float q[kSteps];
    int32_t at[kAttnAhead];
#pragma unroll
    for (int c = 0; c < kAttnAhead; ++c) {
        at[c] = rows_of[c * kWarps + warp];
        if (c * kWarps < cells) key[c].read(a.k_pool, a.k_q, a.k_scale, max(at[c], 0), D, lane);
    }
#pragma unroll
    for (int u = 0; u < kSteps; ++u) q[u] = a.q[static_cast<int64_t>(head) * D + min(lane + 32 * u, D - 1)];
#pragma unroll
    for (int c = 0; c < kAttnAhead; ++c) {
        if (c * kWarps >= cells) {
            if (lane == 0) weight[c * kWarps + warp] = -INFINITY;
            continue;
        }
        float dot = 0.0f;
#pragma unroll
        for (int u = 0; u < kSteps; ++u) dot = lane + 32 * u < D ? fmaf(key[c].at(u), q[u], dot) : dot;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        if (lane == 0) weight[c * kWarps + warp] = at[c] >= 0 ? dot * rsqrt_f32(static_cast<float>(D)) : -INFINITY;
        val[c].read(a.v_pool, a.v_q, a.v_scale, max(at[c], 0), D, lane);
    }
    __syncthreads();
    float m = -INFINITY;
#pragma unroll
    for (int c = 0; c < kFewCells / 32; ++c) m = max_f32(m, weight[32 * c + lane]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) m = max_f32(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
    __syncthreads();
    const float w = tid < cells && m != -INFINITY ? math::exp_f32(weight[tid] - m) : 0.0f;
    __syncthreads();
    if (tid < kFewCells) weight[tid] = w;
    __syncthreads();
    float sum[kSteps] = {};
#pragma unroll
    for (int c = 0; c < kAttnAhead; ++c) {
        if (c * kWarps >= cells) break;
        const float p = weight[c * kWarps + warp];
#pragma unroll
        for (int u = 0; u < kSteps; ++u) sum[u] = fmaf(p, at[c] >= 0 ? val[c].at(u) : 0.0f, sum[u]);
    }
#pragma unroll
    for (int u = 0; u < kSteps; ++u) acc[warp][lane + 32 * u] = sum[u];
    __syncthreads();
    float* out = a.tiles + static_cast<int64_t>(head) * a.n_tiles * a.record;
    float v = 0.0f;
#pragma unroll
    for (int k = 0; k < kWarps; ++k) v += acc[k][tid];
    if (tid < D) out[tid] = v;
    const float l = block_sum_256_qsa(w, red);
    if (tid == 0) out[D] = m, out[D + 1] = l;
}

/// Joins a head's tiles: each is rescaled from its own maximum to the head's.
__global__ void qsa_attn_join_kernel(QsaAttnKernelArgs a) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t D = a.head_dim;
    if (i >= a.rows * a.n_head * D) return;
    const int64_t hr = i / D, d = i % D, row = hr / a.n_head;
    const int64_t width = min(static_cast<int64_t>(a.steps[row * kQsaStepCount + kQsaStepWidth]), a.cap);
    const int64_t tiles = width > 0 ? (width + kQsaAttnTile - 1) / kQsaAttnTile : 0;
    const float* t = a.tiles + hr * a.n_tiles * a.record;
    float m = -INFINITY;
    for (int64_t k = 0; k < tiles; ++k) m = max_f32(m, t[k * a.record + D]);
    float v = 0.0f, l = 0.0f;
    if (m != -INFINITY)
        for (int64_t k = 0; k < tiles; ++k) {
            const float* tk = t + k * a.record;
            const float w = math::exp_f32(tk[D] - m);
            v = fmaf(w, tk[d], v);
            l = fmaf(w, tk[D + 1], l);
        }
    const float raw = l > 0.0f ? v / l : 0.0f;
    a.attn[i] = raw;
    if (a.attn_gated != nullptr) a.attn_gated[i] = raw * math::sigmoid(a.q_full[hr * 2 * D + D + d]);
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

bool shape_attn_ok(const QsaShape& s, QsaKvMode mode, std::string& why) {
    if (s.n_head <= 0 || s.n_head_kv <= 0) { why = "n_head and n_head_kv must be positive"; return false; }
    if (s.n_head % s.n_head_kv != 0) { why = "n_head must be a multiple of n_head_kv"; return false; }
    if (s.head_dim <= 0 || s.head_dim % kAttnDims != 0 || s.head_dim > 32 * kAttnDims) {
        why = "head_dim must be a multiple of 8 up to 256";
        return false;
    }
    if (s.page_size <= 0) { why = "page_size must be positive"; return false; }
    if (mode == QsaKvMode::INT8 && (s.head_dim % 64) != 0) {
        why = "INT8 KV requires head_dim to be a multiple of 64";
        return false;
    }
    return true;
}

}  // namespace

namespace cuda {

Result norm_rope_op(backend::Device&, const NormRopeArgs& args) {
    if (args.n_sets < 1 || args.n_sets > 3 || args.cos_tab == nullptr || args.sin_tab == nullptr) return err("norm_rope: invalid argument");
    if (!valid_eps_nonneg(args.eps)) return err("norm_rope: eps must be finite and non-negative");
    NormRopeKernelArgs ka{args, {}};
    int blocks = 0;
    for (int i = 0; i < args.n_sets; ++i) {
        const NormRopeSet& s = args.sets[i];
        if (s.x == nullptr || s.gamma == nullptr || s.pos == nullptr || s.out == nullptr || s.count <= 0) return err("norm_rope: invalid set");
        if (s.cols <= 0 || s.cols > kNormThreads || args.n_rot <= 0 || args.n_rot % 2 != 0 || args.n_rot > s.cols)
            return refused("norm_rope: unsupported width");
        ka.end[i] = blocks += s.count;
    }
    norm_rope_kernel<<<static_cast<unsigned>(blocks), kNormThreads, 0, static_cast<cudaStream_t>(args.stream.handle)>>>(ka);
    return launch_check("norm_rope");
}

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
    qsa_index_append_kernel<<<1, 256, 0, static_cast<cudaStream_t>(args.stream.handle)>>>(ka);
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
    if (args.rows == 1) qsa_select_scores_kernel<1><<<tiles, 256, 0, stream>>>(ka, scores);
    else qsa_select_scores_kernel<kScoreRows><<<dim3(tiles, static_cast<unsigned>((args.rows + kScoreRows - 1) / kScoreRows)), 256, 0, stream>>>(ka, scores);
    if (Result r = launch_check("qsa_select scores"); !r.ok()) return r;
    // Both launches choose the same cells, so the host's count picks one and a wrong count costs time only: what the deep
    // one keeps (a bit a group, a list of the groups it reads, a list of the blocks that get cells) is sized by max_blocks
    // and cap.  Rows beyond that, and rows without room for the maxima, take the other one.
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
    return launch_check("qsa_select topk");
}

/// The rows' K/V into `pools`.
Result append_rows(const QsaAttnPlan& plan, const QsaAttnArgs& args, const QsaKvPools& pools, const char* who) {
    const int64_t rows = args.rows, n_head_kv = plan.shape.n_head_kv, D = plan.shape.head_dim;
    const cudaStream_t stream = static_cast<cudaStream_t>(args.stream.handle);
    if (plan.kv_mode == QsaKvMode::F16) {
        if (rows > std::numeric_limits<int64_t>::max() / n_head_kv ||
            rows * n_head_kv > std::numeric_limits<int64_t>::max() / D)
            return err(std::string(who) + ": append work size overflows");
        const int64_t total = rows * n_head_kv * D;
        Result e;
        unsigned blocks = 0;
        if (!grid_blocks(total, blocks, e, who)) return e;
        QsaAppendF16Args ka{args.new_k,
                            args.new_v,
                            pools.page_table,
                            args.steps,
                            const_cast<uint16_t*>(pools.k_pool),
                            const_cast<uint16_t*>(pools.v_pool),
                            rows,
                            n_head_kv,
                            D,
                            plan.shape.page_size};
        qsa_append_f16_kernel<<<blocks, 256, 0, stream>>>(ka);
        if (Result r = launch_check("qsa attention append f16"); !r.ok()) return r;
    } else {
        const int64_t groups = D / 64;
        if (rows > std::numeric_limits<int64_t>::max() / n_head_kv ||
            rows * n_head_kv > std::numeric_limits<int64_t>::max() / groups ||
            rows * n_head_kv * groups > std::numeric_limits<int64_t>::max() / 2)
            return err(std::string(who) + ": append work size overflows");
        const int64_t total_blocks = rows * n_head_kv * groups * 2;
        if (total_blocks > std::numeric_limits<int32_t>::max())
            return err(std::string(who) + ": append blocks exceed CUDA grid dimension");
        QsaAppendInt8Args ka{args.new_k,
                             args.new_v,
                             pools.page_table,
                             args.steps,
                             const_cast<int8_t*>(pools.k_q),
                             const_cast<int8_t*>(pools.v_q),
                             const_cast<uint16_t*>(pools.k_scale),
                             const_cast<uint16_t*>(pools.v_scale),
                             rows,
                             n_head_kv,
                             D,
                             plan.shape.page_size};
        qsa_append_int8_kernel<<<static_cast<unsigned>(total_blocks), 64, 0, stream>>>(ka);
        if (Result r = launch_check("qsa attention append int8"); !r.ok()) return r;
    }
    return {};
}

Result qsa_attention_forward(backend::Device&, const QsaAttnPlan& plan, const QsaAttnArgs& args,
                             bool prompt, const char* who) {
    if (args.rows < 0) return err(std::string(who) + ": negative rows");
    if (plan.kv_mode != QsaKvMode::F16 && plan.kv_mode != QsaKvMode::INT8)
        return refused(std::string(who) + ": unsupported QSA KV mode (v1 supports F16 and INT8 only)");
    if (args.pools.mode != plan.kv_mode)
        return refused(std::string(who) + ": pools.mode disagrees with plan.kv_mode");
    std::string why;
    if (!shape_attn_ok(plan.shape, plan.kv_mode, why)) return err(std::string(who) + ": " + why);
    if (!valid_eps_nonneg(plan.eps)) return err(std::string(who) + ": eps must be finite and >= 0");
    if (!plan.gated_output && (args.q_full != nullptr || args.attn_gated != nullptr))
        return refused(std::string(who) + ": gated_output is false but q_full/attn_gated were supplied");
    if (args.attn_gated != nullptr && args.q_full == nullptr)
        return err(std::string(who) + ": attn_gated requested but q_full gate is null");
    if (args.rows == 0) return {};
    if (args.cap <= 0) return err(std::string(who) + ": cap must be positive");
    if (args.q == nullptr || args.new_k == nullptr || args.new_v == nullptr || args.ids == nullptr ||
        args.steps == nullptr || args.attn == nullptr || args.pools.page_table == nullptr)
        return err(std::string(who) + ": null q/new_k/new_v/ids/steps/attn/page_table");
    if (plan.kv_mode == QsaKvMode::F16) {
        if (args.pools.k_pool == nullptr || args.pools.v_pool == nullptr)
            return err(std::string(who) + ": F16 pools need k_pool and v_pool");
    } else {
        if (args.pools.k_q == nullptr || args.pools.v_q == nullptr || args.pools.k_scale == nullptr ||
            args.pools.v_scale == nullptr)
            return err(std::string(who) + ": INT8 pools need k_q, v_q, k_scale and v_scale");
    }
    const int64_t D = plan.shape.head_dim;
    const int64_t n_head = plan.shape.n_head;
    const int64_t n_head_kv = plan.shape.n_head_kv;
    const int64_t rows = args.rows;
    if (rows > std::numeric_limits<int64_t>::max() / n_head)
        return err(std::string(who) + ": rows * n_head overflows");
    if (rows * n_head > 65535) return err(std::string(who) + ": rows * n_head exceeds CUDA grid dimension");
    if (const uint64_t need = qsa_attn_scratch_bytes(rows, plan.shape, args.cap);
        args.scratch.data == nullptr || args.scratch.bytes < need)
        return err(std::string(who) + ": scratch too small/absent (needs " + std::to_string(need) + " bytes)");
    Result join_err;
    unsigned join_blocks = 0;
    if (!grid_blocks(rows * n_head * D, join_blocks, join_err, who)) return join_err;

    cudaStream_t stream = static_cast<cudaStream_t>(args.stream.handle);
    // Append active rows' K/V first; attention reads the updated pools afterwards on the same stream.
    if (Result r = append_rows(plan, args, args.pools, who); !r.ok()) return r;
    if (args.history.page_table != nullptr)
        if (Result r = append_rows(plan, args, args.history, who); !r.ok()) return r;

    if (prompt && prompt_arithmetic() && prompt_qsa_covers(plan.shape)) return prompt_qsa(plan, args);
    const int64_t cells = args.cells > 0 ? std::min(args.cells, args.cap) : args.cap, tiles = (cells + kQsaAttnTile - 1) / kQsaAttnTile;
    QsaAttnKernelArgs ka{args.q,
                         args.q_full,
                         args.new_k,
                         args.new_v,
                         args.ids,
                         args.steps,
                         args.pools.k_pool,
                         args.pools.v_pool,
                         args.pools.k_q,
                         args.pools.v_q,
                         args.pools.k_scale,
                         args.pools.v_scale,
                         args.pools.page_table,
                         args.attn,
                         args.attn_gated,
                         static_cast<float*>(args.scratch.data),
                         qsa_attn_record(D),
                         tiles,
                         rows,
                         n_head,
                         n_head_kv,
                         n_head / n_head_kv,
                         D,
                         plan.shape.page_size,
                         args.cap};
    const auto launch = [&]<bool Int8>() {
        if (cells <= kFewCells) return qsa_attn_few_kernel<Int8><<<static_cast<unsigned>(rows * n_head), 256, 0, stream>>>(ka);
        const auto sets = static_cast<unsigned>(rows * n_head_kv * ((ka.group + kAttnHeads - 1) / kAttnHeads));
        qsa_attn_scores_kernel<Int8><<<dim3(static_cast<unsigned>((cells + kScoreCells - 1) / kScoreCells), sets), 256, 0, stream>>>(ka);
        qsa_attn_tile_kernel<Int8><<<dim3(static_cast<unsigned>(tiles), sets), 256, 0, stream>>>(ka);
    };
    if (plan.kv_mode == QsaKvMode::INT8) launch.template operator()<true>();
    else launch.template operator()<false>();
    if (Result r = launch_check("qsa attention tiles"); !r.ok()) return r;
    qsa_attn_join_kernel<<<join_blocks, 256, 0, stream>>>(ka);
    return launch_check("qsa attention");
}

Result qsa_decode_attn_op(backend::Device& d, const QsaAttnPlan& plan, const QsaAttnArgs& args) {
    return qsa_attention_forward(d, plan, args, false, "qsa_decode_attn");
}

Result qsa_prompt_attn_op(backend::Device& d, const QsaAttnPlan& plan, const QsaAttnArgs& args) {
    return qsa_attention_forward(d, plan, args, true, "qsa_prompt_attn");
}

void load_qsa_kernels(QsaKvMode mode) {
    oldgpu::load_kernels(norm_rope_kernel, qsa_index_append_kernel, qsa_select_scores_kernel<1>, qsa_select_scores_kernel<kScoreRows>,
                         qsa_select_topk_kernel, qsa_select_maxima_kernel, qsa_select_deep_kernel);
    mode == QsaKvMode::INT8 ? oldgpu::load_kernels(qsa_append_int8_kernel) : oldgpu::load_kernels(qsa_append_f16_kernel);
}

}  // namespace cuda

}  // namespace basalt::models::qwen4exp::backend_ext
