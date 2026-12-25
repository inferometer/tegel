// src/models/qwen4exp/backend_ext_qsa.cu - portable CUDA kernels for the Qwen4 old-GPU QSA extension ops
// (qsa_index_append, qsa_select, qsa_decode_attn, qsa_prompt_attn).  Plain sm_60+ compatible CUDA (no tensor-core
// intrinsics, no cp.async/TMA/clusters, no allocations or host synchronization); correctness-first scalar kernels.
// Exact semantics and layouts are documented in include/basalt/models/qwen4exp/backend_ext.hpp.
#include "basalt/models/qwen4exp/backend_ext.hpp"

#include "models/qwen4exp/backend_ext_internal.hpp"
#include "models/qwen4exp/backend_ext_math.cuh"
#include "models/qwen4exp/backend_ext_prompt_qsa.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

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

constexpr int64_t kScoreTile = 32;   ///< pooled keys one block scores

__global__ void qsa_select_scores_kernel(QsaSelectKernelArgs a, float* scores) {
    const int64_t row = blockIdx.y;
    const int32_t* st = a.steps + row * kQsaStepCount;
    const int64_t n_kv = st[kQsaStepNKv];
    const int64_t n_bid = st[kQsaStepNBid];
    if (n_bid < 0 || n_kv <= 0) return;
    const int64_t bmax = n_bid < a.max_blocks ? n_bid : a.max_blocks - 1;
    if (bmax < 0) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int64_t first = blockIdx.x * kScoreTile, last = min(first + kScoreTile - 1, bmax);
    for (int64_t b = first + warp; b <= last; b += nwarps) {
        const float* key = (b == n_bid) ? a.dead : a.pooled + b * a.pooled_stride;
        float score = 0.0f;
        for (int64_t h = 0; h < a.idx_heads; ++h) {
            const float* q = a.q_idx + (row * a.idx_heads + h) * a.idx_dim;
            float acc = 0.0f;
            for (int64_t d = lane; d < a.idx_dim; d += 32) acc = fmaf(key[d], q[d], acc);
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            if (acc > 0.0f) score += acc;
        }
        if (lane == 0) {
            if (b == n_bid && (n_kv % a.idx_block) != 0) score += 1e9f;
            scores[row * a.max_blocks + b] = score;
        }
    }
}

constexpr int kTopkThreads = 256;

/// Adds the lanes' weights (0: none) into their bins, equal ones once for the warp: most scores share their high bits, and
/// atomics that several lanes aim at one bin take turns.  Every lane calls it.
__device__ __forceinline__ void add_to_bins(uint32_t* hist, uint32_t bin, uint32_t w) {
#if __CUDA_ARCH__ >= 700
    const uint32_t same = __match_any_sync(0xFFFFFFFFu, (static_cast<unsigned long long>(w) << 32) | bin);
    if (__ffs(same) - 1 != static_cast<int>(threadIdx.x & 31)) return;
    w *= __popc(same);
#endif
    if (w != 0u) atomicAdd(&hist[bin], w);
}

/// The sum of v over the threads before this one; every thread of the block calls it. `warps`: shared, one a warp.
template <typename T>
__device__ __forceinline__ T sum_before(T v, T* warps) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    T sum = v;
    for (int off = 1; off < 32; off <<= 1) {
        const T below = __shfl_up_sync(0xFFFFFFFFu, sum, off);
        if (lane >= off) sum += below;
    }
    if (lane == 31) warps[warp] = sum;
    __syncthreads();
    sum -= v;
    for (int w = 0; w < warp; ++w) sum += warps[w];
    __syncthreads();
    return sum;
}

__global__ void qsa_select_topk_kernel(QsaSelectKernelArgs a, const float* scores) {
    __shared__ uint32_t hist[256];
    __shared__ unsigned long long warps[kTopkThreads / 32];
    __shared__ uint32_t s_prefix, s_above;
    const int64_t row = blockIdx.x;
    if (row >= a.rows) return;
    const int tid = threadIdx.x;
    const int32_t* st = a.steps + row * kQsaStepCount;
    const int64_t n_kv = st[kQsaStepNKv];
    const int64_t n_bid = st[kQsaStepNBid];
    const int64_t width = st[kQsaStepWidth];
    if (n_bid < 0 || n_kv <= 0 || width <= 0 || width > a.cap) return;
    int32_t* out = a.ids + row * a.cap;
    if (n_kv <= width) {
        for (int64_t j = tid; j < n_kv; j += blockDim.x) out[j] = static_cast<int32_t>(j);
        return;
    }
    const float* sc = scores + row * a.max_blocks;
    const int64_t nb_total = n_bid + 1;
    const int64_t nb_eff = nb_total < a.max_blocks ? nb_total : a.max_blocks;
    const auto cells = [&](int64_t b) {
        return static_cast<uint32_t>(b < n_bid ? a.idx_block : n_kv - n_bid * a.idx_block);
    };
    if (tid == 0) s_prefix = s_above = 0u;

    // The width-th largest key, a digit at a time from the top: a histogram of the keys that match the digits so far.
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t prefix = s_prefix, before = s_above;
        for (int64_t at = 0; at < nb_eff; at += kTopkThreads) {
            const int64_t b = at + tid;
            const uint32_t key = b < nb_eff ? order_key(sc[b]) : 0u;
            const bool live = b < nb_eff && (shift == 24 || (key >> (shift + 8)) == (prefix >> (shift + 8)));
            add_to_bins(hist, live ? (key >> shift) & 0xFFu : 0u, live ? cells(b) : 0u);
        }
        __syncthreads();
        const int digit = 255 - tid;   // the larger digits belong to the threads before
        const uint32_t n = hist[digit];
        const uint32_t above = before + sum_before(n, reinterpret_cast<uint32_t*>(warps));
        const uint32_t want = static_cast<uint32_t>(width);
        if (above < want && above + n >= want) {
            s_prefix = prefix | (static_cast<uint32_t>(digit) << shift);
            s_above = above;
        }
        __syncthreads();
    }

    // Emit in block order: a thread owns a run of blocks and starts where the runs before it end.  Every cell above the
    // threshold is taken, and the first ones at it until the width is full.
    const uint32_t thr = s_prefix;
    const uint32_t eq_quota = static_cast<uint32_t>(width) - s_above;
    const int64_t run = (nb_eff + blockDim.x - 1) / blockDim.x;
    const int64_t b0 = min(static_cast<int64_t>(tid) * run, nb_eff), b1 = min(b0 + run, nb_eff);
    uint32_t above = 0, equal = 0;
    for (int64_t b = b0; b < b1; ++b) {
        const uint32_t key = order_key(sc[b]);
        if (key > thr) above += cells(b);
        if (key == thr) equal += cells(b);
    }
    const unsigned long long first = sum_before((static_cast<unsigned long long>(above) << 32) | equal, warps);
    uint32_t n_above = static_cast<uint32_t>(first >> 32), n_equal = static_cast<uint32_t>(first);
    for (int64_t b = b0; b < b1; ++b) {
        const uint32_t key = order_key(sc[b]);
        if (key < thr) continue;
        const uint32_t w = cells(b);
        for (uint32_t c = 0; c < w; ++c) {
            if (key == thr && n_equal >= eq_quota) break;
            out[n_above + min(n_equal, eq_quota)] = static_cast<int32_t>(b * a.idx_block + c);
            if (key > thr) ++n_above;
            else ++n_equal;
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
    float* tiles;  // [rows * n_head][n_tiles][head_dim + 2]: weighted values, maximum, weight sum
    int64_t n_tiles;
    int64_t rows;
    int64_t n_head;
    int64_t n_head_kv;
    int64_t group;
    int64_t head_dim;
    int64_t page_size;
    int64_t cap;
};

/// Element d of physical pool row `prow`, for K or V.
template <bool Int8>
__device__ __forceinline__ float pool_value(const uint16_t* f16, const int8_t* q8, const uint16_t* q8_scale, int64_t prow,
                                            int64_t head_dim, int d) {
    if constexpr (!Int8) {
        return __half2float(__ushort_as_half(f16[prow * head_dim + d]));
    } else {
        const float sc = __half2float(__ushort_as_half(q8_scale[prow * (head_dim / 64) + d / 64]));
        return finite_f32(sc) ? static_cast<float>(q8[prow * head_dim + d]) * sc : 0.0f;
    }
}

/// One tile of one head's selected cells: a softmax over the tile, normalised by its own maximum.  A warp owns every
/// eighth cell and a lane every 32nd element.
template <bool Int8>
__global__ void qsa_attn_tile_kernel(QsaAttnKernelArgs a) {
    extern __shared__ float smem[];
    constexpr int kTile = static_cast<int>(kQsaAttnTile);
    constexpr int kAhead = 8;   // pool values of a lane read at once
    float* weight = smem;       // [kTile]
    float* acc = smem + kTile;  // [8][head_dim]
    __shared__ int32_t rows_of[kTile];
    __shared__ float red[8];
    const int64_t tile = blockIdx.x;
    const int64_t hr = blockIdx.y;
    const int64_t row = hr / a.n_head, head = hr % a.n_head;
    const int64_t width = min(static_cast<int64_t>(a.steps[row * kQsaStepCount + kQsaStepWidth]), a.cap);
    const int64_t left = width - tile * kTile;
    if (left <= 0) return;
    const int cells = static_cast<int>(min(left, static_cast<int64_t>(kTile)));
    const int32_t* ids = a.ids + row * a.cap + tile * kTile;
    const float* q = a.q + hr * a.head_dim;
    const int D = static_cast<int>(a.head_dim);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float scale = rsqrt_f32(static_cast<float>(D));

    if (tid < cells) {
        const int32_t cell = ids[tid];
        const int32_t page = cell < 0 ? -1 : a.page_table[cell / a.page_size];
        rows_of[tid] = page < 0 ? -1
                                : static_cast<int32_t>((page * a.n_head_kv + head / a.group) * a.page_size +
                                                       cell % a.page_size);
    }
    __syncthreads();
    for (int j = warp; j < cells; j += 8) {
        const int32_t prow = rows_of[j];
        float dot = 0.0f;
        if (prow >= 0)
            for (int d = lane; d < D; d += 32 * kAhead) {
                float k[kAhead];
#pragma unroll
                for (int u = 0; u < kAhead; ++u)
                    k[u] = d + 32 * u < D ? pool_value<Int8>(a.k_pool, a.k_q, a.k_scale, prow, D, d + 32 * u) : 0.0f;
#pragma unroll
                for (int u = 0; u < kAhead; ++u)
                    if (d + 32 * u < D) dot = fmaf(k[u], q[d + 32 * u], dot);
            }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        if (lane == 0) weight[j] = prow >= 0 ? dot * scale : -INFINITY;
    }
    __syncthreads();
    float m = tid < cells ? weight[tid] : -INFINITY;
    for (int off = 16; off > 0; off >>= 1) m = max_f32(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    for (int w = 0; w < 8; ++w) m = max_f32(m, red[w]);
    __syncthreads();
    if (tid < cells) weight[tid] = m == -INFINITY ? 0.0f : math::exp_f32(weight[tid] - m);
    for (int d = tid; d < 8 * D; d += 256) acc[d] = 0.0f;
    __syncthreads();
    float* mine = acc + warp * D;
    for (int j = warp; j < cells; j += 8) {
        const int32_t prow = rows_of[j];
        if (prow < 0) continue;
        const float p = weight[j];
        for (int d = lane; d < D; d += 32 * kAhead) {
            float v[kAhead];
#pragma unroll
            for (int u = 0; u < kAhead; ++u)
                v[u] = d + 32 * u < D ? pool_value<Int8>(a.v_pool, a.v_q, a.v_scale, prow, D, d + 32 * u) : 0.0f;
#pragma unroll
            for (int u = 0; u < kAhead; ++u)
                if (d + 32 * u < D) mine[d + 32 * u] = fmaf(p, v[u], mine[d + 32 * u]);
        }
    }
    __syncthreads();
    float* out = a.tiles + (hr * a.n_tiles + tile) * (D + 2);
    for (int d = tid; d < D; d += 256) {
        float v = 0.0f;
        for (int w = 0; w < 8; ++w) v += acc[w * D + d];
        out[d] = v;
    }
    const float l = block_sum_256_qsa(tid < cells ? weight[tid] : 0.0f, red);
    if (tid == 0) {
        out[D] = m;
        out[D + 1] = l;
    }
}

/// Joins a head's tiles: each is rescaled from its own maximum to the head's.
__global__ void qsa_attn_join_kernel(QsaAttnKernelArgs a) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t D = a.head_dim;
    if (i >= a.rows * a.n_head * D) return;
    const int64_t hr = i / D, d = i % D, row = hr / a.n_head;
    const int64_t width = min(static_cast<int64_t>(a.steps[row * kQsaStepCount + kQsaStepWidth]), a.cap);
    const int64_t tiles = width > 0 ? (width + kQsaAttnTile - 1) / kQsaAttnTile : 0;
    const float* t = a.tiles + hr * a.n_tiles * (D + 2);
    float m = -INFINITY;
    for (int64_t k = 0; k < tiles; ++k) m = max_f32(m, t[k * (D + 2) + D]);
    float v = 0.0f, l = 0.0f;
    if (m != -INFINITY)
        for (int64_t k = 0; k < tiles; ++k) {
            const float* tk = t + k * (D + 2);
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
    if (s.idx_dim <= 0) { why = "idx_dim must be positive"; return false; }
    if (s.idx_n_head <= 0) { why = "idx_n_head must be positive"; return false; }
    if (s.idx_block < 2) { why = "idx_block must be >= 2"; return false; }
    if (s.idx_top_k <= 0) { why = "idx_top_k must be positive"; return false; }
    return true;
}

bool shape_attn_ok(const QsaShape& s, QsaKvMode mode, std::string& why) {
    if (s.n_head <= 0 || s.n_head_kv <= 0) { why = "n_head and n_head_kv must be positive"; return false; }
    if (s.n_head % s.n_head_kv != 0) { why = "n_head must be a multiple of n_head_kv"; return false; }
    if (s.head_dim <= 0 || (s.head_dim % 4) != 0) { why = "head_dim must be positive and a multiple of 4"; return false; }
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
    const dim3 grid(static_cast<unsigned>((args.max_blocks + kScoreTile - 1) / kScoreTile), static_cast<unsigned>(args.rows));
    qsa_select_scores_kernel<<<grid, 256, 0, stream>>>(ka, scores);
    if (Result r = launch_check("qsa_select scores"); !r.ok()) return r;
    qsa_select_topk_kernel<<<static_cast<unsigned>(args.rows), kTopkThreads, 0, stream>>>(ka, scores);
    return launch_check("qsa_select topk");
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
    // the tile kernel's dynamic part: a weight per cell and one row of values per warp
    const size_t smem = static_cast<size_t>(kQsaAttnTile + 8 * D) * sizeof(float);
    if (smem + kQsaAttnTile * sizeof(int32_t) + 8 * sizeof(float) > 48 * 1024)
        return err(std::string(who) + ": head_dim exceeds the portable kernel shared-memory limit");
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
                            args.pools.page_table,
                            args.steps,
                            const_cast<uint16_t*>(args.pools.k_pool),
                            const_cast<uint16_t*>(args.pools.v_pool),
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
                             args.pools.page_table,
                             args.steps,
                             const_cast<int8_t*>(args.pools.k_q),
                             const_cast<int8_t*>(args.pools.v_q),
                             const_cast<uint16_t*>(args.pools.k_scale),
                             const_cast<uint16_t*>(args.pools.v_scale),
                             rows,
                             n_head_kv,
                             D,
                             plan.shape.page_size};
        qsa_append_int8_kernel<<<static_cast<unsigned>(total_blocks), 64, 0, stream>>>(ka);
        if (Result r = launch_check("qsa attention append int8"); !r.ok()) return r;
    }

    if (prompt && prompt_qsa_ready(plan.shape, rows)) return prompt_qsa(plan, args);
    const int64_t tiles = (args.cap + kQsaAttnTile - 1) / kQsaAttnTile;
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
                         tiles,
                         rows,
                         n_head,
                         n_head_kv,
                         n_head / n_head_kv,
                         D,
                         plan.shape.page_size,
                         args.cap};
    const dim3 grid(static_cast<unsigned>(tiles), static_cast<unsigned>(rows * n_head));
    if (plan.kv_mode == QsaKvMode::INT8)
        qsa_attn_tile_kernel<true><<<grid, 256, smem, stream>>>(ka);
    else
        qsa_attn_tile_kernel<false><<<grid, 256, smem, stream>>>(ka);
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

}  // namespace cuda

}  // namespace basalt::models::qwen4exp::backend_ext
