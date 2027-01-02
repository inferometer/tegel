// src/models/qwen4exp/backend_ext_qsa.cu - portable CUDA kernels for the attention of the Qwen4 old-GPU QSA extension ops
// (norm_rope, qsa_decode_attn, qsa_prompt_attn; the choice of cells is in backend_ext_qsa_select.cu, its pooled keys in
// backend_ext_qsa_index.cu).  Plain sm_60+ compatible CUDA (no tensor-core intrinsics, no cp.async/TMA/clusters, no
// allocations or host synchronization); correctness-first scalar kernels.
// Exact semantics and layouts are documented in include/basalt/models/qwen4exp/backend_ext.hpp.
#include "models/qwen4exp/backend_ext_qsa.cuh"

namespace basalt::models::qwen4exp::backend_ext {
namespace {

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
    for (int off = 16; off > 0; off >>= 1) m = max_magnitude(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
    if ((t & 31) == 0) s_max[t >> 5] = m;
    __syncthreads();
    const float amax = max_magnitude(s_max[0], s_max[1]);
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
    const bool appends = prompt && args.attn == nullptr && args.attn_gated == nullptr;   // the rows' K/V alone
    if (!appends && args.cap <= 0) return err(std::string(who) + ": cap must be positive");
    if (args.new_k == nullptr || args.new_v == nullptr || args.steps == nullptr || args.pools.page_table == nullptr ||
        (!appends && (args.q == nullptr || args.ids == nullptr || args.attn == nullptr)))
        return err(std::string(who) + ": null q/new_k/new_v/ids/steps/attn/page_table");
    if (plan.kv_mode == QsaKvMode::F16) {
        if (args.pools.k_pool == nullptr || args.pools.v_pool == nullptr)
            return err(std::string(who) + ": F16 pools need k_pool and v_pool");
    } else {
        if (args.pools.k_q == nullptr || args.pools.v_q == nullptr || args.pools.k_scale == nullptr ||
            args.pools.v_scale == nullptr)
            return err(std::string(who) + ": INT8 pools need k_q, v_q, k_scale and v_scale");
    }
    const auto append = [&] {
        Result r = append_rows(plan, args, args.pools, who);
        return r.ok() && args.history.page_table != nullptr ? append_rows(plan, args, args.history, who) : r;
    };
    if (appends) return append();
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
    if (Result r = append(); !r.ok()) return r;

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
    load_qsa_select_kernels(), load_qsa_index_kernels();
    oldgpu::load_kernels(norm_rope_kernel);
    mode == QsaKvMode::INT8 ? oldgpu::load_kernels(qsa_append_int8_kernel) : oldgpu::load_kernels(qsa_append_f16_kernel);
}

}  // namespace cuda

}  // namespace basalt::models::qwen4exp::backend_ext
