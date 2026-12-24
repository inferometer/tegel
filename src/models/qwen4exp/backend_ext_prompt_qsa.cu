// src/models/qwen4exp/backend_ext_prompt_qsa.cu - the attention of a long prompt chunk, on tensor cores from sm_75 on and
// in FP32 before.
//
// Eight adjacent rows walk the union of their selected blocks once per KV head, so a key and a value are read once for
// eight rows and eight query heads.  Adapted from kernels/qsa_prompt_union*.cu, itself from NInfer (Apache-2.0, see
// THIRD_PARTY_LICENSES).  Differences: only m16n8k8 products, which every one of these cards has, and a union wide
// enough for eight rows that share nothing.
#include "models/qwen4exp/backend_ext_prompt_qsa.hpp"

#include "models/qwen4exp/backend_ext_math.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>

namespace basalt::models::qwen4exp::backend_ext::cuda {
namespace {

using backend::Result;

constexpr int kRows = 8;            // rows of a tile, one a warp
constexpr int kHeads = 8;           // query heads of a block, the columns of a product
constexpr int kDim = 256;           // head width
constexpr int kKeys = 32;           // keys of a stage
constexpr int kCells = 4;           // cells of a union block
constexpr int kParts = kDim / 64;    // parts of an INT8 pool row with a scale each
constexpr float kUnit = 128.0f;     // INT8 values are staged as n / kUnit, which a half holds exactly
constexpr int kWindow = 32768;      // blocks a bitmap covers
constexpr int kWords = kWindow / 32;

struct UnionBlock {
    int32_t id;
    uint32_t rows;   ///< bit 8 * (cell % 4) + row
};
/// A tile's union: its blocks follow, ascending.
struct UnionHead {
    int32_t count, pad;
};

int64_t union_blocks(int64_t cap) { return kRows * (cap / kCells + 2); }
int64_t union_bytes(int64_t cap) {
    return (static_cast<int64_t>(sizeof(UnionHead)) + union_blocks(cap) * static_cast<int64_t>(sizeof(UnionBlock)) + 15) & ~int64_t{15};
}

struct Args {
    const float* q;
    const float* q_full;
    const int32_t* ids;
    const int32_t* steps;
    const uint16_t* k_pool;
    const uint16_t* v_pool;
    const int8_t* k_q;
    const int8_t* v_q;
    const uint16_t* k_scale;
    const uint16_t* v_scale;
    const int32_t* page_table;
    uint8_t* unions;
    float* attn;
    float* attn_gated;
    int64_t union_stride;
    int rows, heads, kv_heads, cap, page_size;
};

/// The union of a tile's selections, whose cells ascend.
__global__ void __launch_bounds__(256) qsa_union_kernel(Args a) {
    __shared__ uint32_t bits[kWords];
    __shared__ int32_t before[kWords];
    __shared__ int32_t tops[kRows], sums[kRows];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row = static_cast<int>(blockIdx.x) * kRows + warp;
    const int n = row < a.rows ? min(a.steps[row * kQsaStepCount + kQsaStepWidth], a.cap) : 0;
    const int32_t* ids = a.ids + static_cast<int64_t>(row) * a.cap;
    uint8_t* at = a.unions + blockIdx.x * a.union_stride;
    UnionBlock* blocks = reinterpret_cast<UnionBlock*>(at + sizeof(UnionHead));
    if (lane == 0) tops[warp] = n > 0 ? ids[n - 1] / kCells : -1;
    __syncthreads();
    int top = -1;
    for (int w = 0; w < kRows; ++w) top = max(top, tops[w]);
    int count = 0;
    for (int first = 0; first <= top; first += kWindow) {
        const int words = min(kWords, (top - first) / 32 + 1);
        for (int i = tid; i < words; i += 256) bits[i] = 0u;
        __syncthreads();
        for (int i = lane; i < n; i += 32) {
            const int b = ids[i] < 0 ? -1 : ids[i] / kCells - first;
            if (b >= 0 && b < kWindow) atomicOr(&bits[b >> 5], 1u << (b & 31));
        }
        __syncthreads();
        int mine = 0;
        for (int i = tid * 4; i < min(tid * 4 + 4, words); ++i) mine += __popc(bits[i]);
        int run = mine;
        for (int off = 1; off < 32; off <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, run, off);
            if (lane >= off) run += v;
        }
        if (lane == 31) sums[warp] = run;
        __syncthreads();
        int total = 0;
        run += count - mine;
        for (int w = 0; w < kRows; ++w) {
            if (w < warp) run += sums[w];
            total += sums[w];
        }
        for (int i = tid * 4; i < min(tid * 4 + 4, words); ++i) {
            before[i] = run;
            for (uint32_t m = bits[i]; m != 0u; m &= m - 1) blocks[run++] = {first + i * 32 + __ffs(m) - 1, 0u};
        }
        __syncthreads();
        for (int i = lane; i < n; i += 32) {
            const int b = ids[i] < 0 ? -1 : ids[i] / kCells - first;
            if (b < 0 || b >= kWindow) continue;
            const int r = before[b >> 5] + __popc(bits[b >> 5] & ((1u << (b & 31)) - 1u));
            atomicOr(&blocks[r].rows, 1u << (8 * (ids[i] % kCells) + warp));
        }
        count += total;
        __syncthreads();
    }
    if (tid == 0) reinterpret_cast<UnionHead*>(at)->count = count;
}

/// Where value `col` of a row of halves lies: rows of a group of eight are spread over the banks.
__device__ __forceinline__ int spread(int row, int col) { return col ^ ((row & 7) << 3); }
__device__ __forceinline__ uint32_t shared_at(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ uint32_t pack(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
/// What rounding x to a half leaves over.
__device__ __forceinline__ float left(float x) { return x - __half2float(__float2half_rn(x)); }

#if __CUDA_ARCH__ >= 750
__device__ __forceinline__ void load2(uint32_t (&r)[2], uint32_t at) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(at));
}
__device__ __forceinline__ void load4(uint32_t (&r)[4], uint32_t at) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
}
__device__ __forceinline__ void load4_turned(uint32_t (&r)[4], uint32_t at) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
}
/// c += a * b over 16 rows, 8 columns and 16 inner values: two m16n8k8, so that sm_75 and sm_86 round alike.
__device__ __forceinline__ void product(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
#pragma unroll
    for (int k = 0; k < 2; ++k)
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[2 * k]), "r"(a[2 * k + 1]), "r"(b[k]));
}
#else
// never launched: these cards take qsa_union_fp32_kernel
__device__ void load2(uint32_t (&)[2], uint32_t) { __trap(); }
__device__ void load4(uint32_t (&)[4], uint32_t) { __trap(); }
__device__ void load4_turned(uint32_t (&)[4], uint32_t) { __trap(); }
__device__ void product(float (&)[4], const uint32_t (&)[4], const uint32_t (&)[2]) { __trap(); }
#endif

struct Smem {
    union {
        struct {
            alignas(16) uint16_t k[kKeys * kDim];
            alignas(16) uint16_t v[kKeys * kDim];
        };
        alignas(16) uint16_t q[kRows * kHeads * kDim];
    };
    float k_scale[kKeys][kParts], v_scale[kKeys][kParts];
    int32_t pool_row[kKeys];
    uint32_t taken[kKeys / kCells];
};

/// Eight values of a pool row as halves, INT8 ones without their scale.
template <bool Int8>
__device__ __forceinline__ uint4 pool_values(const uint16_t* f16, const int8_t* q8, int64_t row, int d) {
    if (row < 0) return make_uint4(0u, 0u, 0u, 0u);
    if constexpr (!Int8) {
        return *reinterpret_cast<const uint4*>(f16 + row * kDim + d);
    } else {
        const int2 c = *reinterpret_cast<const int2*>(q8 + row * kDim + d);
        const auto two = [&](int w, int i) {
            return pack(static_cast<float>(static_cast<int8_t>(w >> (8 * i))) * (1.0f / kUnit),
                        static_cast<float>(static_cast<int8_t>(w >> (8 * i + 8))) * (1.0f / kUnit));
        };
        return make_uint4(two(c.x, 0), two(c.x, 2), two(c.y, 0), two(c.y, 2));
    }
}

__device__ __forceinline__ float pool_scale(const uint16_t* scales, int64_t row, int part) {
    const float s = row < 0 ? 0.0f : __half2float(__ushort_as_half(scales[row * kParts + part]));
    return math::finite_f32(s) ? s * kUnit : 0.0f;
}

/// A tile's rows over its union for eight query heads of one KV head: a warp a row, with a softmax that follows the
/// largest score so far.
template <bool Int8>
__global__ void __launch_bounds__(256) qsa_union_attn_kernel(Args a) {
    __shared__ Smem s;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, lid = lane & 3;
    const int tile = blockIdx.x, kv = blockIdx.y, per_kv = a.heads / a.kv_heads, head0 = kv * per_kv + blockIdx.z * kHeads;
    const int heads = min(kHeads, (kv + 1) * per_kv - head0);
    const uint8_t* at = a.unions + tile * a.union_stride;
    const int count = reinterpret_cast<const UnionHead*>(at)->count;
    const UnionBlock* blocks = reinterpret_cast<const UnionBlock*>(at + sizeof(UnionHead));
    const int row = tile * kRows + warp;

    // a query is the sum of two halves, and so is a weight below: one half alone costs accuracy on long prompts
    uint32_t q[2][kDim / 16][2];
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        for (int i = tid; i < kRows * kHeads * (kDim / 8); i += 256) {
            const int line = i / (kDim / 8), d = i % (kDim / 8) * 8, r = tile * kRows + line / kHeads, h = line % kHeads;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (r < a.rows && h < heads) {
                const float4* src = reinterpret_cast<const float4*>(a.q + (static_cast<int64_t>(r) * a.heads + head0 + h) * kDim + d);
                float4 x = src[0], y = src[1];
                if (part == 1) {
                    x = make_float4(left(x.x), left(x.y), left(x.z), left(x.w));
                    y = make_float4(left(y.x), left(y.y), left(y.z), left(y.w));
                }
                v = make_uint4(pack(x.x, x.y), pack(x.z, x.w), pack(y.x, y.y), pack(y.z, y.w));
            }
            *reinterpret_cast<uint4*>(s.q + line * kDim + spread(line, d)) = v;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kDim / 16; ++k) {
            const int line = warp * kHeads + (lane & 7);
            load2(q[part][k], shared_at(s.q + line * kDim + spread(line, k * 16 + ((lane >> 3) & 1) * 8)));
        }
        __syncthreads();
    }

    float acc[kDim / 16][4] = {};
    float top[2] = {-INFINITY, -INFINITY}, sum[2] = {0.0f, 0.0f};
    constexpr float kScale = 1.4426950408889634f / 16.0f;   // log2(e) / sqrt(kDim)
    for (int first = 0; first < count; first += kKeys / kCells) {
        if (tid < kKeys / kCells) {
            const UnionBlock b = first + tid < count ? blocks[first + tid] : UnionBlock{0, 0u};
            uint32_t taken = b.rows;
#pragma unroll
            for (int c = 0; c < kCells; ++c) {
                const int cell = b.id * kCells + c;
                const int page = ((b.rows >> (8 * c)) & 0xffu) != 0u ? a.page_table[cell / a.page_size] : -1;
                s.pool_row[tid * kCells + c] = page < 0 ? -1 : (page * a.kv_heads + kv) * a.page_size + cell % a.page_size;
                if (page < 0) taken &= ~(0xffu << (8 * c));
            }
            s.taken[tid] = taken;
        }
        __syncthreads();
        constexpr int kPieces = kKeys * (kDim / 8) / 256;
        uint4 kv_values[2 * kPieces];
#pragma unroll
        for (int p = 0; p < kPieces; ++p) {
            const int i = tid + p * 256, d = i % (kDim / 8) * 8;
            const int64_t r = s.pool_row[i / (kDim / 8)];
            kv_values[2 * p] = pool_values<Int8>(a.k_pool, a.k_q, r, d);
            kv_values[2 * p + 1] = pool_values<Int8>(a.v_pool, a.v_q, r, d);
        }
#pragma unroll
        for (int p = 0; p < kPieces; ++p) {
            const int i = tid + p * 256, line = i / (kDim / 8), to = line * kDim + spread(line, i % (kDim / 8) * 8);
            *reinterpret_cast<uint4*>(s.k + to) = kv_values[2 * p];
            *reinterpret_cast<uint4*>(s.v + to) = kv_values[2 * p + 1];
        }
        if constexpr (Int8) {
            if (tid < kKeys * kParts) {
                const int key = tid / kParts, part = tid % kParts;
                s.k_scale[key][part] = pool_scale(a.k_scale, s.pool_row[key], part);
                s.v_scale[key][part] = pool_scale(a.v_scale, s.pool_row[key], part);
            }
        }
        __syncthreads();
        // a stage with none of this row's cells leaves the row as it is
        if (__any_sync(0xffffffffu, lane < kKeys / kCells && (s.taken[lane & 7] & (0x01010101u << warp)) != 0u)) {
            float score[kKeys / 16][4] = {};
#pragma unroll
            for (int n = 0; n < kKeys / 16; ++n) {
                for (int part = 0; part < kParts; ++part) {
                    float some[4] = {};
#pragma unroll
                    for (int k = part * 4; k < part * 4 + 4; ++k) {
                        uint32_t key[4];
                        const int line = n * 16 + (lane & 15);
                        load4(key, shared_at(s.k + line * kDim + spread(line, k * 16 + (lane >> 4) * 8)));
                        product(some, key, q[0][k]);
                        product(some, key, q[1][k]);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        score[n][j] = Int8 ? fmaf(some[j], s.k_scale[n * 16 + gid + (j / 2) * 8][part], score[n][j]) : score[n][j] + some[j];
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int key = n * 16 + gid + (j / 2) * 8;
                    if ((s.taken[key / kCells] & (1u << (8 * (key % kCells) + warp))) == 0u) score[n][j] = -INFINITY;
                }
            }
            // the columns of a lane are the heads 2 lid and 2 lid + 1
            float now[2], keep[2], part[2] = {0.0f, 0.0f};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float m = max(max(score[0][h], score[0][h + 2]), max(score[1][h], score[1][h + 2]));
#pragma unroll
                for (int off = 4; off <= 16; off <<= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, off));
                const float old = top[h];
                top[h] = max(old, m);
                now[h] = top[h] == -INFINITY ? 0.0f : top[h] * kScale;
                keep[h] = exp2f(fmaf(old, kScale, -now[h]));
            }
            float (&p)[kKeys / 16][4] = score;
#pragma unroll
            for (int n = 0; n < kKeys / 16; ++n) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    p[n][j] = exp2f(fmaf(score[n][j], kScale, -now[j % 2]));
                    part[j % 2] += p[n][j];
                }
            }
            // from the keys' rows to the columns the next product reads, times the values' scales
            uint32_t weight[2][kKeys / 16][2];
            const auto weigh = [&](int n, int of) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int key = n * 16 + gid + (j % 2) * 8;
                    const float scale = Int8 ? s.v_scale[key][of] : 1.0f;
                    const float x = p[n][j % 2 * 2] * scale, y = p[n][j % 2 * 2 + 1] * scale;
                    const uint32_t mine = j < 2 ? pack(x, y) : pack(left(x), left(y));
                    const uint32_t lo = __shfl_sync(0xffffffffu, mine, lid * 8 + gid / 2);
                    const uint32_t hi = __shfl_sync(0xffffffffu, mine, lid * 8 + gid / 2 + 4);
                    weight[j / 2][n][j % 2] = __byte_perm(lo, hi, (gid & 1) != 0 ? 0x7632 : 0x5410);
                }
            };
            sum[0] = fmaf(sum[0], keep[0], part[0]);
            sum[1] = fmaf(sum[1], keep[1], part[1]);
#pragma unroll
            for (int n = 0; n < kDim / 16; ++n) {
                for (int k = 0; k < kKeys / 16; ++k)
                    if (n % 4 == 0 && (Int8 || n == 0)) weigh(k, n / 4);
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[n][j] *= keep[j % 2];
#pragma unroll
                for (int k = 0; k < kKeys / 16; ++k) {
                    uint32_t value[4];
                    const int line = k * 16 + (lane & 7) + (lane >> 4) * 8;
                    load4_turned(value, shared_at(s.v + line * kDim + spread(line, n * 16 + ((lane >> 3) & 1) * 8)));
                    product(acc[n], value, weight[0][k]);
                    product(acc[n], value, weight[1][k]);
                }
            }
        }
        __syncthreads();
    }
    if (row >= a.rows) return;
    float inv[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float l = sum[h];
#pragma unroll
        for (int off = 4; off <= 16; off <<= 1) l += __shfl_xor_sync(0xffffffffu, l, off);
        inv[h] = l > 0.0f ? 1.0f / l : 0.0f;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int h = lid * 2 + j % 2;
        if (h >= heads) continue;
        const int64_t head = static_cast<int64_t>(row) * a.heads + head0 + h;
#pragma unroll
        for (int n = 0; n < kDim / 16; ++n) {
            const int d = n * 16 + gid + (j / 2) * 8;
            const float x = acc[n][j] * inv[j % 2];
            a.attn[head * kDim + d] = x;
            if (a.attn_gated != nullptr) a.attn_gated[head * kDim + d] = x * math::sigmoid(a.q_full[head * 2 * kDim + kDim + d]);
        }
    }
}

constexpr int kFpKeys = 16, kFpGroups = kFpKeys / kCells;   // keys of a stage of the FP32 kernel, and its union blocks

struct FpSmem {
    float k[kFpKeys][kDim], v[kFpKeys][kDim];
    float weight[kRows][kFpKeys][kHeads];
    float keep[kRows][kHeads];   ///< what a stage's new maximum leaves of the sums so far
    int32_t pool_row[kFpKeys];
    uint32_t taken[kFpGroups];
};

/// Sums v[i] over the lanes; lane i gets the sum of v[i].
__device__ __forceinline__ float scatter_sum(float (&v)[32], int lane) {
#pragma unroll
    for (int n = 16; n > 0; n >>= 1) {
        const bool high = (lane & n) != 0;
#pragma unroll
        for (int i = 0; i < n; ++i) {
            const float mine = high ? v[i + n] : v[i], theirs = high ? v[i] : v[i + n];
            v[i] = mine + __shfl_xor_sync(0xffffffffu, theirs, n);
        }
    }
    return v[0];
}

/// qsa_union_attn_kernel without tensor cores.  A warp is a row; a lane has 8 of the 256 dimensions in registers for the
/// row's 8 query heads, their sums too, so a key or a value is read once for 8 products.  A row skips the union blocks it
/// has no cell in.
template <bool Int8>
__global__ void __launch_bounds__(256) qsa_union_fp32_kernel(Args a) {
    __shared__ FpSmem s;
    constexpr int kPairs = kDim / 64;   // a lane's dimensions are 2 lane and 2 lane + 1 of every 64
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, head = lane & 7, cell = lane >> 3;
    const int tile = blockIdx.x, kv = blockIdx.y, per_kv = a.heads / a.kv_heads, head0 = kv * per_kv + blockIdx.z * kHeads;
    const int heads = min(kHeads, (kv + 1) * per_kv - head0);
    const uint8_t* at = a.unions + tile * a.union_stride;
    const int count = reinterpret_cast<const UnionHead*>(at)->count;
    const UnionBlock* blocks = reinterpret_cast<const UnionBlock*>(at + sizeof(UnionHead));
    const int row = tile * kRows + warp;

    float2 q[kHeads][kPairs], acc[kHeads][kPairs];
#pragma unroll
    for (int h = 0; h < kHeads; ++h)
#pragma unroll
        for (int n = 0; n < kPairs; ++n) {
            q[h][n] = acc[h][n] = make_float2(0.0f, 0.0f);
            if (row < a.rows && h < heads)
                q[h][n] = reinterpret_cast<const float2*>(a.q + (static_cast<int64_t>(row) * a.heads + head0 + h) * kDim)[n * 32 + lane];
        }
    float top = -INFINITY, sum = 0.0f;   // of head `head`, this lane's cells
    for (int first = 0; first < count; first += kFpGroups) {
        if (tid < kFpGroups) {
            const UnionBlock b = first + tid < count ? blocks[first + tid] : UnionBlock{0, 0u};
            uint32_t taken = b.rows;
#pragma unroll
            for (int c = 0; c < kCells; ++c) {
                const int id = b.id * kCells + c;
                const int page = ((b.rows >> (8 * c)) & 0xffu) != 0u ? a.page_table[id / a.page_size] : -1;
                s.pool_row[tid * kCells + c] = page < 0 ? -1 : (page * a.kv_heads + kv) * a.page_size + id % a.page_size;
                if (page < 0) taken &= ~(0xffu << (8 * c));
            }
            s.taken[tid] = taken;
        }
        __syncthreads();
#pragma unroll 4
        for (int i = tid; i < kFpKeys * kDim; i += 256) {
            const int key = i / kDim, d = i % kDim;
            const int64_t r = s.pool_row[key];
            if constexpr (Int8) {
                const int64_t part = r * kParts + d / 64;
                const float ks = r < 0 ? 0.0f : __half2float(__ushort_as_half(a.k_scale[part]));
                const float vs = r < 0 ? 0.0f : __half2float(__ushort_as_half(a.v_scale[part]));
                s.k[key][d] = r >= 0 && math::finite_f32(ks) ? static_cast<float>(a.k_q[r * kDim + d]) * ks : 0.0f;
                s.v[key][d] = r >= 0 && math::finite_f32(vs) ? static_cast<float>(a.v_q[r * kDim + d]) * vs : 0.0f;
            } else {
                s.k[key][d] = r < 0 ? 0.0f : __half2float(__ushort_as_half(a.k_pool[r * kDim + d]));
                s.v[key][d] = r < 0 ? 0.0f : __half2float(__ushort_as_half(a.v_pool[r * kDim + d]));
            }
        }
        __syncthreads();
        const uint32_t mine = 0x01010101u << warp;
        uint32_t any = 0u;
#pragma unroll
        for (int g = 0; g < kFpGroups; ++g) any |= s.taken[g] & mine;
        if (any != 0u) {
            float score[kFpGroups];
#pragma unroll 1
            for (int g = 0; g < kFpGroups; ++g) {
                score[g] = -INFINITY;
                if ((s.taken[g] & mine) == 0u) continue;
                float dot[32] = {};
#pragma unroll
                for (int n = 0; n < kPairs; ++n)
#pragma unroll
                    for (int c = 0; c < kCells; ++c) {
                        const float2 k = reinterpret_cast<const float2*>(s.k[g * kCells + c])[n * 32 + lane];
#pragma unroll
                        for (int h = 0; h < kHeads; ++h)
                            dot[c * kHeads + h] = fmaf(k.y, q[h][n].y, fmaf(k.x, q[h][n].x, dot[c * kHeads + h]));
                    }
                const float v = scatter_sum(dot, lane);
                if ((s.taken[g] & (1u << (8 * cell + warp))) != 0u) score[g] = v * (1.0f / 16.0f);   // 1 / sqrt(kDim)
            }
            float m = max(max(score[0], score[1]), max(score[2], score[3]));
            m = max(m, __shfl_xor_sync(0xffffffffu, m, 8));
            m = max(m, __shfl_xor_sync(0xffffffffu, m, 16));
            const float old = top;
            top = max(old, m);
            const float keep = top == old ? 1.0f : math::exp_f32(old - top);
            if (cell == 0) s.keep[warp][head] = keep;
            sum *= keep;
#pragma unroll
            for (int g = 0; g < kFpGroups; ++g) {
                const float p = score[g] == -INFINITY ? 0.0f : math::exp_f32(score[g] - top);
                sum += p;
                s.weight[warp][g * kCells + cell][head] = p;
            }
        }
        __syncthreads();
        if (any != 0u) {
            bool raised = false;
            float keep[kHeads];
#pragma unroll
            for (int h = 0; h < kHeads; ++h) raised |= (keep[h] = s.keep[warp][h]) != 1.0f;
            if (raised)
#pragma unroll
                for (int h = 0; h < kHeads; ++h)
#pragma unroll
                    for (int n = 0; n < kPairs; ++n) acc[h][n].x *= keep[h], acc[h][n].y *= keep[h];
#pragma unroll 1
            for (int g = 0; g < kFpGroups; ++g) {
                if ((s.taken[g] & mine) == 0u) continue;
#pragma unroll
                for (int c = 0; c < kCells; ++c) {
                    float2 w[kHeads / 2], v[kPairs];
#pragma unroll
                    for (int h = 0; h < kHeads / 2; ++h) w[h] = reinterpret_cast<const float2*>(s.weight[warp][g * kCells + c])[h];
#pragma unroll
                    for (int n = 0; n < kPairs; ++n) v[n] = reinterpret_cast<const float2*>(s.v[g * kCells + c])[n * 32 + lane];
#pragma unroll
                    for (int h = 0; h < kHeads; ++h) {
                        const float p = h % 2 == 0 ? w[h / 2].x : w[h / 2].y;
#pragma unroll
                        for (int n = 0; n < kPairs; ++n) {
                            acc[h][n].x = fmaf(p, v[n].x, acc[h][n].x);
                            acc[h][n].y = fmaf(p, v[n].y, acc[h][n].y);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 8);
    sum += __shfl_xor_sync(0xffffffffu, sum, 16);
    if (row >= a.rows) return;
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
        const float l = __shfl_sync(0xffffffffu, sum, h), inv = l > 0.0f ? 1.0f / l : 0.0f;
        if (h >= heads) continue;
        const int64_t at_head = static_cast<int64_t>(row) * a.heads + head0 + h;
#pragma unroll
        for (int n = 0; n < kPairs; ++n) {
            const int d = n * 64 + 2 * lane;
            const float2 x = make_float2(acc[h][n].x * inv, acc[h][n].y * inv);
            *reinterpret_cast<float2*>(a.attn + at_head * kDim + d) = x;
            if (a.attn_gated != nullptr) {
                const float2 gate = *reinterpret_cast<const float2*>(a.q_full + at_head * 2 * kDim + kDim + d);
                *reinterpret_cast<float2*>(a.attn_gated + at_head * kDim + d) =
                    make_float2(x.x * math::sigmoid(gate.x), x.y * math::sigmoid(gate.y));
            }
        }
    }
}

}  // namespace

bool prompt_qsa_ready(const QsaShape& s, int64_t rows) {
    return rows > kFewRows && s.head_dim == kDim && s.n_head % s.n_head_kv == 0;
}

uint64_t prompt_qsa_scratch_bytes(int64_t rows, int64_t cap) {
    return static_cast<uint64_t>((rows + kRows - 1) / kRows * union_bytes(cap));
}

Result prompt_qsa(const QsaAttnPlan& plan, const QsaAttnArgs& args) {
    const QsaShape& s = plan.shape;
    if (args.scratch.data == nullptr || args.scratch.bytes < prompt_qsa_scratch_bytes(args.rows, args.cap))
        return backend::error("qwen4exp extension: qsa_prompt_attn: scratch too small for the unions");
    int device = 0, major = 0, minor = 0;
    cudaError_t e = cudaGetDevice(&device);
    if (e == cudaSuccess) e = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (e == cudaSuccess) e = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    if (e != cudaSuccess) return backend::error(std::string("qwen4exp extension: qsa_prompt_attn: ") + cudaGetErrorString(e));
    const bool tensor_cores = major * 10 + minor >= 75;
    const Args a{args.q, args.q_full, args.ids, args.steps, args.pools.k_pool, args.pools.v_pool, args.pools.k_q, args.pools.v_q,
                 args.pools.k_scale, args.pools.v_scale, args.pools.page_table, static_cast<uint8_t*>(args.scratch.data), args.attn,
                 args.attn_gated, union_bytes(args.cap), static_cast<int>(args.rows), static_cast<int>(s.n_head),
                 static_cast<int>(s.n_head_kv), static_cast<int>(args.cap), static_cast<int>(s.page_size)};
    const cudaStream_t stream = static_cast<cudaStream_t>(args.stream.handle);
    const unsigned tiles = static_cast<unsigned>((args.rows + kRows - 1) / kRows);
    const dim3 grid(tiles, static_cast<unsigned>(s.n_head_kv), static_cast<unsigned>((s.n_head / s.n_head_kv + kHeads - 1) / kHeads));
    qsa_union_kernel<<<tiles, 256, 0, stream>>>(a);
    const bool int8 = plan.kv_mode == QsaKvMode::INT8;
    if (tensor_cores)
        int8 ? qsa_union_attn_kernel<true><<<grid, 256, 0, stream>>>(a) : qsa_union_attn_kernel<false><<<grid, 256, 0, stream>>>(a);
    else
        int8 ? qsa_union_fp32_kernel<true><<<grid, 256, 0, stream>>>(a) : qsa_union_fp32_kernel<false><<<grid, 256, 0, stream>>>(a);
    if (e = cudaGetLastError(); e != cudaSuccess)
        return backend::error(std::string("qwen4exp extension: qsa_prompt_attn: ") + cudaGetErrorString(e));
    return {};
}

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
