// src/oldgpu/gdn_chunk.cu - see gdn_chunk.hpp.
//
// With G_i the sum of the log decays up to token i of a chunk, S the state before it and L_ij = beta_i exp(G_i - G_j) k_i.k_j
// for j < i, the rows of a chunk are
//     Delta = (I + L)^-1 diag(beta) (V - diag(exp G) K S),   out = diag(exp G) Q S + M Delta,   M_ij = exp(G_i - G_j) q_i.k_j (j <= i),
//     S <- exp(G_last) S + K^T diag(exp(G_last - G_i)) Delta.
// gdn_chunk_prepare_kernel makes, per chunk and key head, the q and k rows in FP16 and, per value head, the two 16 x 16
// matrices and the decays; gdn_chunk_solve_kernel carries the FP32 state through the chunks in the accumulators of its
// products.  The chunked form and the state kept in accumulators are those of src/kernels/cuda/gdn_prompt.cu (adapted
// there from Infernix and ninfer, Apache-2.0: see THIRD_PARTY_LICENSES), here with FP16 products of 8 values a step,
// which RTX 20 cards have, and plain copies in place of its pipeline.  As there, the convolution runs inside the kernels
// that read its output (gdn_prepare_kernel's q and k, gdn_chunk_kernel's values at Basalt-Ampere 4aaccf2ab, MIT), with
// the arithmetic of the kernels it replaces here, so the bits are theirs.
#include "oldgpu/gdn_chunk.hpp"

#include "models/qwen4exp/backend_ext_math.cuh"   // the functions of Qwen4's row kernels, whose bits the convolution here keeps
#include "oldgpu/load_kernels.hpp"

#include <cstddef>

#include <cuda_fp16.h>

namespace basalt::oldgpu {
namespace {
namespace math = models::qwen4exp::backend_ext::math;

constexpr int S = 128;      ///< the state size
constexpr int CK = kGdnChunk;
constexpr int DV = 32;      ///< value columns of a block
constexpr int NW = DV / 8;  ///< its warps: a warp has 8 value columns and all 128 keys of the state
constexpr float kMost = 65504.0f;   ///< the largest FP16 value

/// q and k of one key head and chunk, [token][key] with the columns of a token shifted so that eight neighbouring rows
/// reach different banks.
struct alignas(16) QkTile {
    uint16_t q[CK * S];
    uint16_t k[CK * S];
};
/// What a value head needs of a chunk.  The matrices lie as the A operands of their products: frag().
struct alignas(16) Control {
    uint16_t solve[CK * CK];   ///< (I + L)^-1 diag(beta)
    uint16_t mqk[CK * CK];     ///< M
    float prefix[CK];          ///< exp(G_i)
    float suffix[CK];          ///< exp(G_last - G_i)
};
static_assert(sizeof(QkTile) == kGdnChunkQkBytes && sizeof(Control) == kGdnChunkControlBytes, "the sizes the scratch is made for");

__host__ __device__ constexpr int at(int row, int col) { return row * S + (col ^ (row * 8)); }
/// Element (row, col) of a 16 x 16 matrix as the A operand of two m16n8k8 products: lane (row % 8, col % 8 / 2) holds for
/// each half of the columns the pairs of rows row and row + 8.
__host__ __device__ constexpr int frag(int row, int col) { return (((row % 8) * 4 + (col % 8) / 2) * 4 + (col / 8) * 2 + row / 8) * 2 + col % 2; }

__device__ __forceinline__ unsigned shared_address(const void* p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ uint16_t half_of(float v) { return __half_as_ushort(__float2half_rn(fminf(fmaxf(v, -kMost), kMost))); }
__device__ __forceinline__ unsigned halves(float lo, float hi) { return half_of(lo) | (static_cast<unsigned>(half_of(hi)) << 16); }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
/// acc[16 x 8] += A[16 x 16] B[16 x 8]: a[0], a[1] the rows 0-7 and 8-15 of A's first eight columns, a[2], a[3] of the others.
__device__ __forceinline__ void product(float (&acc)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a[2]), "r"(a[3]), "r"(b1));
}
__device__ __forceinline__ void load4(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(shared_address(p)));
}
__device__ __forceinline__ void load4_transposed(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(shared_address(p)));
}
__device__ __forceinline__ void load2(unsigned (&r)[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(shared_address(p)));
}
/// The 8 x 8 transpose of what the warp's lanes hold as pairs: lane (g, t) with X[g][2t], X[g][2t + 1] gets X[2t][g], X[2t + 1][g].
__device__ __forceinline__ unsigned transposed(unsigned pair) {
    unsigned v;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(v) : "r"(pair));
    return v;
}
#else   // cards without the FP16 tensor cores never launch these kernels
__device__ __forceinline__ void product(float (&)[4], const unsigned (&)[4], unsigned, unsigned) {}
__device__ __forceinline__ void load4(unsigned (&)[4], const void*) {}
__device__ __forceinline__ void load4_transposed(unsigned (&)[4], const void*) {}
__device__ __forceinline__ void load2(unsigned (&)[2], const void*) {}
__device__ __forceinline__ unsigned transposed(unsigned pair) { return pair; }
#endif

/// Rows of the 16 tokens x 16 keys from `key` on, as an A operand; lane (g, m) reads row g of matrix m.
__device__ __forceinline__ void tokens_by_keys(const uint16_t* p, int key, int lane, unsigned (&a)[4]) {
    load4(a, p + at((lane & 7) + ((lane >> 3) & 1) * 8, key + (lane >> 4) * 8));
}
/// The same values transposed: 16 keys x 16 tokens.
__device__ __forceinline__ void keys_by_tokens(const uint16_t* p, int key, int lane, unsigned (&a)[4]) {
    load4_transposed(a, p + at((lane & 7) + (lane >> 4) * 8, key + ((lane >> 3) & 1) * 8));
}
/// acc += M x, M a Control matrix and x [16 x 8] as an accumulator: lane (g, t) holds rows g and g + 8 of columns 2t, 2t + 1.
__device__ __forceinline__ void matrix_x(float (&acc)[4], const uint16_t* m, const float (&x)[4], int lane) {
    const uint4 a = *reinterpret_cast<const uint4*>(m + lane * 8);
    const unsigned af[4] = {a.x, a.y, a.z, a.w};
    product(acc, af, transposed(halves(x[0], x[1])), transposed(halves(x[2], x[3])));
}

constexpr int kTaps = 4, kBefore = kTaps - 1;   ///< the convolution's rows, and those of them before a row

/// Row `k` of the three before the first, of channel c of C.
__device__ __forceinline__ float& before_first(float* history, bool by_row, int C, int64_t c, int k) {
    return history[by_row ? static_cast<int64_t>(k) * C + c : c * kBefore + k];
}

/// silu(sum over the taps of w[k] * the row k - 3 before): h holds a channel's rows from three before `row` on.
__device__ __forceinline__ float convolved(const float* h, const float* w) {
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kTaps; ++k) sum = fmaf(h[k], w[k], sum);
    return math::silu(sum);
}

struct PrepareShared {
    QkTile qk;
    float rows[2][CK][S];     ///< q and k convolved, before the norm
    float inv[2][CK];         ///< 1 / the norm of a row
    float gram[2][CK * CK];   ///< K K^T and Q K^T before the decays
    float sum[kGdnMostGroup][CK];      ///< G_i
    float beta[kGdnMostGroup][CK];
    float lower[kGdnMostGroup][CK * CK];
    Control control[kGdnMostGroup];
};

/// Block (chunk, key head) of 256 threads: a thread has a q or k column of the head's 128.
__global__ void __launch_bounds__(256) gdn_chunk_prepare_kernel(GdnChunkArgs a) {
    __shared__ PrepareShared sm;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int HK = a.k_heads, HV = a.v_heads, G = HV / HK, C = (2 * HK + HV) * S;
    const int chunks = (a.rows + CK - 1) / CK, qh = blockIdx.x % HK, chunk = blockIdx.x / HK;
    const int start = chunk * CK, length = min(CK, a.rows - start);
    const int col = tid & (S - 1), which = tid < S ? 0 : 1;
    float own[CK];   // the thread's column of q or k over the chunk, convolved
    {
        const int64_t c = (which == 0 ? 0 : HK * S) + qh * S + col;
        const uint8_t* cw = a.conv + c * a.conv_row_bytes;
        float w[kTaps], h[kBefore + CK];
#pragma unroll
        for (int k = 0; k < kTaps; ++k) w[k] = math::load_elem(cw, a.conv_format, k);
#pragma unroll
        for (int r = 0; r < kBefore + CK; ++r) {
            const int row = start - kBefore + r;
            h[r] = row < 0 ? before_first(a.history, a.history_by_row, C, c, row + kBefore) : row < a.rows ? a.qkv[static_cast<int64_t>(row) * C + c] : 0.0f;
        }
#pragma unroll
        for (int r = 0; r < CK; ++r) sm.rows[which][r][col] = own[r] = r < length ? convolved(h + r, w) : 0.0f;
    }
    __syncthreads();
    // a row's norm over its 128 columns: four columns a lane in order, then the lanes
#pragma unroll
    for (int i = 0; i < 2 * CK / 8; ++i) {
        const int item = warp * (2 * CK / 8) + i;
        const float* base = sm.rows[item / CK][item % CK];
        float part = 0.0f;
        for (int j = lane; j < S; j += 32) part += base[j] * base[j];
        for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xFFFFFFFFu, part, off);
        if (lane == 0) sm.inv[item / CK][item % CK] = math::rsqrt_f32(part + a.eps);
    }
    __syncthreads();
    {
        uint16_t* to = which == 0 ? sm.qk.q : sm.qk.k;
#pragma unroll
        for (int r = 0; r < CK; ++r) to[at(r, col)] = r < length ? half_of(own[r] * sm.inv[which][r]) : 0;
    }
    // the decays of value head qh + HK j: its 16 tokens in lanes 16 j to 16 j + 15 of a warp
    if (tid < CK * G) {
        const int j = tid / CK, i = tid % CK, head = qh + j * HK;
        const int live = min(32, CK * G - 32 * warp);
        const unsigned mask = live == 32 ? 0xffffffffu : (1u << live) - 1u;
        const int64_t off = static_cast<int64_t>(start + i) * (a.gate_step > 0 ? a.gate_step : HV) + head;
        float g = i < length ? math::softplus(a.alpha[off] + a.dt_bias[head]) * a.ssm_a[head] : 0.0f;
        sm.beta[j][i] = i < length ? math::sigmoid(a.beta[off]) : 0.0f;
#pragma unroll
        for (int o = 1; o < CK; o <<= 1) {
            const float before = __shfl_up_sync(mask, g, o, CK);
            if (i >= o) g += before;
        }
        sm.sum[j][i] = g;
        sm.control[j].prefix[i] = math::exp_f32(g);
        sm.control[j].suffix[i] = math::exp_f32(__shfl_sync(mask, g, CK - 1, CK) - g);
    }
    __syncthreads();
    if (tid < 64) {   // K K^T (warp 0) and Q K^T (warp 1)
        const uint16_t* rows = tid < 32 ? sm.qk.k : sm.qk.q;
        float acc[2][4] = {};
#pragma unroll
        for (int key = 0; key < S; key += 16) {
            unsigned af[4];
            tokens_by_keys(rows, key, lane, af);
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                unsigned b[2];
                load2(b, sm.qk.k + at(n * 8 + (lane & 7), key + ((lane >> 3) & 1) * 8));
                product(acc[n], af, b[0], b[1]);
            }
        }
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) sm.gram[warp][(lane / 4 + (i / 2) * 8) * CK + n * 8 + (lane & 3) * 2 + (i & 1)] = acc[n][i];
    }
    __syncthreads();
    for (int e = tid; e < G * CK * CK; e += 256) {
        const int j = e / (CK * CK), r = (e / CK) % CK, c = e % CK;
        // no exponential above the diagonal: the sums can be large negatives
        const float decay = r >= c ? math::exp_f32(sm.sum[j][r] - sm.sum[j][c]) : 0.0f;
        sm.lower[j][r * CK + c] = r > c ? sm.beta[j][r] * sm.gram[0][r * CK + c] * decay : 0.0f;
        sm.control[j].mqk[frag(r, c)] = half_of(r >= c ? sm.gram[1][r * CK + c] * decay : 0.0f);
    }
    __syncthreads();
    if (tid < G * CK) {   // a column of (I + L)^-1 needs its own earlier rows only
        const int j = tid / CK, c = tid % CK;
        const float* lower = sm.lower[j];
        const float scale = sm.beta[j][c];
        float column[CK];
#pragma unroll
        for (int r = 0; r < CK; ++r) {
            float v = r == c ? 1.0f : 0.0f;
#pragma unroll
            for (int i = 0; i < r; ++i) v = fmaf(-lower[r * CK + i], column[i], v);
            column[r] = v;
            sm.control[j].solve[frag(r, c)] = half_of(v * scale);
        }
    }
    __syncthreads();
    constexpr int kControl = static_cast<int>(sizeof(Control) / 16), kQk = static_cast<int>(sizeof(QkTile) / 16);
    Control* controls = reinterpret_cast<Control*>(a.work + static_cast<int64_t>(chunks) * HK * sizeof(QkTile));
    for (int e = tid; e < G * kControl; e += 256) {
        const int j = e / kControl;
        reinterpret_cast<uint4*>(controls + static_cast<int64_t>(qh + j * HK) * chunks + chunk)[e % kControl] =
            reinterpret_cast<const uint4*>(&sm.control[j])[e % kControl];
    }
    uint4* qk = reinterpret_cast<uint4*>(reinterpret_cast<QkTile*>(a.work) + static_cast<int64_t>(qh) * chunks + chunk);
    for (int i = tid; i < kQk; i += 256) qk[i] = reinterpret_cast<const uint4*>(&sm.qk)[i];
}

struct Stage {
    QkTile qk;
    Control control;
    float value[CK * DV];   ///< the block's value columns, convolved
};

/// Block (value head, DV value columns) of NW warps.  A chunk's q, k, control and values lie in one of two stages; the
/// next chunk's are copied before this one's products, so the copies' latency passes beside them.
__global__ void __launch_bounds__(NW * 32) gdn_chunk_solve_kernel(GdnChunkArgs a) {
    __shared__ Stage stage[2];
    __shared__ float taps[DV][kTaps];   // the convolution's weights for the block's columns
    constexpr int MT = S / 16;   // tiles of 16 keys
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane / 4, t = lane & 3;
    const int HK = a.k_heads, HV = a.v_heads, C = (2 * HK + HV) * S;
    const int head = blockIdx.x / (S / DV), first = (blockIdx.x % (S / DV)) * DV, chunks = (a.rows + CK - 1) / CK;
    const QkTile* qk = reinterpret_cast<const QkTile*>(a.work) + static_cast<int64_t>(head % HK) * chunks;
    const Control* controls = reinterpret_cast<const Control*>(a.work + static_cast<int64_t>(chunks) * HK * sizeof(QkTile)) + static_cast<int64_t>(head) * chunks;
    const float* values = a.qkv + (2 * HK + head) * S + first;
    const int64_t channel = (2 * HK + head) * S + first;   // of the block's first column
    for (int i = tid; i < DV * kTaps; i += NW * 32)
        taps[i / kTaps][i % kTaps] = math::load_elem(a.conv + (channel + i / kTaps) * a.conv_row_bytes, a.conv_format, i % kTaps);
    __syncthreads();
    const auto copy = [&](int chunk) {
        Stage& to = stage[chunk & 1];
        constexpr int kHead = static_cast<int>((sizeof(QkTile) + sizeof(Control)) / 16);
        static_assert(offsetof(Stage, control) == sizeof(QkTile) && sizeof(QkTile) % 16 == 0, "q, k and the control are copied as one run");
        const uint4* q = reinterpret_cast<const uint4*>(qk + chunk);
        const uint4* c = reinterpret_cast<const uint4*>(controls + chunk);
        constexpr int kQk = static_cast<int>(sizeof(QkTile) / 16);
        for (int i = tid; i < kHead; i += NW * 32) reinterpret_cast<uint4*>(&to)[i] = i < kQk ? q[i] : c[i - kQk];
        for (int i = tid; i < CK * DV / 4; i += NW * 32) {
            const int row = i / (DV / 4), col = i % (DV / 4) * 4, token = chunk * CK + row;
            float h[4][kTaps];   // four columns' rows from three before the token on
#pragma unroll
            for (int k = 0; k < kTaps; ++k) {
                const int from = token - kBefore + k;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (from >= 0) {
                    if (from < a.rows) v = *reinterpret_cast<const float4*>(values + static_cast<int64_t>(from) * C + col);
                } else {
                    const int k = from + kBefore;
                    v = make_float4(before_first(a.history, a.history_by_row, C, channel + col, k), before_first(a.history, a.history_by_row, C, channel + col + 1, k),
                                    before_first(a.history, a.history_by_row, C, channel + col + 2, k), before_first(a.history, a.history_by_row, C, channel + col + 3, k));
                }
                h[0][k] = v.x, h[1][k] = v.y, h[2][k] = v.z, h[3][k] = v.w;
            }
            *reinterpret_cast<float4*>(to.value + row * DV + col) =
                token < a.rows ? make_float4(convolved(h[0], taps[col]), convolved(h[1], taps[col + 1]), convolved(h[2], taps[col + 2]), convolved(h[3], taps[col + 3]))
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    const size_t row_stride = static_cast<size_t>(HV) * S;   // state[key][value head][value]
    const int col = warp * 8 + t * 2;
    float* own = a.state + head * S + first + col;
    float st[MT][4];   // S[key][value] as accumulators: lane (g, t) holds keys g and g + 8 of a tile, values 2t and 2t + 1
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float2 lo = *reinterpret_cast<const float2*>(own + (m * 16 + g) * row_stride), hi = *reinterpret_cast<const float2*>(own + (m * 16 + g + 8) * row_stride);
        st[m][0] = lo.x, st[m][1] = lo.y, st[m][2] = hi.x, st[m][3] = hi.y;
    }
    const float scale = math::rsqrt_f32(static_cast<float>(S));
    copy(0);
    __syncthreads();
    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) copy(chunk + 1);
        const Stage& sg = stage[chunk & 1];
        const Control& p = sg.control;
        float out[4] = {}, pred[4] = {};
        // K S and Q S, the state rounded to FP16 for them
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            unsigned ka[4], qa[4];
            tokens_by_keys(sg.qk.k, m * 16, lane, ka);
            tokens_by_keys(sg.qk.q, m * 16, lane, qa);
            const unsigned b0 = transposed(halves(st[m][0], st[m][1])), b1 = transposed(halves(st[m][2], st[m][3]));
            product(pred, ka, b0, b1);
            product(out, qa, b0, b1);
        }
        const float2 v0 = *reinterpret_cast<const float2*>(sg.value + g * DV + col), v1 = *reinterpret_cast<const float2*>(sg.value + (g + 8) * DV + col);
        const float pre0 = p.prefix[g], pre1 = p.prefix[g + 8];
        const float r[4] = {v0.x - pre0 * pred[0], v0.y - pre0 * pred[1], v1.x - pre1 * pred[2], v1.y - pre1 * pred[3]};
        float d[4] = {};
        matrix_x(d, p.solve, r, lane);
        out[0] *= pre0, out[1] *= pre0, out[2] *= pre1, out[3] *= pre1;
        matrix_x(out, p.mqk, d, lane);
        {
            const int token = chunk * CK + g;
            float* y = a.y + (static_cast<int64_t>(token) * HV + head) * S + first + col;
            if (token < a.rows) *reinterpret_cast<float2*>(y) = make_float2(out[0] * scale, out[1] * scale);
            if (token + 8 < a.rows) *reinterpret_cast<float2*>(y + static_cast<int64_t>(8) * HV * S) = make_float2(out[2] * scale, out[3] * scale);
        }
        // S = exp(G_last) S + K^T diag(suffix) Delta
        const unsigned d0 = transposed(halves(d[0] * p.suffix[g], d[1] * p.suffix[g]));
        const unsigned d1 = transposed(halves(d[2] * p.suffix[g + 8], d[3] * p.suffix[g + 8]));
        const float decay = p.prefix[CK - 1];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            st[m][0] *= decay, st[m][1] *= decay, st[m][2] *= decay, st[m][3] *= decay;
            unsigned kt[4];
            keys_by_tokens(sg.qk.k, m * 16, lane, kt);
            product(st[m], kt, d0, d1);
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        *reinterpret_cast<float2*>(own + (m * 16 + g) * row_stride) = make_float2(st[m][0], st[m][1]);
        *reinterpret_cast<float2*>(own + (m * 16 + g + 8) * row_stride) = make_float2(st[m][2], st[m][3]);
    }
}

/// A thread a channel: its last three rows, after the kernels that read the ones before.
__global__ void gdn_chunk_history_kernel(const float* qkv, float* history, int rows, int C, bool by_row) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float h[kBefore];
#pragma unroll
    for (int k = 0; k < kBefore; ++k) {
        const int row = rows - kBefore + k;
        h[k] = row < 0 ? before_first(history, by_row, C, c, row + kBefore) : qkv[static_cast<int64_t>(row) * C + c];
    }
#pragma unroll
    for (int k = 0; k < kBefore; ++k) before_first(history, by_row, C, c, k) = h[k];
}

}  // namespace

bool gdn_chunk_covers(int state_size, int k_heads, int v_heads) {
    return state_size == S && k_heads > 0 && v_heads % k_heads == 0 && v_heads / k_heads <= kGdnMostGroup;
}

void gdn_chunk_solve(cudaStream_t stream, const GdnChunkArgs& a) {
    const unsigned chunks = static_cast<unsigned>((a.rows + CK - 1) / CK);
    gdn_chunk_prepare_kernel<<<chunks * static_cast<unsigned>(a.k_heads), 256, 0, stream>>>(a);
    gdn_chunk_solve_kernel<<<static_cast<unsigned>(a.v_heads) * (S / DV), NW * 32, 0, stream>>>(a);
    const int C = (2 * a.k_heads + a.v_heads) * S;
    gdn_chunk_history_kernel<<<static_cast<unsigned>((C + 255) / 256), 256, 0, stream>>>(a.qkv, a.history, a.rows, C, a.history_by_row);
}

void load_gdn_chunk() { oldgpu::load_kernels(gdn_chunk_prepare_kernel, gdn_chunk_solve_kernel, gdn_chunk_history_kernel); }

}  // namespace basalt::oldgpu
