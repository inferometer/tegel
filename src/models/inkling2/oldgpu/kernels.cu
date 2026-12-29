// src/models/inkling2/oldgpu/kernels.cu - see kernels.hpp.
// The depth mix, the controller and the convolution's arithmetic are adapted from PolyStrata
// src/poly/kernels_inkling.cu (MIT; see THIRD_PARTY_LICENSES).
#include "models/inkling2/oldgpu/cells.cuh"
#include "models/inkling2/oldgpu/kernels.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::inkling2::oldgpu {
namespace {

constexpr int WARP = 32;

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, WARP);
    return x;
}
__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o, WARP));
    return x;
}
__device__ __forceinline__ float4 ld4(const float* p, size_t i) { return *reinterpret_cast<const float4*>(p + i); }
// warp_sum's steps from M lanes apart on over a lane's LEN values, of which a lane keeps KEEP in the end: while it has more,
// a step halves them (the lane whose bit M is set keeps the upper half and its partner the lower, each adding the other's
// copy), after that every value takes the step. What a lane keeps has warp_sum's bits (a + b is b + a). The halving is
// Basalt-Ampere's (butterfly_halve in its Inkling kernels).
template <int LEN, int M, int KEEP, int N>
__device__ __forceinline__ void fold(float (&v)[N], int lane) {
    if constexpr (M > 0) {
        if constexpr (LEN > KEEP) {
            const bool up = lane & M;
#pragma unroll
            for (int i = 0; i < LEN / 2; ++i) {
                const float lo = v[i], hi = v[i + LEN / 2];
                v[i] = (up ? hi : lo) + __shfl_xor_sync(0xffffffffu, up ? lo : hi, M, WARP);
            }
            fold<LEN / 2, M / 2, KEEP>(v, lane);
        } else {
#pragma unroll
            for (int i = 0; i < LEN; ++i) v[i] += __shfl_xor_sync(0xffffffffu, v[i], M, WARP);
            fold<LEN, M / 2, KEEP>(v, lane);
        }
    }
}
__device__ __forceinline__ float dot4(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
// The same with its order of rounding written out, so that every card rounds alike.
__device__ __forceinline__ float fdot4(float4 a, float4 b) { return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, a.x * b.x))); }

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("inkling2 ") + what + ": " + cudaGetErrorString(e));
}
unsigned blocks(int64_t n, int per) { return static_cast<unsigned>((n + per - 1) / per); }

// ---- elementwise -----------------------------------------------------------------------------------------------------

__global__ void gate_kernel(float* __restrict__ x, const float* __restrict__ g, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= 1.0f / (1.0f + expf(-g[i]));
}
__global__ void softcap_kernel(float* x, float cap, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i] * (1.0f / cap)) * cap;
}

// ---- norms and clips -------------------------------------------------------------------------------------------------

constexpr int NORM_THREADS = 256;
struct NormArgs {
    Norm c[4];
    int n;
    float eps;
};
__global__ void __launch_bounds__(NORM_THREADS) norm_kernel(NormArgs a) {
    __shared__ float part[NORM_THREADS / WARP];
    const Norm& c = a.c[blockIdx.y];
    const int n = a.n;
    const float* xr = c.x + (size_t) blockIdx.x * n;
    float* yr = c.y + (size_t) blockIdx.x * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += NORM_THREADS) ss += xr[i] * xr[i];
    ss = warp_sum(ss);
    if (threadIdx.x % WARP == 0) part[threadIdx.x / WARP] = ss;
    __syncthreads();
    ss = 0.0f;
#pragma unroll
    for (int k = 0; k < NORM_THREADS / WARP; ++k) ss += part[k];
    const float s = 1.0f / sqrtf(ss / (float) n + a.eps);
    float* const copy = c.copy ? c.copy + (size_t) blockIdx.x * n : nullptr;
    for (int i = threadIdx.x; i < n; i += NORM_THREADS) {
        const float y = xr[i] * s * c.w[i];
        yr[i] = y;
        if (copy) copy[i] = y;
    }
}

// a warp a head
__device__ __forceinline__ void clip_head(const Clip& c, long long pos, int row, int head) {
    const int lane = threadIdx.x % WARP;
    float* xr = c.x + ((size_t) row * c.heads + head) * c.dim;
    const float* sr = c.scale + (size_t) head * c.dim;
    float v[4], ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = lane + k * WARP;
        v[k] = i < c.dim ? xr[i] * sr[i] : 0.0f;
        ss += v[k] * v[k];
    }
    const float norm = sqrtf(warp_sum(ss)) + 1e-6f, f = fminf(c.limit / norm, 1.0f);
    float tau = 1.0f;
    if (c.floor > 0.0f) tau = logf(fmaxf(((float) (pos + row) + 1.0f) * (1.0f / c.floor), 1.0f)) * c.alpha + 1.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = lane + k * WARP;
        if (i < c.dim) xr[i] = v[k] * f * tau;
    }
}

// ---- short convolutions ----------------------------------------------------------------------------------------------

// One channel at one row: the stored taps, the input-dependent ones (lag 0 first), the residual, the scale.
__device__ __forceinline__ float conv_one(float s0, float s1, float s2, float v, const float* wc, const float* tp, float scale) {
    float y = s0 * wc[0];
    y += s1 * wc[1];
    y += s2 * wc[2];
    y += v * wc[3];
    if (tp) {
        y += v * tp[0];
        y += s2 * tp[1];
        y += s1 * tp[2];
        y += s0 * tp[3];
    }
    return (v + y) * scale;
}
__device__ __forceinline__ float past(const float* x, const float* st, int row, int n, int c) {
    return row >= 0 ? x[(size_t) row * n + c] : st[3 + row];
}

// one row writes the state itself: no other thread reads its channel
__global__ void conv_kernel(const float* __restrict__ x, const float* __restrict__ w, float* state, int rows, int n, bool fresh,
                            float scale, float* __restrict__ out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (c >= n) return;
    float* st = state + (size_t) c * 3;
    const float s0 = past(x, st, row - 3, n, c), s1 = past(x, st, row - 2, n, c), s2 = past(x, st, row - 1, n, c), v = x[(size_t) row * n + c];
    const float y = conv_one(s0, s1, s2, v, w + 4 * (size_t) c, nullptr, scale);
    float* o = out + (size_t) row * n + c;
    *o = fresh ? y : __fadd_rn(*o, y);
    if (rows == 1) st[0] = s1, st[1] = s2, st[2] = v;
}
__global__ void conv_state_kernel(const float* __restrict__ x, float* __restrict__ state, int rows, int n) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    float* st = state + (size_t) c * 3;
    const float a = past(x, st, rows - 3, n, c), b = past(x, st, rows - 2, n, c), d = past(x, st, rows - 1, n, c);
    st[0] = a, st[1] = b, st[2] = d;
}
void conv_state(const float* x, float* state, int rows, int n, cudaStream_t st) {
    if (rows > 1) conv_state_kernel<<<blocks(n, 256), 256, 0, st>>>(x, state, rows, n);
}

struct KvArgs {
    KvStore s;
    uint8_t* cache[2];
    Kv kv;
    long long pos;
    int kv_heads, ring, rows;
    Clip clip[2];
};
constexpr int CLIP_HEADS = kHeadDim / WARP;   // of a block
// A block a key/value head of a row (y), first the keys', then the values', a thread a value; behind them the clips'.
__global__ void __launch_bounds__(kHeadDim) kv_kernel(KvArgs a) {
    __shared__ float part[kHeadDim / WARP], most[kHeadDim / WARP];
    const int g = blockIdx.x % a.kv_heads, which = blockIdx.x / a.kv_heads, row = blockIdx.y, d = threadIdx.x, lane = d % WARP;
    if (which > 1) {
        int head = (blockIdx.x - 2 * a.kv_heads) * CLIP_HEADS + d / WARP, k = 0;
        const int first = (a.clip[0].heads + CLIP_HEADS - 1) / CLIP_HEADS * CLIP_HEADS;
        if (head >= first) head -= first, k = 1;
        if (head < a.clip[k].heads) clip_head(a.clip[k], a.pos, row, head);
        return;
    }
    const int n = a.kv_heads * kHeadDim, c = g * kHeadDim + d;
    const float* x = which ? a.s.v : a.s.k;
    const float* taps = which ? a.s.v_taps : a.s.k_taps;
    float* st = (which ? a.s.v_state : a.s.k_state) + (size_t) c * 3;
    const float s0 = past(x, st, row - 3, n, c), s1 = past(x, st, row - 2, n, c), s2 = past(x, st, row - 1, n, c), v = x[(size_t) row * n + c];
    const float y = conv_one(s0, s1, s2, v, (which ? a.s.v_conv : a.s.k_conv) + 4 * (size_t) c,
                             taps ? taps + ((size_t) row * a.kv_heads + g) * 4 : nullptr, taps ? 1.0f / 3.0f : 1.0f / sqrtf(5.0f));
    if (a.rows == 1) st[0] = s1, st[1] = s2, st[2] = v;
    const float own = warp_sum(y * y);
    if (lane == 0) part[d / WARP] = own;
    __syncthreads();
    const float ss = part[0] + part[1] + part[2] + part[3];
    const float val = which ? y * (1.0f / sqrtf(ss / (float) kHeadDim + a.s.eps)) : y * fminf(a.s.limit / (sqrtf(ss) + 1e-6f), 1.0f);
    const long long p = a.pos + row;
    const size_t cell = a.ring > 0 ? p % a.ring : p;
    if (a.kv == Kv::Fp16) {
        reinterpret_cast<half*>(a.cache[which])[cell * n + c] = __float2half(val);
        return;
    }
    const float mine = warp_max(fabsf(val));
    if (lane == 0) most[d / WARP] = mine;
    __syncthreads();
    float top = 0.0f;
#pragma unroll
    for (int w = 0; w < kKvGroup / WARP; ++w) top = fmaxf(top, most[d / kKvGroup * (kKvGroup / WARP) + w]);
    const half scale = __float2half(top / 127.0f);
    const float s = __half2float(scale);
    uint8_t* to = const_cast<uint8_t*>(Int8Cells::head(a.cache[which], cell, a.kv_heads, g));
    reinterpret_cast<int8_t*>(to)[d] = (int8_t) (s > 0.0f ? max(-127, min(127, __float2int_rn(val / s))) : 0);
    if (d % kKvGroup == 0) Int8Cells::scales(to)[d / kKvGroup] = scale;
}

// ---- the depth mix ---------------------------------------------------------------------------------------------------

constexpr int MIX_THREADS = 768;   // a thread holds four values of every state
struct MixArgs {
    Mix m[2];
    int rows, n;
    float eps, norm_eps;
};
// The convolution's outputs of a thread's four channels at `row`, stored too.
__device__ __forceinline__ float4 conv_four(const Conv& c, int rows, int n, int row, int i4) {
    const float scale = 1.0f / sqrtf(5.0f);
    float y[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int ch = i4 + k;
        float* st = c.state + (size_t) ch * 3;
        const float s0 = past(c.x, st, row - 3, n, ch), s1 = past(c.x, st, row - 2, n, ch), s2 = past(c.x, st, row - 1, n, ch), v = c.x[(size_t) row * n + ch];
        float* o = c.out + (size_t) row * n + ch;
        y[k] = conv_one(s0, s1, s2, v, c.w + 4 * (size_t) ch, nullptr, scale);
        if (!c.fresh) y[k] = __fadd_rn(*o, y[k]);
        *o = y[k];
        if (rows == 1) st[0] = s1, st[1] = s2, st[2] = v;
    }
    return make_float4(y[0], y[1], y[2], y[3]);
}
// A block a row (x) of a mix (y): every state's sum of squares and its products with the queries at once, the softmaxes, the
// outputs, their norms. NS: the most states of a mix.
template <int NS>
__global__ void __launch_bounds__(MIX_THREADS) mix_kernel(MixArgs a) {
    constexpr int SUMS = NS * 5;
    __shared__ float part[MIX_THREADS / WARP][SUMS], tot[SUMS], wts[4][NS];
    const Mix& m = a.m[blockIdx.y];
    const int n = a.n;
    const size_t at = (size_t) blockIdx.x * n;
    const int i = threadIdx.x, lane = i % WARP, nq = m.n_query, ns = m.n_state;
    const bool own = 4 * i < n;
    float4 xs[NS];
    float acc[SUMS];
#pragma unroll
    for (int j = 0; j < SUMS; ++j) acc[j] = 0.0f;
    if (own) {
        float4 qv[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) qv[q] = q < nq ? ld4(m.query + (size_t) q * n, 4 * i) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int k = 0; k < NS; ++k) {
            if (k >= ns) break;
            xs[k] = m.conv.x && k == ns - 1 ? conv_four(m.conv, a.rows, n, blockIdx.x, 4 * i) : ld4(m.state[k] + at, 4 * i);
            acc[k * 5] = dot4(xs[k], xs[k]);
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[k * 5 + 1 + q] = dot4(xs[k], qv[q]);
        }
    }
#pragma unroll
    for (int j = 0; j < SUMS; ++j) {
        const float v = warp_sum(acc[j]);
        if (lane == 0) part[i / WARP][j] = v;
    }
    __syncthreads();
    if (i < SUMS) {
        float v = 0.0f;
        for (int w = 0; w < (int) blockDim.x / WARP; ++w) v += part[w][i];
        tot[i] = v;
    }
    __syncthreads();
    if (i < nq) {
        float sc[NS], inv[NS], mx = -INFINITY, sum = 0.0f;
#pragma unroll
        for (int k = 0; k < NS; ++k) {
            if (k >= ns) break;
            inv[k] = 1.0f / sqrtf(tot[k * 5] / (float) n + a.eps);
            sc[k] = tot[k * 5 + 1 + i] * inv[k] / sqrtf((float) n);
            mx = fmaxf(mx, sc[k]);
        }
#pragma unroll
        for (int k = 0; k < NS; ++k) {
            if (k >= ns) break;
            sum += (sc[k] = expf(sc[k] - mx));
        }
#pragma unroll
        for (int k = 0; k < NS; ++k) {
            if (k >= ns) break;
            wts[i][k] = sc[k] / sum * inv[k];
        }
    }
    __syncthreads();
    float4 y[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        y[q] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q >= nq || !own) continue;
#pragma unroll
        for (int k = 0; k < NS; ++k) {
            if (k >= ns) break;
            const float w = wts[q][k];
            y[q].x += w * xs[k].x, y[q].y += w * xs[k].y, y[q].z += w * xs[k].z, y[q].w += w * xs[k].w;
        }
    }
    if (m.norm[0]) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float v = warp_sum(dot4(y[q], y[q]));
            if (lane == 0) part[i / WARP][q] = v;
        }
        __syncthreads();
    }
    if (!own) return;
    for (int q = 0; q < nq; ++q) {
        float4 o = y[q];
        if (m.norm[q]) {
            float ss = 0.0f;
            for (int w = 0; w < (int) blockDim.x / WARP; ++w) ss += part[w][q];
            const float s = 1.0f / sqrtf(ss / (float) n + a.norm_eps);
            const float4 w = ld4(m.norm[q], 4 * i);
            o = make_float4(o.x * s * w.x, o.y * s * w.y, o.z * s * w.z, o.w * s * w.w);
        }
        *reinterpret_cast<float4*>(m.out[q] + at + 4 * i) = o;
        if (q == 0 && m.copy) *reinterpret_cast<float4*>(m.copy + at + 4 * i) = o;
    }
}

// ---- the controllers -------------------------------------------------------------------------------------------------

constexpr int CTRL_ROWS = 4, CTRL_THREADS = 256, CTRL_OUT = 32, CTRL_RANK = 64;
// The up product of many rows: outputs a block, rows a block, rows of a group, and the fewest rows it takes. From times of
// 512 rows on a GTX 1080, an RTX 2070 SUPER and an RTX 3070 with the same bits: a block that reads its weights for 4 rows is
// slower than a warp an output, for 8 rows equal, for 16 faster, for 64 about twice as fast, and past 128 rows little is left.
constexpr int UP_OUT = 64, UP_ROWS = 128, UP_GROUP = 32, UP_MIN = 16;
constexpr int WARP_STEPS = 5;   // of warp_sum(); the last four join sums of 2, 4, 8 and 16 lanes
constexpr int DOWN_WIDE = 32;   // rows from which a warp of the down product takes eight of them
struct CtrlArgs {
    Control c[4];
    int n, rank, rows;
    float eps;
    float* work;
};
// The down product in tiles: a warp has R rows (z) and O outputs of controller y, all of a row's values. A lane takes every
// 32nd four of a row in the row's order, the warp adds its lanes as warp_sum does, and that twice: for the first half of a
// lane's fours and for the second, whose sums are added last. A row's bits do not depend on R, on O, on H (the fours a
// lane loads at once), on the rows beside it or on the card.
template <int R, int O, int H>
__global__ void __launch_bounds__(CTRL_THREADS) ctrl_down_kernel(CtrlArgs a) {
    constexpr int kPairs = R * O, kDots = 2 * kPairs, kNorms = 2 * R;
    static_assert(kPairs == 1 || kPairs == 16 || kPairs == 32, "a lane ends with one row and output, or a pair of lanes does");
    const Control& c = a.c[blockIdx.y];
    const int lane = threadIdx.x % WARP, n = a.n, steps = (n / 4 + WARP - 1) / WARP;
    const int o0 = (blockIdx.x * (CTRL_THREADS / WARP) + threadIdx.x / WARP) * O, r0 = blockIdx.z * R;
    if (o0 >= a.rank) return;
    float dot[2] = {0.0f, 0.0f}, sq[2] = {0.0f, 0.0f};
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        const int end = part == 0 ? (steps + 1) / 2 : steps;
        float v[kDots], q[kNorms];   // [row, output, half] and [row, half]
#pragma unroll
        for (int i = 0; i < kDots; ++i) v[i] = 0.0f;
#pragma unroll
        for (int i = 0; i < kNorms; ++i) q[i] = 0.0f;
        for (int k = part == 0 ? 0 : (steps + 1) / 2; k < end; k += H) {
            float4 x[H][R], y[H][R], wl[H][O], wm[H][O];
#pragma unroll
            for (int p = 0; p < H; ++p) {
                const int i = 4 * (lane + WARP * (k + p));
                if (k + p >= end || i >= n) break;
#pragma unroll
                for (int t = 0; t < R; ++t) {
                    const bool live = r0 + t < a.rows;
                    x[p][t] = live ? ld4(c.cur, (size_t) (r0 + t) * n + i) : make_float4(0.f, 0.f, 0.f, 0.f);
                    y[p][t] = live ? ld4(c.msg, (size_t) (r0 + t) * n + i) : make_float4(0.f, 0.f, 0.f, 0.f);
                }
#pragma unroll
                for (int g = 0; g < O; ++g) {
                    const float* wr = c.down + (size_t) min(o0 + g, a.rank - 1) * 2 * n;
                    wl[p][g] = ld4(wr, i), wm[p][g] = ld4(wr, (size_t) n + i);
                }
            }
#pragma unroll
            for (int p = 0; p < H; ++p) {
                if (k + p >= end || 4 * (lane + WARP * (k + p)) >= n) break;
#pragma unroll
                for (int t = 0; t < R; ++t) {
                    q[2 * t] += fdot4(x[p][t], x[p][t]), q[2 * t + 1] += fdot4(y[p][t], y[p][t]);
#pragma unroll
                    for (int g = 0; g < O; ++g) v[2 * (t * O + g)] += fdot4(wl[p][g], x[p][t]), v[2 * (t * O + g) + 1] += fdot4(wm[p][g], y[p][t]);
                }
            }
        }
        fold<kDots, WARP / 2, 2>(v, lane);
        fold<kNorms, WARP / 2, 2>(q, lane);
        dot[0] += v[0], dot[1] += v[1], sq[0] += q[0], sq[1] += q[1];
    }
    // the lane's row and output are its bits from the highest down, as the steps halved
    const int at = kPairs == 32 ? lane : kPairs == 16 ? lane >> 1 : 0, t = at / O, g = at % O;
    if ((kPairs == 16 && (lane & 1)) || (kPairs == 1 && lane) || r0 + t >= a.rows || o0 + g >= a.rank) return;
    a.work[((size_t) blockIdx.y * a.rows + r0 + t) * a.rank + o0 + g] =
        dot[0] * (1.0f / sqrtf(sq[0] / (float) n + a.eps)) + dot[1] * (1.0f / sqrtf(sq[1] / (float) n + a.eps));
}
// CTRL_OUT outputs of controller y for four rows (z): a warp four of them, a lane two of the rank's values.
__global__ void __launch_bounds__(CTRL_THREADS) ctrl_up_few_kernel(CtrlArgs a) {
    __shared__ float r[CTRL_ROWS][CTRL_RANK];
    const Control& c = a.c[blockIdx.y];
    const int r0 = blockIdx.z * CTRL_ROWS, n = a.n, rows = min(CTRL_ROWS, a.rows - r0), rank = a.rank;
    const int lane = threadIdx.x % WARP, warp = threadIdx.x / WARP;
    for (int i = threadIdx.x; i < CTRL_ROWS * CTRL_RANK; i += CTRL_THREADS) {
        const int t = i / CTRL_RANK, j = i % CTRL_RANK;
        r[t][j] = t < rows && j < rank ? a.work[((size_t) blockIdx.y * a.rows + r0 + t) * rank + j] : 0.0f;
    }
    __syncthreads();
    constexpr int PER = CTRL_OUT / (CTRL_THREADS / WARP);
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int o = blockIdx.x * CTRL_OUT + warp * PER + j;
        if (o >= n) break;
        const float *gw = c.gain + (size_t) o * rank, *fw = c.forget + (size_t) o * rank;
        const bool l0 = lane < rank, l1 = lane + WARP < rank;
        const float g0 = l0 ? gw[lane] : 0.0f, g1 = l1 ? gw[lane + WARP] : 0.0f, f0 = l0 ? fw[lane] : 0.0f, f1 = l1 ? fw[lane + WARP] : 0.0f;
#pragma unroll
        for (int t = 0; t < CTRL_ROWS; ++t) {
            if (t >= rows) break;
            const float g = warp_sum(g0 * r[t][lane] + g1 * r[t][lane + WARP]), f = warp_sum(f0 * r[t][lane] + f1 * r[t][lane + WARP]);
            if (lane != t) continue;
            const size_t i = (size_t) (r0 + t) * n + o;
            const float x = c.cur[i];
            c.out[i] = (x - tanhf(f) * x) + tanhf(g) * c.msg[i];
        }
    }
}

// UP_OUT outputs of controller y for UP_ROWS rows (z): the block's weights lie in shared memory by columns and stay there
// while its rows pass, UP_GROUP at a time; a thread has an output and every fourth row of a group. Its two sums over the
// rank add in the order of the kernel above, where a warp has an output: lane l multiplies the rank's values l and l + 32,
// and the lanes' sums are added 16, 8, 4, 2 and 1 lanes apart. A thread walks the lanes so that each sum meets its partner
// at once: the bits are the same, and kernels_parity holds a hash of them.
__global__ void __launch_bounds__(CTRL_THREADS) ctrl_up_kernel(CtrlArgs a) {
    static_assert(CTRL_RANK == 2 * WARP && CTRL_THREADS == UP_OUT * CTRL_ROWS && UP_GROUP % CTRL_ROWS == 0, "two values a lane, four rows at a time");
    __shared__ float r[UP_GROUP][CTRL_RANK];
    __shared__ float gain[CTRL_RANK][UP_OUT], forget[CTRL_RANK][UP_OUT];
    const Control& c = a.c[blockIdx.y];
    const int n = a.n, rank = a.rank, o0 = blockIdx.x * UP_OUT;
    const int first = blockIdx.z * UP_ROWS, last = min(first + UP_ROWS, a.rows);
    for (int i = threadIdx.x; i < UP_OUT * CTRL_RANK; i += CTRL_THREADS) {
        const int o = o0 + i / CTRL_RANK, j = i % CTRL_RANK;
        const bool live = o < n && j < rank;
        gain[j][i / CTRL_RANK] = live ? c.gain[(size_t) o * rank + j] : 0.0f;
        forget[j][i / CTRL_RANK] = live ? c.forget[(size_t) o * rank + j] : 0.0f;
    }
    const int at = threadIdx.x % UP_OUT, o = o0 + at;
    for (int r0 = first; r0 < last; r0 += UP_GROUP) {
        const int rows = min(UP_GROUP, last - r0);
        __syncthreads();   // the group before is done with r[]
        for (int i = threadIdx.x; i < UP_GROUP * CTRL_RANK; i += CTRL_THREADS) {
            const int t = i / CTRL_RANK, j = i % CTRL_RANK;
            r[t][j] = t < rows && j < rank ? a.work[((size_t) blockIdx.y * a.rows + r0 + t) * rank + j] : 0.0f;
        }
        __syncthreads();
        if (o >= n) continue;
        for (int t = threadIdx.x / UP_OUT; t < rows; t += CTRL_ROWS) {
            float g[WARP_STEPS], f[WARP_STEPS];   // sums that wait for their partners, by the lanes they hold
#pragma unroll
            for (int k = 0; k < WARP / 2; ++k) {
                // the lane of step k: the warp's last additions join neighbours, so the lanes come with their bits turned round
                const int l = (k & 1) << 3 | (k & 2) << 1 | (k & 4) >> 1 | (k & 8) >> 3, m = l + WARP / 2;
                const float u0 = r[t][l], u1 = r[t][l + WARP], u2 = r[t][m], u3 = r[t][m + WARP];
                // lane l and the lane 16 on, each as the warp's lane writes its sum
                const float ga = gain[l][at] * u0 + gain[l + WARP][at] * u1, gb = gain[m][at] * u2 + gain[m + WARP][at] * u3;
                const float fa = forget[l][at] * u0 + forget[l + WARP][at] * u1, fb = forget[m][at] * u2 + forget[m + WARP][at] * u3;
                float gs = ga + gb, fs = fa + fb;
                int level = 0;
#pragma unroll
                for (; (k >> level & 1) != 0; ++level) gs += g[level], fs += f[level];
                g[level] = gs, f[level] = fs;
            }
            const size_t i = (size_t) (r0 + t) * n + o;
            const float x = c.cur[i];
            c.out[i] = (x - tanhf(f[WARP_STEPS - 1]) * x) + tanhf(g[WARP_STEPS - 1]) * c.msg[i];
        }
    }
}

// a warp an output, for four rows (y)
constexpr int F32_WARPS = 4, F32_WIDE = 32;   // rows from which a warp takes a tile of them
__global__ void f32_kernel(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_in, int n_out, int total) {
    const int lane = threadIdx.x % WARP, o = blockIdx.x * F32_WARPS + threadIdx.x / WARP, r0 = blockIdx.y * CTRL_ROWS;
    const int rows = min(CTRL_ROWS, total - r0);
    if (o >= n_out) return;
    float acc[CTRL_ROWS] = {0.f, 0.f, 0.f, 0.f};
    for (int i = 4 * lane; i < n_in; i += 4 * WARP) {
        const float4 wv = ld4(w + (size_t) o * n_in, i);
#pragma unroll
        for (int t = 0; t < CTRL_ROWS; ++t)
            if (t < rows) acc[t] += dot4(wv, ld4(x, (size_t) (r0 + t) * n_in + i));
    }
#pragma unroll
    for (int t = 0; t < CTRL_ROWS; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0 && t < rows) y[(size_t) (r0 + t) * n_out + o] = v;
    }
}
// The same sums for a chunk: a warp has R rows and O outputs, the rows are read once for the O of them, and the lanes' sums
// are folded. The bits are f32_kernel's.
template <int R, int O>
__global__ void __launch_bounds__(F32_WARPS * WARP) f32_tile_kernel(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_in,
                                                                    int n_out, int total) {
    static_assert(R * O == WARP, "a lane ends with one row and output");
    const int lane = threadIdx.x % WARP, o0 = (blockIdx.x * F32_WARPS + threadIdx.x / WARP) * O, r0 = blockIdx.y * R;
    if (o0 >= n_out) return;
    float acc[R * O];
#pragma unroll
    for (int i = 0; i < R * O; ++i) acc[i] = 0.0f;
    for (int i = 4 * lane; i < n_in; i += 4 * WARP) {
        float4 xv[R];
#pragma unroll
        for (int t = 0; t < R; ++t) xv[t] = r0 + t < total ? ld4(x, (size_t) (r0 + t) * n_in + i) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int g = 0; g < O; ++g) {
            const float4 wv = ld4(w + (size_t) min(o0 + g, n_out - 1) * n_in, i);
#pragma unroll
            for (int t = 0; t < R; ++t) acc[t * O + g] += dot4(wv, xv[t]);
        }
    }
    fold<R * O, WARP / 2, 1>(acc, lane);
    const int t = lane / O, g = lane % O;   // the lane's bits from the highest down, as the steps halved
    if (r0 + t < total && o0 + g < n_out) y[(size_t) (r0 + t) * n_out + o0 + g] = acc[0];
}

}  // namespace

void gate_rows(float* x, const float* gate, int64_t n, cudaStream_t st) {
    gate_kernel<<<blocks(n, 256), 256, 0, st>>>(x, gate, n);
    check("gate");
}
void softcap(float* x, float cap, int64_t n, cudaStream_t st) {
    softcap_kernel<<<blocks(n, 256), 256, 0, st>>>(x, cap, n);
    check("softcap");
}
void norm_rows(const Norm* c, int count, int rows, int n, float eps, cudaStream_t st) {
    if (count < 1 || count > 4) throw std::runtime_error("inkling2 norm: one to four at once");
    NormArgs a{};
    for (int k = 0; k < count; ++k) a.c[k] = c[k];
    a.n = n, a.eps = eps;
    norm_kernel<<<dim3(rows, count), NORM_THREADS, 0, st>>>(a);
    check("norm");
}
void store_kv(const KvStore& s, const Attend& to, const Clip (&clips)[2], int64_t pos, int rows, cudaStream_t st) {
    KvArgs a{};
    a.s = s, a.pos = pos, a.kv_heads = to.kv_heads, a.ring = to.ring, a.rows = rows;
    a.cache[0] = const_cast<uint8_t*>(to.k), a.cache[1] = const_cast<uint8_t*>(to.v), a.kv = to.kv;
    unsigned heads = 2 * static_cast<unsigned>(to.kv_heads);
    for (int k = 0; k < 2; ++k) {
        if (clips[k].dim > kHeadDim) throw std::runtime_error("inkling2 clip: a wider head than a key's");
        a.clip[k] = clips[k];
        heads += blocks(clips[k].heads, CLIP_HEADS);
    }
    kv_kernel<<<dim3(heads, rows), kHeadDim, 0, st>>>(a);
    conv_state(s.k, s.k_state, rows, to.kv_heads * kHeadDim, st);
    conv_state(s.v, s.v_state, rows, to.kv_heads * kHeadDim, st);
    check("keys and values");
}
void conv_rows(const Conv& c, int rows, int n, cudaStream_t st) {
    conv_kernel<<<dim3(blocks(n, 256), rows), 256, 0, st>>>(c.x, c.w, c.state, rows, n, c.fresh, 1.0f / sqrtf(5.0f), c.out);
    conv_state(c.x, c.state, rows, n, st);
    check("convolution");
}
void mix_rows(const Mix* m, int count, int rows, int n, float eps, float norm_eps, cudaStream_t st) {
    const int threads = (n / 4 + WARP - 1) / WARP * WARP;
    if (n % 4 != 0 || threads > MIX_THREADS || threads < 5 * kMaxStates || count < 1 || count > 2) throw std::runtime_error("inkling2 mix: not the model's shape");
    MixArgs a{};
    int most = 0;
    for (int k = 0; k < count; ++k) {
        if (m[k].n_query > 4 || m[k].n_state < 1 || m[k].n_state > kMaxStates) throw std::runtime_error("inkling2 mix: more queries or states than it takes");
        a.m[k] = m[k], most = std::max(most, m[k].n_state);
    }
    a.rows = rows, a.n = n, a.eps = eps, a.norm_eps = norm_eps;
    const dim3 g(rows, count);
    if (most <= 2) mix_kernel<2><<<g, threads, 0, st>>>(a);
    else if (most == 3) mix_kernel<3><<<g, threads, 0, st>>>(a);
    else if (most == 4) mix_kernel<4><<<g, threads, 0, st>>>(a);
    else mix_kernel<kMaxStates><<<g, threads, 0, st>>>(a);
    for (int k = 0; k < count; ++k)
        if (m[k].conv.x) conv_state(m[k].conv.x, m[k].conv.state, rows, n, st);
    check("mix");
}
void control_rows(const Control* c, int count, int rows, int n, int rank, float eps, float* work, cudaStream_t st) {
    if (count < 1 || count > 4 || rank > CTRL_RANK || n % 4 != 0) throw std::runtime_error("inkling2 control: not the model's shape");
    CtrlArgs a{};
    for (int k = 0; k < count; ++k) a.c[k] = c[k];
    a.n = n, a.rank = rank, a.rows = rows, a.eps = eps, a.work = work;
    // a warp's tile by the rows there are: one output of one row for a written token, whose fours load three at once
    const int warps = CTRL_THREADS / WARP;
    if (rows <= CTRL_ROWS) ctrl_down_kernel<1, 1, 3><<<dim3(blocks(rank, warps), count, rows), CTRL_THREADS, 0, st>>>(a);
    else if (rows < DOWN_WIDE) ctrl_down_kernel<4, 4, 1><<<dim3(blocks(rank, 4 * warps), count, blocks(rows, 4)), CTRL_THREADS, 0, st>>>(a);
    else ctrl_down_kernel<8, 4, 1><<<dim3(blocks(rank, 4 * warps), count, blocks(rows, 8)), CTRL_THREADS, 0, st>>>(a);
    if (rows < UP_MIN) ctrl_up_few_kernel<<<dim3(blocks(n, CTRL_OUT), count, blocks(rows, CTRL_ROWS)), CTRL_THREADS, 0, st>>>(a);
    else ctrl_up_kernel<<<dim3(blocks(n, UP_OUT), count, blocks(rows, UP_ROWS)), CTRL_THREADS, 0, st>>>(a);
    check("control");
}
void f32_rows(const float* w, const float* x, float* y, int n_in, int n_out, int rows, cudaStream_t st) {
    if (n_in % 4 != 0) throw std::runtime_error("inkling2 product: an odd width");
    if (rows < F32_WIDE) f32_kernel<<<dim3(blocks(n_out, F32_WARPS), blocks(rows, CTRL_ROWS)), F32_WARPS * WARP, 0, st>>>(w, x, y, n_in, n_out, rows);
    else f32_tile_kernel<8, 4><<<dim3(blocks(n_out, 4 * F32_WARPS), blocks(rows, 8)), F32_WARPS * WARP, 0, st>>>(w, x, y, n_in, n_out, rows);
    check("product");
}

}  // namespace basalt::models::inkling2::oldgpu
