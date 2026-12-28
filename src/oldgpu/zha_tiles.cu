// src/oldgpu/zha_tiles.cu - a prompt's rows through the index, a tile of kTile rows of a key/value head's queries a block: on
// FP16 tensor cores, or in plain arithmetic with the same roundings on cards without them.
// Adapted from zha_score_kernel, zha_exact_kernel and zha_tail_mma_kernel of PolyStrata #336 by CrownedSilverFox, and from
// their forms without tensor cores in the PR's AMD port (zha.cuh). New: tiles that begin at multiples of kTile, chunks read
// from the bits of a choice, and two products of eight on every card, so that all round alike.
#include "oldgpu/zha.cuh"

#include <algorithm>

namespace basalt::oldgpu::zha {
namespace {

constexpr int kLd = kDim + 8;              ///< of the staged rows: eight neighbouring ones reach different banks
constexpr int kStep = kChunk / kRefs;      ///< chunks whose summaries are staged at once
constexpr int kWindow = 1024;              ///< chunks listed at once
constexpr float kLog2E = 1.4426950408889634f, kLn2 = 0.6931471805599453f;

__device__ __forceinline__ uint32_t pack(float low, float high) {
    const __half2 h = __floats2half2_rn(low, high);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Below sm_75 these are empty, and the kernels over them are never launched.
__device__ __forceinline__ void load4(uint32_t (&r)[4], const __half* p) {
#if __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(p))));
#endif
}
__device__ __forceinline__ void load4_turned(uint32_t (&r)[4], const __half* p) {
#if __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(p))));
#endif
}
/// c [16][8] += a [16][16] b [16][8].
__device__ __forceinline__ void product(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}

typedef __half Staged[kChunk][kLd];

/// Eight values of row `row` of 4-bit codes from value `d` on, as they are staged.
__device__ __forceinline__ void put4(__half* to, const uint8_t* codes, const uint16_t* scales, size_t row, int d) {
    const uint32_t w = *reinterpret_cast<const uint32_t*>(codes + row * kCodes + d / 2);
    const float s = half_of(scales[row * kScales + d / 32]);
    uint4 out;
    out.x = pack(code4(w, 0) * s, code4(w, 1) * s), out.y = pack(code4(w, 2) * s, code4(w, 3) * s);
    out.z = pack(code4(w, 4) * s, code4(w, 5) * s), out.w = pack(code4(w, 6) * s, code4(w, 7) * s);
    *reinterpret_cast<uint4*>(to) = out;
}
__device__ __forceinline__ void put8(__half* to, const int8_t* codes, const uint16_t* scales, size_t row, int d) {
    const uint2 w = *reinterpret_cast<const uint2*>(codes + row * kDim + d);
    const float s = half_of(scales[row * kScales + d / 32]);
    uint4 out;
    out.x = pack(code8(w.x, 0) * s, code8(w.x, 1) * s), out.y = pack(code8(w.x, 2) * s, code8(w.x, 3) * s);
    out.z = pack(code8(w.y, 0) * s, code8(w.y, 1) * s), out.w = pack(code8(w.y, 2) * s, code8(w.y, 3) * s);
    *reinterpret_cast<uint4*>(to) = out;
}
/// The summaries of kStep chunks from c0 on; past `end` zeros.
__device__ __forceinline__ void stage_sums(Staged& to, const uint8_t* codes, const uint16_t* scales, const Tiles& a, int c0, int end) {
    const int rows = min(kStep, end - c0) * kRefs;
    for (int i = threadIdx.x; i < kChunk * (kDim / 8); i += blockDim.x) {
        const int r = i / (kDim / 8), d = i % (kDim / 8) * 8;
        if (r < rows) put4(&to[r][d], codes, scales, (static_cast<size_t>(a.g) * a.chunks + c0) * kRefs + r, d);
        else *reinterpret_cast<uint4*>(&to[r][d]) = make_uint4(0, 0, 0, 0);
    }
}

/// A float's atomic maximum: the word starts as all ones, a NaN, which every value replaces.
__device__ __forceinline__ void raise(float* at, float v) {
    if (__float_as_int(v) >= 0) atomicMax(reinterpret_cast<int*>(at), __float_as_int(v));
    else atomicMin(reinterpret_cast<unsigned int*>(at), __float_as_uint(v));
}

// ---- who computes what in a block ------------------------------------------------------------------------------------
// Both kinds of block go over the same rows with the same steps; they differ in how a product is made. A "place" is a row of
// the tile, live where the call has it.

/// Twelve warps, four of 16 places for each query head; a lane has two places and two of eight neighbouring columns.
struct Cores {
    static constexpr int kThreads = 12 * 32, kPlaces = 2;
    int lane, gid, tig, h, at[kPlaces];
    uint32_t qa[kDim / 16][4];
    __device__ __forceinline__ Cores() {
        const int w = threadIdx.x >> 5;
        lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3, h = w % kPer;
        at[0] = 16 * (w / kPer) + gid, at[1] = at[0] + 8;
    }
    __device__ __forceinline__ void query(const float* q, const Tiles& a, int r0, float scale) {
#pragma unroll
        for (int k = 0; k < kDim / 16; ++k)
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int up = 0; up < 2; ++up) {
                    const int r = r0 + at[i];
                    float2 x = make_float2(0.0f, 0.0f);
                    if (r >= 0 && r < a.rows) x = *reinterpret_cast<const float2*>(q + ((static_cast<size_t>(r) * a.kv_heads + a.g) * kPer + h) * kDim + 16 * k + 8 * up + 2 * tig);
                    qa[k][i + 2 * up] = pack(x.x * scale, x.y * scale);
                }
    }
    /// s [16 columns][2 * place + 0 / 1]: column 8 n + 2 tig + (0 / 1) of the staged rows.
    __device__ __forceinline__ void scores(const Staged& k, float (&s)[8][4]) const {
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
            for (int j = 0; j < kDim / 16; j += 2) {
                uint32_t b[4];
                load4(b, &k[8 * n + (lane & 7)][16 * j + 8 * (lane >> 3)]);
                product(s[n], qa[j], b[0], b[1]);
                product(s[n], qa[j + 1], b[2], b[3]);
            }
        }
    }
    __device__ __forceinline__ void values(const Staged& v, const float (&s)[8][4], float (&o)[16][4]) const {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t p[4] = {pack(s[2 * k][0], s[2 * k][1]), pack(s[2 * k][2], s[2 * k][3]), pack(s[2 * k + 1][0], s[2 * k + 1][1]), pack(s[2 * k + 1][2], s[2 * k + 1][3])};
#pragma unroll
            for (int n = 0; n < 16; n += 2) {
                uint32_t b[4];
                load4_turned(b, &v[16 * k + (lane & 7) + 8 * ((lane >> 3) & 1)][8 * n + 8 * (lane >> 4)]);
                product(o[n], p, b[0], b[1]);
                product(o[n + 1], p, b[2], b[3]);
            }
        }
    }
    __device__ static __forceinline__ float all_max(float x) {   // over a place's four lanes
        x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
        return fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
    }
    __device__ static __forceinline__ float all_sum(float x) {
        x += __shfl_xor_sync(0xffffffffu, x, 1);
        return x + __shfl_xor_sync(0xffffffffu, x, 2);
    }
};

/// A thread a quarter of a place's and query head's values.
struct Plain {
    static constexpr int kQuarter = kDim / 4, kThreads = kTile * 4 * kPer;
    int quarter, at, h;
    float q[kQuarter];
    __device__ __forceinline__ Plain() { quarter = threadIdx.x & 3, at = (threadIdx.x >> 2) % kTile, h = threadIdx.x / (4 * kTile); }
    __device__ __forceinline__ void query(const float* from, const Tiles& a, int r0, float scale) {
        const int r = r0 + at;
        const bool live = r >= 0 && r < a.rows;
        const float* x = from + ((static_cast<size_t>(live ? r : 0) * a.kv_heads + a.g) * kPer + h) * kDim + kQuarter * quarter;
#pragma unroll
        for (int i = 0; i < kQuarter; i += 4) {
            const float4 v = *reinterpret_cast<const float4*>(x + i);
            const float y[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) q[i + j] = live ? __half2float(__float2half_rn(y[j] * scale)) : 0.0f;
        }
    }
    __device__ __forceinline__ float score(const __half* row) const {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < kQuarter; i += 8) {
            const uint4 u = *reinterpret_cast<const uint4*>(row + kQuarter * quarter + i);
            const __half2* x = reinterpret_cast<const __half2*>(&u);
#pragma unroll
            for (int j = 0; j < 4; ++j) s += q[i + 2 * j] * __low2float(x[j]) + q[i + 2 * j + 1] * __high2float(x[j]);
        }
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        return s + __shfl_xor_sync(0xffffffffu, s, 2);
    }
    __device__ __forceinline__ void value(float (&o)[kQuarter], float weight, const __half* row) const {
        weight = __half2float(__float2half_rn(weight));
#pragma unroll
        for (int i = 0; i < kQuarter; i += 8) {
            const uint4 u = *reinterpret_cast<const uint4*>(row + kQuarter * quarter + i);
            const __half2* x = reinterpret_cast<const __half2*>(&u);
#pragma unroll
            for (int j = 0; j < 4; ++j) o[i + 2 * j] += weight * __low2float(x[j]), o[i + 2 * j + 1] += weight * __high2float(x[j]);
        }
    }
};

// ---- the scores ------------------------------------------------------------------------------------------------------

/// blockIdx.y: a part of the chunks. A place's best summary of each chunk, and the best score over its far chunks.
template <bool kCores>
__global__ void __launch_bounds__(kCores ? Cores::kThreads : Plain::kThreads) score_kernel(Tiles a, const float* __restrict__ q, Sums sums) {
    __shared__ __align__(16) Staged keys;
    __shared__ float bias[kChunk], scores[kPer][kTile][kStep];
    __shared__ uint8_t refs[kPer][kTile][kStep];
    const int r0 = blockIdx.x * kTile - a.lead(), t = threadIdx.x;
    const auto live = [&](int at) { return r0 + at >= 0 && r0 + at < a.rows; };
    const auto far_of = [&](int at) {
        int64_t first = 0;
        return live(at) ? far_chunks(a.pos + r0 + at, &first) : 0;
    };
    const int span = ((a.built + gridDim.y - 1) / gridDim.y + kStep - 1) / kStep * kStep;
    const int from = blockIdx.y * span, end = min(a.built, from + span);
    const auto step = [&](int c0, auto&& compute) {
        stage_sums(keys, sums.at.k, sums.at.kd, a, c0, end);
        for (int i = t; i < kChunk; i += blockDim.x)
            bias[i] = c0 + i / kRefs < end ? sums.bias[(static_cast<size_t>(a.g) * a.chunks + c0) * kRefs + i] : -INFINITY;
        __syncthreads();
        compute();
        __syncthreads();
        for (int i = t; i < kPer * kTile * kStep; i += blockDim.x) {
            const int c = i % kStep, at = i / kStep % kTile, h = i / (kStep * kTile);
            if (c0 + c >= end || !live(at)) continue;
            const size_t to = (static_cast<size_t>(h) * a.rows + r0 + at) * a.chunks + c0 + c;
            a.score[to] = scores[h][at][c], a.ref[to] = refs[h][at][c];
        }
        __syncthreads();
    };
    if constexpr (kCores) {
        Cores b;
        b.query(q, a, r0, kQueryScale);
        const int far[2] = {far_of(b.at[0]), far_of(b.at[1])};
        float top[2] = {-INFINITY, -INFINITY};
        for (int c0 = from; c0 < end; c0 += kStep)
            step(c0, [&] {
                float s[8][4];
                b.scores(keys, s);
                // a thread's two columns are two summaries of a chunk, its neighbour's the other two
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        const int col = 8 * n + 2 * b.tig;
                        const float x = s[n][2 * i] + bias[col], y = s[n][2 * i + 1] + bias[col + 1];
                        float best = y > x ? y : x;
                        int which = y > x ? col + 1 : col;
                        const float other = __shfl_xor_sync(0xffffffffu, best, 1);
                        const int its = __shfl_xor_sync(0xffffffffu, which, 1);
                        if (other > best || (other == best && its < which)) best = other, which = its;
                        const int c = c0 + col / kRefs;
                        if ((b.tig & 1) != 0 || c >= end || !live(b.at[i])) continue;
                        if (c >= 1 && c <= far[i]) top[i] = fmaxf(top[i], best);
                        scores[b.h][b.at[i]][c - c0] = best, refs[b.h][b.at[i]][c - c0] = static_cast<uint8_t>(which % kRefs);
                    }
            });
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float x = Cores::all_max(top[i]);
            if (b.tig == 0 && live(b.at[i]) && x != -INFINITY) raise(a.top + static_cast<size_t>(b.h) * a.rows + r0 + b.at[i], x);
        }
    } else {
        Plain b;
        b.query(q, a, r0, kQueryScale);
        const bool mine = b.quarter == 0 && live(b.at);
        const int far = far_of(b.at);
        float top = -INFINITY;
        for (int c0 = from; c0 < end; c0 += kStep)
            step(c0, [&] {
                for (int c = 0; c < kStep; ++c) {
                    float best = -INFINITY;
                    int which = 0;
#pragma unroll
                    for (int r = 0; r < kRefs; ++r) {
                        const float x = b.score(keys[c * kRefs + r]) + bias[c * kRefs + r];
                        if (x > best) best = x, which = r;
                    }
                    if (!mine || c0 + c >= end) continue;
                    if (c0 + c >= 1 && c0 + c <= far) top = fmaxf(top, best);
                    scores[b.h][b.at][c] = best, refs[b.h][b.at][c] = static_cast<uint8_t>(which);
                }
            });
        if (mine && top != -INFINITY) raise(a.top + static_cast<size_t>(b.h) * a.rows + r0 + b.at, top);
    }
}

/// bias [kPer][rows][extent]: a row's projections over the learned table, by the distance back.
__global__ void bias_kernel(Tiles a, const float* __restrict__ rel, const float* __restrict__ table, int n_rel, int extent, float* __restrict__ bias) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y, h = blockIdx.z;
    if (d >= extent) return;
    const float *x = rel + ((static_cast<size_t>(r) * a.kv_heads + a.g) * kPer + h) * n_rel, *y = table + static_cast<size_t>(d) * n_rel;
    float s = 0.0f;
    for (int i = 0; i < n_rel; ++i) s += x[i] * y[i];
    bias[(static_cast<size_t>(h) * a.rows + r) * extent + d] = s;
}

// ---- the chunks read exactly ----------------------------------------------------------------------------------------

struct Exact {
    Ring8 ring;
    Rows4 stage;
    const float *q, *bias;
    float* part;
    int extent, parts;
};

/// The parts of a place: what `first` parts of a kind come before its own.
__device__ __forceinline__ float* part_of(const Tiles& a, float* part, int parts, int r, int h, int which) {
    return part + ((static_cast<size_t>(r) * kPer + h) * parts + which) * kPartFloats;
}

/// blockIdx.y of kTileExact: every kTileExact-th chunk that a row of the tile reads. Scores and sums run in powers of two.
template <bool kCores>
__global__ void __launch_bounds__(kCores ? Cores::kThreads : Plain::kThreads) exact_kernel(Tiles a, Exact e) {
    __shared__ __align__(16) Staged keys, values;
    __shared__ uint32_t want[kWindow / 32];
    __shared__ int list[kWindow], listed;
    const int t = threadIdx.x, r0 = blockIdx.x * kTile - a.lead(), last = min(r0 + kTile, a.rows) - 1;
    const uint32_t* bits = a.bits + static_cast<size_t>(blockIdx.x) * (a.chunks / 32);
    int64_t first = 0;
    const int far_last = far_chunks(a.pos + last, &first);
    (void) far_chunks(a.pos + max(r0, 0), &first);
    const int c_ring = static_cast<int>(first / kChunk), end = static_cast<int>((a.pos + last) / kChunk) + 1;   // the ring's chunks, from the first row's recent ones on

    struct Place {
        int64_t own = 0, first = 0;
        int far = 0, r = 0;
        bool live = false;
    };
    const auto place = [&](int at) {
        Place p;
        p.r = r0 + at, p.live = p.r >= 0 && p.r < a.rows, p.own = a.pos + p.r;
        p.far = far_chunks(p.own, &p.first);
        return p;
    };
    const auto reads = [&](const Place& p, int c) { return p.live && (static_cast<int64_t>(c) * kChunk >= p.first || c == 0 || (c <= p.far && bit(bits, c))); };
    const auto with_bias = [&](const Place& p, int h, int64_t key, float s) {
        const int64_t back = p.own - key;
        if (back < 0) return -INFINITY;
        return back < e.extent ? s + e.bias[(static_cast<size_t>(h) * a.rows + p.r) * e.extent + back] * kLog2E : s;
    };
    const auto each_chunk = [&](auto&& compute) {
        int seen = 0;
        for (int w0 = 0; w0 < end; w0 += kWindow) {
            if (t < kWindow / 32) {
                const int word = (w0 >> 5) + t;
                uint32_t x = word < a.chunks / 32 ? bits[word] : 0u;
#pragma unroll 1
                for (int k = 0; k < 32; ++k) {
                    const int c = 32 * word + k;
                    if (c >= end) x &= ~(1u << k);
                    else if (c == 0 || c >= c_ring) x |= 1u << k;
                    else if (c > far_last) x &= ~(1u << k);
                }
                want[t] = x;
            }
            __syncthreads();
            if (t == 0) {
                int n = 0, k = 0;
                for (int b = 0; b < kWindow / 32; ++b)
                    for (uint32_t x = want[b]; x != 0; x &= x - 1, ++k)
                        if ((seen + k) % static_cast<int>(gridDim.y) == static_cast<int>(blockIdx.y)) list[n++] = w0 + 32 * b + __ffs(x) - 1;
                listed = n;
                seen += k;
            }
            __syncthreads();
            const int n = listed;
            for (int i = 0; i < n; ++i) {
                const int c = list[i];
                for (int j = t; j < kChunk * (kDim / 8); j += blockDim.x) {
                    const int r = j / (kDim / 8), d = j % (kDim / 8) * 8;
                    if (c >= c_ring) {
                        const size_t row = (static_cast<size_t>(static_cast<int64_t>(c) * kChunk % e.ring.cells) + r) * a.kv_heads + a.g;
                        put8(&keys[r][d], e.ring.k, e.ring.kd, row, d), put8(&values[r][d], e.ring.v, e.ring.vd, row, d);
                    } else {
                        const size_t row = static_cast<size_t>(c) * kChunk + r;
                        put4(&keys[r][d], e.stage.k, e.stage.kd, row, d), put4(&values[r][d], e.stage.v, e.stage.vd, row, d);
                    }
                }
                __syncthreads();
                compute(c);
                __syncthreads();
            }
        }
    };
    if constexpr (kCores) {
        Cores b;
        b.query(e.q, a, r0, kQueryScale * kLog2E);
        const Place p[2] = {place(b.at[0]), place(b.at[1])};
        float o[16][4] = {}, top[2] = {-INFINITY, -INFINITY}, sum[2] = {0.0f, 0.0f};
        each_chunk([&](int c) {
            const bool on[2] = {reads(p[0], c), reads(p[1], c)};
            if (!__any_sync(0xffffffffu, on[0] || on[1])) return;
            float s[8][4];
            b.scores(keys, s);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float high = -INFINITY;
#pragma unroll
                for (int n = 0; n < 8; ++n)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        float& x = s[n][2 * i + j];
                        x = on[i] ? with_bias(p[i], b.h, static_cast<int64_t>(c) * kChunk + 8 * n + 2 * b.tig + j, x) : -INFINITY;
                        high = fmaxf(high, x);
                    }
                const float now = fmaxf(top[i], Cores::all_max(high)), base = now == -INFINITY ? 0.0f : now, fade = exp2f(top[i] - base);
                top[i] = now, sum[i] *= fade;
#pragma unroll
                for (int n = 0; n < 16; ++n) o[n][2 * i] *= fade, o[n][2 * i + 1] *= fade;
#pragma unroll
                for (int n = 0; n < 8; ++n)
#pragma unroll
                    for (int j = 2 * i; j < 2 * i + 2; ++j) s[n][j] = exp2f(s[n][j] - base), sum[i] += s[n][j];
            }
            b.values(values, s, o);
        });
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float all = Cores::all_sum(sum[i]);
            if (!p[i].live) continue;
            float* to = part_of(a, e.part, e.parts, p[i].r, b.h, blockIdx.y);
#pragma unroll
            for (int n = 0; n < 16; ++n) to[8 * n + 2 * b.tig] = o[n][2 * i], to[8 * n + 2 * b.tig + 1] = o[n][2 * i + 1];
            if (b.tig == 0) to[kDim] = top[i] == -INFINITY ? -INFINITY : top[i] * kLn2, to[kDim + 1] = all;
        }
    } else {
        Plain b;
        b.query(e.q, a, r0, kQueryScale * kLog2E);
        const Place p = place(b.at);
        float o[Plain::kQuarter] = {}, top = -INFINITY, sum = 0.0f;
        each_chunk([&](int c) {
            // the four threads of a place agree, but a warp has eight places: their shuffles need every lane
            const bool on = reads(p, c);
            if (!__any_sync(0xffffffffu, on)) return;
            float s[kChunk], high = -INFINITY;
#pragma unroll 8
            for (int j = 0; j < kChunk; ++j) {
                const float x = b.score(keys[j]);
                s[j] = on ? with_bias(p, b.h, static_cast<int64_t>(c) * kChunk + j, x) : -INFINITY;
                high = fmaxf(high, s[j]);
            }
            if (!on) return;
            const float now = fmaxf(top, high), base = now == -INFINITY ? 0.0f : now, fade = exp2f(top - base);
            top = now, sum *= fade;
#pragma unroll
            for (int i = 0; i < Plain::kQuarter; ++i) o[i] *= fade;
#pragma unroll 8
            for (int j = 0; j < kChunk; ++j) {
                const float x = exp2f(s[j] - base);
                sum += x;
                b.value(o, x, values[j]);
            }
        });
        if (!p.live) return;
        float* to = part_of(a, e.part, e.parts, p.r, b.h, blockIdx.y);
#pragma unroll
        for (int i = 0; i < Plain::kQuarter; ++i) to[Plain::kQuarter * b.quarter + i] = o[i];
        if (b.quarter == 0) to[kDim] = top == -INFINITY ? -INFINITY : top * kLn2, to[kDim + 1] = sum;
    }
}

// ---- the other chunks -----------------------------------------------------------------------------------------------

/// blockIdx.y: a part of the far chunks. One that a row does not read exactly is one key: the values of its best summary,
/// weighed by its score.
template <bool kCores>
__global__ void __launch_bounds__(kCores ? Cores::kThreads : Plain::kThreads) tail_kernel(Tiles a, Sums sums, float* __restrict__ part, int parts) {
    __shared__ __align__(16) Staged values;
    const int r0 = blockIdx.x * kTile - a.lead(), last = min(r0 + kTile, a.rows) - 1;
    const uint32_t* bits = a.bits + static_cast<size_t>(blockIdx.x) * (a.chunks / 32);
    int64_t first = 0;
    const int n_far = far_chunks(a.pos + last, &first);
    const int span = ((n_far + 1 + gridDim.y - 1) / gridDim.y + kStep - 1) / kStep * kStep;
    const int from = blockIdx.y * span, end = min(n_far + 1, from + span);
    const auto far_of = [&](int at) {
        const int r = r0 + at;
        return r >= 0 && r < a.rows ? far_chunks(a.pos + r, &first) : 0;
    };
    const auto counts = [&](int far, int c) { return c >= 1 && c <= far && c < end && !bit(bits, c); };
    const auto at_of = [&](int h, int at, int c) { return (static_cast<size_t>(h) * a.rows + r0 + at) * a.chunks + c; };
    if constexpr (kCores) {
        Cores b;
        const int far[2] = {far_of(b.at[0]), far_of(b.at[1])};
        float o[16][4] = {}, top[2] = {-INFINITY, -INFINITY}, sum[2] = {0.0f, 0.0f};
        for (int c0 = from; c0 < end; c0 += kStep) {
            stage_sums(values, sums.at.v, sums.at.vd, a, c0, end);
            __syncthreads();
            float s[8][4];
            bool any = false;
#pragma unroll
            for (int n = 0; n < 8; ++n)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int col = 8 * n + 2 * b.tig, c = c0 + col / kRefs;
                    s[n][2 * i] = s[n][2 * i + 1] = -INFINITY;
                    if (!counts(far[i], c)) continue;
                    const size_t x = at_of(b.h, b.at[i], c);
                    const int r = a.ref[x] - col % kRefs;
                    if (r == 0 || r == 1) s[n][2 * i + r] = a.score[x];
                    any = true;
                }
            if (__any_sync(0xffffffffu, any)) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float high = -INFINITY;
#pragma unroll
                    for (int n = 0; n < 8; ++n) high = fmaxf(high, fmaxf(s[n][2 * i], s[n][2 * i + 1]));
                    const float now = fmaxf(top[i], Cores::all_max(high)), base = now == -INFINITY ? 0.0f : now, fade = expf(top[i] - base);
                    top[i] = now, sum[i] *= fade;
#pragma unroll
                    for (int n = 0; n < 16; ++n) o[n][2 * i] *= fade, o[n][2 * i + 1] *= fade;
#pragma unroll
                    for (int n = 0; n < 8; ++n)
#pragma unroll
                        for (int j = 2 * i; j < 2 * i + 2; ++j) s[n][j] = expf(s[n][j] - base), sum[i] += s[n][j];
                }
                b.values(values, s, o);
            }
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float all = Cores::all_sum(sum[i]);
            const int r = r0 + b.at[i];
            if (r < 0 || r >= a.rows) continue;
            float* to = part_of(a, part, parts, r, b.h, kTileExact + blockIdx.y);
#pragma unroll
            for (int n = 0; n < 16; ++n) to[8 * n + 2 * b.tig] = o[n][2 * i], to[8 * n + 2 * b.tig + 1] = o[n][2 * i + 1];
            if (b.tig == 0) to[kDim] = top[i], to[kDim + 1] = all;
        }
    } else {
        Plain b;
        const int far = far_of(b.at), r = r0 + b.at;
        float o[Plain::kQuarter] = {}, top = -INFINITY, sum = 0.0f;
        for (int c0 = from; c0 < end; c0 += kStep) {
            stage_sums(values, sums.at.v, sums.at.vd, a, c0, end);
            __syncthreads();
            float s[kStep], high = -INFINITY;
            int ref[kStep];
#pragma unroll
            for (int c = 0; c < kStep; ++c) {
                s[c] = -INFINITY, ref[c] = 0;
                if (counts(far, c0 + c)) s[c] = a.score[at_of(b.h, b.at, c0 + c)], ref[c] = a.ref[at_of(b.h, b.at, c0 + c)];
                high = fmaxf(high, s[c]);
            }
            if (high != -INFINITY) {
                const float now = fmaxf(top, high), fade = expf(top - now);
                top = now, sum *= fade;
#pragma unroll
                for (int i = 0; i < Plain::kQuarter; ++i) o[i] *= fade;
#pragma unroll
                for (int c = 0; c < kStep; ++c) {
                    if (s[c] == -INFINITY) continue;
                    const float x = expf(s[c] - now);
                    sum += x;
                    b.value(o, x, values[c * kRefs + ref[c]]);
                }
            }
            __syncthreads();
        }
        if (r < 0 || r >= a.rows) return;
        float* to = part_of(a, part, parts, r, b.h, kTileExact + blockIdx.y);
#pragma unroll
        for (int i = 0; i < Plain::kQuarter; ++i) to[Plain::kQuarter * b.quarter + i] = o[i];
        if (b.quarter == 0) to[kDim] = top, to[kDim + 1] = sum;
    }
}

/// A block a row and query head, a thread a value.
__global__ void __launch_bounds__(kDim) join_kernel(Tiles a, float* __restrict__ part, int parts, const float* __restrict__ sinks, float* __restrict__ out) {
    const int r = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    const size_t head = (static_cast<size_t>(r) * a.kv_heads + a.g) * kPer + h;
    const float sink = sinks != nullptr ? sinks[head] : -INFINITY;
    float high = sink;
    for (int p = 0; p < parts; ++p) high = fmaxf(high, part_of(a, part, parts, r, h, p)[kDim]);
    float all = sinks != nullptr ? expf(sink - high) : 0.0f, x = 0.0f;
    for (int p = 0; p < parts; ++p) {
        const float* from = part_of(a, part, parts, r, h, p);
        if (from[kDim] == -INFINITY) continue;
        const float f = expf(from[kDim] - high);
        all += from[kDim + 1] * f, x += from[t] * f;
    }
    out[head * kDim + t] = x / all;
}

/// Blocks a tile's chunks are divided into, so that a call of few tiles still fills the card.
int divided(const Tiles& t, int chunks) {
    constexpr int kBlocks = 72;
    return std::max(1, std::min({kTileTail, (kBlocks + t.count() - 1) / t.count(), chunks / kStep}));
}

}  // namespace

void score_tiles(const Tiles& t, const float* q, const Sums& sums, bool cores, cudaStream_t st) {
    if (cudaMemsetAsync(t.top, 0xff, static_cast<size_t>(kPer) * t.rows * sizeof(float), st) != cudaSuccess) check("clearing the best scores");
    if (t.built < 1) return;
    const dim3 grid(static_cast<unsigned>(t.count()), static_cast<unsigned>(divided(t, t.built)));
    if (cores) score_kernel<true><<<grid, Cores::kThreads, 0, st>>>(t, q, sums);
    else score_kernel<false><<<grid, Plain::kThreads, 0, st>>>(t, q, sums);
    check("a prompt's scores");
}

void tile_attention(const Tiles& t, const Feed& f, const Shape& s, const Ring8& ring, const Rows4& stage, const Sums& sums, float* bias, float* part, cudaStream_t st) {
    const unsigned tiles = static_cast<unsigned>(t.count()), rows = static_cast<unsigned>(t.rows);
    int64_t first = 0;
    const int n_far = far_chunks(t.pos + t.rows - 1, &first), tail = n_far > 0 ? divided(t, n_far + 1) : 0;
    Exact e{};
    e.ring = ring, e.stage = stage, e.q = f.q, e.bias = bias, e.part = part, e.parts = kTileExact + tail, e.extent = f.rel != nullptr ? s.extent : 0;
    if (e.extent > 0) bias_kernel<<<dim3(blocks(e.extent, 256), rows, kPer), 256, 0, st>>>(t, f.rel, f.table, s.n_rel, e.extent, bias);
    if (s.cores) exact_kernel<true><<<dim3(tiles, kTileExact), Cores::kThreads, 0, st>>>(t, e);
    else exact_kernel<false><<<dim3(tiles, kTileExact), Plain::kThreads, 0, st>>>(t, e);
    if (tail > 0) {
        if (s.cores) tail_kernel<true><<<dim3(tiles, static_cast<unsigned>(tail)), Cores::kThreads, 0, st>>>(t, sums, part, e.parts);
        else tail_kernel<false><<<dim3(tiles, static_cast<unsigned>(tail)), Plain::kThreads, 0, st>>>(t, sums, part, e.parts);
    }
    join_kernel<<<dim3(rows, kPer), kDim, 0, st>>>(t, part, e.parts, f.sinks, f.out);
    check("a prompt's attention");
}

}  // namespace basalt::oldgpu::zha
