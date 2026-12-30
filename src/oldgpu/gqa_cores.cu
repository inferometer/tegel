// src/oldgpu/gqa_cores.cu - see gqa_cores.hpp.
//
// A block: W warps of QW = 8 NT queries each of one key head, query i of the head's [rows][group] being row i / group's
// head `key head * group + i % group`. A step is S keys on the grid of positions:
//   staging  every thread has asked for its 16-byte pieces of the step's values (and keys) while the step before was
//            multiplied, and stores them in shared memory; a layer whose keys are its values derives the rotated quarter
//            of each key here, once a block, and reads the rest of the key from the staged values (its weight is in the query)
//   scores   C [16 keys][8 queries] += K [16 keys][8 values] Q [8 values][8 queries], over the head's width in rising order
//   softmax  in the warp's registers: a query's running maximum, the sum of its weights as the cores read them, the fade
//   sums     O [16 values][8 queries] += V [16 values][8 keys] P [8 keys][8 queries], the step's keys in rising order
// Products are m16n8k8 with FP32 sums: eight terms each, which sm_75 and sm_86 round alike.
#include "oldgpu/gqa_cores.hpp"

#include "basalt/core/device.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::oldgpu::gqa {
namespace {

__device__ __forceinline__ uint32_t pack(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ float2 unpack(uint32_t x) { return __half22float2(*reinterpret_cast<const __half2*>(&x)); }

// Below sm_75 these are empty, and the kernel over them is never launched.
__device__ __forceinline__ void load4(uint32_t (&r)[4], const void* p) {
#if __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(p))));
#endif
}
__device__ __forceinline__ void load4_turned(uint32_t (&r)[4], const void* p) {
#if __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(p))));
#endif
}
/// c [16][8] += a [16][8] b [8][8]. Lane (g, l) = (lane / 4, lane % 4) holds a0 = a[g][2l, 2l+1], a1 = a[g+8][2l, 2l+1],
/// b = b[2l, 2l+1][g], c = {c[g][2l], c[g][2l+1], c[g+8][2l], c[g+8][2l+1]}.
__device__ __forceinline__ void product(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
#if __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
#endif
}

constexpr int kJoin = 128, kMostParts = 64;
/// The parts a few rows' keys are walked in: `keys` each on the grid of positions, `count` from part `first` on.
struct Parts {
    int64_t keys = 0, first = 0;
    int count = 0;
};

/// HD the head's width, NT a warp's tiles of 8 queries, W the warps, S a step's keys, QS where the queries lie (0 in
/// registers; 1 in shared memory; 2 in the queries' own place of the output, in the order the cores' registers take them,
/// until the sums go there: the block's shared memory then holds a step's keys and values only, and no bit changes), ONE
/// keys from values, TWO queries, softmax weights and derived keys as two FP16 terms each (the
/// value and what its rounding left), a product for each: within FP32's own error of the unrounded sums.
template <int HD, int NT, int W, int S, int QS, bool ONE, bool TWO>
struct Plan {
    static constexpr int T = W * 32, QB = W * NT * 8, H = HD / 2, ROT = HD / 8;
    static constexpr int LD = HD + 8, LR = 2 * ROT + 8;   ///< a staged row's halves: eight neighbouring rows reach different banks
    static constexpr int kValues = S * LD, kKeys = ONE ? (TWO ? 2 : 1) * S * LR : S * LD, kQueries = QS == 1 ? (TWO ? 2 : 1) * QB * LD : 0;
    static constexpr size_t kShared = static_cast<size_t>(kValues + kKeys + kQueries) * sizeof(uint16_t);
    // pieces of 16 bytes a thread stages a step
    static constexpr int kPieces = ONE ? 0 : S * (HD / 8) / T;                  ///< of the values, and as many of the keys
    static constexpr int kTurned = ONE ? (S * (ROT / 8) + T - 1) / T : 0;       ///< pairs of pieces a rotated eighth-of-a-key is derived from
    static constexpr int kPlain = ONE ? S * (HD / 8 - 2 * (ROT / 8)) / T : 0;   ///< the values' other pieces
    static_assert(QS >= 0 && QS <= 2);
    static_assert(S % 16 == 0 && HD % 32 == 0 && (ONE || S * (HD / 8) % T == 0) && (!ONE || S * (HD / 8 - 2 * (ROT / 8)) % T == 0));
};

template <int HD, int NT, int W, int S, int QS, bool ONE, bool TWO>
__global__ void __launch_bounds__(W * 32) cores_kernel(Cores a, int rows, Parts parts, float* __restrict__ scratch) {
    using P = Plan<HD, NT, W, S, QS, ONE, TWO>;
    constexpr int T = P::T, QB = P::QB, H = P::H, ROT = P::ROT, LD = P::LD, LR = P::LR;
    extern __shared__ __align__(16) uint16_t room[];
    uint16_t* const vs = room;
    uint16_t* const ks = room + P::kValues;
    uint16_t* const qs = room + P::kValues + P::kKeys;
    uint16_t* const ks2 = ks + S * LR;      // TWO: the derived keys' second terms
    uint16_t* const qs2 = qs + QB * LD;     // TWO: the queries' second terms
    /// x as FP16 pairs: the values, and with TWO what the rounding left.
    const auto split = [](float x, float y, uint32_t& hi, uint32_t& lo) {
        hi = pack(x, y);
        if constexpr (TWO) {
            const float2 r = unpack(hi);
            lo = pack(x - r.x, y - r.y);
        }
    };

    const Shape& sh = a.sh;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, g = lane >> 2, l = lane & 3;
    const int kvh = blockIdx.x, group = sh.n_head / sh.n_kv, all = rows * group, first = blockIdx.y * QB;
    const auto place = [&](int i) { return (static_cast<size_t>(i / group) * sh.n_head + static_cast<size_t>(kvh) * group + i % group) * HD; };
    const auto last_of = [&](int i) { return a.last >= 0 ? a.last : a.pos0 + i / group; };
    const auto first_of = [&](int64_t last) { return sh.window > 0 && last - sh.window + 1 > 0 ? last - sh.window + 1 : int64_t{0}; };

    // ---- the queries ----
    uint32_t qr[QS ? 1 : NT][QS ? 1 : HD / 8];   // registers: tile nt's query g, values 8 d + 2 l and the next
    uint32_t qr2[QS || !TWO ? 1 : NT][QS || !TWO ? 1 : HD / 8];
    if constexpr (QS == 1) {
        for (int i = t; i < QB * (HD / 4); i += T) {
            const int h = i / (HD / 4), col = i % (HD / 4) * 4;
            float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (first + h < all) {
                x = *reinterpret_cast<const float4*>(a.q + place(first + h) + col);
                if (ONE && col % H >= ROT) {   // a key's plain values are V * k_weight: the weight goes into the query
                    const float4 n = *reinterpret_cast<const float4*>(a.k_weight + col);
                    x.x *= n.x, x.y *= n.y, x.z *= n.z, x.w *= n.w;
                }
            }
            uint2 hi, lo;
            split(x.x, x.y, hi.x, lo.x), split(x.z, x.w, hi.y, lo.y);
            *reinterpret_cast<uint2*>(qs + h * LD + col) = hi;
            if constexpr (TWO) *reinterpret_cast<uint2*>(qs2 + h * LD + col) = lo;
        }
    } else if constexpr (QS == 2) {
        // This form has code of its own, apart from the one above: written as one loop with it, the compiler made a slower
        // kernel of the form above (5 % on an RTX 3070 in two terms), with the same plan and the same bits.
        for (int i = t; i < QB * (HD / 4); i += T) {
            const int h = i / (HD / 4), col = i % (HD / 4) * 4;
            if (first + h >= all) continue;
            float4 x = *reinterpret_cast<const float4*>(a.q + place(first + h) + col);
            if (ONE && col % H >= ROT) {   // a key's plain values are V * k_weight: the weight goes into the query
                const float4 n = *reinterpret_cast<const float4*>(a.k_weight + col);
                x.x *= n.x, x.y *= n.y, x.z *= n.z, x.w *= n.w;
            }
            uint2 hi, lo;
            split(x.x, x.y, hi.x, lo.x), split(x.z, x.w, hi.y, lo.y);
            // as load4 hands a tile out: values 32 n + 8 m + 2 l and the next are word 16 n + 4 l + m, the second terms H words on
            // (the blocks of a few rows' parts each write the same words there, before they read them)
            uint32_t* const to = reinterpret_cast<uint32_t*>(a.out + place(first + h)) + col / 32 * 16 + col % 32 / 8;
            to[col % 8 * 2] = hi.x, to[col % 8 * 2 + 4] = hi.y;
            if constexpr (TWO) to[H + col % 8 * 2] = lo.x, to[H + col % 8 * 2 + 4] = lo.y;
        }
    } else {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int h = first + (warp * NT + nt) * 8 + g;
            const float* from = a.q + place(min(h, all - 1)) + 2 * l;
#pragma unroll
            for (int d = 0; d < HD / 8; ++d) {
                const float2 x = h < all ? *reinterpret_cast<const float2*>(from + 8 * d) : make_float2(0.0f, 0.0f);
                uint32_t lo;
                split(x.x, x.y, qr[nt][d], lo);
                if constexpr (TWO) qr2[nt][d] = lo;
            }
        }
    }

    // ---- a thread's queries in the softmax: tile nt's queries 2 l and 2 l + 1 ----
    bool live[NT][2];
    int64_t see0[NT][2], see1[NT][2];
    float top[NT][2], sum[NT][2];
    int64_t warp0 = int64_t{1} << 62, warp1 = -1;   // the keys any query of the warp sees
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int h = first + (warp * NT + nt) * 8 + 2 * l + e;
            live[nt][e] = h < all;
            see1[nt][e] = last_of(min(h, all - 1)), see0[nt][e] = first_of(see1[nt][e]);
            top[nt][e] = -INFINITY, sum[nt][e] = 0.0f;
        }
    {
        const int h0 = first + warp * NT * 8, h1 = min(h0 + NT * 8, all) - 1;
        if (h0 < all) warp0 = first_of(last_of(h0)), warp1 = last_of(h1);
    }
    float o[HD / 16][NT][4];   // tile vt: {value 16 vt + g: queries 2 l, 2 l + 1; value 16 vt + g + 8: the same}
#pragma unroll
    for (int vt = 0; vt < HD / 16; ++vt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) o[vt][nt][i] = 0.0f;

    // ---- the block's keys: from its first query's first to its last query's last; a key outside is read as the nearest inside ----
    // (of a few rows: of them the block's part, whose sums it leaves to join_kernel)
    int64_t k_begin = first_of(last_of(first)), k_end = last_of(min(first + QB, all) - 1);
    if (scratch != nullptr) {
        const int64_t p0 = (parts.first + blockIdx.z) * parts.keys;
        k_begin = max(k_begin, p0), k_end = min(k_end, p0 + parts.keys - 1);
    }
    const uint16_t* const V = static_cast<const uint16_t*>(a.kv.v);
    const uint16_t* const K = static_cast<const uint16_t*>(a.kv.k);
    const size_t cell_values = static_cast<size_t>(sh.n_kv) * HD, head_at = static_cast<size_t>(kvh) * HD;
    /// Key k0 + j of a step, j in [0, S): the position read for it and its cell's first value of this head.
    const auto cell_of = [&](int64_t k0, int64_t cell0, int j, int64_t& key) {
        key = min(max(k0 + j, k_begin), k_end);
        int64_t c = cell0 + (key - k0);
        if (c >= a.kv.cap) c -= a.kv.cap;
        return static_cast<size_t>(c) * cell_values + head_at;
    };
    constexpr int kA = ONE ? P::kTurned : P::kPieces, kB = ONE ? P::kPlain : P::kPieces;
    uint4 na[kA][2], nb[kB];   // on their way: ONE: a turned eighth's two pieces, the plain pieces; else the keys' and values' pieces
    const auto fetch = [&](int64_t k0) {
        const int64_t cell0 = k0 % a.kv.cap;
        int64_t key;
        if constexpr (ONE) {
#pragma unroll
            for (int i = 0; i < kA; ++i) {
                const int u = i * T + t;
                if (u >= S * (ROT / 8)) continue;
                const uint16_t* at = V + cell_of(k0, cell0, u / (ROT / 8), key) + u % (ROT / 8) * 8;
                na[i][0] = *reinterpret_cast<const uint4*>(at), na[i][1] = *reinterpret_cast<const uint4*>(at + H);
            }
            constexpr int kRest = HD / 8 - 2 * (ROT / 8), kHalfRest = kRest / 2;
#pragma unroll
            for (int i = 0; i < kB; ++i) {
                const int p = i * T + t, c = p % kRest;
                nb[i] = *reinterpret_cast<const uint4*>(V + cell_of(k0, cell0, p / kRest, key) + (c < kHalfRest ? ROT + 8 * c : H + ROT + 8 * (c - kHalfRest)));
            }
        } else {
#pragma unroll
            for (int i = 0; i < kB; ++i) {
                const int p = i * T + t;
                const size_t at = cell_of(k0, cell0, p / (HD / 8), key) + p % (HD / 8) * 8;
                na[i][0] = *reinterpret_cast<const uint4*>(K + at), nb[i] = *reinterpret_cast<const uint4*>(V + at);
            }
        }
    };
    const auto store = [&](int64_t k0) {
        if constexpr (ONE) {
#pragma unroll
            for (int i = 0; i < kA; ++i) {
                const int u = i * T + t;
                if (u >= S * (ROT / 8)) continue;
                const int j = u / (ROT / 8), d0 = u % (ROT / 8) * 8;
                *reinterpret_cast<uint4*>(vs + j * LD + d0) = na[i][0], *reinterpret_cast<uint4*>(vs + j * LD + H + d0) = na[i][1];
                // K = rope(V * k_weight): value d turns with value d + H by the key's angle (gqa::rope_tables' two entries)
                const int64_t key = min(max(k0 + j, k_begin), k_end);
                const float4* lo = reinterpret_cast<const float4*>(a.rope.lo + (static_cast<size_t>(key & 255) * H + d0) * 2);
                const float4* hi = reinterpret_cast<const float4*>(a.rope.hi + (static_cast<size_t>(key >> 8) * H + d0) * 2);
                const float4* wx = reinterpret_cast<const float4*>(a.k_weight + d0);
                const float4* wy = reinterpret_cast<const float4*>(a.k_weight + H + d0);
                uint32_t kx[4], ky[4], kx2[4], ky2[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 x = unpack((&na[i][0].x)[e]), y = unpack((&na[i][1].x)[e]);
                    const float2 nx = reinterpret_cast<const float2*>(wx)[e], ny = reinterpret_cast<const float2*>(wy)[e];
                    const float4 h = hi[e], w = lo[e];   // (cos, sin) of pairs d0 + 2 e and the next
                    float r[2][2];
#pragma unroll
                    for (int z = 0; z < 2; ++z) {
                        const float xv = (z ? x.y : x.x) * (z ? nx.y : nx.x), yv = (z ? y.y : y.x) * (z ? ny.y : ny.x);
                        const float hc = z ? h.z : h.x, hsn = z ? h.w : h.y, lc = z ? w.z : w.x, lsn = z ? w.w : w.y;
                        const float c = __fmaf_rn(hc, lc, -(hsn * lsn)), sn = __fmaf_rn(hsn, lc, hc * lsn);
                        r[0][z] = __fmaf_rn(xv, c, -(yv * sn)), r[1][z] = __fmaf_rn(yv, c, xv * sn);
                    }
                    split(r[0][0], r[0][1], kx[e], kx2[e]), split(r[1][0], r[1][1], ky[e], ky2[e]);
                }
                *reinterpret_cast<uint4*>(ks + j * LR + d0) = make_uint4(kx[0], kx[1], kx[2], kx[3]);
                *reinterpret_cast<uint4*>(ks + j * LR + ROT + d0) = make_uint4(ky[0], ky[1], ky[2], ky[3]);
                if constexpr (TWO) {
                    *reinterpret_cast<uint4*>(ks2 + j * LR + d0) = make_uint4(kx2[0], kx2[1], kx2[2], kx2[3]);
                    *reinterpret_cast<uint4*>(ks2 + j * LR + ROT + d0) = make_uint4(ky2[0], ky2[1], ky2[2], ky2[3]);
                }
            }
            constexpr int kRest = HD / 8 - 2 * (ROT / 8), kHalfRest = kRest / 2;
#pragma unroll
            for (int i = 0; i < kB; ++i) {
                const int p = i * T + t, c = p % kRest;
                *reinterpret_cast<uint4*>(vs + p / kRest * LD + (c < kHalfRest ? ROT + 8 * c : H + ROT + 8 * (c - kHalfRest))) = nb[i];
            }
        } else {
#pragma unroll
            for (int i = 0; i < kB; ++i) {
                const int p = i * T + t, at = p / (HD / 8) * LD + p % (HD / 8) * 8;
                *reinterpret_cast<uint4*>(ks + at) = na[i][0], *reinterpret_cast<uint4*>(vs + at) = nb[i];
            }
        }
    };
    /// Where the scores read values 16 d .. 16 d + 15 of key row `j`.
    const auto key_at = [&](int j, int d) -> const uint16_t* {
        if constexpr (ONE) {
            const int v = 16 * d;
            if (v % H < ROT) return ks + j * LR + (v < H ? v : ROT + v - H);
            return vs + j * LD + v;
        } else {
            return ks + j * LD + 16 * d;
        }
    };

    const int64_t k_first = k_begin / S * S;
    if (k_begin <= k_end) fetch(k_first);
    for (int64_t k0 = k_first; k0 <= k_end; k0 += S) {
        __syncthreads();   // the step before has read its keys and values (and the queries are written)
        store(k0);
        if (k0 + S <= k_end) fetch(k0 + S);
        __syncthreads();
        if (warp1 < k0 || warp0 >= k0 + S) continue;   // no key of this step for any query of the warp: nothing changes

        // ---- scores ----
        float c[S / 16][NT][4];   // tile kt: {key 16 kt + g: queries 2 l, 2 l + 1; key 16 kt + g + 8: the same}
#pragma unroll
        for (int kt = 0; kt < S / 16; ++kt)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) c[kt][nt][i] = 0.0f;
        uint32_t qb[NT][4], qb2[NT][4];
#pragma unroll
        for (int d = 0; d < HD / 16; ++d) {
            if constexpr (QS != 0) {
                if (d % 2 == 0)
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        if constexpr (QS == 1) {
                            const int at = ((warp * NT + nt) * 8 + (lane & 7)) * LD + 16 * d + (lane >> 3) * 8;
                            load4(qb[nt], qs + at);
                            if constexpr (TWO) load4(qb2[nt], qs2 + at);
                        } else {
                            const int h = first + (warp * NT + nt) * 8 + g;
                            const uint4* const from = reinterpret_cast<const uint4*>(a.out + place(min(h, all - 1)) + d / 2 * 16 + 4 * l);
                            const uint4 x = h < all ? from[0] : make_uint4(0u, 0u, 0u, 0u);
                            qb[nt][0] = x.x, qb[nt][1] = x.y, qb[nt][2] = x.z, qb[nt][3] = x.w;
                            if constexpr (TWO) {
                                const uint4 y = h < all ? from[H / 4] : make_uint4(0u, 0u, 0u, 0u);
                                qb2[nt][0] = y.x, qb2[nt][1] = y.y, qb2[nt][2] = y.z, qb2[nt][3] = y.w;
                            }
                        }
                    }
            }
            const bool turned = ONE && 16 * d % H < ROT;
#pragma unroll
            for (int kt = 0; kt < S / 16; ++kt) {
                uint32_t ka[4], ka2[4];
                load4(ka, key_at(kt * 16 + (lane & 15), d) + (lane >> 4) * 8);
                if (TWO && turned) load4(ka2, key_at(kt * 16 + (lane & 15), d) + S * LR + (lane >> 4) * 8);
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        product(c[kt][nt], ka[2 * j], ka[2 * j + 1], QS ? qb[nt][d % 2 * 2 + j] : qr[nt][2 * d + j]);
                        if constexpr (TWO) {
                            product(c[kt][nt], ka[2 * j], ka[2 * j + 1], QS ? qb2[nt][d % 2 * 2 + j] : qr2[nt][2 * d + j]);
                            if (turned) product(c[kt][nt], ka2[2 * j], ka2[2 * j + 1], QS ? qb[nt][d % 2 * 2 + j] : qr[nt][2 * d + j]);
                        }
                    }
            }
        }

        // ---- softmax ----
        uint32_t w16[S / 16][NT][2], w2[S / 16][NT][2];   // the weights in FP16, as the scores lie
        float fade[NT][2];
        bool fades = false;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float high = -INFINITY;
#pragma unroll
                for (int kt = 0; kt < S / 16; ++kt)
#pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        const int64_t key = k0 + kt * 16 + g + 8 * b;
                        float& x = c[kt][nt][2 * b + e];
                        if (!(live[nt][e] && key >= see0[nt][e] && key <= see1[nt][e])) x = -INFINITY;
                        high = fmaxf(high, x);
                    }
#pragma unroll
                for (int x = 4; x < 32; x <<= 1) high = fmaxf(high, __shfl_xor_sync(0xffffffffu, high, x));
                const float next = fmaxf(top[nt][e], high);
                // what was summed before fades by exp(top - next); nothing was, or nothing changes
                fade[nt][e] = top[nt][e] == -INFINITY ? 0.0f : next == top[nt][e] ? 1.0f : expf(top[nt][e] - next);
                fades = fades || fade[nt][e] != 1.0f;
#pragma unroll
                for (int kt = 0; kt < S / 16; ++kt)
#pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        float& x = c[kt][nt][2 * b + e];
                        x = x == -INFINITY ? 0.0f : expf(x - next);
                    }
#pragma unroll
                for (int kt = 0; kt < S / 16; ++kt)
#pragma unroll
                    for (int b = 0; b < 2; ++b)
                        if (e == 1) {
                            split(c[kt][nt][2 * b], c[kt][nt][2 * b + 1], w16[kt][nt][b], w2[kt][nt][b]);
                            if constexpr (!TWO) {
                                const float2 r = unpack(w16[kt][nt][b]);   // the weights the cores multiply by
                                c[kt][nt][2 * b] = r.x, c[kt][nt][2 * b + 1] = r.y;
                            }
                        }
                top[nt][e] = next;
            }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float more = 0.0f;
#pragma unroll
                for (int kt = 0; kt < S / 16; ++kt) more += c[kt][nt][e] + c[kt][nt][2 + e];
#pragma unroll
                for (int x = 4; x < 32; x <<= 1) more += __shfl_xor_sync(0xffffffffu, more, x);
                sum[nt][e] = __fmaf_rn(sum[nt][e], fade[nt][e], more);
            }
        // the weights as the sums read them: lane (g, l) takes keys 2 l and 2 l + 1 of an eight for query g
        uint32_t pb[NT][S / 8], pb2[NT][S / 8];
        const auto turn = [&](uint32_t w) {
            const uint32_t x = __shfl_sync(0xffffffffu, w, 8 * l + (g >> 1)), y = __shfl_sync(0xffffffffu, w, 8 * l + 4 + (g >> 1));
            return (g & 1) ? (x >> 16) | (y & 0xffff0000u) : (x & 0xffffu) | (y << 16);
        };
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int k8 = 0; k8 < S / 8; ++k8) {
                pb[nt][k8] = turn(w16[k8 / 2][nt][k8 % 2]);
                if constexpr (TWO) pb2[nt][k8] = turn(w2[k8 / 2][nt][k8 % 2]);
            }

        // ---- sums ----
        if (__any_sync(0xffffffffu, fades)) {
#pragma unroll
            for (int vt = 0; vt < HD / 16; ++vt)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                    for (int i = 0; i < 4; ++i) o[vt][nt][i] *= fade[nt][i & 1];
        }
#pragma unroll
        for (int k8 = 0; k8 < S / 8; ++k8)
#pragma unroll
            for (int v = 0; v < HD / 32; ++v) {
                uint32_t va[4];
                load4_turned(va, vs + (k8 * 8 + (lane & 7)) * LD + 32 * v + (lane >> 3) * 8);
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        product(o[2 * v + j][nt], va[2 * j], va[2 * j + 1], pb[nt][k8]);
                        if constexpr (TWO) product(o[2 * v + j][nt], va[2 * j], va[2 * j + 1], pb2[nt][k8]);
                    }
            }
    }

#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = i & 1, h = first + (warp * NT + nt) * 8 + 2 * l + e;
            if (h >= all) continue;
            const size_t at = place(h) + g + 8 * (i >> 1);
            if (scratch != nullptr) {
                float* to = scratch + (place(h) / HD * parts.count + blockIdx.z) * (HD + 2);
                if (g == 0 && i < 2) to[0] = top[nt][e], to[1] = sum[nt][e];   // lanes 0 to 3 hold a tile's eight queries
#pragma unroll
                for (int vt = 0; vt < HD / 16; ++vt) to[2 + g + 8 * (i >> 1) + 16 * vt] = o[vt][nt][i];
                continue;
            }
            const float inv = sum[nt][e] > 0.0f ? 1.0f / sum[nt][e] : 0.0f;
#pragma unroll
            for (int vt = 0; vt < HD / 16; ++vt) {
                float x = o[vt][nt][i] * inv;
                if (a.gate) x /= 1.0f + expf(-a.gate[at + 16 * vt]);
                a.out[at + 16 * vt] = x;
            }
        }
}

/// A query head of a row, block (row * n_head + head): its parts joined in rising order, each part's weight exp(top - the largest) once.
__global__ void __launch_bounds__(kJoin) join_kernel(Cores a, Parts parts, const float* __restrict__ scratch) {
    __shared__ float weight[kMostParts + 1];
    __shared__ float total;
    const int hd = a.sh.hd, row = blockIdx.x / a.sh.n_head;
    const int64_t last = a.last >= 0 ? a.last : a.pos0 + row, begin = a.sh.window > 0 && last - a.sh.window + 1 > 0 ? last - a.sh.window + 1 : 0;
    const int p0 = static_cast<int>(begin / parts.keys - parts.first), p1 = static_cast<int>(last / parts.keys - parts.first);
    const float* part = scratch + static_cast<size_t>(blockIdx.x) * parts.count * (hd + 2);
    if (threadIdx.x == 0) {
        float high = -INFINITY, sum = 0.0f;
        for (int p = p0; p <= p1; ++p) high = fmaxf(high, part[static_cast<size_t>(p) * (hd + 2)]);
        for (int p = p0; p <= p1; ++p) {
            const float m = part[static_cast<size_t>(p) * (hd + 2)];
            weight[p - p0] = m == -INFINITY ? 0.0f : m == high ? 1.0f : expf(m - high);
            sum = __fmaf_rn(part[static_cast<size_t>(p) * (hd + 2) + 1], weight[p - p0], sum);
        }
        total = sum;
    }
    __syncthreads();
    const float inv = total > 0.0f ? 1.0f / total : 0.0f;
    for (int d = threadIdx.x; d < hd; d += kJoin) {
        float x = 0.0f;
        for (int p = p0; p <= p1; ++p) x = __fmaf_rn(part[static_cast<size_t>(p) * (hd + 2) + 2 + d], weight[p - p0], x);
        x *= inv;
        const size_t at = static_cast<size_t>(blockIdx.x) * hd + d;
        if (a.gate) x /= 1.0f + expf(-a.gate[at]);
        a.out[at] = x;
    }
}

/// The shared memory a block may ask for on the current card.
size_t shared_room() {
    int device = 0;
    cudaDeviceProp p;
    if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&p, device) != cudaSuccess) return 0;
    return p.sharedMemPerBlockOptin;
}

template <int HD, int NT, int W, int S, int QS, bool ONE, bool TWO>
bool launch(const Cores& a, int rows, const Parts& parts, float* scratch, size_t most, cudaStream_t s) {
    using P = Plan<HD, NT, W, S, QS, ONE, TWO>;
    if (P::kShared > most) return false;
    const int all = rows * (a.sh.n_head / a.sh.n_kv);
    cudaFuncSetAttribute(cores_kernel<HD, NT, W, S, QS, ONE, TWO>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(P::kShared));
    const dim3 grid(static_cast<unsigned>(a.sh.n_kv), static_cast<unsigned>((all + P::QB - 1) / P::QB), static_cast<unsigned>(scratch ? parts.count : 1));
    cores_kernel<HD, NT, W, S, QS, ONE, TWO><<<grid, P::T, P::kShared, s>>>(a, rows, parts, scratch);
    return true;
}

/// Whether a block may keep its queries where its sums go later: that place holds nothing the call still reads.
bool out_is_free(const Cores& a, int rows) {
    const size_t floats = static_cast<size_t>(rows) * a.sh.n_head * a.sh.hd;
    return a.gate == nullptr && (a.out + floats <= a.q || a.q + floats <= a.out);
}
/// Heads of 512: the queries in shared memory where a block has room for 8 warps of them with one rounding and 4 with two
/// terms (100 KB a block: RTX 30). With less (64 KB: RTX 20) 4 and 2 warps would fit, and 8 warps with the queries in the
/// output's place are faster: measured on an RTX 2070 at 8,192 keys, 28 to 24 us a row with one rounding and 110 to 44 with
/// two terms; on an RTX 3070 the same plan took 10 to 12 and 26 to 42, so it keeps the queries in shared memory.
template <bool TWO>
void launch_512(const Cores& a, int rows, const Parts& parts, float* scratch, cudaStream_t s) {
    const size_t most = shared_room();
    constexpr int kWide = TWO ? 4 : 8;
    if (launch<512, 1, kWide, 16, 1, true, TWO>(a, rows, parts, scratch, most, s)) return;
    if (out_is_free(a, rows) && launch<512, 1, 8, 16, 2, true, TWO>(a, rows, parts, scratch, most, s)) return;
    (void) launch<512, 1, kWide / 2, 16, 1, true, TWO>(a, rows, parts, scratch, most, s);
}
/// A few rows: two terms.
void launch_few(const Cores& a, int rows, const Parts& parts, float* scratch, cudaStream_t s) {
    const size_t most = shared_room();
    if (a.sh.hd == 128) (void) launch<128, 1, 16, 64, 0, false, true>(a, rows, parts, scratch, most, s);
    else if (a.sh.hd == 256) (void) launch<256, 1, 8, 32, 0, false, true>(a, rows, parts, scratch, most, s);
    else launch_512<true>(a, rows, parts, scratch, s);
}
/// A prompt's rows: with one rounding, or in two terms as a few rows have them, without parts: every row's keys in one pass.
void launch_prompt(const Cores& a, int rows, bool two, cudaStream_t s) {
    const Parts none;
    if (two) launch_few(a, rows, none, nullptr, s);
    else if (a.sh.hd == 256) (void) launch<256, 1, 8, 32, 0, false, false>(a, rows, none, nullptr, shared_room(), s);
    else launch_512<false>(a, rows, none, nullptr, s);
}
/// The parts of a row at `pos`: kPartKeys keys each, doubled until the row has at most kMostParts.
constexpr int64_t kPartKeys = 256;
Parts parts_of(const Cores& a, int64_t pos) {
    const int64_t last = a.last >= 0 ? a.last : pos, begin = a.sh.window > 0 && last - a.sh.window + 1 > 0 ? last - a.sh.window + 1 : 0;
    Parts p;
    p.keys = kPartKeys;
    while (last / p.keys - begin / p.keys + 1 > kMostParts) p.keys *= 2;
    p.first = begin / p.keys, p.count = static_cast<int>(last / p.keys - p.first + 1);
    return p;
}
/// Rows from `at` on that take the parts' size of row `at`, and the parts of all of them.
int same_parts(const Cores& a, int at, int rows, Parts& all) {
    all = parts_of(a, a.pos0 + at);
    int n = 1;
    for (; at + n < rows; ++n) {
        const Parts p = parts_of(a, a.pos0 + at + n);
        if (p.keys != all.keys) break;
        const int64_t end = std::max(all.first + all.count, p.first + p.count);
        all.first = std::min(all.first, p.first), all.count = static_cast<int>(end - all.first);
    }
    return n;
}

}  // namespace

bool cores_can(const Cores& a, const char*& why) {
    const Shape& sh = a.sh;
    const bool one = a.kv.k == nullptr;
    why = nullptr;
    if (!core::device_tensor_cores()) why = "a card without FP16 tensor cores";
    else if (sh.n_kv < 1 || sh.n_head % sh.n_kv != 0) why = "query heads that are not whole groups of a key head";
    else if (sh.hd != 128 && sh.hd != 256 && sh.hd != 512) why = "heads of 128, 256 or 512 values";
    else if (one != (sh.hd == 512) || (one && (sh.rot * 8 != sh.hd || a.k_weight == nullptr || a.rope.lo == nullptr)))
        why = "heads of 512 only with keys from the values and an eighth of the width rotated, narrower ones only with keys of their own";
    else if (a.kv.cap < 64) why = "a cache of fewer than 64 cells";
    else if (sh.hd == 512 && shared_room() < std::max(Plan<512, 1, 4, 16, 1, true, false>::kShared, Plan<512, 1, 2, 16, 1, true, true>::kShared)) why = "too little shared memory a block";
    return why == nullptr;
}

void attend_on_cores(const Cores& a, int rows, bool two, void* stream) {
    if (rows <= 0) return;
    const char* why = nullptr;
    if (!cores_can(a, why)) throw std::invalid_argument(std::string("oldgpu gqa attend_on_cores: ") + why);
    if (a.sh.hd == 128) throw std::invalid_argument("oldgpu gqa attend_on_cores: no plan for heads of 128 values");
    launch_prompt(a, rows, two, static_cast<cudaStream_t>(stream));
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("oldgpu gqa attend_on_cores: ") + cudaGetErrorString(e));
}

size_t cores_scratch_floats(const Cores& a, int rows) {
    return static_cast<size_t>(rows) * a.sh.n_head * (kMostParts + 1) * (a.sh.hd + 2);
}

void attend_few_on_cores(const Cores& a, int rows, float* scratch, void* stream) {
    if (rows <= 0) return;
    const char* why = nullptr;
    if (!cores_can(a, why)) throw std::invalid_argument(std::string("oldgpu gqa attend_few_on_cores: ") + why);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const size_t width = static_cast<size_t>(a.sh.n_head) * a.sh.hd;
    for (int at = 0; at < rows;) {
        Parts parts;
        const int n = same_parts(a, at, rows, parts);
        Cores b = a;
        b.q += at * width, b.out += at * width, b.pos0 += at;
        if (b.gate) b.gate += at * width;
        launch_few(b, n, parts, scratch, s);
        join_kernel<<<static_cast<unsigned>(n * a.sh.n_head), kJoin, 0, s>>>(b, parts, scratch);
        at += n;
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("oldgpu gqa attend_few_on_cores: ") + cudaGetErrorString(e));
}

}  // namespace basalt::oldgpu::gqa
