// src/models/gemma4/oldgpu/attend.cu - see kernels.hpp, attend(): the FP32 attention, for cards without FP16 tensor cores.
//
// A block takes one part (row_math.hpp parts_of) of one key head for up to 8 NQ queries, tile by tile of 256 keys. It works as
// a matrix product does: the tile's keys and the queries are staged in shared memory a slice of 32 values at a time, and a
// thread holds the scores of 8 keys for NQ queries, so that three reads of shared memory serve 32 products; then the values
// are staged a few keys at a time, and a thread holds the sums of HD / 32 values for NQ queries. A row alone in a block used
// to have each thread read a key of its own from the card's memory, two bytes at a time.
//
// The sums are those of a row alone, term by term: a score adds the values i and i + HD / 2 for rising i; the weights of a
// tile add up in warps of 32 keys and then warp by warp; a value's sum takes the keys in rising order. So a row's bits do not
// depend on the rows beside it, nor on NQ.
#include "models/gemma4/oldgpu/kernels.hpp"

#include "models/gemma4/oldgpu/row_math.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::models::gemma4::oldgpu {
namespace {

using basalt::backend::expert_math::exp_any;
using basalt::backend::expert_math::fma32;
using row::kParts;
using row::kTile;

/// What a call's rows share: tiles a part, the first part of the first row, the parts a row has room for in the scratch.
struct Grid {
    int per = 1;
    int64_t part0 = 0;
    int slots = 1;
};
/// Floats of scratch a (query head, part) takes: the sums, then the largest score and the weights' sum.
__host__ __device__ __forceinline__ constexpr int slot_floats(int hd) { return hd + 4; }

__device__ __forceinline__ void widen(const uint4& x, float (&v)[8]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 y = __half22float2(*reinterpret_cast<const __half2*>(&(&x.x)[i]));
        v[2 * i] = y.x, v[2 * i + 1] = y.y;
    }
}
template <int NQ>
__device__ __forceinline__ void read(const float* from, float (&v)[NQ]) {
    if constexpr (NQ == 4) {
        const float4 x = *reinterpret_cast<const float4*>(from);
        v[0] = x.x, v[1] = x.y, v[2] = x.z, v[3] = x.w;
    } else if constexpr (NQ == 2) {
        const float2 x = *reinterpret_cast<const float2*>(from);
        v[0] = x.x, v[1] = x.y;
    } else {
        v[0] = *from;
    }
}

// grid (group of rows, key head, part), T threads. A thread has NQ queries, its query place tq times NQ on, and, of a tile, KT
// keys, or of the sums D values, its key place tk times that many on. A warp's lanes hold 32 neighbouring keys.
template <int HD, bool ONE, int NQ, int T>
__global__ void __launch_bounds__(T) attend_kernel(Attend a, Grid grid, int rows, float* __restrict__ scratch) {
    constexpr int H = HD / 2, QB = 8 * NQ, kSlice = 32, kStep = 8192 / HD, KT = 8 * kTile / T, D = 8 * HD / T, KL = 32 / KT;
    __shared__ __align__(16) float wide[8192];     // a slice of the keys [kSlice][256], or some keys' values [kStep][HD]
    __shared__ __align__(16) float narrow[kSlice * QB];   // the queries' slice [kSlice][QB], or those keys' weights [kStep][QB]
    __shared__ float each[kTile / 32][QB];
    const LayerShape& sh = a.sh;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    // KL key places in a warp, and 32 / KL query places; the warps that share 32 keys hold the other query places
    const int tk = lane / (32 / KL) + warp / (T / kTile) * KL, tq = lane % (32 / KL) + warp % (T / kTile) * (32 / KL);
    const int G = sh.n_head / sh.n_kv, h = blockIdx.y;
    const int in_block = QB / G, r0 = blockIdx.x * in_block, live = min(in_block, rows - r0);
    const int64_t part = grid.part0 + blockIdx.z;
    const auto last_of = [&](int r) { return a.seen >= 0 ? a.seen : a.pos0 + r; };
    const auto first_of = [&](int r) { return sh.window > 0 && last_of(r) - sh.window + 1 > 0 ? last_of(r) - sh.window + 1 : int64_t{0}; };
    const int64_t all0 = first_of(r0), all1 = last_of(r0 + live - 1);
    if (all1 < part * grid.per * kTile || all0 >= (part + 1) * grid.per * kTile) return;
    const auto query = [&](int n) { return a.q + (static_cast<size_t>(r0 + n / G) * sh.n_head + static_cast<size_t>(h) * G + n % G) * HD; };
    int first[NQ], last[NQ];   // of the keys a query sees; a context is below 2^31
    float M[NQ], L[NQ], A[NQ][D];
#pragma unroll
    for (int n = 0; n < NQ; ++n) {
        const int r = (NQ * tq + n) / G;
        first[n] = r < live ? static_cast<int>(first_of(r0 + r)) : 1, last[n] = r < live ? static_cast<int>(last_of(r0 + r)) : 0;
        M[n] = -INFINITY, L[n] = 0.0f;
#pragma unroll
        for (int d = 0; d < D; ++d) A[n][d] = 0.0f;
    }
    const uint16_t* const V = static_cast<const uint16_t*>(a.kv.v) + static_cast<size_t>(h) * HD;
    const uint16_t* const K = ONE ? V : static_cast<const uint16_t*>(a.kv.k) + static_cast<size_t>(h) * HD;
    const size_t stride = static_cast<size_t>(sh.n_kv) * HD;

    for (int ti = 0; ti < grid.per; ++ti) {
        const int64_t base = (part * grid.per + ti) * kTile, cell0 = base % a.kv.cap;
        if (all1 < base || all0 >= base + kTile) continue;
        const int j0 = static_cast<int>(max(all0 - base, int64_t{0})), j1 = static_cast<int>(min(all1 - base, int64_t{kTile - 1}));   // the block's keys
        const auto cell = [&](int j) {
            const int64_t c = cell0 + j;
            return static_cast<size_t>(c >= a.kv.cap ? c - a.kv.cap : c) * stride;
        };
        // ---- scores ----
        float s[NQ][KT];
#pragma unroll
        for (int n = 0; n < NQ; ++n)
#pragma unroll
            for (int j = 0; j < KT; ++j) s[n][j] = 0.0f;
        constexpr int kP = 2 * kTile / T;   // pairs of pieces of eight values a thread stages a slice
        const int kj = t % kTile, e0 = t / kTile;
        const bool mine = kj >= j0 && kj <= j1;
        const uint16_t* const key = K + (mine ? cell(kj) : 0);
        uint4 next[2 * kP];
        constexpr int kQ = (QB * (kSlice / 2) + T - 1) / T;   // pairs of a query's values a thread stages a slice
        float2 nq[kQ];
        const auto fetch = [&](int i) {
#pragma unroll
            for (int e = 0; e < kQ; ++e) {
                const int x = e * T + t, n = x / (kSlice / 2);
                if (x >= QB * (kSlice / 2)) continue;
                const bool has = n / G < live;
                const float* q = query(has ? n : 0) + i + x % (kSlice / 2);
                nq[e] = has ? make_float2(q[0], q[H]) : make_float2(0.0f, 0.0f);
            }
            if (!mine) return;
#pragma unroll
            for (int e = 0; e < kP; ++e) next[e] = *reinterpret_cast<const uint4*>(key + i + 8 * (e0 + e)), next[kP + e] = *reinterpret_cast<const uint4*>(key + H + i + 8 * (e0 + e));
        };
        fetch(0);
        for (int i0 = 0; i0 < H; i0 += kSlice / 2) {
            // a key a thread: its values i and i + H of i0 .. i0 + 15
#pragma unroll
            for (int e = 0; e < kP; ++e) {
                float x[8], y[8];
                widen(next[e], x), widen(next[kP + e], y);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int at = i0 + 8 * (e0 + e) + i, to = (16 * (e0 + e) + 2 * i) * kTile + kj;
                    float ka = x[i], kb = y[i];
                    if constexpr (ONE) {
                        ka *= a.k_norm[at], kb *= a.k_norm[at + H];
                        if (at < sh.rot) {
                            const int64_t kp = base + kj;
                            const float2 lo = reinterpret_cast<const float2*>(a.rope.lo)[static_cast<size_t>(kp & 255) * H + at];
                            const float2 hi = reinterpret_cast<const float2*>(a.rope.hi)[static_cast<size_t>(kp >> 8) * H + at];
                            float c, sn;
                            row::angle(hi.x, hi.y, lo.x, lo.y, c, sn);
                            row::turn(ka, kb, c, sn);
                        }
                    }
                    wide[to] = mine ? ka : 0.0f, wide[to + kTile] = mine ? kb : 0.0f;
                }
            }
#pragma unroll
            for (int e = 0; e < kQ; ++e)
                if (const int x = e * T + t, n = x / (kSlice / 2), at = x % (kSlice / 2) * 2; x < QB * (kSlice / 2)) narrow[at * QB + n] = nq[e].x, narrow[(at + 1) * QB + n] = nq[e].y;
            __syncthreads();
            if (i0 + kSlice / 2 < H) fetch(i0 + kSlice / 2);
#pragma unroll
            for (int d = 0; d < kSlice; ++d) {
                float q[NQ];
                read(narrow + d * QB + NQ * tq, q);
#pragma unroll
                for (int j = 0; j < KT; j += 4) {
                    float k[4];
                    read(wide + d * kTile + KT * tk + j, k);
#pragma unroll
                    for (int n = 0; n < NQ; ++n)
#pragma unroll
                        for (int i = 0; i < 4; ++i) s[n][j + i] = fma32(q[n], k[i], s[n][j + i]);
                }
            }
            __syncthreads();
        }
        // ---- softmax: the largest score so far, what was summed before fades, the tile's weights ----
        const bool front = lane / (32 / KL) == 0;   // the lanes that speak for their warp
        const int keys32 = warp / (T / kTile);
#pragma unroll
        for (int n = 0; n < NQ; ++n) {
            float m = -INFINITY;
#pragma unroll
            for (int j = 0; j < KT; ++j)
                if (const int kp = static_cast<int>(base) + KT * tk + j; kp >= first[n] && kp <= last[n]) m = fmaxf(m, s[n][j]);
#pragma unroll
            for (int o = 16; o >= 32 / KL; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            if (front) each[keys32][NQ * tq + n] = m;
        }
        __syncthreads();
        float f[NQ], w[NQ];
#pragma unroll
        for (int n = 0; n < NQ; ++n) {
            float m = M[n];
#pragma unroll
            for (int x = 0; x < kTile / 32; ++x) m = fmaxf(m, each[x][NQ * tq + n]);
            f[n] = M[n] == -INFINITY ? 0.0f : exp_any(M[n] - m);
            M[n] = m;
            float v[KT];
#pragma unroll
            for (int j = 0; j < KT; ++j) {
                const int kp = static_cast<int>(base) + KT * tk + j;
                v[j] = s[n][j] = kp >= first[n] && kp <= last[n] ? exp_any(s[n][j] - m) : 0.0f;
            }
            // the 32 keys' tree: i and i ^ 16, then ^ 8, ^ 4, ^ 2, ^ 1, first across the lanes and then within one
#pragma unroll
            for (int o = 16; o >= 32 / KL; o >>= 1)
#pragma unroll
                for (int j = 0; j < KT; ++j) v[j] += __shfl_xor_sync(0xffffffffu, v[j], o);
#pragma unroll
            for (int o = KT / 2; o; o >>= 1)
#pragma unroll
                for (int j = 0; j < o; ++j) v[j] += v[j + o];
            w[n] = v[0];
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < NQ; ++n)
            if (front) each[keys32][NQ * tq + n] = w[n];
        __syncthreads();
#pragma unroll
        for (int n = 0; n < NQ; ++n) {
            float sum = 0.0f;
#pragma unroll
            for (int x = 0; x < kTile / 32; ++x) sum += each[x][NQ * tq + n];
            L[n] = fma32(L[n], f[n], sum);
#pragma unroll
            for (int d = 0; d < D; ++d) A[n][d] *= f[n];
        }
        // ---- the values' sums ----
        const auto values = [&](int k0) {   // 1,024 pieces of eight values
#pragma unroll
            for (int e = 0; e < 1024 / T; ++e) {
                const int x = e * T + t, j = k0 + x / (HD / 8);
                next[e] = j >= j0 && j <= j1 ? *reinterpret_cast<const uint4*>(V + cell(j) + x % (HD / 8) * 8) : make_uint4(0u, 0u, 0u, 0u);
            }
        };
        const int k_from = j0 / kStep * kStep;
        values(k_from);
        for (int k0 = k_from; k0 <= j1; k0 += kStep) {
            __syncthreads();   // the step before has read its values
#pragma unroll
            for (int e = 0; e < 1024 / T; ++e) {
                float v[8];
                widen(next[e], v);
                float4* to = reinterpret_cast<float4*>(wide + (e * T + t) * 8);
                to[0] = make_float4(v[0], v[1], v[2], v[3]), to[1] = make_float4(v[4], v[5], v[6], v[7]);
            }
            if (KT * tk >= k0 && KT * tk < k0 + kStep)
#pragma unroll
                for (int j = 0; j < KT; ++j)
#pragma unroll
                    for (int n = 0; n < NQ; ++n) narrow[(KT * tk + j - k0) * QB + NQ * tq + n] = s[n][j];
            __syncthreads();
            if (k0 + kStep <= j1) values(k0 + kStep);
#pragma unroll
            for (int j = 0; j < kStep; ++j) {
                float p[NQ];
                read(narrow + j * QB + NQ * tq, p);
#pragma unroll
                for (int d = 0; d < D; d += 4) {
                    const float4 v = *reinterpret_cast<const float4*>(wide + j * HD + D * tk + d);
#pragma unroll
                    for (int n = 0; n < NQ; ++n)
                        A[n][d] = fma32(p[n], v.x, A[n][d]), A[n][d + 1] = fma32(p[n], v.y, A[n][d + 1]), A[n][d + 2] = fma32(p[n], v.z, A[n][d + 2]), A[n][d + 3] = fma32(p[n], v.w, A[n][d + 3]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int n = 0; n < NQ; ++n) {
        const int q = NQ * tq + n, r = q / G;
        if (r >= live) continue;
        const int64_t slot = part - first[n] / kTile / grid.per;
        if (slot < 0 || part > last[n] / kTile / grid.per) continue;
        float* out = scratch + ((static_cast<size_t>(r0 + r) * sh.n_head + static_cast<size_t>(h) * G + q % G) * grid.slots + slot) * slot_floats(HD);
#pragma unroll
        for (int d = 0; d < D; d += 4) *reinterpret_cast<float4*>(out + D * tk + d) = make_float4(A[n][d], A[n][d + 1], A[n][d + 2], A[n][d + 3]);
        if (tk == 0) *reinterpret_cast<float2*>(out + HD) = make_float2(M[n], L[n]);
    }
}

// grid (row * n_head): a row's parts joined in rising order, each part's weight exp(M_part - M) computed once.
__global__ void __launch_bounds__(kTile) join_kernel(Attend a, int slots, const float* __restrict__ scratch) {
    __shared__ float wt[kParts];
    __shared__ float total;
    const LayerShape& sh = a.sh;
    const int hd = sh.hd, room = slot_floats(hd);
    const row::Parts parts = row::parts_of(a.pos0 + blockIdx.x / sh.n_head, a.seen, sh.window);
    const float* part = scratch + static_cast<size_t>(blockIdx.x) * slots * room;
    float* out = a.out + static_cast<size_t>(blockIdx.x) * hd;
    if (threadIdx.x == 0) {
        float M = -INFINITY;
        for (int c = 0; c < parts.n; ++c) M = fmaxf(M, part[static_cast<size_t>(c) * room + hd]);
        float L = 0.0f;
        for (int c = 0; c < parts.n; ++c) {
            const float m = part[static_cast<size_t>(c) * room + hd];
            wt[c] = m == -INFINITY ? 0.0f : exp_any(m - M);
            L = fma32(part[static_cast<size_t>(c) * room + hd + 1], wt[c], L);
        }
        total = L;
    }
    __syncthreads();
    for (int d = threadIdx.x; d < hd; d += kTile) {
        float A = 0.0f;
        for (int c = 0; c < parts.n; ++c) A = fma32(part[static_cast<size_t>(c) * room + d], wt[c], A);
        out[d] = parts.n > 0 ? A / total : 0.0f;
    }
}

template <int HD, bool ONE>
void launch(const Attend& a, const Grid& g, int rows, int parts, float* scratch, cudaStream_t s) {
    const int group = a.sh.n_head / a.sh.n_kv;
    const auto grid = [&](int nq) { return dim3(static_cast<unsigned>((rows * group + 8 * nq - 1) / (8 * nq)), static_cast<unsigned>(a.sh.n_kv), static_cast<unsigned>(parts)); };
    if (rows * group <= 8) attend_kernel<HD, ONE, 1, 256><<<grid(1), 256, 0, s>>>(a, g, rows, scratch);
    else if (rows * group <= 16) attend_kernel<HD, ONE, 2, 256><<<grid(2), 256, 0, s>>>(a, g, rows, scratch);
    else attend_kernel<HD, ONE, 4, 512><<<grid(4), 512, 0, s>>>(a, g, rows, scratch);
}

}  // namespace

int attend_rows_at_once(const Attend& a, int rows, size_t floats) {
    const size_t part = static_cast<size_t>(a.sh.n_head) * static_cast<size_t>(slot_floats(a.sh.hd));
    const row::Parts first = row::parts_of(a.pos0, a.seen, a.sh.window);
    int slots = std::max(first.n, 1), n = 1;
    for (; n < rows; ++n) {   // rows of one grid of parts, whose parts the scratch holds
        const row::Parts p = row::parts_of(a.pos0 + n, a.seen, a.sh.window);
        slots = std::max(slots, p.n);
        if (p.per != first.per || static_cast<size_t>(n + 1) * part * static_cast<size_t>(slots) > floats) break;
    }
    const int whole = std::max(1, 32 * a.sh.n_kv / a.sh.n_head);   // the rows of a full block
    return n < rows && n > whole ? n / whole * whole : n;
}

size_t attend_scratch_floats(const LayerShape& sh) { return static_cast<size_t>(sh.n_head) * kParts * static_cast<size_t>(slot_floats(sh.hd)); }

void attend(const Attend& a, int rows, float* scratch, void* stream) {
    if (rows <= 0) return;
    const char* why = nullptr;
    if (!shape_known(a.sh, why)) throw std::invalid_argument(std::string("gemma4 attend: this runtime has ") + why);
    if (a.kv.cap < kTile) throw std::invalid_argument("gemma4 attend: a cache of fewer than 256 cells");
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const row::Parts p0 = row::parts_of(a.pos0, a.seen, a.sh.window), p1 = row::parts_of(a.pos0 + rows - 1, a.seen, a.sh.window);
    if (p0.per != p1.per) throw std::invalid_argument("gemma4 attend: rows of two grids of parts");
    Grid g;
    g.per = p0.per, g.part0 = p0.part0;
    for (int r = 0; r < rows; ++r) g.slots = std::max(g.slots, row::parts_of(a.pos0 + r, a.seen, a.sh.window).n);
    const int parts = p1.last < p0.first ? 0 : static_cast<int>(p1.part0 + p1.n - p0.part0);
    if (parts > 0) {
        if (a.sh.hd == 256) a.sh.one ? launch<256, true>(a, g, rows, parts, scratch, s) : launch<256, false>(a, g, rows, parts, scratch, s);
        else a.sh.one ? launch<512, true>(a, g, rows, parts, scratch, s) : launch<512, false>(a, g, rows, parts, scratch, s);
    }
    join_kernel<<<static_cast<unsigned>(rows * a.sh.n_head), kTile, 0, s>>>(a, g.slots, scratch);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("gemma4 attend: ") + cudaGetErrorString(e));
}

}  // namespace basalt::models::gemma4::oldgpu
