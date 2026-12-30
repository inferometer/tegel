// src/oldgpu/gqa_cores_teams.cu - see gqa_cores_teams.hpp.
//
// A block has TILES tiles of 8 queries, and SIDES warps for each. A step is 16 SIDES keys on the grid of positions, SIDES of
// gqa_cores.cu's:
//   staging  the step's values are copied to shared memory, with AHEAD while the step before is multiplied, into the other
//            of two places
//   keys     the rotated quarter of each key is derived from the staged values, once a block
//   scores   a warp takes 16 of the keys, over the head's width in rising order
//   softmax  every warp reads the scores of all sides and takes them one after the other, as gqa_cores.cu takes its steps
//   sums     a warp has 512 / SIDES of the values of its queries' outputs, over the step's keys in rising order
// Every product and sum is gqa_cores.cu's, in its order.
#include "oldgpu/gqa_cores_teams.hpp"

#include "oldgpu/gqa_cores.cuh"

#include <cuda_runtime.h>

#include <algorithm>

namespace basalt::oldgpu::gqa {
namespace {

constexpr int kWidth = 512, kHalf = kWidth / 2, kTurned = kWidth / 8;   // kTurned pairs (d, d + kHalf) of a key are rotated

template <int TILES, int SIDES, bool AHEAD>
struct Room {
    // Eight neighbouring rows have to reach different banks. A gap of eight values a row does it, and is the faster way; where
    // there is no room for it, a row's eights change places.
    static constexpr int kKeys = 16 * SIDES, kGap = AHEAD ? 8 : 0;
    __device__ __forceinline__ static int place(int row, int col) { return kGap ? col : col ^ ((row & 7) << 3); }
    uint16_t v[AHEAD ? 2 : 1][kKeys][kWidth + kGap];
    uint16_t k[2][kKeys][2 * kTurned + kGap];   // the rotated quarter, and what its rounding left
    float4 score[SIDES][TILES][32];      // of a side's 16 keys, as the products leave them
    float4 turn[kTurned / 2];            // the angles' upper table (gqa::rope_tables) for the 256 keys under way
    float4 weight[kTurned / 2];          // k_weight of the rotated values: pairs (d, d + kHalf)
};

template <int TILES, int SIDES, bool AHEAD>
__global__ void __launch_bounds__(TILES * SIDES * 32) teams_kernel(Cores a, int rows, Parts parts, float* __restrict__ scratch) {
    using R = Room<TILES, SIDES, AHEAD>;
    constexpr int T = TILES * SIDES * 32, kQueries = 8 * TILES, kKeys = R::kKeys, kMine = kWidth / SIDES;
    extern __shared__ __align__(16) uint4 room[];
    R& m = *reinterpret_cast<R*>(room);
    const Shape& sh = a.sh;
    const int t = threadIdx.x, lane = t & 31, g = lane >> 2, l = lane & 3, tile = (t >> 5) % TILES, side = (t >> 5) / TILES;
    const int kvh = blockIdx.x, group = sh.n_head / sh.n_kv, all = rows * group, first = blockIdx.y * kQueries;
    const auto place = [&](int i) { return static_cast<size_t>(i / group) * sh.n_head + static_cast<size_t>(kvh) * group + i % group; };   // a query's head of all
    const auto last_of = [&](int i) { return a.last >= 0 ? a.last : a.pos0 + i / group; };

    // ---- the block's keys: to its last query's last (one behind it is read as that one), of a few rows one part ----
    int64_t k_begin = 0, k_end = last_of(min(first + kQueries, all) - 1);
    if (scratch != nullptr) k_begin = (parts.first + blockIdx.z) * parts.keys, k_end = min(k_end, k_begin + parts.keys - 1);

    uint32_t q[kWidth / 8], q2[kWidth / 8];   // query g's values 8 d + 2 l and the next, and what their rounding left
    {
        const int h = first + tile * 8 + g;
        const float* const from = a.q + place(min(h, all - 1)) * kWidth + 2 * l;
#pragma unroll
        for (int d = 0; d < kWidth / 8; ++d) {
            float2 x = h < all ? *reinterpret_cast<const float2*>(from + 8 * d) : make_float2(0.0f, 0.0f);
            if (8 * d % kHalf >= kTurned) {   // a key's plain values are V * k_weight: the weight goes into the query
                const float2 n = *reinterpret_cast<const float2*>(a.k_weight + 8 * d + 2 * l);
                x.x *= n.x, x.y *= n.y;
            }
            two_terms(x.x, x.y, q[d], q2[d]);
        }
    }
    int64_t see[2];   // the last key of the tile's queries 2 l and 2 l + 1, -1 for one that is not there
    float top[2], sum[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int h = first + tile * 8 + 2 * l + e;
        see[e] = h < all ? last_of(h) : -1, top[e] = -INFINITY, sum[e] = 0.0f;
    }
    float o[kMine / 16][4];   // tile vt of the warp's values: {value 16 vt + g: queries 2 l, 2 l + 1; value 16 vt + g + 8: the same}
#pragma unroll
    for (int vt = 0; vt < kMine / 16; ++vt)
#pragma unroll
        for (int i = 0; i < 4; ++i) o[vt][i] = 0.0f;

    for (int i = t; i < kTurned / 2; i += T) {
        const float2 x = reinterpret_cast<const float2*>(a.k_weight)[i], y = reinterpret_cast<const float2*>(a.k_weight + kHalf)[i];
        m.weight[i] = make_float4(x.x, x.y, y.x, y.y);
    }
    const auto copy = [&](int to, int64_t k0) {
        const int64_t cell0 = k0 % a.kv.cap;
#pragma unroll
        for (int i = 0; i < kKeys * (kWidth / 8) / T; ++i) {
            const int j = (i * T + t) / (kWidth / 8), col = t % (kWidth / 8) * 8;
            int64_t c = cell0 + (min(k0 + j, k_end) - k0);
            if (c >= a.kv.cap) c -= a.kv.cap;
            copy16(&m.v[to][j][R::place(j, col)], static_cast<const uint16_t*>(a.kv.v) + (static_cast<size_t>(c) * sh.n_kv + kvh) * kWidth + col);
        }
        commit_copies();
    };

    if (k_begin <= k_end) copy(0, k_begin);
    int at = 0;
    for (int64_t k0 = k_begin; k0 <= k_end; k0 += kKeys) {
        if (!AHEAD && k0 != k_begin) {
            __syncthreads();   // the step before has read its values
            copy(0, k0);
        }
        wait_copies();
        if (k0 % 256 == 0)
            for (int i = t; i < kTurned / 2; i += T) m.turn[i] = reinterpret_cast<const float4*>(a.rope.hi + static_cast<size_t>(k0 >> 8) * kHalf * 2)[i];
        __syncthreads();   // the values are there, and the step before is done with the keys and, with AHEAD, the other place
#pragma unroll
        for (int i = 0; i < kKeys * (kTurned / 8) / T; ++i) {
            const int p = i * T + t, j = p / (kTurned / 8), d0 = p % (kTurned / 8) * 8;
            uint32_t kx[2][4], ky[2][4];
            turn_eight(reinterpret_cast<const float4*>(a.rope.lo + static_cast<size_t>((k0 + j) & 255) * kHalf * 2) + d0 / 2, m.turn + d0 / 2, m.weight + d0 / 2,
                       *reinterpret_cast<const uint4*>(&m.v[at][j][R::place(j, d0)]), *reinterpret_cast<const uint4*>(&m.v[at][j][R::place(j, kHalf + d0)]), kx, ky);
#pragma unroll
            for (int z = 0; z < 2; ++z) {
                *reinterpret_cast<uint4*>(&m.k[z][j][R::place(j, d0)]) = make_uint4(kx[z][0], kx[z][1], kx[z][2], kx[z][3]);
                *reinterpret_cast<uint4*>(&m.k[z][j][R::place(j, kTurned + d0)]) = make_uint4(ky[z][0], ky[z][1], ky[z][2], ky[z][3]);
            }
        }
        if (AHEAD && k0 + kKeys <= k_end) copy(at ^ 1, k0 + kKeys);   // behind the angles' reads, which this step waits for
        __syncthreads();

        // ---- scores of the warp's 16 keys ----
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};   // {key g: queries 2 l, 2 l + 1; key g + 8: the same}
        const int row = 16 * side + (lane & 15), eight = (lane >> 4) * 8;
#pragma unroll
        for (int d = 0; d < kWidth / 16; ++d) {
            const int col = 16 * d;
            const bool turned = col % kHalf < kTurned;
            const int from = R::place(row, (turned && col >= kHalf ? col - kHalf + kTurned : col) + eight);   // the rotated values' halves lie side by side
            uint32_t ka[4], ka2[4];
            load4(ka, turned ? &m.k[0][row][from] : &m.v[at][row][from]);
            if (turned) load4(ka2, &m.k[1][row][from]);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                product(c, ka[2 * j], ka[2 * j + 1], q[2 * d + j]);
                product(c, ka[2 * j], ka[2 * j + 1], q2[2 * d + j]);
                if (turned) product(c, ka2[2 * j], ka2[2 * j + 1], q[2 * d + j]);
            }
        }
        m.score[side][tile][lane] = make_float4(c[0], c[1], c[2], c[3]);
        __syncthreads();

        // ---- softmax, 16 keys after the other ----
        uint32_t w[SIDES][2], w2[SIDES][2];   // [side][keys g or g + 8]: queries 2 l and 2 l + 1
        float fade[SIDES][2];
#pragma unroll
        for (int s = 0; s < SIDES; ++s) {
            const float4 x = m.score[s][tile][lane];
            float p[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float high = -INFINITY;
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    if (k0 + 16 * s + g + 8 * b > see[e]) p[2 * b + e] = -INFINITY;
                    high = fmaxf(high, p[2 * b + e]);
                }
#pragma unroll
                for (int far = 4; far < 32; far <<= 1) high = fmaxf(high, __shfl_xor_sync(0xffffffffu, high, far));
                const float next = fmaxf(top[e], high);
                fade[s][e] = top[e] == -INFINITY ? 0.0f : next == top[e] ? 1.0f : expf(top[e] - next);
#pragma unroll
                for (int b = 0; b < 2; ++b) p[2 * b + e] = p[2 * b + e] == -INFINITY ? 0.0f : expf(p[2 * b + e] - next);
                float more = p[e] + p[2 + e];
#pragma unroll
                for (int far = 4; far < 32; far <<= 1) more += __shfl_xor_sync(0xffffffffu, more, far);
                sum[e] = __fmaf_rn(sum[e], fade[s][e], more);
                top[e] = next;
            }
#pragma unroll
            for (int b = 0; b < 2; ++b) two_terms(p[2 * b], p[2 * b + 1], w[s][b], w2[s][b]);
        }

        // ---- sums of the warp's values; neighbours in the order go to different sums ----
#pragma unroll
        for (int s = 0; s < SIDES; ++s) {
            if (__any_sync(0xffffffffu, fade[s][0] != 1.0f || fade[s][1] != 1.0f)) {
#pragma unroll
                for (int vt = 0; vt < kMine / 16; ++vt)
#pragma unroll
                    for (int i = 0; i < 4; ++i) o[vt][i] *= fade[s][i & 1];
            }
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const uint32_t pb = weights_turned(w[s][b], g, l), pb2 = weights_turned(w2[s][b], g, l);
                const int key = 16 * s + 8 * b + (lane & 7), part = side * kMine + (lane >> 3) * 8;
#pragma unroll
                for (int vt = 0; vt < kMine / 16; vt += 4) {
                    uint32_t va[4], vb[4];
                    load4_turned(va, &m.v[at][key][R::place(key, part + 16 * vt)]), load4_turned(vb, &m.v[at][key][R::place(key, part + 16 * vt + 32)]);
                    product(o[vt], va[0], va[1], pb), product(o[vt + 1], va[2], va[3], pb);
                    product(o[vt + 2], vb[0], vb[1], pb), product(o[vt + 3], vb[2], vb[3], pb);
                    product(o[vt], va[0], va[1], pb2), product(o[vt + 1], va[2], va[3], pb2);
                    product(o[vt + 2], vb[0], vb[1], pb2), product(o[vt + 3], vb[2], vb[3], pb2);
                }
            }
        }
        if (AHEAD) at ^= 1;
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = i & 1, h = first + tile * 8 + 2 * l + e, col = side * kMine + g + 8 * (i >> 1);
        if (h >= all) continue;
        if (scratch != nullptr) {
            float* const to = scratch + (place(h) * parts.count + blockIdx.z) * (kWidth + 2);
            if (side == 0 && g == 0 && i < 2) to[0] = top[e], to[1] = sum[e];
#pragma unroll
            for (int vt = 0; vt < kMine / 16; ++vt) to[2 + col + 16 * vt] = o[vt][i];
            continue;
        }
        const float inv = sum[e] > 0.0f ? 1.0f / sum[e] : 0.0f;
#pragma unroll
        for (int vt = 0; vt < kMine / 16; ++vt) a.out[place(h) * kWidth + col + 16 * vt] = o[vt][i] * inv;
    }
}

template <int TILES, int SIDES, bool AHEAD>
void launch(const Cores& a, int rows, const Parts& parts, float* scratch, cudaStream_t s) {
    constexpr size_t kShared = sizeof(Room<TILES, SIDES, AHEAD>);
    static_assert(kShared <= kTeamRoom);
    const int all = rows * (a.sh.n_head / a.sh.n_kv);
    cudaFuncSetAttribute(teams_kernel<TILES, SIDES, AHEAD>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kShared));
    const dim3 grid(static_cast<unsigned>(a.sh.n_kv), static_cast<unsigned>((all + 8 * TILES - 1) / (8 * TILES)), static_cast<unsigned>(scratch ? parts.count : 1));
    teams_kernel<TILES, SIDES, AHEAD><<<grid, TILES * SIDES * 32, kShared, s>>>(a, rows, parts, scratch);
}

}  // namespace

bool attend_in_teams(const Cores& a, int rows, const Parts& parts, float* scratch, cudaStream_t s) {
    int device = 0;
    cudaDeviceProp p;
    if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&p, device) != cudaSuccess) return false;
    if (p.major < 8 || p.sharedMemPerBlockOptin < kTeamRoom || a.sh.hd != kWidth || a.kv.k != nullptr || a.sh.window > 0 || a.gate != nullptr) return false;
    if (scratch == nullptr) launch<4, 2, true>(a, rows, parts, nullptr, s);
    else if (rows * (a.sh.n_head / a.sh.n_kv) <= 8) launch<1, 4, false>(a, rows, parts, scratch, s);
    else return false;
    return true;
}

}  // namespace basalt::oldgpu::gqa
