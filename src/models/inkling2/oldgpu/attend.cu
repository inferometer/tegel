// src/models/inkling2/oldgpu/attend.cu - Inkling 2's attention on cards from Pascal to Ampere: a decoded row's keys in
// splits over many blocks, a prompt's rows on the tensor cores where the card has them.
// Adapted from PolyStrata src/poly/kernels_inkling.cu (MIT; see THIRD_PARTY_LICENSES).
#include "models/inkling2/oldgpu/cells.cuh"
#include "models/inkling2/oldgpu/kernels.hpp"

#include <algorithm>
#include <climits>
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
__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

constexpr int AT_DIM = kHeadDim, AT_PER = kPerGroup, AT_KEYS = 32, AT_MAX_REL = 32;
constexpr int AT_REL = 16;                       // the model's relative projections: attend() takes no other count
// The unsplit path's block. A GTX 1080 has no counters to say what holds a kernel up, so these come from its times and its
// instructions, with the same bits each (docs/oldgpu/INKLING2.md): 128 threads waited for every cache read they used, and
// 384 or 768 threads, or 4 or 12 tokens a block, were slower than this. A cell's address is a sum, not a 64-bit product,
// which that card computes in ten instructions; a key is read four values at a time; and the relative table's rows
// for a tile's distances are staged, where every lane of a warp read another row of it from the card's memory.
// The staged keys stay as the cache has them, a quarter or half of their size as numbers, so that three blocks run on
// a GTX 10's processor where two did; and the staged table lies like the keys, a warp's reads beside each other,
// where 16 of its lanes waited for the same bank of shared memory.
constexpr int AT_TOKENS = 8;                     // a block's tokens
constexpr int AT_PARTS = 2;                      // threads a dimension: each has a block's rows / AT_PARTS
constexpr int AT_THREADS = AT_DIM * AT_PARTS;
constexpr int AT_AHEAD = 8;                      // values a thread reads from the cache before it uses the first
constexpr int AT_MIN_SPLIT = 32;   // the smallest split: short contexts still fill the card
constexpr int AT_SPLITS = 64;      // a row's keys go in at most this many, and one more for a window's offset

struct AttnArgs {
    const float* q;
    const uint8_t* kc;
    const uint8_t* vc;
    RelBias rel;
    const float* sinks;
    long long pos;
    int rows, n_head, kv_heads, window, ring;
    float scale;
    int nslot;           // the splits a row's partials have room for
    float* out;
    const float* gate;   // out = o * sigmoid(gate)
    float* work;
};

// Ks holds the tile's keys as the cache has them, four values a quad, at (d/4) * AT_KEYS + key, so a thread's four
// consecutive dims of its own key are one read and the warp's 32 keys are 32 neighbouring ones; a key that is none
// is a quad of zero bits, which are zeros in both kinds of cell. Bs holds the table likewise. Ps holds the
// tile's scores key-major ([KEYS][R]) so the values' pass reads a row of them at a time.  The values are not staged:
// each is used once, and a block reads them coalesced.
constexpr int AT_SCALES = 2 * AT_KEYS * kScales;   // the scales of a tile's keys, then of its values, for cells that have them
template <class Cells>
constexpr size_t attn_smem(int tq) {
    const int r = tq * AT_PER;
    return AT_KEYS * (AT_DIM / 4) * sizeof(typename Cells::Quad) +
           sizeof(float) * (size_t(r) * AT_DIM + size_t(r) * AT_KEYS + size_t(r) * AT_REL +
                            3 * r + AT_SCALES + size_t(AT_KEYS + tq - 1) * AT_REL);
}

// The unsplit path: a block takes TQ tokens from blockIdx.z * TQ, the PER heads of group blockIdx.y, and all of
// the tokens' keys.  The keys go in tiles of AT_KEYS counted from position 0; a row's online softmax only takes
// the keys the row attends, so a key the row does not see changes nothing (its weight is exactly 0 and the row's
// max stays).  A block's shared memory lets two blocks run on a GTX 10's processor at once, so a block has AT_PARTS
// threads a dimension, each with its own rows, and a thread asks for all the cache cells of a step before it uses the
// first.  Every score and every output is still one thread's sum in the keys' and dimensions' order, whatever AT_PARTS,
// AT_TOKENS and AT_AHEAD are.
template <class Cells, int TQ>
__global__ void __launch_bounds__(AT_THREADS) attn_kernel(AttnArgs a) {
    constexpr int R = TQ * AT_PER, WARPS = AT_THREADS / WARP;
    constexpr int RPT = (R + WARPS - 1) / WARPS;   // scores a thread per tile
    constexpr int MINE = R / AT_PARTS;             // rows whose values a thread sums
    constexpr int QUADS = AT_DIM / 4;              // a key's reads of four values: a warp's
    constexpr int MY_QUADS = AT_KEYS * QUADS / AT_THREADS;   // those a thread brings of a tile
    constexpr int DISTS = AT_KEYS + TQ - 1;        // the distances between a tile's keys and the block's tokens
    static_assert(R % AT_PARTS == 0 && MINE % 4 == 0, "a thread's rows are whole reads of four");
    static_assert(QUADS == WARP && AT_KEYS * QUADS % AT_THREADS == 0 && DISTS * (AT_REL / 4) <= AT_THREADS, "the threads' shares of a tile");
    extern __shared__ __align__(16) float smem[];
    float* Qs = smem;                        // [R][DIM]
    float* Ps = Qs + R * AT_DIM;             // [KEYS][R]
    float* Rs = Ps + R * AT_KEYS;            // [R][REL]
    float* Ms = Rs + R * AT_REL;             // [R]
    float* Ls = Ms + R;                      // [R]
    float* As = Ls + R;                      // [R]
    float* Ss = As + R;                      // [2][KEYS][kScales]
    float* Bs = Ss + AT_SCALES;              // [REL / 4][DISTS][4]: the table's rows for the distances from d0 on
    auto* Ks = reinterpret_cast<typename Cells::Quad*>(Bs + DISTS * AT_REL);   // [DIM / 4][KEYS]

    const int tid = threadIdx.x, lane = tid % WARP, warp = tid / WARP;
    const int dim = tid % AT_DIM, part = tid / AT_DIM, r0 = part * MINE;
    const int g = blockIdx.y, t0 = blockIdx.z * TQ;
    const int nt = min(TQ, a.rows - t0);
    const long long p0 = a.pos + t0, plast = p0 + nt - 1;
    const long long kb = a.window > 0 && p0 >= a.window ? p0 - a.window + 1 : 0, ke = plast + 1;
    // A key outside [kb, ke) counts as zeros: its cache row may be anything, or lie past the cache, where the block's last key
    // is read for it. A tile's keys lie one after the other from its first; from key `lim` on they are a ring's first cells,
    // or those past the block's last key. Bytes from the tile's first key: `stride` a key, and for key `lim` `turn`, from
    // where it is `turn_step` a key.
    const int stride = a.kv_heads * int(Cells::kHeadBytes), turn_step = a.ring > 0 ? stride : 0;
    const uint8_t *const kc = Cells::head(a.kc, 0, a.kv_heads, g), *const vc = Cells::head(a.vc, 0, a.kv_heads, g);
    int lim = AT_KEYS, turn = 0;
    uint32_t live = 0;   // bit j: the tile's key j is one
    const auto cell = [&](const uint8_t* at, int j) { return at + (j < lim ? j * stride : turn + (j - lim) * turn_step); };

    // the queries, their relative-position projections; the rows' running max, sum and output
    for (int i = tid; i < R * AT_DIM; i += AT_THREADS) {
        const int r = i / AT_DIM, d = i % AT_DIM, t = r / AT_PER, h = g * AT_PER + r % AT_PER;
        Qs[i] = t < nt ? a.q[((size_t(t0) + t) * a.n_head + h) * AT_DIM + d] : 0.0f;
    }
    for (int i = tid; i < R * AT_REL; i += AT_THREADS) {
        const int r = i / AT_REL, j = i % AT_REL, t = r / AT_PER, h = g * AT_PER + r % AT_PER;
        Rs[i] = t < nt ? a.rel.r[((size_t(t0) + t) * a.n_head + h) * AT_REL + j] : 0.0f;
    }
    if (tid < R) {
        Ms[tid] = -INFINITY;
        Ls[tid] = 0.0f;
    }
    float acc[MINE];
#pragma unroll
    for (int r = 0; r < MINE; ++r) acc[r] = 0.0f;
    __syncthreads();

    const long long kt0 = kb < ke ? kb / AT_KEYS * AT_KEYS : ke;
    long long first = a.ring > 0 ? kt0 % a.ring : kt0;   // the cache row of a tile's first key
    for (long long kt = kt0; kt < ke; kt += AT_KEYS) {
        const uint8_t *const tk = kc + first * stride, *const tv = vc + first * stride;
        lim = int(min((long long) AT_KEYS, a.ring > 0 ? a.ring - first : plast - kt + 1));
        turn = a.ring > 0 ? (lim - a.ring) * stride : (lim - 1) * stride;
        {
            const int from = int(max(0LL, kb - kt)), to = int(min((long long) AT_KEYS, ke - kt));   // kt < ke, and kb < kt + AT_KEYS
            live = (to == AT_KEYS ? 0xffffffffu : (1u << to) - 1) & ~((1u << from) - 1);
        }
        // the tile's keys; a key outside [kb, ke) is zeros. All of a thread's reads are on their way before the first is
        // used: a warp waits for each read it uses.
        {
            typename Cells::Quad k[MY_QUADS];
#pragma unroll
            for (int u = 0; u < MY_QUADS; ++u) k[u] = Cells::quad(cell(tk, warp + u * WARPS), 4 * lane);
#pragma unroll
            for (int u = 0; u < MY_QUADS; ++u) {
                const int j = warp + u * WARPS;
                Ks[lane * AT_KEYS + j] = live >> j & 1 ? k[u] : typename Cells::Quad{};
            }
        }
        // the table's rows for the distances the tile has, p0 + t - (kt + key), from the smallest; what lies outside it is not read
        const long long d0 = p0 - kt - (AT_KEYS - 1);
        if (tid < DISTS * (AT_REL / 4)) {
            const long long d = d0 + tid / (AT_REL / 4);
            const int quad = tid % (AT_REL / 4);
            if (d >= 0 && d < a.rel.extent) *reinterpret_cast<float4*>(Bs + 4 * (quad * DISTS + tid / (AT_REL / 4))) = *reinterpret_cast<const float4*>(a.rel.table + d * AT_REL + 4 * quad);
        }
        if constexpr (Cells::kScaled) {
            if (tid < AT_SCALES) {
                const int j = tid / kScales % AT_KEYS;
                Ss[tid] = live >> j & 1 ? __half2float(Cells::scales(cell(tid / kScales < AT_KEYS ? tk : tv, j))[tid % kScales]) : 0.0f;
            }
        }
        __syncthreads();

        // scores: a thread has key `lane` of the tile and the rows warp, warp + WARPS, ...; four dims a read on both
        // sides (Qs' row is contiguous, Ks' key is), which is a quarter of the shared-memory reads of one
        float s[RPT], scaled[RPT];
#pragma unroll
        for (int i = 0; i < RPT; ++i) s[i] = 0.0f, scaled[i] = 0.0f;
#pragma unroll 4
        for (int d4 = 0; d4 < AT_DIM / 4; ++d4) {
            const float4 kv = Cells::values(Ks[d4 * AT_KEYS + lane]);
#pragma unroll
            for (int i = 0; i < RPT; ++i) {
                const int r = warp + i * WARPS;
                if (r < R) {
                    const float4 q = *reinterpret_cast<const float4*>(Qs + r * AT_DIM + 4 * d4);
                    s[i] += q.x * kv.x;
                    s[i] += q.y * kv.y;
                    s[i] += q.z * kv.z;
                    s[i] += q.w * kv.w;
                }
            }
            if constexpr (Cells::kScaled) {
                if ((d4 + 1) % (kKvGroup / 4) == 0) {   // the end of a scale's values
                    const float by = Ss[lane * kScales + d4 / (kKvGroup / 4)];
#pragma unroll
                    for (int i = 0; i < RPT; ++i) scaled[i] = __fmaf_rn(s[i], by, scaled[i]), s[i] = 0.0f;
                }
            }
        }
        if constexpr (Cells::kScaled) {
#pragma unroll
            for (int i = 0; i < RPT; ++i) s[i] = scaled[i];
        }
        const long long kp = kt + lane;
#pragma unroll
        for (int i = 0; i < RPT; ++i) {
            const int r = warp + i * WARPS;
            if (r >= R) continue;
            const int t = r / AT_PER;
            const long long p = p0 + t;
            const long long dist = p - kp;
            const bool seen = t < nt && kp >= kb && kp < ke && dist >= 0 && (a.window <= 0 || dist < a.window);
            float v = -INFINITY;
            if (seen) {
                float bias = 0.0f;
                if (dist < a.rel.extent) {
                    const float *tb = Bs + 4 * (t + AT_KEYS - 1 - lane), *rr = Rs + r * AT_REL;
#pragma unroll
                    for (int j = 0; j < AT_REL; j += 4) {
                        const float4 x = *reinterpret_cast<const float4*>(tb + j * DISTS), y = *reinterpret_cast<const float4*>(rr + j);
                        bias += x.x * y.x;
                        bias += x.y * y.y;
                        bias += x.z * y.z;
                        bias += x.w * y.w;
                    }
                }
                v = s[i] * a.scale + bias;
            }
            Ps[lane * R + r] = v;
        }
        __syncthreads();

        // the online softmax: a warp a row
        for (int r = warp; r < R; r += WARPS) {
            const float s = Ps[lane * R + r];
            const float m_old = Ms[r];
            const float m_new = fmaxf(m_old, warp_max(s));
            const float p = s == -INFINITY ? 0.0f : expf(s - m_new);
            const float sum = warp_sum(p);
            Ps[lane * R + r] = p;
            if (lane == 0) {
                const float alpha = m_old == -INFINITY ? 0.0f : expf(m_old - m_new);
                As[r] = alpha;
                Ms[r] = m_new;
                Ls[r] = Ls[r] * alpha + sum;
            }
        }
        __syncthreads();

        // the values: a thread has a dimension and MINE of the rows; a key's weights for them are read four at a time
#pragma unroll
        for (int r = 0; r < MINE; ++r) acc[r] *= As[r0 + r];
        const typename Cells::Raw* const mine = &Cells::at(tv, dim);   // the thread's value of the tile's first key
        int straight = 0, turned = turn - lim * turn_step;             // key j's bytes from there, before `lim` and from it
        for (int j0 = 0; j0 < AT_KEYS; j0 += AT_AHEAD) {
            typename Cells::Raw ahead[AT_AHEAD];
#pragma unroll
            for (int u = 0; u < AT_AHEAD; ++u) {
                ahead[u] = *reinterpret_cast<const typename Cells::Raw*>(reinterpret_cast<const uint8_t*>(mine) + (j0 + u < lim ? straight : turned));
                straight += stride, turned += turn_step;
            }
#pragma unroll
            for (int u = 0; u < AT_AHEAD; ++u) {
                float v = live >> (j0 + u) & 1 ? Cells::value(ahead[u]) : 0.0f;
                if constexpr (Cells::kScaled) v *= Ss[(AT_KEYS + j0 + u) * kScales + dim / kKvGroup];
                const float* pr = Ps + (j0 + u) * R + r0;
#pragma unroll
                for (int r = 0; r < MINE; r += 4) {
                    const float4 w = *reinterpret_cast<const float4*>(pr + r);
                    acc[r] += w.x * v;
                    acc[r + 1] += w.y * v;
                    acc[r + 2] += w.z * v;
                    acc[r + 3] += w.w * v;
                }
            }
        }
        first += AT_KEYS;
        if (a.ring > 0 && first >= a.ring) first -= a.ring;
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < MINE; ++i) {
        const int r = r0 + i, t = r / AT_PER, h = g * AT_PER + r % AT_PER;
        if (t >= nt) continue;
        const size_t tok = size_t(t0) + t;
        const float m = Ms[r], l = Ls[r];
        const float sink = a.sinks ? a.sinks[tok * a.n_head + h] : -INFINITY;
        const float mx = fmaxf(m, sink);
        const float f = m == -INFINITY ? 0.0f : expf(m - mx);
        const float denom = l * f + (sink == -INFINITY ? 0.0f : expf(sink - mx));
        a.out[(tok * a.n_head + h) * AT_DIM + dim] = acc[i] * f / denom;
    }
}

// ---- decoded rows -------------------------------------------------------------------------------------------------

/// A row's splits: `split` keys each, counted from position 0. They follow from the row's own position alone, so its
/// bits depend neither on the rows beside it nor on the context's size.
struct AttnRow {
    long long pos;
    int split, nslot;
};
__host__ __device__ __forceinline__ AttnRow splits_at(long long pos, int window) {
    const long long keys = window > 0 && pos + 1 > window ? window : pos + 1;
    const long long per = (keys + AT_SPLITS - 1) / AT_SPLITS;
    const int split = (int) (per <= AT_MIN_SPLIT ? AT_MIN_SPLIT : (per + 31) / 32 * 32);
    const long long lo = pos + 1 - keys;
    return {pos, split, (int) (pos / split - lo / split + 1)};
}

// The splits of a token's head merged, in the splits' order, with its sink.  A block a head of a token, a thread a
// value dimension.  A row of one split has its output from attn_dec_kernel.
__global__ void attn_join_kernel(AttnArgs a) {
    const int th = blockIdx.x, d = threadIdx.x;
    const int nslot = splits_at(a.pos + th / a.n_head, a.window).nslot;
    if (nslot <= 1) return;
    const float* sinks = a.sinks;
    const float* w = a.work + size_t(th) * a.nslot * (AT_DIM + 2);
    float mx = sinks ? sinks[th] : -INFINITY;
    for (int s = 0; s < nslot; ++s) mx = fmaxf(mx, w[size_t(s) * (AT_DIM + 2)]);
    float denom = sinks ? expf(sinks[th] - mx) : 0.0f, sum = 0.0f;
    for (int s = 0; s < nslot; ++s) {
        const float* ws = w + size_t(s) * (AT_DIM + 2);
        if (ws[0] == -INFINITY) continue;
        const float f = expf(ws[0] - mx);
        denom += ws[1] * f;
        sum += ws[2 + d] * f;
    }
    const size_t i = size_t(th) * AT_DIM + d;
    const float o = sum / denom, y = a.gate ? o * sigmoidf(a.gate[i]) : o;
    a.out[i] = y;
}

// The split path's kernel: one token of one group, the keys of one split.  No tiles in shared memory and no
// barriers while it walks: each warp takes DEC_KEYS keys at a time (the block's keys go to the warps in turn,
// counted from the split's first key).  A key's score is the sum of 32 shares, a share four of its values' dot with
// a head's query (values 4j .. 4j + 3) and bias weight j, added up pairwise as a butterfly over 32 lanes would (j
// with j + 16, then 8 apart, 4, 2, 1).  A lane takes the four shares of one key that sum first (j, j + 8, j + 16,
// j + 24), so the four keys' scores are made at once by 8 lanes each with three shuffles a head.  Its values: a
// lane four of each key's, as the output is kept.  Each warp keeps its own running max, sum and output for the
// group's heads; the warps are merged in their order at the end, and the block's result is the token's output when
// its call has one split, else a partial for attn_join_kernel.  Nothing depends on the other tokens of the call.
constexpr int DEC_WARPS = 4, DEC_KEYS = 4, DEC_LANES = WARP / DEC_KEYS;   // DEC_LANES: a key's lanes for its score
constexpr int DEC_SHARES = WARP / DEC_LANES;                              // a lane's shares of a score
static_assert(DEC_WARPS * WARP == AT_DIM, "attn_dec_kernel's merge takes a thread a value dimension");
static_assert(AT_MAX_REL <= WARP, "a share has one bias weight at most");

template <class Cells>
__global__ void __launch_bounds__(DEC_WARPS * WARP, 5) attn_dec_kernel(AttnArgs a) {
    __shared__ float sm_m[DEC_WARPS][AT_PER], sm_l[DEC_WARPS][AT_PER];
    __shared__ float sm_o[DEC_WARPS][AT_PER][AT_DIM];
    __shared__ __align__(16) float sm_q[AT_PER][AT_DIM];
    const int lane = threadIdx.x % WARP, warp = threadIdx.x / WARP;
    const int sub = lane % DEC_LANES, mine = lane / DEC_LANES;   // the score's lanes: key `mine` of a step
    const int g = blockIdx.y, t = blockIdx.z, n_rel = a.rel.n_rel;
    const AttnRow r = splits_at(a.pos + t, a.window);
    if ((int) blockIdx.x >= r.nslot) return;   // a row with fewer splits than the call's most
    const int p = int(r.pos);
    const int lo = a.window > 0 && p >= a.window ? p - a.window + 1 : 0;
    const int s = lo / r.split + blockIdx.x;
    const int kb = max(lo, s * r.split), ke = min(p + 1, (s + 1) * r.split);
    // the queries in shared memory; share j = sub + DEC_LANES * k of each head's bias weight
    float rr[AT_PER][DEC_SHARES], m[AT_PER], l[AT_PER], acc[AT_PER][4];
#pragma unroll
    for (int h = 0; h < AT_PER; ++h) {
        const size_t th = size_t(t) * a.n_head + g * AT_PER + h;
        sm_q[h][threadIdx.x] = a.q[th * AT_DIM + threadIdx.x];
#pragma unroll
        for (int k = 0; k < DEC_SHARES; ++k) {
            const int j = sub + DEC_LANES * k;
            rr[h][k] = j < n_rel ? a.rel.r[th * n_rel + j] : 0.0f;
        }
        m[h] = -INFINITY, l[h] = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[h][i] = 0.0f;
    }
    // A step of the warp's DEC_KEYS keys from k0, at cache rows from row0.  A full step (its keys all live and not
    // across a ring's end: all but a split's last) goes without those checks, and a far one (its keys all past the
    // bias's extent: most of a long context) loads no bias weights (theirs are 0, as the general step finds).
    auto step = [&](int k0, int row0, auto full, auto far) {
        constexpr bool FULL = decltype(full)::value, FAR = decltype(far)::value;
        size_t at[DEC_KEYS];   // each key's cache row
        bool live[DEC_KEYS];
#pragma unroll
        for (int c = 0; c < DEC_KEYS; ++c) {
            if constexpr (FULL) {
                at[c] = size_t(row0) + c;
                live[c] = true;
            } else {
                int row = row0 + c;
                if (a.ring > 0 && row >= a.ring) row -= a.ring;
                at[c] = size_t(row);
                live[c] = k0 + c < ke;
            }
        }
        // the values: a lane four of each key
        float vx[DEC_KEYS][4];
#pragma unroll
        for (int c = 0; c < DEC_KEYS; ++c) {
            if (live[c]) {
                Cells::four(Cells::head(a.vc, at[c], a.kv_heads, g), 4 * lane, vx[c]);
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) vx[c][i] = 0.0f;
            }
        }
        // the score of key `mine`: this lane's four shares of it, as the butterfly's first two rounds add them
        float sc[AT_PER];
        {
            const int kp = k0 + mine, dist = p - kp;
            const bool here = FULL || kp < ke;
            const bool near = !FAR && here && dist < a.rel.extent;
            size_t base = at[0];
#pragma unroll
            for (int c = 1; c < DEC_KEYS; ++c)
                if (mine == c) base = at[c];
            const uint8_t* key = Cells::head(a.kc, base, a.kv_heads, g);
            float sh[AT_PER][DEC_SHARES];
#pragma unroll
            for (int k = 0; k < DEC_SHARES; ++k) {
                const int j = sub + DEC_LANES * k;
                float kx[4];
                if (here) {
                    Cells::four(key, 4 * j, kx);
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) kx[i] = 0.0f;
                }
                const float tb = near && j < n_rel ? a.rel.table[size_t(dist) * n_rel + j] : 0.0f;
#pragma unroll
                for (int h = 0; h < AT_PER; ++h) {
                    const float4 qv = *reinterpret_cast<const float4*>(&sm_q[h][4 * j]);
                    float d = __fmul_rn(qv.y, kx[1]);   // (the first two products: the old kernel's contraction)
                    d = __fmaf_rn(qv.x, kx[0], d);
                    d = __fmaf_rn(qv.z, kx[2], d);
                    d = __fmaf_rn(qv.w, kx[3], d);
                    sh[h][k] = __fmaf_rn(d, a.scale, __fmul_rn(tb, rr[h][k]));
                }
            }
#pragma unroll
            for (int h = 0; h < AT_PER; ++h) {
                // shares j and j + 16, j + 8 and j + 24, then those two
                float v = __fadd_rn(__fadd_rn(sh[h][0], sh[h][2]), __fadd_rn(sh[h][1], sh[h][3]));
#pragma unroll
                for (int o = DEC_LANES / 2; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o, WARP));
                sc[h] = v;
            }
        }
        float s[AT_PER][DEC_KEYS];
#pragma unroll
        for (int h = 0; h < AT_PER; ++h)
#pragma unroll
            for (int c = 0; c < DEC_KEYS; ++c) s[h][c] = __shfl_sync(0xffffffffu, sc[h], c * DEC_LANES, WARP);
#pragma unroll
        for (int h = 0; h < AT_PER; ++h) {
            float mx = -INFINITY;
#pragma unroll
            for (int c = 0; c < DEC_KEYS; ++c)
                if (live[c]) mx = fmaxf(mx, s[h][c]);
            const float m_new = fmaxf(m[h], mx);
            if (m_new == -INFINITY) continue;   // no live key yet
            const float alpha = m[h] == -INFINITY ? 0.0f : expf(m[h] - m_new);
            float pc[DEC_KEYS], sum = 0.0f;
#pragma unroll
            for (int c = 0; c < DEC_KEYS; ++c) {
                pc[c] = live[c] ? expf(s[h][c] - m_new) : 0.0f;
                sum = __fadd_rn(sum, pc[c]);
            }
            m[h] = m_new;
            l[h] = __fmaf_rn(l[h], alpha, sum);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float y = __fmaf_rn(acc[h][i], alpha, __fmul_rn(pc[0], vx[0][i]));
#pragma unroll
                for (int c = 1; c < DEC_KEYS; ++c) y = __fmaf_rn(pc[c], vx[c][i], y);
                acc[h][i] = y;
            }
        }
    };
    __syncthreads();   // the queries
    // a ring's wraps are found by comparing, not dividing, as the keys go on
    int row0 = kb + warp * DEC_KEYS;
    if (a.ring > 0) row0 %= a.ring;
    for (int k0 = kb + warp * DEC_KEYS; k0 < ke; k0 += DEC_WARPS * DEC_KEYS) {
        const bool full = k0 + DEC_KEYS <= ke && (a.ring <= 0 || row0 + DEC_KEYS <= a.ring);
        if (full && p - (k0 + DEC_KEYS - 1) >= a.rel.extent) step(k0, row0, std::true_type{}, std::true_type{});
        else if (full) step(k0, row0, std::true_type{}, std::false_type{});
        else step(k0, row0, std::false_type{}, std::false_type{});
        row0 += DEC_WARPS * DEC_KEYS;
        if (a.ring > 0 && row0 >= a.ring) row0 %= a.ring;
    }
#pragma unroll
    for (int h = 0; h < AT_PER; ++h) {
        if (lane == 0) sm_m[warp][h] = m[h], sm_l[warp][h] = l[h];
#pragma unroll
        for (int i = 0; i < 4; ++i) sm_o[warp][h][4 * lane + i] = acc[h][i];
    }
    __syncthreads();
    const int d = threadIdx.x;   // a thread a value dimension
#pragma unroll
    for (int h = 0; h < AT_PER; ++h) {
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < DEC_WARPS; ++w) M = fmaxf(M, sm_m[w][h]);
        float L = 0.0f, O = 0.0f;
#pragma unroll
        for (int w = 0; w < DEC_WARPS; ++w) {
            const float f = sm_m[w][h] == -INFINITY ? 0.0f : expf(sm_m[w][h] - M);
            L += sm_l[w][h] * f;
            O += sm_o[w][h][d] * f;
        }
        const size_t th = size_t(t) * a.n_head + g * AT_PER + h;
        if (r.nslot > 1) {
            float* wp = a.work + (th * a.nslot + blockIdx.x) * (AT_DIM + 2);
            if (d == 0) wp[0] = M, wp[1] = L;
            wp[2 + d] = O;
        } else {
            const float sink = a.sinks ? a.sinks[th] : -INFINITY;
            const float mx = fmaxf(M, sink);
            const float f = M == -INFINITY ? 0.0f : expf(M - mx);
            const float denom = L * f + (sink == -INFINITY ? 0.0f : expf(sink - mx));
            const size_t i = th * AT_DIM + d;
            const float o = O * f / denom, y = a.gate ? o * sigmoidf(a.gate[i]) : o;
            a.out[i] = y;
        }
    }
}

// ---- attention on the tensor cores (a prompt batch) -------------------------------------------------------------

// The tensor cores' m16n8k16 step and ldmatrix : Turing runs the step as two of k = 8 on the same
// registers.  Cards before Turing have neither; there the host never launches attn_mma_kernel.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
#define INKLING2_MMA 0
#else
#define INKLING2_MMA 1
#endif

#if INKLING2_MMA
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b[1]));
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t* r, const half* p, bool trans) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    if (trans)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ uint32_t half2_bits(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
#endif

// attn_mma_kernel's shape: MMA_WARPS warps of 16 query rows, row r of the block token r / 3 and head r % 3 of the
// group (MMA_TOKENS tokens; the last row of the last warp is unused), keys MMA_KEYS at a time.
constexpr int MMA_WARPS = 4, MMA_KEYS = 32, MMA_TOKENS = 16 * MMA_WARPS / AT_PER;
[[maybe_unused]] constexpr int MMA_KROW = AT_DIM + 8;                                // a key or value row in shared memory, halves
constexpr int MMA_BIAS = MMA_KEYS + 8;                              // a warp's distances a tile (5 tokens + keys)
[[maybe_unused]] constexpr int MMA_TROW = 16 + 8;                                    // a row of the bias table, halves
[[maybe_unused]] constexpr int MMA_SLICE = 16 * (MMA_WARPS - 1) / AT_PER + MMA_BIAS;  // the block's distances a tile
static_assert(16 * MMA_WARPS / AT_PER * AT_PER >= 16 * MMA_WARPS - 2, "attn_mma_kernel: at most 2 unused rows");

// The unsplit path on the tensor cores, the way kernels.cu's attn_flash128_kernel goes: the queries (scaled to log2
// units and rounded to halves) stay in registers, a tile's keys and values go to shared memory as halves,
// S = Q K^T and O += P V are m16n8k16 steps that sum floats, and each
// row keeps its online softmax in floats.  The relative-position bias is a product too: the warp's rows' R (16
// values, rounded to halves) times the table's rows of the distances the tile spans (halves), a warp's 16 rows by
// MMA_BIAS distances, put in shared memory as floats and read back at each score's distance.  Only the tiles
// that hold a distance below the extent compute it.  The tiles are counted from position 0, so a row's sums do
// not depend on the other rows of the block.  The sink is added at the end, as one more weight of no value.
template <class Cells>
__global__ void __launch_bounds__(MMA_WARPS * WARP) attn_mma_kernel(AttnArgs a) {
#if INKLING2_MMA
    __shared__ __align__(16) half ks[MMA_KEYS][MMA_KROW], vs[MMA_KEYS][MMA_KROW];
    __shared__ __align__(16) half slice[MMA_SLICE][MMA_TROW];
    __shared__ __align__(16) float bias[MMA_WARPS][16][MMA_BIAS];
    constexpr float LOG2E = 1.44269504f;
    const int lane = threadIdx.x % WARP, w = threadIdx.x / WARP, gid = lane / 4, tig = lane % 4;
    const int g = blockIdx.y, t0 = (gridDim.x - 1 - blockIdx.x) * MMA_TOKENS;   // the longest blocks first
    const int nt = min(MMA_TOKENS, a.rows - t0), wt0 = 16 * w / AT_PER;
    const long long p0 = a.pos + t0;
    int tok[2], head[2];   // the thread's rows gid and gid + 8 of the warp's, as tokens of the block
    bool row_ok[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r = 16 * w + gid + 8 * i;
        tok[i] = r / AT_PER;
        head[i] = g * AT_PER + r % AT_PER;
        row_ok[i] = tok[i] < nt;
    }
    uint32_t qa[8][4], ra[4];   // a block of 16 values a step, in log2 units; R the same
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const size_t th = (size_t(t0) + tok[i]) * a.n_head + head[i];
#pragma unroll
        for (int u = 0; u < 2; ++u) {   // values 2 tig.. and 8 + 2 tig.. of each block of 16
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                float2 x = make_float2(0.0f, 0.0f);
                if (row_ok[i]) x = *reinterpret_cast<const float2*>(a.q + th * AT_DIM + 16 * k + 8 * u + 2 * tig);
                qa[k][i + 2 * u] = half2_bits(x.x * a.scale * LOG2E, x.y * a.scale * LOG2E);
            }
            const float* rr = a.rel.r + th * 16 + 8 * u + 2 * tig;
            ra[i + 2 * u] = row_ok[i] ? half2_bits(rr[0] * LOG2E, rr[1] * LOG2E) : 0u;
        }
    }
    // every loop over these is unrolled by name: one that is not puts the array in memory
    float o[16][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
#pragma unroll
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    // the block's tokens attend positions [lo, hi): from the first one's window to the last one
    const long long hi = p0 + nt, lo = a.window > 0 ? max(0LL, p0 - a.window + 1) : 0;
    for (long long k0 = lo / MMA_KEYS * MMA_KEYS; k0 < hi; k0 += MMA_KEYS) {
        __syncthreads();   // the last tile's keys, values and bias are read
        // the tile's keys and values, 8 values a thread at a time; positions outside [lo, hi) are zeros (their
        // cache rows may be anything), which no weight reads
        for (int i = threadIdx.x; i < MMA_KEYS * AT_DIM / 8; i += MMA_WARPS * WARP) {
            const int r = i / (AT_DIM / 8), c = 8 * (i % (AT_DIM / 8));
            const long long key = k0 + r;
            uint4 kx = make_uint4(0, 0, 0, 0), vx = kx;
            if (key >= lo && key < hi) {
                const size_t at = size_t(a.ring > 0 ? key % a.ring : key);
                kx = Cells::eight(Cells::head(a.kc, at, a.kv_heads, g), c);
                vx = Cells::eight(Cells::head(a.vc, at, a.kv_heads, g), c);
            }
            *reinterpret_cast<uint4*>(&ks[r][c]) = kx;
            *reinterpret_cast<uint4*>(&vs[r][c]) = vx;
        }
        // the table's rows of the block's distances d = p0 - (k0 + MMA_KEYS - 1) + e, zeros past the extent and
        // before 0 (the padded row, and keys after the token, which the mask removes)
        const long long d0 = p0 - (k0 + MMA_KEYS - 1);
        const bool near = d0 < a.rel.extent;
        if (near)
            for (int i = threadIdx.x; i < MMA_SLICE * 8; i += MMA_WARPS * WARP) {
                const int e = i / 8, j = 2 * (i % 8);
                const long long d = d0 + e;
                float2 x = make_float2(0.0f, 0.0f);
                if (d >= 0 && d < a.rel.extent) x = *reinterpret_cast<const float2*>(a.rel.table + d * 16 + j);
                *reinterpret_cast<uint32_t*>(&slice[e][j]) = half2_bits(x.x, x.y);
            }
        __syncthreads();
        float s[MMA_KEYS / 8][4];
#pragma unroll
        for (int n = 0; n < MMA_KEYS / 8; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; k += 2) {
                uint32_t b[4];   // keys 8 n.., values 16 k.. and 16 (k + 1)..
                ldmatrix_x4(b, &ks[8 * n + lane % 8][16 * k + 8 * (lane / 8)], false);
                mma16816(s[n], qa[k], b);
                mma16816(s[n], qa[k + 1], b + 2);
            }
        }
        if (near) {
            // the warp's rows times its distances: column e is distance p0 + wt0 - (k0 + MMA_KEYS - 1) + e
#pragma unroll
            for (int n = 0; n < MMA_BIAS / 8; ++n) {
                const half* tr = &slice[wt0 + 8 * n + gid][2 * tig];
                const uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(tr),
                                       *reinterpret_cast<const uint32_t*>(tr + 8)};
                float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma16816(c, ra, b);
                *reinterpret_cast<float2*>(&bias[w][gid][8 * n + 2 * tig]) = make_float2(c[0], c[1]);
                *reinterpret_cast<float2*>(&bias[w][gid + 8][8 * n + 2 * tig]) = make_float2(c[2], c[3]);
            }
            __syncwarp();
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const long long own = p0 + tok[i];   // the row's token attends positions (own - window, own]
            const int e0 = tok[i] - wt0 + MMA_KEYS - 1;
            float mx = -INFINITY;
#pragma unroll
            for (int n = 0; n < MMA_KEYS / 8; ++n)
#pragma unroll
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    const int c = 8 * n + 2 * tig + j % 2;
                    const long long key = k0 + c;
                    if (!row_ok[i] || key > own || (a.window > 0 && key <= own - a.window))
                        s[n][j] = -INFINITY;
                    else if (near)
                        s[n][j] += bias[w][gid + 8 * i][e0 - c];
                    mx = fmaxf(mx, s[n][j]);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float now = fmaxf(m[i], mx), base = now == -INFINITY ? 0.0f : now;
            const float f = exp2f(m[i] - base);
            m[i] = now;
            l[i] *= f;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                o[n][2 * i] *= f;
                o[n][2 * i + 1] *= f;
            }
#pragma unroll
            for (int n = 0; n < MMA_KEYS / 8; ++n)
#pragma unroll
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    s[n][j] = exp2f(s[n][j] - base);
                    l[i] += s[n][j];
                }
        }
#pragma unroll
        for (int k = 0; k < MMA_KEYS / 16; ++k) {   // keys 16 k..: the weights as an A fragment
            const uint32_t pa[4] = {half2_bits(s[2 * k][0], s[2 * k][1]), half2_bits(s[2 * k][2], s[2 * k][3]),
                                    half2_bits(s[2 * k + 1][0], s[2 * k + 1][1]),
                                    half2_bits(s[2 * k + 1][2], s[2 * k + 1][3])};
#pragma unroll
            for (int n = 0; n < 16; n += 2) {
                uint32_t b[4];   // keys 16 k.., values 8 n.. and 8 (n + 1)..
                ldmatrix_x4(b, &vs[16 * k + lane % 8 + 8 * (lane / 8 % 2)][8 * n + 8 * (lane / 16)], true);
                mma16816(o[n], pa, b);
                mma16816(o[n + 1], pa, b + 2);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        if (!row_ok[i]) continue;
        const size_t th = (size_t(t0) + tok[i]) * a.n_head + head[i];
        float f = 1.0f;
        if (a.sinks) {   // the sink, in log2 units like the scores
            const float sink = a.sinks[th] * LOG2E, now = fmaxf(m[i], sink);
            f = exp2f(m[i] - now);
            l[i] = l[i] * f + exp2f(sink - now);
        }
        float* y = a.out + th * AT_DIM + 2 * tig;
#pragma unroll
        for (int n = 0; n < 16; ++n)
            *reinterpret_cast<float2*>(y + 8 * n) = make_float2(o[n][2 * i] * f / l[i], o[n][2 * i + 1] * f / l[i]);
    }
#else
    (void) a;   // never launched without the tensor cores
#endif
}

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

template <class Cells>
void attend_cells(AttnArgs& a, const Attend& c, Way way, cudaStream_t st) {
    const unsigned groups = static_cast<unsigned>(c.kv_heads);
    if (way == Way::Rows) {
        a.nslot = 1;
        for (int t = 0; t < a.rows; ++t) a.nslot = std::max(a.nslot, splits_at(a.pos + t, c.window).nslot);
        attn_dec_kernel<Cells><<<dim3(static_cast<unsigned>(a.nslot), groups, static_cast<unsigned>(a.rows)), DEC_WARPS * WARP, 0, st>>>(a);
        check("inkling2 attend");
        if (a.nslot > 1) attn_join_kernel<<<a.rows * c.n_head, AT_DIM, 0, st>>>(a);
    } else if (way == Way::Cores) {
        attn_mma_kernel<Cells><<<dim3(static_cast<unsigned>((a.rows + MMA_TOKENS - 1) / MMA_TOKENS), groups), MMA_WARPS * WARP, 0, st>>>(a);
    } else {
        constexpr int TQ = AT_TOKENS;
        attn_kernel<Cells, TQ><<<dim3(1, groups, static_cast<unsigned>((a.rows + TQ - 1) / TQ)), AT_THREADS, attn_smem<Cells>(TQ), st>>>(a);
    }
    check("inkling2 attend");
}

}  // namespace

size_t attend_work_floats(int rows, int n_head) {
    return static_cast<size_t>(rows) * static_cast<size_t>(n_head) * (AT_SPLITS + 2) * (AT_DIM + 2);
}

void attend(const Attend& c, const float* q, const RelBias& rel, const float* sinks, const float* gate, int64_t pos, int rows,
            float* out, float* work, Way way, cudaStream_t st) {
    if (rows <= 0) return;
    if (c.n_head != c.kv_heads * AT_PER || rel.n_rel != AT_REL || reinterpret_cast<uintptr_t>(rel.table) % 16 != 0) throw std::invalid_argument("inkling2 attend: not the model's shape");
    if (static_cast<int64_t>(c.ring) * static_cast<int64_t>(kv_cell_bytes(c.kv, c.kv_heads)) > INT32_MAX) throw std::invalid_argument("inkling2 attend: a window's ring is longer than the kernel's 32-bit offsets reach");
    AttnArgs a{};
    a.q = q, a.kc = c.k, a.vc = c.v;
    a.rel = rel, a.sinks = sinks, a.pos = pos, a.rows = rows, a.n_head = c.n_head, a.kv_heads = c.kv_heads;
    a.window = c.window, a.ring = c.ring, a.scale = 1.0f / sqrtf(static_cast<float>(AT_DIM)), a.out = out, a.gate = gate, a.work = work;
    if (c.kv == Kv::Int8) attend_cells<Int8Cells>(a, c, way, st);
    else attend_cells<Fp16Cells>(a, c, way, st);
    if (way == Way::Rows) return;   // its kernels have the gate
    if (gate) gate_rows(out, gate, static_cast<int64_t>(rows) * c.n_head * AT_DIM, st);
}

}  // namespace basalt::models::inkling2::oldgpu
