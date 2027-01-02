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

constexpr int AT_DIM = kHeadDim, AT_PER = kPerGroup, AT_GROUPS = 8, AT_MAX_REL = 32;
constexpr int AT_REL = 16;                       // the model's relative projections, as AT_GROUPS its key/value heads: attend() takes no other count
// The unsplit path's block. A GTX 1080 has no counters to say what holds a kernel up, so its shape comes from its times and its
// instructions, with the same bits each (docs/oldgpu/INKLING2.md): fewer warps wait for their reads, and a warp with more rows
// needs registers that other warps then lack.
constexpr int AT_TOKENS = 8;                     // a block's tokens
constexpr int AT_WARPS = 8;                      // each has whole tokens of its own
constexpr int AT_STEP = 3 * WARP;                 // the keys of a step, in tiles of 32
constexpr int AT_BLOCKS = 2;                     // side by side on a processor: the compiler leaves them the registers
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

// A block's shared memory: the queries, a step's cells, its weights (before them, in the same place, the relative table's rows
// for the step's distances), the queries' relative projections, and the scales of cells that have them.
constexpr int AT_ROWS = AT_TOKENS * AT_PER, AT_QUADS = AT_DIM / 4;
constexpr int AT_DISTS = AT_STEP + AT_TOKENS - 1;   // the distances between a step's keys and the block's tokens
constexpr int AT_WEIGHTS = AT_ROWS * AT_STEP > AT_DISTS * AT_REL ? AT_ROWS * AT_STEP : AT_DISTS * AT_REL;
template <class Cells>
constexpr size_t attn_smem = sizeof(float) * (AT_ROWS * AT_DIM + AT_WEIGHTS + AT_ROWS * AT_REL + (Cells::kScaled ? 2 * AT_STEP * kScales : 0)) +
                             sizeof(typename Cells::Quad) * AT_STEP * AT_QUADS;

/// A step's keys: kt and on, of which [from, to) are the block's; the others weigh nothing, whatever their cells hold.
struct AttnStep {
    long long kt, first;   // the first key and its cache row
    int lim, from, to;     // from key `lim` on they are a ring's first cells, or lie past the block's last key, which is read for them
};

// The unsplit path: a block takes AT_TOKENS tokens from blockIdx.z * AT_TOKENS, the PER heads of group blockIdx.y, and all of the
// tokens' keys, AT_STEP at a time, counted from position 0 in tiles of 32. A warp has MINE rows of its own from their scores to
// their outputs: only the cells, which the block shares, need barriers. For the scores a lane has a key of each tile, for the
// values four dimensions, so a read of four of a query's values serves every tile and one of four weights four sums. The next cells
// are on their way from the cache while a warp computes. A row's online softmax goes from tile to tile and takes only the keys the
// row attends: a key it does not see weighs exactly 0 and leaves the row's max. Every score and every output is one thread's sum in
// the dimensions' and the keys' order, whatever the block's shape is.
template <class Cells>
__global__ void __launch_bounds__(AT_WARPS * WARP, AT_BLOCKS) attn_kernel(AttnArgs a) {
    typedef typename Cells::Quad Quad;
    constexpr int THREADS = AT_WARPS * WARP, TILES = AT_STEP / WARP, MINE_T = AT_TOKENS / AT_WARPS, MINE = MINE_T * AT_PER;
    constexpr int BRING = AT_STEP / AT_WARPS;   // quads of the step's cells that a thread brings
    constexpr int STRIDE = AT_GROUPS * int(Cells::kHeadBytes);
    static_assert(MINE_T * AT_WARPS == AT_TOKENS && BRING * AT_WARPS == AT_STEP && AT_QUADS == WARP, "a warp has whole tokens, and whole keys to bring");
    extern __shared__ __align__(16) float smem[];
    float4* const Qs = reinterpret_cast<float4*>(smem);              // [ROWS][QUADS]
    float* const Ps = smem + AT_ROWS * AT_DIM;                       // [ROWS][STEP]: the weights
    float4* const Bs = reinterpret_cast<float4*>(Ps);                // [REL / 4][DISTS]: the table, read before the weights are written
    float4* const Rs = reinterpret_cast<float4*>(Ps + AT_WEIGHTS);   // [ROWS][REL / 4]
    Quad* const Cs = reinterpret_cast<Quad*>(Rs + AT_ROWS * AT_REL / 4);   // the keys as [QUADS][STEP], then the values as [STEP][QUADS]: a warp's reads lie side by side
    float* const Ss = reinterpret_cast<float*>(Cs + AT_STEP * AT_QUADS);   // [2][STEP][kScales]: the keys', then the values'

    const int tid = threadIdx.x, lane = tid % WARP, warp = tid / WARP;
    const int own = warp * MINE_T, r0 = own * AT_PER;   // the warp's first token and row
    const int g = blockIdx.y, t0 = blockIdx.z * AT_TOKENS, nt = min(AT_TOKENS, a.rows - t0);
    const long long p0 = a.pos + t0, ke = p0 + nt, kb = a.window > 0 && p0 >= a.window ? p0 - a.window + 1 : 0;
    const uint8_t *const kc = Cells::head(a.kc, 0, AT_GROUPS, g), *const vc = Cells::head(a.vc, 0, AT_GROUPS, g);
    const auto row_of = [&](int r) { return (size_t(t0) + r / AT_PER) * a.n_head + g * AT_PER + r % AT_PER; };
    for (int i = tid; i < AT_ROWS * AT_QUADS; i += THREADS)
        Qs[i] = i / AT_QUADS < nt * AT_PER ? reinterpret_cast<const float4*>(a.q + row_of(i / AT_QUADS) * AT_DIM)[i % AT_QUADS] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = tid; i < AT_ROWS * AT_REL; i += THREADS)
        reinterpret_cast<float*>(Rs)[i] = i / AT_REL < nt * AT_PER ? a.rel.r[row_of(i / AT_REL) * AT_REL + i % AT_REL] : 0.0f;

    const auto step_at = [&](long long kt, long long first) {
        const int lim = int(min((long long) AT_STEP, a.ring > 0 ? a.ring - first : ke - kt));
        return AttnStep{kt, first, lim, int(max(0LL, kb - kt)), int(min((long long) AT_STEP, ke - kt))};
    };
    const auto cell = [&](const AttnStep& s, int j) { return s.first + (j < s.lim ? j : a.ring > 0 ? j - a.ring : s.lim - 1); };
    Quad bring[BRING];
    const auto ask = [&](const AttnStep& s, const uint8_t* cells) {
        if (s.lim == AT_STEP) {
            const uint8_t* const at = cells + (s.first + warp) * STRIDE;
#pragma unroll
            for (int i = 0; i < BRING; ++i) bring[i] = Cells::quad(at + i * (AT_WARPS * STRIDE), 4 * lane);
        } else {
#pragma unroll
            for (int i = 0; i < BRING; ++i) bring[i] = Cells::quad(cells + cell(s, warp + i * AT_WARPS) * STRIDE, 4 * lane);
        }
    };
    const auto put = [&](const AttnStep& s, int key, int quad) {   // Cs' distance from a key to the next, and from a quad
#pragma unroll
        for (int i = 0; i < BRING; ++i) {
            const int j = warp + i * AT_WARPS;
            Cs[j * key + lane * quad] = j >= s.from && j < s.to ? bring[i] : Quad{};
        }
    };

    float acc[MINE][4], m[MINE], l[MINE];   // a row's output, running max and sum
#pragma unroll
    for (int i = 0; i < MINE; ++i) {
        m[i] = -INFINITY, l[i] = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    }
    const long long kt0 = kb / WARP * WARP;
    AttnStep now = step_at(kt0, a.ring > 0 ? kt0 % a.ring : kt0);
    ask(now, kc);
    while (now.kt < ke) {
        put(now, 1, AT_STEP);
        const int d0 = int(min(p0 - now.kt - (AT_STEP - 1), (long long) a.rel.extent));   // the smallest distance; past the extent all are alike
        const bool near = d0 < a.rel.extent;
        if (near)
            for (int i = tid; i < AT_DISTS * (AT_REL / 4); i += THREADS) {
                const int e = i / (AT_REL / 4), quad = i % (AT_REL / 4), d = d0 + e;
                if (d >= 0 && d < a.rel.extent) Bs[quad * AT_DISTS + e] = reinterpret_cast<const float4*>(a.rel.table)[d * (AT_REL / 4) + quad];
            }
        if constexpr (Cells::kScaled)
            for (int i = tid; i < 2 * AT_STEP * kScales; i += THREADS) {
                const int j = i / kScales % AT_STEP;
                const uint8_t* const cells = i / kScales < AT_STEP ? kc : vc;
                Ss[i] = j >= now.from && j < now.to ? __half2float(Cells::scales(cells + cell(now, j) * STRIDE)[i % kScales]) : 0.0f;
            }
        ask(now, vc);
        __syncthreads();   // the keys are there

        float s[MINE][TILES], scaled[MINE][TILES];
#pragma unroll
        for (int i = 0; i < MINE; ++i)
#pragma unroll
            for (int u = 0; u < TILES; ++u) s[i][u] = scaled[i][u] = 0.0f;
#pragma unroll 4
        for (int d4 = 0; d4 < AT_QUADS; ++d4) {
            float4 k[TILES];
#pragma unroll
            for (int u = 0; u < TILES; ++u) k[u] = Cells::values(Cs[d4 * AT_STEP + u * WARP + lane]);
#pragma unroll
            for (int i = 0; i < MINE; ++i) {
                const float4 q = Qs[(r0 + i) * AT_QUADS + d4];
#pragma unroll
                for (int u = 0; u < TILES; ++u) s[i][u] = fmaf(q.w, k[u].w, fmaf(q.z, k[u].z, fmaf(q.y, k[u].y, fmaf(q.x, k[u].x, s[i][u]))));
            }
            if constexpr (Cells::kScaled)
                if ((d4 + 1) % (kKvGroup / 4) == 0)   // the end of a scale's values
#pragma unroll
                    for (int u = 0; u < TILES; ++u) {
                        const float by = Ss[(u * WARP + lane) * kScales + d4 / (kKvGroup / 4)];
#pragma unroll
                        for (int i = 0; i < MINE; ++i) scaled[i][u] = fmaf(s[i][u], by, scaled[i][u]), s[i][u] = 0.0f;
                    }
        }
#pragma unroll
        for (int t = 0; t < MINE_T; ++t) {
            float bias[AT_PER][TILES];
#pragma unroll
            for (int h = 0; h < AT_PER; ++h)
#pragma unroll
                for (int u = 0; u < TILES; ++u) bias[h][u] = 0.0f;
            if (near)
#pragma unroll
                for (int j = 0; j < AT_REL / 4; ++j) {
                    float4 x[TILES];
#pragma unroll
                    for (int u = 0; u < TILES; ++u) x[u] = Bs[j * AT_DISTS + own + t + AT_STEP - 1 - (u * WARP + lane)];
#pragma unroll
                    for (int h = 0; h < AT_PER; ++h) {
                        const float4 y = Rs[(r0 + t * AT_PER + h) * (AT_REL / 4) + j];
#pragma unroll
                        for (int u = 0; u < TILES; ++u) bias[h][u] = fmaf(x[u].w, y.w, fmaf(x[u].z, y.z, fmaf(x[u].y, y.y, fmaf(x[u].x, y.x, bias[h][u]))));
                    }
                }
            // the token's keys of the step, and those near enough for a bias
            const int behind = int(min(p0 - now.kt, 1LL << 30)) + own + t;
            const int first = a.window > 0 ? max(now.from, behind - a.window + 1) : now.from, end = own + t < nt ? min(now.to, behind + 1) : 0;
#pragma unroll
            for (int u = 0; u < TILES; ++u) {
                const int j = u * WARP + lane;
                const bool seen = j >= first && j < end, biased = behind - j < a.rel.extent;
#pragma unroll
                for (int h = 0; h < AT_PER; ++h) {
                    const int i = t * AT_PER + h;
                    s[i][u] = seen ? fmaf(Cells::kScaled ? scaled[i][u] : s[i][u], a.scale, biased ? bias[h][u] : 0.0f) : -INFINITY;
                }
            }
        }
        __syncthreads();   // the keys and the table are read
        put(now, AT_QUADS, 1);
        AttnStep next = now;
        next.kt = now.kt + AT_STEP;
        if (next.kt < ke) {
            const long long first = now.first + AT_STEP;
            next = step_at(next.kt, a.ring > 0 && first >= a.ring ? first - a.ring : first);
            ask(next, kc);
        }
        // the online softmax, a tile after the other
        float fade[MINE][TILES];
#pragma unroll
        for (int i = 0; i < MINE; ++i)
#pragma unroll
            for (int u = 0; u < TILES; ++u) {
                const float high = fmaxf(m[i], warp_max(s[i][u]));
                const float p = s[i][u] == -INFINITY ? 0.0f : expf(s[i][u] - high);
                fade[i][u] = m[i] == -INFINITY ? 0.0f : expf(m[i] - high);
                l[i] = fmaf(l[i], fade[i][u], warp_sum(p)), m[i] = high;
                Ps[(r0 + i) * AT_STEP + u * WARP + lane] = p;
            }
        __syncthreads();   // the values are there

#pragma unroll
        for (int u = 0; u < TILES; ++u) {
#pragma unroll
            for (int i = 0; i < MINE; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] *= fade[i][u];
#pragma unroll 2
            for (int k = u * WARP; k < (u + 1) * WARP; k += 4) {
                float4 v[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    v[c] = Cells::values(Cs[(k + c) * AT_QUADS + lane]);
                    if constexpr (Cells::kScaled) {
                        const float by = Ss[(AT_STEP + k + c) * kScales + lane / (kKvGroup / 4)];
                        v[c].x *= by, v[c].y *= by, v[c].z *= by, v[c].w *= by;
                    }
                }
#pragma unroll
                for (int i = 0; i < MINE; ++i) {
                    const float4 w = *reinterpret_cast<const float4*>(Ps + (r0 + i) * AT_STEP + k);
                    acc[i][0] = fmaf(w.w, v[3].x, fmaf(w.z, v[2].x, fmaf(w.y, v[1].x, fmaf(w.x, v[0].x, acc[i][0]))));
                    acc[i][1] = fmaf(w.w, v[3].y, fmaf(w.z, v[2].y, fmaf(w.y, v[1].y, fmaf(w.x, v[0].y, acc[i][1]))));
                    acc[i][2] = fmaf(w.w, v[3].z, fmaf(w.z, v[2].z, fmaf(w.y, v[1].z, fmaf(w.x, v[0].z, acc[i][2]))));
                    acc[i][3] = fmaf(w.w, v[3].w, fmaf(w.z, v[2].w, fmaf(w.y, v[1].w, fmaf(w.x, v[0].w, acc[i][3]))));
                }
            }
        }
        now = next;
        __syncthreads();   // the values are read
    }

#pragma unroll
    for (int i = 0; i < MINE; ++i) {
        if (own + i / AT_PER >= nt) continue;
        const size_t th = row_of(r0 + i);
        const float sink = a.sinks ? a.sinks[th] : -INFINITY, mx = fmaxf(m[i], sink);
        const float f = m[i] == -INFINITY ? 0.0f : expf(m[i] - mx);
        const float denom = l[i] * f + (sink == -INFINITY ? 0.0f : expf(sink - mx));
        reinterpret_cast<float4*>(a.out + th * AT_DIM)[lane] = make_float4(acc[i][0] * f / denom, acc[i][1] * f / denom, acc[i][2] * f / denom, acc[i][3] * f / denom);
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
        attn_kernel<Cells><<<dim3(1, groups, static_cast<unsigned>((a.rows + AT_TOKENS - 1) / AT_TOKENS)), AT_WARPS * WARP, attn_smem<Cells>, st>>>(a);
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
    if (c.kv_heads != AT_GROUPS || c.n_head != c.kv_heads * AT_PER || rel.n_rel != AT_REL || reinterpret_cast<uintptr_t>(rel.table) % 16 != 0) throw std::invalid_argument("inkling2 attend: not the model's shape");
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
