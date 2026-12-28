// src/oldgpu/zha_choose.cu - which chunks a row reads exactly, and how they come to the card.
// The scores and the histogram that finds the threshold are adapted from zha_score_dec_kernel and zha_hist_threshold of
// PolyStrata #336 (zha.cuh). New: a choice has exactly its number of chunks, the earlier ones among equals, and lists them in
// their order, so nothing depends on when a thread ran; a prompt's tiles begin at multiples of kTile; the pool and the staging.
#include "oldgpu/zha.cuh"

namespace basalt::oldgpu::zha {
namespace {

constexpr int kThreads = 1024, kWarps = kThreads / 32, kBins = 1024;

/// A thread a summary of a key/value head: its score for each of the head's queries, then the best of the chunk's four.
__global__ void __launch_bounds__(128) score_token_kernel(const float* __restrict__ q, Sums sums, int chunks, int built, float* __restrict__ score, uint8_t* __restrict__ ref) {
    __shared__ float qs[kPer][kDim];
    const int g = blockIdx.y, t = threadIdx.x;
    for (int i = t; i < kPer * kDim; i += blockDim.x) qs[i / kDim][i % kDim] = q[(static_cast<size_t>(g) * kPer + i / kDim) * kDim + i % kDim] * kQueryScale;
    __syncthreads();
    const int c = blockIdx.x * 32 + (t >> 2), r = t & 3;
    const bool live = c < built;
    const size_t row = (static_cast<size_t>(g) * chunks + (live ? c : 0)) * kRefs + r;
    float d[kScales], s[kPer] = {};
    scales_of(sums.at.kd + row * kScales, d);
    uint4 codes[kScales];
#pragma unroll
    for (int b = 0; b < kScales; ++b) codes[b] = reinterpret_cast<const uint4*>(sums.at.k + row * kCodes)[b];
#pragma unroll
    for (int b = 0; b < kScales; ++b) {
        const uint32_t w[4] = {codes[b].x, codes[b].y, codes[b].z, codes[b].w};
        float part[kPer] = {};
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const float x = code4(w[k], n);
#pragma unroll
                for (int h = 0; h < kPer; ++h) part[h] += x * qs[h][32 * b + 8 * k + n];
            }
#pragma unroll
        for (int h = 0; h < kPer; ++h) s[h] += part[h] * d[b];
    }
    const float bias = sums.bias[row];
#pragma unroll
    for (int h = 0; h < kPer; ++h) {
        float v = s[h] + bias;
        int best = r;
#pragma unroll
        for (int o = 1; o < kRefs; o <<= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, v, o);
            const int which = __shfl_xor_sync(0xffffffffu, best, o);
            if (other > v || (other == v && which < best)) v = other, best = which;
        }
        if (live && r == 0) {
            const size_t at = (static_cast<size_t>(g) * kPer + h) * chunks + c;
            score[at] = v, ref[at] = static_cast<uint8_t>(best);
        }
    }
}

/// What a block of kThreads needs to choose.
struct Room {
    float red[kWarps];
    int hist[kBins], sums[kWarps];
    int found, above;
};
__device__ __forceinline__ float block_max(float x, Room& m) {
    x = warp_max(x);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) m.red[threadIdx.x >> 5] = x;
    __syncthreads();
    x = -INFINITY;
    for (int i = 0; i < kWarps; ++i) x = fmaxf(x, m.red[i]);
    return x;
}
/// How many threads before this one, and in the block, have `yes`.
__device__ __forceinline__ int count_before(bool yes, Room& m, int& all) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const uint32_t mine = __ballot_sync(0xffffffffu, yes);
    __syncthreads();
    if (lane == 0) m.sums[w] = __popc(mine);
    __syncthreads();
    int before = __popc(mine & ((1u << lane) - 1));
    all = 0;
    for (int i = 0; i < kWarps; ++i) {
        if (i < w) before += m.sums[i];
        all += m.sums[i];
    }
    return before;
}

/// About `want` of x[1 .. n] reach the result, seldom one less and hardly more: the bin of a histogram that the want-th falls in, split once
/// more.
__device__ float threshold(const float* x, int n, int want, Room& m) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    float low = INFINITY, high = -INFINITY;
    for (int i = 1 + t; i <= n; i += kThreads) low = fminf(low, x[i]), high = fmaxf(high, x[i]);
    low = -block_max(-low, m), high = block_max(high, m);
    if (want >= n || !(high > low)) return -INFINITY;
    float width = (high - low) / kBins, end = INFINITY;
    bool last = true;   // the topmost bin takes the largest value too
    for (int level = 0; level < 2; ++level) {
        m.hist[t] = 0;
        if (t == 0) m.found = 0, m.above = 0;
        __syncthreads();
        for (int i = 1 + t; i <= n; i += kThreads)
            if (x[i] >= low && x[i] < end) atomicAdd(&m.hist[min(kBins - 1, max(0, static_cast<int>((x[i] - low) / width)))], 1);
        __syncthreads();
        int reach = m.hist[kBins - 1 - t];   // summed from the top: thread t has the bins from kBins - 1 - t on
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int more = __shfl_up_sync(0xffffffffu, reach, o);
            if (lane >= o) reach += more;
        }
        if (lane == 31) m.sums[w] = reach;
        __syncthreads();
        for (int i = 0; i < w; ++i) reach += m.sums[i];
        const int over = reach - m.hist[kBins - 1 - t];
        if (reach >= want && over < want) m.found = kBins - 1 - t, m.above = over;
        __syncthreads();
        want -= m.above;
        low += m.found * width;
        last = last && m.found == kBins - 1;
        if (!last) end = low + width;
        width /= kBins;
        __syncthreads();
    }
    return low;
}

/// The choice of `n` far chunks by their marks x[1 .. n]: a bit a chunk, chunk 0's always; list, where set, as kListInts says.
__device__ __forceinline__ void choose(const float* x, int n, int chunks, uint32_t* bits, int* list, Room& m) {
    const int want = n > 0 ? min(n, max(1, min(kMost, static_cast<int>(lrintf(static_cast<float>(kShare) * n))))) : 0;
    const float least = n > 0 ? threshold(x, n, want, m) : 0.0f;
    int taken = 0;
    for (int c0 = 0; c0 < chunks; c0 += kThreads) {
        const int c = c0 + threadIdx.x;
        bool yes = c >= 1 && c <= n && x[c] >= least;
        int all = 0;
        const int place = taken + count_before(yes, m, all);
        yes = yes && place < want;
        taken += all;
        if (yes && list != nullptr) list[2 + place] = c;
        const uint32_t word = __ballot_sync(0xffffffffu, yes);
        if ((threadIdx.x & 31) == 0 && c < chunks) bits[c >> 5] = word | (c == 0 ? 1u : 0u);
    }
    if (list != nullptr && threadIdx.x == 0) list[0] = 1 + min(taken, want), list[1] = 0;
}

/// A block a key/value head. A chunk's mark is the best, over the head's queries, of its score less the query's best: a chunk
/// that one of them needs ranks as high as one another needs.
__global__ void __launch_bounds__(kThreads) choose_token_kernel(const float* __restrict__ score, int chunks, int64_t pos, uint32_t* __restrict__ bits, int* __restrict__ list) {
    extern __shared__ float mark[];
    __shared__ Room m;
    const int g = blockIdx.x, t = threadIdx.x;
    int64_t first = 0;
    const int n = far_chunks(pos, &first);
    score += static_cast<size_t>(g) * kPer * chunks;
    float top[kPer];
#pragma unroll
    for (int h = 0; h < kPer; ++h) {
        float x = -INFINITY;
        for (int c = 1 + t; c <= n; c += kThreads) x = fmaxf(x, score[h * chunks + c]);
        top[h] = block_max(x, m);
    }
    for (int c = 1 + t; c <= n; c += kThreads) {
        float x = -INFINITY;
#pragma unroll
        for (int h = 0; h < kPer; ++h) x = fmaxf(x, score[h * chunks + c] - top[h]);
        mark[c] = x;
    }
    __syncthreads();
    list += g * kListInts;
    choose(mark, n, chunks, bits + static_cast<size_t>(g) * (chunks / 32), list, m);
    __syncthreads();
    if (first == 0 && t == 0) list[0] = 0;   // chunk 0 is a recent one
}

/// The same for a tile of a prompt, whose rows choose together: a chunk's mark is the best over them too.
__global__ void __launch_bounds__(kThreads) choose_tile_kernel(Tiles a) {
    extern __shared__ float mark[];
    __shared__ Room m;
    __shared__ float top[kPer][kTile];
    __shared__ int far[kTile];
    const int t = threadIdx.x, r0 = blockIdx.x * kTile - a.lead();
    int64_t first = 0;
    if (t < kTile) {
        const int r = r0 + t;
        const bool live = r >= 0 && r < a.rows;
        far[t] = live ? far_chunks(a.pos + r, &first) : 0;
#pragma unroll
        for (int h = 0; h < kPer; ++h) top[h][t] = live ? a.top[static_cast<size_t>(h) * a.rows + r] : 0.0f;
    }
    const int n = far_chunks(a.pos + min(r0 + kTile, a.rows) - 1, &first);
    __syncthreads();
    for (int c = 1 + t; c <= n; c += kThreads) {
        float x = -INFINITY;
        for (int i = 0; i < kTile; ++i) {
            if (c > far[i]) continue;
#pragma unroll
            for (int h = 0; h < kPer; ++h) x = fmaxf(x, a.score[(static_cast<size_t>(h) * a.rows + r0 + i) * a.chunks + c] - top[h][i]);
        }
        mark[c] = x;
    }
    __syncthreads();
    choose(mark, n, a.chunks, a.bits + static_cast<size_t>(blockIdx.x) * (a.chunks / 32), nullptr, m);
}

constexpr int kMiss = 1 << 30;   ///< on a place whose chunk is not there yet

/// A block a key/value head: the listed chunks' places. One that has none takes, in the list's order, the next place past the
/// hand that this token does not read.
__global__ void __launch_bounds__(kThreads) places_kernel(Pool p, const int* __restrict__ list, int* __restrict__ place, int chunks, int now) {
    static_assert(kPool <= kThreads && kPool > kMost, "a thread a place, and a place for every chunk of a list");
    __shared__ Room m;
    __shared__ int open[kThreads], at[kThreads];
    const int g = blockIdx.x, t = threadIdx.x;
    list += g * kListInts, place += g * (kMost + 1);
    int *const owner = p.owner + g * kPool, *const stamp = p.stamp + g * kPool, *const map = p.map + static_cast<size_t>(g) * chunks;
    const int n = list[0], hand = p.hand[g];
    const bool mine = t < n;
    const int c = mine ? list[1 + t] : 0;
    at[t] = mine ? map[c] : 0;
    if (mine && at[t] >= 0) stamp[at[t]] = now;
    __syncthreads();
    int all = 0;
    const int slot = (hand + t) % kPool;
    const bool free = t < kPool && stamp[slot] != now;
    const int nth = count_before(free, m, all);
    if (free) open[nth] = slot;
    const bool miss = mine && at[t] < 0;
    int misses = 0;
    const int which = count_before(miss, m, misses);
    __syncthreads();
    if (miss) {
        const int to = open[which], old = owner[to];
        if (old >= 0) map[old] = -1;
        owner[to] = c, map[c] = to, stamp[to] = now;
        place[t] = to | kMiss;
        if (which == misses - 1) p.hand[g] = (to + 1) % kPool;
    } else if (mine) {
        place[t] = at[t];
    }
}

/// A row of a chunk from RAM, or from anywhere, a quarter a thread.
__device__ __forceinline__ void copy_quarter(const Rows4& from, size_t a, const Rows4& to, size_t b, int part) {
    reinterpret_cast<uint4*>(to.k + b * kCodes)[part] = reinterpret_cast<const uint4*>(from.k + a * kCodes)[part];
    reinterpret_cast<uint4*>(to.v + b * kCodes)[part] = reinterpret_cast<const uint4*>(from.v + a * kCodes)[part];
    if (part > 0) return;
    *reinterpret_cast<uint2*>(to.kd + b * kScales) = *reinterpret_cast<const uint2*>(from.kd + a * kScales);
    *reinterpret_cast<uint2*>(to.vd + b * kScales) = *reinterpret_cast<const uint2*>(from.vd + a * kScales);
}

/// The chunks that had no place, a few blocks a head: they wait for the link, and more of them would only hold the card's
/// processors.
constexpr int kFetchers = 4;
__global__ void __launch_bounds__(4 * kChunk) fetch_kernel(Rows4 rows, Pool p, const int* __restrict__ list, int* __restrict__ place, int heads) {
    const int g = blockIdx.y, j = threadIdx.x >> 2, part = threadIdx.x & 3;
    list += g * kListInts, place += g * (kMost + 1);
    const int n = list[0];
    for (int i = blockIdx.x; i < n; i += gridDim.x) {
        const int to = place[i];
        if ((to & kMiss) == 0) continue;
        const size_t a = (static_cast<size_t>(list[1 + i]) * kChunk + j) * heads + g;
        copy_quarter(rows, a, p.at, (static_cast<size_t>(g) * kPool + (to & ~kMiss)) * kChunk + j, part);
        __syncthreads();
        if (threadIdx.x == 0) place[i] = to & ~kMiss;
        __syncthreads();
    }
}

/// A block a chunk.
__global__ void __launch_bounds__(4 * kChunk) stage_kernel(Tiles a, int tiles, Rows4 rows, Rows4 to, uint32_t* __restrict__ have) {
    const int c = blockIdx.x, t = threadIdx.x, j = t >> 2, part = t & 3;
    const bool asked = t < tiles && bit(a.bits + static_cast<size_t>(t) * (a.chunks / 32), c);
    if (!__syncthreads_or(asked && !bit(have, c))) return;
    copy_quarter(rows, (static_cast<size_t>(c) * kChunk + j) * a.kv_heads + a.g, to, static_cast<size_t>(c) * kChunk + j, part);
    __syncthreads();
    if (t == 0) atomicOr(have + (c >> 5), 1u << (c & 31));
}

/// The shared memory of a choice's marks.
size_t marks(int chunks) { return static_cast<size_t>(chunks + 1) * sizeof(float); }

}  // namespace

void score_token(const float* q, const Sums& sums, int kv_heads, int chunks, int built, float* score, uint8_t* ref, cudaStream_t st) {
    if (built < 1) return;
    score_token_kernel<<<dim3(blocks(built, 32), static_cast<unsigned>(kv_heads)), 128, 0, st>>>(q, sums, chunks, built, score, ref);
    check("a token's scores");
}

void choose_token(const float* score, int kv_heads, int chunks, int64_t pos, uint32_t* bits, int* list, cudaStream_t st) {
    choose_token_kernel<<<static_cast<unsigned>(kv_heads), kThreads, marks(chunks), st>>>(score, chunks, pos, bits, list);
    check("a token's choice");
}

void pool(const Rows4& rows, const Pool& p, const int* list, int* place, int kv_heads, int chunks, int now, cudaStream_t st) {
    places_kernel<<<static_cast<unsigned>(kv_heads), kThreads, 0, st>>>(p, list, place, chunks, now);
    fetch_kernel<<<dim3(kFetchers, static_cast<unsigned>(kv_heads)), 4 * kChunk, 0, st>>>(rows, p, list, place, kv_heads);
    check("a token's chunks");
}

void choose_tiles(const Tiles& t, cudaStream_t st) {
    choose_tile_kernel<<<static_cast<unsigned>(t.count()), kThreads, marks(t.chunks), st>>>(t);
    check("a prompt's choices");
}

void stage(const Tiles& t, const Rows4& rows, const Rows4& to, uint32_t* have, cudaStream_t st) {
    if (t.count() > 4 * kChunk) throw std::runtime_error("the index: more tiles in a call than a block has threads");
    if (t.built < 1) return;
    stage_kernel<<<static_cast<unsigned>(t.built), 4 * kChunk, 0, st>>>(t, t.count(), rows, to, have);
    check("a prompt's chunks");
}

}  // namespace basalt::oldgpu::zha
