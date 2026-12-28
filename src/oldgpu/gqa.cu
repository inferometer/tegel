// src/oldgpu/gqa.cu - see gqa.hpp.
#include "oldgpu/gqa.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::oldgpu::gqa {
namespace {

constexpr int kThreads = 256, kWarps = kThreads / 32;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("oldgpu gqa ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

/// Sums N values (a power of two, at most 32) over the warp, each into its own lanes: lane l ends with the sum of value
/// l * N / 32 in v[0].
template <int N, int O = 16>
__device__ __forceinline__ void warp_scatter_sum(float* v, int lane) {
    if constexpr (N > 1) {
        constexpr int H = N / 2;
        const bool up = lane & O;
#pragma unroll
        for (int i = 0; i < H; ++i) {
            const float mine = up ? v[i + H] : v[i], theirs = up ? v[i] : v[i + H];
            v[i] = mine + __shfl_xor_sync(0xffffffffu, theirs, O);
        }
        warp_scatter_sum<H, O / 2>(v, lane);
    } else if constexpr (O > 0) {
        v[0] += __shfl_xor_sync(0xffffffffu, v[0], O);
        warp_scatter_sum<1, O / 2>(v, lane);
    }
}

// ---- rows -------------------------------------------------------------------------------------------------------------

__global__ void block_conv_kernel(const float* __restrict__ x, const float* __restrict__ dyn, int64_t ld_dyn, const float* __restrict__ base,
                                  int width, int group, float* __restrict__ out) {
    const size_t r = blockIdx.x;
    const float* k = dyn + r * ld_dyn;
    const int groups = width / group;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        float v = (k[i / group] + base[i]) * x[r * width + i];
        if (r > 0) v = fmaf(k[groups + i / group] + base[width + i], x[(r - 1) * width + i], v);
        out[r * width + i] = v;
    }
}

// ---- before the attention: a warp a head, lane l its values 4 l .. 4 l + 3 ---------------------------------------------
// The sums of two products are written as FMAs: which product a compiler would fuse is its own choice, and the bits with it.

__global__ void prepare_kernel(Prepare p) {
    constexpr int D = kDim / 32, H = kDim / 2;
    const int lane = threadIdx.x & 31, queries = p.q ? p.sh.n_head : 0, item = blockIdx.x * kWarps + (threadIdx.x >> 5);
    const size_t r = blockIdx.y;
    if (item >= queries + 2 * p.sh.n_kv) return;
    const int kind = item < queries ? 0 : item < queries + p.sh.n_kv ? 1 : 2;
    const int head = kind == 0 ? item : (item - queries) % p.sh.n_kv, heads = kind == 0 ? p.sh.n_head : p.sh.n_kv;
    const float4 got = reinterpret_cast<const float4*>((kind == 0 ? p.q : kind == 1 ? p.k : p.v) + r * (p.ld > 0 ? static_cast<size_t>(p.ld) : static_cast<size_t>(heads) * kDim) + head * kDim)[lane];
    float x[D] = {got.x, got.y, got.z, got.w};
    const int64_t pos = p.pos0 + static_cast<int64_t>(r);
    if (kind < 2) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < D; ++i) s = fmaf(x[i], x[i], s);
        const float inv = 1.0f / sqrtf(warp_sum(s) / static_cast<float>(kDim) + p.eps) * (kind == 0 ? p.q_scale : 1.0f);
        const float* w = kind == 0 ? p.q_weight : p.k_weight;
#pragma unroll
        for (int i = 0; i < D; ++i) x[i] *= w ? inv * w[lane * D + i] : inv;
        if (p.sh.rot > 0) {
            const float2* lo = reinterpret_cast<const float2*>(p.rope.lo) + (pos & 255) * H;
            const float2* hi = reinterpret_cast<const float2*>(p.rope.hi) + (pos >> 8) * H;
            const auto angle = [&](int pair) {
                const float2 a = hi[pair], b = lo[pair];
                return make_float2(fmaf(a.x, b.x, -(a.y * b.y)), fmaf(a.y, b.x, a.x * b.y));
            };
            if (p.adjacent) {
#pragma unroll
                for (int i = 0; i < D; i += 2) {
                    const int pair = (lane * D + i) / 2;
                    if (pair >= p.sh.rot) continue;
                    const float2 c = angle(pair);
                    const float v = x[i], w = x[i + 1];
                    x[i] = fmaf(v, c.x, -(w * c.y)), x[i + 1] = fmaf(w, c.x, v * c.y);
                }
            } else {   // value i < 64 and its partner i + 64 sit 16 lanes apart
#pragma unroll
                for (int i = 0; i < D; ++i) {
                    const float other = __shfl_xor_sync(0xffffffffu, x[i], 16);
                    const int pair = (lane & 15) * D + i;
                    if (pair >= p.sh.rot) continue;
                    const float2 c = angle(pair);
                    x[i] = fmaf(x[i], c.x, lane >= 16 ? other * c.y : -(other * c.y));
                }
            }
        }
    }
    if (kind == 0) {
        reinterpret_cast<float4*>(p.q_out + (r * heads + head) * kDim)[lane] = make_float4(x[0], x[1], x[2], x[3]);
        return;
    }
    __half* cell = static_cast<__half*>(kind == 1 ? p.kv.k : p.kv.v) + (static_cast<size_t>(pos % p.kv.cap) * heads + head) * kDim;
    const __half2 a = __floats2half2_rn(x[0], x[1]), b = __floats2half2_rn(x[2], x[3]);
    reinterpret_cast<uint2*>(cell)[lane] = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}

// ---- attention --------------------------------------------------------------------------------------------------------

/// The keys row r sees: [lo, hi).
struct Span {
    int64_t lo, hi;
};
__host__ __device__ __forceinline__ Span span_of(const Attend& a, int64_t r) {
    const int64_t pos = a.pos0 + r, lo = a.sh.window > 0 ? pos - a.sh.window + 1 : 0;
    return {lo > a.first ? lo : a.first, (a.last >= 0 ? a.last : pos) + 1};
}
/// A block's part of one row and key head: per query head the largest score, the sum of exp(score - largest), the values' sum.
template <int G>
struct Part {
    float m[G], l[G];
    float o[G][kDim];
};

/// use(i, load(i)) for i = first, first + step, ... in [from, to), in this order; the loads of `Ahead` of them are under way
/// before the first is waited for.
template <int Ahead, typename Load, typename Use>
__device__ __forceinline__ void read_ahead(int first, int step, int from, int to, const Load& load, const Use& use) {
    if constexpr (Ahead == 1) {
        for (int i = first; i < to; i += step)
            if (i >= from) use(i, load(i));
    } else {
        for (int at = first; at < to; at += Ahead * step) {
            decltype(load(at)) held[Ahead];
#pragma unroll
            for (int j = 0; j < Ahead; ++j)
                if (at + j * step >= from && at + j * step < to) held[j] = load(at + j * step);
#pragma unroll
            for (int j = 0; j < Ahead; ++j)
                if (at + j * step >= from && at + j * step < to) use(at + j * step, held[j]);
        }
    }
}

/// Block (row and key head, chunk of kKeys positions from chunk c0 on).
template <int G>
__global__ void attend_kernel(Attend a, int64_t c0, int chunks, Part<G>* __restrict__ parts) {
    __shared__ float4 sq[G][kDim / 4];
    __shared__ __align__(16) float p[kKeys][G];
    __shared__ float part[kThreads], top_of[G];
    __shared__ __align__(16) float half[kDim][G];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, n_kv = a.sh.n_kv;
    const size_t r = blockIdx.x / n_kv, head = blockIdx.x % n_kv;
    const int64_t k0 = (c0 + blockIdx.y) * kKeys;
    const Span see = span_of(a, r);
    const int from = static_cast<int>(max(see.lo - k0, int64_t{0})), to = static_cast<int>(min(see.hi - k0, static_cast<int64_t>(kKeys)));
    if (from >= to) return;
    for (int i = t; i < G * kDim / 4; i += kThreads)
        sq[i / (kDim / 4)][i % (kDim / 4)] = reinterpret_cast<const float4*>(a.q + (r * a.sh.n_head + head * G) * kDim)[i];
    const size_t cell = static_cast<size_t>(k0 % a.kv.cap);
    const __half* keys = static_cast<const __half*>(a.kv.k) + (cell * n_kv + head) * kDim;
    const __half* values = static_cast<const __half*>(a.kv.v) + (cell * n_kv + head) * kDim;
    __syncthreads();

    // Most of a block's time is the wait for its reads.  With four query heads a key head there are more blocks than the card
    // runs at once, and they fill each other's waits.
    constexpr int kAhead = G == 4 ? 1 : 4, kValues = G == 4 ? 1 : 8;
    // scores: a warp a key, lane l the key's values 4 l .. 4 l + 3
    const auto four = [=](int i) { return reinterpret_cast<const uint2*>(keys + static_cast<size_t>(i) * n_kv * kDim)[lane]; };
    read_ahead<kAhead>(warp, kWarps, from, to, four, [&](int i, const uint2& raw) {
        const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&raw.x)), y = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        float s[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float4 q = sq[g][lane];
            s[g] = fmaf(q.w, y.y, fmaf(q.z, y.x, fmaf(q.y, x.y, q.x * x.x)));
        }
        warp_scatter_sum<G>(s, lane);
        if (lane % (32 / G) == 0) p[i][lane * G / 32] = s[0];
    });
    __syncthreads();
    // softmax: query head g on threads g, g + G, ..., each with every (kThreads / G)th key
    const int g = t % G;
    float top = -INFINITY, sum = 0.0f;
    for (int i = t / G; i < to; i += kThreads / G)
        if (i >= from) top = fmaxf(top, p[i][g]);
    part[t] = top;
    __syncthreads();
    if (t < G) {
        for (int i = t; i < kThreads; i += G) top = fmaxf(top, part[i]);
        top_of[t] = top;
    }
    __syncthreads();
    top = top_of[g];
    for (int i = t / G; i < to; i += kThreads / G)
        if (i >= from) {
            const float e = expf(p[i][g] - top);
            p[i][g] = e;
            sum += e;
        }
    part[t] = sum;
    __syncthreads();
    Part<G>& out = parts[static_cast<size_t>(blockIdx.x) * chunks + blockIdx.y];
    if (t < G) {
        sum = 0.0f;
        for (int i = t; i < kThreads; i += G) sum += part[i];
        out.m[t] = top, out.l[t] = sum;
    }
    // values: thread t value t % 128 of the even keys, or of the odd ones
    const int d = t % kDim;
    float o[G];
#pragma unroll
    for (int j = 0; j < G; ++j) o[j] = 0.0f;
    const auto value = [=](int i) { return static_cast<__half>(values[static_cast<size_t>(i) * n_kv * kDim + d]); };
    read_ahead<kValues>(t / kDim, 2, from, to, value, [&](int i, const __half& raw) {
        const float v = __half2float(raw);
#pragma unroll
        for (int j = 0; j < G / 4; ++j) {
            const float4 w = reinterpret_cast<const float4*>(p[i])[j];
            o[4 * j] = fmaf(w.x, v, o[4 * j]);
            o[4 * j + 1] = fmaf(w.y, v, o[4 * j + 1]);
            o[4 * j + 2] = fmaf(w.z, v, o[4 * j + 2]);
            o[4 * j + 3] = fmaf(w.w, v, o[4 * j + 3]);
        }
    });
    if (t >= kDim)
#pragma unroll
        for (int j = 0; j < G; ++j) half[d][j] = o[j];
    __syncthreads();
    if (t < kDim)
#pragma unroll
        for (int j = 0; j < G; ++j) out.o[j][d] = o[j] + half[d][j];
}

/// A block a (query head, row), a thread a value: the chunks in the order of their keys, then the gate.
template <int G>
__global__ void merge_kernel(Attend a, int64_t c0, int chunks, const Part<G>* __restrict__ parts) {
    const int head = blockIdx.x, g = head % G, t = threadIdx.x;
    const size_t r = blockIdx.y, at = (r * a.sh.n_head + head) * kDim + t;
    const Span see = span_of(a, r);
    const Part<G>* p = parts + (r * a.sh.n_kv + head / G) * chunks - c0;
    float top = -INFINITY, l = 0.0f, o = 0.0f;
    for (int64_t c = see.lo / kKeys; c <= (see.hi - 1) / kKeys; ++c) top = fmaxf(top, p[c].m[g]);
    for (int64_t c = see.lo / kKeys; c <= (see.hi - 1) / kKeys; ++c) {
        const float f = expf(p[c].m[g] - top);
        l = fmaf(f, p[c].l[g], l);
        o = fmaf(f, p[c].o[g][t], o);
    }
    a.out[at] = a.gate ? o / l / (1.0f + expf(-a.gate[at])) : o / l;
}

int64_t chunks_of(int64_t keys) { return (keys + kKeys - 1) / kKeys + 1; }   // the first may start anywhere in its chunk

template <int G>
void attend(const Attend& a, int rows, void* scratch, cudaStream_t s) {
    const int64_t c0 = span_of(a, 0).lo / kKeys;
    const int chunks = static_cast<int>((span_of(a, rows - 1).hi - 1) / kKeys - c0 + 1);
    Part<G>* parts = static_cast<Part<G>*>(scratch);
    attend_kernel<G><<<dim3(static_cast<unsigned>(rows * a.sh.n_kv), static_cast<unsigned>(chunks)), kThreads, 0, s>>>(a, c0, chunks, parts);
    merge_kernel<G><<<dim3(static_cast<unsigned>(a.sh.n_head), static_cast<unsigned>(rows)), kDim, 0, s>>>(a, c0, chunks, parts);
}

// ---- a row's best tokens ----------------------------------------------------------------------------------------------

constexpr int kHeld = 16, kPartTokens = kHeld * kThreads;   ///< logits a thread holds, a block takes

/// Block (part, row): kTopRow rounds of the block's largest value.
__global__ void top_kernel(const float* __restrict__ logits, int64_t ld, int64_t vocab, TopPart* __restrict__ out) {
    __shared__ float best[kThreads];
    __shared__ int who;
    const int t = threadIdx.x;
    const int64_t base = static_cast<int64_t>(blockIdx.x) * kPartTokens + t;
    const float* row = logits + static_cast<size_t>(blockIdx.y) * ld;
    TopPart& to = out[static_cast<size_t>(blockIdx.y) * gridDim.x + blockIdx.x];
    float v[kHeld];
#pragma unroll
    for (int i = 0; i < kHeld; ++i) v[i] = base + i * kThreads < vocab ? row[base + i * kThreads] : -INFINITY;
    for (int k = 0; k < kTopRow; ++k) {
        int at = 0;
#pragma unroll
        for (int i = 1; i < kHeld; ++i)
            if (v[i] > v[at]) at = i;
        best[t] = v[at];
        __syncthreads();
        // the block's largest, then the lowest id that has it
        float top = v[at];
#pragma unroll
        for (int o = 16; o; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
        __shared__ float tops[kWarps];
        __shared__ int ids[kWarps];
        if ((t & 31) == 0) tops[t >> 5] = top;
        __syncthreads();
#pragma unroll
        for (int w = 0; w < kWarps; ++w) top = fmaxf(top, tops[w]);
        int id = best[t] == top ? at * kThreads + t : kPartTokens;
#pragma unroll
        for (int o = 16; o; o >>= 1) id = min(id, __shfl_xor_sync(0xffffffffu, id, o));
        if ((t & 31) == 0) ids[t >> 5] = id;
        __syncthreads();
        if (t == 0) {
            for (int w = 0; w < kWarps; ++w) id = min(id, ids[w]);
            who = id;
            to.value[k] = top;
            to.id[k] = static_cast<int32_t>(base) + id;
        }
        __syncthreads();
        if (who % kThreads == t) v[who / kThreads] = -INFINITY;
        __syncthreads();
    }
}

}  // namespace

void block_conv(const float* x, const float* dyn, int64_t ld_dyn, const float* base, int rows, int width, int group, float* out, void* stream) {
    if (rows <= 0) return;
    block_conv_kernel<<<rows, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(x, dyn, ld_dyn, base, width, group, out);
    check("block_conv");
}

void prepare(const Prepare& p, int rows, void* stream) {
    if (rows <= 0) return;
    const int items = (p.q ? p.sh.n_head : 0) + 2 * p.sh.n_kv;
    prepare_kernel<<<dim3(static_cast<unsigned>((items + kWarps - 1) / kWarps), static_cast<unsigned>(rows)), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(p);
    check("prepare");
}

size_t attend_scratch_bytes(int rows, int64_t keys, int n_kv) {
    return static_cast<size_t>(rows) * n_kv * static_cast<size_t>(chunks_of(keys)) * sizeof(Part<kMaxGroup>);
}

void attend_rows(const Attend& a, int rows, void* scratch, void* stream) {
    if (rows <= 0) return;
    const int group = a.sh.n_head / a.sh.n_kv;
    if (a.kv.cap % kKeys != 0 || (group != 4 && group != 8 && group != 16)) throw std::invalid_argument("oldgpu gqa attend_rows: a shape without a kernel");
    if (group == 16) attend<16>(a, rows, scratch, static_cast<cudaStream_t>(stream));
    else if (group == 8) attend<8>(a, rows, scratch, static_cast<cudaStream_t>(stream));
    else attend<4>(a, rows, scratch, static_cast<cudaStream_t>(stream));
    check("attend_rows");
}

void rope_tables(int hd, int rot, double base, int64_t positions, float* lo, float* hi) {
    const int h = hd / 2;
    for (int i = 0; i < h; ++i) {
        const double f = i < rot ? std::pow(base, -2.0 * i / hd) : 0.0;
        for (int b = 0; b < 256; ++b) {
            lo[(static_cast<size_t>(b) * h + i) * 2] = static_cast<float>(std::cos(b * f));
            lo[(static_cast<size_t>(b) * h + i) * 2 + 1] = static_cast<float>(std::sin(b * f));
        }
        for (int64_t a = 0; a < (positions + 255) / 256; ++a) {
            hi[(static_cast<size_t>(a) * h + i) * 2] = static_cast<float>(std::cos(static_cast<double>(a * 256) * f));
            hi[(static_cast<size_t>(a) * h + i) * 2 + 1] = static_cast<float>(std::sin(static_cast<double>(a * 256) * f));
        }
    }
}

int top_parts(int64_t vocab) { return static_cast<int>((vocab + kPartTokens - 1) / kPartTokens); }

void top_rows(const float* logits, int64_t ld, int rows, int64_t vocab, TopPart* out, void* stream) {
    if (rows <= 0) return;
    top_kernel<<<dim3(static_cast<unsigned>(top_parts(vocab)), static_cast<unsigned>(rows)), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(logits, ld, vocab, out);
    check("top_rows");
}

}  // namespace basalt::oldgpu::gqa
