// src/oldgpu/routing.cu - see routing.hpp.
#include "oldgpu/routing.hpp"

#include "backend/common/expert_math.hpp"
#include "basalt/kernels/q8_1_finite.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace basalt::oldgpu {
namespace {

constexpr int kThreads = 256, kWarps = kThreads / 32, kMost = 16;

/// Whether a row of up to 2 * kThreads logits has infinity or NaN: no expert is chosen for it.
__device__ __forceinline__ bool invalid_row(const float* logits, int n) {
    bool bad = false;
#pragma unroll
    for (int i = 0; i < 2; ++i)
        if (const int e = threadIdx.x + i * kThreads; e < n) bad |= basalt::kernels::magnitude_bits(logits[e]) >= basalt::kernels::kNoNumber;
    return __syncthreads_or(bad) != 0;
}
/// Up to here a combining kernel spreads a row over blocks (launch_combine). Measured on an RTX 3060 at widths 2,048 and 2,304:
/// faster to 4 rows, slower from 8 on.
constexpr int kFewRows = 4;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__global__ void route_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int n, int k, float scale,
                             int32_t* __restrict__ ids, float* __restrict__ weights) {
    const size_t r = blockIdx.x;
    const int t = threadIdx.x;
    float key[2], sig[2];
    if (invalid_row(logits + r * n, n)) {
        if (t < k) ids[r * k + t] = -1, weights[r * k + t] = NAN;
        return;
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int e = t + i * kThreads;
        sig[i] = e < n ? 1.0f / (1.0f + __expf(-logits[r * n + e])) : 0.0f;
        key[i] = e < n ? sig[i] + bias[e] : -INFINITY;
    }
    __shared__ float best[kWarps], picked[kMost];
    __shared__ int who[kWarps];
    for (int j = 0; j < k; ++j) {
        const float mine = fmaxf(key[0], key[1]);
        const float top = warp_max(mine);
        int at = mine == top ? (key[0] == top ? t : t + kThreads) : 1 << 20;
#pragma unroll
        for (int o = 16; o; o >>= 1) at = min(at, __shfl_xor_sync(0xffffffffu, at, o));
        if ((t & 31) == 0) best[t >> 5] = top, who[t >> 5] = at;
        __syncthreads();
        float b = best[0];
        int w = who[0];
#pragma unroll
        for (int i = 1; i < kWarps; ++i)
            if (best[i] > b || (best[i] == b && who[i] < w)) b = best[i], w = who[i];
        __syncthreads();
        if (w % kThreads == t) {
            picked[j] = sig[w / kThreads];
            key[w / kThreads] = -INFINITY;
            ids[r * k + j] = w;
        }
        __syncthreads();
    }
    if (t >= k) return;
    float sum = 0.0f;
    for (int j = 0; j < k; ++j) sum += picked[j];
    weights[r * k + t] = picked[t] / (sum + 1e-20f) * scale;
}

// route_rows (routing.hpp): thread t has experts t and t + kThreads. The sums run on thread 0 in the host's order.
__global__ void route_rows_kernel(const float* __restrict__ logits, const float* __restrict__ bias, const float* __restrict__ prior,
                                  const float* __restrict__ expert_scale, int n, int stride, int k, float scale, int gate, bool norm,
                                  int32_t* __restrict__ ids, float* __restrict__ weights) {
    namespace em = backend::expert_math;
    const size_t r = blockIdx.x;
    const int t = threadIdx.x;
    const float* l = logits + r * static_cast<size_t>(stride);
    const bool softmax = gate == static_cast<int>(RouteRule::Gate::softmax);
    float key[2], val[2], mine = -INFINITY;
    if (invalid_row(l, n)) {
        if (t < k) ids[r * k + t] = -1, weights[r * k + t] = NAN;
        return;
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int e = t + i * kThreads;
        val[i] = 0.0f, key[i] = -INFINITY;
        if (e >= n) continue;
        const float x = l[e];
        val[i] = softmax ? x : gate == static_cast<int>(RouteRule::Gate::sigmoid) ? 1.0f / em::one_plus_exp_neg(x) : sqrtf(em::softplus(x));
        key[i] = val[i];
        if (bias != nullptr) key[i] = key[i] + bias[e];
        if (prior != nullptr) key[i] = key[i] + prior[e];
        mine = fmaxf(mine, x);
    }
    __shared__ float best[kWarps], picked[kMost];
    __shared__ int who[kWarps], chosen[kMost];
    // the row's largest logit
    mine = warp_max(mine);
    if ((t & 31) == 0) best[t >> 5] = mine;
    __syncthreads();
    float top = best[0];
#pragma unroll
    for (int i = 1; i < kWarps; ++i) top = fmaxf(top, best[i]);
    __syncthreads();
    for (int j = 0; j < k; ++j) {
        const float m = fmaxf(key[0], key[1]);
        const float high = warp_max(m);
        int at = m == high ? (key[0] == high ? t : t + kThreads) : 1 << 20;
#pragma unroll
        for (int o = 16; o; o >>= 1) at = min(at, __shfl_xor_sync(0xffffffffu, at, o));
        if ((t & 31) == 0) best[t >> 5] = high, who[t >> 5] = at;
        __syncthreads();
        float b = best[0];
        int w = who[0];
#pragma unroll
        for (int i = 1; i < kWarps; ++i)
            if (best[i] > b || (best[i] == b && who[i] < w)) b = best[i], w = who[i];
        __syncthreads();
        if (w % kThreads == t) {
            const float v = val[w / kThreads];
            picked[j] = softmax ? em::exp_any(v - top) : v;
            key[w / kThreads] = -INFINITY;
            chosen[j] = w;
        }
        __syncthreads();
    }
    if (t != 0) return;
    float sum = 0.0f;
    for (int j = 0; j < k; ++j) sum += picked[j];
    if (!norm && softmax) {
        sum = 0.0f;
        for (int e = 0; e < n; ++e) sum += em::exp_any(l[e] - top);
    }
    for (int j = 0; j < k; ++j) {
        float w = picked[j];
        if (norm || softmax) w = w / (sum + 1e-20f);
        w = w * scale;
        if (expert_scale != nullptr) w = w * expert_scale[chosen[j]];
        ids[r * k + j] = chosen[j];
        weights[r * k + j] = w;
    }
}

/// out[r] = the sum of row r's K pairs, and with Gated one more term. The host's rows are read straight over the link. Four
/// values a thread; a block has every gridDim.y-th run of its threads' values of its row. K is known here so that a row's K
/// reads are all under way before the first is used. With Gated a thread reads extra's values before it writes out's, so the
/// two may be one buffer. Without `off` bit p of `bits` says it for pair p.
template <int K, bool Gated>
__global__ void combine_kernel(const float* __restrict__ e, const float* __restrict__ host, const uint8_t* __restrict__ off, uint64_t bits, const float* __restrict__ w,
                               const float* __restrict__ gate, int gate_stride, const float* extra, int n, float* out) {
    const size_t r = blockIdx.x;
    const float* from[K];
    float wj[K];
#pragma unroll
    for (int j = 0; j < K; ++j) {
        const size_t p = r * K + j;
        from[j] = ((off != nullptr ? off[p] != 0 : (bits >> p & 1) != 0) ? host : e) + p * n;
        wj[j] = w[p];
    }
    const float share = Gated ? 1.0f / backend::expert_math::one_plus_exp_neg(gate[r * static_cast<size_t>(gate_stride)]) : 0.0f;
    const int threads = blockDim.x;
    for (int i = 4 * (blockIdx.y * threads + threadIdx.x); i < n; i += 4 * gridDim.y * threads) {
        float4 x[K], s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int j = 0; j < K; ++j) x[j] = *reinterpret_cast<const float4*>(from[j] + i);
#pragma unroll
        for (int j = 0; j < K; ++j)
            s.x = fmaf(wj[j], x[j].x, s.x), s.y = fmaf(wj[j], x[j].y, s.y), s.z = fmaf(wj[j], x[j].z, s.z), s.w = fmaf(wj[j], x[j].w, s.w);
        if constexpr (Gated) {
            const float4 y = *reinterpret_cast<const float4*>(extra + r * n + i);
            s.x = fmaf(share, y.x, s.x), s.y = fmaf(share, y.y, s.y), s.z = fmaf(share, y.z, s.z), s.w = fmaf(share, y.w, s.w);
        }
        *reinterpret_cast<float4*>(out + r * n + i) = s;
    }
}

/// Up to kFewRows rows have a block for every 256 values of a row, so that a written token's sum does not wait for one
/// block's threads to go round the row; more rows fill the card with a block each.
template <bool Gated, int K = kMost>
void launch_combine(const float* e, const float* host, const uint8_t* off, uint64_t bits, const float* w, const float* gate, int gate_stride, const float* extra, int rows, int k, int n,
                    float* out, cudaStream_t s) {
    if constexpr (K > 1)
        if (k < K) return launch_combine<Gated, K - 1>(e, host, off, bits, w, gate, gate_stride, extra, rows, k, n, out, s);
    const bool few = rows <= kFewRows;
    combine_kernel<K, Gated><<<dim3(static_cast<unsigned>(rows), few ? static_cast<unsigned>((n + 255) / 256) : 1u), few ? 64 : 128, 0, s>>>(e, host, off, bits, w, gate,
                                                                                                                                            gate_stride, extra, n, out);
}

/// Four values are read at once.
bool in_fours(int n, std::initializer_list<const void*> all) {
    uintptr_t any = static_cast<uintptr_t>(n % 4);
    for (const void* p : all) any |= reinterpret_cast<uintptr_t>(p) % 16;
    return any == 0;
}

}  // namespace

void route(const float* logits, const float* bias, int rows, int n_expert, int k, float scale, int32_t* ids, float* weights,
           void* stream) {
    if (rows <= 0) return;
    if (n_expert > 2 * kThreads || k > kMost) throw std::runtime_error("route: too many experts");
    route_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(logits, bias, n_expert, k, scale, ids, weights);
    check("route");
}

void route_rows(const RouteRule& u, const float* logits, int rows, int32_t* ids, float* weights, void* stream) {
    if (rows <= 0) return;
    if (u.n_expert < 1 || u.n_expert > 2 * kThreads || u.k < 1 || u.k > kMost || u.k > u.n_expert) throw std::runtime_error("route_rows: up to 512 experts, of which up to 16 a row");
    route_rows_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(logits, u.bias, u.prior, u.expert_scale, u.n_expert, u.stride > 0 ? u.stride : u.n_expert, u.k, u.scale,
                                                                    static_cast<int>(u.gate), u.norm, ids, weights);
    check("route_rows");
}

void combine_pairs(const float* e, const float* host, const uint8_t* off, const float* w, int rows, int k, int n, float* out,
                   void* stream, bool off_written) {
    if (rows <= 0) return;
    if (k < 1 || k > kMost || !in_fours(n, {e, host, out})) throw std::runtime_error("combine_pairs: 1 to 16 experts a row, and rows of whole fours at 16-byte addresses");
    uint64_t bits = 0;
    if (off_written && rows * k <= 64) {
        for (int p = 0; p < rows * k; ++p) bits |= static_cast<uint64_t>(off[p] != 0) << p;
        off = nullptr;
    }
    launch_combine<false>(e, host, off, bits, w, nullptr, 0, nullptr, rows, k, n, out, static_cast<cudaStream_t>(stream));
    check("combine_pairs");
}

void combine_pairs_gated(const float* e, const float* host, const uint8_t* off, const float* w, const float* gate, int gate_stride, const float* extra,
                         int rows, int k, int n, float* out, void* stream) {
    if (rows <= 0) return;
    if (k < 1 || k > kMost || gate_stride < 1 || !in_fours(n, {e, host, extra, out}))
        throw std::runtime_error("combine_pairs_gated: 1 to 16 experts a row, a gate, and rows of whole fours at 16-byte addresses");
    launch_combine<true>(e, host, off, 0, w, gate, gate_stride, extra, rows, k, n, out, static_cast<cudaStream_t>(stream));
    check("combine_pairs_gated");
}

}  // namespace basalt::oldgpu
