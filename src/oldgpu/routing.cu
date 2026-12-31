// src/oldgpu/routing.cu - see routing.hpp.
#include "oldgpu/routing.hpp"

#include "backend/common/expert_math.hpp"
#include "basalt/kernels/q8_1_finite.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <type_traits>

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
/// Up to here a combining kernel spreads a row over blocks (combine_grid). Measured on an RTX 3060 at widths 2,048 and 2,304:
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

/// The grid of a combining kernel. Up to kFewRows rows have a block for every kThreads values of a row, so that a written
/// token's sum does not wait for one block's threads to go round the row; more rows fill the card with a block each.
dim3 combine_grid(int rows, int n) { return dim3(static_cast<unsigned>(rows), rows <= kFewRows ? static_cast<unsigned>((n + kThreads - 1) / kThreads) : 1u); }

// the host's rows are read straight over the link; a block has every gridDim.y-th run of kThreads values of its row. K: the
// experts of a row where the kernel knows them, so that their places stay in registers and not on a thread's stack; or 0: k
template <int K>
__global__ void combine_kernel(const float* __restrict__ e, const float* __restrict__ host, const uint8_t* __restrict__ off,
                               const float* __restrict__ w, int k, int n, float* __restrict__ out) {
    const size_t r = blockIdx.x;
    if constexpr (K > 0) k = K;
    const float* from[K > 0 ? K : kMost];
    float wj[K > 0 ? K : kMost];
#pragma unroll K > 0 ? K : 1
    for (int j = 0; j < k; ++j) {
        const size_t p = r * k + j;
        from[j] = (off[p] ? host : e) + p * n;
        wj[j] = w[p];
    }
    for (int i = blockIdx.y * kThreads + threadIdx.x; i < n; i += gridDim.y * kThreads) {
        float s = 0.0f;
#pragma unroll K > 0 ? K : 1
        for (int j = 0; j < k; ++j) s = fmaf(wj[j], from[j][i], s);
        out[r * n + i] = s;
    }
}

// combine_kernel with the gated term; a thread reads extra's value before it writes out's, so the two may be one buffer
__global__ void combine_gated_kernel(const float* __restrict__ e, const float* __restrict__ host, const uint8_t* __restrict__ off,
                                     const float* __restrict__ w, const float* __restrict__ gate, int gate_stride, const float* extra, int k, int n,
                                     float* out) {
    const size_t r = blockIdx.x;
    const float* from[kMost];
    float wj[kMost];
    for (int j = 0; j < k; ++j) {
        const size_t p = r * k + j;
        from[j] = (off[p] ? host : e) + p * n;
        wj[j] = w[p];
    }
    const float share = 1.0f / backend::expert_math::one_plus_exp_neg(gate[r * static_cast<size_t>(gate_stride)]);
    for (int i = blockIdx.y * kThreads + threadIdx.x; i < n; i += gridDim.y * kThreads) {
        float s = 0.0f;
        for (int j = 0; j < k; ++j) s = fmaf(wj[j], from[j][i], s);
        out[r * n + i] = fmaf(share, extra[r * n + i], s);
    }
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
                   void* stream) {
    if (rows <= 0) return;
    if (k > kMost) throw std::runtime_error("combine_pairs: too many experts a row");
    const auto launch = [&](auto count) {
        combine_kernel<decltype(count)::value><<<combine_grid(rows, n), kThreads, 0, (cudaStream_t) stream>>>(e, host, off, w, k, n, out);
    };
    switch (k) {
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        default: launch(std::integral_constant<int, 0>{});
    }
    check("combine_pairs");
}

void combine_pairs_gated(const float* e, const float* host, const uint8_t* off, const float* w, const float* gate, int gate_stride, const float* extra,
                         int rows, int k, int n, float* out, void* stream) {
    if (rows <= 0) return;
    if (k > kMost || gate_stride < 1) throw std::runtime_error("combine_pairs_gated: too many experts a row, or no gate");
    combine_gated_kernel<<<combine_grid(rows, n), kThreads, 0, (cudaStream_t) stream>>>(e, host, off, w, gate, gate_stride, extra, k, n, out);
    check("combine_pairs_gated");
}

}  // namespace basalt::oldgpu
