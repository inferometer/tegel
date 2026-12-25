// src/oldgpu/routing.cu - see routing.hpp.
#include "oldgpu/routing.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::oldgpu {
namespace {

constexpr int kThreads = 256, kWarps = kThreads / 32, kMost = 16;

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

// the host's rows are read straight over the link
__global__ void combine_kernel(const float* __restrict__ e, const float* __restrict__ host, const uint8_t* __restrict__ off,
                               const float* __restrict__ w, int k, int n, float* __restrict__ out) {
    const size_t r = blockIdx.x;
    const float* from[kMost];
    float wj[kMost];
    for (int j = 0; j < k; ++j) {
        const size_t p = r * k + j;
        from[j] = (off[p] ? host : e) + p * n;
        wj[j] = w[p];
    }
    for (int i = threadIdx.x; i < n; i += kThreads) {
        float s = 0.0f;
        for (int j = 0; j < k; ++j) s = fmaf(wj[j], from[j][i], s);
        out[r * n + i] = s;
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

void combine_pairs(const float* e, const float* host, const uint8_t* off, const float* w, int rows, int k, int n, float* out,
                   void* stream) {
    if (rows <= 0) return;
    if (k > kMost) throw std::runtime_error("combine_pairs: too many experts a row");
    combine_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(e, host, off, w, k, n, out);
    check("combine_pairs");
}

}  // namespace basalt::oldgpu
