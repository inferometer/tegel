// tests/models/qwen4exp/ple_gate_reference.cu - the n-gram gate one element and one stream after another, whose bits
// ple_block's has to keep.
#include "models/qwen4exp/backend_ext_math.cuh"
#include "models/qwen4exp/backend_ext_reduce.cuh"
#include "ple_gate_reference.hpp"

#include <cuda_runtime.h>

namespace basalt::models::qwen4exp::backend_ext {
namespace {

__device__ void norm(const float* x, const float* gamma, float* y, int N) {
    float part = 0.0f;
    for (int d = threadIdx.x; d < N; d += blockDim.x) part += x[d] * x[d];
    const float scale = math::rsqrt_f32(cuda::block_sum_256(part) / static_cast<float>(N) + 1e-6f);
    for (int d = threadIdx.x; d < N; d += blockDim.x) y[d] = (scale * x[d]) * gamma[d];
    __syncthreads();
}

__global__ void gate_kernel(PleGateReference a) {
    const int tid = threadIdx.x, N = a.n_embd, row = blockIdx.x * a.hc * N;
    const float* value = a.value + blockIdx.x * N;
    __shared__ float gate;
    for (int c = 0; c < a.hc; ++c) {
        const int at = c * N;
        float *key = a.gated + row + at, *query = a.normalized + row + at;
        norm(key, a.norm_key + at, key, N);
        norm(a.R + row + at, a.norm_query + at, query, N);
        float part = 0.0f;
        for (int d = tid; d < N; d += blockDim.x) part = fmaf(key[d], query[d], part);
        const float sum = cuda::block_sum_256(part);
        if (tid == 0) {
            const float s = sum * math::rsqrt_f32(static_cast<float>(N)), size = math::sqrt_f32(fabsf(s) > 1e-6f ? fabsf(s) : 1e-6f);
            gate = math::sigmoid((s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f)) * size);
        }
        __syncthreads();
        for (int d = tid; d < N; d += blockDim.x) key[d] = value[d] * gate;
        __syncthreads();
        norm(key, a.norm_conv + at, query, N);
    }
}

}  // namespace

void ple_gate_reference(const PleGateReference& a, int rows, void* stream) {
    gate_kernel<<<static_cast<unsigned>(rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(a);
}

}  // namespace basalt::models::qwen4exp::backend_ext
