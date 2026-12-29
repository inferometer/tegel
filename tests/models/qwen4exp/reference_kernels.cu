// tests/models/qwen4exp/reference_kernels.cu - plain loops, one element, cell and stream after another, whose bits the
// kernels of backend_ext_kernels.cu and backend_ext_qsa.cu have to keep.
#include "models/qwen4exp/backend_ext_math.cuh"
#include "models/qwen4exp/backend_ext_pair.cuh"
#include "models/qwen4exp/backend_ext_reduce.cuh"
#include "reference_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>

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

__global__ void rotate_kernel(float* x, const int32_t* pos, const float* cos_tab, const float* sin_tab, int cols, int n_rot) {
    const int half = n_rot / 2, tid = threadIdx.x;
    if (tid >= half) return;
    float* v = x + static_cast<int64_t>(blockIdx.x) * cols;
    const int64_t at = static_cast<int64_t>(pos[blockIdx.x]) * half + tid;
    const float a = v[tid], b = v[tid + half], c = cos_tab[at], s = sin_tab[at];
    v[tid] = fmaf(a, c, -__fmul_rn(b, s));
    v[tid + half] = fmaf(b, c, __fmul_rn(a, s));
}

/// A block a head.  The softmax runs over tiles of 256 cells, each from its own maximum, and joins them at the end.
__global__ void attention_kernel(AttentionReference a) {
    constexpr int kTile = 256, kTiles = 9, kWarps = 8;
    __shared__ float weight[kTile], acc[kWarps][kTile], warp_max[kWarps], tiles[kTiles][kTile], tile_max[kTiles], tile_sum[kTiles];
    const int head = blockIdx.x, D = a.head_dim, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int kv = head / (a.n_head / a.n_head_kv), width = a.steps[kQsaStepWidth], n = (width + kTile - 1) / kTile;
    const float* q = a.q + head * D;
    const auto pool_row = [&](int j) {
        const int cell = a.ids[j], page = cell < 0 ? -1 : a.pools.page_table[cell / a.page_size];
        return page < 0 ? int64_t{-1} : static_cast<int64_t>(page * a.n_head_kv + kv) * a.page_size + cell % a.page_size;
    };
    const auto element = [&](const uint16_t* f16, const int8_t* q8, const uint16_t* scales, int64_t row, int d) {
        if (a.pools.mode == QsaKvMode::F16) return __half2float(__ushort_as_half(f16[row * D + d]));
        const float scale = __half2float(__ushort_as_half(scales[row * (D / 64) + d / 64]));
        return isfinite(scale) ? static_cast<float>(q8[row * D + d]) * scale : 0.0f;
    };
    for (int t = 0; t < n; ++t) {
        const int cells = min(width - t * kTile, kTile);
        for (int j = warp; j < cells; j += kWarps) {
            const int64_t row = pool_row(t * kTile + j);
            float dot = 0.0f;
            for (int d = lane; row >= 0 && d < D; d += 32) dot = fmaf(element(a.pools.k_pool, a.pools.k_q, a.pools.k_scale, row, d), q[d], dot);
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
            if (lane == 0) weight[j] = row >= 0 ? dot * math::rsqrt_f32(static_cast<float>(D)) : -INFINITY;
        }
        __syncthreads();
        float m = tid < cells ? weight[tid] : -INFINITY;
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        if (lane == 0) warp_max[warp] = m;
        __syncthreads();
        for (int w = 0; w < kWarps; ++w) m = fmaxf(m, warp_max[w]);
        __syncthreads();
        if (tid < cells) weight[tid] = m == -INFINITY ? 0.0f : math::exp_f32(weight[tid] - m);
        for (int d = lane; d < D; d += 32) acc[warp][d] = 0.0f;
        __syncthreads();
        for (int j = warp; j < cells; j += kWarps) {
            const int64_t row = pool_row(t * kTile + j);
            for (int d = lane; row >= 0 && d < D; d += 32) acc[warp][d] = fmaf(weight[j], element(a.pools.v_pool, a.pools.v_q, a.pools.v_scale, row, d), acc[warp][d]);
        }
        __syncthreads();
        if (tid < D) {
            float v = 0.0f;
            for (int w = 0; w < kWarps; ++w) v += acc[w][tid];
            tiles[t][tid] = v;
        }
        const float sum = cuda::block_sum_256(tid < cells ? weight[tid] : 0.0f);
        if (tid == 0) tile_max[t] = m, tile_sum[t] = sum;
        __syncthreads();
    }
    if (tid >= D) return;
    float m = -INFINITY, v = 0.0f, l = 0.0f;
    for (int t = 0; t < n; ++t) m = fmaxf(m, tile_max[t]);
    for (int t = 0; m != -INFINITY && t < n; ++t) {
        const float w = math::exp_f32(tile_max[t] - m);
        v = fmaf(w, tiles[t][tid], v), l = fmaf(w, tile_sum[t], l);
    }
    const float raw = l > 0.0f ? v / l : 0.0f;
    a.attn[head * D + tid] = raw;
    a.attn_gated[head * D + tid] = raw * math::sigmoid(a.q_full[head * 2 * D + D + tid]);
}

__global__ void route_exp_kernel(const float* a, const float* b, double* out, int count) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= count) return;
    const pair::Pair e = pair::exp_of_difference(a[i], b[i]);
    out[i] = static_cast<double>(e.h) + static_cast<double>(e.l);
}

}  // namespace

void route_exp_reference(const float* a, const float* b, double* out, int count, void* stream) {
    route_exp_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(a, b, out, count);
}

void rotate_reference(float* x, const int32_t* pos, const float* cos_tab, const float* sin_tab, int count, int cols, int n_rot, void* stream) {
    rotate_kernel<<<static_cast<unsigned>(count), 256, 0, static_cast<cudaStream_t>(stream)>>>(x, pos, cos_tab, sin_tab, cols, n_rot);
}

void attention_reference(const AttentionReference& a, void* stream) {
    attention_kernel<<<static_cast<unsigned>(a.n_head), 256, 0, static_cast<cudaStream_t>(stream)>>>(a);
}

void ple_gate_reference(const PleGateReference& a, int rows, void* stream) {
    gate_kernel<<<static_cast<unsigned>(rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(a);
}

}  // namespace basalt::models::qwen4exp::backend_ext
