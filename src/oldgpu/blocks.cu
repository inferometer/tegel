// src/oldgpu/blocks.cu - see blocks.hpp.
#include "oldgpu/blocks.hpp"

#include "backend/common/expert_math.hpp"

#include <stdexcept>
#include <string>

namespace basalt::oldgpu {
namespace {

constexpr int kThreads = 256, kWarps = kThreads / 32, kLimit = 8192;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

/// `join` over the block's values, on every thread.
template <class Join>
__device__ __forceinline__ float over_block(float x, Join join) {
    __shared__ float part[kWarps];
#pragma unroll
    for (int o = 16; o; o >>= 1) x = join(x, __shfl_xor_sync(0xffffffffu, x, o));
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    x = part[0];
#pragma unroll
    for (int w = 1; w < kWarps; ++w) x = join(x, part[w]);
    __syncthreads();
    return x;
}
__device__ __forceinline__ float block_sum(float x) {
    return over_block(x, [](float a, float b) { return a + b; });
}
__device__ __forceinline__ float block_max(float x) {
    return over_block(x, [](float a, float b) { return fmaxf(a, b); });
}

/// A block a row, a thread every 256th value. The loops have the widest row's length, so that a thread's values are
/// registers and its reads are all under way at once: with the row's own length they went one after the other.
__global__ void add_norm_kernel(float* __restrict__ x, const float* __restrict__ update, const float* __restrict__ weight, int n, float eps, float* __restrict__ out, int ld_out,
                              int32_t* invalid) {
    constexpr int kMost = kLimit / kThreads;
    const int t = threadIdx.x, k = n / kThreads;
    const size_t at = static_cast<size_t>(blockIdx.x) * n + t;
    float v[kMost], u[kMost], w[kMost], sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kMost; ++i) v[i] = i < k ? x[at + i * kThreads] : 0.0f;
#pragma unroll
    for (int i = 0; i < kMost; ++i) w[i] = i < k ? weight[i * kThreads + t] : 0.0f;
    if (update != nullptr) {
#pragma unroll
        for (int i = 0; i < kMost; ++i) u[i] = i < k ? update[at + i * kThreads] : 0.0f;
#pragma unroll
        for (int i = 0; i < kMost; ++i)
            if (i < k) x[at + i * kThreads] = v[i] += u[i];
    }
#pragma unroll
    for (int i = 0; i < kMost; ++i)
        if (i < k) sum = fmaf(v[i], v[i], sum);
    const float all = block_sum(sum), inv = 1.0f / sqrtf(all / static_cast<float>(n) + eps);
    if (invalid != nullptr && t == 0 && !isfinite(all)) *invalid = 1;
    float* to = out + static_cast<size_t>(blockIdx.x) * ld_out + t;
#pragma unroll
    for (int i = 0; i < kMost; ++i)
        if (i < k) to[i * kThreads] = v[i] * inv * w[i];
}

__global__ void add_kernel(float* __restrict__ x, const float* __restrict__ update, int64_t count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (i < count) x[i] += update[i];
}

/// A block has kThreads values of a row.
__global__ void scale_rows_kernel(float* __restrict__ x, int n, int64_t ld, float by, const float* __restrict__ of_each) {
    const int i = static_cast<int>(blockIdx.x) * kThreads + threadIdx.x;
    if (i >= n) return;
    float& v = x[static_cast<int64_t>(blockIdx.y) * ld + i];
    v *= by;
    if (of_each != nullptr) v *= of_each[i];
}

__global__ void swiglu_kernel(const float* __restrict__ gate, float* __restrict__ up, int64_t count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (i < count) up[i] = backend::expert_math::silu(gate[i]) * up[i];
}

/// A block has kThreads values of a row, as in the two after it.
__global__ void swiglu_rows_kernel(const float* __restrict__ gate_up, int n, float* __restrict__ out) {
    const int i = static_cast<int>(blockIdx.x) * kThreads + threadIdx.x;
    if (i >= n) return;
    const float* row = gate_up + static_cast<int64_t>(blockIdx.y) * 2 * n;
    out[static_cast<int64_t>(blockIdx.y) * n + i] = backend::expert_math::silu(row[i]) * row[n + i];
}

__global__ void part_rows_kernel(int32_t* __restrict__ ids, int32_t* __restrict__ bounds, int parts, int rows, int part_step, int row_step) {
    const int i = static_cast<int>(blockIdx.x) * kThreads + threadIdx.x;
    if (i < parts * rows) ids[i] = i / rows * part_step + i % rows * row_step;
    if (i <= parts) bounds[i] = i * rows;
}

struct Scales {
    float of[kMostParts];
};
__global__ void sum_parts_kernel(const float* __restrict__ x, Scales by, int parts, int rows, int n, float* __restrict__ out) {
    const int i = static_cast<int>(blockIdx.x) * kThreads + threadIdx.x;
    if (i >= n) return;
    float sum = 0.0f;
    for (int p = 0; p < parts; ++p) sum = fmaf(x[(static_cast<int64_t>(p) * rows + blockIdx.y) * n + i], by.of[p], sum);
    out[static_cast<int64_t>(blockIdx.y) * n + i] = sum;
}

__global__ void likeliest_kernel(const float* __restrict__ logits, int n, int32_t* __restrict__ best, float* __restrict__ log_chance) {
    const float* row = logits + static_cast<size_t>(blockIdx.x) * n;
    float top = -INFINITY, sum = 0.0f;
    int at = 0;
    for (int i = threadIdx.x; i < n; i += kThreads)
        if (row[i] > top) top = row[i], at = i;
    const float high = block_max(top);
    for (int i = threadIdx.x; i < n; i += kThreads) sum += __expf(row[i] - high);
    sum = block_sum(sum);
    // FP32 holds the places below 2^24
    const float place = -block_max(top == high ? -static_cast<float>(at) : -INFINITY);
    // infinity or NaN among the logits leaves no finite sum: no token then
    if (threadIdx.x == 0) best[blockIdx.x] = isfinite(sum) ? static_cast<int32_t>(place) : -1, log_chance[blockIdx.x] = -logf(sum);
}

unsigned blocks(int64_t count) { return static_cast<unsigned>((count + kThreads - 1) / kThreads); }

}  // namespace

void add_norm(float* x, const float* update, const float* weight, int rows, int n, float eps, float* out, cudaStream_t st, int ld_out, int32_t* invalid) {
    if (rows <= 0) return;
    if (n % kThreads != 0 || n > kLimit) throw std::runtime_error("add_norm: unsupported width");
    add_norm_kernel<<<static_cast<unsigned>(rows), kThreads, 0, st>>>(x, update, weight, n, eps, out, ld_out > 0 ? ld_out : n, invalid);
    check("add_norm");
}

void add(float* x, const float* update, int64_t count, cudaStream_t st) {
    if (count <= 0) return;
    add_kernel<<<blocks(count), kThreads, 0, st>>>(x, update, count);
    check("add");
}

void scale_rows(float* x, int rows, int n, int64_t ld, float by, const float* of_each, cudaStream_t st) {
    if (rows <= 0 || n <= 0) return;
    scale_rows_kernel<<<dim3(blocks(n), static_cast<unsigned>(rows)), kThreads, 0, st>>>(x, n, ld, by, of_each);
    check("scale_rows");
}

void swiglu(const float* gate, float* up, int64_t count, cudaStream_t st) {
    if (count <= 0) return;
    swiglu_kernel<<<blocks(count), kThreads, 0, st>>>(gate, up, count);
    check("swiglu");
}

void swiglu_rows(const float* gate_up, int rows, int n, float* out, cudaStream_t st) {
    if (rows <= 0 || n <= 0) return;
    swiglu_rows_kernel<<<dim3(blocks(n), static_cast<unsigned>(rows)), kThreads, 0, st>>>(gate_up, n, out);
    check("swiglu_rows");
}

void part_rows(int32_t* ids, int32_t* bounds, int parts, int rows, int part_step, int row_step, cudaStream_t st) {
    if (parts <= 0 || rows <= 0) return;
    part_rows_kernel<<<blocks(static_cast<int64_t>(parts) * rows + 1), kThreads, 0, st>>>(ids, bounds, parts, rows, part_step, row_step);
    check("part_rows");
}

void sum_parts(const float* x, const float* scales, int parts, int rows, int n, float* out, cudaStream_t st) {
    if (parts <= 0 || rows <= 0 || n <= 0) return;
    if (parts > kMostParts) throw std::runtime_error("sum_parts: too many parts");
    Scales by{};
    for (int p = 0; p < parts; ++p) by.of[p] = scales[p];
    sum_parts_kernel<<<dim3(blocks(n), static_cast<unsigned>(rows)), kThreads, 0, st>>>(x, by, parts, rows, n, out);
    check("sum_parts");
}

void likeliest(const float* logits, int rows, int n, int32_t* best, float* log_chance, cudaStream_t st) {
    if (rows <= 0) return;
    if (n > 1 << 24) throw std::runtime_error("likeliest: too many logits");
    likeliest_kernel<<<static_cast<unsigned>(rows), kThreads, 0, st>>>(logits, n, best, log_chance);
    check("likeliest");
}

std::vector<int> kernel_archs() {
    std::vector<int> archs;
    for (const int a : {__CUDA_ARCH_LIST__}) archs.push_back(a / 10);
    return archs;
}

}  // namespace basalt::oldgpu
