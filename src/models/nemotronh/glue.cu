// src/models/nemotronh/glue.cu - portable CUDA RMSNorm and residual add for the Nemotron-H session (sm_60+).
#include "models/nemotronh/glue.hpp"

#include <cuda_runtime.h>

#include <string>

namespace basalt::models::nemotronh::glue {
namespace {

__global__ void __launch_bounds__(256) rms_norm_rows_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                            float* __restrict__ out, int rows, int cols, float eps) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    __shared__ float red[256];
    const float* xr = x + static_cast<int64_t>(row) * cols;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) ss = fmaf(xr[c], xr[c], ss);
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / static_cast<float>(cols) + eps);
    float* yr = out + static_cast<int64_t>(row) * cols;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) yr[c] = xr[c] * inv * w[c];
}

__global__ void __launch_bounds__(256) add_rows_kernel(const float* __restrict__ src, float* __restrict__ acc,
                                                       int64_t count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) acc[i] += src[i];
}

backend::Result launch_error(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return {};
    const char* s = cudaGetErrorString(e);
    return backend::error(std::string("nemotronh glue ") + what + ": " + (s != nullptr ? s : "unknown CUDA error"));
}

}  // namespace

backend::Result rms_norm_rows(const float* x, const float* w, float* out, int rows, int cols, float eps, void* stream) {
    if (rows <= 0 || cols <= 0) return {};
    if (x == nullptr || w == nullptr || out == nullptr) return backend::error("nemotronh glue rms_norm: null argument");
    rms_norm_rows_kernel<<<static_cast<unsigned>(rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(x, w, out, rows,
                                                                                                      cols, eps);
    return launch_error("rms_norm");
}

backend::Result add_rows(const float* src, float* acc, int64_t count, void* stream) {
    if (count <= 0) return {};
    if (src == nullptr || acc == nullptr) return backend::error("nemotronh glue add_rows: null argument");
    const unsigned blocks = static_cast<unsigned>((count + 255) / 256);
    add_rows_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(src, acc, count);
    return launch_error("add_rows");
}

}  // namespace basalt::models::nemotronh::glue
