// src/models/mistral5/oldgpu/pictures_kernels.cu - see pictures_kernels.hpp. The math is that of Basalt's image encoder
// (src/models/mistral5/kernels/vision.cu, whose products run on cuBLAS with BF16 rows between them) with FP32 rows, and an
// attention of its own: a block per query and head, its sums in a fixed order.
#include "models/mistral5/oldgpu/pictures_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5::oldgpu {
namespace {

constexpr int kThreads = 256;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

unsigned value_blocks(int64_t count) { return static_cast<unsigned>(std::min<int64_t>((count + kThreads - 1) / kThreads, 8192)); }

// A block's sum, the warps' partial sums added in warp order.
__device__ float block_sum(float v, float* red) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < static_cast<int>(blockDim.x >> 5); ++i) t += red[i];
    __syncthreads();
    return t;
}

__device__ float block_max(float v, float* red) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = -INFINITY;
    for (int i = 0; i < static_cast<int>(blockDim.x >> 5); ++i) t = fmaxf(t, red[i]);
    __syncthreads();
    return t;
}

__global__ void patches_kernel(const float* __restrict__ planar, int gx, int gy, int patch, int ld, float* __restrict__ out) {
    const int r = blockIdx.x, py = r / gx, px = r % gx;
    const int W = gx * patch, H = gy * patch, per = patch * patch;
    for (int i = threadIdx.x; i < ld; i += blockDim.x) {
        float v = 0.f;
        if (i < 3 * per) {
            const int c = i / per, ky = (i % per) / patch, kx = i % patch;
            v = planar[(static_cast<size_t>(c) * H + py * patch + ky) * W + px * patch + kx];
        }
        out[static_cast<size_t>(r) * ld + i] = v;
    }
}

__global__ void rms_kernel(const float* x, const float* __restrict__ w, int n, float eps, float* out) {
    __shared__ float red[32];
    const float* xr = x + static_cast<size_t>(blockIdx.x) * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[static_cast<size_t>(blockIdx.x) * n + i] = xr[i] * inv * w[i];
}

// grid (rows, 2): y 0 q, 1 k
__global__ void rope_kernel(float* q, float* k, int gx, int heads, int hd, float theta) {
    const int r = blockIdx.x, W = heads * hd;
    float* row = (blockIdx.y == 0 ? q : k) + static_cast<size_t>(r) * W;
    const float y = static_cast<float>(r / gx), x = static_cast<float>(r % gx);
    const int half = hd / 2;
    for (int j = threadIdx.x; j < W / 2; j += blockDim.x) {
        const int i = j % half;   // the pair within its head
        // freqs[::2] for the rows' half, freqs[1::2] for the columns'; freqs[m] = theta^(-2m / hd)
        const int m = i < half / 2 ? 2 * i : 2 * (i - half / 2) + 1;
        const float f = static_cast<float>(pow(static_cast<double>(theta), -2.0 * m / hd));
        const float ang = (i < half / 2 ? y : x) * f;
        float sn, cs;
        sincosf(ang, &sn, &cs);
        const float a = row[2 * j], b = row[2 * j + 1];
        row[2 * j] = a * cs - b * sn;
        row[2 * j + 1] = a * sn + b * cs;
    }
}

// grid (queries, heads). A thread scores every kThreads-th key, the keys' weights are normed in the block's order, and a
// thread sums one value of the head over the keys in their order.
__global__ void attend_kernel(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v, int n, int q0,
                              int heads, int hd, float scale, float* __restrict__ scores, float* __restrict__ out) {
    __shared__ float qs[kPictureHeadDim];
    __shared__ float red[32];
    const int qi = blockIdx.x, h = blockIdx.y, W = heads * hd;
    const float* qr = q + static_cast<size_t>(q0 + qi) * W + static_cast<size_t>(h) * hd;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) qs[i] = qr[i];
    __syncthreads();
    float* sc = scores + (static_cast<size_t>(h) * gridDim.x + qi) * n;
    const float* kh = k + static_cast<size_t>(h) * hd;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const float* kr = kh + static_cast<size_t>(j) * W;
        float s = 0.f;
        for (int i = 0; i < hd; ++i) s += qs[i] * kr[i];
        s *= scale;
        sc[j] = s;
        m = fmaxf(m, s);
    }
    m = block_max(m, red);
    float sum = 0.f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const float e = __expf(sc[j] - m);
        sc[j] = e;
        sum += e;
    }
    const float inv = 1.f / block_sum(sum, red);
    const float* vh = v + static_cast<size_t>(h) * hd;
    float* o = out + static_cast<size_t>(q0 + qi) * W + static_cast<size_t>(h) * hd;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float a = 0.f;
        for (int j = 0; j < n; ++j) a += sc[j] * vh[static_cast<size_t>(j) * W + d];
        o[d] = a * inv;
    }
}

__global__ void add_kernel(float* __restrict__ x, const float* __restrict__ y, int64_t count) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += static_cast<int64_t>(gridDim.x) * blockDim.x) x[i] += y[i];
}

__global__ void swiglu_kernel(const float* gate, const float* __restrict__ up, int64_t count, float* out) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float g = gate[i];
        out[i] = g / (1.f + __expf(-g)) * up[i];
    }
}

__global__ void unfold2_kernel(const float* __restrict__ x, int gx, int w, float* __restrict__ out) {
    const int mr = blockIdx.x, mx = gx / 2, by = mr / mx, bx = mr % mx;
    for (int i = threadIdx.x; i < 4 * w; i += blockDim.x) {
        const int c = i / 4, ky = (i % 4) / 2, kx = i % 2;
        out[static_cast<size_t>(mr) * 4 * w + i] = x[(static_cast<size_t>(2 * by + ky) * gx + 2 * bx + kx) * w + c];
    }
}

__global__ void gelu_kernel(float* x, int64_t count) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float v = x[i];
        const float t = tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v));
        x[i] = 0.5f * v * (1.f + t);
    }
}

}  // namespace

void p_patches(const float* planar, int gx, int gy, int patch, int ld, float* out, void* stream) {
    patches_kernel<<<gx * gy, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(planar, gx, gy, patch, ld, out);
    check("p_patches");
}

void p_rms(const float* x, const float* w, int rows, int n, float eps, float* out, void* stream) {
    if (rows <= 0) return;
    rms_kernel<<<rows, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(x, w, n, eps, out);
    check("p_rms");
}

void p_rope(float* q, float* k, int rows, int gx, int heads, int hd, float theta, void* stream) {
    rope_kernel<<<dim3(rows, 2), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(q, k, gx, heads, hd, theta);
    check("p_rope");
}

void p_attend(const float* q, const float* k, const float* v, int n, int q0, int qb, int heads, int hd, float scale,
              float* scores, float* out, void* stream) {
    if (qb <= 0) return;
    if (hd > kPictureHeadDim) throw std::runtime_error("mistral5 p_attend: a head of more than " + std::to_string(kPictureHeadDim) + " values");
    attend_kernel<<<dim3(qb, heads), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(q, k, v, n, q0, heads, hd, scale, scores, out);
    check("p_attend");
}

void p_add(float* x, const float* y, int64_t count, void* stream) {
    if (count <= 0) return;
    add_kernel<<<value_blocks(count), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(x, y, count);
    check("p_add");
}

void p_swiglu(const float* gate, const float* up, int64_t count, float* out, void* stream) {
    if (count <= 0) return;
    swiglu_kernel<<<value_blocks(count), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(gate, up, count, out);
    check("p_swiglu");
}

void p_unfold2(const float* x, int gx, int gy, int w, float* out, void* stream) {
    unfold2_kernel<<<(gx / 2) * (gy / 2), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(x, gx, w, out);
    check("p_unfold2");
}

void p_gelu(float* x, int64_t count, void* stream) {
    if (count <= 0) return;
    gelu_kernel<<<value_blocks(count), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(x, count);
    check("p_gelu");
}

}  // namespace basalt::models::mistral5::oldgpu
