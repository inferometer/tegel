// src/oldgpu/picture_products.cu - see picture_products.hpp.
#include "oldgpu/picture_products.hpp"

#include "backend/common/mx_gemm.hpp"
#include "basalt/core/device.hpp"
#include "basalt/vision/encoder_cuda.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace basalt::oldgpu {
namespace {

constexpr int kHeads = 16;
constexpr size_t kAlign = 256;
size_t up(size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

// y [rows][wide] = x [rows][k] in FP32, zeros behind a row
__global__ void rows_to_f32_k(const __nv_bfloat16* __restrict__ x, float* __restrict__ y, int64_t total, int k, int wide) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t r = i / wide;
    const int c = static_cast<int>(i % wide);
    y[i] = c < k ? __bfloat162float(x[r * k + c]) : 0.0f;
}
// y [rows][wide] = w [rows][k], zeros behind a row
__global__ void rows_wider_k(const uint16_t* __restrict__ w, uint16_t* __restrict__ y, int64_t total, int k, int wide) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t r = i / wide;
    const int c = static_cast<int>(i % wide);
    y[i] = c < k ? w[r * k + c] : uint16_t{0};
}
unsigned blocks(int64_t n, int per) { return static_cast<unsigned>((n + per - 1) / per); }

bool launched(const char* what, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

__device__ inline float value(float v) { return v; }
__device__ inline float value(uint16_t bf16) { return __uint_as_float(static_cast<uint32_t>(bf16) << 16); }

// y [m][n] = x [m][k] . w [n][k]: a tile of 64 rows by 64 outputs a block, 4 by 4 of them a thread, 16 values of x and of
// w a step, so a value read from shared memory serves four products.
constexpr int kTile = 64, kSide = 4, kStep = 16, kTileThreads = (kTile / kSide) * (kTile / kSide);
template <typename TX, typename TW>
__global__ void __launch_bounds__(kTileThreads) product_tile_k(const TX* __restrict__ x, const TW* __restrict__ w, float* __restrict__ y,
                                                               int m, int n, int k) {
    __shared__ float sx[kStep][kTile], sw[kStep][kTile];
    const int r = threadIdx.x / (kTile / kSide) * kSide, o = threadIdx.x % (kTile / kSide) * kSide;
    const int64_t r0 = static_cast<int64_t>(blockIdx.y) * kTile, o0 = static_cast<int64_t>(blockIdx.x) * kTile;
    float sum[kSide][kSide];
#pragma unroll
    for (int i = 0; i < kSide; ++i)
#pragma unroll
        for (int j = 0; j < kSide; ++j) sum[i][j] = 0.0f;
    for (int k0 = 0; k0 < k; k0 += kStep) {
        for (int i = threadIdx.x; i < kTile * kStep; i += kTileThreads) {
            const int a = i / kStep, c = i % kStep;
            const bool in = k0 + c < k;
            sx[c][a] = in && r0 + a < m ? value(x[(r0 + a) * k + k0 + c]) : 0.0f;
            sw[c][a] = in && o0 + a < n ? value(w[(o0 + a) * k + k0 + c]) : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < kStep; ++c) {
            float xs[kSide], ws[kSide];
#pragma unroll
            for (int i = 0; i < kSide; ++i) xs[i] = sx[c][r + i], ws[i] = sw[c][o + i];
#pragma unroll
            for (int i = 0; i < kSide; ++i)
#pragma unroll
                for (int j = 0; j < kSide; ++j) sum[i][j] += xs[i] * ws[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < kSide; ++i)
#pragma unroll
        for (int j = 0; j < kSide; ++j)
            if (r0 + r + i < m && o0 + o + j < n) y[(r0 + r + i) * n + o0 + o + j] = sum[i][j];
}
template <typename TX, typename TW>
void product_tile(cudaStream_t s, const TX* x, const TW* w, float* y, int m, int n, int k) {
    product_tile_k<TX, TW><<<dim3(blocks(n, kTile), blocks(m, kTile)), kTileThreads, 0, s>>>(x, w, y, m, n, k);
}

bool product_bf16(void* stream, const uint16_t* x, const uint16_t* w, int top, float* y, int m, int n, int k, uint8_t* work,
                  size_t work_bytes, std::string& err) {
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (!core::device_tensor_cores()) {   // FP32 from the BF16 values as they lie
        product_tile(s, x, w, y, m, n, k);
        return launched("a product of the vision encoder", err);
    }
    const int wide = (k + 31) / 32 * 32;   // the products take rows of a multiple of 32 values
    size_t used = 0;
    if (wide != k) {
        used = up(static_cast<size_t>(n) * wide * 2);
        if (used > work_bytes) return err = "the vision encoder's scratch is smaller than a matrix", false;
        const int64_t total = static_cast<int64_t>(n) * wide;
        rows_wider_k<<<blocks(total, 256), 256, 0, s>>>(w, reinterpret_cast<uint16_t*>(work), total, k, wide);
        w = reinterpret_cast<const uint16_t*>(work);
    }
    // rows at a time: their FP32 values and, behind them, the halves the tensor cores read
    const size_t row = static_cast<size_t>(wide) * 6;
    const int64_t piece = std::min<int64_t>(m, static_cast<int64_t>((work_bytes - used - std::min(work_bytes - used, 2 * kAlign)) / row));
    if (piece < 1) return err = "the vision encoder's scratch is smaller than a row", false;
    float* xf = reinterpret_cast<float*>(work + used);
    uint16_t* halves = reinterpret_cast<uint16_t*>(work + used + up(static_cast<size_t>(piece) * wide * 4));
    backend::mx::Bf16 mat;
    mat.w = w, mat.n_out = n, mat.n_in = wide, mat.top = top;
    for (int64_t r = 0; r < m; r += piece) {
        const int rows = static_cast<int>(std::min<int64_t>(piece, m - r));
        const int64_t total = static_cast<int64_t>(rows) * wide;
        rows_to_f32_k<<<blocks(total, 256), 256, 0, s>>>(reinterpret_cast<const __nv_bfloat16*>(x) + r * k, xf, total, k, wide);
        if (!backend::mx::bf16_batch(s, mat, xf, y + r * n, rows, halves, err, n)) return false;
    }
    return launched("a product of the vision encoder", err);
}

bool product_f32(void* stream, const float* x, const float* w, float* y, int m, int n, int k, std::string& err) {
    product_tile(static_cast<cudaStream_t>(stream), x, w, y, m, n, k);
    return launched("the patch product of the vision encoder", err);
}

// One head and 64 queries a block, four threads a query: each takes a quarter of a tile's 32 keys, then a quarter of the
// head's values. The softmax state is a query's own, as in the tensor-core kernel.
constexpr int kQueries = 64, kKeys = 32, kParts = 4;
template <int HD, int HDP>
__global__ void __launch_bounds__(kQueries * kParts) attention_fp32_k(const __half* __restrict__ Q, const __half* __restrict__ K,
                                                                     const __half* __restrict__ V, __nv_bfloat16* __restrict__ O, int n,
                                                                     int q_begin, int q_end, float scale_log2) {
    constexpr int kMine = kKeys / kParts, kOut = HD / kParts, kThreads = kQueries * kParts;
    __shared__ float sq[kQueries * HD], sk[kKeys * HD], sv[kKeys * HD], sp[kQueries * kKeys];
    const int h = blockIdx.y, q0 = q_begin + blockIdx.x * kQueries, tid = threadIdx.x, q = tid / kParts, part = tid % kParts;
    const __half* Qh = Q + static_cast<size_t>(h) * n * HDP;
    const __half* Kh = K + static_cast<size_t>(h) * n * HDP;
    const __half* Vh = V + static_cast<size_t>(h) * n * HDP;
    for (int i = tid; i < kQueries * HD; i += kThreads) {
        const int r = i / HD, c = i % HD;
        sq[i] = q0 + r < q_end ? __half2float(Qh[static_cast<size_t>(q0 + r) * HDP + c]) : 0.0f;
    }
    float o[kOut];
#pragma unroll
    for (int d = 0; d < kOut; ++d) o[d] = 0.0f;
    float top = -INFINITY, weight = 0.0f;
    for (int k0 = 0; k0 < n; k0 += kKeys) {
        __syncthreads();
        for (int i = tid; i < kKeys * HD; i += kThreads) {
            const int r = i / HD, c = i % HD;
            const bool in = k0 + r < n;
            sk[i] = in ? __half2float(Kh[static_cast<size_t>(k0 + r) * HDP + c]) : 0.0f;
            sv[i] = in ? __half2float(Vh[static_cast<size_t>(k0 + r) * HDP + c]) : 0.0f;
        }
        __syncthreads();
        float s[kMine], most = -INFINITY;
#pragma unroll
        for (int j = 0; j < kMine; ++j) s[j] = 0.0f;
        for (int d = 0; d < HD; ++d) {   // a query's value serves the thread's eight keys
            const float a = sq[q * HD + d];
#pragma unroll
            for (int j = 0; j < kMine; ++j) s[j] += a * sk[(part * kMine + j) * HD + d];
        }
#pragma unroll
        for (int j = 0; j < kMine; ++j) {
            s[j] = k0 + part * kMine + j < n ? s[j] * scale_log2 : -INFINITY;
            most = fmaxf(most, s[j]);
        }
        // a query's four threads are neighbours in a warp
        most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 1));
        most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 2));
        const float now = fmaxf(top, most), keep = exp2f(top - now);
        top = now;
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < kMine; ++j) {
            s[j] = exp2f(s[j] - now);
            sum += s[j];
            sp[q * kKeys + part * kMine + j] = s[j];
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        weight = weight * keep + sum;
        __syncthreads();
#pragma unroll
        for (int d = 0; d < kOut; ++d) o[d] *= keep;
        for (int key = 0; key < kKeys; ++key) {   // a weight serves the thread's outputs
            const float a = sp[q * kKeys + key];
#pragma unroll
            for (int d = 0; d < kOut; ++d) o[d] += a * sv[key * HD + part * kOut + d];
        }
    }
    if (q0 + q >= q_end) return;
    const float inv = 1.0f / weight;
    __nv_bfloat16* to = O + static_cast<size_t>(q0 + q - q_begin) * (kHeads * HD) + h * HD + part * kOut;
#pragma unroll
    for (int d = 0; d < kOut; ++d) to[d] = __float2bfloat16_rn(o[d] * inv);
}

void attention(const void* q, const void* k, const void* v, void* out, int n, int q_begin, int q_end, int head_dim, float scale_log2,
               void* stream) {
    picture_attention_fp32(q, k, v, out, n, q_begin, q_end, head_dim, scale_log2, static_cast<cudaStream_t>(stream));
}

}  // namespace

void picture_attention_fp32(const void* q, const void* k, const void* v, void* out, int n, int q_begin, int q_end, int head_dim,
                            float scale_log2, cudaStream_t s) {
    const dim3 grid(blocks(q_end - q_begin, kQueries), kHeads);
    const __half *Q = static_cast<const __half*>(q), *K = static_cast<const __half*>(k), *V = static_cast<const __half*>(v);
    __nv_bfloat16* O = static_cast<__nv_bfloat16*>(out);
    if (head_dim == 64) attention_fp32_k<64, 64><<<grid, kQueries * kParts, 0, s>>>(Q, K, V, O, n, q_begin, q_end, scale_log2);
    else attention_fp32_k<72, 80><<<grid, kQueries * kParts, 0, s>>>(Q, K, V, O, n, q_begin, q_end, scale_log2);
}

void use_picture_products() {
    vision::Products p;
    p.bf16 = product_bf16;
    p.f32 = product_f32;
    if (!core::device_tensor_cores()) p.attention = attention;
    p.stream_layers = true;   // a region of a few hundred MiB, not the whole tower
    vision::set_products(p);
}

}  // namespace basalt::oldgpu
