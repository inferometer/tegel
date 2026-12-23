// src/models/qwen4exp/backend_ext_gemm.cu - portable batched matrix product over packed weight rows.
//
// One warp owns one output row.  Lane l reads elements l, l+32, ...; a weight is decoded once and applied to a group
// of tokens.  The format is a template argument, so each decoder is specialised.  Plain sm_60+ CUDA.
#include "models/qwen4exp/backend_ext_gemm.hpp"

#include <limits>
#include <string>

namespace basalt::models::qwen4exp::backend_ext::cuda {
namespace {

using backend::QuantFormat;
using backend::Result;

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kGroup = 8;  ///< tokens served by one weight decode

template <QuantFormat F>
__device__ __forceinline__ float weight_at(const uint8_t* row, int k) {
    if constexpr (F == QuantFormat::F32) {
        return reinterpret_cast<const float*>(row)[k];
    } else if constexpr (F == QuantFormat::BF16) {
        return __uint_as_float(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(row)[k]) << 16);
    } else if constexpr (F == QuantFormat::F16) {
        return __half2float(reinterpret_cast<const __half*>(row)[k]);
    } else {
        constexpr int elems = static_cast<int>(math::block_elems(F));
        constexpr int bytes = static_cast<int>(math::block_bytes(F));
        const unsigned uk = static_cast<unsigned>(k);
        return backend::lowbit::decode_elem(F, row + (uk / elems) * bytes, static_cast<int>(uk % elems));
    }
}

template <QuantFormat F, int J>
__global__ void gemm_kernel(const uint8_t* w, int64_t row_bytes, int cols, int64_t out_rows, const float* x,
                            float* out) {
    const int lane = threadIdx.x & 31;
    const int64_t o = static_cast<int64_t>(blockIdx.x) * kWarps + (threadIdx.x >> 5);
    if (o >= out_rows) return;
    const int64_t t0 = static_cast<int64_t>(blockIdx.y) * J;
    const uint8_t* row = w + o * row_bytes;
    const float* xt = x + t0 * cols;
    float acc[J];
#pragma unroll
    for (int j = 0; j < J; ++j) acc[j] = 0.0f;
    for (int k = lane; k < cols; k += 32) {
        const float v = weight_at<F>(row, k);
#pragma unroll
        for (int j = 0; j < J; ++j) acc[j] = fmaf(v, xt[static_cast<int64_t>(j) * cols + k], acc[j]);
    }
#pragma unroll
    for (int j = 0; j < J; ++j) {
        float a = acc[j];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
        if (lane == 0) out[(t0 + j) * out_rows + o] = a;
    }
}

template <QuantFormat F>
Result launch(cudaStream_t s, const detail::MatView& w, const float* x, float* out, int64_t rows, const char* what) {
    const int64_t bx = (w.rows + kWarps - 1) / kWarps;
    constexpr int64_t kMaxY = 65535;
    const int cols = static_cast<int>(w.cols);
    int64_t t = 0;
    while (rows - t >= kGroup) {
        int64_t groups = (rows - t) / kGroup;
        if (groups > kMaxY) groups = kMaxY;
        gemm_kernel<F, kGroup><<<dim3(static_cast<unsigned>(bx), static_cast<unsigned>(groups)), kThreads, 0, s>>>(
            w.data, w.row_bytes, cols, w.rows, x + t * w.cols, out + t * w.rows);
        t += groups * kGroup;
    }
    if (t < rows)
        gemm_kernel<F, 1><<<dim3(static_cast<unsigned>(bx), static_cast<unsigned>(rows - t)), kThreads, 0, s>>>(
            w.data, w.row_bytes, cols, w.rows, x + t * w.cols, out + t * w.rows);
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return {};
    return backend::error(std::string("qwen4exp extension: ") + what + ": " + cudaGetErrorString(e));
}

}  // namespace

Result gemm(cudaStream_t s, const detail::MatView& w, const float* x, float* out, int64_t rows, const char* what) {
    const auto bad = [&](const char* why) {
        return backend::error(std::string("qwen4exp extension: ") + what + ": " + why);
    };
    if (rows <= 0) return {};
    if (w.cols > std::numeric_limits<int>::max() || w.rows > std::numeric_limits<int>::max())
        return bad("matrix exceeds the kernel's index range");
    const int64_t align = w.fmt == QuantFormat::F32 ? 4 : (w.fmt == QuantFormat::BF16 || w.fmt == QuantFormat::F16) ? 2 : 1;
    if (reinterpret_cast<uintptr_t>(w.data) % align != 0 || w.row_bytes % align != 0)
        return bad("weight rows are not aligned to their element size");
    switch (w.fmt) {
#define Q4_GEMM_CASE(F) \
    case QuantFormat::F: return launch<QuantFormat::F>(s, w, x, out, rows, what);
        Q4_GEMM_CASE(F32)
        Q4_GEMM_CASE(F16)
        Q4_GEMM_CASE(BF16)
        Q4_GEMM_CASE(Q8_0)
        Q4_GEMM_CASE(Q4_K)
        Q4_GEMM_CASE(Q5_K)
        Q4_GEMM_CASE(Q6_K)
        Q4_GEMM_CASE(IQ2_XXS)
        Q4_GEMM_CASE(IQ2_XS)
        Q4_GEMM_CASE(IQ2_S)
        Q4_GEMM_CASE(IQ3_XXS)
        Q4_GEMM_CASE(IQ3_S)
        Q4_GEMM_CASE(IQ4_NL)
        Q4_GEMM_CASE(IQ4_XS)
        Q4_GEMM_CASE(Q2_0)
#undef Q4_GEMM_CASE
        default: return bad("unsupported weight format");
    }
}

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
