// src/models/qwen4exp/backend_ext_qsa.cuh - what the QSA kernel files share: the launchers' checks and a block sum.
// Included by backend_ext_qsa.cu (attention), backend_ext_qsa_select.cu (the choice of cells) and
// backend_ext_qsa_index.cu (its pooled keys) only; it holds no kernel.
#pragma once

#include "basalt/models/qwen4exp/backend_ext.hpp"

#include "models/qwen4exp/backend_ext_internal.hpp"
#include "models/qwen4exp/backend_ext_math.cuh"
#include "models/qwen4exp/backend_ext_prompt.hpp"
#include "models/qwen4exp/backend_ext_prompt_qsa.hpp"
#include "oldgpu/load_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>

namespace basalt::models::qwen4exp::backend_ext {
namespace {

using backend::Result;
using math::abs_f32;
using math::clamp_half_finite;
using math::f32_to_fp16;
using math::finite_f32;
using math::fp16_bits_to_f32;
using math::max_f32;
using math::order_key;
using math::max_magnitude;
using math::q8_group_code;
using math::q8_group_quant;
using math::rope_neox_pair;
using math::rsqrt_f32;

inline Result err(const std::string& msg) { return backend::error("qwen4exp extension: " + msg); }
inline Result refused(const std::string& msg) { return backend::refused("qwen4exp extension: " + msg); }

inline Result launch_check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return {};
    return err(std::string(what) + ": " + cudaGetErrorString(e));
}

inline bool valid_eps_nonneg(float eps) { return finite_f32(eps) && eps >= 0.0f; }
inline bool valid_eps_positive(float eps) { return finite_f32(eps) && eps > 0.0f; }

inline bool grid_blocks(int64_t total, unsigned& blocks, Result& failure, const char* what) {
    if (total < 0) {
        failure = err(std::string(what) + ": negative launch work size");
        return false;
    }
    const int64_t n = (total + 255) / 256;
    if (n > std::numeric_limits<int32_t>::max()) {
        failure = err(std::string(what) + ": launch would exceed CUDA grid dimension");
        return false;
    }
    blocks = static_cast<unsigned>(n);
    return true;
}

__device__ __forceinline__ float block_sum_256_qsa(float v, float* red) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) total += red[w];
        red[0] = total;
    }
    __syncthreads();
    const float total = red[0];
    __syncthreads();
    return total;
}

}  // namespace

namespace cuda {

/// Load the kernels of backend_ext_qsa_select.cu and of backend_ext_qsa_index.cu; load_qsa_kernels calls them.
void load_qsa_select_kernels();
void load_qsa_index_kernels();

}  // namespace cuda

}  // namespace basalt::models::qwen4exp::backend_ext
