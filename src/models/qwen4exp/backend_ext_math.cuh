// src/models/qwen4exp/backend_ext_math.cuh - the scalar math that the Qwen4 extension's host reference and its kernels
// share with the other old-GPU kernels.
#pragma once

#include "oldgpu/row_math.cuh"

namespace basalt::models::qwen4exp::backend_ext {
namespace math = basalt::oldgpu::math;
}  // namespace basalt::models::qwen4exp::backend_ext
