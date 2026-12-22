// src/models/qwen4exp/backend_ext_internal.hpp - private declarations shared by backend_ext.cpp and the portable
// CUDA extension kernels.  Not installed / not public.
#pragma once

#include "basalt/models/qwen4exp/backend_ext.hpp"

namespace basalt::models::qwen4exp::backend_ext::cuda {

/// The Phase 1 portable CUDA op table (linear/rms_norm/add_rows/rope/hc_read/hc_write/gdn_step/gdn_chunk/
/// ple_block/shared_expert_gated; QSA ops null).  Defined in backend_ext_kernels.cu, compiled only for old-GPU
/// profiles (INFERRUM_KEEP_PROFILE_ARCHS TRUE).
const Ops& phase1_ops();

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
