// include/basalt/models/qwen35/backend_ext.hpp - model-owned qwen35 dense extension (T5 follow-up).
//
// The shared dense stack (`basalt/dense/**`) looks up `dense::backend_ext::Ops` v2 under the architecture string from
// `dense::Options::arch` ("qwen35" / "qwen35moe").  This header declares the qwen35 table registration and the host
// scalar reference used by parity tests.  Implementation:
//   * src/models/qwen35/backend_ext.cpp        - registration via the per-arch ext_* registries + host reference
//   * src/models/qwen35/backend_ext_kernels.cu  - portable CUDA kernels (plain f32/fp16/bf16/q8 decode, no arch intrinsics)
#pragma once

#include "basalt/backend/result.hpp"
#include "basalt/dense/backend_ext.hpp"

#include <cstdint>

namespace basalt::models::qwen35::backend_ext {

/// Registers the qwen35 dense extension table (dense::backend_ext::Ops version 2; declares qwen35 GDN conventions)
/// with every old-GPU backend registry
/// compiled into this build (legacy: ampere/turing/pascal/volta; modern: ampere/turing).  Idempotent; call from the
/// qwen35 loader / model init before plan construction.  In the upstream profile (no old-GPU registries) returns
/// NotImplemented without side effects.  The same table is registered for "qwen35" and "qwen35moe" (the routed-expert
/// model shares the dense attention/GDN/FFN blocks; MoE layers still refuse in the dense plan builder).
basalt::backend::Result register_extensions();

/// The model-owned extension table pointer registered above (also usable for tests/inspection without a Device).
const basalt::dense::backend_ext::Ops* extension_ops();

/// Host scalar reference inputs for one GDN layer pass (all weights F32 row-major, upstream layout).  x is already
/// pre-normed (the adapter applies rms_norm before the mixer stage); state is [S][h_v][S] FP32 then conv history
/// [C][3], updated in place; out is [rows][n_embd] final projection output (residual added by the caller).
struct HostGdnInputs {
    int rows = 0;
    int n_embd = 0;
    int h_k = 0;
    int h_v = 0;
    int S = 0;
    float eps = 1e-6f;
    bool silu_gate = true;      ///< closing norm gate: SiLU(z) vs sigmoid(z)
    bool direct_scale = true;   ///< gate = softplus(a@x+dt) * ssm_a vs * exp(ssm_a)
    const float* x = nullptr;       ///< [rows][n_embd]
    const float* qkv_w = nullptr;   ///< [C][n_embd], C = (2*h_k + h_v) * S
    const float* z_w = nullptr;     ///< [h_v*S][n_embd]
    const float* a_w = nullptr;     ///< [h_v][n_embd]
    const float* b_w = nullptr;     ///< [h_v][n_embd]
    const float* out_w = nullptr;   ///< [n_embd][h_v*S]
    const float* conv_w = nullptr;  ///< [C][4] (row channel, tap 0..3)
    const float* dt = nullptr;      ///< [h_v]
    const float* ssm_a = nullptr;   ///< [h_v]
    const float* gamma = nullptr;   ///< [S]
    float* state = nullptr;         ///< [S*h_v*S + C*3] upstream layout, in/out
    float* out = nullptr;           ///< [rows][n_embd]
};

/// Runs the same sequential GDN math as the CUDA extension on host buffers (no CUDA).  Used by host parity tests
/// against an independent upstream-formula reference; also documents the exact convention the extension implements.
basalt::backend::Result host_gdn_forward(const HostGdnInputs& in);

}  // namespace basalt::models::qwen35::backend_ext
