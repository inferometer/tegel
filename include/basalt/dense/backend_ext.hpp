// include/basalt/dense/backend_ext.hpp - model-specific extension ABI for the shared dense stack.
//
// The generic T0 stage table (AttentionOps/FfnOps/MixerOps/HeadOps/SampleOps) covers most of the dense stack's
// blocks.  A few operations the dense stack needs are not generic stages yet, or have model-specific conventions:
//
//   * GDN closing gate and alpha scale.  Upstream dense GDN computes `gate = softplus(a@x + dt) * ssm_a` and the
//     closing norm applies the model's GdnGate (SiLU for qwen35/qwen35moe, sigmoid for qwen4-style models).
//     T4's generic MixerOps applies `softplus * exp(a_log)` and a sigmoid closing gate, and its state layout is
//     `conv[3][C]` then `[S][h_v][S]` (upstream dense: `[S][h_v][S]` then `conv[C][3]`).  A model whose GDN needs
//     upstream semantics asks for this extension; when it is absent or its declared conventions do not cover the
//     model, the adapter refuses the migrated path (in auto mode the model falls back to its upstream kernels).
//     The generic T4 mixer is NEVER used as a silent convention fallback for qwen35 GDN, including under
//     INFERRUM_DENSE_BACKEND=force.
//   * Glue operations between stages: token-embedding row gather (BF16 table -> FP32 rows), weighted RMSNorm
//     (pre-norm before attention/mixer/ffn; upstream offsets already folded) and residual add `acc += src`.
//     T0 has no generic Elementwise/Norm/Embedding ops yet; the dense adapter calls each glue op when present and
//     otherwise keeps the shared upstream elementwise kernels behind its adapter (transitional).  Glue ops have no
//     shared state and keep this independent per-op fallback; GDN step/chunk are all-or-nothing at plan level.
//
// Looked up once at plan time through OpTable::extension with the model architecture string from Options::arch
// ("qwen35", "qwen35moe").  Pure POD: no CUDA headers, no model headers; implemented per backend architecture.
// Registration tables are process-lifetime, plan-time only (backend registry holds the entries; the ops table is
// model-owned static data, so unloading a model never invalidates a plan's Ops pointer or a later reload).
#pragma once

#include "basalt/backend/result.hpp"
#include "basalt/backend/stages/mixer.hpp"
#include "basalt/backend/types.hpp"

#include <cstdint>

namespace basalt::backend {
class Device;
}

namespace basalt::dense::backend_ext {

/// Exact ABI version requested with backend::extension_for<Ops>().  Version 2 adds Ops::gdn_conventions (v1 had no
/// convention declaration and cannot be matched safely); bump on any layout/signature change from now on.
inline constexpr uint32_t kVersion = 2;

/// MixerPlan.flags bits describing the dense model's GDN conventions (the generic T4 mixer ignores them; a
/// model-specific extension reads them and matches them against its declared gdn_conventions before dispatch).
inline constexpr uint32_t kMixerFlagGdnGateSilu = 1u << 8;     ///< closing norm gate is SiLU(z), not sigmoid(z)
inline constexpr uint32_t kMixerFlagGdnScaleDirect = 1u << 9;  ///< alpha scale is softplus(a@x+dt)*ssm_a directly
inline constexpr uint32_t kMixerFlagGdnConventionMask = kMixerFlagGdnGateSilu | kMixerFlagGdnScaleDirect;

/// Ops::gdn_conventions convention bits (what a gdn_step/gdn_chunk pair implements).  The adapter computes the
/// model's required bits from Geometry (closing gate from Geometry::gdn_gate, direct alpha scale for qwen35,
/// upstream state layout) and refuses unless all required bits are declared.
inline constexpr uint32_t kGdnConventionGateSigmoid = 1u << 0;
inline constexpr uint32_t kGdnConventionGateSilu = 1u << 1;
inline constexpr uint32_t kGdnConventionScaleExp = 1u << 2;
inline constexpr uint32_t kGdnConventionScaleDirect = 1u << 3;
inline constexpr uint32_t kGdnConventionStateConvFirst = 1u << 4; ///< T4 generic [3][C] conv then rec state
inline constexpr uint32_t kGdnConventionStateUpstream = 1u << 5;  ///< upstream rec [S][h_v][S] then conv [C][3]
/// All conventions the qwen35 extension implements (it selects gate/scale by the MixerPlan flags above and uses the
/// upstream state layout).
inline constexpr uint32_t kGdnConventionsQwen35All =
    kGdnConventionGateSigmoid | kGdnConventionGateSilu | kGdnConventionScaleExp | kGdnConventionScaleDirect |
    kGdnConventionStateUpstream;

/// Extra scalar inputs for the model-specific GDN ops (POD so the ABI can grow without changing T0 types).
struct GdnArgs {
    /// Upstream Geometry::eps: q/k L2-norm absolute floor (`rsqrt(sum_sq + eps)`) and closing RMSNorm eps
    /// (`rsqrt(mean_sq + eps)`).  The adapter takes it from Model::g.eps.
    float eps = 1e-6f;
};

/// Versioned dense-stack extension ops.  Glue ops may be null individually (documented per-op fallback); the GDN
/// step/chunk pair is all-or-nothing and is dispatched only as a plan-wide extension decision when gdn_conventions
/// covers the model's required conventions.
struct Ops {
    /// Model-specific GDN step (decode rows) and chunk (prompt rows).  Both must be non-null together; a partial
    /// pair is a plan-time refusal (never mixed generic/extension dispatch for one model's recurrent state).
    /// Semantics: upstream dense GDN
    ///   qkv/z/out projections via MixerPlan weights; input x is already pre-normed by the adapter's rms_norm;
    ///   a/b projections from MixerPlan.a/b + dt_bias/ssm_a produce gate and beta (gate = softplus(a@x + dt_bias) *
    ///   ssm_a when kMixerFlagGdnScaleDirect else * exp(a_log), beta = sigmoid(b@x));
    ///   conv1d + SiLU on MixerPlan.conv weights (its history is the trailing [C][3] region of state);
    ///   state layout [S][h_v][S] FP32 then conv history [C][3] (upstream dense), advanced in place for the rows;
    ///   q/k L2 norm with GdnArgs::eps, decay = exp(gate), state = decay*state + k*beta*(v - decay*(state·k)),
    ///   output = (state·q) * rsqrt(S);
    ///   closing norm rms_norm(output, S, eps) * norm_w * gate_act(z), gate_act = SiLU when kMixerFlagGdnGateSilu
    ///   else sigmoid;
    ///   MixerArgs.out [rows][n_embd] FP32 final output projection (the caller adds the residual).
    /// MixerArgs.scratch supplies [rows][C] qkv, [rows][VD] z, [rows][h_v] gate, [rows][h_v] beta, [rows][VD] o_work
    /// in the T4 MixerArgs scratch layout (256-byte aligned section starts; the adapter allocates both window and chunk
    /// scratch regions in this exact order).
    backend::Result (*gdn_step)(backend::Device& device, const backend::MixerPlan& plan,
                                const backend::MixerArgs& args, const GdnArgs& gdn) = nullptr;
    backend::Result (*gdn_chunk)(backend::Device& device, const backend::MixerPlan& plan,
                                 const backend::MixerArgs& args, const GdnArgs& gdn) = nullptr;
    /// Token embedding gather: tokens_dev [rows] device int32 ids -> out [rows][cols] FP32 rows from a BF16
    /// [n_vocab][cols] device table (the table may be device-mapped host memory).  row_bytes = cols * 2.
    backend::Result (*embed_rows)(backend::Device& device, const int32_t* tokens_dev, const void* bf16_table, int rows,
                                  int cols, float* out, backend::Stream stream) = nullptr;
    /// Weighted RMSNorm: out[r][c] = x[r][c] * rsqrt(mean_c x[r]^2 + eps) * w[c] (w direct, no +1 offset).
    backend::Result (*rms_norm)(backend::Device& device, const float* x, const float* w, float* out, int rows, int cols,
                                float eps, backend::Stream stream) = nullptr;
    /// Residual add: acc[i] += src[i] for count elements.
    backend::Result (*add_rows)(backend::Device& device, const float* src, float* acc, int64_t count,
                                backend::Stream stream) = nullptr;
    /// Bitmask of kGdnConvention* bits implemented by gdn_step/gdn_chunk.  Default 0 (no conventions claimed) so an
    /// extension cannot silently rely on the generic T4 GDN semantics; the qwen35 table declares
    /// kGdnConventionsQwen35All.
    uint32_t gdn_conventions = 0;
    /// Cross-card layer-split hand-off glue (optional; required only when a dense model runs a layer split on the
    /// backend path).  load_mapped copies `count` floats from device-mapped host memory to device memory (volatile
    /// reads so a captured graph sees the peer card's latest write); store_mapped copies device floats to
    /// device-mapped host memory; wait_flag spins until *flag >= value then fences system-wide; signal_flag fences
    /// system-wide, writes *flag = value and fences again.  All launches are capture-safe.
    backend::Result (*load_mapped)(backend::Device& device, float* dst, const float* src_mapped, int64_t count,
                                   backend::Stream stream) = nullptr;
    backend::Result (*store_mapped)(backend::Device& device, float* dst_mapped, const float* src, int64_t count,
                                    backend::Stream stream) = nullptr;
    backend::Result (*wait_flag)(backend::Device& device, const uint32_t* flag, uint32_t value,
                                 backend::Stream stream) = nullptr;
    backend::Result (*signal_flag)(backend::Device& device, uint32_t* flag, uint32_t value,
                                   backend::Stream stream) = nullptr;
};

}  // namespace basalt::dense::backend_ext
