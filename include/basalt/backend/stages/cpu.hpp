// include/basalt/backend/stages/cpu.hpp - shared CPU expert path exposed through the backend op table.
//
// The host AVX2/AVX-512 expert kernels are shared across architectures (one implementation in the build's CPU kernel
// library); a backend exposes them through OpTable::cpu so MoE stage ops and model sessions reach the same path via
// the per-device Device. CpuBridge (src/backend/common/cpu_bridge.hpp) validates and dispatches these pointers.
#pragma once

#include "basalt/backend/op_info.hpp"
#include "basalt/backend/result.hpp"
#include "basalt/backend/types.hpp"

#include <cstdint>
#include <functional>

namespace basalt::backend {

class Device;

/// One layer's expert plan for the CPU path. Weights are host-accessible pack blobs (mmap/RAM tier), not device memory.
///
/// Layout modes mirror ExpertLayerView:
///   * gated = true (default, legacy): `gate_up_weights` fused [2*n_ff][n_embd] per expert (gate rows then up rows), or
///     split `gate_weights` + `up_weights` ([n_ff][n_embd] each), plus `down_weights` [n_embd][n_ff].
///   * gated = false (ungated, ReLU2 etc): `up_weights` + `down_weights` only; h = activation_single(up).
/// `flags` bits 0..2 carry ActivationKind (static_cast<uint32_t>(activ)); values > Identity are refused.
struct CpuExpertPlan {
    int n_embd = 0;
    int n_ff = 0;
    int n_expert = 0;
    QuantFormat gate_up_fmt = QuantFormat::Unknown;   ///< of the up rows, and of the gate rows unless gate_fmt is set
    QuantFormat gate_fmt = QuantFormat::Unknown;
    QuantFormat down_fmt = QuantFormat::Unknown;
    const void* gate_up_weights = nullptr;
    const void* down_weights = nullptr;
    const void* gate_weights = nullptr; ///< split gate blob [n_ff][n_embd] per expert (gated only)
    const void* up_weights = nullptr;   ///< up blob [n_ff][n_embd] per expert (required ungated; split gated)
    int64_t gate_up_expert_stride = 0;
    int64_t gate_expert_stride = 0;
    int64_t up_expert_stride = 0;
    int64_t down_expert_stride = 0;
    /// Experts that do not lie one stride apart: optional [n_expert], where each one's gate (gated only), up and down
    /// matrices start, one after another. The weights and strides above are not read then.
    const uint8_t* const* blobs = nullptr;
    bool gated = true;
    /// Every expert's down matrix lies by column (expert_math::ByColumn): hidden values of zero then cost nothing.
    /// MXFP4 or Q4_0 only, n_embd and n_ff multiples of 32.
    bool down_by_column = false;
    /// Gated only: right behind every expert's down matrix lie four FP32 {s_gate, s_up, s_down, 0}, as in an NVFP4 pack.
    /// The gate and up values take their scales before the activation, the hidden values take s_down after it.
    bool scale_tail = false;
    uint32_t flags = 0;
    float relu2_cap = 0.0f;   ///< ungated ReLU2: max(cap tanh(x / cap), 0)^2 (0: no cap)
    float gate_softcap = 0.0f, up_softcap = 0.0f;   ///< gated SwiGLU: a cap tanh(x / cap) of the gate's factor and of up (0: none)
    /// Gated, for the old cards' tier, whose card kernels take the same functions of expert_math.hpp: silu(min(gate, gate_max)) *
    /// clamp(up, -up_limit, up_limit) with both limits above 0, or gelu_tanh(gate) * up. Either stands in for `flags`' activation.
    float gate_max = 0.0f, up_limit = 0.0f;
    bool gelu_tanh = false;
    bool int16_inputs = false;   ///< both products read their inputs in 16 bits (backend/common/cpu_int16_rows.hpp), by rows and without a tail of scales
    QuantFormat gate() const { return gate_fmt == QuantFormat::Unknown ? gate_up_fmt : gate_fmt; }
};

struct CpuExpertArgs {
    const CpuExpertPlan* plan = nullptr;
    const float* x = nullptr;         ///< host or device [rows][n_embd] (host path reads host/page-locked rows)
    float* out = nullptr;             ///< [rows][n_embd] (device or host per backend contract)
    float* slot_out = nullptr;        ///< optional host [rows][top_k][n_embd]: each computed slot's own unweighted
                                      ///< output goes here and `out` stays untouched; skipped slots are not written
    int rows = 0;
    const int32_t* ids = nullptr;     ///< [rows][top_k] selected expert ids (host or device per backend contract);
                                      ///< a negative id is skipped
    const float* weights = nullptr;   ///< [rows][top_k] routing weights
    int top_k = 0;
    int n_threads = 0;                ///< 0: backend default worker count
    int expert_start = 0;             ///< optional expert range subset computed by this call
    int expert_count = 0;
    const std::function<void()>* beside = nullptr;   ///< what the caller does while the workers compute; runs once unless the arguments are refused
    Stream stream;
};

struct CpuExpertOps {
    OpInfo info;
    Result (*decode)(Device& device, const CpuExpertArgs& args) = nullptr;
    Result (*prompt)(Device& device, const CpuExpertArgs& args) = nullptr;
};

}  // namespace basalt::backend
