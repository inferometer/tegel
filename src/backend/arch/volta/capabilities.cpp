// src/backend/arch/volta/capabilities.cpp - runtime capability predicates for Volta (sm_70/sm_72) and stubs for
// Ada/Blackwell-only fast paths.
//
// The reference donor for old-card gating is 2TimesMeta/basalt-sm86-port (MIT) patch sections 4-5 (stub the
// sm120a-only FP4/FP8/MXFP8 targets and make the Blackwell/Ada-only *_supported helpers return false so generic
// fallbacks run), carried into the Inferrum Ampere backend's capabilities.cpp (T4, fork-owned) and the Pascal
// backend's capabilities.cpp (T7). Volta hardware facts:
//   * FP16 tensor cores (HMMA/WMMA m8n8k4/m16n16k16) exist on sm_70/sm_72; this generic-first backend does not emit
//     any tensor-core kernels yet (`tensor_core_f16_supported` hardware fact true, `tensor_core_f16_kernels_used`
//     false). INT8 tensor cores (IMMA m8n8k16) do NOT exist on Volta; they are Turing sm_75+ (T0
//     CudaArchTraits<Sm70>::kTensorI8=false). INT8 dot is `__dp4a` only.
//   * `__dp4a` exists on sm_70/sm_72 (sm_61+).
//   * `__nanosleep` exists on sm_70+ (but the kernels have no spin loops).
//   * No cp.async / ldmatrix / TMA / clusters / PDL / `__reduce_*_sync` (sm_80+).
//   * No BF16/FP8/FP4 conversion or arithmetic hardware.
// All predicates take DeviceCaps (runtime capability queries, no compile-time single-CC constant) so a mixed-arch
// process gets per-card answers. "supported" here means "kernels in this backend implement it"; the hardware fact
// helpers (dp4a_supported, tensor_core_*_supported, ...) are separate.
#include "volta.hpp"

namespace basalt::backend::arch::volta {

namespace {
bool is_volta(const DeviceCaps& caps) {
    return caps.kind == BackendKind::Cuda && caps.cc_major == 7 && (caps.cc_minor == 0 || caps.cc_minor == 2);
}
}  // namespace

/// sm120a-only block-scaled FP4 dense GEMM (tcgen05/TMEM) is unavailable on Volta; NVFP4/MXFP4 weights are
/// software-decoded (or repacked to Q8_0 through the shared T3 codec) by the generic stage kernels.
bool fp4_dense_supported(const DeviceCaps&) { return false; }

/// sm120a-only grouped FP4 MoE tile; routed experts use the generic MoE kernel.
bool moe_fp4_supported(const DeviceCaps&) { return false; }

/// sm120a-only MXFP8 prompt GEMM; MXFP8 weights use the generic software E4M3 decoder.
bool mxfp8_prompt_supported(const DeviceCaps&) { return false; }

/// Ada sm89 FP8 hyper-connection mix; Volta decodes FP8 in software via the generic FFN path.
bool hc_fp8_mix_supported(const DeviceCaps&) { return false; }

/// Blackwell whole-tile dense projection kernel (`dense_tc` needs sm90+ bulk copies/TMEM); Volta runs the generic
/// quant GEMM / dp4a warp fallback.
bool dense_tc_supported(const DeviceCaps&) { return false; }

/// Fused hyper-connection read (`hc_fused` needs >48 KiB opt-in shared memory / sm120 layout); kept off on the
/// generic fallback (unfused path) for both sm_70 and sm_72.
bool hc_fused_supported(const DeviceCaps&) { return false; }

/// Blackwell TF32-MMA QSA block scores; Volta uses the generic attention/QSA fallback.
bool qsa_block_scores_bf16_ready(const DeviceCaps&) { return false; }

/// Thread-block clusters (distributed shared memory / `barrier.cluster`) require sm_90+.
bool cluster_kernels_supported(const DeviceCaps&) { return false; }

/// Warp-level `__reduce_*_sync` intrinsics exist on sm_80+; Volta uses shfl-based reductions in the kernels.
bool warp_reduce_intrinsics_supported(const DeviceCaps&) { return false; }

/// Tensor-core int8 `mma.sync` (IMMA) arrived on Turing sm_75; Volta has no int8 tensor cores, only `__dp4a`.
bool q8_i8_mma_supported(const DeviceCaps&) { return false; }

/// sm_70/sm_72 have the 4x int8 dot instruction (`__dp4a`, sm_61+). Predicate is Volta-only for runtime gating.
bool dp4a_supported(const DeviceCaps& caps) { return is_volta(caps); }

/// `__nanosleep` exists on sm_70+ (V100/Xavier). The generic kernels have no spin loops; they simply never emit it.
bool nanosleep_supported(const DeviceCaps& caps) { return is_volta(caps); }

/// `cp.async` is sm_80+; Volta kernels use plain global loads.
bool cp_async_supported(const DeviceCaps&) { return false; }

/// Hardware facts: Volta has FP16 tensor cores (HMMA/WMMA) but no INT8 tensor cores.
bool tensor_core_f16_supported(const DeviceCaps& caps) { return is_volta(caps); }
bool tensor_core_i8_supported(const DeviceCaps&) { return false; }
/// This generic-first backend deliberately emits no tensor-core kernels (scalar/warp/dp4a fallbacks only).
bool tensor_core_f16_kernels_used(const DeviceCaps&) { return false; }

/// Per-block shared-memory ceiling this backend designs for: the 48 KiB default (clamped to the runtime
/// `max_smem_per_block` when present). Volta's 96 KiB opt-in limit is unused; no `cudaFuncSetAttribute` calls.
int shared_memory_limit_bytes(const DeviceCaps& caps) {
    constexpr int kDefault = 48 * 1024;
    const int limit = caps.max_smem_per_block > 0 ? caps.max_smem_per_block : kDefault;
    return limit < kDefault ? limit : kDefault;
}

}  // namespace basalt::backend::arch::volta
