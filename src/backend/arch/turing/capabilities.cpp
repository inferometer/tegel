// src/backend/arch/turing/capabilities.cpp - runtime *_supported gating for Turing (sm_75) and stubs for
// Blackwell/Ada-only fast paths.
//
// The donor forks gate their fast paths behind *_supported() queries that return false on cards without the
// required instruction set, letting the engine fall back to generic decode/unfused kernels:
//   * 2TimesMeta/basalt-sm86-port (MIT) patch sections 4-5: stubs fp4_dense/moe_fp4/moe_mxfp8/fp8_gemm/hc_fp8_mix/
//     peer_t_m* and makes dense_tc_supported/hc_fused_supported/qsa_block_scores_bf16_ready return false on sm86.
//   * dunkman/Basalt-Ampere commit ccb4bc08f (MIT) carried the same guards on its sm86 branch.
//   * jackhax/basalt PR #2991 (`include/basalt/kernels/turing_mma.cuh`, MIT) gates sm_75 IMMA/HMMA lowering and
//     replaces sm_80-only `__reduce_*_sync` with shfl butterflies.
//   * Wixely/Basalt-Turing (Sandstone): turing_warp.cuh / half_mma.cuh show the same Turing lowering selection.
// These helpers are explicit runtime predicates over DeviceCaps (no compile-time single-CC constant, WS2 §4.2) so a
// mixed sm86/sm75 process gets consistent per-card answers. The Turing backend has no sm120a/TMA/FP8/FP4 kernels;
// everything those flags gate runs through the generic stage kernels in this directory.
//
// Turing (sm_75) hardware facts reflected below:
//   * HMMA m16n8k8 (FP16), IMMA m8n8k16 (INT8), `__dp4a` are present -> HMMA/IMMA/dp4a Turing paths enabled.
//   * `__reduce_*_sync` is sm_80+ -> warp_reduce_intrinsics_supported() is false; kernels use `__shfl_*_sync`.
//   * `cp.async` is sm_80+, TMA/clusters are sm_90+, BF16 tensor cores are sm_80+, FP8 tensor cores are sm_89+,
//     FP4/block-scaled tensor cores are sm_100/120a -> all false.
#include "turing.hpp"

namespace basalt::backend::arch::turing {

namespace {
bool is_turing(const DeviceCaps& caps) {
    return caps.kind == BackendKind::Cuda && caps.cc_major == 7 && caps.cc_minor == 5;
}
}  // namespace

/// sm120a-only block-scaled FP4 dense GEMM (tcgen05/TMEM) is not available on sm_75; NVFP4/MXFP4 weights run
/// through the generic software E2M1/UE4M3 decoder kernels instead.
bool fp4_dense_supported(const DeviceCaps&) { return false; }

/// sm120a-only grouped FP4 MoE tile; routed experts use the generic MoE kernel.
bool moe_fp4_supported(const DeviceCaps&) { return false; }

/// sm120a-only MXFP8 prompt GEMM; MXFP8 weights use the generic E4M3/E8M0 decoder path.
bool mxfp8_prompt_supported(const DeviceCaps&) { return false; }

/// Ada sm89 FP8 hyper-connection mix (hardware FP8 TCs); sm_75 decodes FP8 in software via the generic FFN path.
bool hc_fp8_mix_supported(const DeviceCaps&) { return false; }

/// Blackwell whole-tile dense projection kernel (`dense_tc`) needs sm90+ bulk copies/TMEM; Turing runs the generic
/// quant GEMM plus the plain Turing IMMA/HMMA/dp4a paths in gemm_kernels.cu.
bool dense_tc_supported(const DeviceCaps&) { return false; }

/// Fused hyper-connection read (`hc_fused`, 101 KiB opt-in smem / sm120 layout) cannot fit the 64 KiB sm_75 limit;
/// keep it off and let the unfused hyper-connection path run.
bool hc_fused_supported(const DeviceCaps&) { return false; }

/// Blackwell TF32-MMA QSA block scores; sm_75 uses the generic attention/QSA fallback.
bool qsa_block_scores_bf16_ready(const DeviceCaps&) { return false; }

/// Thread-block clusters (gdn_window clustered recurrence, distributed shared memory) require sm_90+.
bool cluster_kernels_supported(const DeviceCaps&) { return false; }

/// Warp-level __reduce_*_sync intrinsics exist on sm_80+; Turing kernels use __shfl_*_sync instead.
bool warp_reduce_intrinsics_supported(const DeviceCaps&) { return false; }

/// Our Turing Q8_0/I8 paths: m8n8k16 IMMA GEMM lowering (rows >= 8) and dp4a GEMV (rows < 8).
bool q8_i8_mma_supported(const DeviceCaps& caps) { return is_turing(caps); }

/// Our Turing F16 HMMA path (m16n8k16-shaped interface lowered to two m16n8k8) for rows >= 8.
bool hmma_f16_supported(const DeviceCaps& caps) { return is_turing(caps); }

/// `__dp4a` is available on sm_61+ / sm_75; this backend's dp4a GEMV handles Q8_0/I8 small-row GEMMs.
bool dp4a_supported(const DeviceCaps& caps) { return is_turing(caps); }

/// cp.async is an sm_80+ instruction; Turing kernels stage shared memory synchronously.
bool cp_async_supported(const DeviceCaps&) { return false; }

/// BF16 tensor cores / FP8 tensor cores / FP4 tensor cores do not exist on sm_75.
bool bf16_tensor_supported(const DeviceCaps&) { return false; }
bool fp8_tensor_supported(const DeviceCaps&) { return false; }
bool fp4_tensor_supported(const DeviceCaps&) { return false; }

}  // namespace basalt::backend::arch::turing
