// src/backend/arch/ampere/capabilities.cpp - runtime *_supported gating for Ampere sm_80/sm_86 and stubs for
// arch-specific Blackwell/Ada-only targets.
//
// The reference donors gate their fast paths behind *_supported() queries that return false on cards without the
// required instruction set, letting the engine fall back to generic decode/unfused kernels:
//   * 2TimesMeta/basalt-sm86-port (MIT) patch sections 4-5: stubs fp4_dense/moe_fp4/moe_mxfp8/fp8_gemm/hc_fp8_mix/
//     peer_t_m* and makes dense_tc_supported/hc_fused_supported/qsa_block_scores_bf16_ready return false on sm86.
//   * dunkman/Basalt-Ampere commit ccb4bc08f (MIT) carried the same Ampere guards on its sm86 branch.
// These helpers are explicit runtime predicates over DeviceCaps (no compile-time single-CC constant, WS2 §4.2) so a
// mixed sm86/sm75 process gets consistent per-card answers. The Ampere backend has no sm120a/TMA/FP8-MLA kernels;
// everything those flags gate runs through the generic stage kernels in this directory.
#include "ampere.hpp"

namespace basalt::backend::arch::ampere {

namespace {
bool is_ampere(const DeviceCaps& caps) {
    return caps.kind == BackendKind::Cuda && caps.cc_major == 8 && (caps.cc_minor == 0 || caps.cc_minor == 6);
}
}  // namespace

/// sm120a-only block-scaled FP4 dense GEMM (tcgen05/TMEM) is not available on sm80/sm86; NVFP4/MXFP4 weights run
/// through the generic software E2M1/UE4M3 decoder kernels instead.
bool fp4_dense_supported(const DeviceCaps&) { return false; }

/// sm120a-only grouped FP4 MoE tile; routed experts use the generic MoE kernel.
bool moe_fp4_supported(const DeviceCaps&) { return false; }

/// sm120a-only MXFP8 prompt GEMM; MXFP8 weights use the generic E4M3/E8M0 decoder path.
bool mxfp8_prompt_supported(const DeviceCaps&) { return false; }

/// Ada sm89 FP8 hyper-connection mix (hardware FP8 TCs); sm80/sm86 decode FP8 in software via the generic FFN path.
bool hc_fp8_mix_supported(const DeviceCaps&) { return false; }

/// Blackwell whole-tile dense projection kernel (`dense_tc`) needs sm90+ bulk copies/TMEM; Ampere runs the generic
/// quant GEMM (plus the plain sm86 Q8_0/I8 mma.m16n8k32 prompt path).
bool dense_tc_supported(const DeviceCaps&) { return false; }

/// Fused hyper-connection read (`hc_fused`, 101 KiB opt-in smem / sm120 layout) cannot fit the 99 KiB sm86 limit;
/// keep it off and let the unfused hyper-connection path run.
bool hc_fused_supported(const DeviceCaps&) { return false; }

/// Blackwell TF32-MMA QSA block scores; sm80/sm86 use the generic attention/QSA fallback.
bool qsa_block_scores_bf16_ready(const DeviceCaps&) { return false; }

/// Thread-block clusters (gdn_window clustered recurrence, distributed shared memory) require sm_90+.
bool cluster_kernels_supported(const DeviceCaps&) { return false; }

/// Warp-level __reduce_*_sync intrinsics exist on sm_80+ (used by Ampere kernels); false on older/future cards.
bool warp_reduce_intrinsics_supported(const DeviceCaps& caps) { return is_ampere(caps); }

/// Our plain sm86 tensor-core int8 path (`mma.sync.aligned.m16n8k32`) is available on every sm80/sm86 device.
bool q8_i8_mma_supported(const DeviceCaps& caps) { return is_ampere(caps); }

}  // namespace basalt::backend::arch::ampere
