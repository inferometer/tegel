// src/backend/arch/pascal/capabilities.cpp - runtime capability predicates for Pascal (sm_60/sm_61) and stubs for
// Ada/Blackwell-only fast paths.
//
// The reference donor for old-card gating is 2TimesMeta/basalt-sm86-port (MIT) patch sections 4-5 (stub the
// sm120a-only FP4/FP8/MXFP8 targets and make the Blackwell/Ada-only *_supported helpers return false so generic
// fallbacks run), carried into the Inferrum Ampere backend's capabilities.cpp (T4, fork-owned). Pascal has even less
// hardware than Ampere:
//   * no tensor cores at all (no Q8/I8 mma.sync; no FP16/HMMA; no TF32),
//   * no `__dp4a` on sm_60; sm_61 has dp4a only,
//   * no cp.async / ldmatrix / TMA / clusters / PDL / `__nanosleep` / `__reduce_*_sync`,
//   * no BF16/FP8/FP4 conversion or arithmetic hardware.
// All predicates take DeviceCaps (runtime capability queries, no compile-time single-CC constant) so a mixed-arch
// process gets per-card answers. "supported" here means "kernels in this backend implement it"; the hardware fact
// helpers (dp4a_supported, tensor_core_*_supported, ...) are separate.
#include "pascal.hpp"

namespace basalt::backend::arch::pascal {

namespace {
bool is_pascal(const DeviceCaps& caps) {
    return caps.kind == BackendKind::Cuda && caps.cc_major == 6 && (caps.cc_minor == 0 || caps.cc_minor == 1);
}
}  // namespace

/// sm120a-only block-scaled FP4 dense GEMM (tcgen05/TMEM) is unavailable on Pascal; NVFP4/MXFP4 weights are
/// software-decoded (or repacked to Q8_0 through the shared T3 codec) by the generic stage kernels.
bool fp4_dense_supported(const DeviceCaps&) { return false; }

/// sm120a-only grouped FP4 MoE tile; routed experts use the generic MoE kernel.
bool moe_fp4_supported(const DeviceCaps&) { return false; }

/// sm120a-only MXFP8 prompt GEMM; MXFP8 weights use the shared-codec repack or generic software E4M3 decoder.
bool mxfp8_prompt_supported(const DeviceCaps&) { return false; }

/// Ada sm89 FP8 hyper-connection mix; Pascal decodes FP8 in software via the generic FFN path.
bool hc_fp8_mix_supported(const DeviceCaps&) { return false; }

/// Blackwell whole-tile dense projection kernel (`dense_tc` needs sm90+ bulk copies/TMEM); Pascal runs the generic
/// quant GEMM / dp4a warp fallback.
bool dense_tc_supported(const DeviceCaps&) { return false; }

/// Fused hyper-connection read (`hc_fused` needs >48 KiB opt-in shared memory / sm120 layout); Pascal's per-block
/// shared-memory ceiling is 48 KiB default, so keep it off and use the unfused path.
bool hc_fused_supported(const DeviceCaps&) { return false; }

/// Blackwell TF32-MMA QSA block scores; Pascal uses the generic attention/QSA fallback.
bool qsa_block_scores_bf16_ready(const DeviceCaps&) { return false; }

/// Thread-block clusters (distributed shared memory / `barrier.cluster`) require sm_90+.
bool cluster_kernels_supported(const DeviceCaps&) { return false; }

/// Warp-level `__reduce_*_sync` intrinsics exist on sm_80+; Pascal uses shfl-based reductions in the kernels.
bool warp_reduce_intrinsics_supported(const DeviceCaps&) { return false; }

/// Tensor-core int8 `mma.sync` (`m16n8k32`/`m8n8k16`) does not exist on Pascal; sm_61 uses `__dp4a` instead.
bool q8_i8_mma_supported(const DeviceCaps&) { return false; }

/// sm_61 (cc 6.1) has the 4x int8 dot instruction (`__dp4a`); sm_60 (cc 6.0, e.g. P100) does not.
bool dp4a_supported(const DeviceCaps& caps) { return is_pascal(caps) && caps.cc_minor == 1; }

/// `__nanosleep` is sm_70+; Pascal kernels never emit it (no spin loops need it).
bool nanosleep_supported(const DeviceCaps&) { return false; }

/// `cp.async` is sm_80+; Pascal kernels use plain global loads.
bool cp_async_supported(const DeviceCaps&) { return false; }

/// Hardware fact: Pascal has no tensor cores (and this backend uses no HMMA paths).
bool tensor_core_f16_supported(const DeviceCaps&) { return false; }
bool tensor_core_i8_supported(const DeviceCaps&) { return false; }
/// This backend deliberately emits no tensor-core kernels (generic scalar/warp/dp4a fallbacks only).
bool tensor_core_f16_kernels_used(const DeviceCaps&) { return false; }

/// Per-block shared-memory ceiling this backend designs for: the 48 KiB Pascal default (clamped to the runtime
/// `max_smem_per_block` when present). No kernel needs `cudaFuncSetAttribute` opt-in shared memory.
int shared_memory_limit_bytes(const DeviceCaps& caps) {
    constexpr int kDefault = 48 * 1024;
    const int limit = caps.max_smem_per_block > 0 ? caps.max_smem_per_block : kDefault;
    return limit < kDefault ? limit : kDefault;
}

}  // namespace basalt::backend::arch::pascal
