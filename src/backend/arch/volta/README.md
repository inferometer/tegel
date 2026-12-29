# Volta backend (`cuda-volta`, sm_70 / sm_72)

Fork-owned Tegel backend for NVIDIA Volta GPUs (**sm_70 V100**, **sm_72 Xavier**), provided as family compile
coverage + generic correctness fallbacks. On 29 December 2026 the 13 kernel test programs of the legacy build passed on a Tesla V100 (sm_70, commit 103acc477),
and Qwen4-35B-A3B gave the logits of a GTX 1080 there; sm_72 is verified by source compile, host tests and `cuobjdump`
coverage only. Ampere/Turing/Pascal have
their own backend families; Ada sm_89 and Blackwell sm_120/121 are unsupported targets (D1/D3) and refused by
`supports_device` (sm_71 is also refused).

- Library: `basalt_backend_volta` (CMake `cmake/backend_targets.cmake`; `CUDA_ARCHITECTURES 70-real;72-real`,
  legacy CUDA 12.9 profile only — CUDA 13 cannot compile sm_70/72 and the modern profile excludes this directory)
- Factory: `basalt::backend::arch::volta::make_backend()` (`name = "cuda-volta"`)
- Sources: `volta.hpp` (internal contract/POD launch args), `ops_volta.cpp` (descriptor/table/prepare),
  `codec_volta.cpp` (codec host + load-time repack), `stage_ops.cpp` (stage callbacks/scratch),
  `cpu_expert.cpp` (host CPU expert bridge), `ext_volta.*` (model extension registration / `OpTable::extension`
  hook), `capabilities.cpp` (runtime predicates), `quant_math.hpp` (shared scalar codec math), `kernels/*.cu|cuh`
  (device kernels).
- Host tests: `tests/backend/arch/volta/volta_host_test.cpp` via `tests/backend/arch/volta/run_host_tests.sh legacy`.

## Build / test (CPU only, no GPU execution)

```sh
# legacy: CUDA 12.9 ($CUDA_12_9_ROOT) + g++-13 (sm_60..86 profile; volta lib compiles 70;72)
tests/backend/arch/volta/run_host_tests.sh legacy
```

The script configures with `/usr/bin/cmake` + Ninja into `$BUILD_ROOT` (a folder under `/tmp` by default), builds the backend
libraries listed in the generated `builtin_backends.inc` (pascal, volta, ampere), compiles the host test and runs it
with `device_index = -1` (no CUDA runtime calls). `cuobjdump --list-elf libbasalt_backend_volta.a` shows `sm_70` and
`sm_72` cubins only (each `.cu` object carries both); `tools/backend/check_arch_coverage.py --arches 70,72` passes for
the archive. The cubins contain `IDP.4A.S8.S8` (`__dp4a`). The full `basalt` target still hits the upstream blockers
documented in `docs/oldgpu/BUILD.md`; that is independent of this library.

## Hardware scope (why the kernels look like this)

- **sm_70 (V100) / sm_72 (Xavier)**: `__dp4a` int8 dot exists (sm_61+); Q8_0/I8 use the warp-level dp4a GEMV/GEMM
  fallback (`SupportLevel::Native` for Q8_0/I8 only).
- **Tensor cores**: Volta tensor cores implement **FP16** MMA (HMMA/WMMA m8n8k4/m16n16k16; T0
  `CudaArchTraits<Sm70>::kTensorF16 = true`). Volta has **no INT8 tensor-core IMMA** instruction (that is Turing
  sm_75+; T0 `kTensorI8 = false`); int8 dot is `__dp4a` only. This backend is generic-first and deliberately emits no
  HMMA/WMMA kernels: `tensor_core_f16_supported(caps)` reports the hardware fact, `tensor_core_f16_kernels_used(caps)`
  and `q8_i8_mma_supported(caps)` are false. (The task brief mentioned "HMMA/IMMA" for Volta; only FP16 HMMA is
  present in hardware, and neither is used by this generic fallback backend.)
- **`__nanosleep`** exists on sm_70+ (`nanosleep_supported=true`). The generic kernels have no spin loops and do not
  emit it; `vol_sleep_hint()` in `kernels/vol_cvt.cuh` has the properly guarded `#if __CUDA_ARCH__ >= 700` form for
  future use.
- No `cp.async`/`ldmatrix`/TMA/clusters/PDL (sm_80+/sm_90+), no `__reduce_*_sync` (sm_80+), no BF16/FP8/FP4
  hardware conversion or arithmetic. F16 storage conversion uses `__half`/`__float2half_rn`/`__half2float`; arithmetic
  is FP32.
- Shared memory: kernels stay below the 48 KiB default per-block limit (`shared_memory_limit_bytes(caps)` clamps to
  `caps.max_smem_per_block <= 48 KiB`). Volta supports 96 KiB opt-in shared memory, but these kernels do not use it
  and make no `cudaFuncSetAttribute` calls. Kernel argument PODs are small.
- Warp shuffles use `__shfl_*_sync(0xFFFFFFFF, ...)` in fully converged warps (Volta `shfl.sync` semantics; no
  `__syncwarp`, no partial-mask syncs).
- KV cache formats: F32, F16 and INT8 only (no FP8/NVFP4/K8V4/K8V5).

## Op table / fallback matrix

| Op group | OpInfo available / capturable | Implementation status |
|---|---|---|
| `codec` | true / false (load-time `resolve_weight` allocates/uploads) | truthful levels (below), `supports_kv` F32/F16/INT8, host upload resolve/prepare/release, load-time **Repack** to Q8_0 for NVFP4_PLANES and scalar-only IQ1 via the shared T3 scalar reference codec (`repack_weight` host callback too); device kernels `quantize_act` (Q8_0/Q8_1/I8/F16/BF16), `dequantize_rows`, `kv_encode/decode` |
| `attention` | true / true | generic GQA attention: q/k/v/o projections via quant GEMM, optional q/k RMSNorm + RoPE, KV cache write (F32/F16/INT8), online-softmax causal/sliding-window scores, Qwen4-style q\|gate output gating, output projection; decode/prompt/batch |
| `router` | true / true | warp-dot router GEMM + softmax/sigmoid/sqrt-softplus, softcap, deterministic top-k, normalize, routed_scale; `RouterPlan.route_flags` bit 0 `kRouteBiasSelectionOnly` (selection-only bias: ids=top-k(score+bias), unbiased weights/logits; default preserves legacy bias-before-score), `RouterOut.status` per row is always allocated/surfaced by router/MoE ops (null status bound into scratch, caller buffer preserved); kernel writes `kRouterStatusDegenerate` + poisoned ids=-1/weights=0 on any non-finite logit/bias/score/key, fewer than top_k finite candidates, or normalize with non-finite/zero/underflow weight sum; eager ops copy status back + sync and return Error on degenerate rows, stream capture skips the host check (capture-safe; device status persists; upstream per-expert NaN masking/1e-20 divide intentionally not mirrored) |
| `moe` | true / true | router (selection-only bias flag) + shared expert + routed experts: gated (fused/split gate_up) or **ungated up+down ReLU2** (`gated=false`), SwiGLU/GELU/ReLU2/Identity, softcaps/clamp; `kExpertLayerFlagHostBacked` / plan-level `MoePlan::tier` skip device upload and delegate routed experts to `ExpertTierHooks` or default CPU expert fallback; I8/F8_E4M3 expert blobs require unit row scales (null `scales` + explicit `kWeightFlagUnitScale` on role/layer flags; separate scales refused at prepare/upload/runtime/kernel launch) |
| `ffn` | true / true | optional pre-RMSNorm + gate/up/gate_up + activation + down + residual + optional BF16 output |
| `mixer` | true / true | Gated DeltaNet (GDN) conv1d+SiLU, q/k L2 norm, alpha/beta gates, scalar recurrence, RMS norm × sigmoid(z), out projection; **Mamba-2** (`MixerKind::Mamba`) conv1d+SiLU, FP32 grouped-B/C selective scan (dt = softplus(dt_raw+dt_bias), never clamped), gated group RMSNorm, out projection, state `[conv_hist][head][p][n]`; `step`/`chunk` both advance state in place (portable FP32 kernels; GPU parity pending) |
| `head` | true / true | optional final RMSNorm + quant GEMM logits + bias/logit_scale/softcap, BF16 output option; `logits_and_sample` fused callback left null |
| `sample` | true / true | greedy fast path; full sampler (temperature, top-k, top-p, min-p, repetition penalty, logit bias, allow_mask with **0 bit bans**, deterministic splitmix64 RNG, optional top_ids); grammar refused |
| `cpu` (CPU experts) | true / false (host blocking) | shared host engine over host pack blobs (grouped by expert, persistent pool; AVX2 kernels on AVX2/FMA/F16C hosts + scalar fallback for all other `quant_math.hpp` formats); activation from `CpuExpertPlan.flags` bits 0..2 |
| `prompt` (whole layer loop) | false | not provided; models drive per-stage `prompt` calls |
| `verify` | false | model-specific verify/window extension not implemented; attention `tree_mask` refuses |
| `drafter` | false | MTP/DFlash2/DSpark extension not implemented |
| `vision` | false | use CPU vision; GPU vision tower not implemented |
| `extension` | installed hook / plan-time lookup | `OpTable::extension = extension_lookup`; T5 registers model-owned `ExtensionEntry` tables via `ext_volta.hpp` (`register_extension_table`/`register_extension`, `clear_extension_registry` for tests; thread-safe, idempotent identical duplicate, conflicting abi refused). No model extensions are built in; unknown arch/version returns null so models use the generic stage ops. |
| `*_supported` gating | host helpers | `fp4_dense_supported`, `moe_fp4_supported`, `mxfp8_prompt_supported`, `hc_fp8_mix_supported`, `dense_tc_supported`, `hc_fused_supported`, `qsa_block_scores_bf16_ready`, `cluster_kernels_supported`, `warp_reduce_intrinsics_supported`, `q8_i8_mma_supported`, `tensor_core_i8_supported`, `tensor_core_f16_kernels_used` all return false; `dp4a_supported`/`nanosleep_supported`/`tensor_core_f16_supported` true on sm_70/sm_72 only (hardware facts; the last is not a promise of a kernel path); `cp_async_supported` false; `shared_memory_limit_bytes` returns min(runtime default, 48 KiB) |

`prepare_stage_plan` (`Backend::prepare`) validates every populated stage plan's weight formats/shapes, uploads
host-backed weights, sets plan tags, and calls `warm_kernels` (queries the compiled sentinel kernel image with
`cudaFuncGetAttributes`; rejects a kernel binary newer than the device CC before graph capture; no launch/allocation
inside capture). It is host-safe when `DeviceCaps::device_index < 0` (skips CUDA). Populated stage plans for
unavailable groups (`prompt`/`verify`/`drafter`/`vision`) and mixer plans other than GDN/Mamba are refused clearly.

## Format support (honest Native vs software Decode / Repack)

Volta has no BF16/FP8/FP4 conversion hardware; its FP16 tensor cores are not used by these generic kernels.
`supports_format` reports:

- **Native**: `F32`, `F16`, `BF16` (element kernels); `Q8_0` and `I8` (dedicated `__dp4a` warp GEMV/GEMM
  fallback). `Norm` accepts only F32/F16/BF16; `Vision` always `None`.
- **Decode** (software on-the-fly decode in kernels; `FormPolicy::allow_decode` required): `F8_E4M3`, `Q4_0`, `Q4_1`,
  `Q5_0`, `Q5_1`, `Q2_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, `MXFP8`.
  The generic warp-dot GEMM / per-expert / router kernels decode quant blocks per element on the fly; NVFP4/MXFP4/
  MXFP8/F8_E4M3 are purely software, never hardware-native.
- **Repack** (`FormPolicy::allow_repack` required): `NVFP4_PLANES` and scalar-only
  `IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S`. `resolve_weight` uses the shared T3 scalar reference decoder
  (`codec::repack_to_host`) to repack to Q8_0 at load time and uploads the Q8_0 device form; `repack_weight` exposes
  the same host repack callback. Without `allow_repack` it is refused. The whole-matrix scale-plane layout has no
  row-block decoder in `quant_math.hpp`, so it is not advertised as Decode; the IQ families have no device decoder
  and are never advertised Native/Decode.
- **None**: `TQ1/TQ2`, `Q1_0`, `Q8P`, `EXL3*`, `STQ_PAIR1*`, `Q8_1`/`Q8_K` (activation helper formats; `quantize_act`
  still produces Q8_1), `Unknown`, and all quantized formats for `Norm`/`Vision`.

Notes / discrepancies with the shared T3 codec profile (not edited here — T3 owns it): T3's
`src/backend/common/codec/profile.cpp` marks standard GGUF blocks Native for Volta/turing-style dp4a cards. This
backend reports `Decode` for GGUF block formats other than Q8_0/I8 because it only has scalar software decoders for
them (no packed dp4a block kernel); only Q8_0/I8 have the dedicated dp4a instruction path. T3's profile also lists
`NVFP4_PLANES` as `Decode` on Volta; this backend honestly reports `Repack` because it cannot decode the whole-matrix
plane layout in place (tracked in the final report/COMPROMISES C16). `NVFP4_PLANES` and scalar-only IQ1
`Repack` tiers match T3.

Weight conventions: `WeightView.flags` bits 0..1 use the shared T3 scale-dtype convention (0 FP32, 1 BF16, 2 FP16)
for I8/F8 row scales; host upload converts BF16/FP16 row scales to device FP32. Backend-private flags live in high
bits (`kWeightFlag* = 1<<16..`, documented in `volta.hpp`; bit 20 `kWeightFlagUnitScale` is an explicit opt-in
for unit row scales on I8/F8_E4M3 weights with null `scales`; `prepare`/stage ops refuse missing row scales
otherwise). `WeightView.flags & kWeightFlagDeviceResident` (bit 16)
means pointers are already device memory; otherwise `resolve_weight`/`prepare` uploads one device allocation
(`plan.repacked`, freed by `release_weight`). `NVFP4`/block tensor scales are uploaded as a device FP32 scalar and
applied by the generic GEMM/router paths.

## Scratch contracts (caller-supplied `Scratch`)

`Scratch` must be device memory; `*_scratch_bytes` helpers in `volta.hpp` / `stage_ops.cpp` return the exact bytes
(regions 256-byte aligned). Missing/short scratch returns an actionable `Error` before any kernel launch.

- FFN: `align(rows*n_embd*4)` if `norm_w`, plus `2 * align(rows*n_ff*4)` (gate/intermediate and up).
- Attention: `align(rows*q_width*4) + 2*align(rows*n_kv*head_dim*4) + align(rows*n_head*head_dim*4)`, where
  `q_width = n_head*head_dim*(gated_output ? 2 : 1)`. Batch scratch is sized for the largest segment and reused
  sequentially on the stream.
- Router: `align(rows*n_expert*4)` logits unless `RouterOut.logits` is provided; plus `align(rows*4)` device `RouterOut.status` words (needed when caller status is null) and `align(n_expert*4)` scores
  only when `n_expert*4 > 48000` (otherwise dynamic shared memory; the 48 KiB guard rejects larger shared requests).
- MoE: logits `rows*n_expert*4` (always reserved), optional scores, ids `rows*top_k*4`, weights `rows*top_k*4`, router status `rows*4` (always reserved/checked),
  routed intermediate `rows*n_ff*4`, shared-expert FFN scratch `2*align(rows*shared_ff*4)`.
- Mixer: `align(rows*channels*4) + 2*align(rows*value_dim*4) + 2*align(rows*h_v*4)` and a state region
  `(3*channels + S*h_v*S)*4` bytes (`plan.state`/`args.state`).
- Head: `align(rows*n_embd*4)` only when `norm_w` is present.
- Sample: `align(rows*n_vocab*4)` for non-greedy sampling or penalties/top_ids; pure greedy argmax needs none.

## Attention / KV / Qwen4 conventions and gaps

- Qwen4 `gated_output`: `AttentionPlan.q` has `n_head * 2 * head_dim` rows with each head's
  `[q(head_dim) | gate(head_dim)]` contiguous; output is `attn * sigmoid(gate)` before the o projection.
- Query head → KV head: `h / (n_head / n_kv)` when divisible, else `h % n_kv` (documented in `volta.hpp`; the T0
  shape has no head-map field).
- KV cache: F32/F16/INT8 only (FP8/NVFP4/K8V4/K8V5 refused). Slot = `(capacity>0 ? (cell0 + pos) % capacity :
  cell0 + pos)`, far split when `pos >= kv.far.from`. INT8 uses the shared T3/T4b layout: little-endian fp16 amax/127 scales, one per 64 values, at byte offset `((slot*n_kv + kv_head) * (head_dim/64) + dim/64) * 2` in `k_scales`/`v_scales` (`head_dim % 64 == 0` required). `pos_dev` supported; `kv.cell0_dev` is not read (slot computed from position). `tree_mask`
  and `codec k8v5/nvfp4` refused.
- `q_norm`/`k_norm` assumed direct RMSNorm weights (no +1 offset), eps = 1e-6. `out_gate_bias` is applied per head dim before the sigmoid gate (parity with Ampere/Turing).
- RoPE implements `(i, i+rot_dim/2)` pair rotation with None/Linear/Dynamic and a simplified YaRN dim-ramp
  (approximation; not verified bit-identical to upstream YaRN).
- Attention scores use online softmax in a per-(row,head) warp; long-context decode is serial over positions
  (correct but not a tuned attention kernel; QSA sparse/indexer paths are model extensions, not in this generic op).
- All math is FP32; FP16 is storage/conversion only.

## MoE / CPU expert conventions

- Expert blob per expert: fused `gate_up` rows `[gate n_ff | up n_ff] × n_embd`, or split gate/up `n_ff × n_embd`,
  down `n_embd × n_ff`; per-expert byte stride `ExpertLayerView.*_expert_stride` (0 derives from geometry). Expert
  views must have per-expert `rows/cols` populated in `prepare`. Non-uniform per-expert STQ/EXL3 type tables are
  refused. Host-blob uploads are tracked in `VoltaDeviceState::expert_uploads` and freed at `close_device`
  (`MoePlan` has no ownership field in the T0 API).
- I8/F8_E4M3 expert blobs must use unit row scales: a non-null `scales`/`tensor_scale` on an expert role is refused (old-GPU MoE/CPU kernels do not apply per-expert scales), and null scales require explicit `kWeightFlagUnitScale` on the role `WeightView::flags` or `ExpertLayerView::flags`. The same guard runs in `prepare_moe` (`check_expert_view`), `ensure_expert_layer_device`, `upload_expert_blob`, `moe_run` and the kernel launcher; host tests cover gated/ungated, missing flag, explicit unit flag and refused separate scales.
- `ExpertTierHooks`: `prepare_layer` called first; if `run_missed` is set the backend routes and delegates **all**
  routed expert execution to that hook (out already holds shared/zeros, hook adds weighted contributions); otherwise
  the backend computes all experts on GPU. This is our interpretation of the underspecified T0 hook contract.
- `MoePlan.gelu`/`relu2` bools are ignored in favour of `MoePlan.act`.
- CPU expert path (`OpTable::cpu`): host pointers assumed for x/out/ids/weights; shared host engine in
  `src/backend/common/cpu_expert_engine.cpp` (grouped by expert, persistent worker pool, per-thread scratch) with
  AVX2 kernels in `cpu_expert_avx2.cpp` and `cpu_expert_rows_*.cpp` and a scalar decoder fallback for every other
  `quant_math.hpp` format; activation from `CpuExpertPlan.flags` bits 0..2 (`static_cast<uint32_t>(ActivationKind)`,
  0=SwiGLU default; values > 5 refused); no clamp/softcap plan fields; external per-expert scales are not applied
  (I8/F8_E4M3 expert blobs with separate scales are refused; unit-scale flag required on MoE paths).

## GDN mixer assumptions (validate with Qwen4/Qwen35 before trusting)

`shape.inner_size = (2*h_k + h_v)*head_dim`, `n_head = h_v`, `head_dim = S`, `conv_width = 4`. State layout
`conv_state[3][channels]` (oldest first) then recurrence `state[S][h_v][S]` (`(i,h,j)`, j fastest). q/k L2 norm uses
absolute squared-norm floor `1e-6` and q is scaled by `1/sqrt(S)`; `q` head pairs with KV head `% h_k`. Gates:
`gate = softplus(a@x + dt_bias) * exp(a_log)` (a_log optional/default 1), `beta = sigmoid(b@x)`; recurrence
`dec=exp(gate); st=state*dec; ...` (per `include/basalt/models/qwen4exp/kernels/gdn.hpp` comments), closing norm
`rms_norm(o, S) * norm_w * sigmoid(z)`. `MixerPlan.gate` is used as the z projection when `MixerPlan.z` is empty;
`MixerPlan.norm` WeightPlan is ignored (only `norm_w` device pointer is read). These equations/layouts have not been
parity-checked on hardware yet; T5 should treat GDN as needing a parity gate.

## dp4a / int8 and fp16 fallback notes

- `gemm_int8_warp_kernel` (`kernels/gemm_kernels.cu`) handles Q8_0/I8 rows with `in_dim % 32 == 0`: one warp per
  (output row, token row), four 8-lane groups each process one 32-value k-block per iteration. The activation block
  is quantized to int8 per 32 values with an amax-derived scale; the weight block's fp16 `d` (Q8_0) or row scale
  (I8) multiplies the 4x int8 dot. On sm_70/sm_72 the dot is `__dp4a` (`IDP.4A.S8.S8` in SASS). This is a
  reduced-precision (int8 activation) path like Ampere's plain `mma.m16n8k32` Q8/I8 fallback — parity vs the exact
  FP32-decoded generic kernel should be checked with tolerance, not bitwise.
- `gemm_generic_kernel` decodes any other format on the fly; F16 weights go through `__half2float`, BF16/FP8/FP4
  through exact software tables. Accumulation and outputs are FP32 (optional BF16 store via software rounding).

## Model extension registry (`ext_volta.hpp`)

`OpTable::extension` is always installed (`extension_lookup`); `volta.hpp` includes `ext_volta.hpp` so
model code can register extensions through the backend contract header:

```cpp
static const basalt::backend::ExtensionEntry kMyModelExt[] = {
    {"qwen4exp", 1, &my_qwen4_ops},
};
basalt::backend::arch::volta::register_extension_table(kMyModelExt, 1);
```

- Registration is plan/startup-time only (mutex-protected); lookups through the T0 `find_extension`/`extension_for`/
  `has_extension` helpers work per `Device`. Unknown `(model_arch, version)` returns null so models fall back to the
  generic stage ops; `StageId::Extension` counts available as soon as the hook is installed (empty registry included).
- `register_extension_table` skips entries with null arch/abi, treats identical duplicate registration as idempotent,
  and refuses a conflicting abi for the same `(model_arch, version)` (`Status::Refused`, existing table unchanged).
  `register_extension` registers one entry; null arch/abi and null table with count > 0 are `Status::Error`;
  `clear_extension_registry()` is for tests/teardown. Capacity is 256 entries. Mirrors `ext_ampere.hpp`/`ext_turing.hpp`.

## Donor attribution / licenses

All borrowed code is MIT and adapted in place with attribution in file headers:
- Basalt/Tegel upstream (`include/basalt/artifact/dequant.hpp`) scalar decoder semantics and
  `include/basalt/models/qwen4exp/kernels/gdn.hpp` GDN equations/state layout.
- llama.cpp / ggml (`3cf03257f2`, MIT, Copyright 2023-2026 The ggml authors) block layouts via
  `src/kernels/cpu/ggml/ggml_quants.c` (`Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_*`).
- `2TimesMeta/basalt-sm86-port` `patches/basalt-sm86-upstream-main.patch` (MIT): software E2M1/E4M3/BF16 converters
  (`vol_cvt.cuh`), sm120a-only target stubbing/`*_supported` gating concepts (`capabilities.cpp`), non-cluster
  GDN/attention fallback concepts.
- `dunkman/Basalt-Ampere` commit `ccb4bc08f` (MIT): matching Ampere conversion guards (copied through the Tegel
  Ampere T4 backend and reduced to software-only paths here).
- Tegel T4 Ampere backend (`src/backend/arch/ampere/**`) and T7 Pascal backend
  (`src/backend/arch/pascal/**`), both fork-owned: generic kernel/op/quant-math structure reused as the starting
  pattern for Volta; the sm86 tensor-core branch is removed and the dp4a warp GEMV/GEMM is used for Q8_0/I8.
- `chris83-dev/lapilli-v100` (`include/basalt/kernels/volta_compat.cuh`, `volta_smem.hpp`, `volta_card.hpp`,
  `src/prefill/mmq/mmq_volta_i8_funcs.cuh`, `docs/v100.md`, MIT, V100 port): reviewed for Volta-specific fallback
  design facts (no cp.async/TMA/clusters, FP16-only tensor cores, dp4a for int8, shared-memory ceiling clamping,
  software E4M3/E2M1 decode, "no fake Native" style fallback policy). No Lapilli code is copied verbatim; its
  `volta_compat.cuh` mma/cp.async emulation layer is not needed by this generic backend (no TMA/MMA kernels).
- `dr3murr/basalt` branch `pascal-tier` (`PASCAL.md`, MIT): reviewed for legacy CUDA 12.x cubin strategy and
  sm_60/sm_61 hardware facts; embedded-cubin/driver-API loading is **not** used because the legacy CUDA 12.9 build
  compiles sm_70/72 fatbins directly (D8/D9).

## Compromises / shortcuts / known gaps (severity + cleanup plan)

| Severity | Gap | Cleanup plan |
|---|---|---|
| High | **No Volta GPU hardware locally and no GPU execution/parity**: verified only by CPU compile (CUDA 12.9 sm_70/72), host tests and cuobjdump coverage; all kernel/runtime semantics (dp4a int8 path, attention/KV, MoE, GDN, sampler, software NVFP4/MXFP8/E4M3 decode) unvalidated on V100/Xavier | Run GPU parity suite under `tests/backend/arch/volta/` when a Volta machine is available: per-op vs CPU/scalar oracle, KV roundtrip, greedy identity, captured-vs-eager |
| High | **Generic scalar-fallback performance only on GPU**: no FP16 HMMA/WMMA (`tensor_core_f16_kernels_used=false`), no int8 tensor cores on Volta (IMMA is sm_75+), GEMM/MoE/router/attention decode elements scalar/on-the-fly; dp4a only for Q8_0/I8; sampler/attention/GDN serial per row. CPU expert bridge now uses the shared AVX2 multi-threaded engine (Q4_0/Q8_0/Q4_K/IQ4_XS, scalar fallback for other formats; host tests + isolated microbench only) | Port measured Volta HMMA/WMMA FP16 tiles and dp4a block kernels from Lapilli / donor experiments only after hardware validation; benchmark with full shape metadata |
| High | **Model-specific op implementations absent**: `prompt`/`verify`/`drafter`/`vision` ops unavailable; no Qwen4 QSA/hc/PLE, tree verify, MTP/DFlash2/DSpark, GPU vision; attention gating/eps/head-map conventions inferred; GDN equations inferred. **Extension hook is wired and tested** (`ext_volta.hpp`, `OpTable::extension = extension_lookup`) so T5 can register model tables without editing Volta files | T5 registers model extension tables through `ext_volta.hpp` and migrates Qwen4/Qwen35; add verify/drafter extension ops; validate conventions on hardware |
| Medium | **Shared T3 Volta profile mismatch**: T3 says standard GGUF blocks/I8 Native and NVFP4/NVFP4_PLANES/MXFP8 Decode; this backend reports GGUF blocks Decode (no packed dp4a block kernel), Q8_0/I8 Native (dp4a), NVFP4/MXFP8 Decode, NVFP4_PLANES Repack (no row-block plane decoder); T3 `install_codec` not wired over this backend (same split as T4 ampere, C16) | Orchestrator/T4b reconcile codec ownership/policy; if plane Decode is required implement an NVFP4_PLANES device decoder; add cross-backend codec integration test |
| Medium | **Repack reads host bytes and targets plain Q8_0 only**; `NVFP4_PLANES` and scalar-only IQ1 have no device decoder (Repack only); scalar IQ decode runs on the host at load time and the Q8_0 device form is larger than the source IQ pack; device-resident NVFP4_PLANES refused | Benchmark load-time IQ repack/Q8_0 memory cost; add device decoders or repack target policy only if a real pack needs them |
| Medium | **sm_72 (Xavier) shares the sm_70 cubin family only**; no dedicated sm_72 tuning/probe; shared-memory 48 KiB default though Volta allows 96 KiB opt-in | Keep family compile coverage; if a Jetson/Xavier user appears, measure and tune with real hardware |
| Medium | MoE expert external/per-expert tensor scales are not applied; I8/F8_E4M3 expert blobs are now guarded (separate scales refused; null scales require explicit `kWeightFlagUnitScale`; host-tested for gated/ungated prepare/ensure/upload/runtime/kernel launch), while NVFP4 tail/block-format external scales still remain unapplied; per-expert mixed type tables refused | Add per-expert scale upload/application in MoE kernels (and CPU expert path) for remaining formats; add tests with NVFP4 expert blobs |
| Low | Router status check is synchronous in eager mode (D2H + stream sync once per router/MoE call); under CUDA graph capture the host check is skipped (capture-safe) and callers inspect the persisted device status after replay | Keep eager check as a correctness gate until GPU parity/perf work; if needed make the check optional/async at step boundaries and test status inspection after capture replay |
| Medium | **Attention gaps**: no `tree_mask`; `kv.cell0_dev` ignored; YaRN approximate; no FP8/NVFP4/K8V4/K8V5 KV | Add tree/verify attention + extension; exact YaRN; optional k8v5 |
| Low | **`__nanosleep` helper unused** (no spin loops); guarded `vol_sleep_hint()` exists for future use | Use only if a future spin/doorbell path needs it; keep guarded |
| Low | **Kernel launch paths assume `rows <= 65535` for dp4a** (falls back to generic beyond); router shared scores ≤48 KiB else scratch; `prepare` upload uses blocking `cudaMemcpy`; `close_device`/`release_weight` CUDA frees guarded; `output_bf16` typed-pointer contract; `MoePlan.gelu/relu2` ignored | Tune/verify thresholds on hardware; clarify pointer contract with T5 |
| Low | **Host tests standalone** (`run_host_tests.sh`), not globbed by T1 CMake; host tests cannot exercise CUDA kernels | Add T8 GPU harness or CMake hook |
| Low | **No embedded cubin strategy**: legacy fatbin is used (D8/D9); if a future build insists on CUDA 13, Volta would need embedded CUDA-12.9 cubins + driver API loader | Keep legacy CUDA 12.9 artifact as the Volta delivery path; only add cubin embedding if toolkit decision changes |
