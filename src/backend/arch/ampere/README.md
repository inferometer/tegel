# Ampere backend (`cuda-ampere`, sm_80 / sm_86)

Fork-owned Tegel backend for NVIDIA Ampere GPUs (compute capability 8.0 and 8.6; primary target RTX 3070
sm_86). Ada sm_89 and Blackwell sm_120/121 are deliberately outside the support target (D1/D3): `supports_device`
refuses them, and all hardware/arch-specific fast paths they enable are either absent or return `false` from the
`*_supported` gating helpers in `capabilities.cpp`.

- Library: `basalt_backend_ampere` (CMake `cmake/backend_targets.cmake`; CUDA_ARCHITECTURES `80-real;86-real`)
- Factory: `basalt::backend::arch::ampere::make_backend()` (`name = "cuda-ampere"`)
- Sources: `ops_ampere.cpp` (descriptor/table/prepare), `codec_ampere.cpp` (codec host), `stage_ops.cpp` (stage
  callbacks/scratch), `cpu_expert.cpp` (host CPU expert bridge), `ext_ampere.*` (model extension registration /
  `OpTable::extension` hook), `capabilities.cpp` (`*_supported` gating), `quant_math.hpp` (shared scalar codec
  math), `kernels/*.cu|cuh` (device kernels).
- Host tests: `tests/backend/arch/ampere/ampere_host_test.cpp` via `tests/backend/arch/ampere/run_host_tests.sh`
  (T1's CMake glob only auto-registers `tests/backend/*_test.cpp`, not this arch subdirectory).

## Build / test (CPU only, no GPU execution)

```sh
# modern: CUDA 13.0 + system g++ (sm_75/80/86 profile, ampere lib compiles 80;86)
tests/backend/arch/ampere/run_host_tests.sh modern
# legacy: CUDA 12.9 ($CUDA_12_9_ROOT) + g++-13 (sm_60..86 profile, ampere lib compiles 80;86)
tests/backend/arch/ampere/run_host_tests.sh legacy
```

Both configure with `/usr/bin/cmake` + Ninja into `$BUILD_ROOT` (a folder under `/tmp` by default), build only
`basalt_backend_ampere`, compile the host test, and run it with `device_index = -1` (no CUDA runtime calls). The
full `basalt` target still hits the upstream blockers documented in `docs/oldgpu/BUILD.md` (region_copy parameter
size, sm60 kernel guards, Blackwell/TMA prefill targets); that is independent of this library. `cuobjdump` shows
sm_80 + sm_86 cubins only in both profiles.

## Op table / fallback matrix

| Op group | OpInfo available / capturable | Implementation status |
|---|---|---|
| `codec` | true / false (load-time `resolve_weight` allocates/uploads) | **Canonical Ampere codec path** (T3 `install_codec` is not installed on this table; T3 `profile.cpp` kept in lockstep — see below): truthful `supports_format`/`supports_kv` F32/F16/INT8, host upload resolve/prepare, release, load-time **Repack** to Q8_0 for scalar-only `IQ1_S/IQ1_M` via the shared T3 scalar reference codec (`repack_weight` host callback too; `IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S` decode on device via `src/backend/common/lowbit_decode.hpp`); device kernels `quantize_act` (Q8_0/Q8_1/I8/F16/BF16), `dequantize_rows`, `kv_encode/decode` |
| `attention` | true / true | generic GQA attention: q/k/v/o projections via quant GEMM, optional q/k RMSNorm + RoPE, KV cache write/read (F32/F16/INT8 with shared per-64 fp16 INT8 scales; `pos_dev` + `cell0_dev`), online-softmax causal/sliding-window scores, Qwen4-style q\|gate output gating (+ optional `out_gate_bias[head_dim]`), output projection; decode/prompt/batch |
| `router` | true / true | warp-dot router GEMM + softmax/sigmoid/sqrt-softplus, softcap, deterministic top-k, normalize, routed_scale; `RouterPlan.route_flags` bit 0 `kRouteBiasSelectionOnly` (selection-only bias: ids=top-k(score+bias), unbiased weights/logits; default preserves legacy bias-before-score), `RouterOut.status` per row is always allocated/surfaced by router/MoE ops (null status bound into scratch, caller buffer preserved); kernel writes `kRouterStatusDegenerate` + poisoned ids=-1/weights=0 on any non-finite logit/bias/score/key, fewer than top_k finite candidates, or normalize with non-finite/zero/underflow weight sum; eager ops copy status back + sync and return Error on degenerate rows, stream capture skips the host check (capture-safe; device status persists; upstream per-expert NaN masking/1e-20 divide intentionally not mirrored) |
| `moe` | true / true | router (selection-only bias flag) + shared expert + routed experts: gated (fused/split gate_up) or **ungated up+down ReLU2** (`gated=false`), SwiGLU/GELU/ReLU2/Identity, softcaps/clamp; `kExpertLayerFlagHostBacked` / plan-level `MoePlan::tier` skip device upload and delegate routed experts to `ExpertTierHooks` or default CPU expert fallback; I8/F8_E4M3 expert blobs require unit row scales (null `scales` + explicit `kWeightFlagUnitScale` on role/layer flags; separate scales refused at prepare/upload/runtime/kernel launch) |
| `ffn` | true / true | optional pre-RMSNorm + gate/up/gate_up + activation + down + residual + optional BF16 output |
| `mixer` | true / true | Gated DeltaNet (GDN) conv1d+SiLU, q/k L2 norm, alpha/beta gates, scalar recurrence, RMS norm × sigmoid(z), out projection; **Mamba-2** (`MixerKind::Mamba`) conv1d+SiLU, FP32 grouped-B/C selective scan (dt = softplus(dt_raw+dt_bias), never clamped), gated group RMSNorm, out projection, state `[conv_hist][head][p][n]`; `step`/`chunk` both advance state in place (portable FP32 kernels; GPU parity pending) |
| `head` | true / true | optional final RMSNorm + quant GEMM logits + bias/logit_scale/softcap, BF16 output option; `logits_and_sample` fused callback left null |
| `sample` | true / true | greedy fast path; full sampler (temperature, top-k, top-p, min-p, repetition penalty, logit bias, allow_mask with **0 bit bans**, deterministic splitmix64 RNG, optional top_ids); grammar refused |
| `cpu` (CPU experts) | true / false (host blocking) | shared host engine (`src/backend/common/cpu_expert_engine.cpp`) over host pack blobs, grouped by expert with a persistent worker pool; AVX2 kernels for Q4_0, Q8_0, Q4_K, IQ4_XS on AVX2/FMA/F16C CPUs, scalar fallback for all other `quant_math.hpp` formats; activation from `CpuExpertPlan.flags` bits 0..2 (`ActivationKind`; default SwiGLU, GELU/GELUApprox/ReLU2/SiLU/Identity also supported) |
| `prompt` (whole layer loop) | false | not provided; models drive per-stage `prompt` calls |
| `verify` | false | model-specific verify/window extension (T5) not implemented; attention `tree_mask` refuses |
| `drafter` | false | MTP/DFlash2/DSpark extension (T5/T6) not implemented |
| `vision` | false | use CPU vision; GPU vision tower not implemented |
| `extension` | installed hook / plan-time lookup | `OpTable::extension = extension_lookup`; T5/T6 register model-owned `ExtensionEntry` tables via `ext_ampere.hpp` (`register_extension_table`/`register_extension`, `clear_extension_registry` for tests). No Qwen-specific ops are built in; unknown arch/version returns null so models use generic stages. |
| `*_supported` gating | host helpers | `fp4_dense_supported`, `moe_fp4_supported`, `mxfp8_prompt_supported`, `hc_fp8_mix_supported`, `dense_tc_supported`, `hc_fused_supported`, `qsa_block_scores_bf16_ready`, `cluster_kernels_supported` all return false; `warp_reduce_intrinsics_supported`, `q8_i8_mma_supported` true only for cc 8.0/8.6 |

`prepare_stage_plan` (`Backend::prepare`) validates every populated stage plan's weight formats/shapes, uploads
host-backed weights, sets plan tags, and calls `warm_kernels` (queries the compiled sentinel kernel image with
`cudaFuncGetAttributes` before graph capture; no launch/allocation inside capture). It is host-safe when
`DeviceCaps::device_index < 0`.

## Format support (honest Native vs software Decode)

Ampere has **no FP4 or FP8 tensor cores** (`tensor_core_fp4 = false`, `tensor_core_fp8 = false`) and no hardware
`cvt.rn.f16x2.e2m1x2` / `e4m3x2` (sm_100/sm_89). Our `supports_format` therefore reports:

- **Native**: `F32`, `F16`, `BF16` (element kernels), `I8` and `Q8_0` (dedicated plain sm86 `mma.sync.aligned.m16n8k32`
  prompt path in `gemm_mma_q8_i8_kernel` for `rows >= 8` and `cols % 32 == 0`, adapted from
  `2TimesMeta/basalt-sm86-port`/`giocom/basalt-3060X2`).
- **Decode** (software on-the-fly decode fallback; `FormPolicy::allow_decode` required): `F8_E4M3`, `Q4_0`, `Q4_1`,
  `Q5_0`, `Q5_1`, `Q2_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `NVFP4`, `MXFP4`, `MXFP8`.
  These are consumed by the generic warp-dot GEMM / per-expert / router kernels, which decode quant blocks per element
  on the fly (correctness-first scalar decode, not a tuned fused kernel). NVFP4/MXFP4/MXFP8/F8_E4M3 are purely software
  decode; none is hardware-native on sm80/86.
- **Repack** (`FormPolicy::allow_repack` required): scalar-only `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`,
  `IQ3_XXS`, `IQ3_S`. `resolve_weight` uses the shared T3 exact scalar reference decoder (`codec::repack_to_host`)
  to repack to Q8_0 at load time and uploads the Q8_0 device form; `repack_weight` exposes the same host repack
  callback. Without `allow_repack` these are refused. They have **no device decoder** and are never Native/Decode.
- **None**: `TQ1/TQ2`, `Q1_0`, `Q8P`, `NVFP4_PLANES`, `EXL3*`, `STQ_PAIR1*`, `Q8_1`/`Q8_K` (activation helper
  formats; our `quantize_act` still produces Q8_1), Unknown, and all quantized formats for `Norm`/`Vision`.

### Codec ownership / T3 reconciliation (follow-up fix)

- **T4's `codec_ampere.cpp` is the canonical codec path for Ampere.** `ops_ampere.cpp` does not call T3's
  `install_codec()`; the shared T3 codec remains the host scalar reference/repack helper and policy source for
  diagnostics/other archs. Ampere `resolve_weight` calls `codec::repack_to_host` for the IQ Repack tier and uploads
  the resulting Q8_0 device form; do not replace the Ampere `OpTable.codec` with `install_codec()` (T3's
  device-callback pointers are host scalar references and do not upload device weights).
- **Policy is aligned in `src/backend/common/codec/profile.cpp`:** Ampere NVFP4 is `Decode` for every valid non-Norm
  role (no FP4 tensor cores on sm80/86), NVFP4_PLANES is `None` (not implemented by this backend), the seven IQ1/IQ2/
  IQ3 formats are `Repack` on every valid non-Norm role, standard GGUF blocks are `Decode` on Ampere except `Q8_0`
  `Native` (dedicated sm86 mma path) and `I8` `Native`, Vision role is `None` (CPU vision only), and KV support is
  F32/F16/INT8 only (k8v5 false until implemented). The T4 host test `test_codec_profile_alignment` asserts exact
  format/role/KV parity between T3 `profile.cpp` and T4 `supports_format`/`supports_kv` for every
  `QuantFormat`/`TensorRole`/`KvFormat` on sm80 and sm86.

Weight conventions: `WeightView.flags` bits 0..1 use the shared T3 scale-dtype convention (0 FP32, 1 BF16, 2 FP16)
for I8/F8 row scales; host upload converts BF16/FP16 row scales to device FP32. Backend-private flags live in high
bits (`kWeightFlag* = 1<<16..`, documented in `ampere.hpp`; bit 20 `kWeightFlagUnitScale` is an explicit opt-in
for unit row scales on I8/F8_E4M3 weights with null `scales`; `prepare`/stage ops refuse missing row scales
otherwise). `WeightView.flags & kWeightFlagDeviceResident` (bit 16)
means pointers are already device memory; otherwise `resolve_weight`/`prepare` uploads one device allocation
(`plan.repacked`, freed by `release_weight`). `NVFP4`/block tensor scales are uploaded as a device FP32 scalar and
applied by the generic GEMM/router paths.

## Scratch contracts (caller-supplied `Scratch`)

`Scratch` must be device memory; `*_scratch_bytes` helpers in `ampere.hpp` / `stage_ops.cpp` return the exact bytes
(regions 256-byte aligned). Missing/short scratch returns an actionable `Error` before any kernel launch.

- FFN: `align(rows*n_embd*4)` if `norm_w`, plus `2 * align(rows*n_ff*4)` (gate/intermediate and up).
- Attention: `align(rows*q_width*4) + 2*align(rows*n_kv*head_dim*4) + align(rows*n_head*head_dim*4)`, where
  `q_width = n_head*head_dim*(gated_output ? 2 : 1)`. Batch scratch is sized for the largest segment and reused
  sequentially on the stream.
- Router: `align(rows*n_expert*4)` logits unless `RouterOut.logits` is provided; plus `align(rows*4)` device `RouterOut.status` words (needed when caller status is null) and `align(n_expert*4)` scores
  only when `n_expert*4 > 48000` (otherwise dynamic shared memory).
- MoE: logits `rows*n_expert*4` (always reserved), optional scores, ids `rows*top_k*4`, weights `rows*top_k*4`, router status `rows*4` (always reserved/checked),
  routed intermediate `rows*n_ff*4`, shared-expert FFN scratch `2*align(rows*shared_ff*4)`.
- Mixer: `align(rows*channels*4) + 2*align(rows*value_dim*4) + 2*align(rows*h_v*4)` and a state region
  `(3*channels + S*h_v*S)*4` bytes (`plan.state`/`args.state`).
- Head: `align(rows*n_embd*4)` only when `norm_w` is present.
- Sample: `align(rows*n_vocab*4)` for non-greedy sampling or penalties/top_ids; pure greedy argmax needs none.

## Attention / KV / Qwen4 conventions and gaps

- Qwen4 `gated_output`: `AttentionPlan.q` has `n_head * 2 * head_dim` rows with each head's
  `[q(head_dim) | gate(head_dim)]` contiguous; output is `attn * sigmoid(gate)` before the o projection.
- Query head → KV head: `h / (n_head / n_kv)` when divisible, else `h % n_kv` (documented in `ampere.hpp`; the T0
  shape has no head-map field).
- KV cache: F32/F16/INT8 only, slot = `(capacity>0 ? (c0 + pos) % capacity : c0 + pos)` where
  `c0 = *kv.cell0_dev` when non-null (`pos_dev` captured windows) else `kv.cell0`; far split when `pos >= kv.far.from`.
  INT8 layout matches the shared T3 scalar reference: int8 codes `[slot][n_kv][head_dim]` and fp16 scales
  `[slot][n_kv][head_dim/64]` (one amax/127 scale per 64 values; `head_dim % 64 == 0` required, otherwise refused
  before launch). `tree_mask` and `k8v5/nvfp4/fp8/k8v4` KV are refused.
- `q_norm`/`k_norm` assumed direct RMSNorm weights (no +1 offset), eps = 1e-6. `out_gate_bias` (optional device
  `[head_dim]`) is added to the gate logit per head dim before sigmoid in the gated output step.
- RoPE implements `(i, i+rot_dim/2)` pair rotation with None/Linear/Dynamic and a simplified YaRN dim-ramp
  (`beta_fast`/`beta_slow`-style approximation; not verified bit-identical to upstream YaRN).
- Attention scores use online softmax in a per-(row,head) warp; long-context decode is serial over positions
  (correct but not a tuned attention kernel; QSA sparse/indexer paths are model extensions, not in this generic op).

## MoE / CPU expert conventions

- Expert blob per expert: fused `gate_up` rows `[gate n_ff | up n_ff] × n_embd`, or split gate/up `n_ff × n_embd`,
  down `n_embd × n_ff`; per-expert byte stride `ExpertLayerView.*_expert_stride` (0 derives from geometry). Expert
  views must have per-expert `rows/cols` populated in `prepare`. Non-uniform per-expert STQ/EXL3 type tables are
  refused. Host-blob uploads are tracked in `AmpereDeviceState::expert_uploads` with their owning `MoePlan*`;
  call `release_moe_uploads(device, plan)` / `release_stage_plan_uploads(device, stage_plan)` (declared in
  `ampere.hpp`) at plan teardown to free one plan's blobs immediately; `close_device` still frees any leftovers
  (T0 has no plan destructor hook, so T5 must call the helper for per-plan release).
- I8/F8_E4M3 expert blobs must use unit row scales: a non-null `scales`/`tensor_scale` on an expert role is refused (old-GPU MoE/CPU kernels do not apply per-expert scales), and null scales require explicit `kWeightFlagUnitScale` on the role `WeightView::flags` or `ExpertLayerView::flags`. The same guard runs in `prepare_moe` (`check_expert_view`), `ensure_expert_layer_device`, `upload_expert_blob`, `moe_run` and the kernel launcher; host tests cover gated/ungated, missing flag, explicit unit flag and refused separate scales.
- `ExpertTierHooks`: `prepare_layer` called first; if `run_missed` is set the backend routes and delegates **all**
  routed expert execution to that hook (out already holds shared/zeros, hook adds weighted contributions); otherwise
  the backend computes all experts on GPU. This is our interpretation of the underspecified T0 hook contract.
- `MoePlan.gelu`/`relu2` bools are ignored in favour of `MoePlan.act`.
- CPU expert path (`OpTable::cpu`): host pointers assumed for x/out/ids/weights; shared host engine in
  `src/backend/common/cpu_expert_engine.cpp` (grouped by expert, persistent worker pool, per-thread scratch) with
  AVX2 kernels in `cpu_expert_avx2.cpp` and `cpu_expert_rows_*.cpp` (FP32-dequantized weights, FP32 activations) and a
  scalar decoder fallback for every other `quant_math.hpp` format; activation from `CpuExpertPlan.flags` bits 0..2
  (`static_cast<uint32_t>(ActivationKind)`, 0=SwiGLU default; values > 5 refused); no clamp/softcap plan fields;
  external per-expert scales are not applied (I8/F8_E4M3 expert blobs with separate scales are refused; unit-scale flag required on MoE paths).

## GDN mixer assumptions (validate with Qwen4/Qwen35 before trusting)

`shape.inner_size = (2*h_k + h_v)*head_dim`, `n_head = h_v`, `head_dim = S`, `conv_width = 4`. State layout
`conv_state[3][channels]` (oldest first) then recurrence `state[S][h_v][S]` (`(i,h,j)`, j fastest). q/k L2 norm uses
absolute squared-norm floor `1e-6` and q is scaled by `1/sqrt(S)`; `q` head pairs with KV head `% h_k`. Gates:
`gate = softplus(a@x + dt_bias) * exp(a_log)` (a_log optional/default 1), `beta = sigmoid(b@x)`; recurrence
`dec=exp(gate); st=state*dec; ...` (per `include/basalt/models/qwen4exp/kernels/gdn.hpp` comments), closing norm
`rms_norm(o, S) * norm_w * sigmoid(z)`. `MixerPlan.gate` is used as the z projection when `MixerPlan.z` is empty.
Closing norm weight: `MixerPlan.norm_w` device FP32 pointer takes precedence when non-null; otherwise
`MixerPlan.norm` WeightPlan is used (validated/uploaded in `prepare`, must be F32/F16/BF16 flat `[head_dim]` or
`[1 x head_dim]`; quantized norm refused). These equations/layouts have not been parity-checked on hardware yet;
T5 should treat GDN as needing a parity gate.

## Model extension hook (T5/T6)

`OpTable::extension` is always installed (`extension_lookup`). Models register their T0 `ExtensionEntry` tables
without editing Ampere kernel files:

```cpp
static const basalt::backend::ExtensionEntry kMyModelExt[] = {{"my_arch", 1, &my_ops}};
basalt::backend::arch::ampere::register_extension_table(kMyModelExt, 1); // plan-time/startup
const MyOps* ops = basalt::backend::extension_for<MyOps>(device, "my_arch", 1);
```

`register_extension_table` copies/skips empty slots, treats identical duplicate registration as idempotent, refuses
conflicting abi for the same `(arch, version)`, and `register_extension` handles a single entry. Lookup is
mutex-protected (plan-time only; no per-token locks) and returns null for unknown arch/version so models fall back
to generic stage ops. `clear_extension_registry()` is intended for tests/teardown. No Qwen-specific ops are
implemented in this backend.

## Donor attribution / licenses

All borrowed code is MIT and adapted in place with attribution in file headers:
- Basalt (`jesdga95/basalt` upstream) `include/basalt/artifact/dequant.hpp` scalar decoder semantics
  and `include/basalt/models/qwen4exp/kernels/gdn.hpp` GDN equations/state layout.
- llama.cpp / ggml (`3cf03257f2`, MIT, Copyright 2023-2026 The ggml authors) block layouts via
  `src/kernels/cpu/ggml/ggml_quants.c` (`Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_*`).
- `2TimesMeta/basalt-sm86-port` `patches/basalt-sm86-upstream-main.patch` (MIT): software E2M1/E4M3/BF16 converters
  (`cvt_ampere.cuh`), plain sm86 Q8/I8 `mma.sync.m16n8k32` tile structure (`gemm_kernels.cu`), sm120a-only target
  stubbing/`*_supported` gating concepts (`capabilities.cpp`), non-cluster GDN/attention fallback concepts.
- `giocom/basalt-3060X2` branch `sm86-rtx3060` via the above patch (plain sm86 Q8/I8 kernel and GDN non-cluster
  split).
- `dunkman/Basalt-Ampere` commit `ccb4bc08f` (MIT): matching Ampere conversion guards on its sm86 branch.

## Compromises / shortcuts / known gaps (severity + cleanup plan)

See also the final report in this task's summary. Summary:

| Severity | Gap | Cleanup plan |
|---|---|---|
| High | Generic GEMM/MoE/router/attention use scalar on-the-fly block decode per element (correctness fallback, far from donor MMQ/iq_kernels speed); only Q8_0/I8 prompt `rows>=8` has a plain sm86 mma.m16n8k32 path (and decode rows still use generic warp-dot) | Port tuned sm86 kernels (MMQ/iq_kernels/native_mmvq, dp4a decode GEMV, WMMA/MMA tiles) into `kernels/` behind format/row thresholds; benchmark with full shape metadata |
| High | No GPU execution/parity has been run (port :8085 rules); all kernels compile for sm80/86 but numerical correctness vs CPU oracle, especially GDN equations, MoE expert accumulation, attention/KV, sample RNG, and NVFP4/MXFP8 software decode, is unvalidated | GPU parity suite under `tests/backend/arch/ampere/` (once GPUs free): per-op vs scalar/CPU oracle, KV roundtrip, end-to-end greedy parity, graph capture identity |
| High | Model-specific op implementations absent: verify windows (`tree_mask` refused), drafter (MTP/DFlash2/DSpark), vision GPU, Qwen4 QSA/hc/PLE sparse paths, `PromptOps` whole-loop; attention gating conventions/eps/head map are our assumptions. **Extension hook is now wired and tested** (`ext_ampere.hpp`), so T5 can register these without editing Ampere files | T5 registers model extension tables and migrates Qwen4/Qwen35; add verify/drafter ops and validate conventions against upstream |
| High | GDN mixer gate/`a_log`/state/head-mapping semantics are inferred from upstream comments, not measured; chunk recurrence is serial per row. **`MixerPlan.norm` WeightPlan handling fixed** (F32/F16/BF16 flat `[head_dim]`, `norm_w` precedence, host prepare tests) | Validate against upstream Qwen4/Qwen35 GDN parity; add conv/state/gate unit tests; optimize chunk scan (parallel scan/WMMA) |
| **Fixed** (was High) | T3/T4 codec mismatch: Ampere NVFP4/NVFP4_PLANES policy, GGUF-block/Vision/KV alignment, IQ1 Repack tier (IQ2/IQ3 Decode), and codec ownership were reconciled (T4 codec canonical; T3 profile in lockstep; host parity test over all formats/roles/KV). `install_codec` remains unused on Ampere intentionally (documented above). Load-time Repack to Q8_0 for IQ1/IQ2/IQ3 is implemented in `codec_ampere.cpp` (`resolve_weight`/`repack_weight`); scalar IQ decode runs on the host at load time and the Q8_0 device form is larger than the source IQ pack | Remaining: tuned dense IQ repack/runtime decode would need real device IQ kernels (not planned here); benchmark load-time repack and Q8_0 memory cost on hardware when :8085 frees |
| Medium | MoE expert external/per-expert tensor scales are not applied; I8/F8_E4M3 expert blobs are now guarded (separate scales refused; null scales require explicit `kWeightFlagUnitScale`; host-tested for gated/ungated prepare/ensure/upload/runtime/kernel launch), while NVFP4 tail/block-format external scales still remain unapplied; per-expert mixed type tables refused | Add per-expert scale upload/application in MoE kernels (and CPU expert path) for remaining formats; add tests with NVFP4 expert blobs |
| Low | Router status check is synchronous in eager mode (D2H + stream sync once per router/MoE call); under CUDA graph capture the host check is skipped (capture-safe) and callers inspect the persisted device status after replay | Keep eager check as a correctness gate until GPU parity/perf work; if needed make the check optional/async at step boundaries and test status inspection after capture replay |
| Medium | Expert blob upload ownership: `release_moe_uploads`/`release_stage_plan_uploads` now free per-plan uploads and clear/sanitize plan tags (host test covers no-op for externally resident plans); T0 still has no plan destructor hook, so T5 must call the helper at teardown or blobs live until `close_device` | T5 calls release helpers in plan/session teardown; consider a T0 plan-teardown callback later |
| Medium | Sampler top-k/top-p/top_ids selection is single-thread O(K*V)/O(selected*V) in `sample_general_kernel`; no grammar support; RNG splitmix64 not Philox | Parallel/radix top-k, verify callback/grammar seam, Philox or parity-checked RNG; benchmark proper shapes |
| Medium | Attention: online softmax warp-serial over context; no tree_mask; YaRN approximate; no FP8/NVFP4/K8V4/K8V5 KV. **Fixed in follow-up:** `out_gate_bias[head_dim]` and `kv.cell0_dev` honored; INT8 KV layout aligned to shared reference fp16 per-64 scales with `head_dim%64` validation; host validation test added | Add tree/verify attention path via extension; verify GPU parity on Qwen4; implement exact YaRN tables; optional k8v5 donor layout |
| Medium | CPU expert path is shared host engine with AVX2 kernels for Q4_0/Q8_0/Q4_K/IQ4_XS (scalar fallback for other formats; no AVX-512 variant yet), ignores external scales; `CpuExpertPlan.flags` activation bits honor SwiGLU/GELU/GELUApprox/ReLU2/SiLU/Identity (no clamp/softcap plan fields; invalid flags refused; host-tested); host-backed MoE stage still stages activation/routing rows device<->host per layer; Tier `run_missed` contract assumption may need adjustment | Extend AVX2/AVX-512 kernels to remaining quant formats / activation-quantized paths; add scale/softcap support; align hook semantics with T5 |
| Medium | Full `basalt` binary still not buildable (upstream region_copy/iq_kernels/Blackwell prefill blockers documented in docs/oldgpu/BUILD.md); our lib + host tests are green | T5/T2/T7 resolve remaining upstream seams; keep per-arch libs isolated until then |
| Low | Q8/I8 MMA path requires `rows >= 8`, `in_dim % 32 == 0` (otherwise generic fallback); Q8_0 global scale applied per k-block; no N-tail masking issue due to tile zero-fill but wasted work for small out_dim | Tune tile selection/thresholds on hardware; add dp4a decode GEMV for rows<8 |
| Low | `close_device`/`release_weight` CUDA frees guarded by device set/restore; `prepare` upload path assumes CUDA context is initialised and uses blocking `cudaMemcpy` at load time (not capture-safe, as intended) | Keep as load-time; add async H2D on given stream if load latency matters |
| Low | `WeightPlan.output_bf16`/`HeadPlan.output_bf16` write BF16 bits through typed pointers; `MoePlan.gelu/relu2` flags ignored; FFN clamp applies to all activations; row-scale dtype only converted on host upload (device-resident non-FP32 row scales refused) | Clarify pointer contract with T5; honor flags/activation edge cases; add device-side scale convert kernel |
| Low | `run_host_tests.sh` builds via standalone script because T1 does not glob `tests/backend/arch/**`; host tests cannot exercise CUDA kernels (only compile + scalar math + host paths) | Add CMake hook for arch tests or GPU parity harness in T8; keep script as CPU gate |
| Low | `PromptOps`, `VerifyOps`, `DrafterOps`, `VisionOps` unavailable; **extension hook now installed** (empty registry `StageId::Extension` counts available; model tables register via `ext_ampere.hpp`, host-tested) | T5 model extensions and/or T6/T7 implementations; update OpInfo matrix as they land |
