# Turing backend (`cuda-turing`, sm_75)

Fork-owned Inferrum backend for NVIDIA Turing GPUs (compute capability 7.5; primary target RTX 2070 SUPER sm_75).
Other cards (Pascal/Volta/Ampere/Ada/Blackwell) are deliberately refused: `supports_device` accepts cc 7.5 only, and
the kernel headers `#error` if device code is compiled for any arch other than sm_75.

- Library: `basalt_backend_turing` (CMake `cmake/backend_targets.cmake`; `CUDA_ARCHITECTURES 75-real`)
- Factory: `basalt::backend::arch::turing::make_backend()` (`name = "cuda-turing"`)
- Sources: `ops_turing.cpp` (descriptor/table/prepare), `codec_turing.cpp` (codec host), `stage_ops.cpp` (stage
  callbacks/scratch), `cpu_expert.cpp` (host CPU expert bridge), `capabilities.cpp` (`*_supported` gating),
  `ext_turing.hpp/.cpp` (OpTable::extension plan-time model-extension registry), `turing.hpp` (private contract),
  `quant_math.hpp` (shared scalar codec math), `kernels/*.cu|cuh` (device kernels).
- Host tests: `tests/backend/arch/turing/turing_host_test.cpp` via `tests/backend/arch/turing/run_host_tests.sh`
  (T1's CMake glob only auto-registers `tests/backend/*_test.cpp`, not this arch subdirectory).

## Turing (sm_75) instruction set — what this backend does and does not use

Present on sm_75 and used here:
- FP16 HMMA `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` (the m16n8k16-shaped interface is lowered to two
  m16n8k8 in `kernels/turing_mma.cuh`; F16 GEMM path in `gemm_kernels.cu`).
- INT8 IMMA `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32` (the m16n8k32-shaped Q8_0/I8 tile is lowered to four
  m8n8k16 in `kernels/turing_mma.cuh`).
- `__dp4a` int8 dot (Q8_0/I8 small-row GEMV path) and `__shfl_*_sync` warp shuffles for reductions.
- 64 KiB shared memory per block / SM and CUDA graph capture.

Absent on sm_75 (never used or advertised by this backend):
- **No `cp.async`** (sm_80+): shared-memory staging uses ordinary loads + `__syncthreads()`; no async copy groups.
- **No TMA/mbarrier, no thread-block clusters, no PDL** (sm_90+).
- **No sm_80 `__reduce_*_sync` intrinsics**: `warp_reduce_intrinsics_supported()` returns false; kernels use
  `__shfl_xor_sync`/`__shfl_down_sync` butterflies.
- **No m16n8k16 FP16 / m16n8k32 INT8 `mma.sync` shapes, no BF16 tensor cores, no FP8/FP4 hardware conversion or
  tensor cores** (`cvt.rn.f16x2.e2m1x2` sm_100+, `e4m3x2` sm_89+, `mul.rn.bf16x2` sm_90+). NVFP4/MXFP4/MXFP8/F8_E4M3
  are software-decoded on the fly and reported `SupportLevel::Decode`, never hardware Native.

## Build / test (CPU only, no GPU execution)

```sh
# modern: CUDA 13.0 + system g++ (sm_75/80/86 profile; turing lib compiles 75-real only)
tests/backend/arch/turing/run_host_tests.sh modern
# legacy: CUDA 12.9 + /home/shogo/opt/gcc-13-local (sm_60..86 profile; turing lib compiles 75-real only)
tests/backend/arch/turing/run_host_tests.sh legacy
```

Both configure with `/usr/bin/cmake` + Ninja into `/tmp/opencode/infero-t6-<profile>-build`, build
`basalt_backend_turing` (and `basalt_backend_ampere` for the mixed sm86+sm75 planning tests), run
`tools/backend/check_arch_coverage.py --arches 75 --forbid 60,61,70,72,80,86,89,...`, compile the host test and run
it with `device_index = -1` (no CUDA runtime calls). `cuobjdump --list-elf` shows only `sm_75` cubins in both
profiles; `cuobjdump --dump-sass` shows only `HMMA.1688.F32`, `IMMA.8816.S8.S8` and `IDP.4A.S8.S8` tensor/dot
instructions (no `LDGSTS`/TMA/cluster/REDUX). No GPU parity has been run yet (the :8085 qbench pipeline owns the GPUs).

## Op table / fallback matrix

| Op group | OpInfo available / capturable | Implementation status |
|---|---|---|
| `codec` | true / false (load-time `resolve_weight` allocates/uploads) | `supports_format` truthful levels (below), `supports_kv` F32/F16/INT8 (INT8 uses shared per-64-value fp16 scales, head_dim % 64 == 0), host upload resolve/prepare, release, load-time **Repack** to Q8_0 for scalar-only `IQ1_S/IQ1_M` via the shared T3 scalar reference codec (`repack_weight` host callback too; `IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S` decode on device via `src/backend/common/lowbit_decode.hpp`); device kernels `quantize_act` (Q8_0/Q8_1/I8/F16/BF16), `dequantize_rows`, `kv_encode/decode` |
| `attention` | true / true | generic GQA attention: q/k/v/o projections via quant GEMM (routing through Turing Q8_0/I8/F16 fast paths when shapes qualify), optional q/k RMSNorm + RoPE, KV cache write (F32/F16/INT8), online-softmax causal/sliding-window scores, Qwen4-style q\|gate output gating, output projection; decode/prompt/batch |
| `router` | true / true | warp-dot router GEMM + softmax/sigmoid/sqrt-softplus, softcap, deterministic top-k, normalize, routed_scale; `RouterPlan.route_flags` bit 0 `kRouteBiasSelectionOnly` (selection-only bias: ids=top-k(score+bias), unbiased weights/logits; default preserves legacy bias-before-score), `RouterOut.status` per row is always allocated/surfaced by router/MoE ops (null status bound into scratch, caller buffer preserved); kernel writes `kRouterStatusDegenerate` + poisoned ids=-1/weights=0 on any non-finite logit/bias/score/key, fewer than top_k finite candidates, or normalize with non-finite/zero/underflow weight sum; eager ops copy status back + sync and return Error on degenerate rows, stream capture skips the host check (capture-safe; device status persists; upstream per-expert NaN masking/1e-20 divide intentionally not mirrored) |
| `moe` | true / true | router (selection-only bias flag) + shared expert + routed experts: gated (fused/split gate_up) or **ungated up+down ReLU2** (`gated=false`), SwiGLU/GELU/ReLU2/Identity, softcaps/clamp; `kExpertLayerFlagHostBacked` / plan-level `MoePlan::tier` skip device upload and delegate routed experts to `ExpertTierHooks` or default CPU expert fallback; I8/F8_E4M3 expert blobs require unit row scales (null `scales` + explicit `kWeightFlagUnitScale` on role/layer flags; separate scales refused at prepare/upload/runtime/kernel launch) |
| `ffn` | true / true | optional pre-RMSNorm + gate/up/gate_up + activation + down + residual + optional BF16 output |
| `mixer` | true / true | Gated DeltaNet (GDN) conv1d+SiLU, q/k L2 norm, alpha/beta gates, scalar recurrence, RMS norm × sigmoid(z), out projection; **Mamba-2** (`MixerKind::Mamba`) conv1d+SiLU, FP32 grouped-B/C selective scan (dt = softplus(dt_raw+dt_bias), never clamped), gated group RMSNorm, out projection, state `[conv_hist][head][p][n]`; `step`/`chunk` both advance state in place (portable FP32 kernels; GPU parity pending) |
| `head` | true / true | optional final RMSNorm + quant GEMM logits + bias/logit_scale/softcap, BF16 output option; `logits_and_sample` fused callback left null |
| `sample` | true / true | greedy fast path; full sampler (temperature, top-k, top-p, min-p, repetition penalty, logit bias, allow_mask with **0 bit bans**, deterministic splitmix64 RNG, optional top_ids); grammar refused |
| `cpu` (CPU experts) | true / false (host blocking) | shared host engine over host pack blobs (grouped by expert, persistent pool; AVX2 Q4_0/Q8_0/Q4_K/IQ4_XS kernels + scalar fallback for all `quant_math.hpp` formats); activation from `CpuExpertPlan.flags` bits 0..2 |
| `prompt` (whole layer loop) | false | not provided; models drive per-stage `prompt` calls; `prepare` refuses a populated prompt plan |
| `verify` | false | model-specific verify/window extension (T5) not implemented; attention `tree_mask` refuses; `prepare` refuses a verify plan |
| `drafter` | false | MTP/DFlash2/DSpark extension (T5/T6 ext) not implemented; `prepare` refuses a drafter plan |
| `vision` | false | use CPU vision; GPU vision tower not implemented; `prepare` refuses a vision plan |
| `extension` | hook installed (empty registry returns null) | `OpTable::extension = extension_lookup`; `ext_turing.hpp` provides plan-time `register_extension` / `register_extension_table` / `clear_extension_registry` mirroring `ext_ampere.hpp` (thread-safe, idempotent/conflict-checked). No model extensions are registered in this backend yet; unknown arch/version returns null so models use the generic stage ops |
| `*_supported` gating | host helpers | `fp4_dense_supported`, `moe_fp4_supported`, `mxfp8_prompt_supported`, `hc_fp8_mix_supported`, `dense_tc_supported`, `hc_fused_supported`, `qsa_block_scores_bf16_ready`, `cluster_kernels_supported`, `warp_reduce_intrinsics_supported`, `cp_async_supported`, `bf16_tensor_supported`, `fp8_tensor_supported`, `fp4_tensor_supported` all return false; `q8_i8_mma_supported`, `hmma_f16_supported`, `dp4a_supported` return true only for cc 7.5 |

`prepare_stage_plan` (`Backend::prepare`) validates every populated stage plan's weight formats/shapes, uploads
host-backed weights, sets plan tags, and calls `warm_kernels` (queries the compiled sentinel kernel image with
`cudaFuncGetAttributes` before graph capture; no launch/allocation inside capture). It is host-safe when
`DeviceCaps::device_index < 0`. `release_moe_uploads(device, moe_plan)` / `release_stage_plan_uploads(device,
stage_plan)` free expert blobs uploaded for one plan at teardown (externally device-resident plans are left untouched);
`close_device` remains the fallback that frees remaining uploads.

## Format support (honest Native vs software Decode)

- **Native**: `F32`, `F16`, `BF16` (element kernels; F16 also has the m16n8k8 HMMA prompt path for `rows >= 8`),
  `I8` and `Q8_0` (m8n8k16 IMMA prompt path for `rows >= 8` and `in_dim % 32 == 0`; dp4a GEMV for `rows < 8`).
- **Decode** (software on-the-fly decode fallback; `FormPolicy::allow_decode` required): `F8_E4M3`, `Q4_0`, `Q4_1`,
  `Q5_0`, `Q5_1`, `Q2_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `NVFP4`, `MXFP4`, `MXFP8`.
  These are consumed by the generic warp-dot GEMM / per-expert / router kernels, which decode quant blocks per element
  on the fly (correctness-first scalar decode, not a tuned fused kernel). NVFP4/MXFP4/MXFP8/F8_E4M3 are purely software
  decode; none is hardware-native on sm_75 (no FP8/FP4 tensor cores or conversion instructions, no BF16 tensor cores).
- **Repack** (`FormPolicy::allow_repack` required): scalar-only `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`,
  `IQ3_XXS`, `IQ3_S`. `resolve_weight` uses the shared T3 exact scalar reference decoder (`codec::repack_to_host`)
  to repack to Q8_0 at load time and uploads the Q8_0 device form; `repack_weight` exposes the same host repack
  callback. Without `allow_repack` these are refused. They have **no device decoder** and are never Native/Decode.
- **None**: `TQ1/TQ2`, `Q1_0`, `Q8P`, `NVFP4_PLANES`, `EXL3*`, `STQ_PAIR1*`, `Q8_1`/`Q8_K` (activation helper
  formats; our `quantize_act` still produces Q8_1), Unknown, and all quantized formats for `Norm`/`Vision`.

T3 codec policy alignment: `src/backend/common/codec/profile.cpp` mirrors the truthful old-GPU codec matrices exactly,
so the shared T3 policy and `codec_turing.cpp` agree for every format, role and KV format on sm75 with no exceptions:
elements + `Q8_0`/`I8` Native, every other supported quantized format Decode (software), scalar-only IQ1
Repack (load-time Q8_0), `NVFP4_PLANES` None, `Norm` float-only, `Vision` None, activation-only/unsupported None,
KV F32/F16/INT8 only. The host test enforces this exact matrix equality (all roles × formats, plus KV). The
backend-local codec remains the canonical Turing path; Ampere/Turing `resolve_weight` implements `FormAction::Repack`
(load-time upload), so C7 `resolve_weight_ex` with the default target routes through it, while an explicit
`FormRequestEx::repack_target` override returns the common scalar host repack plan. `hmma_f16_supported` and
`dp4a_supported` are Turing-specific fast-path predicates layered on top of the same Native/Decode levels.

Weight conventions: `WeightView.flags` bits 0..1 use the shared T3 scale-dtype convention (0 FP32, 1 BF16, 2 FP16)
for I8/F8 row scales; host upload converts BF16/FP16 row scales to device FP32. Backend-private flags live in high
bits (`kWeightFlag* = 1<<16..`, documented in `turing.hpp`; bit 20 `kWeightFlagUnitScale` is an explicit opt-in
for unit row scales on I8/F8_E4M3 weights with null `scales`; `prepare`/stage ops refuse missing row scales
otherwise). `WeightView.flags & kWeightFlagDeviceResident` (bit 16)
means pointers are already device memory; otherwise `resolve_weight`/`prepare` uploads one device allocation
(`plan.repacked`, freed by `release_weight`). `NVFP4`/block tensor scales are uploaded as a device FP32 scalar and
applied by the generic GEMM/router paths.

## Scratch contracts (caller-supplied `Scratch`)

`Scratch` must be device memory; `*_scratch_bytes` helpers in `turing.hpp` / `stage_ops.cpp` return the exact bytes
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
  `[q(head_dim) | gate(head_dim)]` contiguous; output is `attn * sigmoid(gate + out_gate_bias[d])` before the o
  projection (`out_gate_bias` is an optional device `[head_dim]` tensor).
- Query head → KV head: `h / (n_head / n_kv)` when divisible, else `h % n_kv` (documented in `turing.hpp`; the T0
  shape has no head-map field).
- KV cache: F32/F16/INT8 only, slot = `(capacity>0 ? (c0 + pos) % capacity : c0 + pos)` where `c0` is
  `*kv.cell0_dev` when non-null (captured windows), else `kv.cell0`; far split when `pos >= kv.far.from`. INT8 uses
  the shared T3/T4b layout: little-endian fp16 amax/127 scales, one per 64 values, in `k_scales`/`v_scales` at byte
  offset `((slot*n_kv + kv_head) * (head_dim/64) + dim/64) * 2`; `head_dim % 64 == 0` and non-null scale buffers are
  required (including far scale buffers when a far split is active). `pos_dev` supported. `tree_mask` and codec
  k8v5/nvfp4 refused.
- `q_norm`/`k_norm` assumed direct RMSNorm weights (no +1 offset), eps = 1e-6.
- RoPE implements `(i, i+rot_dim/2)` pair rotation with None/Linear/Dynamic and a simplified YaRN dim-ramp
  (`beta_fast`/`beta_slow`-style approximation; not verified bit-identical to upstream YaRN).
- Attention scores use online softmax in a per-(row,head) warp; long-context decode is serial over positions
  (correct but not a tuned attention kernel; QSA sparse/indexer paths are model extensions, not in this generic op).

## MoE / CPU expert conventions

- Expert blob per expert: fused `gate_up` rows `[gate n_ff | up n_ff] × n_embd`, or split gate/up `n_ff × n_embd`,
  down `n_embd × n_ff`; per-expert byte stride `ExpertLayerView.*_expert_stride` (0 derives from geometry). Expert
  views must have per-expert `rows/cols` populated in `prepare`. Non-uniform per-expert STQ/EXL3 type tables are
  refused. Host-blob uploads are tracked as `ExpertUpload{ptr, owner}` in `TuringDeviceState::expert_uploads` and
  marked with `kMoePlanUploaded`; `release_moe_uploads(device, plan)` /
  `release_stage_plan_uploads(device, stage_plan)` free one plan's blobs at teardown (externally device-resident
  plans are left untouched), and `close_device` remains the fallback (`MoePlan` has no ownership field in the T0 API).
- I8/F8_E4M3 expert blobs must use unit row scales: a non-null `scales`/`tensor_scale` on an expert role is refused (old-GPU MoE/CPU kernels do not apply per-expert scales), and null scales require explicit `kWeightFlagUnitScale` on the role `WeightView::flags` or `ExpertLayerView::flags`. The same guard runs in `prepare_moe` (`check_expert_view`), `ensure_expert_layer_device`, `upload_expert_blob`, `moe_run` and the kernel launcher; host tests cover gated/ungated, missing flag, explicit unit flag and refused separate scales.
- `ExpertTierHooks`: `prepare_layer` called first; if `run_missed` is set the backend routes and delegates **all**
  routed expert execution to that hook (out already holds shared/zeros, hook adds weighted contributions); otherwise
  the backend computes all experts on GPU. This is our interpretation of the underspecified T0 hook contract.
- `MoePlan.gelu`/`relu2` bools are ignored in favour of `MoePlan.act`.
- CPU expert path (`OpTable::cpu`): host pointers assumed for x/out/ids/weights; shared host engine in
  `src/backend/common/cpu_expert_engine.cpp` (grouped by expert, persistent worker pool, per-thread scratch) with
  AVX2 Q4_0/Q8_0/Q4_K/IQ4_XS kernels in `cpu_expert_avx2.cpp` and a scalar decoder fallback for every other
  `quant_math.hpp` format; activation from `CpuExpertPlan.flags` bits 0..2 (`static_cast<uint32_t>(ActivationKind)`,
  0 = SwiGLU default; GELU/GELUApprox/ReLU2/SiLU/Identity supported, values > 5 refused); external per-expert scales
  are not applied (I8/F8_E4M3 expert blobs with separate scales are refused; unit-scale flag required on MoE paths).

## GDN mixer assumptions (validate with Qwen4/Qwen35 before trusting)

`shape.inner_size = (2*h_k + h_v)*head_dim`, `n_head = h_v`, `head_dim = S`, `conv_width = 4`. State layout
`conv_state[3][channels]` (oldest first) then recurrence `state[S][h_v][S]` (`(i,h,j)`, j fastest). q/k L2 norm uses
absolute squared-norm floor `1e-6` and q is scaled by `1/sqrt(S)`; `q` head pairs with KV head `% h_k`. Gates:
`gate = softplus(a@x + dt_bias) * exp(a_log)` (a_log optional/default 1), `beta = sigmoid(b@x)`; recurrence
`dec=exp(gate); st=state*dec; ...` (per `include/basalt/models/qwen4exp/kernels/gdn.hpp` comments), closing norm
`rms_norm(o, S) * norm * sigmoid(z)`. `MixerPlan.gate` is used as the z projection when `MixerPlan.z` is empty.
`MixerPlan.norm` WeightPlan is honored when `norm_w == nullptr`: F32/F16/BF16 flat `[head_dim]` or `[1 x head_dim]`
(prepared/uploaded by `prepare_mixer`; `norm_w` fp32 device pointer takes precedence; quantized norm formats refused).
These equations/layouts have not been parity-checked on hardware yet; T5 should treat GDN as needing a parity gate.

## Turing MMA lowering helpers (`kernels/turing_mma.cuh`)

- `tur_mma_s8_m8n8k16` / `tur_mma_s8_m16n8k32`: native m8n8k16 IMMA and its four-call lowering of the sm_80
  m16n8k32-shaped fragment (`d_low = a0*b0 + a2*b1`, `d_high = a1*b0 + a3*b1`).
- `tur_mma_f16_m16n8k8` / `tur_mma_f16_m16n8k16`: native m16n8k8 HMMA and its two-call lowering of the sm_80
  m16n8k16-shaped fragment.
- `tur_warp_sum_add`: shfl butterfly sum (sm_75 has no `__reduce_add_sync`).
The host test emulates the fragment layouts and lowering calls against naive matmul (`test_turing_mma_lowering_host`);
actual PTX instruction encodings/SASS are verified to be sm_75-only via `cuobjdump`, but GPU numerical parity is
still pending.

## Donor attribution / licenses

All borrowed code is MIT and adapted in place with attribution in file headers:
- Basalt (`jesdga95/basalt` upstream `inferometer` base, MIT) `include/basalt/artifact/dequant.hpp` scalar decoder
  semantics and `include/basalt/models/qwen4exp/kernels/gdn.hpp` GDN equations/state layout.
- llama.cpp / ggml (`3cf03257f2`, MIT, Copyright 2023-2026 The ggml authors) block layouts via
  `src/kernels/cpu/ggml/ggml_quants.c` (`Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_*`).
- `jackhax/basalt` PR #2991 branches `pr1-turing-decode` / `pr2-turing-prompt` (`include/basalt/kernels/turing_mma.cuh`,
  `src/prefill/mmq/mma.cuh`, MIT; same lineage as Basalt): sm_75 `m8n8k16` IMMA lowering of m16n8k32, `m16n8k8`
  HMMA lowering of m16n8k16, shfl warp reduction. Also credits llama.cpp `ggml-cuda/mma.cuh` Turing branch.
- `Wixely/Basalt-Turing` (Sandstone, MIT): `include/basalt/kernels/half_mma.cuh` / `turing_warp.cuh` /
  `shared_copy.cuh` / `turing_tile.cuh` lowering and warp-reduction patterns (reviewed; our generic kernels keep
  synchronous staging and use the same helper forms). Sandstone's tuned Turing kernels (`turing/*.cu`) are documented
  as future extension donors, not copied into the generic stage ops.
- `2TimesMeta/basalt-sm86-port` `patches/basalt-sm86-upstream-main.patch` (MIT): software E2M1/E4M3/BF16 converters
  and the plain Q8/I8 MMA tile structure (adapted to Turing lowering).
- `giocom/basalt-3060X2` branch `sm86-rtx3060` via the above patch (plain Q8/I8 kernel and GDN non-cluster split).
- `dunkman/Basalt-Ampere` commit `ccb4bc08f` (MIT): matching software conversion guards (adapted from Ampere).
- `hicaonmb/basalt-turing` (sm_75 TP2 engine): reviewed for sm_75 kernel patterns; no code copied into this backend.

## Compromises / shortcuts / known gaps (severity + cleanup plan)

| Severity | Gap | Cleanup plan |
|---|---|---|
| High | No GPU execution/parity has been run (port :8085 rules); all kernels compile for sm_75 and show only HMMA/IMMA/dp4a tensor instructions, but numerical correctness vs CPU oracle (especially the Turing IMMA/HMMA/dp4a lowering tiles, GDN equations, attention/KV incl. the T4b-aligned per-64 INT8 fp16 scale layout, MoE accumulation, sample RNG, NVFP4/MXFP8 software decode, mixer norm plan, CPU activation flags) is unvalidated | GPU parity suite under `tests/backend/arch/turing/` (once GPUs free): per-op vs scalar/CPU oracle, KV roundtrip, end-to-end greedy parity, graph capture identity; compute-sanitizer check |
| High | Performance fallback: most formats use scalar on-the-fly decode inside warp-dot GEMM/MoE/router/attention; only Q8_0/I8 `rows>=8` has the lowered m8n8k16 IMMA tile, Q8_0/I8 `rows<8` has the dp4a GEMV, and F16 `rows>=8` has the lowered m16n8k8 HMMA tile; no tuned Turing MMQ/iq_kernels/native_mmvq/Sandstone tiles, no ldmatrix/register double-buffering/software prefetch; attention/GDN/router/sampler loops are serial per row/head | Port tuned sm_75 kernels behind format/row thresholds (Sandstone/turing-PR MMQ, Turing MoE/attention/GDN extensions), benchmark with required metadata |
| High | Model extensions absent: `prompt`/`verify`/`drafter`/`vision` unavailable, no Qwen4 QSA/hc/PLE sparse paths, tree verify, MTP/DFlash2/DSpark, GPU vision; extension hook is installed (`ext_turing.hpp`) but no model extension is registered; prepare refuses populated stage plans for those ops | T5 defines model extension ABIs and migrates Qwen4/Qwen35; register extensions through `ext_turing.hpp` and add verify/drafter/vision extensions or maintain clear refusals |
| Medium | T3 shared policy (`profile.cpp`) now matches `codec_turing.cpp` exactly including the IQ1 Repack tier (IQ2/IQ3 Decode) (host test asserts full matrix + KV equality), but Turing still ships its own backend-local codec implementation (duplicate policy logic); load-time Repack to Q8_0 for IQ1/IQ2/IQ3 is implemented in `resolve_weight`/`repack_weight` with scalar host decode and a larger Q8_0 device form | Keep the exact-policy host test as a gate until T4b/T6/T7 converge on one codec implementation; benchmark load-time repack and device IQ decode only if a real need appears |
| High | GDN mixer gate/`a_log`/state/head-mapping, attention q/k-norm eps/head map, MoE tier hook semantics and YaRN are inferred from upstream source, not runtime-validated | Validate against upstream Qwen4/Qwen35 parity on sm75; add unit tests for conv/state/gate; exact YaRN tables |
| Medium | MoE expert external/per-expert tensor scales are not applied; I8/F8_E4M3 expert blobs are now guarded (separate scales refused; null scales require explicit `kWeightFlagUnitScale`; host-tested for gated/ungated prepare/ensure/upload/runtime/kernel launch), while NVFP4 tail/block-format external scales still remain unapplied; per-expert mixed type tables refused | Add per-expert scale upload/application in MoE kernels (and CPU expert path) for remaining formats; add tests with NVFP4 expert blobs |
| Low | Router status check is synchronous in eager mode (D2H + stream sync once per router/MoE call); under CUDA graph capture the host check is skipped (capture-safe) and callers inspect the persisted device status after replay | Keep eager check as a correctness gate until GPU parity/perf work; if needed make the check optional/async at step boundaries and test status inspection after capture replay |
| Medium | Expert blob uploads now have per-plan teardown helpers (`release_moe_uploads` / `release_stage_plan_uploads`, `kMoePlanUploaded`), but T0 has no automatic lifecycle hook, so a driver that never calls them still holds uploads until `close_device` | T5 calls the helper on plan teardown; add an automatic T0 lifecycle hook if the API grows one |
| Medium | Sampler top-k/top-p/top_ids selection is single-thread O(K*V)/O(selected*V); no grammar support; RNG splitmix64 not Philox | Parallel/radix top-k, grammar seam, Philox or parity-checked RNG; benchmark proper shapes |
| Medium | Attention: online softmax warp-serial over context; no tree_mask; no FP8/NVFP4/K8V4/K8V5 KV; Turing attention uses no tensor cores | Add tree/verify attention path + extension; validate conv parity; optional k8v5; port Sandstone Turing attention/GDN kernels as extensions |
| Medium | CPU expert path is shared host engine with AVX2 kernels for Q4_0/Q8_0/Q4_K/IQ4_XS (scalar fallback for other formats; no AVX-512 variant yet), ignores external scales; activation flags bits 0..2 are honored but clamp/softcap are not in the plan; host-backed MoE stage still stages activation/routing rows device<->host per layer; Tier `run_missed` contract assumption may need adjustment | Extend AVX2/AVX-512 kernels to remaining formats; add scale/softcap support; align hook semantics with T5 |
| Medium | Full `basalt` binary still not buildable on legacy profile (upstream region_copy/iq_kernels/Blackwell prefill blockers documented in docs/oldgpu/BUILD.md; owned by buildfix/T7/T8); our lib + host tests are green | T5/T2/T7/buildfix resolve remaining upstream seams; keep per-arch libs isolated until then |
| Medium | Q8/I8 MMA path requires `rows >= 8`, `in_dim % 32 == 0`; F16 HMMA requires `rows >= 8`, `in_dim % 16 == 0`; dp4a GEMV requires `rows < 8`, `in_dim % 32 == 0`; outside those the generic warp-dot fallback runs. Q8/I8 paths quantize activations to int8 per 32-value block (~0.4% error vs exact fp32 dot, same rule as the sm86 donor tile); F16 HMMA clamps activations to ±65504 | Tune thresholds/tiles on hardware; consider fused datatype paths and exactness gates; document packed-activation error in quality notes |
| Low | Turing host structure duplicates T4 Ampere host/scalar math (`turing.hpp`, `quant_math.hpp`, `stage_ops.cpp`) in its own namespace to keep strict per-arch isolation | Extract shared host scalar codec/scratch/upload helpers into `src/backend/common/` once T0 API stabilizes; keep arch namespaces for device code |
| Low | `run_host_tests.sh` builds via standalone script because T1 does not glob `tests/backend/arch/**`; host tests cannot exercise CUDA device kernels (compile + scalar math + host lowering emulation only) | Add CMake hook for arch tests and GPU parity harness in T8; keep script as CPU gate |
| Low | `close_device`/`release_weight` CUDA frees guarded by device set/restore; `prepare` upload path assumes CUDA context is initialised and uses blocking `cudaMemcpy` at load time (not capture-safe, as intended) | Keep as load-time; add async H2D on given stream if load latency matters |
| Low | `WeightPlan.output_bf16`/`HeadPlan.output_bf16` write BF16 bits through typed pointers; `MoePlan.gelu/relu2` flags ignored; FFN clamp applies to all activations; row-scale dtype only converted on host upload (device-resident non-FP32 row scales refused) | Clarify pointer contract with T5; honor flags/activation edge cases; add device-side scale convert kernel |
| Low | Mixed sm86+sm75 support is host-planned only (per-card `Device`/`OpTable`, `plan_multi_device` non-homogeneous, `select_backend_from`; host test covers turing+ampere picks/planning); mixed-arch GPU execution (peer expert tier / split layers) is not implemented in the backend and cross-arch numerics are not expected to be bitwise identical. T4b contracts (INT8 KV per-64 fp16 scales, mixer norm, CPU flags, extension hook, upload release) are mirrored here, but the two kernels implement them independently with no cross-arch GPU parity yet | T5/T8 model tiering + split integration use each card's backend; test mixed peer/split on hardware with tolerance/token-agreement gates; keep homogeneous-only tensor/TP mode; cross-arch parity test for KV codec layout |
| Low | Device headers `#error` on any `__CUDA_ARCH__ != 750`; the library must always be built with `CUDA_ARCHITECTURES 75-real` (T1 CMake already does) | Keep per-family arch lists; if sm75 code ever needs sharing, move the shared pieces to headers with explicit lowering selection |
