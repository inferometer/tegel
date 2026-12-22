# Inferrum backend T0 drafter / ZHA API (D0)

This note documents the T0 host boundary additions for D0 (API-only: no kernels, model config or
backend arch wiring). Stage ABI version is `kStageApiVersion = 2`; the appended fields/values keep
default initialization of existing `DrafterOps`/`DrafterPlan` code source-compatible.

## Drafter kinds, capabilities and arms

`include/basalt/backend/stages/drafter.hpp`:

- `DrafterKind` covers every upstream arm. Existing values are preserved
  (`Mtp=0`, `DFlash2=1`, `DSpark=2`, `Lookup=3`, `Custom=4`); appended arms are
  `DMTp=5`, `DFly2=6`, `UBTree=7`, `Assistant=8`, `NextN=9`, `Composite=10`.
  `drafter_kind_name()` / `drafter_kind_from_name()` roundtrip canonical lowercase names
  (`mtp`, `dflash2`, `dspark`, `lookup`, `custom`, `dmtp`, `dfly2`, `ubtree`, `assistant`,
  `nextn`, `composite`); `drafter_kind_bit()`/`drafter_kind_valid()` expose mask helpers.
- `DrafterCaps` is a POD capability descriptor with default refusal (no kinds, `max_window=0`,
  all optional flags false):
  - explicit `supported_kinds` bitmask, `max_window`, `max_draft`;
  - `tap_layers` (bit L = target layer L, layers 0..63; helpers `drafter_caps_has_tap`);
  - `verify_req` bits (`DrafterVerifyReq`: target window, tree mask, target taps, rollback,
    per-row positions);
  - exactness flags `exact_greedy` / `exact_sampled`, plus `multi_layer`, `multi_slot`,
    `tree_verify`, `draft_vocab`, `host_only`, `deterministic`.
- `DrafterArmDesc` describes one offered arm (`kind`, selector `name`, required `pack_section`,
  its `DrafterCaps`, `available`, `is_default`, model `flags`). `drafter_arm_name()` falls back
  to the canonical kind name when `name == nullptr`.
- `DrafterOps::caps` is an optional plan-time (host-only, never per-token) capability callback
  appended after the legacy plan/step/batch_step/commit callbacks. Legacy/fake backends leave it
  null; `device_drafter_caps(Device&)` then returns empty caps. Real old-GPU backends keep their
  drafter `info.available = false` and null callbacks until a model extension implements one.
- `DrafterSelectPolicy` (`allow_lossy = false`, `require_multi_slot = false`) and
  `drafter_arm_check()` / `drafter_select_arm()` validate an explicit request or pick an
  eligible default/first arm. Selection refuses (with an actionable message and cleared
  `DrafterSelection`): unknown or unavailable arms, kinds not advertised by the backend, zero/
  overflowing windows or draft counts, missing target tap layers, missing verify features,
  tree/multi-slot/draft-vocab requirements, and lossy arms unless `allow_lossy` is set.

### What stays model-extension owned

Generic T0 only carries the enum/names, capability and arm descriptors, selection/refusal policy,
and the legacy simple `DrafterOps`/`DrafterPlan`/`DrafterArgs` contract. Complex drafters stay
model-owned extensions via `include/basalt/models/<model>/backend_ext.hpp` (POD function-pointer
structs registered through `OpTable::extension`; see `include/basalt/backend/ext.hpp`):

- per-pack weight sections, multiple drafter layers, conv/selector/head/top-k weights and draft
  vocabulary maps;
- target hidden-state taps (`tap_layers`), per-layer KV rings/state, per-slot state handles,
  checkpoint/restore and captured-graph preparation/warmup;
- branching tree state/masks (UBTree), rollback semantics, verification requirements
  (`verify_req`) and target verify-window integration;
- composite/cascade sequencing (e.g. DMTp = MTP first token + block drafter behind it).

Host suffix lookup (`DrafterKind::Lookup`, `host_only=true`) is the only host-owned arm and needs
no GPU kernels. Model adapter pack-section detection and arm-list population are D2 work.

## KV format ZHA

`include/basalt/backend/types.hpp`:

- `KvFormat::Zha` is appended after `KvFormat::K8V5` (value 7; existing values preserved).
  `kv_format_name(KvFormat::Zha)` is `"zha"` and `kv_format_from_name("zha")` roundtrips.
- Parsing is never acceptance. `KvFormatCaps` defaults to empty (refuses every format);
  `KvFormatCaps::legacy()` advertises only `F32`/`F16`/`INT8` and explicitly omits opt-in ZHA;
  `advertise()`/`withdraw()`/`supports()` manage explicit bits. `kv_format_from_name_advertised()`
  returns nullopt unless the caps advertise the parsed format. `kv_format_is_opt_in()` marks Zha.
- `CodecProfile::kv_formats` defaults to legacy; `codec::supports_kv()` consults it. Generic old-GPU
  profiles and arch codecs refuse Zha; a model/backend must explicitly advertise Zha through
  `KvFormatCaps`/`CodecProfile::kv_formats` or its `CodecOps::supports_kv` callback (and the model's
  `kv_formats()` list) before it is usable. `device_kv_format_caps(Device&)` queries only formats
  the backend explicitly advertises. The scalar KV reference path refuses Zha clearly.
- ZHA extension API is implemented in `include/basalt/backend/stages/zha.hpp` +
  `src/backend/common/zha/` (`ZhaOps` v1, `ZhaCache`/`ZhaLayer`/`ZhaQuery`, `zha::ops()`,
  `zha::extension_entry()` for model-architecture registration through the per-arch registries).
  It ships mapped pinned INT8 leaves (Inkling `ink=true` row `heads*144`, Muse `ink=false` row
  `round_up(heads*132,16)`), summary step formulas, `attend`/`rebuild` kernels compiled for all
  old-GPU profile arches, explicit `Result` errors (rows 1..8192, config/bind/query checks) and
  capability flags (opt-in lossy, single GPU/session/slot, spec 0, caller prompt chunking, plus
  runtime-only `Portable`/`Available`/`MappedHostSupported` set only when mapped host+UVA are
  supported on the probed card; `base_caps()` never claims them). Safety rules: active CUDA device
  must match the allocation device; one stream per cache (second stream explicitly refused,
  concurrent same-stream calls serialized); device `pos` readback validates bounds/contiguity
  before launch (stream-synchronizing; graph capture unsupported); `ZhaLayer::owner_generation`
  makes `ZhaOps::attend` refuse stale/foreign/modified layers after release; `release()`
  synchronizes the allocation device before freeing. Host test `backend_zha_test` and GPU test
  `inferrum_zha_gpu_test` exist; details, exact memory/PCIe formulas, validation results, API
  additions and Z2-Z6 remaining work are in [ZHA.md](ZHA.md). Model adapters are not wired yet; no
  generic codec/attention path accepts `--kv zha` today.

## Tests

`tests/backend/backend_caps_test.cpp`, `backend_codec_test.cpp`, and
`backend_drafter_test.cpp` cover all kind/name roundtrips, numeric preservation, caps/arm
selection and refusal edge cases, default/unavailable backends, ZHA roundtrip and explicit
capability refusal. `tests/backend/run_host_tests.sh` includes the new drafter test.

## Follow-ups (D2-D7)

- D2 model adapters: pack-section detection, arm descriptor population, `auto`/explicit selection
  via the helpers, logs/refusal messages, flag schema consistency.
- D3 host suffix lookup integration across old backends and greedy identity/speed gates.
- D4 verify/tap contract and capture-safe warmup for model verify extensions.
- D5 first neural arm (MTP for Mistral5/Qwen4/Qwen35moe or dense fallback) as a model extension.
- D6 block drafters DFlash2/DMTp/DSpark with per-arm parity/memory/bench gates; multi-arm only when
  memory allows. D7 CI/docs/support matrix and benchmark metadata gates.
- ZHA: Z1 extension/API/layout/kernels and synthetic GPU tests are done (`stages/zha.hpp`,
  `src/backend/common/zha/`, `tests/backend/zha_test.cpp`, `zha_gpu_test.cu`, `docs/oldgpu/ZHA.md`);
  remaining Z2-Z6 are Inkling/Muse model wiring, flags/conversion docs, accuracy and speed gates.

## Old-GPU T4/T6/T7 stage additions: ungated ReLU2, Mamba-2 mixer, ExpertTier/CPU spill

These additions are implemented identically across the four old-GPU backends
(`src/backend/arch/{ampere,turing,pascal,volta}/`, API version `kStageApiVersion = 2`).
All fields are appended/default-initialized so existing plans keep their old behaviour.

### Gated vs ungated experts and shared experts (`stages/moe.hpp`)

- `ExpertLayerView::gated` (default `true`) and `MoePlan::gated` (default `true`) select the
  routed expert layout. `gated = true` needs `gate_up` (fused `[2*n_ff][n_embd]`) or
  `gate` + `up` plus `down`; `gated = false` needs only `up` + `down` (gate/gate_up must be
  null). `prepare_moe` synchronises both gated flags (either set false selects ungated), validates
  `up`/`down` shapes, and requires an ungated-capable activation (`ReLU2` = `relu(up)^2`, also
  `GELU`, `GELUApprox`, `SiLU`, `Identity`; `SwiGLU` is refused ungated). Gated models keep
  `relu(g)^2 * up` and all existing SwiGLU/GELU paths unchanged. `MoePlan.relu2`/`gelu` legacy
  flags are honoured only when `MoePlan.act` is left at its default `SwiGLU` (conflict refused).
- `SharedExpertPlan::gated` (default `true`) now has real ungated semantics: `gated=false`
  requires `up` + `down` and no gate, activation from `SharedExpertPlan::act` (ReLU2 for
  Nemotron-H); `gated=true` keeps gate+up+down.
- Per-role expert strides: `ExpertLayerView::gate_expert_stride` and `up_expert_stride` were
  added next to `gate_up_expert_stride`/`down_expert_stride` (0 = rows*row_bytes) for split and
  `[up | down]` concatenated per-expert blobs. Mixed up/down formats are supported; non-uniform
  per-expert type tables (STQ/EXL3) remain refused with a clear error.
- `FfnPlan` also accepts gate-less `up` + `down` with an ungated activation (`prepare_ffn`
  backend_tag 2) for the dense `-` layers of dense `nemotron_h` models.
- Device kernels: MoE ungated path skips the gate matrix and applies the single-input
  activation; `launch_activation` gained `ungated` mode used by shared/ungated FFN; the CPU
  expert plan (`stages/cpu.hpp`) gained `gate_weights/up_weights/gate_expert_stride/
  up_expert_stride/gated` and runs ungated ReLU2 plus split gated layouts on host.

### Router selection-only bias checks

`kRouteBiasSelectionOnly` was already implemented in all four router kernels and host refs
(`amp_route_topk` etc). Host tests additionally pin sigmoid gate + normalize=false + routed_scale
(weights are the unbiased gate scores × scale, not normalised) and selection-only ids.

### Mamba-2 mixer (`stages/mixer.hpp`)

- `MixerShape` gained `group_count` (G) and `time_step_rank` (0 => `n_head`; backends require
  per-head dt, i.e. `time_step_rank == n_head`). `conv_width` is the depthwise conv kernel width
  from arch (1..8; Cascade 3 = 4), `state_size` N (<= 256 in the portable kernel),
  `inner_size = n_head * head_dim`.
- `MixerPlan` gained `conv_bias`, `ssm_a` (raw GGUF `ssm_a` = A = -exp(A_log)), `ssm_d`,
  `ssm_norm` (device FP32 `[inner_size]` group-major), `norm_eps` (> 0 required) and inherits
  `flags`. `kMixerFlagNoDtClamp` (bit 0) records the hard guarantee that Mamba-2 `dt =
  softplus(dt_raw + dt_bias)` is NEVER clamped at a time_step_min floor (prepare always sets
  it; backends never clamp; host test checks dt(-10) = 4.54e-5 and dt(-20) ~ 2.06e-9).
- Weight semantics (layout matches GGUF bytes directly, no transpose for conv/norm):
  `qkv` = ssm_in `[in_proj_width][n_embd]` with rows `z | xBC | dt` widths
  `[inner_size, conv_dim, n_head]` where `conv_dim = inner_size + 2*group_count*state_size`;
  `conv` = ssm_conv1d `[conv_dim][conv_width]` (tap 0 oldest .. tap K-1 current, row-major
  channel × taps); `out` = ssm_out `[n_embd][inner_size]`; `dt_bias`/`ssm_a`/`ssm_d` device
  FP32 `[n_head]`; `conv_bias` optional device FP32 `[conv_dim]`; `ssm_norm` flattened
  `[inner_size]` group-major (or `norm` WeightPlan F32/F16/BF16 flat fallback).
- State layout (FP32, zero-initialised before first use): `(conv_width-1)*conv_dim` conv history
  rows oldest-first followed by `n_head*head_dim*state_size` scan state `[head][p][n]`;
  `state_bytes = total*4` (Cascade 3: 2,170,880 bytes/layer). `step` and `chunk` both execute
  the same portable FP32 kernels (in_proj GEMM, causality/depthwise conv+SiLU, per-head scan
  with grouped B/C, gated group RMSNorm (gate silu(z) before norm), out GEMM) and advance the
  state in place; rollback/snapshot is the model/session's job (MixerOps has no commit callback).
- Unsupported shapes refuse before launch: `time_step_rank != n_head`, `group_count` not dividing
  `n_head`, `state_size > 256`, `conv_width` outside 1..8, missing vectors/norm, `norm_eps <= 0`,
  unknown flags, wrong weight shapes, unknown mixer kinds. OpInfo stays available+capturable.
- Host coverage: each arch host test includes a Python-float64-derived fixture oracle
  (`tests/backend/arch/mamba_test_common.hpp`) covering conv/history, scan/state, gated norm and
  out projection, plus the Cascade-3 geometry/state-size prepare case and pre-launch step/chunk
  dispatch checks. No GPU execution/parity has been run (port :8085 owns the GPUs).

### ExpertTier / CPU spill (`stages/moe.hpp`, `stages/cpu.hpp`)

- `ExpertLayerView.flags` bit `kExpertLayerFlagHostBacked` (low generic bit 0) declares routed
  expert blobs as host pack memory. `MoePlan::tier` is an optional plan-level `ExpertTierHooks`
  pointer (per-call `MoeDecodeArgs.tier`/`MoePromptArgs.tier` still overrides it at run time).
- `prepare_moe` / `ensure_expert_layer_device` validate geometry/formats/per-expert type tables
  but skip device upload and set `kMoePlanPrepared | kMoePlanHostBacked` when the layer is
  host-backed OR `plan.tier` has `run_missed` set. No expert blob is cudaMalloc'd in that mode.
- At run time the router and shared expert execute on device as before, then: `run_missed`
  (if present) owns the routed contribution; otherwise the backend's default CPU fallback copies
  x/ids/weights/out to host, runs `OpTable::cpu` over the host expert blobs and adds the routed
  contribution back to `out`. Host-backed plans without hooks therefore work on the safety CPU
  path (correctness fallback; rejects clamp/softcap and mixed gate/up formats clearly).
- API gaps documented in `moe.hpp`: per-call `args.tier` alone cannot prevent prepare's upload
  (use plan-level `MoePlan::tier` or `kExpertLayerFlagHostBacked`); `ExpertLayerView` still has
  no per-expert device-pointer/residency map, so partial VRAM + host + peer placement within a
  layer must be driven by a model/`core::ExpertTier` hook owning `run_missed` rather than the
  generic MoE kernels; CPU expert execution is the shared host engine in
  `src/backend/common/cpu_expert_engine.cpp` with AVX2 kernels for Q4_0/Q8_0/Q4_K/IQ4_XS
  (`cpu_expert_avx2.cpp`) and a scalar fallback for the remaining `quant_math.hpp` formats
  (multi-threaded persistent pool, direct host weight pointers; no per-call expert-data copies).
- Host tests cover host-backed prepare without CUDA (device_index=-1), release preservation,
  plan-level tier skip, gated split/ungated/mixed-type layouts, and CPU expert ungated ReLU2 +
  gated split values/refusals.

## Router status propagation and MoE expert I8/F8_E4M3 scale guards (C29)

All four old-GPU backends (`src/backend/arch/{ampere,turing,pascal,volta}/`, stage ABI still
`kStageApiVersion = 2`; no public struct layout changed) now wire and enforce these contracts.

### Router `RouterOut::status`

- `RouterOut::status` remains optional on input. `router_topk_op` and `moe_run` (decode and prompt)
  always write one status word per row: when the caller leaves `status == nullptr`, they bind it
  into the caller-provided `Scratch` (extra `align(rows*4)` bytes; `router_scratch_bytes` and the
  MoE scratch layout now include it) and store the device pointer back into `RouterOut::status`
  (`MoeDecodeArgs::router_out->status` when `router_out` is supplied). A caller-supplied status
  buffer is preserved. The pointer is owned by the scratch/caller buffer (lifetime = scratch); see
  `moe.hpp`.
- The router kernel writes `kRouterStatusDegenerate` and poisons the row (`ids = -1`, `weights = 0`)
  on any non-finite logit/bias/score/selection key, fewer than `top_k` finite candidates,
  `normalize` with a non-finite or non-positive weight sum (including all-zero/underflowed sigmoid
  weights), or a non-finite normalized/scaled output weight. `normalize = false` with zero weights
  remains a defined `kRouterStatusOk` row. Host reference `*_route_topk` matches this exactly.
- After launch, `router_topk_op`/`moe_run` read the status words back and check them on the host
  (`*_router_status_result`): any degenerate row returns `Status::Error` with an actionable message
  naming the stage, bad-row count and first bad row. Precomputed prompt routing
  (`MoePromptArgs::router_out` with ids+weights) has its `status` checked when non-null; internally
  routed prompts allocate/check status in scratch.
- Capture safety: on a capturing stream the host readback/synchronization is skipped and the op
  returns Ok; the device status buffer persists in scratch/caller-provided status for post-replay
  inspection. Eager calls synchronize once per router/MoE call (documented trade-off).
- Upstream difference (deliberate, documented in `moe.hpp`): upstream Basalt
  `kernels::router_select` masks an individual NaN expert (`isnan(b) -> b=-inf, s=0`) and divides
  by `sum + 1e-20`; old-GPU backends instead validate every logit/bias/score/key as finite, poison
  the whole row on any non-finite value, and mark zero/underflow normalized sums degenerate rather
  than silently emitting zero weights with Ok status.

### Expert I8/F8_E4M3 scale policy

- Old-GPU MoE/CPU kernels do not apply separate per-expert I8/F8_E4M3 scales. Any populated expert
  role (`gate_up`, `gate`, `up`, `down`) with `scales != nullptr` (or `tensor_scale != nullptr`) is
  refused at prepare (`check_expert_view`), `ensure_expert_layer_device` (including device-resident
  early-return), `upload_expert_blob`, `moe_run` and the kernel launcher (`launch_moe_experts`),
  with an error saying per-expert scales are not applied and suggesting unit-scaled blobs.
- Null scales for I8/F8_E4M3 expert blobs require explicit `kWeightFlagUnitScale` (bit 20) on the
  role `WeightView::flags` or on `ExpertLayerView::flags` (the layer flag is copied into
  `ExpertMatLaunch::unit_scale`); without it they are refused with an actionable message. Fused,
  split and ungated expert layouts all follow the policy; other formats are unchanged.
- Host tests in every arch suite cover zero/underflow normalize + status helper propagation,
  missing-scale refusal, explicit unit-flag acceptance (per-role and layer), separate-scale refusal
  (gated fused/split and ungated), `ensure_expert_layer_device`, `moe_run`, and pre-launch kernel
  launcher refusal.

## Dense `qwen35` backend migration: low-bit dense weights and layer-split hand-off (T1/T2)

All four old-GPU backends (`src/backend/arch/{ampere,turing,pascal,volta}/`) now share the dense
`qwen35` backend path with these additions (no public backend ABI version bump: `kVersion` stays 2
and the new fields are appended to existing tables).

### Low-bit dense quants (T1)

- The converter's explicit `--preserve-dense-quants` (qwen35) preserves all old-GPU-decodable
  dense row-block types: `Q4_0/Q4_1/Q5_0/Q5_1/Q8_0`, `Q2_K..Q6_K`, `IQ2_XXS/IQ2_XS/IQ2_S`,
  `IQ3_XXS/IQ3_S`, `IQ4_NL/IQ4_XS`, `Q2_0`. `token_embd.weight` and `ssm_alpha/ssm_beta` still
  convert to BF16 under `--compat-bf16`; `--verify` reuses `meta.conversions.preserve_dense_quants`.
  Without the flag the previous conversion plan is unchanged.
- `src/backend/common/lowbit_decode.hpp` implements scalar host/device decoders for elements,
  Q4/Q5/Q8, Q2_0, K-quants, IQ4 and IQ2/IQ3 from the shared ggml tables. All four arch
  `quant_math.hpp` include it; `codec/profile.cpp` and the arch codecs now mark
  `IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S` as **Decode** rather than load-time scalar Repack to Q8_0.
  `IQ1_S/IQ1_M` remain the only `scalar_repack_fallback_format` formats. Host tests:
  `tests/backend/backend_lowbit_decode_test.cpp` (byte-exact vs `codec::dequantize_block` and IQ
  vectors) and updated codec/arch suite expectations.
- `src/models/qwen35/meta.hpp` accepts the preserved low-bit types on `BASALT_INFERRUM_OLDGPU` with
  whole-block column checks; upstream non-old-GPU builds still refuse them.
- `src/models/qwen35/backend_ext_kernels.cu` decodes any registered low-bit GDN projection format
  in its GEMM kernel via `backend::lowbit::decode_elem` (Q8_0 keeps a fast path). The scalar
  decode is correctness-first, not a speed claim.

### Layer-split hand-off (T2)

- `include/basalt/dense/backend_ext.hpp` appends `load_mapped`, `store_mapped`, `wait_flag` and
  `signal_flag` after `gdn_conventions`; qwen35 registers implementations in
  `src/models/qwen35/backend_ext.cpp`/`backend_ext_kernels.cu` (portable sm_60+ mapped-memory
  kernels with `__threadfence_system`, single-block wait spin). The dense split path uses them for
  an exact FP32 residual hand-off (`SplitHand::fwd32/ret32`; `Stage::backend_fp32`) between cards.
- `src/dense/backend_plan.hpp` builds one `ModelPlans` per card over its `[layer_begin, layer_end)`
  range (head/sample owned by the card holding layer 0), rejects split cards whose extension lacks
  the hand-off callbacks, and allows multi-card only for `GpuMode::Split` (peer/tensor fall back in
  auto mode and are refused in `INFERRUM_DENSE_BACKEND=force`). `src/dense/backend_run.hpp` runs
  the peer window/chunk graph first on the mapped hand-off, then the main graph, including middle
  cards of a 3+ card chain.
- `src/models/qwen35/loaded.cpp` opens one backend `Device` per card (mixed-arch supported) and
  builds split runs with `Options::prompt_chunk = kSplitChunk` (512 rows). The smaller prompt chunk
  keeps both cards' prompt scratch inside 8 GiB cards (`shared_bytes`/`stage_main_bytes`/`split_spec`
  take the split chunk; `Stage` hand-off and landing buffers follow it). The split plan's per-card
  keep margin is 128 MiB because `shared_bytes` already reserves 512 MiB of plan headroom; the
  post-load session check discounts that duplicate spare on a split while keeping the 512 MiB
  startup margin. `--spec 0` is needed for a pack that embeds an MTP drafter: drafting/vision/
  quantized KV remain refused by the migrated backend.

### Shape/format validation (round-4 audit fixes)

- The extension GDN planner and launch path validate every weight's format geometry and require whole
  format blocks per row (`cols % block_elems == 0`), refusing unaligned Q8_0/K-quant/IQ columns and
  too-small `row_bytes` instead of letting the Q8_0 fast path truncate or block decoders overread.
- Extension GDN requires a nonzero `MixerPlan.state_bytes` equal to the upstream GDN state size
  (`(S*h_v*S + C*3)*4`), validated at plan build, in `backend_run.hpp`'s runtime dispatch and in the
  extension kernel before launch; negative/zero glue row/count arguments are refused while zero
  counts remain documented no-ops. Loader also refuses unaligned Q8_0 rows and non-2D linear shapes.

### Remaining gaps

- Drafters (`MTP`/`DFlash2`), vision/M-RoPE rows, quantized KV (`--kv int8/nvfp4/k8v5`) and
  peer/tensor modes are not migrated; one session/slot is verified.
- Low-bit dense kernels are scalar decodes (correctness path); no performance/throughput claim.
- A two-card `qwen35` layer split needs the smaller 512-row prompt chunk to fit a 14.1 GiB
  `Q3_K_XL` pack on two 8 GiB cards; tiny fixtures can pass `--diag-gpu-cut 1` because their fixed
  scratch dominates the memory-share cut.
