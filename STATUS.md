# GPU verification workstream (`oldgpu/gpu-verify`)

## 2026-12-22 — old-GPU CUDA parity test on RTX 3070 (Ampere) + RTX 2070 SUPER (Turing)

- Added `inferrum_gpu_parity_test` (`tests/backend/gpu_parity_test.cu`, `gpu_parity_stages.cpp`,
  `gpu_parity_common.hpp`; CMake target under old-GPU profiles, linked with `BASALT_BACKEND_LIBS` via
  `inferrum_link_backends`, registered as ctest label `gpu`, not `cpu`).
- Test opens real devices with `backend::cuda::open_cuda_device(ordinal)` (optional argv ordinal), runs
  `CUDA_VISIBLE_DEVICES=0` (RTX 3070, `cuda-ampere`, cc 8.6) and `CUDA_VISIBLE_DEVICES=1` (RTX 2070 SUPER,
  `cuda-turing`, cc 7.5); absent device skips cleanly (exit 0).
- Coverage (explicit `cudaStreamSynchronize` after every stage, host-side max-abs checks): device open/caps;
  codec format/KV queries, resolve/upload for F32/BF16/Q8_0, Q8_0 quantize_act/dequantize_rows, F16 KV roundtrip;
  FFN gated SwiGLU F32 (norm + residual) and BF16 fused, ungated ReLU2 Q8_0 decode rows=1 + prompt rows=8; router
  Sigmoid/Softmax with and without `kRouteBiasSelectionOnly`, bias/logit NaN degenerate status (`status=1`,
  ids=`-1`, weights=`0`); MoE gated SwiGLU + shared expert, ungated ReLU2 + ungated shared expert, router ids/weights;
  attention F32 projections + fp16 KV cache prompt rows=2 + single-row decode (KV cell bits exact);
  Mamba-2 small geometry (conv/history + selective scan/gated norm + out projection) against Python-f64 fixture,
  chunk and step+chunk split; captured-vs-eager graph checks for FFN, router, MoE, attention decode, Mamba chunk
  (all max_abs = 0).
- Fixed an obvious launch-breaking bug found by the Q8_0 prompt rows=8 case: both Ampere and Turing
  `gemm_mma_q8_i8_kernel` loaded the int8 payload with a 16-byte `int4` load at `blk + 2`; Q8_0 blocks have a
  2-byte fp16 scale header and a 34-byte stride, so the address is only 2-byte aligned
  (`misaligned address`, code 716). Replaced with byte-safe `rd32` assembly of the four words in both kernels.
- Results (same test, final binary):
  - GPU0 `NVIDIA GeForce RTX 3070`, `cuda-ampere`, cc 8.6: `RESULT: PASS ... 363 checks`, 33 parity PASS lines,
    0 FAIL. Key max_abs: FFN F32 1.9e-6, BF16 fused 9.5e-7, Q8_0 decode 0, Q8_0 prompt 4.2e-9; router <=1.2e-7;
    MoE <=9.5e-7; attention <=4.8e-7 (KV bits 0 mismatch); Mamba fixture out 1.2e-7 / hist 3.0e-8 / state 7.5e-9.
  - GPU1 `NVIDIA GeForce RTX 2070 SUPER`, `cuda-turing`, cc 7.5: `RESULT: PASS ... 363 checks`, 33 parity PASS lines,
    0 FAIL. Key max_abs: FFN F32 1.9e-6, BF16 fused 9.5e-7, Q8_0 decode 3.7e-9, Q8_0 prompt 4.2e-9; router <=1.2e-7;
    MoE <=9.5e-7; attention <=4.8e-7 (KV bits 0 mismatch); Mamba fixture out 1.2e-7 / hist 3.0e-8 / state 7.5e-9.
- Build/run (canonical devcontainer, CUDA 12.9 legacy profile, build dir
  `/mnt/models/inferrum-build/gpu-verify`):
  - Configure: `/usr/bin/cmake -S /workspaces/inferrum -B /mnt/models/inferrum-build/gpu-verify -G Ninja
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=/usr/bin/gcc-13 -DCMAKE_CXX_COMPILER=/usr/bin/g++-13
    -DCMAKE_CUDA_COMPILER=/opt/inferrum/toolkits/cuda-12.9-clean/bin/nvcc
    -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DINFERRUM_PROFILE=legacy -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=ON`
  - Build: `/usr/bin/cmake --build /mnt/models/inferrum-build/gpu-verify -j 6 --target inferrum_gpu_parity_test`
  - Run host: `CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/home/shogo/opt/cuda-12.9/lib64
    /mnt/models/inferrum-build/gpu-verify/inferrum_gpu_parity_test` (same with `CUDA_VISIBLE_DEVICES=1`).
- Remaining gaps/risks: small-shape correctness only (no throughput claims); not yet parity-tested: head logits,
  sampler, GDN generic mixer, host-backed/CPU MoE tier, INT8/F32 KV, attention RoPE/sliding-window/gated output and
  batch window, MoE split gate/up + Q8/I8 experts + clamp/softcap, router SqrtSoftplus, multi-row decode. Test built
  in legacy profile only (modern configure not re-run here); graph capture tested on one call shape per stage.

## 2026-12-22 follow-up — GTX 1080 (sm_61, Pascal) verification

- Merged `oldgpu/main` (`5fc9cca7a`) into `oldgpu/gpu-verify` before the follow-up changes.
- Device capability check now uses `cuda::profile_supports_cc(caps.cc_major, caps.cc_minor)` so every compiled
  old-GPU profile arch is accepted (legacy 60/61/70/72/75/80/86, modern 75/80/86) while unsupported CCs are still
  rejected; the test also maps the selected backend name (`cuda-pascal` / `cuda-volta` / `cuda-turing` /
  `cuda-ampere`).
- Root cause of the 1080 `ffn ungated ReLU2 Q8_0 decode rows=1` failure was the test oracle, not a kernel bug:
  Pascal/Volta/Turing take the int8 warp GEMM path (`in_dim % 32 == 0`) for all row counts and quantize activations
  per 32-value block; the earlier oracle applied `q8_act_quant_ref` only for Turing or `rows >= 8`. Independent host
  recomputation of the fixture gives exactly `0.041885376` (unquantized ref reported by the test) and
  `0.042271162` (quantized-activation ref matching the kernel output `0.042271163`), with the prompt rows=8 case
  already passing at 1.49e-8 on the 1080 because it used the quantized reference. The test now mirrors quantized
  activations for `cuda-pascal`, `cuda-volta` and `cuda-turing` on all rows (Ampere rows>=8 only).
- After the `oldgpu/main` merge, eager router degenerate rows return `Status::Error` (with device status/poison still
  written); the test now expects that Error for degenerate cases while still checking status=1, ids=-1, weights=0.
- Rebuilt legacy-profile test binary in the devcontainer (sha256 `6c5d6890b919a731174088cbeb2cc87c5981896ef2bdbafb85e7060fb69c1a33`),
  copied to `shogo@192.168.11.124:/tmp/inferrum_gpu_parity_test`, ran with `timeout 120`: `RESULT: PASS (cuda-pascal,
  cc 6.1, 363 checks)` — FFN decode rows=1 max_abs `3.73e-9`, prompt rows=8 `1.49e-8`, all 33 parity lines PASS,
  0 FAIL. Local RTX 3070 (`cuda-ampere`) and RTX 2070 SUPER (`cuda-turing`) both re-verified PASS 363 checks.

## Muse Glimmer 1.5 30B GGUF conversion (`oldgpu/conv-muse`)

- Added `tools/convert/arch/museglimmer.py`, registered for GGUF `muse-glimmer` (aliases `muse_glimmer`,
  `museglimmer`). Text-only dense Muse Glimmer GGUF: every tensor keeps its GGUF bytes/type (`gguf` holds all 731
  tensors in `meta.tensors`; the 314 float tensors — 313 F32 norms including `attn_q_norm`/`attn_k_norm`, BF16
  `token_embd.weight` — are also copied byte for byte into `dense`/`dense.index`). Mixed per-layer K/IQ/Q types
  (IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS/Q2_0/Q2_K/Q3_K/Q4_K/Q8_0) are preserved exactly; no
  dequantization/requantization. Metadata normalized `muse-glimmer.*` -> `museglimmer.*` and
  `general.architecture` -> `museglimmer`; derived `output_multiplier` from `logit_scale`, `q_scale` from constant
  `attn_q_norm.weight` (checked k norm all ones), `post_norm_epsilon` 1e-8, `vocab_size`, `image_token_id`/
  `video_token_id` (`<|image|>`/`<|video|>`). Tokenizer pre `llama4` -> `museglimmer` (GPT4O split/ignore_merges),
  chat template carried; Apache-2.0 text `tools/convert/apache-2.0.txt`; sampling defaults temp 1.0/top_p 0.95/
  top_k 64. Refuses expert/vision/drafter tensors, standalone DFlash GGUF (arch `dflash`), `--drafter`/`--dflash2`/
  `--dfly`/`--dspark`/`--mmproj`/`--sections-from`/`--mtp-*`, malformed geometry, quantized norms, bad q/k norms,
  missing/extra/wrong-shape tensors. `Arch.check_args` hook added in `tools/convert/arch/__init__.py` and called by
  `convert.py`; `gguf_writer.py` now knows Q2_K/Q3_K ids.
- Tests: `tools/convert/test_convert_museglimmer.py` (17 tests: aliases, metadata/derived fields, license/sampling,
  mixed types/bytes/dense pool, tokenizer sections, dry-run, verify + flipped byte, CLI verify, DFlash CLI refusal,
  CLI option/tensor/metadata refusals); `tools/test_tokenizer.py` muse-glimmer alias test. Targeted suite
  (`test_convert_museglimmer`, `test_convert`, `test_convert_nemotronh`, `test_convert_qwen35`,
  `test_convert_qwen4exp_gguf`, `test_convert_requant`, `test_verify_pack`, `test_checkpoint_museglimmer*`,
  `tools.test_tokenizer`, `tools.test_model_registry`, `tools.test_model_metadata`): 177 tests OK (4 skipped).
- Real asset converted: dry-run 9 sections 15.052 GiB (dense 2.510 GiB, gguf 12.508 GiB, meta 9.5 MB, tokenizer ~11
  MB); full conversion 27.4 s ->
  `/mnt/models/inferrum-models/muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.basalt`
  (16,161,830,640 bytes, 15.052 GiB); `--verify --workers 8` OK in 18 s: 9 sections sha256 ok, 731 tensors checked,
  0 differ, 0 copied. Quant byte weights: IQ3_S 3.251 GiB, IQ3_XXS 2.435, Q3_K 1.506, IQ4_XS 0.972, Q2_K 0.514,
  IQ2_S 0.512, IQ2_XS 0.267, Q8_0 0.175, IQ2_XXS 0.154, Q4_K 0.141, IQ1_M 0.033, IQ1_S 0.029, Q2_0 0.007, F32 0.005,
  BF16 token embedding 2.505. Local DFlash GGUF refused with clear message (arch `dflash`, Q4_K/Q6_K/F32; engine
  `dflash.*` reads NVFP4_PLANES/BF16 assistant release with target layers [1,13,25,37,49]).
- Remaining runtime/loader gaps (model runtime/backends untouched): `src/models/museglimmer/` is still the NVFP4/STQ
  release loader (`mat()` requires NVFP4_PLANES+F32 `.scale`, `norm()` BF16 centered norms/`1+w`, static MLP
  `input_scale`, stacked `attn_qgkv`, ignores `attn_q_norm`/`attn_k_norm`); it refuses this truthful GGUF pack at
  `MuseGlimmerModel::plan` on the first projection. No old-GPU `museglimmer` model path is migrated (old-GPU build
  only stubs `stq_prompt_mxfp8`). Old-GPU codecs: Q8_0/I8 Native on dp4a profiles; Q2_0/K-quants/IQ4 Decode;
  IQ1/IQ2/IQ3 Repack-to-Q8_0 on all old-card families (`8ea393e60`); Norm only F32/F16/BF16; Vision None;
  NVFP4_PLANES None on Turing/Ampere (Repack on Volta/Pascal), so even the NVFP4 release path is not runnable on
  RTX 3070/2070 SUPER old-GPU without a migrated model path. A future old-GPU museglimmer path must handle GGUF
  conventions (folded `1+w` norms, synthesized q/k norm weights, no MLP input_scale, llama.cpp q/k NORM-rope layout).

## 2026-12-22 follow-up — extended stage parity (head, sample, attention extras, GDN, MoE extras) + kernel fixes

- Merged `oldgpu/main` (`2c0a0f3c8`, then current `539726f39`) first; no servers/qbench started, test runs bounded by
  `timeout 90`/`timeout 120`.
- Split the GPU test into files under 1000 lines each: `gpu_parity_test.cu` (device/codec/FFN/router), `gpu_parity_stages.cpp`
  (MoE/attention/Mamba), new `gpu_parity_headsample.cpp`, `gpu_parity_attention_extra.cpp`,
  `gpu_parity_mixer_gdn.cpp`, `gpu_parity_moe_extra.cpp`, shared `gpu_parity_common.hpp`; CMake target updated.
- Added coverage (explicit sync + host max-abs oracle on every op):
  * `HeadOps`: F32 norm+bias+logit_scale+softcap+capture, BF16 norm+bias, Q8_0 rows=2/rows=8, Q8_0 norm+head
    (constant input/unit norm to keep int8 quantisation codes stable), I8 per-row fp32 scales.
  * `SampleOps`: pure greedy fast path distinct argmax, general-kernel greedy with top_ids regression for the
    token-0 min-reduction fix (n_vocab=131 argmax 77/1/130), bias flip, allow_mask ban, repetition penalty/history,
    deterministic splitmix64 oracle over temperature/top_k/top_p/min_p/row_seeds/row_counters (tokens + top_ids),
    softmax([1,0]) 256-draw distribution check (180/76), top_p=0.5 nucleus, graph capture vs eager. Sampler NaN/
    degenerate behaviour is not documented by the API, so skipped/documented.
  * Attention extras: RoPE (rot_dim=4, theta=10000, Linear scale=2) + q/k RMSNorm with F16 KV prompt rows=2 +
    multi-row decode rows=3 (fp16 bits exact), INT8 KV attention prompt/decode + KV codes/scales exact + codec
    INT8 kv_encode/decode roundtrip, sliding_window=2 + gated q|gate + out_gate_bias prompt + multi-row decode +
    captured decode. `tree_mask` remains refused by design and RopeDesc has no scalar/axis mapping field.
  * Generic GDN mixer (n_embd=4, h_v=2, S=2, conv_width=4, rows=3, nonzero initial conv/scan state, z/a_log/norm_w):
    host scalar reference matches out (`2.5e-7`) and final state (`3.6e-7`) on all 3 cards.
  * MoE extras: split gated gate+up experts, SqrtSoftplus router + routed_scale + SwiGLU clamp + gate/up softcaps,
    precomputed-routing `moe.prompt` matches decode, Q8_0 fused gate_up+down experts, I8 ungated ReLU2 experts with
    explicit `kWeightFlagUnitScale` (and refusal without flag), host-backed default CPU expert fallback on GPU
    (prepare skips upload, output matches host).
- Real kernel bugs found and fixed:
  1. **Double per-row scale in generic element GEMM** (`gemm_kernels.cu` all four archs): I8/F8_E4M3 row scales were
     multiplied inside the element loop AND again in `store_epilogue` (scale squared; Head I8 row-scales gave 3.375 vs
     6.75). Removed the inner multiply; scale applied once in the epilogue. Head I8 row-scales now max_abs 0.
  2. **INT8 KV fp16 scale bits corrupted on Ampere/Turing**: `__float2half_rn` + local `reinterpret_cast` into
     `uint16_t bits` stored only the high byte of the fp16 scale (codes used full-precision scale; stored scales were
     wrong, e.g. 0x2300 vs 0x235f), causing ~5% INT8 KV errors. Switched the INT8 KV scale writers in
     `attention_kernels.cu`/`quant_kernels.cu` to the documented `basalt::kernels::f16_from_f32` helper; scale bits
     and INT8 parity are now exact (`max_abs=0` for codec roundtrip, attention `4.8e-7`).
  3. **Pascal/Volta INT8 KV layout was stale FP32 per-head scales** (buffer overflow vs the shared T3/T4b per-64 fp16
     layout and no head_dim%64 validation): ported Pascal/Volta `attention_kernels.cu` and `quant_kernels.cu` INT8
     encode/decode to the shared per-64 fp16 layout and added head_dim%64 + scale-buffer validation in both launchers;
     updated Pascal/Volta README. 1080 INT8 attention/codec parity now passes (`4.8e-7` / `0`, codes/scales 0 mismatch).
  4. **Pascal/Volta gated attention ignored `out_gate_bias`** (documented gap): added the optional bias to
     `gate_mul_kernel`/`launch_gate_mul` and passed `a.out_gate_bias`; sliding-window+gated prompt/decode parity now
     passes (`9.5e-7` / `1.5e-7`) and README updated.
- Results with final legacy binary sha256 `02b24ced3ddfc9942ad0d95e8adf1c26f246ebab75c705b8c74ecdb989fa7b62`
  (`inferrum_gpu_parity_test`, `/mnt/models/inferrum-build/gpu-verify`):
  * GPU0 RTX 3070 `cuda-ampere` cc 8.6: `RESULT: PASS ... 759 checks`, 72 PASS lines, 0 FAIL.
  * GPU1 RTX 2070 SUPER `cuda-turing` cc 7.5: `RESULT: PASS ... 759 checks`, 72 PASS lines, 0 FAIL.
  * GTX 1080 (`shogo@192.168.11.124`, `/tmp/inferrum_gpu_parity_test`, timeout 120): `RESULT: PASS (cuda-pascal,
    cc 6.1, 759 checks)`, 72 PASS lines, 0 FAIL.
  Key numbers (same/close across all 3): head F32/BF16 `3.6e-7`, Q8 rows=2/8 `2.4e-7`, Q8 norm `4.8e-7`, I8 row-scale
  `0`; greedy regression tokens_ids mismatches `0`, all stochastic oracle mismatches `0`; attention RoPE/qk-norm
  `2.4e-7`/`4.8e-7` (fp16 bits 0), INT8 prompt/decode `4.8e-7`/`4.8e-7` (codes/scales 0), window+gated `9.5e-7`/
  `1.5e-7`, capture `0`; GDN out `2.5e-7`/state `3.6e-7`; MoE split+SqrtSoftplus+clamp/softcap `1.2e-7`, prompt vs
  decode `0`, Q8 experts `1.5e-8`, I8 unit-scale experts `0`, host-backed CPU fallback `7.2e-7`.
- Remaining gaps/risks: Legacy-profile build tested; Volta sm_70/72 has no hardware run (fixes compiled sm70/72 only;
  sm61/75/86 hardware verified). Head output_bf16, attention batch window/tree-mask (refused), RoPE YaRN/scalar-axis
  (no API field), sample NaN/degenerate (contract undefined), MoE NVFP4/external scales, mixed per-expert type tables,
  GDN `norm` WeightPlan fallback vs `norm_w`, and I8/F8_E4M3 generic GEMM F8 row-scale path (fix shared with I8) are
  not individually GPU-tested here.
