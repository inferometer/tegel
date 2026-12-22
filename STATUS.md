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

## 2026-12-22 — Mistral 5 / NemoChonk GGUF conversion path (`oldgpu/conv-mistral5`)

- Branch `oldgpu/conv-mistral5` from `oldgpu/main` `2c0a0f3c8`; CPU-only conversion work (no GPU jobs, no push).
- Added `tools/convert/arch/mistral5.py` (registered for `general.architecture = nemochonk` and alias `mistral5`),
  `tools/convert/mistral5_gguf.py` (metadata geometry, GGUF codecs/readers, MXFP4 quantization, Householder
  unreordering) and `tools/convert/mistral5_plan.py` (sublayer/tensor plan, expert plan, expert blob streaming);
  `tools/convert/arch/__init__.py` imports it, `convert.py` dispatches `arch.name == "mistral5"` to its builder, and
  `verify_pack.py` dispatches `meta.arch == "mistral5"` to its deterministic re-conversion verifier.
- GGUF -> mistral5 pack mapping: rebuilds the release's 72-character sublayer pattern from the 40-block GGUF's
  `attention.head_count_kv` / `feed_forward_length` / `expert_feed_forward_length` (real UD-Q4_K_XL pattern
  `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`: 32 M, 8 *, 28 E, 4 -; 44 tensor
  sublayers, 28 MoE layers), maps `blk.<gguf block>` tensors to pack `blk.<sublayer>` names, emits `meta.geometry`
  with the block map, and records `meta.conversions`.
- Inverse source transforms: `hc_*_read`/`hc_*_write`/`hc_moe_read`/`hc_head_read` inverse sigmoid (with exact 0/1
  edge clamp), `hc_*_mix` diagonal validation + inverse retention logits with stored `residual.max_forget` (0.1 when
  the values fit, widened for F16-rounded diagonals below 0.9), `ssm_a` -> `gdp_a_log` via `log(-ssm_a)` (non-negative
  refused), Householder-major `attn_k`/`attn_v`/`ssm_beta` and conv1d k/v rows restored to release order, conv1d q/k/v
  split, combined `gdp_in`/`gdp_ab`/`attn_qkv`/`idx_kw` (padded 16 rows). Pack forms: MXFP8 (type 46, own scales per
  32 values), BF16, F32. Tokenizer metadata normalized `tekken-num3` -> `mistral5`, chat template preserved,
  license/quantized_by/source records/sampling defaults recorded.
- Experts: MXFP4 (type 39) GGUF expert slices copied bit-exact into `experts` as `[up | down]` blobs with
  `experts.layout` v6 (`39 39`, one line per MoE layer); mixed UD expert types are dequantized/re-encoded to MXFP4
  only under `--compat-bf16` (recorded per layer; without it refused naming tensor/type); other lossy dense conversions
  also require `--compat-bf16`, exact copies/widenings do not. Unsupported tensors/types, `nextn_predict_layers`/MTP,
  vision metadata/tensors and separate `--mmproj` are explicitly refused (local Unsloth GGUFs carry no MTP/vision).
- Tests: `python tools/convert/test_convert_mistral5.py` 14 tests OK (synthetic 4-block GGUF covering GDP+MLP,
  SDSA+MoE, GDP+MoE, GDP-only; pattern/geometry, transforms, experts native + Q8_0 re-encode, F16 retention edge,
  dry-run, verify + flipped bytes, CLI dry-run/convert/verify, alias source, refusals). Full converter suite
  `python -m unittest discover -s tools/convert -p 'test_*.py'` 637 tests OK (7 skipped).
- Real dry-runs with `--compat-bf16` on `/mnt/models/nemochonk/` (all 3): shard1 auto-resolved shard2 for UD-Q4_K_XL;
  all 9 sections / 50.370 GiB. Q4_K_XL: tokenizer chat_template 10060, merges 7776198, token_type 786432,
  tokenizer.json 709, vocab 6513539, experts 47915728896, experts.layout 901, gguf 6127206400 (840 tensors:
  562 F32 / 153 MXFP8 / 125 BF16), meta 13944701 (default name; 13944705 with --name), total 54084814717 bytes.
  IQ3_XXS total 54084815598; IQ2_M total 54084805645; all experts 28 layers x 512 x 3,342,336 B. Without
  `--compat-bf16` real Q4_K_XL refuses at `blk.0.attn_q.weight` (Q8_0 -> MXFP8 requires flag).
- Full conversion started in background: `/mnt/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-mistral5.basalt`
  (name `NemoChonk Nano 95B A7B Preview (UD-Q4_K_XL)`), 54,084,814,721 bytes (50.370 GiB), 9 sections, 167.2 s,
  exit 0 (log `/tmp/opencode/convert-mistral5-q4kxl.log`, done marker `...done`=0). Full `--verify` against shard 1
  returned OK/exit 0 (`/tmp/opencode/verify-mistral5-q4kxl.log`, `...done`=0). Local pack meta: max_forget
  0.10000000149, 28 expert layers MXFP4 copied bit-exact, 2 source shards, no MTP, no vision.
- Docs: `docs/model-file/mistral5.md` gained the `nemochonk` GGUF conversion, verify, and runtime/old-GPU gap sections.
- Runtime gaps: pack is loader-compatible but old-GPU (`BASALT_INFERRUM_OLDGPU`) builds cannot run it: `sdsa.cu`
  old-GPU branch throws "unavailable in an old-GPU build (needs sm_120a FP8 MMA)" for all sparse-attention/indexer
  entry points (`kv_store`, `idx_prepare`, `idx_panels`, `idx_panel_scores`, `idx_scores`, `idx_topk`,
  `sdsa_attend*`); `ops.cu` old-GPU `gdp_scan_prompt` throws "needs sm_90 mbarrier/TMA"; `streams.cu` keeps the
  cluster-free row path; docs/oldgpu/BUILD.md also stubs MXFP8/window prompt GEMMs. Running on sm_60..86 needs a real
  old-GPU sparse-attention/indexer + DeltaProduct prompt scan + MXFP8/window GEMM backend. Local GGUFs lack MTP and
  vision, so a converted pack is text-only and has no MTP drafter.
