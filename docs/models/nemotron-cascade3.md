# Nemotron Cascade 3 30B A3B

NVIDIA's **Nemotron-Labs-Cascade-3-30B-A3B** (GGUF architecture `nemotron_h_moe`, HF `nvidia/Nemotron-Labs-Cascade-3-30B-A3B`,
OpenMDW License Agreement 1.1): 31.58B parameters, about 3B active a token, text only. It is a hybrid stack of 52 blocks:
23 Mamba-2 layers (`M`), 23 gateless ReLU^2 MoE layers (`E`, 128 experts top-6 plus one shared expert, router sigmoid with
selection-only bias and scale 2.5), and 6 NoPE GQA attention layers (`*`, 32 query / 2 KV heads of 128). Pattern:
`MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME`. Adapter, pack reader and model host: `src/models/nemotronh/`.

## Pack

No published `.basalt` pack: convert a `nemotron_h_moe` GGUF with the merged rule in
[docs/model-file/nemotron-h.md](../model-file/nemotron-h.md) (for example `cascade-3-Q4_0-experts-Q8_0.gguf` or an
IQ4-class community quant):

```sh
python3 tools/convert/convert.py --gguf MODEL.gguf --out MODEL.basalt --name "Nemotron Cascade 3"
```

The pack keeps every tensor in its GGUF type; routed experts are ungated `[up | down]` blobs in `experts.layout` v5. The
tokenizer is pixtral/tekken (single digit, no contractions, `ignore_merges`).

## Architecture

- **Mamba-2** (23 layers): `ssm_in` split `z | xBC | dt`, causal depthwise conv width 4 + SiLU, selective scan with FP32
  state `[64 heads][64][128]` plus 3 rows of conv history (2,170,880 bytes per layer, 49,930,240 bytes over 23 layers), and per-group gated RMSNorm
  (8 groups of 512), `ssm_out`. `dt = softplus(dt_raw + dt_bias)` with **no clamp** (`kMixerFlagNoDtClamp`; clamping breaks
  long context).
- **MoE** (23 layers): router `ffn_gate_inp.weight`, selection-only bias `exp_probs_b.bias`, sigmoid top-6 chosen with
  bias (`kRouteBiasSelectionOnly`), weights from the unbiased sigmoid scores normalised and multiplied by 2.5; ungated
  experts `down(relu(up(x))^2)` with `ffn_up_shexp`/`ffn_down_shexp` shared expert (also ungated ReLU^2). Routed expert
  blobs are `[up | down]` (Q4_0 in the usual release: 5,612,544 B per expert; 16,523,329,536 B for the 23 layers).
- **Attention** (6 layers): NoPE GQA 32/2 x 128, causal, `RopeDesc.rot_dim = 0`, no q/k norm, fp16 KV (6 KiB per token:
  192 MiB at 32k, 768 MiB at 128k).
- **Head**: final RMSNorm and untied `output.weight`; no MTP drafter and no vision tower.
- **Tokenizer / chat**: ChatML `<|im_start|>`/`<|im_end|>`, ` thinking...`, Qwen-family
  `<tool_call><function=...>` calls.

## Status in Inferrum

The model is registered as `nemotronh` with `nemotron_h_moe`/`nemotron_h` aliases, one card and one slot, `--kv fp16`.
`plan.hpp` builds the T0 stage descriptors from the pack geometry: `RouterPlan.route_flags = kRouteBiasSelectionOnly`,
NoPE `RopeDesc.rot_dim = 0`, gateless ReLU^2 `MoePlan`/`SharedExpertPlan` with `kExpertLayerFlagHostBacked`, and complete
`MixerPlan` Mamba-2 fields (`group_count`, `time_step_rank`, `conv_bias`, `ssm_a`, `ssm_d`, `ssm_norm`, `norm_eps`,
`state_bytes = 2,170,880`, `kMixerFlagNoDtClamp`). The old-GPU backend prepare functions are exercised against these
Cascade 3 shapes in `nemotronh_test`.

On an old-GPU build (`INFERRUM_PROFILE=legacy|modern`) `NemotronModel::plan` opens the single backend device, resolves
every non-expert weight through the backend codec (the release is F32/Q8_0 dense plus Q8_0 shared expert; Q4_0 `[up|down]`
experts stay in the mapped host pack and are **not** uploaded to VRAM), prepares the stage plans and maps the pack. The
session (`session.cpp`) runs eager single-row decode and prompt chunks up to 256 rows through the backend
`MixerOps`/`AttentionOps`/`MoeOps`/`HeadOps`/`SampleOps`: per-layer Mamba state is zeroed at position 0, each attention
layer owns a linear fp16 K/V cache over `--max-context`, embedding rows are dequantised from the mapped table into pinned
staging and copied to the session's residual buffer, and model-owned `glue.cu` applies RMSNorm and residual adds.

### Remaining gaps (correctness-first, not yet production/performance complete)

1. **GPU execution has not been measured or parity-tested in this change** (host compile/tests only). The first real run
   should compare prompt logits and greedy tokens against llama.cpp / the donor implementation on the target cards,
   including long-context positions (no dt clamp).
2. **Routed-expert speed:** host-backed experts run through `MoeOps`' default CPU expert bridge: it copies activation,
   routing and output rows to host and computes scalar Q4_0 dot products; there is no custom `ExpertTierHooks::run_missed`
   integration, AVX2/AVX-512 CPU kernel pool, VRAM-resident expert tier, `--expert-profile`, or `--route-tail-skip`/`--route-prior`
   effect yet. Prefill/decode will be slow (CPU/spill-bound), though numerically complete.
3. **No quantized KV, KV pool, graphs, batching, or checkpoints:** `--kv fp16` only; the session preallocates its caches
   for `--max-context`, supports one slot/session with eager (uncaptured) calls, has no `running_state` checkpoint
   (`running_bytes() == 0`, so prompt/conversation caching and swap/park fall back to fresh reads), and refuses
   speculative/verify windows (the pack has no drafter anyway).
4. **Sampling/observability limits:** uses backend `SampleOps` greedy/basic sampled fields; legacy sampler filters
   (tfs/typical/top_a/xtc/dynatemp/smoothing) are refused for non-greedy draws, grammar-constrained draws and
   `row_logprobs` are not implemented, `resample_row` covers row 0 only, and `--route-*`/`--diag-*` hooks are inert.
5. **Pack/scope limits:** single-part packs only; old-GPU backend profile required (upstream profile returns
   `NotImplemented`); dense `-` MLP layers, MoE latent projection and vision are not wired (Cascade 3 has none of the
   latter two). Multi-card splits are not implemented.
6. **Performance work still expected:** synchronous weight upload in `plan()`, per-row host synchronisation in decode,
   generic portable Mamba/attention/MoE kernels, and no CUDA graph capture. The session is a correctness scaffold until
   the expert tier and kernels are tuned.

The model is text-only, takes `--kv fp16`, one card and one slot.
