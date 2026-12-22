# Nemotron Cascade 3 30B A3B

NVIDIA's **Nemotron-Labs-Cascade-3-30B-A3B** (GGUF architecture `nemotron_h_moe`, HF `nvidia/Nemotron-Labs-Cascade-3-30B-A3B`,
OpenMDW License Agreement 1.1): 31.58B parameters, about 3B active a token, text only. It is a hybrid stack of 52 blocks:
23 Mamba-2 layers (`M`), 23 gateless ReLU^2 MoE layers (`E`, 128 experts top-6 plus one shared expert, router sigmoid with
selection-only bias and scale 2.5), and 6 NoPE GQA attention layers (`*`, 32 query / 2 KV heads of 128). Pattern:
`MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME`. Pack reader and model scaffolding: `src/models/nemotronh/`.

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
  state `[64 heads][64][128]` (2 MiB per layer) and per-group gated RMSNorm (8 groups of 512), `ssm_out`. The time step is
  `softplus(dt_raw + dt_bias)` with **no clamp** (`time_step_min` must not be applied; clamping breaks long context).
- **MoE** (23 layers): router `ffn_gate_inp.weight`, selection-only bias `exp_probs_b.bias`, sigmoid top-6 chosen with
  bias, weights from the unbiased sigmoid scores normalised and multiplied by 2.5; ungated experts `down(relu(up(x))^2)`
  with `ffn_up_shexp`/`ffn_down_shexp` shared expert.
- **Attention** (6 layers): NoPE GQA 32/2 x 128, causal, fp16 KV (6 KiB per token: 192 MiB at 32k, 768 MiB at 128k).
- **Head**: final RMSNorm and untied `output.weight`. No MTP drafter and no vision tower.
- **Tokenizer / chat**: ChatML `<|im_start|>`/`<|im_end|>`, `<think>...</think>`, Qwen-family
  `<tool_call><function=...>` calls.

## Status in Inferrum (scaffolding)

Adapter, metadata/geometry validation, pack/tensor table and `experts.layout` v5 validation, tokenizer pre-type
(`pixtral`/`tekken`, `single_digit`, `ignore_merges`), serve dialect `serve/models/nemotronh.py`, registry/CMake wiring and
T0 stage-plan semantics (`fill_router_plan` sets `kRouteBiasSelectionOnly`, `fill_attention_plan` sets
`RopeDesc.rot_dim = 0`, `fill_moe_plan` is gateless ReLU^2, `fill_mamba_plan` is `MixerKind::Mamba`) are implemented and
host-tested. Loading a pack currently refuses cleanly with `Status::NotImplemented` before any allocation, naming the
remaining required backend/model work:

1. ungated ReLU^2 routed/shared experts in T0 `MoePlan`/`SharedExpertPlan` and the per-arch backends;
2. Mamba-2 mixer kernels behind `MixerKind::Mamba` (FP32 state, conv history, gated group RMSNorm, no dt clamp);
3. router `route_flags = kRouteBiasSelectionOnly` wiring/kernel semantics in the backends;
4. NoPE attention with fp16 KV and embedding/RMSNorm/residual glue;
5. `ExpertTier`/CPU expert pool integration for the 15-18 GiB expert section (single-card host spill);
6. model session/forward pass, optional MoE latent projection, and later multi-GPU support. Vision is not part of Cascade 3.

The model is text-only, takes `--kv fp16`, one card and one slot.
