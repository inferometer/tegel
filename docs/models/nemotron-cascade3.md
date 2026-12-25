# Nemotron Cascade 3 30B A3B

NVIDIA's **Nemotron-Labs-Cascade-3-30B-A3B** (GGUF architecture `nemotron_h_moe`, HF `nvidia/Nemotron-Labs-Cascade-3-30B-A3B`,
OpenMDW License Agreement 1.1): 31.58B parameters, about 3B active a token, text only. It is a hybrid stack of 52 blocks:
23 Mamba-2 layers (`M`), 23 gateless ReLU^2 MoE layers (`E`, 128 experts top-6 plus one shared expert, router sigmoid with
selection-only bias and scale 2.5), and 6 NoPE GQA attention layers (`*`, 32 query / 2 KV heads of 128). Pattern:
`MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME`. Adapter and pack reader: `src/models/nemotronh/`, the runtime: `src/models/nemotronh/oldgpu/`.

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
  (8 groups of 512), `ssm_out`. `dt = softplus(dt_raw + dt_bias)` with **no clamp** (clamping breaks long context).
- **MoE** (23 layers): router `ffn_gate_inp.weight`, selection-only bias `exp_probs_b.bias`, sigmoid top-6 chosen with
  bias, weights from the unbiased sigmoid scores normalised and multiplied by 2.5; ungated
  experts `down(relu(up(x))^2)` with `ffn_up_shexp`/`ffn_down_shexp` shared expert (also ungated ReLU^2). Routed expert
  blobs are `[up | down]` (Q4_0 in the usual release: 5,612,544 B per expert; 16,523,329,536 B for the 23 layers).
- **Attention** (6 layers): NoPE GQA 32/2 x 128, causal, no q/k norm, fp16 KV (6 KiB per token:
  192 MiB at 32k, 768 MiB at 128k).
- **Head**: final RMSNorm and untied `output.weight`; no MTP drafter and no vision tower.
- **Tokenizer / chat**: ChatML `<|im_start|>`/`<|im_end|>`, ` thinking...`, Qwen-family
  `<tool_call><function=...>` calls.

## Running it

The runtime is in the builds with `TEGEL_PROFILE=modern` (RTX 20 and 30) and `legacy` (GTX 10). It runs on one card, or with
`--gpu 0,1 --gpu-mode split` on two: the second card holds the later layers, and a prompt's chunks run on both at once. One
slot, `--kv fp16`, text only.

- The dense weights (1.96 GB) and the state are on the card; the token table is read from the pack in RAM. What VRAM is left
  holds routed experts, the most used ones; the others are kept in page-locked RAM, 16.5 GB for all of them.
- A prompt is read in chunks of 4096 rows. Experts that are not on the card are uploaded for the chunk. Chunks of more than
  64 rows use the int8 and FP16 tensor-core products, so their results round differently from single rows.
- A decoded row, and a prompt chunk of up to 64 rows, is computed in FP32. Its result does not depend on the card, on how the
  rows are divided, or on where an expert is; the CPU computes the experts that are not on the card.
- The running state is 49.9 MB whatever the context, and the engine checkpoints it for prompt reuse.
- Not there: several slots, drafting (the model has no MTP layer), quantized KV, `--route-tail-skip` and `--route-prior`.
