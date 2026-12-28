# Mistral 5 Nano precision

What the `mistral5` pack of Mistral 5 Nano Preview costs against the model as the vLLM reference runs it. The release is not
BF16: its routed experts are MXFP4, the format they were trained in, and no BF16 copy of them exists, so the pack's experts are
the release's own bits. The method is the [quality suite](quality-suite.md); the pack and its converter are in
[model file](../model-file/mistral5.md), the model in its [guide](../models/mistral5.md).

## Where each stage rounds

| Part | Format |
| --- | --- |
| Routed experts, and the MTP block's | MXFP4 (E2M1 codes, a power-of-two UE8M0 scale per 32 values), the release's nibbles and scales repacked bit for bit (ggml type 39); no gate matrix, an up and a down |
| Attention, shared experts, dense MLPs, the indexer's queries, the MTP input projection | MXFP8 (E4M3 codes, a UE8M0 scale per 32 values) under the scales the release stores, rounded once from BF16 |
| DeltaProduct projections, output head | MXFP8 with the smallest power-of-two scale per 32 values that brings the largest magnitude within 448, rounded once from BF16 |
| Routers, latent projections, decay and beta projections, the indexer's keys and head weights, token embedding | BF16 as stored |
| Vision tower, merger, adapter | BF16 as stored |
| Norms, convolutions, residual logits, router biases, decay terms | F32 |
| DeltaProduct state | F32 |
| Attention cache | one FP8 (E4M3) row of 528 bytes and one indexer row of 132 bytes a position (the release's own FP8 rows); `--kv int8` stores the attention rows as int8 with the same scales |

Nothing is rounded twice: every MXFP8 tensor comes from the BF16 checkpoint in one step, and a pack holds one copy of each tensor.

- **Decode:** the MXFP8 projections and the routed experts on the card read 8-bit activations (q8_1: int8 codes with one
  scale per 32 values), quantized from the FP32 rows once a product; experts the CPU computes read the same q8_1 activations for
  their up projection and, when the column-major sparse `W_down` layout is active on an AVX-512 host (all experts resident in
  RAM), accumulate the down projection directly from the FP32 squared-ReLU hidden rows instead of rounding to q8_1 first. The
  card and the CPU sum the same product in a different order, so a greedy reply can depend on which experts sit where.
- **Prompt:** the MXFP8 projections are W8A8 products on the FP8 block-scaled tensor cores (activations rounded to E4M3 per 32
  values); the experts run grouped by expert on the int8 tensor cores against their MXFP4 bytes in place. A read of 32 rows or
  fewer runs as decode windows. A prompt chunk's DeltaProduct scan sums a row's dot products of the state in a different order from a window's scan (all of
  a row's dots together, the steps' coupling from the rows' inner products), so a prompt's states and a window's differ in the last
  FP32 bits; both are within 1e-6 of an FP64 reference.
- **Indexer:** the scores that choose each row's best 2,048 keys use the FP8 indexer keys the release specifies; the attention
  itself reads the FP8 key and value rows.
- **Drafting:** the MTP drafter only proposes; verify keeps what plain decoding would have produced, and the kernels' sums are in
  a fixed order per row, so a row's bits do not depend on the rows beside it. Greedy output is the same with drafting on or off
  and at any window width when the experts sit in the same places. A start with `--spec 0` loads no drafter, so its expert cache
  holds a different number of experts per layer than a drafting start, and the card and the CPU can round an expert differently.
- **Vision:** the encoder runs its BF16 weights with BF16 activations and FP32 accumulation. Against a float32 reference of the
  same tower on the CPU, the rows' cosine averages 0.993 to 0.9999 over a picture (relative L2 error 0.01 to 0.13, growing with
  the number of patches); the same tower run in BF16 in torch lands about twice as far from the float32 rows as the engine does.
  Single rows of small norm sit lower than the mean. The answers to pictures are in [vision](../models/mistral5.md#vision).

## Quality against the reference

The reference is the release in Mistral's vLLM fork (commit `16916ca8d880553d3fa46e40715654c1b6d2f2c3`, torch 2.14.0 with CUDA 13.0,
mistral_common 2.0.0rc1), BF16 activations and KV cache, eager mode, one H200 NVL, from the checkpoint revision
`9cd610c3f4de49ebdaed5ca745acee74757713d6`. The suite's 417 conversations (687,743 tokens, 491,059 assistant rows) were generated
by greedy decoding with the model thinking: Mistral's template has no setting that turns thinking off, so the prompts ask for
reasoning effort `low`, and the assistant rows include the `[THINK]` blocks. Token caps are four times the other models', and 359
of the conversations ended on their own. Because of the thinking, these numbers are not directly comparable with other models'.

The pack scores through the decode path that serves requests (`--spec 0`), on one RTX 5090 with `--kv fp8` (the default):

| Kind | KLD mean |
| --- | ---: |
| chat | 0.0067 |
| multi-turn | 0.0065 |
| code | 0.0042 |
| reasoning | 0.0019 |
| tools | 0.0039 |
| long | 0.0100 |
| **all** | **0.00601 ± 0.00016** |

Over the whole suite: top-1 agreement **97.32%**, PPL ratio **1.0053**. The error bar is the conversation bootstrap of the
[suite](quality-suite.md#design). Most of the weights are the release's own bits, and what the pack rounds (MXFP8 under the release's block
scales) is the format the model was trained in.

`--kv int8` and a second card (`--gpu-mode peer`) are not scored here; the peer's experts are the same bits and compute on the
card in the same way as the main card's.

## Old-GPU build: `--kv fp8` against `fp16`

An old-GPU build holds the K/V in `fp16` unless told otherwise. `--kv fp8` was scored against it with NemoChonk Nano 95B-A7B UD-Q4_K_XL (dense
matrices in Q8_0) on an RTX 3070 with an RTX 2070 SUPER as a split (42a40f19c; the short texts 6d9ecf0d0). Limits, set beforehand: the loss on the real next
token rises by less than 0.002 nats (upper bound, 95 %, texts resampled), and KLD(fp16 ‖ fp8) at depth is at most twice its value on the short texts,
0.00504. At each depth the last 2,000 tokens of every text count.

| Tokens before the end | Texts, rows | Loss, fp8 minus fp16 | Its upper bound (t interval) | KLD | Same top token | Limits |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| up to 5,120 | 60, 62,088 | +0.00048 | +0.00102 | 0.00252 | 98.35% | held |
| 16,000 | 8, 15,992 | -0.00046 | +0.00106 (+0.00136) | 0.00198 | 98.84% | held |
| 32,000 | 7, 13,993 | +0.00033 | +0.00160 (+0.00196) | 0.00488 | 98.50% | held, the KLD narrowly |
| 60,000 | 7, 13,993 | -0.00144 | +0.00044 (+0.00092) | **0.00602** | 98.36% | **KLD limit missed** |

**The KLD limit was missed at 60,000 tokens, so `fp8` is an option and not the default.** The loss limit held at every depth. One text, a row of chats,
carries most of the KLD: 0.0225 at 32,000 and 0.0289 at 60,000; without it the means are 0.0019 and 0.0022.

As a yardstick, `fp16` was scored against itself, the same rows read as a prompt (rounded activations) and as decode windows (exact). At 32,000 tokens
over the 7 texts: loss +0.00041, upper bound +0.00162, KLD 0.00254, the same top token in 99.08%. The row of chats has a KLD of 0.0124 there and 0.0161 at
60,000. So it is sensitive to `fp16`'s own rounding too, and `fp8` differs from `fp16` about twice as much as that rounding does.

120,000 tokens were seen on two texts only, which shows no more than a tendency (± from blocks of 100 rows):

| Text | Loss, fp8 minus fp16 | KLD | Same top token |
| --- | ---: | ---: | ---: |
| chats | +0.0057 ± 0.0090 | 0.0134 | 97.45% |
| code | +0.0027 ± 0.0019 | 0.0019 | 98.60% |

The loss was higher with `fp8` in both. Whether that is chance, two texts cannot say. Nothing beyond 120,000 tokens was measured.

## Reproduce

```sh
basalt-bench --model Mistral-5-Nano-Preview-MXFP4.basalt --quality ref_mistral5_nano_assistant.safetensors --quality-max-context 34000
```

The reference file and corpus are the `mistral5-nano-preview/` folder of
[jesdga/basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2) ([scoring a pack](quality-suite.md#score-a-basalt-pack)).
