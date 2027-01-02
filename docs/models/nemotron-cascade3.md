# Nemotron Cascade 3 30B A3B

NVIDIA's **Nemotron-Labs-Cascade-3-30B-A3B** (GGUF architecture `nemotron_h_moe`, HF `nvidia/Nemotron-Labs-Cascade-3-30B-A3B`,
OpenMDW License Agreement 1.1): 31.58B parameters, about 3B active a token, text only. It is a hybrid stack of 52 blocks:
23 Mamba-2 layers (`M`), 23 gateless ReLU^2 MoE layers (`E`, 128 experts top-6 plus one shared expert, router sigmoid with
selection-only bias and scale 2.5), and 6 NoPE GQA attention layers (`*`, 32 query / 2 KV heads of 128). Pattern:
`MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME`. Adapter and pack reader: `src/models/nemotronh/`, the runtime: `src/models/nemotronh/oldgpu/`.

## Pack

No published `.basalt` pack: convert a `nemotron_h_moe` GGUF ([the rule](../model-file/nemotron-h.md)). In the toolkit's folder,
with a program built with `nemotronh` in `BASALT_MODELS` or with every model (the README's example builds two others):

```sh
uv tool run --from huggingface-hub hf download Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF cascade-3-Q4_0-experts-Q8_0.gguf --local-dir models
.venv/bin/python tools/convert/convert.py --gguf models/cascade-3-Q4_0-experts-Q8_0.gguf \
    --out models/cascade-3-Q4_0-experts-Q8_0.basalt --name "Nemotron Cascade 3"
```

The GGUF has 18.9 GB and the pack 19.0 GB, so 38 GB of disk while both are there. The pack does not need the GGUF.

The runtime takes one layout, that of this file: every dense matrix and the token table in Q8_0, the
router and all 1-D tensors in FP32. It refuses other types for these at load. The routed experts have run in Q4_0 only.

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

The runtime is in the builds with `TEGEL_PROFILE=modern` (RTX 20 and 30) and `legacy` (GTX 10). It has one slot, `--kv fp16`, and
takes text only. The model has run on a GTX 1080 Ti, an RTX 3070, an RTX 2070 SUPER, on the last two together, and on one and two RTX 3060 12 GB.

- **Two cards**, `--gpu 0,1 --gpu-mode split`: the second card holds the later layers, and a prompt's chunks run on both at once. On two
  RTX 3060 all routed experts fit in VRAM, with 28 and 24 layers. The logits after 64 and after 2,048 tokens are bit for bit those of
  either card alone.

Measured on that machine through the server, two prompts each, with the same text on one card and on two (commit 6ee00e193, each
card limited to 120 W of its 170 W, PCIe 3.0 x16, the program pinned to 20 cores of two Xeon E5-2673 v4; Q4_0 experts, prompts read
cold, 256 tokens written):

| Prompt, context | Cards | Experts in VRAM | Prompt | Writing |
|---|---|---|---|---|
| 1,919 tokens, 4,096 | 1 | 1,475 of 2,944 | 1.09 and 0.84 s | 50.1 and 54.8 tok/s |
| | 2 | all | 0.80 and 0.80 s | 90.8 and 90.8 tok/s |
| 16,080 tokens, 32,768 | 1 | 1,445 of 2,944 | 7.13 and 7.12 s | 48.7 and 51.1 tok/s |
| | 2 | all | 6.30 and 5.90 s | 84.2 and 85.3 tok/s |

On one **GTX 1080 Ti** 11 GB (250 W, PCIe 3.0 x16, Core i5-8500 with 5.76 CPUs for the container; commit d7e754749) with a context of 8,192,
1,326 of 2,944 experts lay in VRAM. It read prompts of 1,988 tokens at 918 and 1,161 tok/s, the first right after the start, and wrote 128
tokens at 46.1 and 50.9 tok/s. A short chat and two summaries read right; its logits have not been compared with a reference.

How it works:

- The dense weights (1.96 GB) and the state are on the card; the token table is read from the pack in RAM. What VRAM is left
  holds routed experts, the most used ones; the others are kept in page-locked RAM, 16.5 GB for all of them.
- A prompt is read in chunks of 8,192 rows on one card and 4,096 on two, or of the length `--prefill` gives (same tokens with 4,096, 3,584 and 1,536, 15,000 tokens read, and with 8,192 and 4,096, 26,000 read). Experts that are not on the card are uploaded for the chunk. For a decoded row the
  CPU computes most of them.
- The buffers of a chunk over 512 rows lie in places that hold experts the rest of the time. On two RTX 3070 8 GB (120 W each, PCIe 3.0 x16,
  context 8,192) that made room for 2,098 instead of 1,785 of the 2,944 experts and wrote 4 % faster, with the same output (commit e65fc3b5d, two runs each):

| Prompt tokens, written | Reading | Writing | Writing without it |
|---|---|---|---|
| 2,048, 600 | 3,077 and 3,062 tok/s | 99.3 and 99.4 tok/s | 95.9 and 95.8 tok/s |
| 8,000, 128 | 4,195 and 4,186 tok/s | 93.2 and 93.1 tok/s | 89.4 and 89.4 tok/s |

- How the output is rounded, and how it compares with llama.cpp: [Nemotron Cascade 3 on old GPUs](../oldgpu/NEMOTRON_CASCADE3.md).
- After another chat, an earlier one comes back from RAM and only its new text is read. This ran on one RTX 2070 SUPER and on an RTX 3070 with an
  RTX 2070 SUPER (commit da133bf5f): a chat of 5,000 tokens, another chat, then the first one again with 500 more. All 5,000 tokens were kept, and
  the last 40 rows of logits were bit for bit those of a chat that had stayed on the card. The same held after a cancelled prompt.
- With `--conversation-cache-disk-mib` a chat also comes back after a new start, even if that one divides the layers between two cards
  elsewhere. One run on the same two cards: 4,999 of the 5,000 tokens were kept. The one read again counts as part of the new prompt and is rounded, so the logits differ
  slightly (mean KL 0.0032 over 40 rows, the top token the same in all).
- The model has no draft layer. Where a reply repeats text of its conversation, a file written out again for example, the server verifies
  several tokens a pass (prompt lookup): `--spec N` rows at first (2 to 8, default 4), up to 16 while the copies hold. `--spec 0`,
  `--suffix-draft 0` or `--reproducible` turn it off. The tokens are those of plain decoding. How that was checked and
  what it gains: [Nemotron Cascade 3 on old GPUs](../oldgpu/NEMOTRON_CASCADE3.md#windows-for-repeated-text).
- Not there: several slots, a drafter, quantized KV, `--route-tail-skip` and `--route-prior`.
