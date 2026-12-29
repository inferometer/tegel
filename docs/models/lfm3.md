# LFM3 1.7B

LiquidAI's **LFM3-1.7B** (GGUF architecture `lfm3`, [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-1.7B)): a small dense
model for chat, tools and notes, text only. It runs on RTX 20 and RTX 30 cards beside other work: with a context of 32,768 it needs
1.5 GiB of VRAM, 1.8 GiB with its drafter. Adapter and pack reader: `src/models/lfm3/`, the runtime: `src/models/lfm3/oldgpu/`.

## Pack

No published `.basalt` pack: convert LiquidAI's GGUF, with its DFlash 2 drafter or without. In the toolkit's folder, with a program built with
`lfm3` in `BASALT_MODELS` or with every model:

```sh
uv tool run --from huggingface-hub hf download LiquidAI/LFM3-1.7B-GGUF LFM3-1.7B-QAD-Q4_0.gguf --local-dir models
uv tool run --from huggingface-hub hf download LiquidAI/LFM3-1.7B-DFlash2-GGUF LFM3-1.7B-DFlash2-Q4_0.gguf --local-dir models
.venv/bin/python tools/convert/convert.py --gguf models/LFM3-1.7B-QAD-Q4_0.gguf --drafter models/LFM3-1.7B-DFlash2-Q4_0.gguf \
    --out models/LFM3-1.7B-QAD-Q4_0-DFlash2.basalt
```

The pack has 1.2 GB, or 1.06 GB without `--drafter`, and does not need the GGUFs. Every tensor keeps its GGUF type and bytes. Run so far: these
files, with the layers in Q4_0 and the token table, which is also the output head, in Q6_K. The licence allows commercial use only
below a yearly revenue of 10 million US dollars.

## Architecture

- **24 layers** of width 2,048, each a mixer and a gated SiLU MLP of 7,680, with an RMS norm before and after both.
- **Short convolution** (13 layers): `b | c | x` from one matrix, a causal depthwise convolution of 7 taps over `b x`, times `c`.
- **Attention** (11 layers): 16 query and 4 key heads of 128 values, norms on queries and keys, and a sigmoid gate a head. Six layers
  see the whole text and turn 32 of the 64 rotary pairs (base 1,000,000); five see the last 256 positions (base 10,000).
- **Tokenizer:** Llama 3's split with `ignore_merges`, which llama.cpp names `lfm2`. **Chat:** ChatML, `<think>`, and
  `<tool_call><function=...>` calls.

## Running it

```sh
bin/tegel serve models/LFM3-1.7B-QAD-Q4_0-DFlash2.basalt --max-context 32768
```

One card, one conversation at a time (others wait and are kept in RAM), `--kv fp16`. The prompt attention with tensor cores is for RTX 20 and later.
A GTX 10 or GTX 16 card would take the shared FP32 attention instead; that has not been tried on such a card. It has run on an RTX 2060; for
RTX 30 it is compiled, not run.

**The drafter** is used when the pack holds it and it fits; otherwise the log says `no room for the drafter beside the model`, and a
smaller `--max-context` makes room. Without it a server still verifies what a reply repeats of its conversation (prompt lookup).

## Accuracy

The reference is a forward in FP32 over the GGUF's weights, written in NumPy apart from the engine. Compared are the full logits of
one text (documentation and source code) on an RTX 2060, prompts read in chunks of 512 rows:

| Rows compared | Arithmetic | Mean KL | Median | Largest | Same top token |
|---|---|---|---|---|---|
| 2,048 of 2,048 | FP32 | 0.000001 | 0.000000 | 0.0000 | 2,046 |
| | long prompt | 0.00176 ± 0.00014 | 0.00113 | 0.083 | 2,008 |
| the last 1,024 of 16,000 | FP32, after a long prompt | 0.00018 ± 0.00003 | 0.00009 | 0.0093 | 1,018 |
| | long prompt | 0.00117 ± 0.00006 | 0.00084 | 0.021 | 1,003 |
| the last 1,024 of 32,000 | long prompt | 0.00069 ± 0.00004 | 0.00048 | 0.012 | 1,012 |

- **FP32:** prompts that add up to 64 tokens, and generated tokens of a pack without a drafter.
- **Long prompt:** activations rounded to 8 bits for the integer products, and FP16 tensor cores for attention.
- **With the drafter** generated tokens take the long prompt's arithmetic too, since a window of 16 rows costs 11 ms there and 25 ms in FP32 (RTX
  2060). `--spec 0` turns drafting and this off.
- In each arithmetic a row has the same bits however the tokens are divided into calls: the first text gave the same logits in forwards of
  16 and of 512 rows.

The kernels have a test of their own, `lfm3_oldgpu_parity`, against double precision.

## Speed

RTX 2060 6 GB (172 W, PCIe 3.0 x16) that also drives a desktop, through the server, greedy, commit 9211044b2. Prompts of random words read cold, then
128 tokens written, two runs each:

| Pack | Prompt tokens | Reading, tok/s | Writing, tok/s |
|---|---|---|---|
| without the drafter, context 32,768 | 1,784 and 1,790 | 6,478 and 6,015 | 164.0 and 162.8 |
| | 14,255 and 14,281 | 6,207 and 6,120 | 147.5 and 148.7 |
| with it, context 16,384 | 1,786 and 1,777 | 6,300 and 5,768 | 171.9 and 149.5 |
| | 14,201 | 6,001 and 5,817 | 107.6 and 119.6 |

What the drafter gains depends on the text. Whole replies of up to 500 tokens to short questions, two runs each:

| Reply | Without the drafter | With it |
|---|---|---|
| a story | 166 and 166 tok/s | 202 and 201 |
| a calculation in steps | 174 and 174 | 362 and 362 |
| new code | 187 and 188 | 396 and 407 |
| a file written again with one change | 436 and 444 | 1,338 and 1,429 |

After a long prompt of random words it lost: the drafts are rarely right there, and a refused window costs more than a token.
