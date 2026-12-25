# Qwen3.8-27B on GTX 10, RTX 20 and RTX 30 cards

An old-GPU build runs the dense Qwen models (`qwen35`: Qwen3.8-27B, Qwen3.5) on a runtime of its own,
`src/models/qwen35/oldgpu`, with the shared kernels of `src/oldgpu`. The upstream runtime needs FP8 and FP4 tensor cores.
`qwen35moe` still uses the older path.

## Pack

Any llama.cpp GGUF of the model converts without a change to its weights:

```sh
python3 tools/convert/convert.py --gguf Qwen3.8-27B-UD-Q3_K_XL.gguf --out Qwen3.8-27B-UD-Q3_K_XL.basalt \
    --preserve-dense-quants --compat-bf16
```

`--preserve-dense-quants` keeps every projection in the type the GGUF has. `--compat-bf16` rounds the token embedding and the
48-row a and b projections to BF16. The MTP layer comes along when the GGUF has it, and it drafts. Which types run fast:
[tensor types](TENSOR_TYPES.md). The NVFP4 packs of the [model's page](../models/qwen38-27b.md) do not load here.

## Cards

- **Two cards:** `--gpu 0,1 --gpu-mode split`. The first card holds the first layers and the second the rest with the output head and
  the drafter. The cut leaves both cards about the same free memory; `--gpu-share` sets it by hand. While the second card reads one
  chunk of a prompt, the first already works on the next.
- **One card that is too small:** the MLPs that do not fit stay in page-locked RAM. While tokens are generated the CPU computes them; for a
  prompt they are copied to the card chunk by chunk (2,048 tokens instead of 512). An MLP in BF16 cannot stay there.
- The log line `card N: layers A to B, M of their MLPs in host memory` says what was chosen. No flag is needed.

`--max-context` is 16,384 unless given. The KV cache is fp16 and takes 64 KiB a position over the 16 attention layers.

## Output

The arithmetic goes by how many prompt tokens are read in one go, which is what a request adds after the cached beginning of its
conversation; the server also stops at its checkpoints, so the last few tokens of a long prompt are often read by themselves.

- Up to 64 tokens, and every generated token, are computed in FP32. Their bits are the same on every card, wherever the layers are cut,
  however many MLPs are in host memory, and with or without drafting.
- More than 64 tokens round the activations to 8 bits for the integer products, and use FP16 tensor cores for attention and for BF16 and
  MXFP8 matrices. This holds for all of them, whatever the chunk size and wherever an MLP sits. When a GTX 10 or GTX 16 card takes part, no
  card uses the FP16 cores.

## Drafting

`--spec N` checks windows of up to 4 tokens; `--spec 0` turns drafting off. A draft reads only the first 65,536 rows of the output head,
since token ids run roughly by frequency; a wrong draft costs time and never changes the text.

## Speed

Qwen3.8-27B UD-Q3_K_XL (15.2 GB) on an RTX 3070 (220 W, layers 0 to 40) and an RTX 2070 SUPER (215 W, layers 41 to 63), no MLP in host memory,
commit 15ebd9db8, one run each:

| | tok/s |
| --- | --- |
| 128 tokens after a prompt of 640, without drafting | 21.9 |
| the same with drafting, 83 of 141 drafts accepted | 35.2 |
| reading a prompt of 8,192 tokens | 1,280 |

The two cards take turns on a generated token, and nearly all of it is reading the weights once. On one card with MLPs in host memory the
CPU's memory decides; that has been checked for equal output (RTX 2070, GTX 1080) but not timed.

The small Qwen3.5 models fit a card of 6 GB. On a GTX 1660 SUPER (130 W, PCIe 3.0 x16), context 17,000, without drafting, no MLP in host memory,
commit ebe81a749, tok/s, mean of two cold runs, 128 tokens written:

| | Reading 2,047 | Writing after it | Reading 15,999 | Writing after it |
| --- | --- | --- | --- | --- |
| Qwen3.5-4B UD-Q4_K_XL | 769 | 75 | 604 | 68 |
| Qwen3.5-9B UD-IQ3_XXS | 503 | 35 | 428 | 34 |
| Qwen3.5-9B IQ4_XS | 526 | 39 | 445 | 37 |

With a context of 32,768 the two smaller packs still fit that card whole. All three start with 65,536, the 9B ones with 8 and 20 of their 32
MLPs in host memory (not timed). With 131,072 none starts, and the error says how much memory is missing.

## Not there yet

One conversation at a time, no images, no `--kv` but fp16, no `--kv-resident`, no rope scaling, and at most two cards.
