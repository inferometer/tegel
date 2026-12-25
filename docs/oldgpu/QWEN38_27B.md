# Qwen3.8-27B on GTX 10, RTX 20 and RTX 30 cards

An old-GPU build runs the dense Qwen models (`qwen35`: Qwen3.8-27B, Qwen3.5) on a runtime of its own,
`src/models/qwen35/oldgpu`, with the shared kernels of `src/oldgpu`. The upstream runtime needs FP8 and FP4 tensor cores.
`qwen35moe` still uses the older path.

## Pack

A llama.cpp GGUF of the model converts without a change to its weights when they are in Q8_0, Q2_K to Q6_K, Q4_0 to Q5_1 or IQ2 to
IQ4. In the toolkit's folder, after the build of the [README](../../README.md) with `qwen35` in `BASALT_MODELS` (its example builds
two other models), or with every model:

```sh
uv tool run --from huggingface-hub hf download unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-UD-Q3_K_XL.gguf --local-dir models
.venv/bin/python tools/convert/convert.py --gguf models/Qwen3.8-27B-UD-Q3_K_XL.gguf \
    --out models/Qwen3.8-27B-UD-Q3_K_XL.basalt --preserve-dense-quants --compat-bf16
bin/basalt serve models/Qwen3.8-27B-UD-Q3_K_XL.basalt --gpu 0,1 --gpu-mode split
```

The GGUF has 13.1 GB and the pack 15.2 GB, so 28.3 GB of disk while both are there. The pack does not need the GGUF.

`--preserve-dense-quants` keeps every projection in the type the GGUF has, except IQ1_S and IQ1_M. Those are decoded and stored as
Q8_0, so the pack gets much larger than the GGUF. A GGUF with Q2_0 tensors does not convert yet. `--compat-bf16` rounds the token
embedding and the 48-row a and b projections to BF16. The MTP layer comes along when the GGUF has it, and it drafts. Which types run
fast: [tensor types](TENSOR_TYPES.md).

The NVFP4 pack of the [model's page](../models/qwen38-27b.md) (21 GB) loads as it is, without a conversion. It has been tried on
one RTX 2070 SUPER only, with 57 of its 64 MLPs in host memory, where it read and continued a text of 640 tokens. Its speed has not been
measured.

## Cards

- **Two cards:** `--gpu 0,1 --gpu-mode split`. The first card holds the first layers and the second the rest with the output head and
  the drafter. The cut leaves both cards about the same free memory; `--gpu-share` sets it by hand. While the second card reads one
  chunk of a prompt, the first already works on the next.
- **One card that is too small:** the MLPs that do not fit stay in page-locked RAM. While tokens are generated the CPU computes some of them and the
  card the others, which are copied to it ahead of the layers, so that the CPU and the link work at once; for a
  prompt all are copied to the card chunk by chunk (2,048 tokens instead of 512). An MLP in BF16 cannot stay there.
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
commit 15ebd9db8, one run each. Generation with `--max-context 4096`, the prompt of 8,192 with 9216, both cut by hand with
`--gpu-share 41,23`:

| | tok/s |
| --- | --- |
| 128 tokens after a prompt of 640, without drafting | 21.9 |
| the same with drafting, 83 of 141 drafts accepted | 35.2 |
| reading a prompt of 8,192 tokens | 1,280 |

The two cards take turns on a generated token, and nearly all of it is reading the weights once.

A larger context leaves less of the cards for the layers, 64 KiB a position, so a cut set by hand for one context can be wrong for another:
with the same `41,23` and a context of 16,384, 6 MLPs of the RTX 3070 went to host memory while the RTX 2070 SUPER had 1.2 GiB free.

**One 11 GB card leaves 20 to 25 MLPs to the CPU.** On a GTX 1080 Ti (250 W, PCIe 3.0 x16, Core i5-8500 with 5.76 CPUs for the container) with a
context of 8,192, commit d7e754749, through the server, prompts of 1,983 tokens read cold and 128 tokens written, two runs each:

| | MLPs in host memory | reading, tok/s | writing, tok/s |
| --- | --- | --- | --- |
| with drafting, 64 of 79 and 62 of 73 drafts accepted | 25 of 64 | 289 and 309 | 5.1 and 5.4 |
| `--spec 0` | 20 of 64 | 314 and 313 | 4.6 and 4.5 |

**One 8 GB card is slow with this pack.** On an RTX 2070 SUPER alone with a context of 16,384, 59 of the 64 MLPs were in host memory. With the CPU
computing all of those for every token (commit 60dd9bf2d, before the link took a part of them) the server wrote about 1 tok/s, with drafting, 64 tokens after a prompt of 1,381. Other work kept the
CPU (Ryzen 5 3600XT) busy meanwhile; a timing on an idle PC is still to come. Two cards, or a smaller quant that leaves fewer MLPs in host
memory, are the better choice.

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
