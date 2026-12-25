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
  the drafter. The faster card gets more layers, as far as both cards hold theirs; `--gpu-share` sets the cut by hand. While the second card reads one
  chunk of a prompt, the first already works on the next.
- **One card that is too small:** the MLPs that do not fit stay in page-locked RAM. While tokens are generated the CPU computes them; for a
  prompt they are copied to the card chunk by chunk (2,048 tokens instead of 512).
- The log line `card N: layers A to B, M of their MLPs in host memory` says what was chosen. No flag is needed.

`--max-context` is 16,384 unless given. The KV cache is fp16 and takes 64 KiB a position over the 16 attention layers.

## Output

- Generated tokens and prompt chunks of up to 64 tokens are computed in FP32. Their bits do not depend on the card, on where the layers
  are cut, on how many MLPs the CPU has, or on drafting.
- Longer prompt chunks round the activations to 8 bits for the integer tensor cores (byte dot products on GTX 10) and use FP16
  tensor cores for attention. Turing and Ampere cards round alike there; GTX 10 computes that attention in FP32.

## Drafting

`--spec N` checks windows of up to 4 tokens; `--spec 0` turns drafting off. A draft reads only the first 65,536 rows of the output head,
since token ids run roughly by frequency; a wrong draft costs time and never changes the text.

## Not there yet

One conversation at a time, no images, no `--kv` but fp16, no `--kv-resident`, no rope scaling, and at most two cards.
