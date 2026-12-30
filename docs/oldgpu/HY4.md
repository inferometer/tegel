# Hy4-flash and Hy4.1-flash on GTX 10, RTX 20 and RTX 30 cards

An old-GPU build has a runtime of its own for both models, `src/models/hy4flash/oldgpu`, on the shared kernels of `src/oldgpu`.
The upstream runtime needs FP8 and FP4 tensor cores and CUDA graphs of sm_80 and later.

**State: Hy4.1-flash answers on two 8 GB cards; its accuracy has not been measured.** On 29 December 2026 the GSQ-RCO IQ2_XXS
pack answered five chat questions sensibly on an RTX 3070 with an RTX 2070 SUPER (split, contexts of 8K and 128K), and this
model's kernels passed their parity tests on both cards. Its logits have not been compared with llama.cpp's yet, Hy4-flash itself
has not run, and no GTX 10 card has run either model: that program is compiled and linked only.

Speed on that pair (220 and 240 W, 128K context, FP16 K/V, no drafts, greedy; each prompt read cold, then 128 tokens written; two
runs each on 30 December, the same texts from both programs):

| Prompt | Read, 7efb1b2d2 | Read, 49a487b08 | Written, 7efb1b2d2 | Written, 49a487b08 |
|---|---|---|---|---|
| 2,048 tokens | 203 tok/s | 302 tok/s | 137.6 ms a token, 7.3 tok/s | 53.8 ms, 18.6 tok/s |
| 8,192 tokens | 247 tok/s | 365 tok/s | 135.8 ms a token, 7.4 tok/s | 52.3 ms, 19.1 tok/s |

What lies between the two is "A written token's small kernels" below.

## What the model is

42 layers of width 3,072 over four residual streams (hyper-connections), each layer a latent attention and a feed-forward part:

- **Attention.** A query goes through a 1,024-wide bottleneck, a key and value row through a 576-wide one (512 latent values and
  64 rotated ones); a key and value matrix per head lifts the latent. 12 layers are sparse: 32 heads over the 2,048 positions an
  indexer picks (16 heads of 128 values, a pooled key per 4 positions, the best 511 groups and the row's own tail). 30 layers
  attend a window of the last 512 positions with 64 heads.
- **Feed-forward.** Block 0 is a plain FFN of 13,824. Layers 1 to 41 route each row to 16 of 512 experts in a latent of 1,536,
  beside a shared expert.
- **Engram.** Layers 1, 11, 21 and 31 add 16 rows of a table of 660 million rows, picked by hashes of the last tokens.

## Pack

The program has to be built with `hy4flash` in `BASALT_MODELS`, or with every model.

`tools/convert/convert.py --gguf FIRST.gguf --hf-dir DIR --out NAME.basalt` takes the GGUFs of llama.cpp's `hy_v4_flash`
architecture; `DIR` holds the model's `config.json` and `LICENSE` from Hugging Face (the Hy4.1 start profile is chosen by that
config). The converter changes three things for the small files:

- **Q1_0 experts** (an FP16 step and 128 signs a block, in the two smallest GSQ-RCO builds) are stored as Q2_0 rows of the same
  values: a block becomes two with its step and the codes for +1 and -1. The values are exact and the rows take twice the bytes
  (2.25 bits a weight for those tensors). The engine has products for Q2_0 on the cards, on the CPU and in a prompt's integer
  tiles; it has none for Q1_0.
- **The Engram table stays as the file has it:** BF16 (the checkpoint's own values, 192 bytes a row), IQ4_NL (54 bytes) or
  E4M3 (96 bytes, Basalt's rounding). The start says which one a pack holds. The model was trained with a BF16 table; the
  two others are roundings somebody else made, and their price has not been measured here.
- **A next-n block is not needed.** The small files have none.

A pack is a copy: converting needs the GGUF's size again on the disk, the Engram table included (35.6 GB as IQ4_NL, 126.7 GB as
BF16). `--table-beside` leaves the table where it is: the pack then names the GGUF that holds it and where its first row
lies, and that file has to stay in the pack's folder under its name (the start checks its size and says so when it is gone).
The rest of that GGUF is not read. A GSQ-RCO file has no table of its own (its publisher ships one in BF16 apart); `--ple FILE`
names the GGUF that holds it, as llama.cpp's `--ple` does, and that may be a shard of another build. Counted from the headers
for the GSQ-RCO IQ2_XXS file with the IQ4_NL table of the 64.5G build: a pack of 52.8 GB instead of 88.4 GB.

## Memory

Counts from the published files' headers, not measurements:

| Part | Bytes | Where |
|---|---|---|
| Dense matrices | 6.0 GiB (GSQ-RCO builds), 7.1 GiB (all Q8_0 with a BF16 head) | the cards, by layer |
| Token embedding | 0.4 to 0.7 GiB | RAM |
| K/V of the 12 sparse layers | 13,824 + 768 bytes a position in FP16: 1.79 GiB at 128K | the card that runs the layer; grows with the chat |
| Window rings and indexer rows | 24 MiB | the cards; this is the state a checkpoint keeps |
| Experts | 39.0 GiB in the pack (GSQ-RCO IQ2_XXS; 34.7 GiB in its GGUF, whose Q1_0 rows are stored as Q2_0) to 53 GiB (IQ3_XXS) | what fits beside the rest on the cards, the others in RAM |
| Engram table | 35.6 to 126.7 GB | the file; 64 rows a token are read from it |

The dense part and the K/V of a long context do not fit one 8 GB card together, so on two such cards the split is tried before
the helper.

Measured on an RTX 3070 with an RTX 2070 SUPER (8 GB each, split) and the GSQ-RCO IQ2_XXS pack of Hy4.1-flash (52.8 GB, the
table left in its GGUF): the cards hold 3,398 of the 20,992 experts, and the program holds 37.3 GiB of RAM that cannot give way
at an 8K context and 39.0 GiB at 128K (the experts off the cards, 2 GiB of page-locked rows and the program itself; the load
takes about two minutes from a SATA SSD). The shared tier of experts takes the available RAM less `--ram-reserve-mib`, so on a
PC with 60 GB a larger reserve than the default 2,048 keeps the desktop usable; experts beyond it are read from the SSD.

The start order of the experts comes from `data/profiles/hy41flash-42x512.prof` (Hy4-flash: `hy4flash-42x512.prof`), for a pack
made from a GGUF as for one made from the checkpoint.

## Cards

- **One card:** every layer on it. Where the context does not fit beside the dense matrices (128K on 8 GB), the start is
  refused with the bytes the layers take and the bytes that are free; a smaller `--max-context` is the way then.
- **Two cards, split** (`--gpu 0,1 --gpu-mode split`): the first card runs the first layers, the second the rest and the output
  matrix, each with its K/V, its rings and its experts. The four streams of a chunk's rows and their Engram rows go from card
  to card through page-locked RAM.
  Where to cut follows from both cards' speeds, timed at the start, so that the slower one is waited for as little as possible.
  The start prints them, the cut and the times it expects; `--gpu-share 25,17` gives the first card 25 layers.
- **Two cards, helper** (`--gpu 0,1 --gpu-mode peer`): the second card holds and computes experts only.
- **`--gpu-mode auto`** tries the split first.

## K/V

FP16 rows by default: the checkpoint is BF16 and names no K/V rounding. `--kv fp8` stores the latent as E4M3 with a power-of-two scale
for each 128 values (four a row), the row vLLM serves this model with (8,640 against 14,592 bytes a position); it changes the output a little, upstream measured
+0.0043 KLD on its cards, and it is off unless asked for. The window layers' rings are always FP16.

The sparse layers' rows start small and grow into the places of experts as the chat gets longer.

## Prompt chunks

A prompt is read in chunks of up to 4,096 tokens, shorter where a card lacks the room. `--prefill N` names the longest chunk
(512 or more, in whole 512s); the output does not depend on it. A shorter chunk leaves more places to the experts and brings
missed ones up more often.

On two cards the engine picks the lengths itself, by the times it took at the start: while the first card reads the first chunk the
second waits, and the first waits through the last one, so a prompt of a few chunks is read a little sooner in shorter ones. Each
chunk brings the missing experts up again, so a long prompt keeps 4,096. Read in tokens a second, RTX 3070 with RTX 2070 SUPER,
128K context, chunks of a fixed length on one start (31 December, same texts; the engine's choice in bold, a short rest read with
the chunk before it):

| Prompt | 1,024 | 2,048 | 2,560 | 3,072 | 4,096 |
|---|---|---|---|---|---|
| 2,048 tokens | 444 | **552** | - | - | - |
| 8,192 tokens (means of two but for 1,024) | 578 | 844 | **859** | 851 | 827 |
| 16,384 tokens | - | - | 939 | chosen, not measured yet | 895 |
| 32,768 tokens | - | 886 | 917 | 929 | **975** |

## A written token's small kernels

One row gives a card little to do at a time, and a kernel that puts it into one block keeps one of 20 to 46 multiprocessors busy.
Three parts are therefore spread over the card, with the same terms in the same order and so the same bits as the kernels before.
The kernels' own times, former against new, times their launches a token come to 80 of the 83 ms that a token became shorter:

- **Router, indexer's head weights, key and value matrix per head** (`src/oldgpu/laned_product.*`): BF16 weights lie as a warp reads
  them, 32 outputs side by side with four weights each. The checkpoint's routers and indexer weights are FP32 values that BF16
  holds exactly; the start checks every value and reads such a matrix as BF16, any other as FP32. A router's product took 1.0 ms
  and takes 0.015; it ran 41 times a token and was half of the gain.
- **Latent attention of up to 16 rows** (`src/oldgpu/mla_few.cu`): scores, weights and sums are launches of their own. The sums go
  over the cells one after the other, so 16 cells are read ahead of them. A sparse layer: 1.37 to 0.12 ms, a window layer: 0.35 to 0.04.
- **Hyper-connection coefficients** (`src/oldgpu/hyper.cu`): one pass over the streams for all projections.

## A prompt's small kernels

A trace of 8,192 tokens showed the second card, an RTX 2070 SUPER, at work for 17.9 of the 22 seconds, 7.7 of them in the latent
attention. Its warps read 16 bytes of a line at a time. The same goes for the indexer, whose time also grows with the text. Three
kernels were rewritten with the same products in the same order; the parity tests compare the bits with the kernels before.

| 128 rows, microseconds | RTX 3070 | RTX 2070 SUPER |
|---|---|---|
| Attention of a window layer (`mla_cores.cu`) | 2,199 to 612 | 4,763 to 789 |
| Attention of a sparse layer | 4,456 to 1,152 | 9,755 to 1,382 |
| Indexer's scores at 8K tokens (`pooled_index.cu`) | 1,020 to 129 | 2,309 to 201 |
| Indexer's scores at 128K tokens | 15,349 to 2,074 | 34,396 to 3,169 |
| One written row's scores at 128K tokens | 518 to 49 | 1,197 to 58 |

The products per head of a prompt (`laned_product.cu`) read a matrix once for 64 rows and an input once for eight outputs.

## What is not there yet

- **The model's drafters** (DFly2 of Hy4-flash, DFly2.1 of Hy4.1-flash). `--spec N` still verifies windows of up to 8 rows with
  drafts copied from the context.
- **Images.** `--vision` is refused.
- **More than one conversation at a time.**
- **`--ple-io ram`, `--route-prior`.** Refused with a sentence. `--route-tail-skip` skips experts and is refused for good.
- **Tensor-core forms of the products per head and of the indexer.** They run in FP32 in prompts of any length. The matrices
  of `oldgpu::Dense`, the experts and, on cards with FP16 tensor cores (RTX 20 and later), the latent attention itself take
  the cores in a long prompt: the attention's query as two FP16 halves, its weights rounded to FP16 once
  (`mla::attend_cores`). GTX 10 cards and sparse layers with `--kv fp8` keep the FP32 attention.
- **One 8 GB card at 128K.** It would need block 0's FFN and the Engram projections on the CPU.

## Tests

`hy4flash_oldgpu_parity`, `oldgpu_mla_parity`, `oldgpu_heads_product_parity` and `oldgpu_pooled_index_parity` hold each new
kernel against a double-precision host reference with a tolerance, and check on the card that a row alone and the same row in
a batch give the same bits. `oldgpu_laned_product_parity` and `oldgpu_hyper_parity` compare with host twins bit for bit; the
first and `oldgpu_mla_parity` also with the kernels they had before, and print both kernels' times when called with `time`.
`oldgpu_token_rows_test` holds the rows of the embedding and the Engram table (Q8_0, BF16, IQ4_NL, E4M3 among its types)
against the formats' definitions on the host. `tools/convert/test_convert_hy4flash_small.py` converts a tiny file with Q1_0
experts and an IQ4_NL or BF16 Engram table and verifies the pack against its source.

## Sources

The model's arithmetic follows Basalt's `src/models/hy4flash` (MIT), read stage by stage; the layout of Q1_0 is llama.cpp's
`ggml-common.h` and `dequantize_row_q1_0` (MIT). The skeleton of stages, the tier of experts, the growing K/V and the split are
Tegel's shared `src/oldgpu`.
