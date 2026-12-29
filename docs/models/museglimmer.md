# Muse Glimmer 1.5

Meta's Muse Glimmer 1.5 30B (Apache-2.0): text, images and video, with Meta's DFlash 2 drafter. Runs with the same command
as any model: `basalt serve PACK`. What it supports next to the others: [models](index.md). Rounding and quality:
[precision](../precision/museglimmer.md).

## Pack

`Muse-Glimmer-1.5-30B-NVFP4.basalt` ([Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt), 17.98 GiB),
or build it from Meta's NVFP4 release and its `assistant` checkpoint (the drafter) with `tools/convert/convert.py
--checkpoint DIR --drafter DIR` (16.24 GiB without `--drafter`). Every tensor in it is the release's bytes, the vision
tower's included, and `convert.py --verify` checks that ([model file](../model-file/museglimmer.md)).

### STQ packs

Dense STQ-Trellis (`PAIR1`) packs use Hadamard-rotated trellis coding and adaptive per-projection mixed-bitrate
allocation directly from `meta-models/Muse-Glimmer-1.5-30B` BF16 (1.50 to 4.00 bpw, type IDs 192..212 in the `stq`
section) while keeping the token embedding, output head (`1.41 GiB`), norms, ViT-G/14 vision tower (`1.61 GiB`) and
DFlash 2 drafter (`1.74 GiB`) in their original formats ([model file](../model-file/museglimmer.md#stq-packs),
[precision](../precision/museglimmer.md#stq-packs)). They run on a single card or across cards with `--gpu-mode split`,
including `--spec 16`, `--max-running` continuous batching, and `--vision dynamic`. Published on
[Hugging Face](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt) (4-tier lineup):

| Pack | Avg bpw *(MLP / Attn)* | Text weights | File size | Target GPU tier |
|---|---:|---:|---:|---|
| `Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt` | 3.59 *(3.50 / 4.00)* | 11.93 GiB | 15.32 GiB | 24 GB / 2× 16 GB split *(or 1× 16 GB `--spec 0`)* |
| `Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt` | 3.09 *(3.00 / 3.50)* | 10.47 GiB | 13.86 GiB | 16 GB all-in *(+DFlash 2 + Vision + 128K KV)* |
| `Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt` | 2.59 *(2.50 / 3.00)* | 9.00 GiB | 12.39 GiB | 12 GB *(text + 128K KV)* / 16 GB *(all-in + 256K+ KV)* |
| `Muse-Glimmer-1.5-30B-STQ-2.00bpw-Attn2.50.basalt` | 2.09 *(2.00 / 2.50)* | 7.54 GiB | 10.93 GiB | 12 GB all-in *(+DFlash 2 + Vision + 128K KV)* |

Each `.basalt` file bundles both the `1.74 GiB` DFlash 2 drafter (loaded only when `--spec > 0`) and the `1.61 GiB`
vision tower (staged in pinned host RAM with `--vision dynamic`, `0 GiB` idle VRAM). Prefer `--kv int8` (`~0.31 GiB`
at 32K, `~0.95 GiB` at 128K) over `--kv nvfp4` to preserve STQ fidelity:

```sh
bin/basalt serve Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt --gpu 0,1 --gpu-mode split --kv int8 --max-context 524288 --spec 16 --vision dynamic
bin/basalt serve Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt --gpu 0 --kv int8 --max-context 131072 --spec 16 --vision dynamic --vram-reserve-mib 300
bin/basalt serve Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt --gpu 0 --kv int8 --max-context 131072 --spec 0
bin/basalt serve Muse-Glimmer-1.5-30B-STQ-2.00bpw-Attn2.50.basalt --gpu 0 --kv int8 --max-context 131072 --spec 16 --vision dynamic --vram-reserve-mib 300
```

## Architecture

The `museglimmer` architecture (code in `src/models/museglimmer`): 52 layers, 6,656 wide, dense.

- **Attention:** 32 query heads, 2 key/value heads of 128. Every fourth layer (3, 7, ..., 51) attends every position with
  no rotary positions; the other 39 attend a window of 2,048 with NeoX rotary positions. Queries and keys pass a weightless
  RMS norm, the queries scaled by a learned constant; a sigmoid gate per query channel on the attention's output.
- **MLP:** SwiGLU, 19,968 wide.
- **Norms:** centered RMS norms (weight 1 + w) before and after the attention and the MLP; the embedding's rows pass a
  weightless RMS norm.
- **Head:** 202,048 tokens, softcapped (`20 tanh(x / 20)` after a fixed scale).

## Arithmetic

- **Weights:** every product reads the release's NVFP4 codes, E4M3 scales and FP32 tensor scale as stored.
- **Decode:** the projections and the head read their weights once per window of up to 16 rows against bf16 activations;
  the attention splits each row's keys in chunks by its own position on the fp16 tensor cores (the query as two fp16 terms)
  and merges them, so a row's result does not depend on the rows beside it.
- **Prompt:** chunks of up to 2,048 positions, each ending at a multiple of 2,048 (a piece that ends within its chunk's
  first 16 rows runs as a decode window), so a prompt's rows get the same arithmetic in one call or in parts, unless a
  part ends within a chunk's first 16 rows. Every product runs W4A4 on the FP4 tensor cores: the MLP's activations
  rounded to NVFP4 with the release's static input scales (the SwiGLU and its rounding in one kernel), the attention
  projections' (the normed residual, the gated attention) with per-token scales. The attention runs flash style on the
  fp16 tensor cores. The chunk does not run the head.
- **Prompt precision, measured:** rows whose context was read as a prompt (every 32nd assistant row of the quality
  suite's conversations, 10,151 rows, `--kv int8`), against Meta's BF16 model and against the NVFP4 release
  as vLLM serves it (mean KLD over the top 256 / its p99 / same top-1):

  | prompt attention projections | vs BF16 | vs the NVFP4 release in vLLM |
  | --- | --- | --- |
  | W4A4, per-token scales (this path) | 0.0612 / 0.691 / 92.32% | 0.0430 / 0.472 / 93.60% |
  | A16 (the release's recipe) | 0.0534 / 0.618 / 92.77% | 0.0354 / 0.383 / 94.37% |

  Decode is A16 either way.
- **STQ packs (`PAIR1`):** decode windows (`T = 1..64`) decode trellis weights on the fly against FP16 activations using
  overflow-safe FP16 block-MMA accumulation with FP32 outer folding, preserving exact 32-bit row identity across batch and
  window widths, CUDA graph replay, and `--gpu-mode split`. Prompt chunks run block-scaled MXFP8 (`mxf8f6f4`, FP32
  accumulation) with row-invariant chunk splits and alias STQ activation scratch onto dead attention buffers.

## Memory

Weights 14.6 GiB on the main card. Each slot's caches: the 39 window layers keep rings of 4,096 positions (the window and
a chunk; 156 MiB with fp16 keys and values), and the 13 global layers grow with `--max-context`, up to 1,048,576:

| `--kv` | per position (13 global layers) | a cell (a layer's keys, or values, at one position) |
| --- | --- | --- |
| `fp16` (default) | 13 KiB | 512 bytes |
| `int8` | 6.9 KiB | 272 bytes: 256 signed codes, an fp16 scale per 64 channels |
| `fp8` | 6.5 KiB | 256 bytes, unit-scale E4M3 |
| `nvfp4` | 3.7 KiB | 144 bytes: 128 bytes of E2M1 codes (two channels a byte) and 16 E4M3 scale bytes, a scale per 16 channels |

`nvfp4` is Meta's recipe for the release (its model card and GETTING_STARTED: global layers NVFP4 in 1x16 blocks without a
tensor scale, sliding-window layers BF16): only the 13 global layers' cells are quantized, and the 39 rings stay fp16. A
group's scale is its largest magnitude divided by 6 rounded to E4M3, and each channel takes the nearest E2M1 code
(0, 0.5, 1, 1.5, 2, 3, 4 or 6, ties to the even code) against that scale; a decoded value is exact in fp16. `fp8` and `int8`
quantize the rings too. Every reader decodes the cells to fp16 tiles for the same attention: a decode window, a prompt chunk
(the same tensor-core kernel), the slots' batch windows, a split's cards, a parked conversation's cells (stored as
quantized) and a tree window's kept path.

## Slots

One request runs at a time unless `--max-running N` asks for up to 64 ([running](../running.md#concurrent-requests)). A
slot's caches, its logits and the drafter's rings come from the KV pool ([continuous batching](../architecture/continuous.md))
while it holds a conversation, beside one conversation of the whole `--max-context`, so an idle slot costs only a few
small buffers; the batch windows' scratch is sized for N slots' rows. `--kv-pool N` and `--kv-pool full` hold a floor as
for every pooled model, and a start whose `--max-context` or floor does not fit is refused with the numbers.

The running slots decode together in batch windows of up to 64 rows, which read the weights once. A request's tokens and
log probabilities are the same alone and batched, drafted or not (greedy). Below 16 running slots each slot drafts into
its share of the window's rows, and the slots' drafter blocks run together in passes of four; from 16 slots a round takes
one row a slot without drafts, which is faster there, and those rounds skip the drafter's view of the rows: once fewer
slots run, a slot's drafter reads its context from its first drafted round on.

## Drafter

A pack converted with `--drafter` carries Meta's DFlash 2 drafter (`dflash.*`, 1.74 GiB):
five layers that read the target's hidden rows at layers 1, 13, 25, 37 and 49 and draft a block of 16 tokens in one
pass. `--spec 16` is the default with such a pack (`--spec 0` decodes plainly); a window checks the drafts against the target,
so greedy output is the target's token for token. On one card with one slot and the NVFP4 pack, a greedy request at
`--spec 16` can check up to 32 rows of repeated text or up to 64 rows of a series in one pass. These copies stay
within the KV pages a regular 16-row block would need. When a whole series window matches and the series fills
another window, the engine skips the intervening DFlash pass. The target checks every proposal. Sampling and
grammars keep the regular window.

## Images and video

`--vision dynamic` (the only mode) reads pictures and video with the release's vision tower (a 50-layer ViT: its attention and
second MLP products MXFP8 as released, the first MLP's NVFP4 codes widened to BF16 on the card), on the main card. The tower's weights stay in page-locked RAM and
stream in two layers at a time while a request's pictures are encoded, into the prompt path's buffers and the room the
model keeps free beside its caches, so the tower holds no VRAM between requests. Pictures are sized and cut as Meta's
processor does (cells of 56 pixels); a video is sampled at 2 frames a second (at most 600), each two-frame group one picture
with its time in the prompt, each 2 x 2 square of its patches averaged as the release's video compression ratio asks
([video](../running.md#video)).

## Several cards

`--gpu 0,1 --gpu-mode split` (up to 8 cards) divides the layers in order: each card holds its layers' weights and their
cells, the main card also the embedding, the head, sampling and the drafter. Without `--gpu-share` the main card takes every layer it has
room for at the context and the later cards the rest, so a model that nearly fits one card keeps its decode speed there;
`--gpu-share` divides by the shares instead. The split's tokens and logits are bitwise those of one card, at every
`--kv` ([several GPUs](../architecture/multi-gpu.md)). Uses: a context whose cells do not fit one card (1,048,576 positions
with fp16 cells), or two 16 GB cards for the pack.

## Cards without FP4 tensor cores

Tegel's builds ([building](../oldgpu/BUILD.md)) run the packs made from GGUFs ([model file](../model-file/museglimmer.md))
on GeForce 10, 20 and 30 cards, every tensor in the GGUF's own type. In the toolkit's folder, with a program built with
`museglimmer` in `BASALT_MODELS` or with every model (the README's example builds two others):

```sh
uv tool run --from huggingface-hub hf download ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF \
    Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf --local-dir models
.venv/bin/python tools/convert/convert.py --gguf models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
    --drafter models/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf \
    --out models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-DFlash2.basalt --name "Muse Glimmer 1.5 30B GSQ-RCO IQ3_S"
bin/tegel serve models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-DFlash2.basalt --gpu 0,1 --gpu-mode split --spec 16
```

The model has 13.4 GB, the drafter 1.9 GB and the pack 15.3 GB, so 31 GB of disk while all are there. The pack does not need the GGUFs.

The drafter's file was replaced on 23 December 2026: the selector and the convolutions are in BF16 now, no longer in Q4_K. Both files
work; take the current one. With it, 104 of 435 drafts were kept on a prompt where the older file kept 100 of 495, one prompt only.

The first release for old cards reads the older file only. With a pack made from the current one it stops at start with "the
drafter's selector codebooks are not Q4_K" unless `--spec 0` is given. For that program, download the older file by revision:

```sh
hf download ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf --revision 50d3ef7c9a
```

The `Muse-Glimmer-1.5-30B-NVFP4.basalt` at the top of this page loads as it is too, with its drafter. It has been tried on one RTX 3070
only, with 47 of its 52 MLPs in host memory and up to 2,000 tokens of prompt. Its speed has not been measured.

- **Two cards.** The first takes every layer it has room for, the second the rest, the head and the drafter; two cards of the
  same kind share the layers evenly. The second reads one prompt chunk while the first reads the next. `--gpu-share` sets the cut.
- **One card.** The MLPs of the layers without room, spread evenly over the model, stay in page-locked memory. For a single
  token and for a window of up to 64 rows the CPU computes some of them while the matrices of the others cross the bus; which
  of the two takes an MLP follows the times both took on this machine. A window with too many rows for the CPU crosses the bus
  whole, as every prompt chunk does.
- **Copies.** Where the reply repeats text of the conversation, the server checks up to 32 copied tokens in one window; the
  drafter's windows have up to 16.
- **The plan** counts every byte before anything is loaded. It keeps the drafter as long as the model fits with it, by
  moving MLPs to host memory, and says so when it has to decode without it.
- **Rounding.** Written tokens, drafted windows and prompts of up to 64 new tokens are computed with exact FP32 products, on every
  card and on the CPU, so a row has the same bits alone and in a window, a drafted text is the plain one, and neither the cut between
  the cards nor an MLP in host memory changes a word.
  `--row-inputs int8` is the faster form for a model that lies wholly on RTX 20 or RTX 30 cards: the matrices of the types IQ1
  to IQ3 meet activations of 8 bits, a scale every 32 values, and add up in integers (a window of 8 rows or more on the int8 tensor
  cores, with the same sums). Against the 16-bit rows of version 1.3 it wrote 11 % faster without the drafter and 3 to 12 % with
  it on an RTX A4000 ([techniques, 40](../oldgpu/TECHNIQUES.md#40-written-rows-in-8-bits-read-where-the-weights-lie)); against
  the exact rows of this version it is not timed yet. It **changes the output**:
  in chats of up to 32,500 tokens it held Tegel's limits, in texts of 16,000 tokens it did not (another first choice in 0.40 % more
  of the positions than exact rows, limit 0.3; 0.18 % at 32,000). It is off unless asked for, `tegel tune` offers it with that
  price, and the server's status names it under `rounding` while it is on. With MLPs in host memory or a GeForce 10 or 16 card in
  the run it does nothing. `--row-inputs int16` rounds to 16 bits instead, about 5e-5 of a product, for every type the
  rows have (IQ1 to IQ4, the K types, Q8_0), the MLPs' matrices among them. On an RTX A4000 it wrote 46.6 ms a token where exact rows
  take 53.2 and `int8` 45.5 (20.0, 27.7 and 17.0 with the drafter), wrote the exact rows' text in every timed line, and lost nothing
  that was found on 72 chats and on six texts after 16,000 and 32,000 tokens
  ([techniques, 46](../oldgpu/TECHNIQUES.md#46-written-tokens-with-inputs-in-16-bits)). That run used GSQ-RCO IQ3_S alone, a file
  with 67 % of its matrices' bytes in the types IQ1 to IQ3. It is the default (`auto`) for a file led by those types where every card
  of the run is an RTX 30 and the whole model lies on the cards; a file led by higher types would keep exact rows until it has a run.
  `--row-inputs fp32` is the way back. With an RTX 20 card in the run `auto` stays exact: split over an RTX 3070 and an RTX 2070 SUPER,
  `int16` wrote 43.8 ms a token where exact rows take 44.9 without the drafter (2 to 3 % faster, also after 8,192 tokens) and 27.5
  where they take 26.3 with it, so there it is a fair choice only for a run without a drafter.
  Version 1.3 wrote the types IQ1 to IQ3 with 16-bit activations in another order of sums.
  A longer prompt is read with activations rounded to 8 bits for the products and to FP16 for the attention,
  which stays FP32 when one of the cards has no tensor cores.
- **Pictures: tested; video: not tested** (`--vision`; built for GTX 10, RTX 20 and RTX 30 cards, a model has read pictures on
  an RTX A4000 only). On an RTX A4000 with the whole model on the card the three drawn test pictures (counted shapes, a number and a word
  to read, the tallest of four bars) were answered right in three placements each, and the text's logits kept their bits
  with and without `--vision` at 4,000 and at 64 tokens. A picture of 308 to 391 cells took 259 to 335 ms there with 262 MiB
  borrowed (commit d6f1786d7; 1.3 to 2.0 s before the attention ran on FP16 tensor cores and a layer's weights crossed the bus
  ahead). The tower alone took 173 ms for 256 patches, 211 ms for 1,024 and 308 ms for 1,536 there, and 357 ms for 1,024 on an
  RTX 2070 SUPER; a GTX 10 keeps FP32 attention and has not been timed. With the projector file itself the card's rows agree
  with the CPU steps to a cosine of 0.9985 a row and better (256, 1,024 and 1,536 patches; RTX A4000), 0.99994 before the
  attention was rounded to FP16. A picture that the CPU reads sends the server a line a layer, so a long one is waited for. The CPU steps agree
  with llama.cpp's encoder on the release's projector with its matrices widened to FP32: a 448 x 448 picture's rows to a
  median cosine of 1.0000 (lowest 0.992), a 672 x 448 picture's to 0.9996 (lowest 0.88), and to 1.0000 (lowest 0.97) when
  the table's edge is read as llama.cpp reads it. The release weighs a tap outside the position table with 0, which the
  tower does; llama.cpp repeats the edge. The pack needs the public projector file (`mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`
  of the GGUF's repository, 2.06 GB): `tools/convert/convert.py --mmproj FILE --into PACK --undo-dir DIR`. Its weights wait
  in RAM. While a request's pictures are read the tower takes free memory of the first card, a layer's matrices at a time,
  and nothing between requests; the plan keeps a picture of 1,024 cells' room free (about 0.3 GiB, calculated) unless
  `--vram-reserve-mib` is given, which then says what stays free. A picture that finds no room is read by the CPU in FP32,
  which is slow. A picture's products round their activations as a long prompt's do; the attention and everything else of
  the tower are FP32. The projector file holds a head's rotary pairs side by side (llama.cpp's converter moves them there)
  and, as release 1.5 asks, a patch reads the position table at its own row and column; Basalt's encoder for its own packs
  still reads the table as release 1.0 did.
- **Limits.** One request at a time, FP16 keys and values. 8-bit keys and values missed their limits at 60,000 tokens
  and are not offered ([figures](../precision/museglimmer.md#old-gpu-build-8-bit-keys-and-values-measured-and-not-offered)).

What has run with the whole model, a pack of 15.1 GB with the older drafter file, with 4,096 tokens of context:

- **RTX 3070 with an RTX 2070 SUPER:** the server with the drafter answers a question and a follow-up turn correctly. After a
  33-token prompt, 24 rows of logits have the same bits as on the GTX 1080. After a 3,172-token prompt, 6 rows have the same bits
  with two different cuts and on the RTX 3070 alone with MLPs in host memory.
- **GTX 1080** (8 GB, 35 of the 52 MLPs in host memory), builds from before the release: the server with the drafter answered a
  question with three facts correctly and wrote 256 tokens of code. Over the 24 rows the logits have a mean KL divergence of
  9e-6 to llama.cpp's, over its ten most likely tokens.
- **The server on the RTX 3070 and 2070 SUPER,** one run each, the same text with and without the drafter: 256 tokens of code after a
  190-token prompt at 36.8 tok/s with `--spec 16` and 21.4 with `--spec 0`; 128 tokens after a 2,129-token prompt at 21.5 and 21.3.
- **`basalt generate` on those two cards,** one run each, a question about 2,000 tokens of source code: the prompt is read at about
  1,000 tok/s, then 128 tokens decode at 21.5 tok/s with `--spec 0` and at 14.7 tok/s with `--spec 16`, to the same tokens.
  That `generate` still checked all 15 drafts of every window, of which 100 of 495 were kept. It now does what the server does:
  it chooses each window's length, or none, from the times and drafts it has seen.
- **The server on two RTX 3060** (PCIe 3.0 x16, 120 W each), the current drafter file, two 1,980-token prompts with 256 tokens of
  answer each, `--spec 0`: the even cut (26 and 26 layers) reads the prompt in 2.4 to 2.5 s and decodes at 16.4 tok/s; with all but
  one layer on the first card it is 3.8 s and 14.0 tok/s, with the same text. With `--spec 16` and that full first card one prompt
  gave 23.6 and 25.2 tok/s. The answer repeated parts of the document, so most drafts were kept (412 of 483); other chats gain less.
- **One card, drafted windows shared between CPU and bus** (commit dbd615ce0 against 214b5977c, the same text and the same
  bits in both), a question about 1,999 tokens of source code, 128 tokens of answer with `--spec 16`, two runs each. RTX 3070
  alone (PCIe 4.0 x8, a 6-core Ryzen 5 3600XT, 38 MLPs in host memory): 7.01 to 7.98 tok/s. GTX 1080 (PCIe 3.0 x8, 180 W, a 6-core Ryzen 5 2600, 37 MLPs
  in host memory): 4.24 to 4.73 tok/s. With `--spec 0` nothing changes (6.0 tok/s on the RTX 3070, 3.7 on the GTX 1080 over 48
  tokens). An MLP of 171 MB crosses the bus in 12.8 ms on that RTX 3070 and in 25.8 ms on the GTX 1080; CPU and bus together take
  6.1 and 11.4 ms for it with 2 rows, 8.2 and 13.8 ms with 4, and from 8 or 9 rows the bus alone is quicker.
- **Copies of 32 tokens** (commit 31a451e29 against 214b5977c): the server on the RTX 3070 alone, context 8,192, 39 MLPs in host
  memory, asked to write a file of 2,742 tokens again with a change, 900 tokens of reply, two runs each, the same text: the
  request took 56.5 s before and 47.3 s after. 624 of its 915 tokens came in whole copied windows.
- **Not tested:** a GeForce 10 card together with an RTX card, longer contexts, conversations of many turns.
- **Idea for cards of 12 GB and more:** Meta's own INT4 file (asymmetric, a scale and an offset per 32 weights). Calculated from the sizes in its
  headers, not run: a token reads 13.7 GB of it against 10.7 GB of GSQ-RCO-IQ3_S, but simpler codes, so two 8 GB cards would write 10 to 15 % faster
  without the drafter and nothing with it, as 3 to 6 MLPs no longer fit; one 8 GB card would be slower. No type here holds it without
  rounding its offsets, so it needs one of its own in the converter, the kernels and the CPU's rows.

## Chat

The dialect (`serve/models/museglimmer.py`) renders the checkpoint's template, its `Current date` line included, except that
`<|`, `<image>` and `<video>` inside a text stay as written (the template puts a space in them). A reply
is addressed: `<|start|>assistant to=self<|message|>` holds reasoning, `to=user` the answer, `to=commentary` an update,
and `to=NAME` a call of tool NAME written as `<atem:function_calls>`, `<atem:invoke name="...">` and
`<atem:parameter name="...">` blocks; the parser turns them into JSON arguments, a parameter the tool's schema types as
other than a string read as JSON. The tool grammar holds a call from its message's start: from a header that names one of the
request's tools, read as the parser reads it, or from a message that opens with `<atem`. So a tag cannot break off into `<|message|>` or
lose its colon, a value's closing tag included, a framing token cannot stand in a parameter's value, and a message to a tool cannot end
without its call. With tools offered every message names its recipient, as in training: the model may leave it out, and then tends to
make up a tool's result in place of the call. The schema of a `json_schema` response format is stated in the system message, as the template
writes it. Reasoning effort `low`, `medium`, `high` and `xhigh` (8, 32, 256 and 512 in the template); `max`
is `xhigh`, `none` and `minimal` are `low`, and a number picks the nearest.

The first `</atem:parameter>` ends a string value. Stray text before the next parameter or invoke close leaves the call
incomplete. A streaming client may already have seen part of the arguments. Wait for a complete call before running the tool.

With tools offered, a call drafted after prose in a `to=self` message stays plain text. To keep tags from repeating after
`</atem:function_calls>`, the guard rules out `<` as the next nonblank character. The message can still end, and the
answer can quote a call.

A JSON response format holds the answer's message: the model reasons before it as always, with tools offered it may call one
instead, and an update it writes first is returned with the reasoning, so the content is the JSON value alone.

When a request names a session (a session header such as `x-opencode-session-id`, or `session_id`), the server pins
the date of its first render for that session and writes the pinned date on every later render, so the prompt prefix
and its cached KV survive midnight. A request with no session identity uses the server's date on each render. An
explicit `"chat_template_kwargs": {"current_date": "2026-01-02"}` wins over the pin and becomes the pin for later
requests without one; an omitted or null date uses the pinned or current date. A supplied date must be a calendar
date in `YYYY-MM-DD` form. The server keeps the pins of the last 1,024 sessions in `~/.cache/basalt/session-dates.json`, each
with a hash of the session's name and the date, nothing else: a restart reads them again, an eviction costs one re-read. The file
is meant for one server; several at once are not coordinated and may overwrite each other's pins. A damaged file is passed over,
and when it cannot be written, new pins stay in memory only. A request that never gets an answer pins nothing: a refusal, or an
engine that died before it answered. `/apply-template` and
`/v1/messages/count_tokens` show the pinned date when the session has one but never create a pin. If the
conversation crosses midnight, include the new date in a later message when the answer depends on it.

## Quality

Against Meta's BF16 model over [quality suite v2](../precision/quality-suite.md) (417 conversations, 322,164 assistant
rows, `--kv int8`, decode): mean KLD 0.0493, top-1 agreement 93.09% (`--kv nvfp4`: 0.0538, 92.74%); the prompt path's rows and the per-kind numbers are on
the [precision](../precision/museglimmer.md) page.

## Speed

`basalt-bench`, `--kv int8`, `--seed 1`, one RTX 5090 at 400 W, each row a cold engine (the mean of two runs). Decode, one
request at a time, tok/s (the fixtures are `conv`, `struct` and `prose`):

| Drafter | Conversation | Structured output | Prose |
| --- | ---: | ---: | ---: |
| off (`--spec 0`) | 91 | 89 | 90 |
| DFlash 2 (`--spec 16`, the default) | 292 | 999 | 199 |

The drafter's acceptance on the three: 22% of the drafts in conversation, 97% in structured output, 13% in prose, about 15
drafts a window.

Prompt read, tok/s (`-p`):

| Prompt | 2K | 4K | 8K | 16K | 32K | 64K | 128K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tok/s | 9,637 | 11,715 | 10,964 | 10,268 | 9,154 | 7,409 | 5,295 |

Several requests at once (`--slots`, `tools/batch_identity.py`: each slot decodes 256 tokens of one of the three fixtures,
all slots together), tok/s of all of them; every slot's tokens are the ones it decodes alone:

| Requests | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| drafter on (`--spec 16`) | 236 | 388 | 476 | 635 | 921 | 1,276 | 1,545 |
| drafter off (`--spec 0`) | 90 | 176 | 336 | 620 | 985 | 1,277 | 1,433 |

The drafter pays most where its drafts are taken: structured output accepts nearly every draft, conversation about one in
five, prose about one in eight. From 8 requests on the drafter adds little: the two stay within 8% of each other.

## Not supported

- `--gpu-mode peer`: a dense model has no experts to lend; it runs split.
