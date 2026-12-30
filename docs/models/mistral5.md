# Mistral 5 Nano

Mistral's **Mistral 5 Nano Preview** ([Hugging Face](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview),
under the Mistral 5 Ecosystem Open-Weight License, a modified MIT: see the checkpoint's `LICENSE.md` for its commercial
terms): 95B parameters, about 7B active a token, text and images. Runs with the same command as any model:
`basalt serve PACK`. What it supports next to the others: [models](index.md).

## On RTX 20 and RTX 30 cards

An old-GPU build ([Tegel](../../README.md)) runs the pack made from Unsloth's NemoChonk Nano GGUF. The
[model file](../model-file/mistral5.md#gguf-conversion-nemochonk) page has the download and convert commands and the RAM and VRAM it
needs: 64 GB of RAM is the size to have. It has run on an RTX 2080 Ti alone and on an RTX 3070 with an RTX 2070 SUPER, and not yet on
a GTX 10 card.

- **Cards:** one, or two in `gpu-mode` `peer`, `split` or `auto`. `peer` is faster and ran contexts up to 196,608 on two 8 GB cards, with
  shorter prompt chunks the longer the context; 262,144 needs `split` or `--kv fp8`. `auto` picks between them ([GPUs](../configuration/gpus.md#modes)).
  One 8 GB card alone starts up to a context of about 165,000, but reads long prompts in full chunks of 8,192 tokens only up to about 70,000,
  and from about 50,000 on such a chunk keeps memory that experts have below that ([MEMORY.md](../oldgpu/MEMORY.md)). The start prints
  its chunk and why; `--prefill` sets the longest.
- **Helper or split on two 8 GB cards** (RTX 3070 with RTX 2070 SUPER, 300 tokens written after each prompt, a kept chat with the prompt
  cache). With a helper at a context of 175,000 a turn comes sooner than on the split at 262,144: 6 to 7 % for 285 new tokens, 12 to
  14 % for 601, and a cold prompt of 12,000 tokens 4 %; it writes 5.5 % faster. A cold prompt of 60,000 tokens took the helper 19 %
  longer, since at that context it reads in chunks of 2,048 tokens (57d343f8a). So: a helper and a shorter context for chats of many
  turns, the split for the full 262,144 or for long prompts read cold. The split reads a cold 60,000 tokens in 36.0 s and 12,000 in
  10.0 s (e5f195c68). It divides the layers as the cards' free memory does, which is best for writing; `--gpu-share 18,10` gives the
  faster card more of them and reads the 60,000 tokens in 29.2 s, while a turn of 285 new tokens then takes 3.5 to 6.6 % longer.
- **`kv`:** `fp16`, its default there, or `fp8`: the release's own format (`fp8_kv_cache`), E4M3 rows with a scale per 128
  values, which newer cards hold by default. 5,280 instead of 9,248 bytes a token, the indexer's rows included. An RTX 3070 with an RTX 2070 SUPER as helper
  then starts at a context of 262,144 and reads in chunks of 4,096 tokens, where `fp16` does not start. `int8` stops the start.
  Follow-up turns are then read faster than on `fp16`'s split at the same context. Two turns of 500 and two of 4,000 new tokens at a depth of 40,000,
  128 written after each: 15.8 and 15.9 s in all, against 20.5 and 20.5 s; 40,000 tokens read cold take 21.7 against 20.3 s (6d9ecf0d0). The gain is the
  helper's: `fp16` at a context of 151,552, where the helper fits too, takes 15.9 s for the same turns, and on the split `fp8` is no faster.
  `fp8` changes the output. The loss on the next token stayed within the limit set for it up to 60,000 tokens, but the KLD against `fp16` was over its
  limit at 60,000 (0.00602 against 0.00504), so `fp16` is the default. 120,000 tokens were seen on two texts only, longer ones on none ([figures](../precision/mistral5.md#old-gpu-build---kv-fp8-against-fp16)).
- **Pictures** (the release reads images, no video): written and compiled, **not yet run with the model**. A pack made from the GGUF
  holds no image tower; the public projector (`mmproj-BF16.gguf` of Unsloth's page, 3.4 GB) is attached as it is with
  `tools/convert/convert.py --mmproj mmproj-BF16.gguf --into PACK --undo-dir DIR`, and the start takes `--vision dynamic`. The tower
  (3.1 GiB) then waits in RAM; a picture is encoded on the first card in the last places of its experts (0.3 GiB for a picture of
  448 x 336 pixels, 0.9 GiB for the largest, 1,540 x 1,540; calculated), which keep a copy in RAM, or on the CPU when the places
  are too few. No cuBLAS: the products are the engine's own, FP16 inputs on tensor cores and FP32 without, the attention FP32. The
  encoder's kernels agree with plain loops on a small made-up tower (RTX 3070). On the release's weights the card's rows and the
  CPU's differ by at most 0.3 % of the largest value for a picture of 24 cells and 1.7 % for one of 108 cells (RTX 3070, noise as
  the picture, commit 63f92af94; the test allows 2 %). `--vision` warns at the start that pictures are untested with this model.
- **Lookup windows:** the server verifies up to 4 tokens a pass where a
  reply repeats text of its conversation (prompt lookup), a file written out again for example; the tokens are those of plain
  decoding. `--spec N` sets the window (2 to 8), `--spec 0` or `--suffix-draft 0` turns it off.
- **Drafter:** the pack holds none, and without `--mtp` nothing is drafted by a model. `--mtp FILE` takes one from a file of its own, which you
  make from the public DFlash 2 drafter
  ([tlwu/NemoChonk-Nano-95B-A7B-DFlash2](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2), Mistral 5 Ecosystem
  Open-Weight License, as the model) as the [model file](../model-file/mistral5.md#a-drafter-for-the-gguf-pack) page says. It
  proposes up to 3 tokens a pass, which the model checks in one window of up to 4; a copy the lookup finds may take the window
  instead, a wider one with `--spec 8`. The tokens stay those of plain decoding: a row of a window has the bits of a single row,
  and the recurrent state goes back to the last token that held. A kept chat keeps the drafter's context; a checkpoint taken
  inside a long prompt on the split has none, and drafts then begin with the tokens that follow it. With `--max-running` it drafts
  for a chat that writes alone.
  - **What it takes:** 494 MiB of VRAM kept free on the second card (calculated). With a helper these are the places of about 155
    experts there, those used least; the main card gives up nothing, and its prompt chunks stay as long. On a split the layers
    divide anew, so both cards hold fewer experts: 57 and 109 fewer at a context of 36,864, where the chunks stayed as long. On a
    single card of 8 GB it is a fifth of the experts or more, prompts may be read in shorter chunks, and the start warns; the
    longest context there falls from about 165,000 to about 110,000 (calculated), and no speed was measured. In RAM a checkpoint
    takes 41.4 MiB in place of 30.2, so the server keeps fewer of them (21 in place of 33 at 262,144 with 64 GB). The start takes
    about 3 s more, in which it times each width of a window and a draft; `--reproducible` skips that. Drafting pauses where it
    does not pay.
  - **Speed,** RTX 3070 (PCIe 4.0 x8, 220 W, it also drives the display) with RTX 2070 SUPER (PCIe 3.0 x8, 240 W) as a helper, 64 GB
    of RAM, UD-Q4_K_XL, `--kv fp8`, context 262,144, a server with one request at a time, greedy; 16,427 to 17,675 tokens read cold,
    then 256 written. Lookup drafting alone against the drafter with it, the mean of two starts each in the order A B B A, the same
    texts in all of them (67a712ca5, which still allowed copies of 8 rows):

    | Text | Written, tok/s | Read, tok/s |
    |---|---|---|
    | chat | 48.5 to 50.6 (+4.5 %) | 1,792 to 1,778 |
    | code | 53.4 to 59.5 (+11.6 %) | 1,868 to 1,852 |
    | story | 51.9 to 53.6 (+3.4 %) | 1,832 to 1,836 |

    The chat text drafts badly: about half of the 84 to 87 steps of its first half took no draft, and each still paid the
    drafter's 2.4 ms. The split, and a helper with FP16 K/V, were run too: the texts are
    the same there, but no table is given, since other work on the PC may have run beside them. As an indication, code and the story
    gained as here or more, and chat came out between 2 % slower and 4 % faster.
- **Several chats at once:** one request runs at a time unless `--max-running N` (2 to 4, with `--serve`) asks for more; a
  larger N runs 4, with a warning. Each
  chat then has its own recurrent state on the cards (30 MiB), and as much is kept free for its checkpoint; the start line says
  the size. Each chat's K/V grows with it, and all of them together have one context's room on the cards: past that a chat that
  is not running waits in RAM. Chats that write at the same time go through the blocks together, a token of each a pass: the
  recurrent blocks and the attention run each chat's row on its own state and caches, everything else once for all rows; with
  the blocks divided over two cards all rows cross in one transfer. A chat that writes alone has its lookup windows as before;
  while several write there are none. A prompt is read in one piece, and the others wait for it. Pictures are read with one
  chat. Without the flag nothing changes: one chat, the same bits, the same memory.
  - **Same output:** checked on an RTX 3070 with an RTX 2070 SUPER (UD-Q4_K_XL, 22 blocks a card, `--max-context 32768`,
    `--max-running 2`), with `--kv fp16` and with `--kv fp8`: two chats of two turns each, prompts of 262 to 2,315 tokens, 32
    tokens written, greedy. All four answers and the logits of the kept row at each of the 124 decoded positions were those
    of the same chats on a start without the flag, both when the two wrote at the same time and when they wrote one after
    the other with their lookup windows (`--exp concur9_logit_hash=1` prints a hash of every decoded row; a row of a window
    that does not hold is computed again, and the last one of a position counts).
  - **Without the flag:** one chat of 2,048 tokens read and 32 written has the logits and the experts on the cards that it
    had before several chats were built, with fp16 and with fp8.
  - **Memory:** on that pair a second chat takes 39 of the 2,608 experts off the cards at the start (20 and 19, 0.13 GiB,
    with fp8): its state, the room kept for its checkpoint and the first 2,048 positions of its caches. One card, more
    than two chats and longer contexts were not measured. The server holds 18 checkpoints of 30 MiB in RAM with two chats,
    6 with one.
- **Files that could be answered with wrong text up to 0.16.0:** those with MXFP4 in the second matrix of some expert layers, but not in
  both matrices of all of them, Unsloth's UD-Q3_K_XL for example. Where the link takes more than 0.4 ms for an expert (PCIe 3.0 x8 or
  slower), one that came onto the card while a reply was written was read in the wrong order. UD-Q4_K_XL, which setup offers, has MXFP4 in all
  of them and was not hit. This is read from the code and the files' headers; no such file was run.
- **First read after a start:** a little slower than later ones, once: the CPU's part of the experts goes by measured times, and the first
  prompt has none yet. 601 tokens took 1,203 ms, against 1,172 ms with the fixed rule before (RTX 3070 with an RTX 2070 SUPER, 8b0b0b82f).

Tokens per second for one conversation, the prompt read cold, then 128 tokens written; means of three runs:

| Card | Quant | Prompt tokens | Reading | First token after | Writing | Commit |
|---|---|---|---|---|---|---|
| RTX 2080 Ti 11 GB (300 W, PCIe 3.0 x16), Xeon E5-2686 v4 | UD-Q4_K_XL, dense matrices in Q8_0 | 2,047 | 560 | 3.9 s | 33.5 | 05a6ced5b |
| the same | the same | 8,192 | 1,441 | 6.1 s | 32.2 | 05a6ced5b |

Context 16,384, K/V in FP16, in a container with 34.5 CPUs and 62 GiB of RAM. 1,172 of the 14,336 experts were in VRAM, and the start
took 50 to 64 s.

The rest of this page describes Blackwell cards.

## Pack

The pack is [jesdga/Mistral-5-Nano-Basalt](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) on Hugging Face:

```sh
hf download jesdga/Mistral-5-Nano-Basalt Mistral-5-Nano-Preview-MXFP4.basalt --local-dir models
```

Or build it yourself from Mistral's consolidated release (`consolidated-*.safetensors`, `params.json`, `tekken.json`):

```sh
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ./Mistral-5-Nano-Preview
python3 tools/convert/convert.py \
  --checkpoint ./Mistral-5-Nano-Preview \
  --out models/Mistral-5-Nano-Preview-MXFP4.basalt \
  --workers 16
```

`--no-vision` leaves the image encoder out. The pack is 55.15 GiB with vision.

- Routed experts: MXFP4 as released (the release's E2M1 values and power-of-two scales, packed bit-exact), each expert
  one blob of its up rows and its down rows (no gate).
- Projections the release stores with power-of-two scales per 32 values (attention, shared experts, dense MLPs, the
  indexer's queries, the MTP input projection): MXFP8 with those scales, one rounding from BF16. The DeltaProduct
  projections and the output head: MXFP8 with the smallest power-of-two scale per 32 values, one rounding from BF16.
- Routers, latent projections, decay and beta projections, the indexer's keys and head weights, the token embedding and
  the vision tower: BF16 as stored. Norms, convolutions, residual logits and router biases: F32.
- The tokenizer (Tekken) and the model's settings come from `tekken.json` and `params.json`.

## Architecture

The `mistral5` architecture (code in `src/models/mistral5`):

- **Residual:** three streams. Each sublayer reads a normed mix of them and writes its update back through learned
  read, write and retain weights (a stream forgets at most a tenth a sublayer).
- **Sublayers:** 72 in a fixed pattern: 32 DeltaProduct mixers, 8 sparse attention layers, 28 expert layers (each run
  right after the mixer before it) and 4 dense MLPs.
- **DeltaProduct:** a linear-attention state per head, three Householder steps a token, a short causal convolution in
  front, a gated group norm behind. Its state is the cache: its size does not grow with the context.
- **Sparse attention:** 16 query heads of 256 over one key and value row a position, no rotary positions. A small
  indexer (4 heads of 128) scores every earlier position and the attention reads the best 2,048 of them.
- **Experts:** 512 a layer, sigmoid router, top 10. The experts work in a latent of 768 values: the input projected down,
  each chosen expert's up rows, a capped squared ReLU, its down rows, the weighted sum normed and projected back up,
  beside a shared expert.
- **Head:** the final norm and an untied output head.
- **Drafter:** the release's MTP block: the anchor's embedding beside the model's last state, one attention and expert
  layer of its own, the same head; it chains up to three drafts.
- **Vision:** Pixtral: 30 layers of 2,048 wide on 14 x 14 patches with 2D rotary positions; each 2 x 2 block of patches
  merged to one row and projected to the model's width. A picture's rows stand in for its `[IMG]` tokens, one row of
  `[IMG_BREAK]` closing each line and `[IMG_END]` closing the picture. Pictures keep their aspect ratio, up to 1,540
  pixels a side.

## Prompt and decode

- **Prompt:** a read longer than 320 rows with off-card experts or 32 rows with all experts on the card runs in chunks
  of up to 16,384 rows. Up to three chunks share a pass (fewer when the card has no room for the extra chunks' residual
  streams, about 0.56 GiB each, or when a full chunk cannot fit and smaller chunks share it). Each layer stages its experts
  once for the pass while each chunk keeps its own residual streams and positions.
  A final tail of up to 320 rows with off-card experts or 32 rows with all experts on the card stays on the decode windows.
  The MXFP8 projections are W8A8 products on the FP8 block-scaled tensor cores (activations rounded to E4M3 per 32 values); the experts are grouped by expert on the
  int8 tensor cores against their MXFP4 bytes in place; the DeltaProduct state is kept as the rows go. Shorter reads run
  as decode windows.
- **Decode:** windows of up to 16 rows. The projections read their weights once a window, the experts run grouped by
  expert, the attention splits each row's chosen keys in chunks and merges them, so a row's result does not depend on the
  rows beside it: drafting gives plain decoding's tokens.

## Memory

The projections, the head and the caches sit on the main card. The embedding stays in RAM. With ample RAM, the card
can cache copies of experts held in RAM (about 270 of 512 a layer on a 32 GB card). With less RAM, the shared expert
tier can give some experts a permanent home on the card.

If the startup log shows expert homes on the main card and long prompts fall back to decode windows, a smaller
`--expert-cache` can leave room for prompt staging. This can move more experts to the file tier and slow decode.

- **Decode:** the card computes its resident experts from a table of their weights. Rows routed to the CPU pool go
  through mapped memory while the card computes its own. When there is room for copies, experts a conversation keeps
  routing to can replace cached copies of experts it stopped using.
- **Prompt:** a chunk reads every expert on the card. Each layer's off-card experts are copied to staging on the card
  two layers ahead of the products. Experts on a second card travel directly when peer access and a test copy succeed,
  otherwise through a page-locked host buffer. The expert hidden rows reuse the mixer's projection buffer, and DeltaProduct and
  sparse attention share scratch because only one runs in each block. The buffers and staging can borrow VRAM from
  cached copies until decode starts. Expert homes stay in place. If even a 512-row chunk cannot fit, the engine
  returns the borrowed memory and reads the remaining rows in smaller decode windows. This is slower and logs a warning.
  When experts keep homes on the main card, the tier reserves room for at least an 8,192-row chunk plus the staging of
  the experts off the card (two layers' copies ahead), as DeepSeek41 and ERNIE55 do for their homes, and
  elastic KV growth tries to leave that room free above `--vram-reserve-mib` (less what an open prompt's buffers already
  hold), shrinking cached copies first, and uses that room down to `--vram-reserve-mib` rather than refusing a
  conversation when no borrowable copies remain;
  16,384-row chunks run when more free memory is available. On a card where the reserve does not fit beside every
  expert, fewer experts keep VRAM homes and the rest move to RAM or the file tier; `--expert-cache` still caps the homes
  exactly. A card holding only copies keeps no such room: a prompt borrows the copies.
- **Context:** the cache is small: the DeltaProduct state does not grow, and each attention layer (the MTP block's too) keeps
  one FP8 row of 528 bytes and one indexer row of 132 bytes a position. The pool's cells take about 6.4 KB a position:
  16,384 positions 106 MiB, 262,144 positions 1.6 GiB, 1,048,576 positions 6.4 GiB, besides 201 MiB of state a slot.
  `--kv int8` stores the attention rows as int8 with the same scales and bytes instead of FP8. With one slot on one card, automatic expert
  copies can use the space for cells beyond the default context until the conversation needs it. The engine checks
  that the full context fits at startup. Fixed placements and expert homes still reserve the full amount.
- **Reserve:** 512 MiB of the card stay free beside the copies (`--vram-reserve-mib`), for the kernels loaded at their
  first launch, the prompt products' pools and the graphs. When RAM holds all experts and only some copies fit back
  after a prompt, the tier leaves room for kernel modules without reserving the session a second time.

## Chat format

The v15 Mistral format: `[SYSTEM_PROMPT]`, the tools as JSON in `[AVAILABLE_TOOLS]` and the reasoning effort in
`[MODEL_SETTINGS]` before the first user turn, `[INST]` user turns, the reply's reasoning between `[THINK]` and `[/THINK]`,
tool calls as `[TOOL_CALLS]name[ARGS]{json}`, and tool results in `[TOOL_RESULTS]`. Earlier replies keep their reasoning.
Consecutive user messages are one `[INST]` turn and consecutive assistant messages one reply, their texts a blank line
apart. A user turn of text and then one picture is rendered with the picture first. A system message after the first is a
`[SYSTEM_PROMPT]` of its own in its place, also after a reply or a tool result, where the release's tokenizer refuses one.

- Reasoning effort: `low`, `high` (the default) and `max`. `minimal` is `low`, `medium` is `high`, `xhigh` is `max`. The
  model always reasons first; `none` asks for `low`.
- Tool calls: one `[TOOL_CALLS]name[ARGS]{json}` per call, several in one reply; the reply's thinking comes back as
  `reasoning_content` and the calls as `tool_calls`, whole or streamed. `tool_choice` `required` or a named function opens the
  call for the model; `none` keeps the tools in the prompt and asks for an answer without them. When the request offers no
  tools, or with `none`, a call stays in the thinking or answer as text. In a stream, each call is sent when the next call
  starts or the reply ends. At a normal stop, missing or malformed arguments, including non-finite numbers and a key
  repeated in one object, fall back to answer text, as does a call naming no tool of the request. If all calls were
  rejected and one swallowed a second `[TOOL_CALLS]` and `[ARGS]` control-token
  header, the server leaves the rejected calls out of the retry prompt, keeps the preceding reasoning and prose,
  and asks the model to try again once. Neither fragment runs. A valid call anywhere in the reply prevents the retry.
  The retry needs room for the note and at least 64 more tokens, with no forced call or stop strings.
  If the retry stops or hits the token limit without an answer or a call, the original rejected text appears once.
  If the server already closed the thinking block, it keeps the text fallback. Quoting the same characters
  as ordinary text is fine.
  The server drops a call cut short by the token cap. A call with no parameters needs an explicit `{}`.
  While a call is buffered, Chat Completions sends empty deltas and Messages sends `ping` events to keep the stream alive.
- Structured output: a `json_schema` response format writes the request's schema into `[MODEL_SETTINGS]` beside the effort,
  and `json_object` the schema of any object or array, as the release's tokenizer does. The grammar holds the reply to the
  format as before.
- Stops: `</s>` ends a reply. Sampling options are the server's (`temperature`, `top_p`, `min_p`, `seed`, penalties, `logit_bias`,
  `stop`); greedy is `temperature` 0.

## Vision

`--vision dynamic` is the one image mode: the encoder runs in the engine, on the main card, with its weights (3.1 GiB) staged in
page-locked RAM; a picture borrows up to 0.85 GiB of the card from the expert copies while it is encoded and gives them back
when the answer starts. `--vision cpu` and a GPU number (the sidecar) are refused; without `--vision` a request with an image
gets a 400. A picture is read at its own aspect ratio, up to 1,540 pixels a side, one row of the model's width for each 28 x 28
pixel cell, so a 448 x 336 picture is 192 rows plus 12 line breaks, and a 1,316 x 1,080 one about 1,900.

Checked on a short set of pictures (shapes and colours, printed text, a chart, a CPU graph, a diagram, a 56-pixel square): every
answer names what the picture shows; two pictures in one turn keep their order; a picture in an earlier turn is answered from two
turns later; decode speed after the pictures is within a few percent of what it was before them. `tools/mistral5_vision_gate.py`
runs them against a server; the encoder's rows against a float32 reference of the tower
([precision](../precision/mistral5.md#where-each-stage-rounds)) with `tools/mistral5_vision_parity.py`.

## Long prompts

A passphrase hidden in numbered filler text and asked for at the end came back exactly at about 100K, 250K and 1,035,000
tokens of prompt (at 10%, 50% and 90% of the filler at the first two, 30% at the last), greedy, with `--max-context` set to the
length. `tools/mistral5_long_gate.py` runs it against a server. The DeltaProduct layers carry no cache that grows with the
context, and each sparse attention layer reads its best 2,048 keys, so a long read costs the cells above and a prompt-read
rate that falls with the length.

## Two cards

`--gpu-mode peer` puts the experts' blocks of layers on up to five peer cards beside the main one; the speed tables below
use one peer. A layer split (`--gpu-mode split`) is not available, and a start that asks for it or for a seventh card is refused.
A peer trades activations with the main card over PCIe on every token, so its link sets what it adds: the tables below have
both cards on PCIe 5.0 x8, where the peer adds about 7% to conversation decode, and a community run with the
peer on PCIe 4.0 x4 (6.8 GB/s) decoded 17% slower than the main card alone.

On Windows the RAM experts are pinned through host VMM, and the shared mapping's limit follows the cards' free memory
(`(free - 512 MiB) x 24`). A peer filled to its reserve leaves room for only part of the RAM tier, and the layers left pageable
are copied to the main card at about half the rate in every prompt chunk and keep their experts on the CPU in decode. So with
one peer and the default `--peer-reserve-mib`, the start leaves the peer enough extra headroom for the limit to cover the RAM
tier, or as much of it as the host budget allows (the log line `peer headroom for prompt copies: N MiB extra`). On two 16 GB
cards that is about 550 MiB, 174 fewer experts on the peer. An explicit `--peer-reserve-mib` is used as given.

## Flags

- `--max-context N`: default 32,768, 1,024 up to 1,048,576 (the model's training length; there is no scaling to go past it).
- `--spec N`: the verify window with the MTP drafter (default 4: the anchor and three drafts); below 2 the drafter is off
  and not loaded. With one slot and three drafts, greedy lookup can use a longer window when the KV pages are
  already mapped. On one card it can propose up to 31 tokens from a matching suffix or a repeating sequence in
  the reply, including cycles and numbers that advance by a constant step. The model verifies every token and
  keeps only the matching prefix. Sampling and grammars keep the ordinary window.
- `--kv fp8|int8`: the attention cache's rows (default fp8).

## Speed

`basalt-bench`, `--kv int8`, `--seed 1`, the default `--max-context`, one request at a time, each row a cold engine (the mean of
two runs). RTX 5090 at 400 W alone, and with an RTX 5060 Ti at 180 W as a peer (`--gpu 0,1 --gpu-mode peer`).
Decode, tok/s (the fixtures are `conv`, `struct` and `prose`):

| Cards | Drafter | Conversation | Structured output | Prose |
| --- | --- | ---: | ---: | ---: |
| 5090 | off (`--spec 0`) | 204 | 203 | 203 |
| 5090 | MTP (`--spec 4`, the default) | 283 | 447 | 268 |
| 5090 + 5060 Ti | off (`--spec 0`) | 215 | 207 | 215 |
| 5090 + 5060 Ti | MTP (`--spec 4`, the default) | 302 | 435 | 302 |

Prompt read, tok/s (the same tool and flags, `-p 16384` and `-p 65536`):

| Cards | 16K tokens | 64K tokens |
| --- | ---: | ---: |
| 5090 | 11,620 | 11,956 |
| 5090 + 5060 Ti | 11,588 | 11,991 |

The second card raises decode; the prompt read is the same within the run-to-run spread, and the drafted conversation rows move
about 5% between two runs.

The 5060 Ti alone (`--gpu 1`, same flags) decodes 65 / 67 / 65 tok/s without the drafter and 80 / 143 / 79 with it, and reads a
16K prompt at 3,899 tok/s.
