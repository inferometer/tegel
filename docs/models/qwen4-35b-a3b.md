# Qwen4-35B-A3B

Qwen's first Qwen4 release, on the Qwen4-Exp architecture (`qwen4exp`, the one [Flash-Next](qwen38-flash-next.md) runs) at its own
widths. Runs on one Blackwell GPU with the same command as any model: `basalt serve PACK`. What it supports next to the others:
[models](index.md). Rounding and quality: [precision](../precision/qwen4-35b-a3b.md).

## Pack

One `.basalt` file, built from the official BF16 checkpoint ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B))
and RadixArk's DFlash 2 drafter:

- Download: [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) (`hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models`).
- For cards with room for it (a 96 GB card holds every expert): `Qwen4-35B-A3B-MXFP8.basalt` in the same repository, MXFP8 experts and Q8_0 dense projections, closer to BF16 (KLD 0.0390 against 0.0711) and slower ([precision](../precision/qwen4-35b-a3b.md#8-bit-packs-on-one-ruler)).
- Build it: [model file](../model-file/qwen4-35b-a3b.md).

Routed experts are NVFP4, rounded against statistics of the inputs each expert sees (weighted scales with error feedback); the
dense projections are int8 rows with one FP32 scale each, and the decode windows' output head an int8 copy of the same kind; the
hyper-connections are read as FP8 rows (E4M3, one BF16 scale each); the n-gram table is IQ4_NL, which is most of the file and is read from the
SSD (or from RAM with `--ple-io ram`); the vision tower, the MTP drafter with its draft vocabulary and the DFlash 2 drafter are
inside. Every stage and its quality cost: [precision](../precision/qwen4-35b-a3b.md).

Other sources convert with `convert.py --checkpoint`: RadixArk's NVFP4 checkpoint
([RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), calibrated expert scales) keeps its expert codes
and scales, and Qwen's FP8 checkpoint ([Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8), block FP8 experts)
is dequantized and rounded to NVFP4 once.

EXL3 packs are converted locally from ExLlamaV3's EXL3 quants and not published: [model file](../model-file/qwen4-35b-a3b.md#qwen4-35b-a3b-exl3-pack), [precision](../precision/exl3.md).

### Community STQ packs

STQ-Trellis (`PAIR1`, `experts.layout` v8) packs apply Hadamard-rotated trellis coding and per-expert mixed-bitrate allocation (1.50 to 4.00 bpw) directly from BF16 — reaching quality comparable to or better than `NVFP4` at 4.00 bpw while keeping the 6–16 GB tiers close in fidelity at a smaller VRAM footprint — and retain the published pack's `dense_i8`, `head_i8`, `hc_fp8`, `IQ4_NL` PLE, DFlash 2, MTP and vision tower. Published on [Hugging Face](https://huggingface.co/florian862-art/Qwen4-35B-A3B-STQ-Basalt) (`v3` 5-tier lineup, [precision](../precision/qwen4-35b-a3b.md#stq-packs)):

| Pack | Routed experts avg bpw | Experts VRAM | File size | Target GPU tier |
|---|---:|---:|---:|---|
| `Qwen4-35B-A3B-STQ-4.000bpw-24GB.basalt` | 4.00 | 15.15 GiB | 30.30 GiB | 16–24 GB+ |
| `Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt` | 3.00 | 11.40 GiB | 26.55 GiB | 16 GB (100% VRAM) |
| `Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt` | 2.75 | 10.46 GiB | 25.62 GiB | 12 GB |
| `Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt` | 2.50 | 9.52 GiB | 24.68 GiB | 8 GB |
| `Qwen4-35B-A3B-STQ-2.000bpw-6GB-8GB.basalt` | 2.00 | 7.65 GiB | 22.80 GiB | 6–8 GB |

Fixed non-expert VRAM overhead is about 4.5 GiB with DFlash 2 or 4.0 GiB with `--drafter mtp` before KV cache; experts that do not fit on the card stay in host RAM. With `--ple-io direct` (the default), the `10.73 GiB` n-gram table stays on NVMe (`0 GiB` extra RAM/VRAM); `--ple-io ram` locks it in host RAM.

EXL3/STQ packs run on one GPU only (`--gpu-mode peer` and `split` are refused at start; see [precision](../precision/qwen4-35b-a3b.md#stq-packs) for fp16-scored quality numbers vs. int8 serving examples):

```sh
bin/basalt serve Qwen4-35B-A3B-STQ-4.000bpw-24GB.basalt --kv int8 --max-context 262144 --ple-io direct --vision dynamic
bin/basalt serve Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt --kv int8 --max-context 262144 --ple-io direct --vision dynamic
bin/basalt serve Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt --kv int8 --max-context 131072 --ple-io direct --vision dynamic
bin/basalt serve Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt --kv int8 --max-context 32768 --drafter mtp --ple-io direct --vision dynamic
bin/basalt serve Qwen4-35B-A3B-STQ-2.000bpw-6GB-8GB.basalt --kv int8 --max-context 32768 --drafter mtp --ple-io direct --vision dynamic
```

## Architecture

40 layers (30 gated delta-net, 10 QSA sparse attention with an indexer), hidden size 2,048, 16 attention heads (2 KV heads of
256), 4 hyper-connection streams of rank 256, a per-layer n-gram embedding (PLE) on the second layer, and 256 routed experts per
layer (top-8) plus one shared expert. Partial rotary (a quarter of each head) with interleaved M-RoPE, native context
1,048,576. The pack's shape is the engine's `kA3b`: its kernels are built per shape, as Flash-Next's are.

## Chat

The pack names its chat protocol (`tokenizer.chat_protocol = qwen4`), and the server renders conversations with Qwen's own
encoder (`encoding_qwen4.py`, in `serve/models/qwen4_encoding.py`) rather than the compatibility Jinja template: tool
schemas, tool results in their own role, and the reasoning effort (`xhigh`, `high`, `low`, `off`) in the system turn.
If the server cannot identify the Qwen4 protocol from the pack's metadata and the pack has no chat template, it reports
that it uses the bundled compatibility template. The protocol can also be inferred from the pack's pre-tokenizer.
With thinking on, that template defaults to `xhigh` reasoning effort; the Qwen4 encoder defaults to `high`.
The prompt is tokenized segment by segment, as the model's tokenizer reads the encoder's output: message text is data
(a control tag in it stays text) and no token spans two segments. Replies are read by token id, as the model's own
parser reads them: only the control tokens `</think>`, `<tool_call>` and `</tool_call>` end the thinking or open and
close a call, so the same characters written as ordinary text (prose about tool calling) stay text. When the request
offers no tools (including `tool_choice: "none"`), even a call written with control tokens stays in the reasoning or
answer as text. With tools enabled, a call written inside the thinking runs when the thinking ends on it.
If the thinking continues after the call, the call stays in the reasoning as text.
Generation stops on both `<|im_end|>` and `<|endoftext|>`. Sampling defaults are
the checkpoint's `generation_config.json` (temperature
1.0, top-p 0.95, top-k 20); request fields win.

With `reasoning_effort: "none"`, the prompt closes the thinking block. Any explanation the model writes
afterward appears in `content`. The parser cannot tell an explanation from a quotation by its wording.
For a separate reasoning channel, try `"low"` and validate the answer before parsing it.

## Images and video

Images need `--vision dynamic` (`basalt serve` starts with vision off): the encoder borrows expert-cache slots for the size of the image it reads, so it holds no
VRAM between images. If too few expert-cache slots are available, the encoder can first reclaim spare KV backing while preserving resident tokens and active decode windows. The encode still needs enough spare memory to fit. The same mode works on a layer split: the encoder takes its slots from the main card's cache and gives them back before a window reads, and the picture's rows go across both cards. Images take up to 16,384 merged tokens (the processor's `longest_edge`, 16,777,216 pixels), at least 64.
A video takes up to 12,288 merged tokens over all its frames by default (the video processor's own budget), sampled at 2
frames a second; `--video-max-tokens` sets another budget, up to 262,144. Qwen's long-video setting (`longest_edge`
469,762,048, about 224k video tokens) is `--video-max-tokens 229376` with a context to hold it.

## Settings

Given on the command line or in a config file ([configuration](../configuration/index.md)):

| Setting | What it does here |
| --- | --- |
| `--ple-io direct` or `ram` | `direct` (the default) reads the n-gram table's rows from the SSD, so it takes no RAM of its own; `ram` locks the table in RAM at start and reads its rows faster. A rotational disk needs `ram`. |
| `--kv` | `fp16` (default), `int8` (recommended) or `nvfp4` (7.0 KB a token against int8's 11.8; opt-in, [KV cache](#kv-cache-formats)). `k8v4` and `k8v5` are accepted as on Flash-Next and are not measured on this model. |
| `--max-context` | Default 8,192, up to 1,048,576. |
| `--drafter`, `--spec` | `dflash2` (the default) or `mtp`; `--spec` default 8, `0` turns drafting off ([drafting](#drafting)). |
| `--max-running` | The most requests that run at once, 1 to 64, default 1 (continuous batching: every slot's cells and state come from the KV pool; the batch windows are sized for N). |
| `gpu`, `gpu-mode`, `gpu-share` | Cards and what they do together: `peer` and `split` as on Flash-Next, the server's `tensor` (two cards, every layer split between them) and `pool` (one engine per card). One card by default. |
| `--vision`, `--video-max-tokens` | Images and video ([images and video](#images-and-video)). |

```sh
bin/basalt serve Qwen4-35B-A3B-NVFP4.basalt --kv int8 --max-context 262144 --ple-io ram --vision dynamic
```

## Memory and cards

- **One card:** on a 32 GB card every expert is resident, and the n-gram table's rows are read from the SSD as they
  are needed (`--ple-io ram` locks the table in RAM instead, which reads its rows faster and takes the RAM).
- **16 GB cards:** the experts that do not fit stay in RAM in the shared expert tier, with the adaptive swaps placing the
  ones a conversation uses. On an RTX 5060 Ti alone (`"gpu": "1"`) drafting, images, video, tools and parallel slots all
  run. The shipped profile (`data/profiles/qwen4exp-40x256.prof`) was learned on that card.
- **Context:** `--max-context`, default 8,192, up to 1,048,576. `--kv` default `fp16`; `int8` (recommended) or `nvfp4`. At 1,048,576 cells every expert stays in VRAM with `--kv nvfp4` (RTX 5090, NVFP4 pack).
  `--kv-resident N` keeps N cells in VRAM and the rest in pinned RAM ([KV cache formats](#kv-cache-formats)).
- **Slots:** one request runs at a time unless `--max-running N` asks for up to 64, each slot's cells and recurrent state
  from the KV pool ([running](../running.md#concurrent-requests)). Requests beyond the slots queue
  and are admitted as the pool has room. `--kv-pool N` or `full` holds that much of the pool's KV from the end of the start.
- **Several cards:** the engine is Flash-Next's, so `gpu-mode peer` (experts and prompt layers over up to 4 cards) and `split`
  (up to 8) take the same flags as there. A peer also takes the experts the elastic KV pushes off the
  main card: its room past the experts the main card lacks holds copies of the main card's coldest experts, so a long context's KV does not
  move those experts to the CPU ([GPUs](../configuration/gpus.md#peer-mode)). The DFlash 2 drafter runs beside a peer and
  with a layer split as on one card (on a split it sits on the main card and reads the tapped layers over mapped host memory). The server's
  `gpu-mode pool` runs one single-card engine per card, each needing room for the model and its KV cache, with `--max-running`
  per card ([GPUs](../configuration/gpus.md#request-pooling)).
- **Tensor mode:** `gpu-mode tensor` splits every layer and every expert between two cards
  ([GPUs](../configuration/gpus.md#tensor-mode)).

On two 16 GiB RTX 5070 Ti cards at 250 W each, the stock NVFP4 pack on v0.7.2 read a 519,647-token cold prompt at
13,389 tok/s when the worker logged `do not fit CUDA1's slots; read on CUDA0`. With more expert slots on the peer,
the worker assigned it layers 20–39 and read the same prompt at 24,067 tok/s. Median time to first content fell
from 39.27 to 21.75 s across three paired runs at the same 524,288-token capacity. GPU order, expert placement,
n-gram residency and drafting settings changed together. In a separate native decode comparison, conversation and
structured output gained 4.0% and 15.2%, while prose lost 2.6%.
[Both configurations, per-run measurements and reproduction steps](https://github.com/jemo19/basalt/tree/5ecca56057ccebaf23d373755b5a5ff0f76513e1)

### Direct n-gram row cache

With `--ple-io direct`, `--ple-row-cache N` sets a per-reader limit rounded down to a multiple of eight.
The index costs eight bytes per slot. Row storage grows in blocks of up to 4096 rows as requests arrive.
Each group of eight slots evicts its least recently used row. Eviction reuses storage and closing the reader
releases it. Set the limit to zero to skip caching.

## Drafting

On by default (`--spec` default 8; `--spec 0` turns it off): with the pack's DFlash 2 block drafter when it has
one (below), else with its MTP drafter. Greedy output is bitwise the same
with drafting on or off. The converter gives the drafter a draft vocabulary (`data/draft-vocab/qwen4-mtp.txt`, the
`mtp/draft_vocab` section): its draft steps score those tokens' head rows, plus the conversation's own tokens that the list
lacks, instead of the whole 248,320-row head: an int8 head (`head_i8`, the published pack) or a Q6_K one is read in place
through the list, other heads from a copy of those rows. A pack converted without it drafts over the whole head and is
slower.
`--draft-vocab FILE` replaces the pack's list at load, without converting again. FILE holds int32 token ids in the
converter's `--draft-vocab` form: a base tier in strictly ascending order, then optionally an added tier in strictly
ascending order, no id twice, and at least 1,024 vocabulary tokens left out. It is read and checked once at start (a
malformed file is refused even with drafting off). The MTP scores the base tier and its 512 context rows, and the added
tier too for 32 rounds after a window holds one of its tokens; the block drafters (DFlash 2, DMTP) score the base tier
and their 1,024 context rows. A drafter whose head scores the whole vocabulary (a block drafter without the int8 head,
the MTP's whole-head diagnostic modes) refuses the flag. Each draft step reads one head row per listed token, so a
shorter base tier makes the steps cheaper; tokens it lacks are proposed only from the context rows. Greedy output is
the same with any list. Exactly sampled output keeps the model's distribution, but a seeded reply can differ, since the
drafts decide which draws are made. Under `--relaxed-drafting` the list changes which drafts can be kept, so no
equivalence holds.

On the GPUs the old-GPU runtime serves, the draft layer is a pack of its own:
`convert.py --gguf QWEN4.gguf --mtp-only --compat-bf16 --draft-vocab IDS --out MTP.basalt` writes it from a GGUF that holds the
next-n block, and `--mtp MTP.basalt` loads it. Windows hold up to 4 tokens, the draft head adds the context's own tokens to its
list, and the output is that of plain decode. `--mtp` also takes a DFlash 2 block drafter as a pack of its own
(`convert.py --drafter DFLASH2_DIR --out DRAFTER.basalt`, 0.42 GB): it drafts from the rows of five of the model's layers and
takes 224 MiB on the card with the output head, and its numbers are below. A server can also draft without the pack: where the reply repeats text of the
conversation (an edited file, a quoted function), the tokens that followed the earlier occurrence fill the window, at no cost
in VRAM. This lookup is on by default, on one card and on two, where the runs below measured it. `--suffix-draft 0` or `--spec 1`
gives plain decode. The engine
times its windows and stops taking those that cost more than their tokens are worth. Under `--reproducible`, which cannot
time a window, a server without the draft layer keeps plain decode.

Measured with UD-IQ4_XS, `--max-context 32768`, lookup (`--suffix-draft 3`) against `--suffix-draft 0`, server starts of
each in turn: two a side at v0.10.0 (commit 5988a11ac) on the RTX 3070 and the GTX 1080, four a side at commit 83e3cdf71 on the
RTX 2070 and on the two cards (there alone on the PC). The repeated code is a module of this repository written out again
with one name changed, the new text a story asked for after a manual:

| Card | Request | Prompt | New tokens | Plain tok/s | Lookup tok/s |
|---|---|---|---|---|---|
| RTX 3070 (220 W) | repeated code | 1,897 | 256 | 74.6, 73.6 | 129.7, 130.3 |
| RTX 3070 (220 W) | new story | 1,924 | 300 | 87.4, 87.3 | 87.0, 87.1 |
| GTX 1080 (180 W, PCIe x8) | repeated code | 1,897 | 256 | 40.1, 41.2 | 69.1, 70.0 |
| GTX 1080 (180 W, PCIe x8) | new story | 1,924 | 300 | 43.8, 45.2 | 44.6, 44.9 |
| RTX 2070 (175 W) | repeated code | 1,897 | 256 | 67.0, 67.1, 66.9, 66.4 | 107.4, 106.7, 107.3, 107.5 |
| RTX 2070 (175 W) | new story | 1,924 | 300 | 71.4, 74.0, 74.3, 74.1 | 74.2, 74.0, 73.7, 73.5 |
| RTX 3070 + RTX 2070 SUPER (220 W, 215 W) | repeated code | 1,897 | 256 | 94.6, 96.9, 95.8, 95.4 | 179.3, 178.8, 180.2, 176.3 |
| RTX 3070 + RTX 2070 SUPER (220 W, 215 W) | new story | 1,924 | 300 | 97.8, 99.1, 99.2, 99.0 | 98.5, 98.0, 98.4, 98.3 |

The text was the same with and without lookup in every start, also for the code and (on the RTX 3070) the story sampled with
a seed. On repeated code every draft was kept (187 to 189 of the 256 tokens). On the story the engine tried 3 to 5 drafts, kept
at most 2, and wrote 0.4 % slower on the RTX 3070 and 0.5 % slower on the two cards; on the GTX 1080 and the RTX 2070 the
plain starts differ among themselves by 3 to 4 %, more than lookup changed. With two starts a side a loss of about 1 % on
new text is not excluded. Other programs ran on the PCs of the single cards during their runs.

Two chats sent at the same moment to one server on the two cards, which takes them in turn (same four starts a side): the
repeated code went from 108 to 221 tok/s, and the story beside it wrote at 99.6 tok/s without lookup and 99.5 with it. All
texts were the same.

The default itself, with no flag given, ran on the RTX 3070 at commit b7cb2fefd against `--suffix-draft 0`, again with two
chats at once, while other programs ran on the PC: all eight texts of each chat were the same, and the repeated code went
from 74 to 81 tok/s to 139 to 148. Its story times differ by 11 % among the plain starts, so they show nothing.

The block drafter (`--mtp DRAFTER.basalt --suffix-draft 0`, the pack with the shipped draft list) against plain decode
(`--suffix-draft 0`), commit dd4e259d5, UD-IQ4_XS, `--max-context 32768`, greedy, two server starts a side in the order plain,
drafter, drafter, plain, alone on the PC. Each start answers three chats and then a second turn of each, whose first turn is
reused from the cache; every reply is 256 tokens:

| Card | Request | Prompt | Plain tok/s | Drafter tok/s | Drafts kept, first start |
|---|---|---|---|---|---|
| RTX 2070 SUPER (215 W) | advice from a manual | 2,104 | 80.4, 80.5 | 86.7, 88.3 | 100 of 134 |
| RTX 2070 SUPER (215 W) | its second turn | 2,379 | 80.2, 80.5 | 94.0, 93.0 | 129 of 151 |
| RTX 2070 SUPER (215 W) | a new class for a module | 2,244 | 78.7, 79.5 | 101.1, 105.1 | 159 of 189 |
| RTX 2070 SUPER (215 W) | its second turn | 2,519 | 77.3, 78.5 | 105.7, 105.9 | 173 of 199 |
| RTX 2070 SUPER (215 W) | new story | 2,078 | 82.0, 81.7 | 78.6, 80.5 | 59 of 92 |
| RTX 2070 SUPER (215 W) | its second turn | 2,353 | 83.8, 83.9 | 81.4, 80.9 | 68 of 102 |
| RTX 3070 + RTX 2070 SUPER (220 W, 215 W) | advice from a manual | 2,104 | 98.3, 99.3 | 112.2, 110.0 | 126 of 177 |
| RTX 3070 + RTX 2070 SUPER (220 W, 215 W) | its second turn | 2,379 | 99.2, 99.5 | 119.7, 121.5 | 141 of 190 |
| RTX 3070 + RTX 2070 SUPER (220 W, 215 W) | a new class for a module | 2,244 | 98.6, 98.7 | 134.1, 135.0 | 167 of 210 |
| RTX 3070 + RTX 2070 SUPER (220 W, 215 W) | its second turn | 2,519 | 98.8, 99.0 | 141.4, 143.2 | 177 of 211 |
| RTX 3070 + RTX 2070 SUPER (220 W, 215 W) | new story | 2,078 | 98.5, 98.7 | 94.1, 91.9 | 83 of 154 |
| RTX 3070 + RTX 2070 SUPER (220 W, 215 W) | its second turn | 2,353 | 99.5, 99.8 | 99.0, 98.5 | 97 of 164 |

All 24 replies with the drafter are the text of plain decode. Code and advice write 9 to 44 % faster. The story wrote 3 %
slower on the one card and 6 % slower on the two in its first turn, 1 % in its second: the engine kept drafting there, since
half to two thirds of its drafts are kept, which nearly pays. On the RTX 2070 SUPER the drafter takes the place of 166 of the 2,846
experts the card holds.

Since commit 3c3ee52a6 the drafter rests where it does not gain 3 % over plain rounds, and it is tried again as the chat
goes on. The same runs on the two cards with five chats (the three above, a second story of 2,088 tokens and a question of
2,077 with a short answer), drafter against plain, first and second turn: advice 1.153 and 1.198, code 1.371 and 1.449, the
short answer 1.141 and 1.171, the story 0.984 and 0.992, the second story 0.996 and 0.991. On the RTX 2070 SUPER alone: advice
1.114 and 1.184, code 1.322 and 1.369, the short answer 1.110 and 1.142, the story 0.994 and 0.994, the second story 0.996
and 0.991. All 30 texts of each are those of
plain decode. A resting drafter still costs the experts whose place it took (147 of 3,657 on the second card) and the drafts
that test the text again, up to 2 % in these runs. With lookup on, as a server has it by default, lookup with the drafter
against lookup alone on the two cards: advice 1.136 and 1.197, code 1.367 and 1.452, the short answer 1.128 and 1.212, the
story 0.983 and 0.978, the second story 1.003 and 0.992, the same texts again. On the RTX 3070 alone an earlier state of this
policy ran, which judged a drafting phase by its last rounds and so kept drafting on a story more often: advice 1.193 and
1.241, code 1.461 and 1.505, the story 0.994 and 1.071, the second story 1.042 and 0.974. On a GTX 1080, by the command
line with one prompt of each kind and 128 tokens, code writes 19 % faster and the story 5 % slower: a reply that short is
mostly the policy's first drafts. So the drafter is for code and for answers that follow their sources, and it stays a flag.

An earlier run on one RTX 2080 Ti (11 GB, 300 W, PCIe 3.0 x16, Xeon E5-2686 v4), commit 4072bccb4, four server starts each:

| Request | Prompt | New tokens | Plain tok/s | Lookup tok/s |
|---|---|---|---|---|
| A module written out again with one name changed | 1,897 | 900 | 66.3 | 119.8 |
| A module written out again with docstrings added | 1,672 | 900 | 60.7 | 118.0 |
| The first one sampled (temperature 0.8, seed 7) | 1,897 | 400 | 61.8 | 121.4 |

The text was the same with and without lookup in every start, sampled too. Four texts that repeat nothing (three stories and
an essay, 600 new tokens each, seven starts a side) took 0.25 % longer with lookup; the starts differ among themselves by
about 1 %, so a loss of up to 1 % is not excluded.

`--mtp-window` limits MTP attention to the last N cells (default 32768, or 0 for every cell). A window shorter than the
configured context can keep the draft KV in a GPU ring backed by pinned host RAM, independent of the target's
`--kv-resident` setting. The ring also holds the cells written ahead of the current token and, with per-slot stores,
rollback history. If Basalt cannot pin the host copy, it keeps the draft KV in VRAM.

A whole working draft KV can grow elastically when the session supports elastic KV and there are no per-slot draft stores.
With per-slot stores the working KV is backed at startup, even when the stores and the target KV start smaller. When
the full int8 draft KV is backed, budget about 1.2 kB per configured cell (about 1.16 GiB at 1,048,576 cells). The
startup line beginning with `load: kv draft` reports the draft bytes backed at load.
With two or more slots, INT8 draft KV whole in VRAM (no draft window shorter than the context, no KV streaming) and
virtual memory management, each slot's draft store shares the working draft KV's address ranges: a slot whose store
holds the cells a draft round reads drafts there in place instead of copying its pages into the working KV and back.
The working draft KV is fully backed at startup. Each slot's codes and scales grow and shrink with its sequence,
rounded independently to allocation granules. The startup line beginning with `mtp: draft K/V:` reports the working
bytes and page tables.
On one GPU with every target expert resident, eligible slots share a draft pass so its layer weights are read once for
several slot rows. Other placements continue drafting slot by slot.

RadixArk's DFlash 2 block drafter ([RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2),
0.8 GB of BF16 as released, stored rounded in the pack) joins a pack as its `dflash2` section and is then the default drafter (`--drafter mtp` takes
the MTP instead):

```sh
python3 tools/convert/convert.py --drafter Qwen4-35B-A3B-Dflash2 --into Qwen4-35B-A3B.basalt --undo-dir UNDO
```

It reads five target layers, each as the next layer's block input (the hyper-connection read's mixed rows), and drafts a
causal block of 7 tokens in one pass, its selector picking the path through the target head's top 16 candidates. With
the pack's draft vocabulary its head scores the list's base tokens and 1,024 context rows (the tokens the list lacks
that the conversations used: each draft's anchor, a prompt's latest 768) instead of every row, and its selector holds the
listed tokens' rows on the card: the whole codebooks stay in pinned host memory, read for the other tokens (the same
values, so the same drafts). It is
much faster than the MTP on structured output (nearly every draft kept, over 7 tokens a window) and a little slower on prose.

### Several chats at once on GTX 10 to RTX 30 cards

The old-GPU runtime runs one request at a time unless a server gets `--max-running N`; the others wait in line. With it, N chats
have their recurrent state on the cards and can write at the same time. It is not a default: every further chat takes
room from the experts, also while one chat writes alone.

- **How they run:** chats that write at the same time go through the weights together, a token of each in a pass, up to 8 a
  pass. The products, the experts and the output run once for all rows, the recurrent layers and the attention for each chat on its
  own memory. A prompt is read in one piece, and the others wait for it.
- **Drafts:** with the block drafter or lookup, each chat drafts from its own text, and a chat that writes alone drafts as without the flag.
  Where several write, they share a pass with a token of each, and a chat's drafted window runs alone, before or after it, only where its
  tokens cost less than the chat's row in the shared pass: by the times this server measured of both, and by how many of the
  drafts are likely to hold. That is mostly a chat that writes existing text out again. The drafter rests for a chat whose windows do not save
  more time than it takes, and tries again after 32 windows, then 64, up to 512. With `--reproducible`, which goes by no
  time, every chat has its drafted window. The draft layer as a pack of its own (`--mtp-only`),
  `--copy-window` and `--vision` work with one chat only: the start refuses them with `--max-running` 2 or more.
- **Same output:** the texts, and the logits of every written token, are those of the same chats one after the other without the flag, and
  without drafts. Checked at commit 7e71c0cbb with UD-IQ4_XS and `--kv fp16` on an RTX 3070, an RTX 2070 SUPER, both together and a GTX
  1080: up to 8 chats at once, more chats than slots, chats that begin, end and leave while others write, and chats that wait in RAM
  between two turns; not every case on every card. One chat without the flag, with the drafter, has the logits it had before this was built.
- **Memory:** on an RTX 3070 at 32,768 tokens of context a further chat takes about 116 of the 2,821 experts off the card (188 MiB), with the
  drafter about 125 (204 MiB). The chats' K/V together has one context's room: past that a chat that is not running waits in RAM.

Writing speed of all chats together, in tok/s. Without drafts, 256 tokens each after prompts of 1,127 to 2,553 tokens, each chat from
a page of text, two starts a side (commit 9a5c88b39 against c8917cf9e, where chats took turns):

| Cards | Chats | In turn | Together |
|---|---|---|---|
| RTX 3070 (220 W) | 1 | 86.4 | 86.5 |
| RTX 3070 (220 W) | 2 | 87.0 | 129.1 |
| RTX 3070 (220 W) | 4 | 83.4 | 156.4 |
| RTX 3070 (220 W) | 8 | 75.4 | 152.0 |
| RTX 3070 + RTX 2070 SUPER (220 W, 240 W) | 1 | 101.8 | 101.7 |
| RTX 3070 + RTX 2070 SUPER (220 W, 240 W) | 2 | 102.0 | 149.7 |
| RTX 3070 + RTX 2070 SUPER (220 W, 240 W) | 4 | 102.1 | 194.5 |
| RTX 3070 + RTX 2070 SUPER (220 W, 240 W) | 8 | 100.6 | 218.2 |

Four tasks of a coding day (a test program for a class, a file written out again with changes, an introduction in prose, a question about
a text), 384 tokens each after prompts of 3,971, 773, 3,502 and 3,674
tokens, two starts a side at commit 7e71c0cbb, each task's text the same on every start of the same cards. "One by
one" is one chat after the other on a server without the flag, with the drafter and lookup:

| Cards | Chats at once | No drafts | With the drafter and lookup |
|---|---|---|---|
| RTX 3070 (220 W) | one by one | | 117.9, 118.6 |
| RTX 3070 (220 W) | one by one, `--max-running 4` | | 111.4, 111.6 |
| RTX 3070 (220 W) | 2: test program, file | 105.7, 105.0 | 127.5, 129.0 |
| RTX 3070 (220 W) | 2: prose, question | 132.8, 132.5 | 123.7, 122.3 |
| RTX 3070 (220 W) | 4 | 121.8, 123.3 | 117.4, 116.8 |
| RTX 3070 + RTX 2070 SUPER (220 W, 240 W) | one by one | | 138.9, 140.0 |
| RTX 3070 + RTX 2070 SUPER (220 W, 240 W) | one by one, `--max-running 4` | | 139.5, 139.3 |
| RTX 3070 + RTX 2070 SUPER (220 W, 240 W) | 2: test program, file | 147.5, 146.9 | 157.3, 152.1 |
| RTX 3070 + RTX 2070 SUPER (220 W, 240 W) | 2: prose, question | 149.2, 148.9 | 145.2, 146.8 |
| RTX 3070 + RTX 2070 SUPER (220 W, 240 W) | 4 | 186.2, 186.0 | 182.5, 181.6 |

So on two cards several chats at once write a third more in all than one after the other. On one 8 GB card with the drafter four
chats at once write no more than one after the other: there the gain is that nobody waits in line. Where drafts do not pay, the
drafter costs 1 to 8 %: it takes the place of 174 of the 2,821 experts on the RTX 3070 with two chats.

## Speed

Decode windows run the experts on the card with 16-bit activations on the tensor-core tiles, with or without experts spilled,
and a peer card runs its experts on the same tiles. The experts the CPU computes, and the main card's share beside a peer or
a layer split while experts spill, read 8-bit activations (q8_1, one scale per 32 values), which measures the same on quality
suite v2 ([precision](../precision/qwen4-35b-a3b.md#activations)). Prompt reads of 1,024 tokens or more run them as
FP4 products. With experts spilled, batched output is not bitwise the solo output: a row's expert can run on the card in a
wide window and on the CPU alone ([continuous batching](../architecture/continuous.md)).

RTX 5090 at 400 W, `--kv int8`, `--ple-io ram`, `--max-context 262144`, one request at a time (`bench.sh`, the second of two runs).
Decode, tok/s:

| Test | Drafter off (`--spec 0`) | MTP (`--drafter mtp`) | DFlash 2 (the default on one card and beside a peer) |
| --- | ---: | ---: | ---: |
| Conversation | 313 | 392 | 445 |
| Structured output | 313 | 529 | 1,080 |
| Prose | 313 | 346 | 369 |

Prompt read, tok/s (one request through the server, the second of two):

| Prompt | tok/s |
| --- | ---: |
| 16K tokens | 32,715 |
| 32K tokens | 31,173 |

Concurrent structured-output requests of 4096 tokens each (DFlash 2, `--max-context 16384`), aggregate tok/s while all run:

| Requests | 1 | 4 | 8 | 32 |
| --- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B | 1,059 | 2,398 | 3,386 | 5,581 |

### KV cache formats

`--kv nvfp4` (E2M1 codes, an E4M3 scale per 16 values, Hadamard-rotated) runs on the tensor-core attention for verify and batch windows, so it takes batch windows and all 64 slots (`tools/batch_identity.py` holds at 2, 16 and 64 slots). It is opt-in: about +0.004 to +0.008 KLD against int8 on quality suite v2 ([precision](../precision/qwen4-35b-a3b.md#kv-cache)). RTX 5090, Qwen4-35B-A3B NVFP4 pack, tok/s as int8 then NVFP4:

| Test | int8 | nvfp4 |
| --- | ---: | ---: |
| Conversation | 494 | 540 |
| Structured output | 1,157 | 1,177 |
| Prose | 407 | 403 |
| C=1 / 4 / 16 / 32 concurrent | 918 / 2,151 / 4,311 / 5,220 | 972 / 2,207 / 4,315 / 5,291 |
| C=64, steady / whole run | 5,222 / 4,155 | 5,198 / 4,934 |
| Deep decode, 128K / 500K / 1M | 387 / 383 / 288 | 422 / 377 / 291 |
| Cold prompt read, 128K / 500K / 1M | 29.6K / 23.2K / 18.1K | 31.6K / 24.9K / 19.4K |

The cells a little below int8 (prose, C=64 steady, 500K) differ in acceptance, not speed: the time per window is equal or lower.

`--kv-resident N` streams the cache from pinned RAM. With `nvfp4` the streamed cache takes the fused decode prelude and its slots share batch windows (the resolve runs on parallel blocks, PDL-linked), and its output is bitwise the resident cache's. Streamed `nvfp4` on the same card at 32K: structured output 1,152 tok/s against 1,178 resident, and 16 concurrent requests 4,359 against 4,488. At 128K and 500K it is 7 to 9% below resident (the PCIe page copies) and frees 2.7 GiB at 500K. Streamed `fp16` and `k8v4` still take turns.
