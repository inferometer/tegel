# Qwen3.8-Flash-Next

Runs with the same command as any model: `basalt serve PACK`. What it supports next to the others: [models](index.md). Rounding and
quality: [precision](../precision/qwen38-flash-next.md).

## On GTX 10, RTX 20 and RTX 30 cards

An old-GPU build ([Tegel](../../README.md)) runs a pack made from a GGUF, here ISTA-DASLab's GSQ-RCO files in IQ3_XXS. In the
toolkit's folder, after the build of the README:

```sh
uv tool run --from huggingface-hub hf download ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF --include "IQ3_XXS/*" --local-dir models
.venv/bin/python tools/convert/convert.py --gguf models/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
    --compat-bf16 --no-vision --out models/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS.basalt
```

The download is 76 GB in two files and the pack 78 GB, so 154 GB of disk while both are there. The pack does not need the GGUFs. Its
experts take 40 GiB, and those the cards do not hold must fit in the free RAM. The [speeds](../oldgpu/SPEED.md) were measured
with 48 GB of free RAM. Start it as the README starts Qwen4, with this pack as `model`.

- **Cards:** one, or two with `"gpu": "0,1"` and `"gpu-mode": "split"`. `peer` is refused.
- **`kv`:** `fp16` (default) or `int8`. The others are refused. `kv-resident` is [untested](../oldgpu/LONG_CONTEXT.md) with this model.
- **One request at a time** (`max-running` 1). [Pictures and video](../oldgpu/PICTURES.md) with `"vision": "dynamic"`, once the
  projector is added to the pack.
- **No draft layer.** None has been run with this model on these cards, and a pack that carries a drafter, as Basalt's own
  do, is refused. A server drafts by lookup in the conversation instead ([Qwen4's page](qwen4-35b-a3b.md#drafting) describes
  it): on by default on two cards, where it was measured, and on one card only with `--suffix-draft 3` or `--spec 4`, since
  no run has measured this model there. `--suffix-draft 0` or `--spec 1` gives plain decode. Outside a server, `spec` above 1 stops
  the start with `--spec needs a drafter`.
- **Lookup, measured** on RTX 3070 + RTX 2070 SUPER (220 W and 215 W, `"gpu-mode": "split"`) with GSQ-RCO-IQ3_XXS at v0.10.0
  (commit 5988a11ac), `--max-context 32768`, against `--suffix-draft 0`, two server starts of each in turn: a module written
  out again with one name changed (prompt 1,886, 256 new tokens) 41.0 and 40.7 tok/s plain, 64.4 and 65.2 with lookup, 190
  of 190 drafts kept; a new story (prompt 1,913, 300 new tokens) 47.3 and 47.8 plain, 47.4 and 47.4 with lookup, 1 of 5
  drafts kept. The text was the same in every start, greedy and for the code sampled with a seed. With two starts a side a
  loss of about 1 % on new text is not excluded, and other programs ran on the PC during the run. One card has no run.
- **Turns in a chat:** the CPU computes a part of a short prompt's experts beside the cards. On RTX 3070 + RTX 2070 SUPER (`split`,
  context 8,960, Ryzen 5 3600XT, all experts in RAM or on the cards, no drafts), the first token after 134 new tokens came in 582 and
  583 ms, after 404 in 865 and 867, after 704 in 1,106 and 1,109, and after a cold prompt of 3,048 tokens in 3,346 and 3,365 (84a0f8668).
  Before, with 81aa438ce, it was 720 and 724, 1,010 and 1,022, 1,207 and 1,213, and 4,224 and 4,285. With less free RAM:
  [MEMORY.md](../oldgpu/MEMORY.md#qwen38-flash-next-with-less-ram-than-its-experts-need).
- **Unsloth's `UD-IQ1_S`** has not been run on these cards. One of its layers has gate and up rows of different types, which they read.

The rest of this page describes Blackwell cards.

## Pack

Packs on [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt), all named `Qwen3.8-FN-` plus:

- `NVFP4-DQ6_K` (default) and `NVFP4-DQ8`: NVIDIA's NVFP4 experts. `D` is the dense projections' format: Q6_K, or Q8_0 for DQ8.
  DQ8 is slower than DQ6_K and has a lower KLD ([precision](../precision/qwen38-flash-next.md#6-bit-dense-projections)).
- `UD-IQ1_S`, `UD-IQ1_M`, `UD-IQ2_XS`, `UD-IQ3_XXS`, `UD-IQ4_XS`, `UD-Q4_K_XL`, `UD-Q5_K_XL`, `UD-Q6_K_XL` and `Q8_0`: Unsloth's GGUF types.
- Unsloth's `UD-IQ1_S` GGUF converts as shipped (70.4 GB). One of its layers has IQ2_S gate and IQ2_XXS up rows; every layer runs
  the same fast kernels as the other UD packs.

EXL3 packs are converted locally from ExLlamaV3's EXL3 quants and not published: [model file](../model-file/qwen38-flash-next.md#flash-next-exl3-pack), [precision](../precision/exl3.md).

Sizes are on the card. The layout, and how to build a pack: [model file](../model-file.md).

## Memory

- **Context:** `--max-context`, default 8,192. The KV cache grows with it. `--kv fp16` (default), `int8` (half the VRAM), `nvfp4`,
  `k8v4` and the experimental `k8v5` (928 bytes per cell against `int8`'s 1,056 and `k8v4`'s 816) trade precision for VRAM
  ([precision](../precision/qwen38-flash-next.md#measured-costs)).
- **Experts:** the main card's cache holds the most routed ones, system RAM the rest, and an adaptive tier moves them as the
  conversation changes ([adaptive tier](../configuration/adaptive.md)).
- **RAM:** before the RAM copy, the checkpoint blocks of one conversation (`--prompt-cache` and one for a save) are allocated
  (page-locked, so a checkpoint saves and restores at link speed and a save runs beside the first decode window); the other
  slots' blocks come after the load, from the RAM the copy leaves above the reserve. The RAM of the page-locked prompt buffers
  is held: the PLE rows at the largest chunk, a split's hand-offs, and the peer's prompt layers' weights, hand-offs and staging.
  Each buffer takes its held RAM when it is made; what none takes goes back before the top-up. The copy then leaves
  `--ram-reserve-mib` free beside the driver's page tracking (`RAM floor X GiB of N GiB free` when experts stay on the SSD).
  The start's pass fills the main card first; the copy takes its RAM as the pass reads into it and is page-locked once read.
- **Cards:** `gpu` names the cards and `gpu-mode` what they do ([GPUs](../configuration/gpus.md)); one card is the default, and the
  start warns when `gpu` is unset and more are visible.
  - `peer` (up to four cards): the main card runs every layer; each peer holds experts the main card does not, computes their rows
    in every decode window and their share of each prompt chunk, and reads a share of the layers of long prompts. Room the peer has
    left holds copies of the main card's coldest experts, so the experts the elastic KV pushes off the main card are
    already on the peer ([GPUs](../configuration/gpus.md#peer-mode)). A peer faster
    than the main card also takes a share of each GDN mixer and of the head. The peer run scores BF16 KLD 0.06174 against
    0.06221 on one card, top-1 91.84% against 91.80% ([wikitext KLD](../precision/quality.md#wikitext-kld)).
  - `split` (up to eight cards): the layers are cut by `gpu-share` (free VRAM by default), each card holding its layers' dense
    weights, caches and experts; windows overlap on two cards ([GPUs](../configuration/gpus.md#split-mode)). On a split with `--adapt-every` above 0, the server runs the adaptive round every N windows, and each card's cache swaps in the experts it uses most. The split elastic KV and its swaps are measured on Qwen4-35B-A3B only. Flash-Next runs the same code and is not measured.
  - `tensor` is refused.
- **Elastic KV:** with `--max-context` above 32,768 (and not with `--kv-resident` or `--vram-elastic`), each session
  backs its first 32,768 cells at start. More cells come from the expert cache when a request needs them, and go back when it does
  not. On a layer split each card does this for its own layers' cells. The split elastic KV is measured on Qwen4-35B-A3B only. Flash-Next runs the same code and is not measured. An idle conversation's KV moves to RAM after 15 s. The startup line `elastic KV: ...` shows the figures, and
  `elastic KV: about N cells fit in the S sessions ...` gives the ceiling: the cells all sessions can hold before the expert
  cache reaches the slots a prompt chunk needs, past which a request is refused. The cells come from the VRAM free above the
  reserve (with slots, above the window graphs' room too), then from the expert cache's tail. The server's `kv` line states
  the same ceiling in GiB and tokens ([the console log](../running.md#the-console-log)), and `/v1/status` gives its current value as
  `context.elastic_kv_ceiling` (null without elastic KV), so a client can compact a conversation first. `--kv-pool N` or
  `full` holds the KV of N tokens (or of every slot's whole context) from the end of the start: those cells take no VRAM
  when a request backs them and give none back, and the ceiling counts them ([running](../running.md#concurrent-requests)).

## Long prompts

- `--prefill auto` reads a long prompt in the fewest equal chunks under a cap. On one card that holds every expert in VRAM the
  cap is 16,384 tokens: a longer chunk's expert-cache loan costs more to refill over PCIe than it saves. When experts stream
  from RAM, or the cards run in `gpu-mode peer` or a layer split, it is 65,536 (16,384 for experts under 1.5 MiB), since every
  chunk streams the experts again. What the expert cache can lend a chunk can lower it. The CPU computes 0.6 of the prompt
  experts that stream (`--prefill-cpu-share`).
- A fresh part of 64 tokens or fewer goes through decode windows (`--short-read`).
- With `gpu-mode peer`, a long prompt is read as a pipeline over the cards ([GPUs](../configuration/gpus.md#peer-mode)).
- Prompts beside decoding slots: [running](../running.md#prompts-beside-decoding-slots).

## Drafting

On when the pack has the MTP drafter (GTX 10, RTX 20 and RTX 30 cards: [above](#on-gtx-10-rtx-20-and-rtx-30-cards)). `--spec N` sets the window (default 8: the last accepted token plus up to 7 drafts).
`--spec 0` turns it off. `--suffix-draft` (default 3) also fills a window from an earlier repeat in the context. Output is exactly
plain decoding's ([precision](../precision/qwen38-flash-next.md#drafting-does-not-change-output)). Structured output drafts best
and prose least.

## Parallel slots

Slots come from the elastic KV: one request runs at a time unless `--max-running N` asks for up to 64
([running](../running.md#concurrent-requests)), and the batch windows are sized for N slots, so more slots leave a smaller
expert cache. A start whose KV is not elastic (`--kv-resident`, `--vram-elastic`, a context the elastic base
covers) gives each of its N slots the whole context. A layer split whose cards cannot hold a slot of the whole context beside one conversation runs one conversation with no slots. Every `--kv` format serves its slots: `fp16` (resident), `int8`, `k8v5` and `nvfp4` (resident or streamed) run the slots' rows in shared windows, and `k8v4` and streamed `fp16` have no shared-window attention kernel, so their
slots take turns on the single-stream
window (about a tenth below one stream's speed in total, not a gain from more streams). A slot backs the KV cells its conversation
holds (its running state and as many cells again as it has, from the expert cache), an idle conversation's KV moves to RAM when
a slot needs its room, and the slots share one set of single-stream window graphs. Rounds of
several slots draft only where the rounds measured more tokens a second that way (continuous batching's `SpecPolicy`).

## Images and video

`--vision dynamic`, a GPU number or `cpu` ([vision](../running.md#vision---vision)). Video works with images on and FFmpeg on the
machine; frames decode on the GPU with NVDEC ([video](../running.md#video)).

## Chat, thinking and tools

- **Template and calls:** the checkpoint's template (`serve/chat_template.jinja` shape) with
  `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>` calls, several per turn. A
  `<tool_call>` with no `<function=` behind it is text, in the answer as in the thinking. When the request offers no
  tools (including `tool_choice: "none"`), a call stays in the thinking or answer as text.
- **A call inside the thinking:** the model may write the call before its own `</think>`. A call there ends the thinking
  and is a call, as Qwen's own parsers take one: at the start of a line, outside code. A tag the thinking mentions in a
  sentence, on a line with no name behind it, or inside a code fence or an inline span stays thinking text, so a turn
  that reads or quotes call markup keeps its thinking. The quote test looks at the tag's own line: a quote left open on an
  earlier line neither hides a later call nor turns one into text. A fence the thinking ended inside still pairs the answer's fence
  lines, but it does not turn a call the model writes in its answer into text.
- **A marker inside a quote:** a turn that writes about the end-of-turn marker ("the parser extracts `<|im_end|>`") ends
  its answer on it. Where the answer stops just inside a quote the model opened, the marker stays text and the reply goes
  on, so the answer is not cut in the middle of a sentence. A quote that closes one, as at the end of an answer wrapped
  in quotes, opens nothing, so the marker after it ends the turn. An apostrophe inside a word is no quote at all:
  `It's called 'strata'` ends after its pair of quotes, and the marker there ends the turn. A `'` or `"` right after a
  digit is a measure (`6'9"`), so the marker after it ends the turn, also where the model did open a quote there.
- **Replayed thinking:** an earlier turn's thinking goes back into the prompt with its tags as text, so a call written there is
  never a marker.

## Lossy flags

Off by default. `--relaxed-drafting`, `--route-prior` and `--route-tail-skip` each change output, and each is named in one start
warning. What they do and what they cost: [precision](../precision/qwen38-flash-next.md#relaxed-drafting); the two routing flags
work the same on every MoE model ([quality](../precision/quality.md#lossy-routing-flags)).

## Limits

- **Two-card idle sleep** can drop the second card's experts until restart (seen at context 8,192 without elastic KV, not at 64K or
  262,144).
