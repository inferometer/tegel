# Speed techniques, and which model has which

What makes models faster on GTX 10, RTX 20 and RTX 30 cards, and where it is still missing. Read it when you bring up a model, and when a change makes
one model faster: another may have the same gap. A new technique or a new model updates the table.

Numbers come from runs, with the commit where it is known. "Calculated" is an estimate from sizes and rates, not a result. A number of one model or
card is no promise for another one.

## The table

Read from the code, not from runs. **yes**: the model's old-GPU path uses it. **COULD**: it fits the model, and the model does not have it. These are
the gaps. **-**: it does not apply; the section says why. **tried**: built and measured, without a gain.

Q4 = Qwen4-35B-A3B, FN = Qwen3.8-Flash-Next, NC = NemoChonk, NT = Nemotron Cascade 3, IK = Inkling 2 Mini, 27B = Qwen3.8-27B, MG = Muse Glimmer 1.5.
The last two are dense: they have no experts.

| Technique | Q4 | FN | NC | NT | IK | 27B | MG |
|---|---|---|---|---|---|---|---|
| [1 Skip the zeros after a squared ReLU](#1-skip-the-zeros-after-a-squared-relu) | - | - | yes | yes (l) | - | - | - |
| [2 CPU computes some of a prompt's experts](#2-cpu-computes-some-of-a-prompts-experts) | yes | yes (a) | yes | yes | yes | - | - |
| [3 CPU and link share a token's misses](#3-cpu-and-link-share-a-tokens-misses) | yes | yes | yes | yes | yes | - | - |
| [4 Read ahead over the link](#4-read-ahead-over-the-link) | yes | yes | yes | yes | yes | yes | yes |
| [5 Lend expert places to long chunks](#5-lend-expert-places-to-long-chunks) | yes | yes | yes | yes | yes | - | - |
| [6 Longer chunks where the link is the limit](#6-longer-chunks-where-the-link-is-the-limit) | yes | yes | yes | **COULD** | yes | yes | yes |
| [7 Adaptive expert swaps](#7-expert-swaps-and-a-start-profile) | yes | yes | yes | yes | yes | - | - |
| [7 A recorded start profile](#7-expert-swaps-and-a-start-profile) | yes | yes | yes | tried | yes | - | - |
| [8 Hosted MLP divided, one row](#8-divide-a-hosted-mlp-between-cpu-and-link) | - | - | - | - | - | yes | yes |
| [8 Hosted MLP divided, draft windows](#8-divide-a-hosted-mlp-between-cpu-and-link) | - | - | - | - | - | yes | yes (b) |
| [9 Second card as helper for experts](#9-a-second-card-as-helper) | **COULD** (c) | **COULD** (c) | yes | **COULD** | yes | - | - |
| [10 Split with overlapping chunks](#10-split-with-overlapping-chunks) | yes | yes | yes | yes | yes | yes | yes |
| [10 Idle card of a split helps short prompts](#10-split-with-overlapping-chunks) | yes | yes | **COULD** | **COULD** | - | - | - |
| [10 Checkpoints inside a prompt without the second card's wait](#10-split-with-overlapping-chunks) | yes | yes | yes | **COULD** | **COULD** | **COULD** | **COULD** |
| [11 Cut the layers by measured speed](#11-cut-the-layers-by-measured-speed) | yes | yes | tried | tried | yes | - | - |
| [12 Output matrix on both cards](#12-output-matrix-on-both-cards) | yes | yes | yes | yes | **COULD** | **COULD** | **COULD** |
| [13 Integer products for prompts](#13-integer-products-for-prompts) | yes | yes (d) | yes | yes | yes | yes | yes |
| [14 Prompt attention on tensor cores](#14-prompt-attention-on-tensor-cores) (RTX) | yes | yes | yes | yes | yes | yes | yes |
| [15 One read of the weights for a few rows](#15-one-read-of-the-weights-for-a-few-rows) | yes | yes | yes | yes | yes | yes | yes |
| [16 Recurrence beside the next products](#16-recurrence-beside-the-next-products) | **COULD** | **COULD** | yes | **COULD** | - | **COULD** | - |
| [30 Recurrence in chunks on tensor cores](#30-recurrence-in-chunks-on-tensor-cores) (RTX) | yes | tried | **COULD** | - | - | **COULD** | - |
| [31 Hyper-connection products on tensor cores](#31-hyper-connection-products-on-tensor-cores) (RTX) | yes | yes (s) | - | - | - | - | - |
| [32 BF16 products on tensor cores](#32-bf16-products-on-tensor-cores) (RTX) | yes | yes (s) | - | - | - | - | - |
| [17 Short list of logits from the card](#17-short-list-of-logits-from-the-card) | yes | yes | yes | yes | **COULD** | **COULD** (e) | **COULD** (e) |
| [34 An estimate before the output matrix](#34-an-estimate-before-the-output-matrix) (option) | yes | COULD | - | - | - | COULD | - |
| [18 Routes written straight to host memory](#18-routes-written-straight-to-host-memory) | yes | yes | **COULD** | yes | yes | - | - |
| [19 K/V that grows with the chat](#19-kv-that-grows-with-the-chat) | yes | yes | yes | **COULD** | yes | - | - |
| [20 K/V in RAM](#20-kv-in-ram-and-in-int8) | yes | yes (f) | **COULD** | - | - | - | - |
| [20 K/V in INT8](#20-kv-in-ram-and-in-int8) | yes | yes | **COULD** | **COULD** | yes | **COULD** | **COULD** |
| [20 K/V in RAM behind an index of summaries](#20-kv-in-ram-and-in-int8) | - | - | - | - | yes (p) | - | **COULD** |
| [21 Park chats in RAM](#21-park-chats-in-ram) | yes | yes | yes | yes | yes | **COULD** | **COULD** |
| [22 Lookup drafting](#22-lookup-drafting) | yes | yes (g) | yes | yes | **COULD** | yes (h) | yes (h) |
| [22 Copies read as a prompt](#22-lookup-drafting) (a flag, changes output) | yes | yes (q) | **COULD** | **COULD** | **COULD** | **COULD** | **COULD** |
| [23 Keep and replay recurrent state](#23-keep-and-replay-recurrent-state) | yes | yes | yes | yes | **COULD** | yes | - |
| [24 The model's own drafter](#24-the-models-own-drafter) | yes | **COULD** | yes | - | **COULD** | yes | yes |
| [24 Draft with a part of the output matrix](#24-the-models-own-drafter) | yes | - | - | - | - | yes | **COULD** |
| [25 Read n-gram rows ahead](#25-read-n-gram-rows-ahead) | yes | yes | - | - | - | - | - |
| [26 Page-locked memory](#26-page-locked-memory-huge-pages) | yes | yes | yes | yes | yes | yes | yes |
| [27 Ask for several cache cells before the first is used](#27-ask-for-several-cache-cells-before-the-first-is-used) | yes | yes | tried | yes | yes | yes | yes (i) |
| [28 A block keeps its weights while many rows pass](#28-a-block-keeps-its-weights-while-many-rows-pass) | (j) | (j) | (j) | (j) | yes | (j) | (j) |
| [29 Fixed places in a RAM too small for all experts](#29-fixed-places-in-a-ram-too-small-for-all-experts) | yes | yes | (k) | (k) | (k) | - | - |
| [35 Small tables on the card, not in host memory](#35-small-tables-on-the-card-not-in-host-memory) | yes | yes | yes | yes | yes | - | - |
| [36 FP32 prompt attention in tiles](#36-fp32-prompt-attention-in-tiles) | (n) | (n) | (n) | (n) | (n) | yes | yes |
| [37 Written rows in 16 bits](#37-written-rows-in-16-bits) | - | - | - | - | - | - | replaced by 40 |
| [38 The first of two cards works ahead on drafts](#38-the-first-of-two-cards-works-ahead-on-drafts) | tried | (o) | (o) | (o) | (o) | (o) | yes |
| [39 Windows of 16-bit rows on the int8 tensor cores](#39-windows-of-16-bit-rows-on-the-int8-tensor-cores) | - | - | - | - | - | - | replaced by 40 |
| [40 Written rows in 8 bits, read where the weights lie](#40-written-rows-in-8-bits-read-where-the-weights-lie) | (m) | (m) | (m) | (m) | (m) | yes | yes |
| [43 A chunk's rows rounded once for its experts](#43-a-chunks-rows-rounded-once-for-its-experts) | yes | yes | **COULD** | **COULD** | **COULD** | - | - |
| [50 A chunk's experts in one kernel to their hidden values, and in fewer launches](#50-a-chunks-experts-in-one-kernel-to-their-hidden-values-and-in-fewer-launches) (RTX) | yes | yes (f) | **COULD** | **COULD** | **COULD** | - | - |
| [44 Experts of a few tokens in several queues](#44-experts-of-a-few-tokens-in-several-queues) | yes | yes (f) | **COULD** | **COULD** | **COULD** | - | - |
| [46 Written tokens with inputs in 16 bits](#46-written-tokens-with-inputs-in-16-bits) (option) | yes | yes (t) | **COULD** | **COULD** | **COULD** | - | - |
| [47 A prompt's last layer stops at the keys and values](#47-a-prompts-last-layer-stops-at-the-keys-and-values) | yes | yes | **COULD** | **COULD** | **COULD** | yes | yes |
| [49 Checkpoints that leave from where the state lies](#49-checkpoints-that-leave-from-where-the-state-lies) | yes | yes | yes | yes | yes | yes | **COULD** |
| [48 An invalid number ends the run](#48-an-invalid-number-ends-the-run) | yes | yes | yes | yes | yes | yes | yes |
| [44 One attention kernel on tensor cores for wide heads, written rows in two terms](#44-one-attention-kernel-on-tensor-cores-for-wide-heads-written-rows-in-two-terms) (RTX) | (n) | (n) | (n) | (n) | (n) | (n) | (r) |

- (a) Not in chunks of over 2,048 rows on one card: see the limits of 2.
- (b) Windows of up to 64 rows. From 8 or 9 rows the CPU was too slow on the two machines measured, and the window crosses the link whole.
- (c) `--gpu-mode peer` is refused. The second card helps only inside a split, see 10.
- (d) Not the hyper-connections, which stay in FP32 without (s): see "Tried, no gain".
- (e) A greedy token is found on the card already. A sampled one copies every logit.
- (f) Never timed with this model.
- (g) On by default with two cards. One card was not measured, so there it is off by default.
- (h) Only while the model's drafter is loaded. Without one the window is one row.
- (i) Not its drafter's layers, which were slower with it.
- (j) Its small FP32 products of a prompt (norms, gates, low-rank parts) were not read for this.
- (k) `RoutedExperts` decides expert by expert what the link, the CPU and the other card may take, and its experts change places. Fixed places are not tried there.
- (l) Q4_0 and Q8_0, on cards with tensor cores too: see 1.
- (m) Not tried. It pays only for weights of the types IQ1 to IQ3, and needs a KL comparison for each model.
- (n) Kernels of their own, not compared with this one.
- (o) Not tried. It needs a split and a drafter that makes more drafts at once than a window takes.
- (p) `--kv zha`, off by default. It is 1.5 to 2.7 times as far from FP16 as INT8 up to 38,000 tokens, and 3 (a coding agent) to 15 times (a dialogue) from 92,000 on, with a loss of likelihood; on an RTX A4000 it wrote 11 to 20 % faster than INT8 after 100,000 tokens and 2 to 13 % slower after 8,000, on an RTX 2070 SUPER 4 to 6 % faster and level.
- (q) The same runtime and the same flag. Never run with this model.
- (r) Written rows only, behind `--written-attention cores`, off until its accuracy gate has run. Gemma 4, which has no column here, takes both forms by default.
- (s) `--prompt-products fast`, off by default: 20 to 27% faster reads, and not shown to keep the output at 60,000 tokens. [Speed and price](../precision/qwen38-flash-next.md#old-gpu-prompts).
- (t) With `--row-inputs int16` only: neither its accuracy nor its speed is measured with this model.

## Experts and the link

On one 8 GB card most experts lie in RAM. Then the link and the RAM set the speed, not the card. First look at the start line: how many experts are in
VRAM?

### 1 Skip the zeros after a squared ReLU
- **What:** a squared ReLU makes every negative hidden value zero. With the second (down) matrix stored by columns, the columns of the zeros are
  neither read nor multiplied.
- **When:** the MLP or expert has an ungated ReLU. Gated ones (Q4, FN, IK, 27B, MG) give practically no exact zeros. Count the zeros first. The type
  must have a value of its own for each weight: MXFP4, Q4_0 and Q8_0 have kernels, IQ types cannot.
- **Where:** experts `src/oldgpu/down_by_column.*`, `mxfp4_by_column.*`, `q4_by_column.*` and `src/backend/common/cpu_expert_rows_by_column.cpp`;
  Q8_0 `has_columns()` and `lay()` in `src/oldgpu/dense.*`. A new type adds its layout and kernels beside these and a line in `DownShape`.
- **Measured, NemoChonk:** 84 % zeros on average, 65 % in the lowest layer. One expert on a Ryzen 5 3600XT: 112 to 83 us at 84 % zeros, 123 to 114 at
  65 %. On an older Zen+ CPU 50 % zeros were slower by columns, 150 to 160 us (69456171a). RTX 2070, the down half of 10 experts at 90 % zeros: 26 us,
  where up and down by rows take 241 (85dcb1c3d).
- **Measured, Nemotron:** 88.8 % zeros in the routed experts of written tokens and 86.1 % in the shared expert (counted over 160 tokens). Six
  experts of a layer: 118 to 89 us on an RTX 2070 SUPER, 229 to 158 us on a GTX 1080 (87476253f). Whole model on a GTX 1080 (PCIe x8), two
  runs each with the same tokens (961c559d9): 600 tokens written after 2,048 at 58.1 to 70.8 tok/s, 128 after 8,000 at 37.7 to 44.8. Reading
  there: a cold 2,048 tokens +0.5 %, 8,000 tokens -1.8 %, and 2,048 tokens right after an answer +3.9 % (2.54 to 2.64 s), because the places the
  answer turned are turned back as the prompt meets them; that turn as a whole, read and 600 written, takes 11.1 s in place of 12.9 s. With
  `--prefill-cpu-share 0` the gain in writing is the same, so it does not hang on the CPU's share of a prompt.
- **On cards with tensor cores too, for Q4_0 and Q8_0.** A long prompt's product reads rows. With columns, a card's experts are turned for it
  and back for the next token, which cost an RTX card more than the zeros saved: an RTX 3070 with an RTX 2070 SUPER read 2,048 tokens of Nemotron
  in 782 ms against 734 ms (e17af6169), and RTX cards kept Q4_0 and Q8_0 by rows. Whole model on an RTX 3070 alone (PCIe 4.0 x8), Ryzen 5 3600XT,
  greedy, context 36,864, `--spec 0`, two runs each in the order old, new, new, old, the same tokens in all: against c76186abc, the columns and
  the fused residual sum of the next norm read 16,146 tokens at 4,326 and 4,336 tok/s against 4,487 and 4,582 (2 to 4 % slower) and wrote
  256 tokens after them at 75.8 and 75.7 tok/s against 64.5 and 64.3; after 4,021 tokens 103.9 and 104.2 tok/s against 89.9 and 88.7, and
  3,549 and 3,519 tok/s against 3,573 and 3,887. All token ids matched. The 4,021-token read lies within the old build's own two runs.
  NemoChonk's MXFP4 lies by columns on every card.
- **Each place has its form.** A card's place holds its expert by rows or by columns, and a product turns the places it uses if it needs the other
  form: a token to columns, a long prompt's rounded product to rows. A short prompt reads each as it lies. Turning all of a card's experts at
  once made every prompt over 64 tokens and the first token after it wait 26 to 43 ms a card (measured with Nemotron and NemoChonk).
  NemoChonk in a kept chat of 3,000 tokens, RTX 3070 with RTX 2070 SUPER, three runs each against 90e0f81ca (961c559d9): 134 new tokens and 32
  written take 830 ms in place of 904 with the second card as helper, 1,037 in place of 1,074 in a split at a context of 262,144; 2,000 new
  tokens are read in 1,564 ms against 1,576 and 2,883 against 2,899, the 3,000 cold in 2,159 against 2,162 and 3,602 against 3,600.
- **An expert that arrives in the other form** than its part's is turned behind its copy on a card with tensor cores, and from the link's buffer
  straight into the part on a card without. Each card was slower the other way: the GTX 1080 read 8,000 tokens in 12.3 s in place of 11.4 s,
  the RTX pair 2,000 new tokens of NemoChonk in 1.69 s in place of 1.56 s. Why they differ is not separated. An expert that comes out of RAM
  to a card whose products read the file's form is now turned behind its copy too, once, instead of turning its places before each product of a
  written token; the card's test checks that it arrives in the file's form and leaves in RAM's (`expert_card_test`).
- **Output:** same bits. Only decoding uses it.
- **GTX 10 note:** a card kernel that reads its launch arguments through a reference copies them to each thread's stack on sm_61. Six experts took
  328 us that way and 39 us with the item taken by value (87476253f).

### 2 CPU computes some of a prompt's experts
- **What:** in a prompt chunk many experts have only a few rows. The CPU computes those while the link brings the others.
- **When:** experts are in RAM and the link holds the card up: short turns above all. Expert types IQ4_XS, IQ4_NL, Q4_K, Q4_0, MXFP4, IQ3_S, IQ3_XXS,
  IQ2_S, IQ2_XS, IQ2_XXS or Q2_0 (`covers()` in `src/oldgpu/prompt_host.cpp`), and a CPU with AVX2.
- **Where:** `RoutedExperts::beside()`, `src/oldgpu/host_share.hpp`; Qwen4 `choose_host()` in its own runtime.
- **Measured,** time to read new tokens in a kept chat, before and after:

  | Model, card | New tokens | Before | After | Commits |
  |---|---|---|---|---|
  | Qwen4, RTX 3070 | 134 / 704 | 460 / 755 ms | 271 / 562 ms | 632bc045f, b79ed9a39 |
  | Qwen4, GTX 1080 (PCIe x8) | 134 / 404 | 902 / 1,339 ms | 549 / 837 ms | 26b0ec12d, 214b5977c |
  | Inkling, GTX 1080 (PCIe x8), cold | 99 / 399 | 1,528 / 2,798 ms | 1,175 / 2,277 ms | 9a91f20fa, 8dc8f5ae7 |
  | Flash-Next, RTX 3070 | 134 / 404 / 704 | 1,222 / 1,953 / 2,118 ms | 746 / 1,245 / 1,483 ms | 8fa78bdf2 |
  | Flash-Next, RTX 3070 with RTX 2070 SUPER, split | 134 / 404 / 704 | 654 / 1,175 / 1,316 ms | 540 / 981 / 1,192 ms | 8fa78bdf2 |

- **How much:** by the measured times of the links, the CPU and the card, so that the slowest of the three ends soonest (`HostShare`). Count the card:
  on a GTX 1080 the experts' products of Inkling took 5.8 s of a 16 s chunk and the uploads 1.8 s, and a share helps there because it takes
  products off the card. A fixed limit (twice the uploads' time) won 18 % for Nemotron on an RTX 3070 and lost 12 to 14 % on an RTX 2070
  SUPER ([NEMOTRON_CASCADE3.md](NEMOTRON_CASCADE3.md#the-cpus-share-in-long-chunks)).
- **Two traps:** timing every launch with events made a long read 1.0 % slower on a GTX 1080, so one layer in seven is timed. And what is sent
  ahead of a layer's routes cannot go to the CPU any more: do not credit the links with a head start.
- **Limit:** the links count with their speed at the start. Where they bring less, the share is not the best one: NemoChonk's first 601
  tokens after a start read 2.6 % slower than at 214b5977c (1,203 against 1,172 ms, RTX 3070 with an RTX 2070 SUPER, 8b0b0b82f), other prompts of
  300 to 8,000 tokens between 2.1 % faster and 0.7 % slower.
- **Experts the tier wants,** Qwen4: an expert that is off the card and hot enough for the tier was always left to the link, since it has to
  cross it anyway, and the layer waited for it. After a long read the places lent to its chunks (5) are empty, so on two cards, where little
  else is off the card, the link brought 280 to 713 experts in each turn while the CPU had 34 to 600. Now the CPU is offered those experts
  like the others, and what it computes goes into the tier after the chunk (`admit_later()`). Turns of 167 / 392 / 556 new tokens in a kept chat of
  14,000, RTX 3070 with RTX 2070 SUPER: 406 / 368 / 439 ms before, 318 / 339 / 411 after; RTX 3070 alone 376 / 452 / 528 and 366 / 446 / 523
  (old, new, new, old; medians of four; same texts; the 16 tokens written after a turn take as long as before). Flash-Next tried the like
  on a split without gain (see "Tried, no gain"): its CPU is no faster than its two links.
- **By hand:** `--prefill-cpu-share`.
- **Output:** same bits; the CPU does the card's integer arithmetic.
- **Beside a helper** (10): in Qwen4's runtime the CPU's part is chosen first, by what both links bring together, and the two cards divide the rest.
- **Gap, Qwen4 and Flash-Next:** a chunk with over 20,480 expert outputs (2,560 and 2,048 rows) is added up in several sums, its experts in ascending
  order (43). The CPU's experts would lie in all of the sums, and each sum would have to wait for its own.

### 3 CPU and link share a token's misses
For each layer of a written token, the CPU computes some missing experts and the link brings the others, so that both end together. It times itself.
Code: `src/oldgpu/miss_share.hpp`, used by `RoutedExperts` and by Qwen4's runtime. Same bits.
- **A way back:** the CPU is timed only when it computes. A layer whose misses all go to the card gives it one again after 8 windows or more
  (`again()`, the rule of `HostShare`), so that a busy spell cannot keep it out. In the host test it has its part back within 300 windows of a spell in
  which it was 8 times as slow; a CPU that stays so slow costs a layer under 0.6 %.
- **Measured** (1152eab10 against 383574e71): Qwen4, RTX 3070, replies of 1,000 tokens after a prompt of 45, the CPU kept busy for 4 s at the start of
  one: no speed gained. That reply 71.6 against 70.9 tok/s, the three after it 91.2, 91.9, 92.2 against 90.9, 91.3, 92.2; one start a side, a second pair
  was disturbed by other work. The layers' misses vary, and one with many had the CPU timed again without this rule too. The rule is there for the
  layer that never has many.
- **What the link has to do first,** `RoutedExperts`: the uploads that give a missed expert a place go on while the next layers compute. A layer that
  misses experts now counts them (`uploads_us()`), so its misses go to the CPU while the link is taken, and it takes in first what has landed since
  the layer before (1ded3ff2a). And no layer sends an expert over a link only so that it gets a place: before, on a link that brings one in less than
  400 us, the layer waited for that copy. Every missed expert is admitted by the uploads between the steps, whatever the link (570dc772f).
- **Measured** (b9090e319 against 570dc772f, loads before, after, after, before, written time only, all replies the same tokens in the four loads;
  texts that chose nothing for Nemotron and Inkling, replies of 128 to 1,024 tokens behind 8,000 to 13,000 read):

  | Model | Cards, context | Written tokens a load | Written time |
  |---|---|---|---|
  | NemoChonk UD-Q4_K_XL | RTX 3070 with RTX 2070 SUPER, 262,144 | 5,888 in three runs | -1.6 % (-1.6, -0.5, -2.7) |
  | NemoChonk UD-Q4_K_XL | RTX 2070 SUPER, 61,440 | 896 | -0.7 % |
  | Nemotron Cascade 3 | RTX 3070 with RTX 2070 SUPER, 131,072 | 1,280 | -4.6 % |
  | Nemotron Cascade 3 | RTX 2070 SUPER, 65,536 | 1,280 | -2.3 % |
  | Nemotron Cascade 3 | GTX 1080, PCIe 3.0 x8, 32,768 | 576 | -2.2 % |
  | Inkling 2 Mini IQ4_NL | RTX 3070 with RTX 2070 SUPER, 131,072 | 1,280 | -1.2 % |
  | Inkling 2 Mini IQ4_NL | RTX 2070 SUPER, 65,536 | 1,280 | -1.4 % |
  | Inkling 2 Mini IQ4_NL | GTX 1080, PCIe 3.0 x8, 32,768 | 576 | -1.8 % |

  Every reply of Nemotron and Inkling gains, and the share of experts found on a card rises by 0.1 to 1.7 points. The first commit alone gave NemoChonk
  0.4 and 1.1 % in the two runs that had it. Reading takes the same time.
- **Tried:** one slow sample counts as twice the usual at most, in place of four times (6dc77c437, two starts a side). The missed experts then leave a
  busy CPU later: the reply with the busy spell was written 3.3 % slower, those after it as before.

### 4 Read ahead over the link
- **What:** while a layer's attention or recurrence runs, the link already brings the experts it will most likely use.
- **Where:** `RoutedExperts::read_ahead()`; for dense MLPs in RAM `HostMlps::on_card()`, which brings the next MLP too.
- **Measured:** room for all the uploads of a long chunk gave Flash-Next 5.7 % at 8,192 tokens, RTX 3070 with RTX 2070 SUPER (cfbd72eb7). Same bits.
- **The upload ring must not fill up before the experts' turn.** A ring of 8 parts (128 experts) was full after a sixth of Hy4.1-flash's layer, the link then stood
  still, and the experts' products waited for the rest. `RoutedExperts::Setup::long_ring` gives a card that computes its layers alone more parts, in lent places.
  Copy `ring_parts()` in `src/models/hy4flash/oldgpu/model.cpp`: what the measured link brings while a layer computes beside its experts. Hy4.1-flash on the same pair,
  8 parts (083e5048a, one run) against 24 (two runs, with c9318c2ea): 2,048 tokens read at 440 and 520 tok/s, 8,192 at 635 and 766, 32,768 at 757 and 919; a token written
  after them 51.9 and 51.2 ms, 49.9 and 48.9, 52.4 and 51.2. Same texts. Where a layer lacks fewer experts than the ring holds (Inkling, Nemotron) it changes nothing.

### 5 Lend expert places to long chunks
- **What:** the buffers of a chunk over 512 rows lie in places that hold experts while the model writes.
- **Where:** `own_rows` and `lent_bytes` of the tier's setup, `ready()` and `lent()` in `src/oldgpu/experts.*`. Copy
  `src/models/nemotronh/oldgpu/stage.cpp`.
- **Measured:** NemoChonk writes 6 to 7 % faster (c9582208d against 62ae3983a). Nemotron on two RTX 3070 4 % faster after 2,048 and 8,000 tokens
  (e65fc3b5d). Same bits.
  Inkling 2 Mini on a GTX 1080 (PCIe 3.0 x8, 180 W), context 4,096: 1,140 experts in VRAM in place of 956, 600 tokens after a prompt of 1,999
  written 8.0 % faster, 256 after one of 159 6.8 % faster, and the 1,999 tokens read 1.3 % slower (ba2175732 against 214b5977c). Same bits.
  On an RTX 3070 alone (PCIe 4.0 x8), same commits and context: 600 tokens after 1,999 written 10.7 % faster, 256 after 159 8.3 % faster, the
  1,999 tokens read as before.
- **Longer pieces (Qwen4, Flash-Next):** the dense stages take a chunk in pieces, whose buffers and scratch were the stages' own for 512 rows.
  In a chunk with lent places those lie there too, for pieces of 2,048 rows (`shape::kLongPieceRows`; halved where the tier is too small for
  the chunk), so the kernels' launches fill the card better and no place is taken for good. Same bits.
  Measured, 35B-A3B UD-IQ4_XS, a read of 8,192 tokens: RTX 2070 1,798 to 1,877 tok/s (16,384 tokens: 1,722 to 1,810; 2,048: no gain),
  GTX 1080 988 to 1,043; of 8,492 tokens without a start profile, one run each: RTX 3070 3,178 to 3,314, the pair of an RTX 3070 and an
  RTX 2070 SUPER 3,495 to 3,624. The expert places are as before on each. The longer loan costs after the read: the first 32 tokens after 8,192 take 551 ms
  in place of 544 on the RTX 2070, and the GTX 1080 writes the same text at 41.5 tok/s in place of 41.6. It also costs one case: a cold read
  of 2,048 tokens on an RTX 2070 SUPER alone, 1,697 against 1,727 tok/s (4,096 tokens: level), more of the chunk's experts going to the CPU.
  Keeping the pieces of 512 for chunks of up to 2,048 rows mends that case and loses more elsewhere (see "Tried, no gain").
- **Cost:** a chunk over 512 rows empties the lent places, and their experts come back over the link while it is read. Where the card is
  the limit of a read this is hidden; Inkling's read above pays 0.1 s for it.
- **By the chunk's rows (Inkling):** `ready(rows, bytes)` takes the bytes this chunk's buffers need, and only so many places are emptied,
  the least used last. The buffers end where the longest chunk's end, so a longer chunk grows downwards into more places. Without it
  chunks of 8,192 rows cost every shorter chunk the places of 8,192: on a rented RTX A4000 a read of 2,047 tokens went from 1,158 to
  1,203 ms and the 128 tokens after it came 40 ms later; with it 1,154 to 1,165 ms and the tokens as before (see 6).
  NemoChonk does the same. Where two of a long chunk's buffers also hold something else, as its recurrence's second piece, a shorter chunk
  needs room for that apart. Split over an RTX 3070 and an RTX 2070 SUPER, fp16, context 262,144, a chat of 41,000 tokens: 1,000 new
  tokens read in 2.26 and 2.21 s in place of 2.36, the 64 tokens after them written in 1.18 and 1.19 s in place of 1.25 (42dd11b88 against
  6e8b81369, whose first run is left out: it paid for the cold file cache). Turns of 300, 616 and 4,000 tokens and cold prompts: no gain
  beyond the spread. Same bits.
  Nemotron does it too (c0f70b261 against 69afe601b). RTX 2070 SUPER alone, fp16, context 65,536, a chat of 17,000 tokens: 1,000 new tokens
  and 64 written took 2.35 and 2.31 s in place of 2.39 and 2.39. Turns of 300, 616 and 4,000 tokens and cold prompts of 8,000 and 16,000:
  no difference beyond the spread. Same bits.
- **The ring as a parameter:** the lent memory is the owner's buffers, then the ring's parts beside the side's own, then the side's
  buffers (`ExpertSide::loan()`). `ready()` takes the number of those parts a chunk wants; with fewer its loan begins later, the owner's
  rows lying up against the parts it has. The default is all of them: see "Tried, no gain".
- **Places filled beside the launches (Qwen4, Flash-Next):** a long chunk's uploaded expert that is hot enough is copied into a place of
  the tier, and in the launches' own queue the card ran no kernel meanwhile: 2,091 copies, 3.44 GiB and 0.0022 ms a token in a read of
  8,192 tokens on an RTX 3070 (a trace of 28 December, of an earlier program; neither its commit nor its file is recorded, and it was not repeated). The copies now go through a side queue, behind the launches that may still read the
  expert that leaves the place. The runtime's queue waits for them at the chunk's end, as nothing reads a new place before.
  Same bits and the same places. Where: `kPlaceQueue` in Qwen4's runtime. Speed: measured only together with two other changes, see 47.
- **Check the profile first:** without the recorded start profile the same change gave Inkling 1.8 % (the extra places took experts that are
  rarely used). A program copied out of its tree finds no profile: pass `--expert-profile`.

### 6 Longer chunks where the link is the limit
- **What:** one upload of an expert serves all rows of a chunk. Twice the rows is about half the uploads a token.
- **When:** the uploads of a chunk take longer than its kernels. On a GTX 10 the card is often the limit, and then it brings little. Needs 5 first, or
  the buffers push experts out.
- **How long:** the break-even length is the upload's seconds divided by the kernels' seconds a row. A chunk of so many rows hides its uploads,
  and a longer one saves nothing more. `core::chunk_plan()` compares the sizes by the times the start takes of the cards and their links: on two
  cards a longer chunk also leaves one of them waiting longer at each end. Qwen4 and Flash-Next use it. Tegel's own.
- **All of a prompt in one chunk** ("the experts cross once") therefore pays for a quick card in a slow slot, and not where the kernels take
  longer than the upload. Seconds for 12,500 new tokens, chunks of up to 8,192 rows / one chunk, **calculated, not measured**, with every
  expert in RAM and 62,000 tokens of K/V. From measured kernel times of the RTX 3070, other cards scaled by cores and clock:

  | Card and slot | Flash-Next | NemoChonk | Qwen4 IQ4_XS |
  |---|---|---|---|
  | RTX 3090, PCIe 4.0 x16 | 4.3 / 4.3 | 3.1 / 3.1 | 1.6 / 1.6 |
  | RTX 3090, PCIe 3.0 x4 | 15.6 / 7.9 | 18.2 / 9.2 | 1.6 / 1.6 |
  | RTX 3060 12 GB, PCIe 3.0 x16 | 11.9 / 11.9 | 8.7 / 8.7 | 4.6 / 4.6 |
  | RTX 3060 12 GB, PCIe 3.0 x4 | 22.8 / 11.9 | 25.5 / 12.8 | 5.8 / 4.6 |

  Measured once, on an RTX 3070 whose uploads a test build held to a quarter: Flash-Next, 12,000 new tokens, 25.1 s in chunks of up to 8,192 rows
  and 13.5 s in the one chunk `chunk_plan()` chose, with the same bits.
  A GTX 1080 (PCIe 3.0 x8) with Qwen4 IQ4_XS, 3,207 of 10,240 experts on the card: by the start's times 2,560 rows hide the uploads, so its chunks
  stay at 8,192 rows at any length.

- **Where:** `kChunk` and `kLongChunk` in each `model.hpp`. NemoChonk, Qwen4 and Flash-Next read up to 8,192 rows (on two cards from 2,048 on), 27B and Muse 512, or
  2,048 with MLPs in RAM. Inkling reads up to 8,192 too (4,096 beside a helper card, whose rows cross in page-locked RAM of the chunk's size), and so does Nemotron on one card (4,096 on two).
- **Measured, Inkling 2 Mini IQ4_NL,** 8,191 tokens cold, context 36,864, 4,096 rows (63edd581e) against 8,192 with places lent by rows (5), A B B A, same
  logits: RTX 2070 SUPER alone 6,689 / 6,590 ms against 5,217 / 5,224 ms (+27 %). A trace had put its link at the limit there (32 GB uploaded for
  that read) and the break-even length at about 7,000 rows; on an RTX 3070 (PCIe 4.0 x8) at about 4,700.
- **Measured, Nemotron Cascade 3 on a GTX 1080** (PCIe 3.0 x8), read cold, context 36,864, `--prefill 4096` against 8192 (0.17.0), A B B A: 16,000
  tokens in 21,018 and 20,810 ms against 20,293 and 19,957. One run each, `--prefill 4096` against the new default (da1864799 with trial changes): 26,000 tokens 41,361 and 40,562 ms,
  and 16,000 with a context of 131,072 23,099 and 22,453 ms. Same tokens, and the same logits after 12,000. The card is the limit there, not the link, so the gain is small. A
  2,048-token prompt after a longer one is read as fast as before (2,068 and 2,051 against 2,090 and 2,085 ms, 703389691 and da1864799).
- **Output:** same bits by rule: the arithmetic follows the feed's length, never the chunk. Test it with two chunk sizes. A kernel that
  computes neighbouring rows together names their number in `Conversation::block_rows()`, and chunks are multiples of it.
- **Not done:** the sizes are constants, but for Qwen4's and Flash-Next's. No flag sets them (`--prefill` has no effect here), and `tegel tune` does not try others.

### 7 Expert swaps and a start profile
- **What:** `core::ExpertHeat` counts uses, and hot experts replace cold ones. A profile in `data/profiles` says which start on the card.
- **Where:** the shared tier; `src/oldgpu/expert_ranking.hpp` reads the profile. NemoChonk and Inkling have copies of that code.
- **Try one start before you record a profile.** How much of other chats' expert uses a fixed set covers overstates what a profile gives,
  because the tier moves its experts while it reads the first prompt. Nemotron starts with experts by number. A profile from 40 chats
  (20,194 written tokens) covered 39 % of other chats' uses with its first 752 experts, against 25 % by number and 45 % at best, and
  brought nothing: GTX 1080 alone (PCIe 3.0 x8), 861 of 2,944 experts on the card, each length on a fresh start, two runs a side.
  Experts found on the card while 128 tokens are written, without and with it: 64.5 and 64.4 % after a first prompt of 200 tokens, 62.4
  and 61.8 after 2,048, 59.8 and 59.8 after 16,384. The times were level, but for the read of the 200 tokens, 749 ms in place of 769.
  So Nemotron has no profile.
- **A prompt's use counts less (Inkling):** an expert off the card takes a place only with 1.5 times the use of the coldest one there,
  and after a read every resident has the prompt's rows behind it, so a reply's own experts hardly got on the card. `Setup::prompt_use`
  is what a prompt row's use counts beside a written token's; Inkling sets 0.3. Same bits, as with everything here: the places decide where
  an expert is computed, never what. On an RTX 2070 (8 GB, 175 W) four turns of 762 to 2,400 new tokens with 64 written each took 1.4 %
  less time, six short questions with 128 written each 2.6 %, their reads level (7af93ccf6 against c4d8f65c9).
- **A short memory (Inkling, PolyStrata's idea: MIT, 1d358f5cc, there 32 tokens):** a use counts half after 24 tokens in place of 300, and up
  to 24 experts are on their way to a card at once in place of 4. A reply's own experts are on the card after some tens of tokens. This had
  been tried before and made the next read longer (see [Tried](#tried-no-gain)). The cause was not the memory. Inkling passes 12 of its 24 layers three times a
  token, a read streams an expert that is off the card once a pass, and the reply had moved places from those layers to the others. Now
  `Setup::passes` tells the tier how often a token passes a layer, and an expert takes no place of a layer with another number.
  How many places the looped layers have is thus fixed at the start: at most four of five (`core::at_most`), where the profile's order alone gives
  them nine of ten on 8 GB.
  Chosen by a replay of recorded routing (calculated; three conversations, one of them recorded after the rule was found; 1,144
  places). Experts missed of a token's 384, and experts streamed for 1,000 rows of the short reads:

  | Rule | New text | Six turns | Short questions |
  |---|---|---|---|
  | 300 tokens, 4 at a time | 63 / 3,472 | 79 / 2,403 | 75 / 3,479 |
  | 32 tokens, 24 at a time, places free between layers | 41 / 3,826 | 56 / 2,635 | 59 / 3,285 |
  | **24 tokens, looped layers at most 4 of 5** | 47 / 3,555 | 57 / 2,405 | 59 / 3,233 |
  | 24 tokens, the profile's share | 55 / 3,426 | 62 / 2,290 | 64 / 3,252 |
  | 12 tokens, 4 of 5 | 46 / 3,669 | 55 / 2,432 | 58 / 3,368 |
  | 8 tokens, 4 of 5 | 101 / 4,279 | 55 / 2,436 | 58 / 3,437 |
  | 64 tokens, 4 of 5 | 52 / 3,366 | 63 / 2,377 | 65 / 3,190 |
  | the best there can be, the future known | 15 / 2,979 | not run | not run |

  From 12 to 32 tokens the three texts miss about three experts more or fewer; at 8 one of them breaks down, so 24 keeps clear of
  that edge. Timed on an RTX 3070 (220 W, PCIe 4.0 x8, IQ4_NL, context 36,864, no drafts, 192 written a turn, da1864799 against
  2dbd3e2aa, order old new new old, the same texts): after 6,386 tokens 37.2 to 40.8 tok/s, after 25,321 32.8 to 37.4, and in three turns
  behind them 35.3 to 37.7, 32.8 to 36.3 and 34.3 to 36.1. Cold reads level, the first token of turns of 937 and 844 new tokens 37 and
  61 ms later.
  With the smaller reserve and the checkpoints of [49](#49-checkpoints-that-leave-from-where-the-state-lies) as well (fc5006e86 against 0.16.0,
  the same card and power, one quiet run a side, 257 or 258 tokens written, the same texts): after 5,070 tokens 35.7 to 43.1 tok/s, after
  20,239 32.7 to 40.6, after 32,915 30.7 to 38.7; 71 to 75 % of a token's experts were found on the card before, 84 to 86 % now.
  Other models by the same replay: NemoChonk gains nothing over its 80 tokens; Qwen4 and Flash-Next have used 25 since their first
  releases (their own tier).
- **A short memory (Nemotron, 32 tokens, a prompt's row 0.3):** a token takes a GTX 1080 20 % less time, which is 24 to 26 % more tok/s,
  with the smaller reserve and 49 included ([times](NEMOTRON_CASCADE3.md#experts-that-follow-the-reply)). It passes every layer once, so `passes` stays empty. Chosen by the same replay on its own
  routing (calculated; two cold reads of 2,001 and 16,203 tokens, two turns, 602 tokens written after them, 874 places; the engine's own count was
  within one point of hits of it; a missed expert is taken to cost the CPU 130 us, as the two runs' times give it):

  | A use counts half after | Experts missed of a token's 138 | Uploads a token |
  |---|---|---|
  | 300 tokens, 4 at a time, a prompt's row 1.0 (before) | 70.8 | 0.8 |
  | 300, 24 at a time, 0.3 | 57.4 | 2.3 |
  | 80 | 43.7 | 5.6 |
  | 48 | 40.9 | 8.2 |
  | **32** | 39.3 | 10.8 |
  | 24 | 39.0 | 13.9 |
  | 16 | 38.6 | 18.5 |
  | the best there can be, the future known | 16.5 | 12.0 |

  32 and not 24, because an upload of 5.6 MB takes 0.86 ms of a PCIe 3.0 x8 link (calculated) and the last 3 save nothing. Experts streamed for
  1,000 rows of a long read: 543 or 544 with every rule.
- **A straight copy from page-locked RAM (every model, also PolyStrata's way):** an expert that takes a place beside written tokens is read by the
  bus where it lies. It used to pass through a page-locked buffer first, so each one read RAM twice and wrote it once, beside the CPU's
  own experts. One that lies in the file, or in RAM that is not locked, still goes through a buffer: `core::ExpertUploads`.

### 8 Divide a hosted MLP between CPU and link
- **What:** a dense model that does not fit keeps MLPs in RAM. The CPU computes a part of the rows, the card the rest.
- **When:** CPU and link are of similar speed for that number of rows. `HostMlps` measures it.
- **How it decides:** a single row by a trial of the three ways (CPU, link, both). A window by `MlpPace` (`src/oldgpu/mlp_pace.hpp`), without
  trials: with c the CPU's time for an MLP at that many rows and l the link's, both together need max(c l / (c + l), c / 3), since the walk is
  serial and the link has two places ahead of it. Both work when that is under 0.97 l, else the link alone. c is timed whenever the CPU computes
  an MLP; a row count not timed yet takes a line through the timed ones.
- **Measured** (`src/oldgpu/host_mlp.*`): Muse, plain: GTX 1080 (PCIe x8) 2.80 to 3.60 tok/s, RTX 3070 alone 4.87 to 5.85. 27B on an RTX 3070 with drafts 4.26 to 7.40
  (fc8622e5b against 4fa51568e). Same bits.
- **Measured, windows without trials** (dbd615ce0 against 214b5977c, 128 tokens, two runs each, same text): Muse with drafts after 1,999 tokens, RTX 3070 alone
  7.01 to 7.98 tok/s, GTX 1080 (PCIe x8, 180 W) 4.24 to 4.73. 27B with drafts after 640 tokens, RTX 3070 alone, 6.78 to 7.90: it shared its windows before,
  by trials. Plain writing is equal for both. An MLP of 171 MB in IQ3_S, CPU and link together against the link alone: 0.48 of its time at 2 rows and
  0.64 at 4 on the RTX 3070 (PCIe 4.0 x8, Ryzen 5 3600XT), 0.44 and 0.53 on the GTX 1080 (Ryzen 5 2600), no gain from 8 or 9 rows.
- **Limit:** more places ahead of the walk would let the link bring more while the CPU computes a long window's MLP. The same VRAM holds an MLP for
  good instead, which saves its whole crossing in every window and token (calculated, not tried).

## Two cards

### 9 A second card as helper
- **What:** `--gpu-mode peer`: the main card runs every layer, the second one holds and computes experts.
- **When:** the main card lacks many experts. Each result comes back through RAM, so wide rows and long chunks can lose.
- **Where:** the `helper` of the tier's setup, `src/oldgpu/expert_side.*`; see `src/models/mistral5/oldgpu/model.cpp`.
- **Measured,** RTX 3070 with RTX 2070 SUPER, NemoChonk, helper against split: 821 against 384 tok/s at 2,047 tokens, 2,278 against 1,298 at 15,999
  (4fa51568e). But at a context of 196,608 a cold read is 27 % slower. Inkling on two RTX 3070 writes at 50 instead of 31 tok/s and reads 8,192 tokens
  about 7 % slower. Same bits.
- **Gap, Nemotron:** no reading gain is expected, since its split already holds 70 % of the experts (calculated).

### 10 Split with overlapping chunks
- **What:** the second card runs the later layers. While it reads one chunk, the first card reads the next.
- **When:** the prompt has more than one chunk. With a single chunk the cards take turns. There the idle card can compute experts for the other:
  `src/models/qwen4exp/oldgpu_help_rule.hpp`, Flash-Next 130 new tokens 1,510 to 882 ms, RTX 3070 with RTX 2070 SUPER (88bc0a08e); the first 9 to 32
  tokens then come 1 to 4 % slower.
- **Where:** `src/oldgpu/second_stage.hpp` (Nemotron), `behind.*` (27B). NemoChonk has a copy of the first. Same bits.
- **Checkpoints on the way:** a long prompt leaves checkpoints at chunk ends, and the second card is a chunk behind. Waiting for it there
  (`settle()`) stops the first card, and afterwards the second waits a chunk for new work. Instead each card copies its running state at
  that chunk's end, and the checkpoint is taken from the copies while the next chunk runs: `Conversation::sets_aside()` and
  `aside_copies()` in `src/model/conversation_session.*`. With one copy only one of two chunk ends in a row gets a checkpoint, with two
  each does. Qwen4 keeps one copy, NemoChonk two (15 MiB a card, in the room the fit counts). NemoChonk, RTX 3070 with RTX 2070 SUPER,
  context 262,144, a cold prompt of 60,000 tokens: read in 36.0 s, with the wait 42.8 s; 12,000 tokens: 10.0 against 11.5 s; turns in a
  kept chat equal within 0.3 % (e5f195c68 against 7cbfffeb7). Same bits, and a chat that goes back to any of the checkpoints reads on with
  the bits of a fresh read. Nemotron, Inkling, the 27B and Muse still wait.
- **Inkling** runs its core layers three times, so a chunk crosses between the cards five times, through page-locked RAM (`wait()` of
  `second_stage.hpp`), and a long prompt is halved so that both cards work at once. Same bits for every cut. RTX 3070 with RTX 2070 SUPER, 8,191
  tokens: one card 4,122 ms, split 12 + 12 layers 4,686 ms, split 15 + 9 layers 4,017 ms; a token written in 24.2, 18.2 and 18.2 ms. With
  1,999 tokens one card reads faster than any split: 1,228 against 1,588 ms at best (81aa438ce). One pair of cards only: equal cards, faster
  links or more VRAM should gain more (expected, not measured; [INKLING2.md](INKLING2.md#when-to-use-split)). Its cut is
  still the one by free VRAM: 11 is the gap, and `core::layer_cut()` must first count a layer as often as a chunk passes it.

### 11 Cut the layers by measured speed
- **What:** the cut that lets both cards end together, not the one that fills their memory. **Where:** `core::layer_cut()`, with the
  cards' rates from `src/oldgpu/card_rates.*` (products for a prompt chunk, link from RAM; the experts' tier shares uploads by the same link rate).
- **Two things a model says about itself:** whether its uploads run beside its kernels (Qwen4: a card's time is the larger of the two) or its
  kernels wait for them (the shared experts' tier: the times add, `CutCard::ahead = false`), and how many bytes of the experts' places a
  long chunk borrows (`CutCard::lent`), since those experts are uploaded too. A layer a token passes more than once says so (`CutLayer::passes`).
- **Rates:** an idle card's clock rises after about 0.2 s of work (RTX 3070 +10 %, RTX 2070 SUPER +19 %), so time after a warm-up
  (`kClockWait`), and let cuts within 2 % of the best give way to one of them (`kCutNear`), or the cut moves from start to start.
- **Measured,** two unequal cards: NemoChonk with `--gpu-share 18,10` in place of its own cut, RTX 3070 with RTX 2070 SUPER: 14 % faster at 2,047 tokens, 17 % at 15,999,
  writing 3 % slower (4fa51568e). A cut costs no code to try: `--gpu-share`. Inkling, same pair, 8,191 tokens: the chosen cut (15) reads in
  4,066 and 4,058 ms, the best by hand (15) in 4,059, the cut by free VRAM (12) in 4,686 (c66ca724f; the last 81aa438ce).
- **Hy4.1-flash** (42 layers, RTX 3070 with RTX 2070 SUPER): what a layer costs is added up from its weights' types and its kind of attention, each timed at the start
  (`quickest_cut()` in `src/models/hy4flash/oldgpu/model.cpp`); four starts all cut at 24. The same program (083e5048a, one run each) cut by hand at 25 in place of 21, the
  cut by free memory: 2,048 tokens read at 468 against 440 tok/s, 8,192 at 724 against 635, 32,768 at 833 against 757; a token written after them took 1 to 4 % longer.
- **NemoChonk's split stays cut by memory.** The rule was built and found the cut that reads fastest (27 of 44 blocks on the RTX 3070, in 5
  of 5 starts), but there every turn writes slower: each card ranks the experts of its own layers, and a card with more layers holds a
  smaller part of them (742 places for 9,216 experts against 977 for 7,168), so more tokens miss. Against the cut by memory (22 blocks),
  context 262,144, both without the wait at checkpoints: a cold 60,000 tokens read in 29.2 against 36.0 s, but a turn of 285 new tokens and 300 written took 3.5 to 6.6 % longer
  (hits 66.8 against 70.7 %), and still 0.8 to 2.4 % longer at 24 blocks (83de5c715 against 7cbfffeb7). Who mostly reads long prompts sets
  the cut by hand: `--gpu-share 18,10`.
- **Room for what grows:** `CutLayer::grows` is the K/V of the whole context, `CutCard::keeps` a card's buffers and reserve. Cuts that leave both
  cards that room go first. Without it Flash-Next at `--max-context 262144` was cut at 32 of 48 layers, the RTX 3070's K/V took slightly more
  than its experts' places, was set aside whole at the start, and the card held no expert. Tegel's own.
- **Gaps:** NemoChonk's helper has no cut. The 27B is left: on two 8 GB cards memory leaves one or two cuts to choose from.
  Muse is left: under 4 % (calculated).

### 12 Output matrix on both cards
- **What:** each card multiplies a part of the output matrix. **When:** two cards and a large vocabulary.
- **Where:** `src/oldgpu/head_part.*` (NemoChonk and Nemotron), with `oldgpu_head_part_test`; Qwen4's runtime has its own.
- **Measured:** Qwen4 12.9 to 12.3 ms a greedy token, RTX 3070 with RTX 2070 SUPER. Same tokens. Nemotron on the same two cards, with the short
  list of technique 17 in the same change: 600 tokens written after 2,048 at 167.3 to 175.5 tok/s, 128 after 8,000 at 97.8 to 100.6; prompts
  read the same (b8df38217, two runs each, the same tokens). The second copy of the matrix takes the room of about 30 experts on the first card.
- **Gap:** Muse's matrix has 681 MiB.

## The card's own work

### 13 Integer products for prompts
- **What:** above 64 new tokens activations are rounded to 8 bits (16 against Q8_0 weights). RTX cards multiply on tensor cores, GTX 10 and GTX 16
  with byte dot products (dp4a). Up to 64 tokens and all written ones stay exact FP32. Qwen4's runtime rounded to 16 bits for every dense product,
  which is two passes; the 35B-A3B now takes 8 bits for all of them, the hyper-connections and the n-gram embedding included. Flash-Next keeps
  16 bits, and takes 8 with `--prompt-products fast` ([measured](../precision/qwen38-flash-next.md#old-gpu-prompts)). One product of
  8192 x 2048 Q5_K values with 512 rows, RTX 2070 SUPER: 1,140 us with 16 bits, 740 us with 8; a read of the hyper-connections 848 and 717 us.
  RTX 20 turns a block's integer sum into a float by a subtraction in place of a conversion, whose units are few there. Same bits. 4096 x 4096 values
  with 512 rows in 8 bits, RTX 2070 SUPER: Q3_K 0.744 to 0.584 ms, IQ4_XS 0.506 to 0.433, IQ3_S 0.588 to 0.538, Q4_K 0.542 to 0.517. RTX 30
  gains nothing by it and keeps the conversion.
  A tile is told by a constant whether its codes have 16 bits: from the second pointer alone the compiler kept code for both. Same bits. The same
  products with 16 bits, before both changes and after: RTX 2070 SUPER, 22 types, 7 to 19 % less time (Q3_K 1.171 to 1.006 ms, IQ4_XS 0.866 to 0.704);
  RTX 3070 11 to 16 % for the six types with a scale per 16 weights (Q3_K 0.633 to 0.534), level for the others.
  On GTX 10 a tile of Q8_0 with 16-bit codes held 32 of its 64 rows of activations at a time, as a block there has 48 KiB of shared memory,
  and went over the weights twice. It holds 128 values of each row at a time now, so the weights serve all 64 rows, and the words of a row of
  codes lie with neighbours changed: dp4a reads two registers at once only if their numbers differ modulo 4. Same bits. 512 rows, GTX 1080,
  before and after, two runs each: 10,304 x 2,688 3.510 and 3.503 to 3.133 and 3.116 ms, 3,712 x 2,688 1.232 and 1.242 to 1.013 and 1.002.
  The same order of words in the tiles of the other types and of 8-bit codes made no clear difference (between 4 % less time and 4 % more).
  A GTX 16 card's tile is alone on its SM (a tile's shared memory is over half of an sm_75 SM's) and is compiled for that: a thread then has
  the registers for its 64 sums, where the bound for two tiles left it 128 and put 36 to 48 values on the stack. Same bits. Measured on an RTX
  2070 SUPER made to take the GTX 16 kernels, not on a GTX 16 card: 4096 x 4096 values with 512 rows in 8 bits, two rounds, Q4_K 1.255-1.284 to
  0.953-0.975 ms, Q5_K 1.263-1.291 to 0.980-0.981, IQ4_XS 0.980-0.998 to 0.867-0.896, Q8_0 1.006-1.025 to 0.900-0.918; with 16 bits 1 to 7 % less.
- **Where:** `src/prefill/mmq`, through `Dense` and `RowExperts`. [Tensor types](TENSOR_TYPES.md) lists what is covered.
- **Output:** changes it. It needs a KL comparison for each model. The model's `reading()` decides by the length of the feed alone, so that chunks,
  cards and placement do not change the bits.

### 14 Prompt attention on tensor cores
FP16 attention for long feeds on RTX cards. With a GTX card in the run every card uses FP32, for equal bits. Changes the output, as 13 does.
Code: `src/oldgpu/attend_cores.*` (27B), `src/oldgpu/gqa_cores.*` (Gemma 4, see 44), `src/oldgpu/mla_cores.cu` (Hy4-flash); the other models have kernels of their own.

Hy4-flash and Hy4.1-flash, which have no column in the table, attend over one latent row a position (`src/oldgpu/mla.*`), choose
the rows of a sparse layer by an index of pooled keys (`src/oldgpu/pooled_index.*`) and take a product a head over 3-D tensors
(`src/oldgpu/laned_product.*` for BF16 matrices, `src/oldgpu/heads_product.*` for the others). The formulas are Basalt's (`include/basalt/models/hy4flash/kernels.hpp`: `mla_prepare`, `mla_attend`,
`q8_0_heads_gemv`; `src/models/hy4flash/kernels/indexer.cu`: `idx_pool`, `idx_scores`, `idx_select`), which follow llama.cpp's
`hy_v4_flash` graph; the kernels are written new, in FP32 with one order for every sum. A long prompt's rows go through
`mla::attend_cores`: scores and weighted sums as FP16 products with FP32 sums, the query in two FP16 halves, a weight rounded
once. Checked by `oldgpu_mla_parity` against a double-precision reference; no figure with the model yet ([HY4.md](HY4.md)).

Qwen4's index of block keys is appended for a whole chunk at once: one block of threads pools each block of cells that
ends in the chunk, with the sums in the order of the appends one by one, so the bits are the same. An 8,192-token read
on an RTX 3070 spends 0.055 ms a token in attention where it spent 0.065. The idea is Basalt's (its prompt path appends a
chunk in three launches, `native_qsa_indexer_append_batch`); the kernels are written new. Code: `backend_ext_qsa_index.cu`.

The blocks a chunk's rows attend to are chosen in two passes. Every row scores every finished block, and the exact
scores (FP32 products of 128 values and four heads) were the larger part of the choice. Now the scores come from the
FP16 tensor cores first, with query and pooled key each rounded once; the blocks are chosen from them; then a row
scores exactly only the blocks whose cheap score lies within twice the rounding's bound of the lowest one taken, and
the choice runs again. The ids are those of the exact scores: a block further than the bound below the cut cannot be
among them and one further above must be. The bound follows from the query's lengths and from the longest pooled key
there can be, which the runtime takes at load from the indexer's key norm weights (`QsaSelectPlan::key_norm`); a query
with a value that is no number or beyond FP16's range has all its blocks scored exactly. On the pooled keys of a
60,000-token chat a row scores 1.4 to 2.1 % of its blocks again, and the largest error was 0.05 of the bound. The
kernels alone, 2,048 rows a call from 59,392 cells: 13.3 to 6.6 ms on an RTX 3070, 15.4 to 7.4 ms on an RTX 2070
SUPER; from 256 cells on the two passes were never later than the exact scores by more than 12 us a call, so every
chunk takes them. Whole reads on an RTX 2070 (UD-IQ4_XS, 16-bit K/V, no drafts, base, new, new, base, the same logits
in both): 8,192 tokens 2,286 to 2,329 tok/s (+1.9 %), 16,384 tokens 2,320 to 2,377 (+2.4 %), 32,000 tokens 2,057 to
2,132 (+3.7 %). The idea of a cheap first pass with an exact one at the cut is Basalt's (`qsa_two_pass.hpp`,
`qsa_select_two_pass.cuh`, Basalt-Ampere 4aaccf2ab, MIT); the bound and the kernels are written new. The cheap scores' kernel
(`qsa_select_cores_kernel`) takes the idea of Basalt-Ampere's `block_scores_bf16_kernel`, itself adapted from ninfer's
`indexer_score_tile` (Apache-2.0), and is written new too; both are in `THIRD_PARTY_LICENSES`. GTX cards keep the exact scores.

The long-chunk attention has two forms (`--prompt-attention`). `accurate` keeps queries and softmax weights as the sum of
two FP16 halves, which matches the FP32 attention to 2e-5 at four products a key. `fast` rounds them once, as Basalt's
does (`QsaAttnPlan::one_rounding`). Since Tegel 0.16.0 `fast` is the default of Qwen4-35B-A3B where every card of the
run has the tensor cores (`shape::attention_once`), 4.1 to 4.7 % faster at reading on an RTX 3070; its price is at long
contexts: against the exact arithmetic it passed at
16,000 and 32,000 tokens (KLD at most +0.0005 and +0.0006, 995 rows spread over each of nine texts) and failed at
60,000 (+0.0016, at most +0.0030 against a limit of +0.002; best token at least -0.38 points against -0.3; eight texts,
the two that are many chats in a row carry most of it). One rounding only for rows before position 32,768 was tried
on the same eight texts and failed too: KLD at most +0.0019, best token at least -0.51 points. What was measured before that, none of it beyond 32,000 tokens
against the exact arithmetic: with
one rounding the output is within 5e-3 of its rms (2.5e-3 for queries a half holds exactly, where only the weights are
rounded), and attention takes 0.044 ms a token of an 8,192-token read on an RTX 3070 where it took 0.055. Checked
against a fixed exact arm (the released build fed in parts of 64 tokens) on 136 conversations, 17,408 rows: KLD
difference -0.00026, one-sided 95 % bound +0.00077 (limit +0.002), top-1 +0.07 points. At depth, the last 200 rows of
nine texts against the same code with FP32 attention, one rounding minus two halves: -0.0054 +- 0.0036 at 16,000
tokens, -0.0023 +- 0.0012 at 32,000, -0.0019 +- 0.0027 at 60,000; two codes hidden at 25 % and 75 % of 32,000 and
60,000 tokens are found by both. Two things about the depth figures: their level (0.06 at 16,000) comes from one text
that is many chats in a row, so only the paired difference says something; and the FP32 reference has the new code's
order of the softmax stages, which may be why one rounding is nearer to it than two halves were. The kernel serves
every model of this runtime with 256-wide heads, and the runtime says which form a model takes
(`shape::attention_once_offered`: `fast` is refused for Flash-Next): the figures here are Qwen4's. Flash-Next kept the two halves throughout: with
one rounding its KLD held (upper bound +0.0004 over eight reads) but its best token did not at 32,000 tokens (-0.67
points, lower bound -1.11 over 597 rows, against a limit of -0.3).

### 44 One attention kernel on tensor cores for wide heads, written rows in two terms
One kernel for grouped query heads of 128, 256 and 512 values on FP16 tensor cores (RTX 20 and later), shared by Gemma 4 and Muse
Glimmer. The plan of a block is llama.cpp's (`fattn-mma-f16`): a warp holds 8 queries over the whole head width, with its scores, running
softmax and output sums in registers, and the block stages 16 or 32 keys and values a step in shared memory; the next step's cells are
asked for into registers while this step's products run. Every sum is FP32. A query's steps lie on a fixed grid of positions, so a row
has the same bits beside any others, in any block and on any card of a run.
- **A long prompt's rows** (heads of 256 and 512; Gemma 4): one pass over the keys, queries and softmax weights rounded to FP16 once.
  A full layer of Gemma 4 keeps values only, and its keys are derived once a block as a step is staged: the rotated eighth in FP32, and
  the weight of the other values goes into the query, so those values are not rounded a second time. Kernels alone, 512 rows of the
  26B, us a launch, RTX 3070 (the RTX A4000 is within 2 %): a full layer at 2,048 / 8,192 / 16,384 keys 5,600 / 24,202 / 49,160 to
  1,291 / 5,294 / 10,630; a window layer 1,132 to 385. llama.cpp b13759 traced on an RTX A4000: 2,910 for a full layer at its mean
  depth of an 8,192 read (ours there, calculated: 2,760), 329 for a window layer. Against the FP64 reference on the kernel test's random
  heads it is 0.17 to 0.51 % of the largest value off, as the kernel before it (0.19 to 0.81 %).
- **A long prompt in two terms** (Gemma 4's default; `--prompt-attention fast` takes the one rounding above): the written rows'
  two terms in one pass over the keys, 3e-6 to 4.3e-5 of the largest value off the reference. A block then holds half the queries,
  where the queries lie in shared memory. Kernels alone, 512 rows of a full layer over 8,192 keys, one rounding to two terms: RTX
  3070 5.3 to 10.9 ms (13.2 before the plan of several warps a tile below), RTX A4000 5.3 to 12.2 (before that plan), RTX 2070 12.3 to
  22.6; a window layer 0.39 to 0.59 ms (RTX 3070). In whole reads of the 26B A4B, before that plan, the two terms cost 6 % of the speed at 2,048
  tokens and 15 % at 8,192 on an RTX 3070, and 4 % and 11 % on an RTX 2070. Against the FP32 attention, scored on llama.cpp's output, limits of +0.002 for the KLD's
  bound and -0.3 points for the best token's: on 120 short conversations one rounding -0.0005 (at most +0.0006) and +0.12 (at least
  -0.06), two terms +0.0002 (+0.0014) and 0.00 (-0.19); on 39 conversations of 8,000 and 16,000 tokens one rounding -0.0002
  (+0.0008) and -0.04 (-0.40), two terms -0.0003 (+0.0006) and +0.20 (-0.14). One rounding missed the best token's limit at depth
  by the width of the bound, so it is the flag and two terms the default; the written rows' form below passed both (at most +0.0002,
  at least -0.21). Figures by model and card: [prompt attention](PROMPT_ATTENTION.md).
- **Queries in the output's place** (heads of 512 on a card with 64 KB of shared memory a block: RTX 20): with the queries in
  shared memory such a block holds 4 warps of them with one rounding and 2 with two terms, 32 and 16 queries, and one block fills a
  multiprocessor. The block writes its queries, both terms, into the queries' own place of the output instead, in the order the
  cores' registers take them (one load of 16 bytes a thread and 32 values), reads them from there at every step and writes its sums
  over them at the end; shared memory holds a step's keys and values, and a block has 8 warps, 64 queries or 8 written rows. A
  query's sums keep their order, so no bit changes (the bench's output hashed before and after: equal for a prompt in both forms at
  three depths and for 1, 2, 4 and 8 written rows, and equal to the RTX 3070's). It needs an output apart from the queries and no
  gate. Kernels alone, RTX 2070, a full layer of the 26B: 512 rows in two terms over 2,048 / 8,192 / 16,384 keys 12.4 / 56.3 / 114.6
  to 4.9 / 22.6 / 45.8 ms, with one rounding at 8,192 14.3 to 12.3 ms; 1 / 2 / 4 / 8 written rows at 8,192 keys 287 / 294 / 566 /
  1,119 to 187 / 190 / 234 / 390 us. Whole reads there (UD-IQ2_XXS, cold, two starts each in both orders): two terms 1,893 to 2,058
  tok/s at 2,048 tokens and 1,383 to 1,783 at 8,192, one rounding 2,147 to 2,152 and 1,960 to 2,005; a written token 13.7 to 12.5 ms
  after 2,048 tokens and 14.7 to 13.4 after 8,192, which is more than the kernels' times explain (0.5 ms): not looked into. On an RTX
  3070, with 100 KB a block, the same plan is slower than queries in shared memory (two terms 25.6 to 42.1 us a row, one rounding
  10.3 to 11.8), so those cards keep them there. Tried and dropped: the second terms made again from the FP32 rows at every step (58
  % slower on the RTX 2070), first terms in shared memory and second ones in the output (RTX 3070: 32.1 us), 3 warps.
- **Written rows and short prompt parts:** a row's keys are divided into parts on the grid, every part a block of its own, and the
  parts are joined in one order. These rows wait for memory, not for products, so queries, softmax weights and derived keys are two FP16
  terms each (the value and what its rounding left) with a product for each: 3e-6 to 4.3e-5 of the largest value off the reference,
  the FP32 kernel's range (1e-6 to 2.3e-5). Us a launch at 8,192 keys, RTX A4000, FP32 kernel to this one: Gemma 4 full layer 1 / 2 /
  4 / 8 rows 454 / 1,224 / 2,118 / 5,334 to 172 / 185 / 217 / 344, window layer 78.5 / 122 / 215 / 317 to 36.8 / 38.6 / 38.5 / 40.4;
  Muse Glimmer global layer 1 / 16 rows 72 / 705 to 60 / 187, window layer 36 / 186 to 25 / 52.
- **What bounds the prompt kernel:** registers, read from the assembler's report and from block plans tried, not from counters. A
  thread needs 253 (heads of 512) or 228 (heads of 256), so a multiprocessor holds one block of 8 warps; with 16 warps a thread has
  128, the kernel keeps 200 to 344 bytes on the stack and takes about twice the time. The RTX 3070, whose FP32 sums run at half rate
  (22.9 against 43.3 T products/s on the RTX A4000, `core_sum_rates`), has the same times, so the kind of sum is not the limit.
- **RTX 20:** a block of an sm_75 card has less shared memory, so heads of 512 take 32 queries a block there (64 on RTX 30), and
  the two-term rows two rows a block. Kernels alone, RTX 2070 SUPER, us a launch: a full layer's 512 rows at 2,048 / 8,192 / 16,384
  keys 2,672 / 11,311 / 22,713, a window layer's 560 (no figure of the kernel before on this card); written rows at 8,192 keys, FP32
  kernel to this one, 1 / 2 / 4 / 8 rows: full layer 507 / 915 / 1,735 / 3,242 to 257 / 276 / 536 / 936, window layer 106 / 182 /
  334 / 565 to 39.6 / 41.3 / 41.4 / 42.8. The cards of a run give the same bits whatever plan each takes: the kernel test compares an
  RTX 2070 SUPER with an RTX 3070 in one process, all 15 layer cases, prompt rows and two-term rows.
- **Not for Muse Glimmer's prompt rows:** its own kernel takes four rows a block at the memory's rate (1.07 GB for 512 rows at 8,192
  keys in 2.0 to 2.3 ms); the plans tried here took 2.30 ms against 2.00 to 2.06 on an RTX A4000.
- **Where:** `src/oldgpu/gqa_cores.*`; `tests/oldgpu/attention_bench.cpp` times it beside the FP32 kernels.
- **Several warps for a tile of queries, on RTX 30** (`src/oldgpu/gqa_cores_teams.*`; heads of 512 whose keys come from the values, two terms,
  no window, no gate). What its first form waited for on an RTX 3070, found by leaving parts out (of 12.75 ms for 512 rows at 8,192 keys): scores 4.6, the keys' angles 3.5, sums 3.2, copies 3.1, softmax 0.4. The angles' tables were read behind the next step's copies and
  waited for them. Now the values go to shared memory without a register (`cp.async`), the copies start behind the tables' reads, and a key's
  rotated quarter is derived once for four tiles of queries, two warps each. A single written row has four warps a block, each with 16 keys and a
  quarter of the values. Every sum keeps its order, so the bits are the old plan's: the kernel test compares both for a prompt's rows, and a row
  alone (new plan) with the same row in a window (old plan). Kernels alone, RTX 3070, us,
  old plan to new: 512 rows at 2,048 / 8,192 / 16,384 keys 2,949 / 12,747 / 25,840 to 2,565 / 10,937 / 22,117, one written row at 304 / 8,192 /
  32,768 keys 78 / 187 / 512 to 42 / 136 / 411. The instructions of the other plans are unchanged on sm_86.
  Slower for a prompt: the copies started before the angles' reads (12,790 us at 8,192 keys), staged rows with a gap of eight values between them
  in place of eights that change places (11,899), and two loads of values before their products in place of one (11,369).
- **Output:** changes it. Gemma 4 takes both forms where every card of a run has the cores (GTX cards, and a run with one, keep FP32);
  no release had Gemma 4 before. Muse Glimmer's written rows take it with `--written-attention cores`, off by default. Both wait for
  their accuracy gates.

### 36 FP32 prompt attention in tiles
- **What:** a row and a key head a block read four bytes of shared memory for every multiply-add, and waited for that. In a tile a read of four of a
  query's values serves four keys, a read of four weights serves four values of each, and two rows share the reads of the cache.
- **When:** prompts on cards without tensor cores, and on every card of a run that has one.
- **Where:** `attend_prompt` in `src/oldgpu/gqa_tile.cu` (Muse), the form of `src/oldgpu/attend.cu` (27B). Written rows keep `attend_rows`.
- **Measured,** GTX 1080 (PCIe 3.0 x8, 180 W): the kernel with 16 rows at position 6,000, 0.98 to 0.48 ms in a global layer, 0.35 to 0.19 in a window
  layer. Muse GSQ-RCO-IQ3_S alone on that card, one run before and two after: a cold prompt of 8,192 tokens 56.5 to 47.9 and 49.5 s, of 16,384
  tokens 125.6 to 103.3 and 105.5 s. Other tiles were slower: two rows with 128 cells a step, one row with 128, three rows with 64.
- **Output:** the sums change their order, so a prompt's last bits change: error against double precision 1.6e-6, as before, and a row has the same
  bits beside any others. In Muse such a change can show: its 8-bit prompt products pass it on, and the last row's logits moved by a KL divergence
  of up to 0.1 at single positions, as they also did between two tile sizes of the new kernel. On average nothing is lost: 72 conversations, 9,216
  rows, both kernels forced on an RTX A4000, KL divergence to the BF16 model 0.11496 against 0.11517, one-sided bound of the difference +0.00007.
- **Gemma 4, with the bits it had** (`src/models/gemma4/oldgpu/attend.cu`): its kernel gave each row, head and part of the keys a block of its
  own, so 512 rows read the same keys 512 times. Now a block takes up to 32 queries of a key head through a part once: keys, queries and values
  are staged a slice at a time, and the next slice of queries is asked for while this one is multiplied. The sums keep the old order (a score's
  values rising, a tile's weights warp by warp, a value's keys rising), so nothing had to pass an accuracy gate. GTX 1080 (180 W, PCIe
  3.0 x8), kernel alone, us, a full layer at 8,192 keys: 1 row 1,561 to 297, 8 rows 13,952 to 1,003; 512 rows take 57,700, and a window layer's
  3,940. Tried and dropped: blocks of 64 queries (level), blocks of half the size for one row, so that two fit a
  multiprocessor (297 to 364), and a kernel for a row or two that reads its keys from the card's memory without staging them (297 to 370).
- **Nemotron, whose 16 heads share a key head:** `walk_kernel` in `src/models/nemotronh/oldgpu/attend.cu`. Four rows share the reads of the cells and stay in
  their block from the first key to the last. A row has two warps: one holds the queries in registers and multiplies a step's 32 keys, the other holds
  the sums of the values, makes the weights of the step before and adds its values, so nothing is divided over blocks and joined.
  GTX 1080, kernel alone, 480 rows over 4,096 and 32,768 keys: 16.8 to 5.5 ms and 143 to 47 ms, about 60 % of the FP32 rate; the tile above
  gives 38 %. Slower there, each against the same kernel without it, 512 rows over 32,768 keys: the softmax in the warp that multiplies the keys (4 %),
  eight rows with 16 keys a step (5 %), keys or values unpacked to FP32 in shared memory (7 and 4 %), two rows a block (57 %). The loop over the keys
  unrolled by two is between 1 % slower and 2 % faster. Cells that came from the L2 cache every time made it no faster, so it does not wait for memory.
  What a step's larger maximum leaves of the sums crosses the second warp by shuffles, not through shared memory: 32,645 tokens were read 1.4 % faster
  (99c352b57 and 88c6f4d67, two runs each), and two blocks fit the 64 KiB of an sm_75 processor (GTX 16; not measured there).
- **Rows a call:** a GTX 1080 holds 40 such blocks, and 512 rows are 256 blocks: the last round is part empty. 480 rows are six full rounds, 8 % faster
  a row. `attend_prompt_fp32_rows` works that out from the card's processors.

### 15 One read of the weights for a few rows
- **What:** a few rows of a draft window, or of a short turn, are multiplied in one pass over the weights: two to four, in Qwen4 and Flash-Next up to eight.
- **Where:** `src/oldgpu/q8_window.*` for Q8_0 and MXFP8, `row_product` for the other types. `Dense` calls both. Qwen4 has its own.
- **Measured:** 18,432 x 3,072 in Q8_0, 4 rows: RTX 3070 577 to 213 us, RTX 2070 659 to 251 (106beb148). Same bits.
- **MXFP8:** the output head of an NVFP4 pack is MXFP8 and was read once for every row of a window: in a trace of Qwen3.8-27B QUASAR NVFP4 on
  two RTX A4000 a window's head took 3.9, 7.7, 11.6 and 15.4 ms with 1, 2, 3 and 4 rows, 13.5 ms of a drafted step of 66.7. It now takes the
  Q8_0 kernel with its own reader (`mx::Mxfp8Four`). Same bits as a row alone (`oldgpu_q8_window_parity`).
  The kernel alone on one RTX A4000 (134 W), 248,320 x 5,120, a launch a row against one read, ms, means of 100 launches, two runs within
  1.5 %: 2 rows 7.73 to 4.91, 3 rows 11.59 to 5.59, 4 rows 15.45 to 6.81, 6 rows 23.17 to 7.59, 8 rows 30.90 to 9.63, 16 rows 61.79 to 19.28.
  Q8_0 in that shape, which had the window already: 4.73, 5.09, 5.86, 8.59, 9.78 and 19.52 ms. Q8_0's own kernel kept its time with the shared
  reader: 18,432 x 3,072, 2 to 16 rows, the program before against the one after in the order old new new old, -2.3 to +0.9 %, less than the
  two runs of one program differ.
- **NemoChonk's output head** (Q8_0): replies that repeat code of the chat are written 6 to 8 % faster. The session asks for a window's logits
  row by row, and each row read the whole matrix; now the first row asked for computes them all, as in Nemotron. RTX 3070 and RTX 2070 SUPER
  as a split, FP16 K/V, `--max-context 262144`, lookup windows of 4, two runs a side, 44727e3ec against fe7f77f43, 256 tokens written: in a chat
  of 22,500 tokens 2,678 and 2,679 ms in place of 2,976 and 2,824, of 23,756 tokens 2,891 and 2,899 in place of 3,113 and 3,026. Prose at
  25,012, where hardly a draft is made, is level. Same bits: every logit of windows of 1 to 32 rows, also after rows were dropped.
- **Short prompts through it (Qwen4).** A part of up to 64 tokens went through the chunk's exact products, a token's time for each row. It now
  goes through the rows' path a few tokens at a time (four, now eight). Same bits (logits after 64 + 16 tokens 5ae8b5f4fd08deb9, after 38 + 4 d27f415756fb2dd1).
  New chats in a server, UD-IQ4_XS, context 36,864, no drafts, old to new, two starts a side: RTX 3070 27 to 29 tokens 270 to 160 ms, 40 to 44
  tokens 333 to 253, 59 to 68 tokens 513 to 405; RTX 2070 SUPER 275 to 199, 387 to 297, 610 to 464; both cards 230 to 151, 253 to 210, 365 to 324. GTX 1080, the first prompt of a process:
  18 tokens 480 to 247 ms, 37 tokens 832 to 491, 63 tokens 1,154 to 808. The idea is Basalt's, which reads a short part through its decode
  windows (Basalt-Ampere 4aaccf2ab: 38 tokens in 258 ms on the RTX 3070 with windows of 8 rows); the code is Tegel's own.
- **Two weight rows for one read of the activations** (Qwen4 and Flash-Next, `weight_rows()` in `backend_ext_row_products.hpp`). In a window of
  three or four tokens the activations are most of what a dense product loads, and each group of threads read all of them for one weight row. Now it
  takes two. Not with one or two tokens, nor for short rows, nor with four tokens before sm_70: there it cost more than it saved. Same bits.
  One product of 8,192 x 2,048 with four tokens, us old to new: RTX 3070 IQ4_XS 57.4 to 46.5, Q5_K 57.6 to 47.5, Q3_K 50.6 to 37.5; RTX 2070 SUPER
  76 to 72, 94 to 72, 80 to 63, and the output matrix 708 to 486; GTX 1080, three tokens, IQ4_XS 130 to 98.
  Writing with the block drafter and the lookup, UD-IQ4_XS on the RTX 3070 and RTX 2070 SUPER as a split, context 36,864, prompts of 2,104 to 2,905
  tokens, two runs a side, on d789cbfba: with the same windows on both sides (`--reproducible`) every new run was faster than every old one in all six
  texts, +1.5 to +2.5 % a text without the old program's first run, which was cold. With the default settings, three texts of 200 tokens: 116.6 to 119.0 tok/s, 144.6 to
  149.0, 140.3 to 145.7. One card alone gains nothing that shows: GTX 1080, every text within 0.5 %, three runs a side; RTX A4000 with 7,177 of the
  10,240 experts on it, the same windows, four texts of 129 and 400 tokens within 0.4 %, two new runs against one old one, the cold one left out. So
  the gain is likely the RTX 2070 SUPER's (inferred from the product times above; neither card of the pair was timed alone). The same in the expert
  kernel was tried and not taken: nothing on the RTX 3070, 7 % slower on the RTX 2070 SUPER.
- **Windows of eight rows** (Qwen4 and Flash-Next, `kRowTokens`). One launch of the dense products takes five to eight tokens too, each row with the bits
  it has alone. RTX A4000, Qwen4-35B UD-IQ4_XS, 2,000 tokens read, 384 written, all drafts right, 1 to 8 rows: 12.9 16.7 20.4 24.0 31.6 33.9 36.1
  37.3 ms a window (b21d606bc); GTX 1080 at x8, 512 read, 300 written: 22.0 31.4 40.4 49.1 65.8 74.7 83.4 88.8. Before sm_70 one launch of eight tokens
  takes as long as two of four, and one of five as long as one of eight, so there the tokens go in two launches. The rows cost about 15 MB more on the
  card (calculated), only with a drafter or the lookup. strata-relic (MIT, by KyokoTanaami) showed what wide windows are worth on an RTX 3060.
- **Which windows are taken** (`DraftPolicy::whole_tiles_above()`, `drafts()`). Rows five to eight cost nearly the same together, and where the CPU computes
  experts they may not pay at all. So windows of 1 to 4 and 8 rows are taken; 8 is tried twice where 80 % of its rows are expected to be kept, and rests
  for 128 to 1,024 rounds where it was dearer for its tokens than 4. A drafter's drafts cost time as well: it is asked for 3, and for 7 after three
  windows in a row that kept every row. Asking for 7 every round cost the GTX 1080 1.5 ms a round, 4 % on code and prose. As it is now, same card,
  block drafter, 300 tokens, two runs a side in the order A B B A against e3696ee09: code 42.2 to 42.4 tok/s, prose 59.6 to 59.8, a copy 69.9 to 72.7.
  With the RTX cards at home, the same file and drafter in the server, 384 tokens, order A B B A, texts equal, means in tok/s, wide windows and the read of the
  hyper-connections in one launch together: RTX 3070 code 127.1 to 136.9, prose 99.4 to 107.2, a copy 147.8 to 165.2; RTX 2070 SUPER 111.6 to 116.2, 87.1 to
  90.8, 123.3 to 132.4; both cards 151.6 to 160.9, 101.8 to 105.2 (its two new runs, 108.5 and 101.9, are 6 % apart), 185.9 to 216.6.
- **A hyper-connection read in one launch** (Qwen4 and Flash-Next, `backend_ext_hc_read_rows.cu`). The open, the down product and the up product were three
  launches for more than one token. Now the blocks of one launch wait for each other: a block holds its weights in registers when the step before it
  ends and takes one token after the other. RTX A4000, us for 1, 2, 3, 4 and 8 tokens, Qwen4-35B's shape: 24.2 27.6 33.6 39.0 69.1 by the steps, 17.1 20.4 23.9
  27.1 43.7 in one launch; RTX 2070 SUPER 25.0 32.7 40.8 47.9 85.2 to 18.8 22.8 25.4 29.1 42.4 (8cf923855). The GSQ-RCO files have the up matrix in
  Q8_0 in place of Q6_K: RTX A4000 27.0 31.1 36.4 42.7 75.1 to 21.4 24.9 28.5 31.2 48.6. RTX 3070, Q6_K: 22.1 26.4 33.1 37.7 62.9 to 15.8 18.2 21.6 24.3
  36.7. For Flash-Next's BF16 matrices it pays from four tokens on (67.7 to 64.6, eight 96.7 to 84.9). With it a window of
  4 rows takes 22.5 ms in place of 24.0, one of 8 34.8 in place of 37.3. Found by comparing traces with strata-relic, whose fused read of four tokens
  took 35 us on an RTX 3060 where these steps took 67; the kernel is Tegel's own. Not on GTX 10, which keeps the steps.
- **The n-gram embedding's two BF16 matrices for three to seven tokens** (Qwen4 and Flash-Next, `launch()` in `backend_ext_gemm.cu`). They read the
  weights once a token below eight tokens; now the kernel for eight takes three to seven as well, the last token standing in for those that are not
  there. Both products, 4 and 7 tokens: RTX 3070 398 and 693 to 199 us, GTX 1080 891 and 1,519 to 423 and 396.
  RTX 3070 and RTX 2070 SUPER as a split, UD-IQ4_XS, 2,000 tokens read, 256 written, all drafts right, up and down: 4 rows 19.25 to 19.02 ms a
  step, 6 rows 28.80 to 28.42, the same texts. Every row has the bits it has alone (`qwen4exp_backend_ext_gpu_test`; the three cards).
- **A matrix's scale where the sums are stored** (NVFP4, `row_product_scales()` in `row_product.hpp`). A pack's NVFP4 matrix comes with one FP32
  scale for all its outputs, which was a launch of its own after every product: 400 a written token of Qwen3.8-27B's NVFP4 pack, 1.8 us each on an
  RTX A4000 (traced). The row kernels of that type now multiply each sum by it as they store it. Same bits (one FP32 product of the same sum).
  Compiled in for NVFP4 only: of the 248 row kernels of a build for sm_75 and sm_86, the code of 236 is byte for byte what it was, the 12 others
  are NVFP4's and keep their registers. NVFP4 at 1 to 8 rows on the 27B's five shapes, medians, the same tree without and with it: -1.6 to +1.0 %
  with the card's own drift of 1 to 13 % between the two runs without it (RTX A4000, 98d56a6ac).
- **Matrices that share their input read as one** (Qwen3.8-27B's NVFP4 pack, `Stage::as_one()` in `src/models/qwen35/oldgpu/stage.cpp`). A matrix of
  few rows leaves most of the card idle: k and v are 32 blocks each on an RTX A4000's 48 SMs, and qkv is one wave of blocks and a small second one.
  NVFP4 rows of 5,120 values lie back to back in the stage's memory, so k, v and q, and qkv and the gate of a recurrent layer, are also one matrix
  with a scale a row, without a copy. A single written row takes it; its outputs are the same row of the work buffer the three launches wrote.
  Prompts and draft windows keep the launches. Same bits. The kernel alone, RTX A4000, us, apart to as one (medians): q + k + v 182 to 153, qkv
  and gate 193 to 173; gate and up of the MLP only 359 to 350, so they stay apart. Basalt's pack on two RTX A4000 as a split, no drafter, 128
  tokens after 2,048 / 8,192 / 16,384, bundle (08c9365a6), with the scale above, with both, two runs each in A S J J S A: 60.39 / 61.56 / 63.08 ms
  a token, 60.24 / 61.31 / 62.79, 58.79 / 59.87 / 61.35, that is 16.56 to 17.01, 16.25 to 16.70 and 15.85 to 16.30 tok/s; the same tokens in all
  six runs. With the pack's drafter 29.6 and 29.7 tok/s, one run each: nothing that shows. For the GGUF types the exact rows gain 0 to 2 % on qkv
  and gate at one row and a third to a half on k and v, but RTX cards write those types with other kernels: not built.
- **One launch for runs of several lengths** (IQ1, IQ2 and IQ3 experts, `launch_together()` in `row_steps.cuh`). A window's experts ran in up to three
  launches for each product, for those that 4, 2 and 1 tokens share, and a few runs of a length leave most of the card idle. Runs of 4 go as two of
  2, together with the rest: a kernel for all three lengths needs 240 registers a thread, so that only two blocks find room on an SM, this one 128.
  Both products of a layer, us, for 7 runs of 2 and 18 of 1 (the commonest layer of a window of 4 rows), then for 1 run of 4, 7 of 2 and 14 of 1:

  | Gate and up, down | RTX A4000 | RTX 3070 | RTX 2070 SUPER | GTX 1080 |
  |---|---|---|---|---|
  | IQ1_S, IQ2_XXS | 147 to 135, 164 to 122 | 125 to 107, 139 to 100 | 168 to 155, 177 to 148 | 295 to 247, 328 to 235 |
  | IQ1_M, IQ2_S | 157 to 144, 169 to 131 | 129 to 115, 140 to 107 | 181 to 172, 190 to 163 | 295 to 265, 349 to 252 |
  | IQ2_S, IQ3_XXS | 176 to 150, 189 to 139 | 142 to 119, 157 to 112 | 192 to 181, 209 to 172 | 319 to 282, 368 to 264 |
  | IQ3_S, IQ3_S | 195 to 169, 205 to 156 | 152 to 131, 165 to 122 | 212 to 199, 222 to 189 | 344 to 306, 397 to 286 |

  A layer without runs of 1 keeps a launch for each length: joined, 12 runs of 4 and 8 of 2 took 2 to 7 % longer on the RTX A4000 and 6 to 10 % on the
  RTX 2070 SUPER. IQ4_XS gained nothing (197 and 199 us on the RTX A4000) and keeps its launches: with its weights in the card's cache such a launch
  still takes three quarters of its time.
  An RTX 3060 of 12 GB (held at 100 W, Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, block drafter, 512 tokens of code, prose and a copy, two texts each, equal in both
  programs) wrote 105 to 111 and 116 to 124 tok/s of code, 78 to 82 and 81 to 86 of prose, 137 to 147 and 155 to 165 of the copy with the read above for
  the GSQ-RCO files (f6a481a84 against bb1db13d7); a window of 4 rows took 28.0 ms in place of 29.9, one of 8 46.3 in place of 49.4.
  **Two down rows a thread:** in this launch a group of four threads holds two rows of the down matrix, as it holds a gate row and its up row, for one
  read of the activations and one table a block. And IQ3_S keeps its table's entries as four finished bytes, whose sign is one exclusive or. Both
  products, 7 runs of 2 and 18 of 1, us:

  | Gate, up and down | RTX 3070 | RTX 2070 SUPER | GTX 1080 |
  |---|---|---|---|
  | IQ1_S | 106 to 97 | 157 to 144 | 241 to 226 |
  | IQ2_S | 116 to 111 | 187 to 175 | 284 to 268 |
  | IQ3_XXS | 130 to 125 | 195 to 188 | 324 to 316 |
  | IQ3_S | 131 to 120 | 206 to 191 | 313 to 294 |

  RTX 3060 of 12 GB at 100 W, Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, block drafter, 384 tokens written, order base new new base, equal texts, tok/s: code
  111.3 and 114.0 to 117.3 and 117.2, prose 81.4 and 83.1 to 84.7 and 84.7, a copy 142.9 and 144.7 to 149.7 and 149.6, plain writing 69.3 to 70.0. A
  file whose experts are IQ4_XS and K types, such as UD-IQ4_XS, gains nothing. The experts of a single token keep one row a group: with their
  weights not in the card's cache a GTX 1080 took up to 16 % longer with two.

### 37 Written rows in 16 bits
- **Replaced by 40,** which is faster at every window but the widest and has one kernel family less; the code is gone (it is in
  4578300d9 and 14f05f2d6 with its test). What follows is the record of what it did.
- **What:** most of an FP32 product with weights of the types IQ1 to IQ3 is turning their table entries into floats. The entries stay signed bytes
  instead, the activations become 16-bit codes (two bytes, a scale every 256 values), and byte dot products add 256 values up exactly. One
  float step follows per 256 values, so a row's bits are its own, alone and in a window.
- **When:** every matrix of those types is on the cards. The CPU has no such rows yet. K types and IQ4_XS stay FP32: they are cheap to decode and
  were slower this way.
- **Where:** `src/oldgpu/int_rows.*`, `int_block.cuh`, through `Dense` (`Room::few`). Muse has it.
- **Kernel alone,** IQ3_S, 4096 x 4096, FP32 and 16 bits. RTX 3070: 1 row 0.036 and 0.028 ms, 4 rows 0.058 and 0.051, 8 rows 0.070 and 0.078,
  16 rows 0.134 and 0.109. RTX 2070 SUPER: 0.054 and 0.051, 0.087 and 0.088, 0.162 and 0.138, 0.269 and 0.247.
- **In the engine,** Muse GSQ-RCO-IQ3_S without the drafter, wholly on one RTX A4000, 72 conversations of 1,000 to 32,500 tokens, 128 rows written
  after each while another run used the box's second card, half of each arm on either card (4578300d9 against 173b315b1): 55.8 to 51.0 ms a row after
  900 to 2,700 tokens, 58.5 to 53.5 after 29,000 to 32,000.
  RTX 3070 with RTX 2070 SUPER: 43.0 and 43.4 ms after 2,048 and 8,192 tokens, with the drafter 32.0 and 34.8; not a timed run. The timed run before it,
  without this and without 27 in Muse, had 47.6 and 47.8, with the drafter 32.2 and 35.8.
- **Output:** changes it. The same 72 conversations, 9,216 rows, KL divergence to the BF16 model: 0.11499 with either, one-sided bound of the
  difference +0.00001, first choice right 89.87 and 89.85 %. With 8-bit codes, on 36 of them: +0.00275 over FP32, more than the limit of +0.002.

### 38 The first of two cards works ahead on drafts
- **What:** two cards hold a model's layers one after the other, so the first one is idle while the second verifies a window and drafts again. A block
  drafter gives more drafts than a window takes. The first card goes on with the next one to four of them. When the whole window holds and the next
  token is the block's too, the next window has its first part behind it and needs no new block. Else the rows are overwritten like rejected drafts.
- **When:** a split over two cards, a drafter that makes a block at once, and no MLP in RAM. The window and the rows ahead must be chosen together: with
  the window as wide as before, simulated rounds gained nothing. `WorkAhead` weighs both by the times each card took for each width and by what
  drafts with such a stated chance turned out to be worth.
- **Where:** `src/oldgpu/work_ahead.hpp`, `Model::go_ahead` in `src/models/museglimmer/oldgpu/model.cpp`.
- **Measured,** Muse GSQ-RCO-IQ3_S, RTX 3070 with RTX 2070 SUPER, one text a length, 128 tokens written with the drafter, two runs each in mirrored
  order, against the same program without it: after 2,048 tokens 31.5 and 31.6 to 30.5 and 31.5 ms a token, after 8,192 35.0 and 35.0 to 32.8
  and 31.8. Simulated over 995 recorded blocks of 11 texts with this pair's times: 9 % less. Two RTX A4000 with 26 layers each, where the
  second one also drafts, gain less: 16 texts of 878 to 25,461 tokens, one run each, 36.1 to 34.9 ms a token, 11 texts faster and 5 slower
  (-17 to +8 %).
- **Cost:** the first card computes rows that are thrown away in about two rounds of three (simulated), so it draws more power.
- **Output:** unchanged. A row has the same bits in any window. The 16 texts are the ones written without a drafter, in two runs each.

### 39 Windows of 16-bit rows on the int8 tensor cores
- **Replaced by 40,** whose tile stages a span the same way; the code is gone (0d855cd0e has it with its test). The record:
- **What:** a drafted window is several rows of activations against the same weights, and 37 pays a byte dot product for each row. The int8
  tensor cores take 16 rows at once: a thread decodes its 8 weights straight into the product's weight registers, the window's codes of a
  span wait in shared memory, and a group of 32 values is one product for each of the two bytes of a code. The sums are those of 37, exact
  in integers, so the bits are the same and a drafted text stays the plain one.
- **When:** 37 applies and the window has 5 rows or more (`kTileFrom` in `int_rows.cu`); below that the rows are cheaper.
- **Where:** `row::int_tile_kernel` in `src/oldgpu/int_block.cuh`, chosen inside `int_product`; RTX 30 `m16n8k32`, RTX 20 four `m8n8k16`.
  The shape (activations staged once, weights decoded into registers, 16 rows a product) is that of Strata's 16-row tiles (Niko1221/Strata
  #10799, MIT) and of Basalt's `window_gemm`; the arithmetic and the code are Tegel's.
- **Kernel alone,** ms a product, rows of 37 and the tile. RTX A4000, IQ3_S 19,968 x 6,656 (Muse's MLP): 4 rows 0.392 and 0.398, 8 rows 0.444
  and 0.401, 16 rows 0.807 and 0.406, 32 rows 1.615 and 0.80; 6,656 x 19,968: 8 rows 0.542 and 0.454, 16 rows 0.889 and 0.465.
  RTX 3070, IQ3_S 4,096 x 4,096: 8 rows 0.070 and 0.051, 16 rows 0.096 and 0.052. RTX 2070 SUPER, the same: 8 rows 0.116 and 0.103, 16 rows
  0.205 and 0.103. The tile costs about 1.85 single rows whatever the window: the group's factor and the two bytes of a code cost as much
  arithmetic as decoding the weights.
- **In the engine,** Muse GSQ-RCO-IQ3_S with its drafter (`--spec 16`), wholly on one RTX A4000, context 16,896, FP16 keys and values, greedy,
  prompt read cold, 128 tokens written, old new new old (eb87981ae754 of 14f05f2d6 against 84be8de9177e): after 2,048 tokens 31.9 and 31.2 ms
  a token before, 25.8 and 27.0 with it (-16 %); after 8,192 tokens 34.8 and 32.0 before, 33.6 and 28.9 with it (-6 %, less than the two
  runs of an arm differ: the planner offers 142 to 217 drafts for the same text from load to load). Texts unchanged.
- **Output:** same bits. `oldgpu_int_rows_test` compares rows and tile with the definition for 7 types and 1 to 64 rows (RTX A4000, RTX 3070,
  RTX 2070 SUPER).
- **Gap:** K types and IQ4_XS (a quarter of a window's product time) still take FP32 rows. GTX 10 has no tensor cores.

### 40 Written rows in 8 bits, read where the weights lie
- **What:** 37 and 39 again with half the integer work and nothing staged for a row. The activations become 8-bit codes with a scale
  for every 32 values, as llama.cpp's `mul_mat_vec_q` has them (ggml-cuda `mmvq.cu`, `vecdotq.cuh`, MIT); 128 threads work on one
  weight row and read weights and codes where they lie, a thread a group of 32 values, a grid entry as one word of four signed bytes.
  What Tegel adds is a fixed order of the float sums (`q8_rows.hpp`: 128 chains, a tree of neighbours), so a row has the same bits
  alone, among up to 8 rows in one pass, and in the tile: from 8 rows on (9 for Q4_K and Q5_K, `kTileFrom`), 16 rows take one pass on
  the int8 tensor cores, a span's weights, codes and scales staged in shared memory as in 39, the spans taken in the chains' order, one product a group.
  A thread reads its 32 values in whole words, unaligned ones as two shifted together, and in matrices of at most 2,048 columns a
  block takes two weight rows, two warps each, because such a row has chains for half the threads only. Which read a matrix gets goes
  by its type and its columns, the inputs of one weight row, never by how many weight rows it has (`kWordsUpTo`): RTX 20 cards read
  in words always. RTX 30 cards do up to 2,048 columns, Q4_K and Q5_K up to 8,192, Q3_K always, and keep 2-byte reads beyond. IQ1 and
  IQ2_S have 2-byte reads only, and one row of Q8_0 keeps the old way on RTX 30. Words stay out where one of an RTX 3060, an RTX 3070 and
  an RTX A4000 took over 1 % longer with them at one row or 2 % at two. For Q4_K and Q5_K that was measured at 5,120 to 6,656 columns
  and at 17,408. The bits are the same.
- **When:** every MLP on RTX 20 or RTX 30 cards, the types IQ1_S to IQ3_S, and `--row-inputs int8`: Muse has the rows behind
  that value, off by default, since they missed the limits at 16,000 tokens (the output below). The kernels have K types, IQ4 and
  Q8_0 too (tested), and `Dense` leaves those FP32 unless a model names them (`Room::few_types`): the 27B does, also behind
  `--row-inputs int8` and off by default, since it failed its depth gate too (below). `--row-inputs int16` sends the same rows of
  both models through 46's kernels instead (`Room::few_fine`, every type they have); no gate has judged that for either model yet.
- **Where:** `src/oldgpu/q8_rows.*`, `q8_block.cuh` (`row::q8_chain_kernel`, `row::q8_tile_kernel`), through `Dense` (`Room::few`). Muse and the 27B have it.
- **Kernel alone,** ms a product under steady load (32 products back to back, median of 9 batches), IQ3_S 19,968 x 6,656, FP32 rows,
  16-bit rows of 37 and 39, 8 bits. RTX 3070: 1 row 0.165, 0.165 and 0.143; 2 rows 0.212, 0.217 and 0.169; 4 rows 0.308, 0.315 and
  0.228; 6 rows 0.485, 0.338 and 0.305; 8 rows 0.489, 0.340 and 0.369; 16 rows 0.950, 0.350 and 0.374. RTX A4000 held at 140 W by its
  box: 1 row 0.298, 0.250 and 0.254; 2 rows 0.319, 0.322 and 0.295; 4 rows 0.418, 0.409 and 0.355; 8 rows 0.642, 0.445 and 0.457;
  16 rows 1.257, 0.474 and 0.470; 6,656 x 19,968: 1 row 0.300, 0.263 and 0.194; 4 rows 0.513, 0.456 and 0.344; 16 rows 1.242, 0.518
  and 0.524. A card at its power limit gains less at one row than a card with room: compare kernels under steady load only.
  llama.cpp's own kernel in the same test program took 0.196 to 0.234 ms for that row, and its library 0.165 after a rest and 0.224 to
  0.232 under load: no faster than this.
- **Reads by words,** us a product of one row under steady load, 2-byte reads and words, matrices as rows x columns, one weight row a
  block and two at 2,048 columns, the same bits each time. In the lines marked * RTX 30 cards run the first figure; there the
  second is from a trial with words everywhere. None of the 66 pairs
  of type, shape and rows takes over 1 % longer by the rule on any of the four cards:

  | matrix | type | RTX 2070 SUPER | RTX 3060 (100 W) | RTX 3070 | RTX A4000 |
  | --- | --- | --- | --- | --- | --- |
  | 12,288 x 2,048 | Q3_K | 67.6, 47.2 | 86.6, 67.6 | 42.2, 33.4 | 55.1, 43.4 |
  | | Q4_K | 67.9, 36.3 | 69.2, 45.9 | 37.5, 36.7 | 43.4, 41.6 |
  | | Q5_K | 89.7, 43.7 | 96.7, 54.8 | 47.8, 44.2 | 60.5, 50.0 |
  | | Q6_K | 95.5, 58.6 | 100.9, 72.5 | 59.1, 52.8 | 68.5, 62.7 |
  | | IQ4_XS | 46.6, 35.4 | 63.2, 56.1 | 35.7, 35.0 | 42.0, 39.8 |
  | | Q8_0 * | 72.3, 65.7 | 81.7, 81.8 | 66.3, 66.2 | 73.7, 76.5 |
  | 17,408 x 5,120 | Q3_K | 216.6, 178.6 | 258.3, 224.1 | 119.0, 105.7 | 178.9, 155.7 |
  | | Q4_K | 210.2, 122.1 | 227.7, 156.1 | 123.2, 122.4 | 143.1, 141.0 |
  | | Q5_K | 285.0, 148.2 | 305.2, 188.1 | 156.3, 149.0 | 201.8, 171.2 |
  | | Q6_K * | 307.9, 203.7 | 326.5, 265.9 | 178.3, 182.7 | 216.6, 228.6 |
  | | IQ4_XS * | 137.1, 122.3 | 186.0, 201.6 | 116.7, 116.2 | 134.4, 134.6 |
  | | IQ3_XXS * | 173.1, 168.5 | 189.8, 217.3 | 94.5, 103.4 | 116.3, 129.3 |
  | 19,968 x 6,656 | IQ3_XXS * | 266.3, 255.9 | 288.1, 327.5 | 138.3, 154.4 | 184.9, 209.0 |
  | 5,120 x 17,408, two rows | Q4_K * | 238.5, 141.1 | 240.6, 192.6 | 124.1, 126.5 | 151.8, 163.5 |
  | | Q5_K * | 323.1, 169.0 | 306.4, 284.1 | 151.0, 185.7 | 189.9, 226.4 |
  | | Q6_K * | 333.7, 228.0 | 323.8, 335.9 | 181.2, 222.7 | 229.8, 273.7 |

  What the rule gives up on an RTX 3060 at 100 W, which the arithmetic holds back and not the memory: 20 % on Q4_K with 17,408 columns
  at two rows, 19 % on Q6_K with 5,120 at one. The bits are equal, so a timing at the start could choose there.
  A GTX 1080 has the same bits in all 45 cases of the kernel test, but no model takes these rows on a GTX card.

- **In the engine,** with the flag on, against the 16-bit rows of 37 and 39 that version 1.3 has: Muse GSQ-RCO-IQ3_S wholly on one
  RTX A4000 (140 W), context 16,896, FP16 keys and values, greedy, prompt read cold,
  128 tokens written, old new new old (e015549c706b, this commit's code before its comments were final, against efee8055de3d of 39's
  commit). Plain, ms a token: after 2,048 tokens 51.16 and 51.26 before, 45.50 and 45.54 with it (-11 %); after 8,192 tokens 51.71 and
  51.82 before, 46.16 and 46.23 with it (-11 %). With the drafter (`--spec 16`): after 2,048 tokens 26.50 and 27.10 before, 23.50 and
  23.65 with it (-12 %); after 8,192 tokens 28.74 and 29.02 before, 27.96 and 28.03 with it (-3 %). Reading unchanged (725 to 764 tok/s).
  llama.cpp b13708 on that card: 41 ms plain, 19.7 with its drafter at 2,048 tokens.
- **Output:** changes it, and for Muse by more than the limits allow at depth. 72 conversations of 1,000 to 32,500 tokens, 9,216
  rows, KL divergence to the BF16 model against the FP32 rows: 0.11574 against 0.11499, one-sided bound of the difference +0.00108
  (limit +0.002); first choice right 89.76 and 89.85 %, bound -0.22 points (limit -0.3); the 5 conversations of 16,000 tokens and
  more: +0.00092 and 0.00. That passed. The depth gate did not (29 Dec, Qwen4's form: against a run that writes every row
  exactly from the 64th token on, the released form with 8-bit rows minus the same with FP32 rows, 199 rows before each fifth of the
  depth, 995 rows a text, six texts, RTX A4000): after 16,000 tokens KLD +0.00106, bound +0.00203, first choice -0.40 points,
  bound -0.57, each of the six texts between -0.2 and -0.9; after 32,000 tokens +0.00034, bound +0.00068, first choice -0.18,
  bound -0.28. The first choice at 16,000 is outside the limit by its value, so the gate stopped there by the rule fixed
  beforehand, and the rows became `--row-inputs int8`, off by default. One row of 995 carried all of one text's KLD (the text
  goes on where the model would end its turn, and the exact run is near a tie there); a second reading with a row's KLD capped
  at 1 nat changes nothing in the verdict, which rests on the first choice. A drafted text is the plain one
  (`oldgpu_q8_rows_test`: rows and tile against the definition, 16 types, 1 to 64 rows, and every decoded weight against the CPU's
  decoder; RTX A4000, RTX 3070, RTX 2070 SUPER; NVFP4 on RTX 3070, RTX 2070 SUPER and GTX 1080).
- **The 27B** (UD-IQ3_XXS, two thirds of its bytes in these types), one RTX A4000 at 140 W, as above: plain 55.67 and 56.00 to
  43.79 and 43.83 ms a token after 2,048 tokens, 56.80 and 56.99 to 44.75 and 44.78 after 8,192. Its gate: bound +0.00018 and
  -0.09 points on 72 conversations, +0.00049 and 0.00 on the 5 of 16,000 tokens and more. Its depth gate failed on nine texts:
  after 16,000 tokens KLD +0.00078, bound +0.00139, first choice -0.34 points, bound -0.46; after 32,000 +0.00153, bound
  +0.00340, first choice -0.23, bound -0.37 ([figures](QWEN38_27B.md)).
- **RTX 20,** kernel alone on an RTX 2070 (17,408 x 5,120, 5,120 x 17,408, 5,120 x 5,120, 19,968 x 6,656, 6,656 x 19,968; two
  rounds after two uncounted ones): against FP32 rows the 8-bit rows gain 24 to 79 % at one row of Q4_K and Q5_K, lose 7 to 30 %
  at one row of Q3_K and Q6_K on four of the five shapes each, and lose 10 to 42 % at 8 rows for every type and shape. The
  whole 27B (UD-IQ3_XXS, mostly IQ3_XXS and Q2_K matrices) on an RTX 2080 Ti at its 250 W limit, 2,048 tokens read cold and 128
  written, int8 fp32 fp32 int8, two starts an arm (2e444dc3c7d3, driver 570): plain 25.9 tok/s with `int8` against 22.5 with FP32
  rows (+15 %), with the drafter 40.2 against 38.1 (+5.5 %). One prompt and one file; other quants were not measured there.
- **NVFP4** (`q8_fp4.cuh`). A group of 32 values is half a block: 16 bytes of E2M1 codes, which become twice their values through a
  table of 16 entries in two words, and two scales, a mantissa of four bits times a power of two. The unit is the smaller power
  and the factors are whole, so the sums are 40's integers; where the two powers lie further apart than 2^12 the smaller scale
  loses its bits below the unit (under 2^-15 of the group). The published file of Qwen3.8-27B has no such pair: of 760,217,600
  groups the widest lies 2^8 apart (4 groups), 97 % within a factor of 2. Kernel alone, one RTX A4000 at 138 W (1,355 MHz on average), us a
  product, the median of 41 passes over copies that miss the caches, FP32 rows of 15, chains, and 41's kernel: 17,408 x 5,120: 1
  row 179, 143 and 213; 2 rows 193, 145 and 221; 4 rows 240, 183 and 243; 5 rows 317, 244 and 221; 8 rows 351, 334 and 218; 16
  rows 690, 655 and 287. 5,120 x 17,408: 201, 150 and 205; 207, 168 and 212; 258, 173 and 224; 387, 205 and 220; 377, 303 and
  224; 681, 612 and 282. 10,240 x 5,120: 127, 85 and 129; 142, 87 and 135; 157, 111 and 140; 196, 135 and 135; 197, 193 and 135;
  421, 385 and 180. 1,024 x 5,120: 23.7, 10.9 and 22.6; 31.8, 11.1 and 22.9; 39.7, 14.5 and 24.0; 40.2, 16.4 and 23.3; 40.7,
  20.9 and 24.5; 47.6, 44.8 and 28.8. A row of chains reads 351 GB/s of packed weights at the first shape; the card's plain reads
  are 369. Against the FP32 product the 8-bit one differs by 0.0054 of its size (random weights and rows). Qwen3.8-27B's NVFP4
  pack takes it with `--row-inputs int8` ([its figures](QWEN38_27B.md)).
- **Gap:** GTX 10 could take the rows (byte dot products) and has no gate run. The 13 k/v matrices of a
  layer in Q8_0 keep their own FP32 kernel (1.2 ms a token).

### 41 A few written rows in one pass on the int8 tensor cores
- **What:** 40's windows of 3 to 16 rows at little more than one row's price, with 40's bits. A block of 128 threads takes 16
  weight rows, and the product has the weights as its 16 rows and 8 rows of activations as its columns, so a thread decodes the
  weights it multiplies and nothing is shared but the bytes: each warp copies the next span's 16 weight rows into its own two
  places in shared memory while it works on this one (`cp.async`), as llama.cpp's `mul_mat_q_few` does (ggml-cuda `mmq-few.cu`,
  b13708, MIT). The window's codes are written once more in the order a thread takes them (`Q8Codes::quarters`, one byte a value
  of room), so a span's activations are 8 wide loads a thread, issued while the span before settles: that halved the time of the
  first form, which read them as 32 single loads. Each warp works on its own quarter of 40's chains, so the float sums keep 40's
  order and the rows 40's bits: no gate.
- **When:** RTX 30 and newer (the copy needs sm_80), from a window that depends on the type and the matrix's shape
  (`few_from` in `q8_rows.cu`): 3 rows for Q2_K, Q3_K, Q5_K and Q6_K and for every type where the matrix has at least twice as
  many rows as columns; otherwise 4 for Q4_K and 5 for the grid types; Q8_0 and NVFP4 from 5 on every shape (their chains
  decode little and hold out to 4 rows, see 40's table for NVFP4); IQ1_S and IQ1_M from 11 (calculated from the
  times at 8 and 16 rows: no window of 9 to 12 rows is measured). Below that 40's chains, also where 40's tile would begin: on
  these cards the chains beat it up to 8 rows. RTX 20 keeps 40's tile.
- **Where:** `src/oldgpu/q8_block.cuh` (`row::q8_few_kernel`), `q8_rows.cu` (`few_from`).
- **The threshold's table,** RTX A4000 at 140 W, ms a product, chains against this kernel (job dense-few8; the card ran warm, so
  compare within a type). 17,408 x 5,120, 3 rows: IQ3_S 0.210 and 0.194, IQ4_XS 0.193 and 0.176, Q3_K 0.254 and 0.159, Q4_K
  0.220 and 0.180. 5,120 x 17,408 (long rows): IQ3_XXS 3 rows 0.165 and 0.202, 4 rows 0.183 and 0.208, 5 rows 0.228 and 0.205;
  Q4_K 0.176 and 0.203, 0.213 and 0.201, 0.238 and 0.203. 5,120 x 5,120: IQ3_XXS 0.054 and 0.072, 0.067 and 0.069, 0.077 and
  0.067; Q4_K 0.057 and 0.061, 0.071 and 0.066. IQ1_S at 17,408 x 5,120: 0.152 to 0.296 for 3 to 8 rows of chains against 0.362
  to 0.375, at 16 rows 0.402 against two launches of chains (0.59, calculated); IQ1_M the same. The kernel's IQ1 decoding is what
  costs: nothing was tried on it.
- **Kernel alone,** ms a product under steady load (32 products back to back, median of 9 batches), 40's chains or tile (the
  better) against this. RTX A4000 held at 140 W by its box (1,380 to 1,515 MHz in these blocks), 17,408 x 5,120: IQ3_S 4 rows
  0.218 and 0.176, 8 rows 0.307 and 0.180, 16 rows 0.315 and 0.271; IQ3_XXS 0.206 and 0.169, 0.291 and 0.176, 0.300 and 0.257;
  IQ4_XS 0.206 and 0.175, 0.269 and 0.184, 0.277 and 0.234; Q4_K 0.229 and 0.182, 0.367 and 0.189, 0.376 and 0.252; Q6_K 0.289
  and 0.253, 0.336 and 0.259, 0.346 and 0.314. 19,968 x 6,656, IQ3_S: 0.347 and 0.268, 0.453 and 0.278, 0.467 and 0.364.
  12,288 x 2,048, Q4_K: 0.082 and 0.055, 0.110 and 0.055, 0.110 and 0.077. 2,048 x 4,096, Q4_K: 0.024 and 0.017, 0.039 and 0.018,
  0.053 and 0.026. One row costs 0.127 (IQ3_S) and 0.143 (Q4_K) at the first shape, so 8 rows are 1.4 and 1.3 rows' time.
  Q8_0 from 5 rows: RTX A4000, chains and this at 3, 4 and 8 rows, 12,288 x 2,048: 0.076 and 0.089, 0.078 and 0.089, 0.132
  (tile 0.109) and 0.090; 8,192 x 2,048: 0.053 and 0.062, 0.054 and 0.062, 0.089 (0.075) and 0.062; 2,048 x 4,096: 0.030 and
  0.034, 0.032 and 0.034, 0.038 (0.046) and 0.034; Q5_K at the same shapes is faster from 3 (0.080 and 0.065, 0.054 and 0.046,
  0.027 and 0.023).
  Beside llama.cpp b13708's kernels (`mul_mat_q_few`), both held busy at 138 W in one job (the card's clock 1,260 to 1,290 MHz
  under theirs, 1,284 to 1,381 under ours), 17,408 x 5,120, ours and theirs at 1, 2, 4, 8 and 16 rows: IQ3_S 0.132 and 0.142
  to 0.158, 0.186 and 0.156 to 0.169, 0.181 and 0.205 to 0.211, 0.189 and 0.173 to 0.175, 0.280 and 0.199 to 0.205; Q4_K 0.143
  and 0.145, 0.168 to 0.177 and 0.154, 0.185 and 0.156, 0.192 and 0.158, 0.252 and 0.179. Their bench as first run (64 products,
  then a new case: the card at 92 to 110 W and 1,526 to 1,900 MHz) gave IQ3_S 0.141 and Q4_K 0.156 at 8 rows: IQ3_S follows the
  clock, Q4_K does not in either engine.
  RTX 3070, 17,408 x 5,120: IQ3_S 0.172 and 0.134, 0.248 and 0.137, 0.253 and 0.213; Q4_K 0.172 and 0.133, 0.291 and 0.139,
  0.300 and 0.189.
- **Output:** the same bits (`oldgpu_q8_rows_test`: 15 types, 1 to 64 rows, each way against the definition and every decoded
  weight against the CPU's decoder; RTX A4000, RTX 3070).
- **Gap:** behind llama.cpp's kernel at 8 rows of Q4_K by 22 %, at 2 rows by 10 to 19 % and at 16 rows by 40 %; ahead at 1 row
  and at 4 rows of IQ3_S. Q4_K is bound by how the weights are brought in, IQ3_S by arithmetic: with nothing calculated the pass
  takes 0.169 ms for Q4_K, more than their whole product (0.158), and 0.135 for IQ3_S; sums and reads add 0.023 and 0.056. What
  was tried against it is under "Tried, no gain". The second group of 8 rows costs half a pass more where llama.cpp's costs a
  tenth. At 5,120 x 17,408 (long rows, few of them) 3 and 4 rows of the IQ types are 3 to 15 % slower than the chains on the RTX
  A4000 and faster from 5; Q4_K and Q6_K from 4. No form for RTX 20.

### 42 Q3_K's prompt tile in the layout of Q8_0
- **What:** a Q3_K value is d sc (q - 4) with sc in -32 to 31 and q in 0 to 7, so sc (4 - q) is a byte, exactly. The loader
  stores that byte and the tile is Q8_0's: one product a group of 32 values where the type's own layout took two, with a float
  scale a block. From llama.cpp ca6e2e460 (ggml-cuda `mmq-load-tiles.cuh`, MIT).
- **When:** every prompt product of a Q3_K matrix on the int8 tensor cores and on the byte dots of GTX 10, Tesla P100 and
  V100, where a dot of 32 bytes with one scale replaces two of 16. Up to v0.10.0-tegel.3 the cards without tensor cores kept
  the type's own layout. GTX 16 keeps it still (`MMQ_Q3_K_LAYOUT` in `mmq_config.cuh`), until one has run the byte tile:
  nothing ships for a card family that never ran it.
- **Where:** `src/prefill/mmq/mmq_load_tiles.cuh`, `mmq_config.cuh`, `mmq.cuh`, `mmq_dp4a.cuh`.
- **Kernel alone,** 512 rows, RTX A4000 at 140 W, base and this, twice each (`oldgpu_types_bench`): 17,408 x 5,120 2.303 and
  2.308 to 2.001 and 2.009 ms; 19,968 x 6,656 3.242 and 3.328 to 2.66 and 2.91 ms. On byte dots, GTX 1080 at 180 W, 19,968 x
  6,656, own layout, this, this, own layout: 12.953 and 12.956 to 9.703 and 9.704 ms (1.33 times as fast). Muse Glimmer 1.5
  GSQ-RCO-IQ3_S there (15 % of its weights are Q3_K; PCIe 3.0 x8, 26 of 52 MLPs in host memory, 2,048 tokens cold, context
  16,896, no drafting; two reads each): 9.98 and 10.02 s to 9.40 and 9.45 s (+6.1 %).
- **Output:** the integers are the same and the float scale is applied once a block instead of twice, so the bits change and
  the distance to the FP32 rows does not (5.348e-3 of a row before and after on the A4000, 5.356e-3 before and after on the
  GTX 1080: the bench's random weights and random inputs, not a model's). The reason holds for any weights: every product of
  a byte and an activation code is the same integer, and only the float scale moves, from once per 16 values to once per 32.
  Against the exact product (activations that their 8-bit codes hold exactly, the 72 launch shapes of
  `prefill_mmq_tiles_test`, 768 inputs a row, RTX 2070 SUPER) the byte tile lies 9.01e-8 of a row away and the type's own
  layout 9.05e-8.
  The 27B's gate with this, 30 and the more types of 40 together: [figures](QWEN38_27B.md). Byte tile against own layout,
  both against BF16, bounds one-sided at 95 %: Qwen4 GSQ-RCO-Q3_K on 136 conversations (17,408 rows) KLD 0.11307 against
  0.11332, difference -0.00025, at most +0.00094, first choice 91.95 against 91.88 %, at least -0.09 points; its five
  conversations of 16,000 tokens and more alone (640 rows) could not decide (+0.0026, at most +0.0053). Muse Glimmer 1.5
  GSQ-RCO-IQ3_S on 72 conversations +0.00003, at most +0.00038, first choice +0.16 points, at least +0.02; every reply row
  from 16,000 tokens on of its five long ones (5,656 rows) -0.00043, at most +0.00008, first choice +0.16 points, at least
  +0.02.
  On the cards without tensor cores the bits of a prompt with Q3_K matrices changed with this layout, to the RTX cards' in
  the kernel test (GTX 1080 and RTX 2070: 0edaac58 for the bench's chunk). GTX 16 keeps its bits (a GTX 1660 Ti gave the
  same as before), and so differs from GTX 10 for a pack with Q3_K matrices.
- **Q2_K, IQ2_XS and IQ2_S as bytes, `--prompt-weights bytes` (off unless asked for):** llama.cpp has the same step for these
  three (f863e4313, 18e1bd7e5, 9a618ae3f; ggml-cuda `mmq-load-tiles.cuh`, MIT), and there it is not exact. Q2_K: every 32
  values get a scale that is a power of two, under which the largest lands in 64 to 127, and each of the four values a group
  of 16 can take is rounded to a byte. IQ2_XS and IQ2_S: the two groups of 16 share the larger one's scale; that group holds
  16, 50 and 86 exactly, the other one those times the ratio of the two scales, rounded. Adapted: the loaders' arithmetic is
  llama.cpp's, the tile types and the switch are ours. The three forms are tile types of their own (`MMQ_TYPE_*_BYTES`,
  `mmq_common.cuh`), so a build holds both and `prefill::mmq` picks by the flag, for every model and for experts as for dense
  matrices; they run on the byte dots of GTX 10 and GTX 16 as well. Written tokens and a dense model's layers in host
  memory keep the exact weights. The CPU's products of prompt experts (`prompt_host`) repeat the exact tiles only, so while
  the flag is on they do not cover IQ2_XS and IQ2_S and the card keeps those experts: a prompt's result does not hang on the
  CPU's share.
  Kernel alone, 19,968 x 6,656, 512 rows, exact to bytes (`oldgpu_types_bench`, old, new, new, old): GTX 1080 at 180 W Q2_K
  18.2 and 18.4 to 8.9 and 9.0 ms, IQ2_XS 13.3 and 13.4 to 9.4, IQ2_S 13.5 to 9.4; RTX 2070 Q2_K 7.56 to 4.15, IQ2_XS 6.41 to
  4.81, IQ2_S 6.37 to 5.19 (one exact run); RTX A4000 at 140 W Q2_K 3.86 to 2.68, IQ2_XS 3.36 to 2.84, IQ2_S 3.36 to 2.82.
  Muse Glimmer 1.5 (GSQ-RCO-IQ3_S: 17 % of the weights in these types) on the RTX A4000, cold reads, 16-bit K/V, no drafting,
  exact, bytes, bytes, exact: 2,048 tokens 2,702 and 2,677 to 2,572 and 2,565 ms (+4.7 %); 8,192 tokens 10,885 and 10,958 to
  10,471 and 10,488 ms (+4.2 %); 16,384 tokens 22,388 to 21,486 and 21,504 ms (+4.2 %, one exact read).
  The same model on the GTX 1080 (PCIe 3.0 x8, 24 of its 52 MLPs in host memory, which stay exact; 2,048 tokens, cold,
  context 4,096; exact, bytes, bytes, exact): 9.88 and 9.98 s to 9.12 and 9.17 s (+8.6 %).
  Output: it changes. On Muse's own weights (the first 4.2 million of three matrices a type) the weights move by 0.73 to
  0.75 % of their size for Q2_K, 0.51 to 0.52 % for IQ2_S and 0.52 to 0.55 % for IQ2_XS (root mean square), a single weight
  by up to 0.8 to 1.0 % of its block's largest, and about one block in nine of IQ2_XS and IQ2_S stays as it was. A chunk's
  rows lie 1.34 to 1.38 times as far from the FP32 rows (random weights: Q2_K 6.04e-3 to 8.10e-3 of a row).
  The price, Muse Glimmer 1.5 on an RTX A4000, written rows after a cold read with the flag minus the same without it, both
  against a run that writes every row (six texts of 995 rows; bound = 1.645 standard errors over the texts): after 16,000
  tokens KLD -0.00005 (upper bound +0.00011) and first choice -0.15 points (lower bound -0.25); after 32,000 tokens -0.00005
  (-0.00001) and -0.08 points (-0.20). So the KLD is level and a few first choices are lost: five of the six texts are below
  zero at 16,000. That is inside the limits of our gate (+0.002 and -0.3 points) and not inside those of its early pass on six
  texts, and the three other texts were not run, so the gate is undecided and the flag stays off unless asked for.
  Conversations have not been measured. Qwen4's UD-IQ4_XS file has none of the three types; Flash-Next's GSQ-RCO-IQ3_XXS has IQ2_XS or IQ2_S as
  gate and up of 20 of its 48 layers' experts.
  Test: `prefill_mmq_tiles_test` runs the three once more as bytes, against llama.cpp's arithmetic written again on the host:
  every launch shape, and weight by weight for 6,144 blocks of 32 a type.
- **Q2_K's tile on GTX 10 and P100:** a block there has 48 KiB of shared memory, and the tile's 128 weight rows took 51,200
  bytes: 100 ints a row, of which 32 were kept for the scales and 16 used (a scale and a minimum per 16 values). At 84 ints a
  row they take 43,008 and the tile fits with up to 32 rows of activations, so a prompt chunk of Q2_K is an integer product
  there too, where it was FP32 rows. Same layout on every card, same results. Kernel alone, 17,408 x 5,120, a chunk of 512
  rows, GTX 1080 at 180 W: 1.3 to 3.5 and 3.7 x 10^12 products a second (Q3_K beside it 5.3). RTX 2070, before, after, before,
  after, as a share of Q3_K's rate in the same run (the card's rate moved between runs): 0.53, 0.59, 0.52, 0.53. Q2_K is 6.7 %
  of the weights of Muse Glimmer's GSQ-RCO-IQ3_S pack and 2.1 % of the 27B's UD-IQ3_XXS: by these rates 26 % and 10 % of the
  matrices' time of a prompt on a GTX 10 before, 20 % and 8 % less after (calculated for a card that holds the model). A read
  of Muse Glimmer on the GTX 1080 (PCIe 3.0 x8, 24 of its 52 MLPs in host memory, 2,048 tokens, cold, context 4,096, no
  drafting; before, after, after, before): 11.55 and 11.51 s to 9.83 and 9.90 s, 178 to 207 tok/s.
  Output: on GTX 10 and P100 these matrices now round their activations to 8 bits as on every other card, and the kernel
  test's chunks have the RTX cards' bits (GTX 1080, RTX 2070, RTX 3070).

### 43 A chunk's rows rounded once for its experts
- **What:** each row of a chunk goes to eight experts or more, and every launch gathered its rows in FP32 and rounded them again. Now all of a
  chunk's rows are rounded once, while the host reads the routes, and a launch gathers the codes. The outputs then join the rows' sums in the
  card's memory, a pass over all rows for each sum: a chunk of 8,192 rows takes three sums of 24,576 outputs, not four of 20,480 (34 MB more), and
  the first of them applies the shared expert's gate, which had a pass of its own.
- **When:** Qwen4 and Flash-Next, chunks of over 64 tokens whose gate, up and down take one kind of codes (`rounded_alike()`); others round
  in each launch as before.
- **Output:** the same bits.
- **Origin:** Basalt gathers rows from codes made once in its peer cards' share and in ERNIE's prompt path (`gather_q8`); written new for these launches.
- **Where:** `rounds_once()`, `kItemsPerLongSum` and `fill_sums()` in Qwen4's runtime, `PromptExpertsArgs::rounded`, `RoutedAddArgs::gate`.
- **Measured,** Qwen4 UD-IQ4_XS, RTX 3070, 8,192 tokens, read in tok/s, two arms each: 3,996 and 3,989 before, 4,075 and 4,057 rounded once, 4,111
  and 4,101 with three sums (trial build). Two sums brought 4,130 and 4,127 for 168 MB more: not taken. All of the same-bit
  parts together (this one, 33's pairs, 31's tiles), cold processes, before and after, writing the same in all. RTX 3070, two each (e62e794c7 against
  ab6fe2ca8): 3,947 and 3,933 to 4,067 and 4,046 at 8,192 tokens (+3.0 %), 3,754 and 3,772 to 3,882 and 3,906 at 16,384 (+3.5 %). With an RTX 2070
  SUPER beside it, layers split, 8,192 tokens: 4,604 to 4,724 and 4,721 (+2.6 %; a second run before had other expert places and read 4,447). RTX 3060
  at 100 W, four each (b9dbe03a7): 2,369 to 2,439 (+2.9 %) and 2,256 to 2,322 (+3.0 %).
- **The first launch before the sums' tables (Qwen4, Flash-Next):** when a layer's routes arrive, the host sorts the rows by expert, plans the
  launches and writes their tables, counts the uses for the tier and writes the tables of the sums. No launch reads the last two: the counts
  are needed before the first expert takes a place, the tables before the first sum. A long chunk does each of them there, beside the launches
  already under way. In the same trace of 28 December as in 5 (RTX 3070, 8,192 tokens; not repeated) the card waited 441 us a layer for the host at this point; the
  rounding above has since filled a part of that. Not where a second card or the CPU computes some of the layer's experts, as the counts decide
  which. Same bits and the same places. Where: `uses_due` and `sums_due` in Qwen4's runtime. Speed: measured only together with two
  other changes, see 47. Basalt-Ampere has no such wait, as it groups a chunk's rows by expert on the card (`moe_fused.cu`).
- **The shared experts (NemoChonk, Nemotron, Inkling):** `RowExperts` rounded a row for every pair it is in, eight times a visit for
  Inkling. A side with at least two pairs a row now names the rows (`Launch::rows` in `src/oldgpu/expert_product.hpp`), the product
  rounds them once a layer, and a launch copies its pairs' rows from there. A first product on FP16 rows and an up product of another
  layout than the gate's round a pair at a time as before. The rows take 22.5 MiB for 8,192 rows of 2,304 values (padded to 2,560,
  with a scale for every 32), in the memory a long read borrows with its other buffers. Same bits: `oldgpu_kernels_test` runs every
  kind of expert both ways, 134 kinds on an RTX 2070 and 124 on a GTX 1080.
  Measured, Inkling 2 Mini IQ4_NL, 8,191 tokens cold and 128 written, context 36,864, 478574206 against dfcc61bec, old new new old,
  read in ms. RTX 3070 alone (PCIe 4.0 x8), two tickets: 3,701, 3,678, 3,597, 3,701 and 3,831, 3,611, 3,696, 3,708, the new runs'
  mean 3,646 against 3,735 (2.4 %; 1.6 % without the 3,831). RTX 2070 (175 W, PCIe 3.0 x16): 6,077 and 6,084 against 6,139 (1 %; the
  first run, 6,380, left out). GTX 1080 (PCIe 3.0 x8): 13,801 and 13,822 beside 13,877, 13,941, 13,828 and 13,820, not slower. The
  same logits and text in every run. Nemotron Cascade 3 on an RTX 2070 SUPER alone, 8,000 tokens cold, four runs each: 3,527 before and
  3,509 ms after, level. NemoChonk there, three runs each: 11,096 and 11,147 ms, with 12 % between runs of one program (part of its
  experts comes from the SSD on one card): not decided. The same bits for both.

- **A sparse layer's input (Qwen4, Flash-Next):** queries, keys, values and both index products read the same rows, and each rounded them. A
  product now uses the rounding of the one before it where both formats take one layout of codes (`LinearArgs::before`), on every card. Same bits.
  Five Q8_0 products of 2,048 rows, kernels alone, us: RTX 3070 807 to 596, RTX 2070 SUPER 1,074 to 840, GTX 1080 2,448 to 2,081 (53289d67a).

### 50 A chunk's experts in one kernel to their hidden values, and in fewer launches
- **What:** six changes to a long chunk's experts and to what follows them, all with the same bits.
  1. **One kernel from the chunk's codes to those of the hidden values.** A launch of experts gathered its rows' codes, wrote the gate and up values
     in FP32, and a third kernel formed SiLU(gate) times up and rounded it for the down product. Now a tile takes 64 gate rows and the 64 up rows of
     the same hidden values, reads the chunk's codes where they lie, and turns its own sums into the down product's codes in shared memory.
  2. **An expert's last rows in a small tile.** Experts seldom have a multiple of 128 rows, and the last tile computed all 128. It now takes 32 or 64
     where that is enough; on sm_75 only 64, as the 32 rows made full tiles slower there. This is in every product reached through a pointer an
     expert, so the other models have it too. Measured on an RTX 2070 SUPER, 8,192-token cold reads, 32 written, before and after (A B B A):
     Gemma 4 26B A4B 3,798 and 3,798 to 3,749 and 3,789 ms of prompt and 455 and 456 to 455 and 458 ms of writing; Inkling 2 Mini IQ4_NL
     4,870 and 4,818 to 4,719 and 4,732 ms and 795 and 802 to 798 and 801 ms; the same text from both.
  3. **Up to 8,192 rows and 256 experts a launch,** not 4,096 and 32, where 1 runs: the FP32 gate and up values, which took the room, are gone.
  4. **Experts that have landed share a launch.** Each part of an upload began a launch, also when it was on the card already.
  5. **The last sum joins the next read.** The kernel that norms the residual for the next layer adds the chunk's last sum of experts itself. Not
     before the n-gram rows, at the card's last layer or at a hand-over to another card.
  6. **A layer writes the residual once.** The attention half's read keeps the residual in registers and leaves only the output it added (a quarter
     of the bytes) behind the last sum's outputs; the experts' half adds both and writes. Chunks of 513 to 2,730 rows borrow up to 22 MB more for it while the prompt is read (17 MB for
     the 2,048 of two cards); longer ones have the place when the last sum leaves it: 3,073 to 5,461 and 6,145 to 8,192 rows. Others write twice.
- **When:** Qwen4 and Flash-Next, chunks of over 64 tokens whose rows are rounded once (43). 1 needs int8 tensor cores (RTX) and gate and up rows of
  one type; 3 comes with it. Mixed types, MXFP8 and types with scales behind an expert keep the three launches, of up to 4,096 rows. 5 and 6 run on every card.
- **Output:** the same bits. `prefill_mmq_pair_test` compares 1 with the three launches, 21 types and three layouts, experts of 0 to 1,576 rows, and the
  SiLU for all 2^32 gates. States, K/V, logits and ids of whole reads of 65 to 32,000 tokens, with 16-bit and INT8 K/V, both drafters, two cards and two
  chats (`qwen4exp_unread_test`), are those of the program before on an RTX 3070, an RTX 2070 SUPER (16-bit K/V alone), both, and a GTX 1080
  (no drafter, one chat).
- **Origin:** the order of the gate and up rows, the SwiGLU at the tile's end and the empty rows left out are ideas of Basalt's fused kernel
  (d9915bbc8), which Basalt-Ampere runs on Ampere cards (`fused::v2_kernel`, read at bb67667a2, v0.12.0-ampere.3, MIT). Written new for the int8 tensor
  cores' tiles and today's bits. 3 to 6 are Tegel's own.
- **Where:** `src/prefill/mmq/mmq_pair.cuh`, `mmq_least_rows()` and `mmq_expert_of_slot()` in `mmq.cuh`; `plan_calls()`, `pending_sum_` and `SumWrite` in
  Qwen4's runtime, `HcReadArgs::sum`, `kept` and `bo_kept`.
- **Measured, kernels alone,** IQ4_XS and Q4_K experts, all of a launch's work, us, before and after 1 and 2: 8,192 rows in 28 experts RTX 3070 1,283 to
  1,050, RTX 2070 SUPER 1,869 to 1,663; 4,096 in 14 669 to 570 and 951 to 824. One launch of 8,192 rows against three (3 and 4): 1,148 to 1,050 and 1,790 to
  1,653. 5 with 2,048 rows: 1,289 to 1,239 and 1,857 to 1,769. 6, a layer's two reads: 2,347 to 2,216 and 3,445 to 3,327.
- **Measured, whole reads,** with the shared rounding of 43, 53289d67a against 9381a15cc, old new new old, UD-IQ4_XS, 16-bit K/V, cold, no drafter,
  context 36,864 (GTX 1080 32,768), the same text read again behind other texts, tok/s:

  | tokens | RTX 3070 | RTX 3070 and RTX 2070 SUPER, split | GTX 1080 (PCIe 3.0 x8) |
  |---|---|---|---|
  | 4,096 | 3,917 and 3,908 to 4,004 and 4,000 (+2.3 %) | 4,655 and 4,645 to 4,826 and 4,811 (+3.6 %) | 1,204 and 1,201 to 1,212 and 1,210 (+0.7 %) |
  | 16,384 | 4,622 and 4,620 to 4,985 and 4,985 (+7.9 %) | 5,907 and 5,912 to 6,110 and 6,133 (+3.6 %) | 1,134 and 1,133 to 1,143 and 1,143 (+0.8 %) |
  | 32,000 | 4,457 and 4,457 to 4,794 and 4,789 (+7.5 %) | 6,003 and 5,995 to 6,189 and 6,195 (+3.2 %) | 1,079 and 1,078 to 1,087 and 1,088 (+0.8 %) |

  A change of subject, 8,192 tokens: RTX 3070 4,704 and 4,710 to 5,082 and 5,082 (+8.0 %). Writing 128 tokens after them took as long as before.
  Experts on the card, before and after: 3,003 and 3,001 on the RTX 3070, 7,240 and 7,239 on both (likely the larger program and tables; not looked at).
  The GTX 1080's program was built from the same engine source before it was committed.
- **What is left:** in a traced read of 16,384 tokens on the RTX 3070 routing, gate and sum fell from 0.0199 to 0.0092 ms a token, the experts' products
  (the hidden values now counted with them) from 0.0463 to 0.0414, and the launches from 18,292 to 12,359. The time without any kernel rose from 0.0041 to
  0.0112 ms: the card now waits more often, most likely for experts on their way over the link (not looked at). 4,096 tokens gain less, as the experts
  off the card cross the link once a chunk however long it is.

### 44 Experts of a few tokens in several queues
- **What:** the launches of a written token's or a draft window's experts are short of blocks, and in one queue (a CUDA stream) each waits for the
  one before to end. Launches that need nothing of each other now go into queues of their own, and the card works on several at once: the shared
  expert beside the routed ones, and the experts that 4, 2 and 1 tokens share each with their two products in a queue. Events tie them to the
  main queue: the shared expert starts when the router is done, and the next launch of the main queue waits for all of them.
- **When** (`--side-queues auto`, the default): a queue for each length of run on RTX 30 and GTX 10 cards, for types whose runs need a
  launch each (IQ4, K types, Q8_0, FP); IQ1 to IQ3 have one launch for all lengths (15). The shared expert beside on RTX cards only, on RTX 20
  for a single token alone, and not for a single token whose experts are IQ1 to IQ3. GTX 16 has not been measured and does neither. `on` and `off` set both by hand.
- **Not** the big dense products or the hyper-connections: such a launch fills the card or its memory link alone.
- **Where:** `src/oldgpu/side_queues.hpp`, the choice in its `side_use()`; `row_experts()` takes the queues as an argument; `run_row_moe()` in
  Qwen4's runtime.
- **RTX 20 and 30,** Qwen4-35B-A3B-UD-IQ4_XS, 384 tokens written, order base new new base, equal texts, means in tok/s; windows with every draft
  right after 2,000 tokens, the block drafter after 1,500. Base ab6fe2ca8:

  | | RTX A4000, 140 W | RTX 3060, 100 W, 54 % of the experts in VRAM |
  |---|---|---|
  | plain | 79.8 to 82.5 | 66.5 to 68.0 |
  | windows of 2 | 128.4 to 135.9 | 99.6 to 102.8 |
  | windows of 4 | 178.7 to 188.4 | 135.5 to 140.2 |
  | windows of 8 | 230.3 to 240.2 | 166.0 to 169.9 |
  | drafter: code | 132.8 to 139.2 | 102.6 to 106.2 |
  | drafter: chat | 91.4 to 95.6 | 72.9 to 75.2 |
  | drafter: documentation | 169.8 to 177.9 | 127.9 to 132.0 |
  | drafter: a novel | 85.5 to 89.4 | 69.0 to 71.0 |

- **GTX 1080** (PCIe x8), the same file, 300 tokens, the arms of one program in turn, there and back, equal texts, tok/s:

  | | all in one queue | queues for the runs | the shared expert beside too | the shared expert in its queue, the experts wait for it |
  |---|---|---|---|---|
  | plain | 47.4, 47.4 | (no runs) | 45.2 | 44.6, 44.6 |
  | drafter: prose | 59.9, 60.0 | 60.9, 61.1 | | 58.1 |
  | drafter: code | 42.8, 42.9 | 43.3, 43.4 | | 41.5 |

  Tying the queues with all work left in one cost nothing (45.88 and 45.85 against 45.92 and 45.86). So it is the launch into a second queue that
  costs there, about 30 us a layer, and not two kernels at once. Why is not known. Leaving the shared expert in the main queue only where the CPU had
  computed experts of that layer the last time still lost 1.7 %.
  A bench of the kernels alone does not show this: with the queues always full the shared expert beside is faster there too (119.1 to 112.7 us a
  layer at one row, IQ4_XS and Q4_K). `auto` against `off` in the order off auto auto off: plain 47.42 and 47.53 to 47.47 and 47.52, prose 59.96
  and 60.19 to 61.00 and 61.14, code 42.89 and 43.02 to 43.34 and 43.40.
- **Output:** same bits (97 tokens' logits, plain and in windows of 2, 4 and 8 rows).
- **RTX 3070 and two RTX 20,** the same file, prompts of 60 to 781 tokens, 256 written, `off` against the queues, 4 to 8 runs a side in turned
  order, equal texts, means in tok/s; the last line is the mean gain of neighbouring starts with the drafter and its 95 % bounds:

  | | RTX 3070 | RTX 2070 SUPER | RTX 2070, 175 W |
  |---|---|---|---|
  | plain: code | 86.8 to 87.0 | 77.0 to 78.4 | 72.0 to 72.9 |
  | plain: prose | 94.1 to 95.7 | 83.2 to 85.1 | 75.6 to 77.3 |
  | drafter: code | 131.9 to 135.2 | 114.5 to 115.1 | 105.1 to 104.9 |
  | drafter: a copy | 164.4 to 161.8 | 138.2 to 136.4 | 124.7 to 123.1 |
  | drafter, pairs | | -0.4 % (-1.3 to +0.5) | -0.7 % (-3.9 to +2.5) |

  So on RTX 20 a draft window keeps to one queue. Steps timed at the start, all experts on the card, had promised 4 % there and 6 % on the RTX 3070.
- **Gemma 4:** the dense MLP of a layer in a queue beside its router and experts (`Stage::forward()` in `src/models/gemma4/oldgpu`). Its `auto`
  is not by the kind of card: where every expert is on a card, 24 different tokens are written in both ways at the start, each at the same
  position, and the side queue stays if it gains 1 % step by step (`time_side_ways()` in `src/oldgpu/side_ways.hpp`, for any model: ways by
  name, one, beside, beside, one, the median of the differences, the 90th percentile in the start line; the steps are not counted by the
  experts' tier). With experts in RAM it does not time: such tokens used 37 % of their experts off the card where texts used 5 to 9 % (RTX
  2070), and the timing said -3 % where 500 to 624 written tokens were 2.8 and 3.2 % faster with the queue; there the two
  ways take turns on the replies' own tokens and the medians of 128 or 256 steps a way decide, against the way measured on cards of that kind, which stays unless overturned by a margin (`SideTrial` and `SideSteps` in
  `src/oldgpu/side_ways.hpp`, run by the shared driver; [GEMMA4.md](GEMMA4.md)). A trial ends after 512 steps of its own kind at the latest, whatever
  share of them was clean, so no more than 256 of them run the slower way. Its kind is single written rows, or for Qwen3.6 windows of the full
  width, which have a trial of their own; a narrower window counts for neither, so in a drafted chat the windows' trial can stay open for long. 26B A4B UD-IQ2_XXS, 128
  tokens written after 2,048 / 8,192 / 16,384, same texts: RTX A4000 78.1 / 74.7 / 70.9 to 80.9 / 77.3 / 73.2 tok/s, RTX 3060 67.9 / 64.0 / 60.0
  to 70.5 / 66.2 / 62.2 (means of two; [GEMMA4.md](GEMMA4.md)). A bench of the kernels alone had the MLP beside the experts slower at one row on
  the RTX 3060 (187 against 165 us); in the engine, beside the router too, it gains there.
- **Qwen3.6-35B-A3B:** the shared expert of a layer (three dense products) in a queue beside the routed experts, behind the router
  (`Stage::routed()` in `src/models/qwen35/oldgpu`), for a single written row and for a window of up to 4, each chosen by the same timing at the
  start. UD-IQ2_M, 128 tokens written after 2,048 / 8,192 / 16,384, same texts in every load. RTX 3060 at 100 W, loads `auto`, `off`,
  `off`, `auto` (the code of `ebe2b05dd`): 83.5 / 82.5 / 78.8 tok/s with `off`, 86.0 and 87.8 / 85.0 and 86.7 / 81.1 and 82.8 with `auto`
  (the first `auto` load was the first of the job), 87.8 / 86.9 / 82.8 with `on`; with windows of up to 4, 128.4 / 128.2 / 107.6 to
  133.7 and 133.9 / 130.4 and 131.9 / 111.0 and 108.3. Its timing: a single row 11.3 ms in one queue, 10.7 beside; a window of 4, 20.3
  against 19.4. With experts in RAM `auto` runs the trial on a reply's own tokens (above), from `feed()`. A step in which an expert takes a place on the card counts here, unlike for Gemma 4: 535 of 700 written steps brought one (RTX 2070), and when such steps counted for neither way the trial did not end in 700 tokens. With every step but those of K/V growth taken, five starts decided at the first check, +4.2 to +6.0 % +- 0.8 to 0.9 (`e9b7f0dd4`). What the trial must overturn comes from texts: RTX 2070
  (47 % of the experts in RAM, 600 tokens written behind 2,048, loads off, on, on, off after two that do not count, `2e4268d8c`) 10.97 and
  10.97 ms a token with `off`, 10.35 and 10.36 with `on` (5.6 %); with windows of up to 4, 7.19 and 7.61 against 7.01 and 7.30 (3.3 %, and
  3.8 % in an earlier series), so on one RTX 20 card the queue is the way kept; GTX 1080: `on` 51.7 / 51.2 / 49.0 against `off` 51.7 / 50.8 / 48.9 tok/s, under
  1 %, so there one queue is, and so it is for everything not measured: RTX 30 and GTX 16 cards and two cards with experts in RAM ([QWEN36_35B.md](QWEN36_35B.md#flags)).
- **Gap:** the trial on a reply's own tokens has decided on RTX 20 cards only, for single rows (Gemma 4, Qwen3.6-35B-A3B), and the start timing is still there for cards that hold every expert. No figure for Gemma 4 in windows with experts in RAM or on GTX cards, and none for two cards yet. Models on `RowExperts` could pass the queues to `row_experts()` too.

### 16 Recurrence beside the next products
- **What:** a recurrence has few threads and long waits. On a second stream the next piece's products fill the card.
- **When:** the model has a recurrent layer, and a trace shows the card nearly idle in it.
- **Where:** `gdp_pieces()` in `src/models/mistral5/oldgpu/stage.cpp` (ab4d0d320): it was 489 of 4,171 ms of a chunk there. Its gain alone was not
  measured. Same bits.
- **Gap:** trace first. Nemotron's scan is a small part of a written token; its part of a chunk is unknown, as it is for Q4, FN and 27B.

### 45 The experts' sum of a few rows over several blocks
- **What:** the kernel that adds a row's experts by their weights had one block a row, whose 256 threads went round the row's 2,048 or
  2,304 values, eight sources each. Up to 4 rows, a row now has a block for every 256 values (`combine_grid` in `src/oldgpu/routing.cu`).
- **Measured,** RTX 3060, a queue of launches, old and new in mixed turns, d1eb7f9b0: 1 / 2 / 4 rows 5.50 / 5.50 / 5.62 us to
  2.68 / 2.87 / 3.70 with the gated sum (Qwen3.6-35B-A3B, width 2,048), 4.56 / 4.54 / 4.62 to 2.46 / 2.71 / 3.62 ungated at width 2,304
  (Inkling 2 Mini). With 8 rows the spread grid was slower (5.63 to 6.99 us) and with 16 three times slower, so more rows keep one block
  a row. What it brings in a written token of a model has not been timed yet.
- **A prompt's rows too:** a thread adds four neighbouring values from one read of 16 bytes (`combine_kernel`, for widths that are a multiple of 4).
  Gemma 4 on a GTX 1080, a trace of 8,192 tokens read: 49 to 12 us a token. The kernel is shared by every model with experts; no other was timed.
- **Output:** same bits; every value's sum keeps its order.

### 46 Written tokens with inputs in 16 bits
- **What:** `--row-inputs int16`, Qwen4-35B-A3B's default where every card of the run is an RTX 30. **It changes output** a little: some replies
  are worded differently. `--row-inputs fp32` is the way back. Without it the large products of written tokens and draft windows read their inputs in FP32:
  every weight becomes a float, is multiplied and added. With this option 32 neighbouring inputs share a step, a 32,639th of their largest, and
  are whole numbers of 16 bits. Byte dot products (tensor cores for the wider windows on RTX 30) then add a group's weights
  times inputs up exactly, and one float step follows per group. A product moves by about 5e-5 of its size; the 8 bits of 40 move one by 5e-3.
- **Which products:** the layers' matrices with 2,048 outputs or more and up to 8,192 inputs, the output matrix, and the routed experts, in 15 types from
  IQ1 to Q8_0. The hyper-connections, the router, the shared expert, the smaller matrices of a layer (attention's K, V and index, the GDN's alpha and
  beta), the n-gram embedding's and the prompt's arithmetic stay as they are.
- **One arithmetic for a run:** the CPU's experts have the same products (AVX2, `cpu_int16_rows.hpp`), so a token's bits do not go by where an expert
  lies, by the card, or by the rows of a window. The kernel tests compare every type on the card with the CPU's rows. In the model, 63 tokens read and
  200 written gave the same logits on a GTX 1080, an RTX 2070 and an RTX 3070, plain and in windows, with 70 to 92 % of the experts found on the card. A CPU
  without AVX2 keeps the experts in FP32, on the cards too; the start says so.
- **When:** the 35B-A3B's `auto`, the default, takes it where every card of the run is an RTX 30, else FP32 (`shape::rows_in_int16()`), so a
  pair with an older card stays in FP32. Flash-Next's `auto` is FP32 on every card, for its accuracy with 16 bits is not measured. The flag works on every card, but older ones lose by it. The server's status
  and a community run's record name it (`rounding`: `row-inputs`).
- **Where:** `src/oldgpu/q16_rows.*` with the kernels of 40 (`q8_block.cuh`), `row_experts_int16.*`, `src/backend/common/cpu_expert_rows_int16.cpp`;
  `fine()` and `experts_int16()` in Qwen4's runtime. Qwen4-35B-A3B has it, Flash-Next on request; Muse and the 27B take it on request (`Room::few_fine`), on the card only
  (below).
- **What it costs in accuracy:** nothing was found, Qwen4-35B-A3B-UD-IQ4_XS on an RTX A4000, every scored row by the written tokens' path, 16 bits minus FP32.
  The conversations are scored against the BF16 model, the long texts against exact FP32 arithmetic. The bounds hold at 95 % on one side; the limits, set
  before the runs, were +0.002 and -0.3 points:

  | text | KLD | at most | best token, points | at least |
  |---|---:|---:|---:|---:|
  | 136 conversations | -0.00028 | +0.00012 | +0.011 | -0.044 |
  | 9 texts at 16,000 tokens | +0.00043 | +0.00091 | +0.034 | -0.058 |
  | 9 texts at 32,000 tokens | -0.00003 | +0.00004 | +0.168 | +0.050 |
  | 8 texts at 60,000 tokens | -0.00170 | +0.00102 | +0.050 | -0.021 |

  A greedy text can still get another word where two are nearly equal.
- **Muse Glimmer 1.5 and Qwen3.8-27B** (`--row-inputs int16`; their `auto` where every card of the run is an RTX 30, no MLP lies in
  host memory and the file is led by the types IQ1 to IQ3, else `auto` is FP32: `oldgpu::own_row_inputs()`, and the start's line says which form the run took and why): every matrix of the layers and the head, through `Dense`
  (`Room::few_fine`), where the whole model lies on RTX 20 or RTX 30 cards. The CPU has no 16-bit rows for these models, so as soon as one
  MLP lies in host memory every row is FP32 whatever the flag says (`oldgpu::row_inputs()`, `src/oldgpu/row_inputs.hpp`, with its host
  test). Until b03502f55 the MLP matrices, over half of a written token, stayed FP32 with this flag, because `Dense` kept FP32 rows for a
  matrix the CPU may compute and both models mark every MLP so: a trace showed 30.4 of 49.8 ms of kernels a token in those FP32 rows
  (the 27B, RTX A4000).
  - **Speed,** one RTX A4000 at 140 W, the model wholly on it, FP16 keys and values, cold prompt, 128 tokens written, fp32 / int16 as it
    was / int16 / int8 / int8 / int16 / int16 as it was / fp32 in one job (669b0464c00e; the old form dca9b99264e5), ms a token, both
    repeats, in brackets the drafts kept of those tried:

    | | fp32 | int16 before | int16 | int8 |
    |---|---|---|---|---|
    | the 27B UD-IQ3_XXS, after 2,048 | 54.35, 54.30 | 51.00, 51.02 | 43.56, 43.60 | 40.58, 40.53 |
    | after 8,192 | 55.26, 55.25 | 51.92, 51.94 | 44.67, 44.78 | 41.49, 41.45 |
    | with the drafter, after 2,048 | 31.59, 31.57 (83 of 123) | 30.23, 30.19 (96 of 217) | 20.12, 20.08 (97 of 210) | 17.96, 17.97 (97 of 203, 204) |
    | with the drafter, after 8,192 | 32.51, 32.23 (84 of 125, 126) | 31.19, 31.13 (90 of 165) | 24.50, 24.39 (91 of 203, 202) | 22.17, 21.95 (91 of 199, 192) |
    | Muse GSQ-RCO-IQ3_S, after 2,048 | 51.82, 54.67 | 50.55, 51.82 | 45.91, 47.38 | 45.41, 45.63 |
    | after 8,192 | 52.97, 55.11 | 51.43, 52.50 | 47.10, 48.28 | 45.96, 46.16 |
    | with the drafter, after 2,048 | 27.63, 27.74 (102 of 142) | 26.89, 25.77 (103, 105 of 155, 150) | 20.06, 20.04 (106 of 197) | 16.43, 17.53 (106 of 136, 149) |
    | with the drafter, after 8,192 | 41.01, 40.62 (92 of 212, 209) | 46.09, 46.04 (81 of 201) | 28.59, 28.60 (95 of 304, 303) | 24.81, 23.93 (98, 99 of 189, 174) |

    The box's other card was busy during the 27B's arms and from Muse's third arm on; Muse's first fp32 arm ran on a cool card. int16 wrote
    fp32's text in all eight lines, and each drafted text is its plain one. Of the 27B's drafted gain after 2,048 (31.6 to 20.1 ms),
    9.1 ms is the wider window that rounded rows open (45 steps become 31; the window of up to 16 rows runs on the int8 tensor cores of
    RTX 30 only) and 2.4 ms the cheaper step. Under the power limit the card clocked lower with int16 than with int8 or fp32 (the 27B:
    1,230 to 1,243 MHz against 1,304), which is part of why int8 stays ahead. On a GTX card it does nothing.
  - **With an RTX 20 card in the run,** Muse GSQ-RCO-IQ3_S split over an RTX 3070 (220 W) and an RTX 2070 SUPER (240 W), layers 0 to 36
    and 37 to 51 with the head, no MLP in host memory, FP16 keys and values, cold prompt, 128 tokens written, fp32 / int16 / int16 / fp32
    (33c524152154), ms a token, in brackets the drafts kept of those tried:

    | | fp32 | int16 | |
    |---|---|---|---|
    | after 2,048 | 44.90, 44.98 | 43.85, 43.83 | 2.4 % faster |
    | after 8,192 | 45.58, 45.45 | 44.18, 44.24 | 2.9 % faster |
    | with the drafter, after 2,048 | 26.28, 26.25 (104 of 157) | 27.23, 27.68 (100, 99 of 117) | 4.5 % slower |
    | with the drafter, after 8,192 | 36.29, 37.20 (90, 91 of 194, 195) | 41.50, 36.98 (83, 82 of 152, 120) | undecided |

    int16 wrote fp32's text in every line. So `auto` stays FP32 with an RTX 20 card in the run, and `--row-inputs int16` is a fair choice
    there for a run without a drafter. The two int16 runs of the last line differ by 12 %, with other numbers of drafts tried, so that
    line decides nothing. Why the drafter loses with int16 here is not measured; the reading is that the window of up to 16 rounded
    rows exists only where every card is an RTX 30, so a drafted window pays for 16-bit rows without it. The 27B is not timed on RTX 20.
  - **Accuracy,** the same program on RTX A4000 cards, int16 minus FP32 written rows; conversations against the BF16 model, long texts
    (six of 995 rows) against exact FP32 arithmetic; the 27B's replies in the conversations are Muse's words. Limits +0.002 and -0.3 points:

    | | KLD | at most | first choice, points | at least |
    |---|---:|---:|---:|---:|
    | the 27B, 72 conversations | -0.0000002 | +0.0000004 | 0.00 | 0.00 |
    | six texts at 16,000 tokens | -0.000000 | +0.000000 | 0.00 | 0.00 |
    | six texts at 32,000 tokens | +0.000372 | +0.000928 | 0.00 | 0.00 |
    | Muse, 72 conversations | +0.000003 | +0.000010 | 0.00 | 0.00 |
    | six texts at 16,000 tokens | -0.000032 | +0.000039 | +0.02 | -0.01 |
    | six texts at 32,000 tokens | +0.000000 | +0.000001 | +0.03 | 0.00 |

    The 27B's figure at 32,000 is one row of 5,970 (in chat_a), where the FP32 rows are already 5.8 nats from exact with the same first
    choice; without it the text's difference is +0.000010, and with rows capped at 1 nat the six texts give 0.000000 at both depths.
    Six texts are the gate's first look, not all nine. With fp32 asked the same program wrote the reference arms' rows byte for byte.
- **Faster on RTX 30,** RTX 3060 12 GB held at 100 W, Qwen4-35B-A3B-UD-IQ4_XS, 16-bit K/V, 256 written, side queues (44) in both arms, 4798fa1ab.
  ms a step by its rows, 2,000 tokens read, every draft right, each arm twice (once up and once down the rows, within 0.6 %), equal texts, 95 % of
  the experts found on the card:

  | rows | FP32 | int16 | steps a second |
  |---:|---:|---:|---:|
  | 1 | 14.8 | 13.7 | +7.9 % |
  | 2 | 19.6 | 17.7 | +10.7 % |
  | 3 | 24.2 | 22.0 | +9.8 % |
  | 4 | 28.6 | 25.0 | +14.2 % |
  | 5 | 38.1 | 29.3 | +30.2 % |
  | 8 | 47.6 | 38.1 | +24.7 % |

  With the block drafter, 12 texts, 2,048 read, every text read once before the timing, each arm twice in turn: 95.0 to 105.4 tok/s, +10.9 %; each
  text gained, +6.5 to +18.9 %, and five of the twelve replies went another way after 123 to 236 tokens. Without drafts after 32,000 tokens, one
  text: 66.0 to 71.2 tok/s, +7.9 %. Prompts are read as fast as before.
- **With few experts on the card it gains less:** the CPU's products in 16 bits take a little longer than its FP32 ones. RTX A4000 with 8 GiB held
  back, 81 to 85 % of the experts found on the card, before 44: 25.2 to 23.3 ms a step of 4 rows (+7.9 %) and 41.4 to 36.0 of 8 (+15 %), of which the
  CPU's experts lose 0.4 and 0.3 ms. Measured with one kind of CPU.
- **Slower on GTX 10 and RTX 20,** ms a step by its rows, Qwen4-35B-A3B-UD-IQ4_XS, 2,000 tokens read, 256 written, every draft right, each arm twice (once up
  and once down the rows), equal texts, 84 to 90 % of the experts found on the card, the kernels of 461d46427:

  | rows | RTX 2070, FP32 | int16 | | GTX 1080 (PCIe x8), FP32 | int16 | |
  |---:|---:|---:|---:|---:|---:|---:|
  | 1 | 14.1 | 14.8 | +5 % | 22.0 | 46.2 | +110 % |
  | 2 | 20.1 | 21.8 | +9 % | 31.5 | 65.6 | +109 % |
  | 3 | 25.2 | 31.4 | +24 % | 40.8 | 99.3 | +143 % |
  | 4 | 30.7 | 35.6 | +16 % | 49.7 | 101.7 | +105 % |
  | 5 | 43.7 | 46.1 | +5 % | 67.4 | 145.4 | +116 % |
  | 8 | 55.6 | 65.2 | +17 % | 91.9 | 202.7 | +121 % |

  So do not turn it on there in the hope of speed.
- **How far the default reaches for Muse and the 27B:** as far as the accuracy runs. Each used one file (Muse GSQ-RCO IQ3_S, the 27B
  UD-IQ3_XXS), with 67 and 70 % of the bytes of the layers' and the output matrices in the types IQ1 to IQ3. `auto` therefore takes
  `int16` only for a file with over half of those bytes in IQ1 to IQ3 (`RowFile::measured()`, counted from the file's tensors at the
  start). Of the 27B's public files that is UD-IQ1_S to UD-IQ3_S and UD-Q2_K_XL (59 to 90 %); UD-Q3_K_XL (40 %), UD-IQ4_XS (15 %)
  and the Q4 to Q8 files keep FP32, with the reason in the start's line, and take `int16` by the flag. With 8-bit inputs it was the
  higher types where long texts missed the limits (40), so a file led by them needs a run of its own before the default is widened.
- **Gap:** the 27B's UD-Q3_K_XL and higher files have no accuracy run with `int16`; neither model has one with pictures in the prompt.
  The other models on `RowExperts` and `Dense` could have 16-bit inputs, each after a test of its own.

### 30 Recurrence in chunks on tensor cores
- **What:** a delta-rule recurrence takes a row after the other, each a walk over the state. 16 rows can be solved at once: their
  influence on each other is a 16 x 16 triangular system, and the state enters and leaves through products of 16 rows by the keys.
  Those products run on the FP16 tensor cores with FP32 sums; the state stays FP32.
- **When:** RTX cards, feeds in the prompt arithmetic (over 64 tokens). Not with a GTX card in the run, which keeps the row form on
  every card. Changes the output, as 13 does: the rounding differs, and it depends on where the 16s begin.
- **Where:** `src/oldgpu/gdn_chunk.*`, chosen by `shape::gdn_in_chunks`. The chunked form is the one of
  `src/kernels/cuda/gdn_prompt.cu` for newer cards, here with FP16 products of 8 values a step, which RTX 20 has.
- **Measured:** the 35B-A3B's GDN of 512 rows, kernels alone: RTX 2070 SUPER 2,795 to 2,493 us, RTX 3070 1,807 to 1,459 us; against
  the row form 2.9e-4 of the output's rms. Outputs: [qwen4-35b-a3b.md](../precision/qwen4-35b-a3b.md).
- **Convolution inside:** the convolution over a channel's last four rows and the norm of the q and k rows were passes of their own
  over the projections, each bound by the card's memory traffic (365 us for reading and writing 2 x 67 MB of 2,048 rows on an RTX 3070).
  The chunk's kernels now convolve what they read: the first kernel q and k, which it also normalizes, the second the values. The idea
  is Basalt's (`gdn_prepare_kernel` and `gdn_chunk_kernel` convolve their inputs, Basalt-Ampere 4aaccf2ab); written new with the
  arithmetic of the kernels it replaces, so the bits are the same. Measured, RTX 3070, 8,192 tokens, synced stages: GDN 0.058 to
  0.052 ms a token, the read 3,241 to 3,279 and 3,304 tok/s. The row form of GTX cards keeps its passes: it reads the projections
  while it writes its output, so there is no second buffer for convolved rows.
- **Rows rounded once:** the matrices of q, k, v and of the gate read the same rows, and so do the shared expert's gate and up matrices. The
  second product now takes the codes the first one's rows were rounded to, where both formats round alike. Every card, same bits (tests: each
  product on its own). Not timed yet.
- **Last step straight into codes:** a GDN layer norms its output rows, multiplies them by the gate and hands them to the last matrix, whose
  product rounds them to 8 bits. The step wrote them in FP32 and the rounding read them again. One kernel now does both
  (`mmq::quantize_gated_norm()`), and another the shared expert's SwiGLU (`mmq::quantize_swiglu()`); they share the rounding with `quantize()`
  (`src/prefill/mmq/rounding.cuh`). Every card, where a prompt's dense rows have 8 bits; not for Q2_K, whose groups have 64 values. Same bytes, also
  for groups with an infinite value, a NaN or subnormal values (tests). GTX 1080, kernels alone, 2,048 rows, us, two launches and one: GDN
  563 to 565 and 326 to 350, shared expert 77 and 41. In the engine, with the rows rounded once: GTX 1080 (PCIe x8), 35B-A3B UD-IQ4_XS, K/V 16 bits, no
  drafter, `--max-context 36864`, 9,000 tokens read cold, old new new old, 8e1afdd10 and 8d79ab621: 1,088, 1,095, 1,096 and 1,086 tok/s; the
  same logits, also after 64, 700 and 4,000 tokens. RTX cards: not timed yet.
- **The 27B** reads prompts with it too (`src/models/qwen35/oldgpu/stage.cpp`; its buffers hold the history by row and the two
  gates in one row, which the kernel's arguments name), on runs whose cards all have FP16 tensor cores. Kernels alone, its layer
  of 512 rows on an RTX A4000 at 140 W: 224.9 us in chunks against 185.7 (inputs) + 585.5 (scan) of the row form. In the engine
  and its gate it was measured together with 42 and the 27B's more types of 40: [figures](QWEN38_27B.md).
- **Not for Flash-Next:** it has the kernels (3 value heads a key head are tested) and keeps the row form: together with 31, 32 and
  8-bit rows the chunks moved two conversations away from FP32, see [qwen38-flash-next.md](../precision/qwen38-flash-next.md#old-gpu-prompts).
- **Gap:** NemoChonk's recurrence has another form.

### 31 Hyper-connection products on tensor cores
- **What:** a read of Qwen4's hyper-connections multiplies the normalized residual (8,192 wide) by two matrices of few outputs
  and the low-rank rows by one of many. Rows and weights go to FP16 (a weight is its code times its scale, rounded to 11 bits) and
  the products to the FP16 tensor cores with FP32 sums. The matrix of few outputs has its inputs divided among blocks, which leave
  their sums to be added in order; the second product applies the gate and mixes the streams where its sums are.
- **When:** RTX cards, feeds in the prompt arithmetic. Not with a GTX card in the run. Changes the output, as 13 does.
- **Where:** `src/models/qwen4exp/backend_ext_hc_chunk.*`, with Q8_0 and Q6_K matrices (the 35B-A3B) or BF16 ones (Flash-Next).
- **Measured:** a read of 512 rows, kernels alone, RTX 2070 SUPER: 722 us with 8-bit rows, 475 us; against FP32 the error is 5.7e-4
  of the rms, 1.3e-2 with 8-bit rows. Outputs: [qwen4-35b-a3b.md](../precision/qwen4-35b-a3b.md).
- **The norm before them:** the kernel that takes the pending write, norms the streams and rounds them had a block for each
  stream of a row and passed the values through shared memory. In the prompt arithmetic a block now has a row's four streams
  (1,024 threads, as the read of Basalt's prompt path has, `hc_read_kernel` at Basalt-Ampere 4aaccf2ab; written new) and a thread
  keeps its eight values in registers. The sums are added in the old order, so the bits are the same, on every card. Measured, RTX
  3070, 8,192 tokens, synced stages: hyper-connections 0.057 to 0.051 ms a token.
- **The injection rides along:** its four outputs are in the last tile of the matrix before them, eight outputs wider; they had a tile of 64
  outputs for themselves. **RTX 20 takes tiles of 256 rows,** not 128, in a piece of more than 128 rows, so a weight is decoded half as often
  (`hc_tall_tiles()`); RTX 30 keeps 128. Same bits. The norm and both products alone, 2,048 rows, us, before, with the injection along, and with tall
  tiles too: RTX 2070 SUPER 1,901 to 2,206, 1,816 to 1,825, 1,670 to 1,711; RTX 3070 1,253 to 1,344, 1,240 to 1,270, 1,324 to 1,423; RTX 3060 at 100 W
  2,004 to 2,015, 1,974, 1,937 (there only the first product's tile was tall).
- **Weights decoded once (RTX 30):** every tile decodes the weights it multiplies, so a piece of 2,048 rows does it 16 times and a chunk of
  8,192 rows 64 times. In a piece of more than 512 rows RTX 30 now decodes a read's matrices once for the whole chunk, to the same FP16 values,
  and its tiles only copy them (`cp.async`, three steps in flight): 64 rows by 64 outputs over all inputs for the first product, 128 rows by 32
  columns of the four streams for the second. The sums are those of the other tiles, a segment of 1,024 inputs at a time and added in order, so
  the bits are the same; tests compare both. A layer's two reads are held, 16.9 MB of VRAM, which is the room of about ten of the 35B-A3B's
  experts at 4 bits (calculated); a card with so little VRAM left that its pieces have 512 rows gives that room to the experts. RTX 20 has no `cp.async` and keeps its tall tiles; BF16 matrices keep theirs. **Not timed yet.** The tiles are
  those of Basalt-Ampere's `thin_kernel` (`src/models/qwen4exp/prefill/gemm.cu`, 36faa99ea) and `gr_up_mix_kernel` (`kernels_body_hc.inc`,
  10f338cc0), read at v0.12.0-ampere.3, MIT; written new for FP16 weights and for the sums of `m16n8k8`, which `m16n8k16` rounds otherwise.
- **Without tensor cores** (GTX cards) the two matrices of few outputs lie one behind the other in VRAM, and one launch of 13's product reads
  both (`resolve_joined()`, `prompt_hc_in_one()`). The injection's four outputs had a launch of their own: 131 us on a GTX 1080 however few the
  rows, 80 times a chunk; the one launch takes 141 at 40 new tokens, the matrix before it alone 135. Same bits. GTX 1080 (PCIe 3.0 x8), UD-IQ4_XS,
  chats of 5,400 to 8,300 tokens, 12 additions of real text a size, old old new new old without the first: 100 new tokens are read in 427.2 ms in
  place of 439.9; 40 and 64, in builds that read them as chunks, in 261.3 and 332.0 in place of 272.9 and 342.9; prompts of 5,412 and 6,980 tokens
  0.2 to 0.3 % faster.
- **Tried:** asking for the normalized rows the mix reads before the product runs: no gain. The codes exact in FP16 with their scales on the
  FP32 sums: 553 us, error 4.2e-4. The card's fast exponential in the gate:
  no gain.
- **Flash-Next:** its matrices are BF16 and run in FP32, on the cores with `--prompt-products fast`. A read of 512 rows of 2,560, kernels alone: RTX 3070 1,444 to
  398 us, RTX 2070 SUPER 2,048 to 544 us. The BF16 form keeps tiles of 128
  rows; taller ones were not tried with it.

### 32 BF16 products on tensor cores
- **What:** the matrices a pack keeps in BF16 (router, the recurrence's gates, the n-gram embedding's keys, and others of
  few outputs) were multiplied in FP32 a row group at a time. In a long prompt rows and weights are rounded to FP16 and
  multiplied on the FP16 tensor cores with FP32 sums, in the tile of 31; a matrix of few outputs has its inputs divided
  among blocks, at most 2,048 partial sums a row, which lie in the half of the activation buffer that 8-bit rows leave
  unused.
- **When:** RTX cards, feeds in the prompt arithmetic, matrices whose inputs are a multiple of 256. Not with a GTX card in
  the run. Changes the output.
- **Where:** `src/models/qwen4exp/backend_ext_bf16_cores.*`.
- **Two in one launch:** the recurrence's two gate matrices have 32 outputs each, half a tile, and read the same rows. One launch now takes both, a
  half of the tile each (`prompt_bf16_two()`), with the parts and the order of the sums of a launch for each, so the bits are the same (test).
  Not timed yet. That one launch serves several matrices is from Basalt-Ampere's `thin_kernel` (`ThinSegs`, ee422fe93, read at v0.12.0-ampere.3,
  MIT).
- **Measured:** 512 rows, kernels alone, RTX 2070 SUPER, us in FP32 and on the cores: 32x2048 32 and 19, 256x2048 130
  and 54, 500x2048 220 and 90, 2048x2048 977 and 303; error 2.1e-4 of the rms.
  Outputs: [qwen4-35b-a3b.md](../precision/qwen4-35b-a3b.md).

### 17 Short list of logits from the card
- **What:** the card finds the highest logits. The host copies and searches these, not the whole vocabulary.
- **Where:** `src/oldgpu/top_logits.*`; the model implements `likeliest()` and `shortlist()`.
- **Measured:** Qwen4 on a GTX 1080, sampled: 34.5 to 39.1 tok/s, with a faster routing step in the same change (b585fd4a2). Same picks.
- **Why the host draws:** a draw on the card would save next to nothing. The next token needs the host anyway: its embedding and n-gram rows
  lie in RAM, and the grammar and the lookup drafts read it. Qwen4's 248,320 tokens, us from the logits to the token (medians):

  | Card | Greedy, found on the card | Sampled with top-k 20 | Of it the host's draw | Sampled from all logits |
  |---|---:|---:|---:|---:|
  | RTX 3070 | 16 | 43 | 2 | 250 |
  | GTX 1080 (PCIe x8) | 18 | 47 | 2 | 275 |

  A one-token window takes 11 ms on an RTX 3070 with an RTX 2070 SUPER, so all of a sampled pick is 0.4 % there and a draw on the card could save
  less than that. It has no setting.
- **Grammars and tool calls:** the server draws without the mask and checks the token. Only a refused token is drawn again, from all logits with the
  mask (1.2 ms): 38 times in 126,307 windows of our test logs. A mask on the card, or a longer list, is not worth its code.
- **Nemotron** has it since b8df38217. On one card it alone changes little: RTX 3070 600 tokens at 98.6 to 100.0 tok/s, GTX 1080 58.2 to 58.4.

### 34 An estimate before the output matrix
- **What:** `--head-shortlist [MARGIN]`, off by default: **it changes output**, for it may miss a token. The output matrix is read once a token, whole.
  In Q6_K the high 2 bits of the weights lie apart from the rest. A first pass over them and the scales, with the activations in 8 bits, estimates
  every token's score. Only tokens within MARGIN logits (alone: 4) of the 64th best estimate then get their score, with the bits the whole product
  gives it. No copy of the matrix is kept.
- **All scores** are computed as before when a request needs them: top-p or min-p without top-k, more than 32 likely tokens, a bias or penalty that can raise
  a token, log probabilities. After such a draw the next one starts with the whole matrix.
- **Where:** `src/oldgpu/head_shortlist.*` for any Q6_K matrix in whole blocks; Qwen4's `run_head()` and `score_all()`. Qwen4-35B-A3B has it. In Q8_0 a
  weight's bits lie in one byte, so a first pass in place would read as much as the product: Inkling 2 and Nemotron Cascade 3 would gain nothing.
- **What it misses**, Qwen4-35B-A3B, 17,408 output rows of 136 conversations of 800 to 32,000 tokens (RTX A4000): with a margin of 4 none of the 20 likeliest tokens,
  in any row. All 20 were in the list from a margin of 2.0 on, and the likeliest token at 0.01 already. In 1,200 rows of the model's own texts one of the 20 needed
  2.2. That is no proof: a rate of one row in 5,800 could still show nothing here.
- **Top-k above 20:** a request with a top-k of up to 32 uses the list too, but places 21 to 32 were not checked. Above 32 the whole matrix is used.
- **Kernels**, 1 row / 4 rows: RTX 3070 1,012 / 1,299 us whole, 589 / 706 us with a margin of 4;
  RTX 2070 SUPER 1,050 / 1,528 and 744 / 1,084 us,
  GTX 1080 1,980 / 3,227 and 1,377 / 2,122 us. The codes lie in shared memory and four blocks of a row are read at once (27): with neither, a
  GTX 1080 took 2,000 / 3,463 us, longer than the whole product. The RTX cards do not care.
- **In a chat:** RTX 3070 alone with CPU experts, Qwen4-35B-A3B UD-IQ4_XS, `--max-context 131072`, lookup and block drafter on, greedy, prompts of 2,100 to 2,900
  tokens, tok/s, mean of two runs each in the order whole, short, short, whole:

  | Text | Tokens | Whole | `--head-shortlist` |
  |---|---:|---:|---:|
  | Chat | 256 | 98.2 | 102.9 |
  | Code with thinking | 256 | 114.3 | 117.4 |
  | Agent, C++ | 53 | 109.8 | 112.1 |
  | Agent, debugging | 78 | 101.7 | 102.5 |

  The two chat runs with the whole matrix gave 95.5 and 100.8, those with the list 102.7 and 103.0: a part of the chat's 4.8 % is the slow first run, so expect 2 to 3 %.
  GTX 1080 (PCIe x8), `--max-context 32768`, the same drafter, 400 tokens, the same order: code 42.7 and 44.2, a document 54.2 and 55.8; sampled
  45.0 and 46.4, 55.2 and 57.9 (with more drafts kept by chance).
  No token differed in any of these runs, nor in six texts of up to 1,200 tokens on the RTX 3070, half of them sampled: 8,310 tokens in all.
- **A guaranteed result is slower:** with the high 4 bits and a bound on what the rest can add, 23 to 43 % of the tokens still needed their score: 1,510 us on the RTX 3070.
- **Origin:** Basalt's two-stage head for newer cards (`src/kernels/cuda/q6k_vhead.cu`, Jesus Gulfo, 3545989dc), which keeps a 2-bit copy and uses the same margin. The idea is taken, the code is new.

### 18 Routes written straight to host memory
The router's kernel writes its choice into page-locked memory, and no copy waits in the queue. A small gain: Qwen4 on a GTX 1080 0.8 to 1.5 %
(0bd9727e0). Same bits. Code: Qwen4's runtime, `route()` of Inkling and Nemotron.

Nemotron goes two steps further. The norm before a layer's router writes the rows that the CPU's experts read into host memory too, in place of a copy of
10.5 KB that stood between the router and the shared expert; and the sum of the experts gets its flags (which pairs lie in host memory) as a number in the launch
(`combine_pairs`, `off_written`), so that no block asks over the link where its rows are. GTX 1080 (PCIe 3.0 x8), a trace: the sum 21.4 to 9.9 us a layer, the two copies and the
gaps beside them 17 us a layer to none, norm and router 5 us longer. Two runs each in the order old, new, new, old, 256 tokens written after 4,021 and 16,146: 52.6 and
52.7 to 53.9 and 53.9 tok/s, 45.6 and 45.6 to 46.5 and 46.5, same bits. The flags in the launch fit every model that calls `combine_pairs`; the others have not been tried.

### 33 A prompt's rows routed on the card
- **What:** for a long chunk the host took the router's logits, 8 MB a layer at 8,192 rows, and chose every row's experts: softmax over all
  experts in FP64, the highest, their weights. The card had only the shared expert to run meanwhile and then waited: 4.5 ms a layer on an
  RTX 3070, 0.022 ms a token (from a trace). Now a kernel routes the rows, a warp a row, and the host takes ids and weights, 0.5 MB.
- **Same bits:** the result is the host's `router_topk_rows()`, whose exponentials are the C library's; the card's may differ from them in the last bits.
  So the kernel settles a row only where that cannot change a float: the scale of the softmax and each chosen weight are rounded for both ends
  of the error and must agree, and no other expert may be close to the last one chosen. A row it does not settle (one in 1,850 in a 969-token chat, measured; mostly a ninth expert near the eighth, inferred) it
  marks, and the host routes that one from its logits. The kernel puts a marked row's logits behind the routes (room for one row in 64), so they come in the routes' copy and the host copies nothing more; beyond that room it takes all logits in one copy. The kernel test compares 6,000 rows, with equal and nearly equal scores among them.
- **When:** feeds in the prompt arithmetic, 256 or 512 experts, every card. Parts of up to 64 tokens and writing keep the host's routing.
- **Where:** `route_rows_kernel` in `src/models/qwen4exp/backend_ext_kernels.cu`, `route_left()` in the runtime.
- **Origin:** that the card routes a prompt's rows is Basalt's (`route_kernel`, `src/models/qwen4exp/prefill/kernels_body_moe.inc`,
  Basalt-Ampere 4aaccf2ab), in FP32 there; written new for the host's bits.
- **Measured,** 35B-A3B UD-IQ4_XS, cold processes, the same build without and with it, read in tok/s at 8,192 and at 16,000 tokens.
  RTX 3070 with a Ryzen 5 3600XT: 3,538 to 3,846 (+8.7 %) and 3,369 to 3,670 (+9.0 %). With an RTX 2070 SUPER beside it, layers split: 3,909 to 4,369 and
  4,191 to 4,471 (+6.7 %). GTX 1080 with a Ryzen 5 2600: 1,102 to 1,140 (+3.5 %) and 1,041 to 1,074 (+3.2 %). RTX 2070 with a
  Ryzen 7 5800X: 2,156 to 2,160 and 1,961 to 1,980, inside the run-to-run spread of 1 %: no gain there and no loss. Two to four arms each.
  What decides is what the card waited for: the host's routing of a chunk, against what else the card had to do meanwhile.
- **A fault it had, and its test:** the first form had a warp shuffle behind `||`; a lane whose own rounding check had failed skipped it,
  and on cards from sm_70 on the others then wait for ever: a prompt stood still about once in a few 10^7 weights (found by the 16-bit
  activations' gate on an RTX 2070). The kernel test now makes one lane decide alone in every row (`lone_lane`), which stops the test at
  once if a shuffle behind it is not taken by all lanes; with the fault put back it does stop.
- **In FP32 pairs:** the first form computed in FP64, whose units are a thirty-second (RTX 20) or a sixty-fourth (RTX 30) of the FP32
  ones. Now a value is the sum of two FP32 ones, about 46 bits (`backend_ext_pair.cuh`: the error-free sums and products of Dekker and
  Knuth, and an exponential on a table of 128 steps), and the margins grew with the error: 2^-44 for each unit a score lies below the best
  one, 2^-43 for a sum. Kernel alone, 8,192 rows, us, 256 experts with 8 chosen and 512 with 10: RTX 2070 SUPER 526 to 580 and 97, 914 and
  172 to 174; RTX 3070 429 and 80, 747 and 185; RTX 3060 at 100 W 667 and 109 to 117, 1,158 and 206 to 216.
- **Checked:** the pairs' exponential against the C library's over 10^7 arguments: at most 0.53 of the bound of 2^-46 a unit that the kernel
  test holds it to, a quarter of the margin. The stage report counts the rows left to the host.

### 27 Ask for several cache cells before the first is used
- **What:** a kernel that walks a K/V cache reads the cells of its next step into registers before it computes with those of this step. A warp
  waits for every read it uses, so one read at a time inside the loop leaves the card idle. A position in a ring is computed once a step, not
  with a 64-bit modulo a cell.
- **When:** FP32 attention over a long cache: prompts on GTX 10 and GTX 16 cards, and on every card of a run that has one (14).
- **Where:** `next.fetch()` in `src/oldgpu/attend.cu` (27B), `read(k0 + kTileKeys)` in Nemotron's `prompt_kernel`, `bring[]` in
  `src/models/inkling2/oldgpu/attend.cu`.
- **Measured,** Inkling 2 Mini on a GTX 1080 (PCIe 3.0 x8, 180 W): the kernel alone 80.8 to 37.6 ms for 512 rows at position 7,600. A cold prompt of
  1,999 tokens read 17 % faster (7,737 to 6,593 ms), one of 8,191 tokens 29 % faster (35.4 to 27.4 s). Same bits. More threads a block without
  it gave the kernel 1.37 times at best.
- **Qwen4 and Flash-Next** have it in every FP32 kernel that walks the cache (read in the source, not timed): `qsa_union_fp32_kernel` for prompts
  reads a stage's keys and values one stage ahead and looks its pool rows up two ahead, `qsa_attn_scores_kernel` and `qsa_attn_few_kernel` for a
  few rows read 8 cells before the first product, `qsa_attn_tile_kernel` reads the next 8 values, and `qsa_select_scores_kernel` holds its
  index keys while the rows pass.
- **The tensor-core prompt kernel of Qwen4 and Flash-Next** (`qsa_union_attn_kernel`) read a stage's keys, used them, then read its values
  and used them: three waits a stage. It now asks for the values while the scores are made and for the next stage's keys while the values are
  summed, and looks the pool rows up a stage earlier, after the staging of Basalt-Ampere's `union_attn_kernel` (4aaccf2ab), written new with
  plain reads into registers (no `cp.async`, so RTX 20 has it too). The kernel alone at a chunk's shape, 2,048 rows at 8,192 cells, 512 to 780
  blocks a tile of 8 rows, microseconds before and after, same bits in every line and on every card: RTX A4000, medians of 8 runs, FP16 K/V with
  two halves 4,415 to 3,941, 5,290 to 4,672 and 6,163 to 5,780, with one rounding 3,446 to 3,060, 4,003 to 3,668 and 4,937 to 4,454, INT8 K/V level
  within its spread of 13 %. RTX 3070, old first then new first: two halves 6,346 to 5,396 and 6,347 to 5,409, 7,335 to 6,202 and 7,267 to
  6,200, 9,156 to 7,677 and 8,087 to 7,678; INT8 8 to 15 % faster with the old one first, between 13 % faster and 2 % slower with the new one first. RTX 2070 SUPER, old
  first then new first: two halves 7,662 to 5,704 and 6,326 to 5,744, 8,378 to 6,593 and 8,830 to 7,957, 8,963 to 8,046 and 10,702 to 8,081; INT8
  level: between 11 % faster and 8 % slower with the old one first, between 11 % faster and 17 % slower with the new one first.
- **Muse,** `read_ahead` in `src/oldgpu/gqa.cu`: 4 keys and 8 values ahead for the written rows of its own layers. The kernel alone at position 6,000,
  one row and 16: RTX 3070 0.087 to 0.055 ms and 0.65 to 0.47, RTX 2070 SUPER 0.164 to 0.111 and 1.26 to 0.96. Same bits. An
  earlier form (5b691cdbf) read 7,999 tokens 2.9 % faster on a GTX 1080, where these rows are the prompt's too, and wrote as fast. The drafter's
  layers, with four query heads a key head, read one at a time: 16 rows took 8 % longer with reads ahead on the RTX 3070, not on the RTX 2070 SUPER.
- **Muse, fewer reads a sum** (`attend_kernel` in `src/oldgpu/gqa.cu`, the FP32 written rows, which are its default): a block of 256 keys took
  about 40 us on its multiprocessor whatever the rest of the card did, and what it waited for was its reads, of shared memory and of the cache,
  not its sums: more threads a block (512, 1,024) and smaller blocks (a slice of the query heads) did not help or lost. Now the queries stay in
  registers (16 reads of shared memory a key less), and a thread of the value sums takes four values of a key in one read for a quarter of the
  query heads, so one read of the cache and one of the weights serve 16 sums where they served 4. Every sum keeps its terms and their order:
  the output's bits are equal in all 40 cases on each card (304, 2,048, 8,192 and 32,768 keys; 1, 2, 4, 8 and 16 rows; all keys and a window of
  2,048), and no case is slower. The kernel alone with its merge, microseconds a launch before and after, one row / 8 rows: RTX A4000 (140 W)
  36.2 to 27.7 / 96.4 to 68.0 at 2,048 keys, 73.1 to 53.1 / 370 to 263 at 8,192, 233 to 171 / 1,420 to 1,014 at 32,768; RTX 2070 44 to 34 / 178 to
  92, 105 to 57 / 656 to 336, 388 to 202 / 2,500 to 1,260; GTX 1080 47 to 35 / 201 to 137, 115 to 83 / 680 to 485, 390 to 282 / 2,670 to 1,890.
  For a written token of Muse (39 window layers, 13 global), calculated from those: 0.45 ms less at 2,048 keys, 0.6 ms at 8,192 and 1.1 ms at
  32,768 on the RTX A4000; 0.5, 1.0 and 2.8 ms on the RTX 2070. With 8 query heads a key head it gains less (GTX 1080: one row at 2,048 keys 35 to
  30, one case 4 % slower). With four, the drafter's shape, it loses (RTX 2070: one row 23 to 38 us), so four keep the form before.
- **Tried, NemoChonk:** its `idx_scores_kernel` and `attend_kernel` read a cell and use it in the same step. With 4 or 8 cells ahead, on a GTX 1080
  with 5,000 keys and the top 2,048: the index scores stay at 0.060 ms for 11 rows, the attention gets slower, 0.366 to 0.47 ms for 11 rows and
  0.085 to 0.128 ms for one. Same bits. Its chosen keys lie apart and a block's 256 keys are few, so no warp was waiting.
- **Tried, Muse Glimmer:** `attend_kernel` of `src/models/museglimmer/oldgpu/kernels.cu` serves a few rows on every card and whole prompts on GTX
  cards. With 4 cells ahead on a GTX 1080, 16 rows: 0.461 to 0.398 ms in a window layer at position 5,000 and 1.352 to 1.096 ms in a global layer
  at 6,000, same bits; the drafter's layers (4 query heads a key head) get slower, 0.563 to 0.623 ms, and must keep the old loop. In
  a model run there a prompt was read 2 to 3 % faster, no more than two runs can differ by: not merged (see "Tried, no gain").
- **Shared memory, Inkling 2:** timing variants that leave one stage out showed the bias taking 17 % of a window layer's time for 4.5 % of its
  instructions: a warp's lanes read rows of the staged table 64 bytes apart, 16 lanes on the same bank of shared memory. The table now lies by
  quads, a warp's reads beside each other. And the staged keys stay as the cache has them (8 bytes for four FP16 values, 4 for four INT8
  codes), which takes a block from 37 to 30 KB: three blocks an SM on a GTX 10, two on an RTX 20. Kernel alone, 512 rows, GTX 1080: a
  window layer 4.68 to 3.69 ms, a full layer over 8,000 keys 30.0 to 25.7 ms, over 32,000 keys 114.7 to 99.0 ms; RTX 2070 SUPER 4.15 to 3.01,
  26.6 to 21.2 and 103 to 81.7 ms; RTX 3070 2.04 to 1.66, 13.3 to 11.8 and 50.9 to 45.5 ms. Same bits. Inkling 2 Mini on the GTX 1080, a cold
  prompt of 8,190 tokens: 15.6 and 15.4 s to 14.5 and 14.4 s. Twice the threads a block were slower (5.3 ms for the window layer).
  At that point 37 % of its instructions were multiply-adds, and it ran them at about a fifth of the card's FP32 rate.
- **Fewer reads of shared memory a sum, Inkling 2 (108daf1df):** that kernel still read four bytes of shared memory for every multiply-add, as
  Muse's did before its tiles (36): a lane had one key for its scores and one dimension for its values. Now a lane has a key of each of three
  tiles of 32, so a read of four of a query's values serves three keys, and four dimensions of the values, so a read of four weights serves
  four sums. A warp has rows of its own from their scores to their output, so only the cells pass between warps, with four barriers for 96 keys
  where 32 had four, and the values are staged like the keys, in the same place, and asked for while the scores are made. Unlike in (36) no sum
  changes its order: a score is one lane's sum over the dimensions, an output one lane's over the keys, and the online softmax goes from tile
  to tile. Same bits over FP16 and int8 cells. Kernel alone, GTX 1080, 512 rows: a window layer 3.63 to 2.31 ms, a full layer over 8,000 keys
  25.3 to 16.0 ms, over 32,000 keys 97.3 to 61.2 ms; int8 cells 3.9 to 2.9, 28.0 to 20.7 and 108 to 80 ms. The model is under
  [Inkling's output](INKLING2.md#output). Not timed on an RTX card, which runs this kernel only beside a GTX card.
  Other shapes with the same bits, ms over 32,000 keys: 8 tokens, 8 warps and two tiles 65.4, one tile 79.5; 4 warps with two tiles 71.3; 12
  tokens, 12 warps, two tiles 63.6; 16 tokens, 8 warps, one tile 64.6; 2 warps 209, where nothing covers a warp's waits. FP16 values made FP32
  by a 16-bit product and a mask in place of the card's conversion, which runs at a quarter of its rate, were slower (69.6 against 67.1):
  more instructions, and the conversion runs beside the sums.
- **How to find it** on a card without counters: time the kernel alone with the reads moved, bits frozen by a hash of the old kernel's outputs.
- **Addresses and the bias table, Inkling 2 (855325e68):** the same kernel computed every cell's address as a 64-bit product, ten instructions on
  sm_61, which has no 32-bit multiplier, and its relative bias read 16 table values from the card's memory for every row and key, each lane of a
  warp another row of the table. A tile's cells now lie a stride apart from its first, a key is read four values at a time, and the table's rows
  for a tile's distances are staged in shared memory. From the SASS: about 4,600 to 2,200 instructions a thread and tile of 32 keys, of which 830
  are the multiply-adds. Kernel alone, 512 rows, GTX 1080: a window layer 8.6-10.0 to 4.6 ms, a full layer over 8,000 keys 40.0 to 29.5 ms, over
  32,000 keys 145 to 113 ms; RTX 3070 3.3-3.7 to 2.0, 16.8-18.9 to 13.3 and 61.4 to 50.8 ms. Same bits over FP16 and int8 cells, both frozen
  in `inkling2_oldgpu_parity`.

### 47 A prompt's last layer stops at the keys and values
- **What:** the last layer's output has one reader, the logits. A prompt's rows have none asked, except the last token, which is a decode
  window of its own. So a prompt chunk's last layer computes what later tokens read, its keys and values, and nothing else: no query, no
  attention, no output projection, no MLP. llama.cpp does the same by keeping only the output rows before the last layer's attention
  (`inp_out_ids` in its model graphs; an empty node is skipped); the idea is taken from there.
- **When:** a prompt chunk of which nobody asks logits. `Session::read_chunk` says so with `Conversation::no_logits()` before the feed; a
  scored read (`row_logits`) does not say it for the chunks it reads. A runtime may ignore the call. A drafter or a recurrent layer that
  reads the last layer keeps it whole: Muse leaves the rule out if a tap is the last layer; the 27B's last layer is attention, a recurrent
  one would run in full, and a stage with MTP or routes is left alone.
- **Where:** `no_logits()` in `src/model/conversation_session.hpp`; `Stage::forward(…, unread, …)` in `src/models/museglimmer/oldgpu/stage.cpp`
  and `src/models/qwen35/oldgpu/stage.cpp`. `logits()` of such a chunk's rows is an error, not a wrong answer.
- **Same bits:** an RTX A4000, base 388dac922b40 against the rule 3230b8dc21cf (tr20 69afe601b with and without it), both models, plain
  and with the drafter, 13 lines each (cold prompts that end on a chunk's border, one row past it and one short of it, inside the first
  chunk, of 65 and of 2 tokens, and of 16,384 tokens, each with 32 written; a scored read of 1,999 rows; with the prompt cache a long
  read, the same chat going on and a chat that shares its start: 9,031, 9,731 and 8,999 tokens reused): the written tokens are equal in all 52 lines; in the plain
  lines every row's logits hash is equal and the scored read's file is equal byte for byte; with the drafter the accepted row's hash is
  equal at every position both arms wrote (the draft policy times its widths at run time, so five lines tried a draft in one arm only).
- **Measured,** one RTX A4000 at 140 W, base, rule, rule, base, each a load of its own after a 300-token warm-up, cold prompts, no drafter,
  128 tokens written with equal texts in every arm (the same two programs):

  | prompt | Muse Glimmer 1.5 30B GSQ-RCO-IQ3_S | Qwen3.8-27B UD-IQ3_XXS |
  |---|---|---|
  | 2,048 | 2,668 and 2,676 to 2,626 and 2,629 ms (1.7 %) | 2,633 and 2,631 to 2,600 and 2,597 ms (1.3 %) |
  | 8,192 | 10,963 and 10,982 to 10,772 and 10,775 ms (1.8 %) | 10,890 and 10,884 to 10,726 and 10,722 ms (1.5 %) |
  | 16,384 | 22,466 and 22,497 to 22,023 and 22,035 ms (2.0 %) | 22,792 and 22,782 to 22,384 and 22,372 ms (1.8 %) |

  Writing is unchanged (Muse 45.4 to 47.2 ms a token in all four arms, the 27B 40.4 to 42.9). The gain is one layer's share less its keys
  and values: 1 of 52 and 1 of 64 layers.
- **Gemma 4 too** (`Feed::long_unread` in `src/oldgpu/staged.hpp`: the shared driver passes the call on to a stage that says
  `kKnowsUnread`). Its last layer is one of its five full layers, whose attention costs most at depth, so more than one layer's share falls
  away; the router and the experts of the layer are skipped too. GTX 1080, 4,096 and 16,384 tokens read and 48 written: the logits of all
  written rows have the hash they had. Its written tokens before and after: [GEMMA4.md](GEMMA4.md#measured).
- **Qwen4 and Flash-Next too.** Their last layer is sparse attention. In a long chunk it computes its input, the keys, the values and the
  indexer's keys, and appends them: no query, no choice of blocks, no attention, no router, shared expert or experts, and none of the
  layer's experts is sent. The layer runs whole with the model's own draft layer, which reads the residual behind it, and with the K/V in
  RAM. A block drafter reads the inputs of layers, so it loses nothing. On two cards the first tells the second. Where: `Unread` in
  `src/models/qwen4exp/oldgpu_unread.hpp`, `ends_at_cells()` in the runtime, and `QsaAttnArgs` without outputs.
  A prompt's rows no longer count as uses of the last layer's experts, and a prompt brings none of them to the card. Few of those that lie
  there leave while it is read, as an uploaded expert takes places only from layers that have run in the chunk (`ExpertHeat::Ran`): the reply
  begins with the last layer's experts of what was written before, which may be another text.
  `qwen4exp_unread_test`, which needs a model, compares the bits of the state, the K/V and every later row: the same on a GTX 1080 at 65 to
  32,000 tokens, and up to 9,000 with the K/V in INT8, with either drafter, with two chats and after stopped reads.
  Speed on the GTX 1080, Qwen4 35B-A3B UD-IQ4_XS, K/V in FP16, no drafter, before / after / after / before (99398d290, 54ea23814), together
  with the places filled beside the launches (5) and the first launch before the sums' tables (43): at 4,096 tokens 1,161 / 1,203 / 1,201 /
  1,162 tok/s (+3.5 %), at 16,384 1,092 / 1,133 / 1,134 / 1,093 (+3.8 %), at 32,000 1,027 / 1,070 / 1,069 / 1,027 (+4.1 %). The first 25 written
  tokens took as long as before within 1 %, with at most one in a hundred of their experts fewer on the card; the text before was the same one.
  With the dense stages' joined launches (30) too, same card and flags, 8e1afdd10 / 727f44ad4 / 727f44ad4 / 8e1afdd10: at 4,096 tokens 1,154 /
  1,200 / 1,199 / 1,154 tok/s (+3.9 %), at 16,384 1,082 / 1,134 / 1,133 / 1,081 (+4.8 %), at 32,000 1,026 / 1,078 / 1,078 / 1,025 (+5.1 %), the same
  written ids. After a change of subject, code before text, 16,384 tokens: the first 25 written tokens took 25.97 / 25.83 / 25.80 / 25.99 ms each,
  with 76.7 / 79.5 / 79.3 / 76.9 % of their experts on the card; text before code, 8,192 tokens: 26.35 / 25.98 / 25.97 / 25.86 ms and 77.4 / 78.4 /
  78.2 / 77.3 %. RTX cards: not measured yet. Flash-Next has the same runtime and was not run.
- **Not yet in the other models.** All of them read prompts through the same session, so the call reaches them. What each needs: with
  experts the last layer's MLP is skipped too, which changes the layer's heat counts and so the expert placement, to be measured on the
  first written tokens; Nemotron's last block keeps its scan state; Inkling keeps the tail rows of two conv states.

### 35 Small tables on the card, not in host memory
- **What:** the tables a product's kernels index with (row numbers, bounds, expert pointers, flags) are written by the host for every launch.
  Read where they lie, in page-locked host memory, every block that asks for an entry waits for the link. A kernel copies the launch's tables to
  the card first, and the products read the copy. A plain copy would queue behind the experts on their way up; the kernel runs in its place in
  the stream.
- **When:** every launch of a long chunk's rounded expert products; Inkling's sum of a row's pairs.
- **Where:** `oldgpu::fetch` in `src/oldgpu/rows.cu`, `tables_card_` in `src/oldgpu/row_experts.cpp` (Inkling 2, NemoChonk, Nemotron),
  `off_` in Inkling's `Stage::moe`. Qwen4 and Flash-Next have had it as `fetch_table` in their runtime.
- **Measured,** GTX 1080 (PCIe 3.0 x8): rounding 2,560 rows of 2,304 values by row numbers takes 0.130 ms with the numbers on the card and
  1.36 ms with them in host memory; the sum of 4,096 rows' pairs 5.0 against 5.5 ms. On an RTX 2070 SUPER with an idle link the same rounding
  takes 0.088 against 0.113 ms. Inkling 2 Mini with this and 27's change above: a cold prompt of 8,190 tokens 24.6 to 15.4 s on the GTX 1080,
  same logits. Not measured by itself in a model run, and not yet timed for NemoChonk. Nemotron's sum of a row's pairs, 8,000 tokens read on
  the GTX 1080 (traces): 376 ms with the flags in host memory, 217 with them on the card, and 59 once the kernel is compiled for 6 experts a row,
  so that a thread keeps their places in registers and not on its stack.
- **How to find it:** in a kernel trace a small kernel whose time does not fit its bytes (here 873 us to round a few thousand rows, about 20 GB/s
  on a card with 320). Time it alone with its index arrays in host memory and on the card.

### 28 A block keeps its weights while many rows pass
- **What:** a small FP32 product that a chunk repeats for every row (Inkling's controllers: 2,304 outputs of rank 64, four of them a looped
  layer) read its weights again for every four rows. Now a block lays the weights of 64 outputs into shared memory, by columns so that a warp's
  lanes read side by side, and keeps them while up to 128 rows pass. A thread has an output and adds the products in the order the old kernel's
  warp added them, so the bits are the same.
- **When:** 16 rows or more. For 4 rows a block the new kernel is slower than the old one, for 8 equal: fewer rows keep the old kernel.
- **Where:** `ctrl_up_kernel` in `src/models/inkling2/oldgpu/kernels.cu`.
- **Measured:** four controllers over 512 rows, both of their kernels: RTX 3070 2.7 to 1.2 ms, RTX 2070 SUPER 3.7 to 1.6 ms, GTX 1080 7.2 to 3.9 ms.
  Inkling on a GTX 1080 (PCIe 3.0 x8, 180 W) read a cold prompt of 1,999 tokens 4.0 % faster (6,585 to 6,331 ms) and one of 8,191 tokens 4.0 %
  faster (27.4 to 26.4 s); on an RTX 3070 the 8,191 tokens 13.5 % faster (4,859 to 4,282 ms); writing unchanged (8f95abf37).
- **What did not help,** each with the same bits: a thread an output with the weights read from the card's memory row by row (slower, 2.9 to
  4.7 ms on the RTX 3070), more rows for one read of the weights by the old kernel's warps (no gain), outputs written side by side (no gain).
- **Later, with other bits** (a6f43c150, c294610a7; [Inkling's accuracy run](INKLING2.md#the-controllers-sums-against-the-exact-arm) passed): what bounds these products is the order of
  their sums, not the reading. The down product with every row read once in the old order was slower (2.41 to 3.03 ms for a controller
  over 8,192 rows on an RTX 3070). With an order made for it, a warp a tile of 8 rows and 4 outputs, the lanes' sums folded in halves
  (Basalt-Ampere's butterfly) and each sum in two halves, it takes 8.09 to 4.73 ms for three controllers on the RTX 3070 and 27.39 to
  10.83 ms on a GTX 1080, with no more error against FP64. The up product with an output's weights in registers and sums of 16 chains:
  4.59 to 3.23 ms and 12.77 to 7.13 ms. Tried and left: one chain a lane (three times as fast on the GTX 1080, 9 % more rms error),
  even and odd fours (1.8 times), an up product of 8 chains (5 % more error). The fold alone keeps the bits and is what the router's
  product of a chunk now uses (09c63ddb0: 2.11 to 1.09 ms on the RTX 3070).
- **Gemma 4's router** takes a prompt's rows in tiles from 32 rows on, in the order of the kernel for few rows, so with its bits (`router_tile_kernel`
  in `src/models/gemma4/oldgpu/kernels.cu`): 64.5 to 19.6 us a token in the same trace.
- **How the bits were kept:** a hash of the old kernel's outputs in the kernel test, written before the kernel was changed.

## Memory for the chat

### 19 K/V that grows with the chat
- **What:** K/V takes VRAM as the chat grows. Until then experts use that room.
- **When:** a large `--max-context`, and experts missing on the card. A dense model has no expert places to give back.
- **Where:** `src/oldgpu/growing_kv.*` over `core::PooledKv` and `core::KvReservoir`; Qwen4's runtime calls it itself, a model with
  `RoutedExperts` sets `Setup::kv` and asks `hold_kv()` before each feed. The caches' row format is the model's.
- **Measured:** Qwen4, context 131,072: GTX 1080 Ti 3,296 to 5,043 experts at the start, 49.6 to 51.6 tok/s. Two cards 91.9 and 93.0 to 95.2 and 95.6
  tok/s (79fe2b438, 6629b6519). Same bits.
- **Measured, Inkling:** context 131,072, GTX 1080: 263 to 1,154 experts at the start, 14.9 to 24.6 tok/s after 300 tokens, 12.4 to 19.0 after
  32,000 (ec3e3d813, b7956fb2a, one run each). Same bits.
- **A long chunk's lent places (5)** lie before those the K/V can take. Where the full K/V leaves too few, Inkling reads shorter chunks.
- **NemoChonk:** its attention rows and the indexer's, 9,248 bytes a token in fp16, 5,280 in fp8. Same bits. With a helper at
  a context of 262,144 in fp8 a start holds 0.03 of 1.31 GiB of K/V (6d9ecf0d0). What the growth itself brings in speed is not measured.
- **NemoChonk, experts in VRAM at the start** (fp16; ec3e3d813 with the whole K/V, 42a40f19c with the growing one):

  | Cards | Context | Whole K/V | Growing K/V |
  |---|---:|---:|---:|
  | RTX 3070 with RTX 2070 SUPER, split | 262,144 | 977 and 914 | 1,335 and 1,273 |
  | the same, helper | 131,072 | 425 and 1,949 | 779 and 1,949 |
  | RTX 3070 alone | 49,152 | 509 | 636 |
  | RTX 2070 SUPER alone | 49,152 | 460 | 209, or 597 with a few dozen MiB more free |

  A step of 2,048 tokens costs 0.5 to 0.7 ms a card when the chat reaches it, the first 24,000 tokens at once 5 and 19 ms (split at 262,144,
  one run on 61b786fa4).
- **The 209 above:** where the full K/V leaves too little room for a chunk of 8,192 rows to borrow (5), the chunk keeps buffers of its own and the
  start has some 380 experts fewer: a card alone with a context from about 50,000 on. The start prints the MiB needed and free.
  Tried against it: the longest chunk that does borrow. It reads long prompts slower and is not in. RTX 2070 SUPER alone, fp16, PCIe 3.0 x8,
  two runs each, same tokens, faf522d23 against the trial. At 61,440, 8,192 rows of its own against 7,168 that borrow (209 and 587 experts): 12,000
  tokens cold 15.0 and 15.4 s, 16,384 in two and three chunks 18.6 and 22.6 s, turns of 616 and 4,000 tokens the same, 128 tokens written after
  the first turn at 33.1 and 34.9 tok/s. At 122,880, 4,096 of its own against 3,072 that borrow (380 and 592): 12,000 cold 18.2 and 22.5 s, a turn
  of 4,000 5.0 and 7.2 s, written 36.0 and 37.4 tok/s. Each chunk uploads the experts off the card again, and that outweighs what they bring.

### 20 K/V in RAM and in INT8
- **K/V in RAM:** pays only where attention reads a few chosen blocks of the past: Qwen4, Flash-Next, NemoChonk. Full attention reads every cell for
  every token, over the link. Code: `src/models/qwen4exp/oldgpu_history.*`, `--kv-resident`. GTX 1080 with 120,000 tokens in use: 39.9 to 42.3 tok/s,
  but 45.4 to 44.3 at 4,000. Same bits.
- **K/V in INT8:** half the room. It changes the output and needs a KL comparison. Inkling: `src/models/inkling2/oldgpu/cells.cuh`, the kernels
  take the format as a template argument. It costs that model accuracy measurably, so FP16 stays its default ([INKLING2_KV.md](INKLING2_KV.md#kv)).
  Qwen3.6-35B-A3B: `--kv int8`, codes of 8 bits with a scale for each 32 values (`src/oldgpu/attend.cu`, `attend_cores.cu`),
  272 bytes a cell in place of 512. Qwen3.6 UD-IQ2_M on an RTX 3060, cc16aab6b, 1,280 scored rows: against FP16 the first choice is equal
  in 98.98 % of the written rows (KLD 0.00114) and 99.06 % of the read ones (0.00229), no more than two FP16 programs differ; reading
  is 1 / 3 / 4 % slower at 2,048 / 8,192 / 16,384 and writing level to 2 % slower, on a card that holds every expert either way. Its gain,
  experts that keep their places at a long context on a smaller card, is not measured, so it is off unless asked for. Qwen3.8-27B
  shares the attention and refuses the option until it has run there.
- **Full attention with its K/V in RAM, `--kv zha`:** the card holds summaries of every 64 keys, and a row reads only the chunks they rank best.
  For chats too long for the card; it changes the output more than INT8. The method and most kernels are CrownedSilverFox's (PolyStrata #336, commit
  8d510bf9e, MIT, after arXiv 2610.42112). Code: `src/oldgpu/zha*`, which takes any model with 128 values a head and three query heads for a
  key/value head ([INKLING2_KV.md](INKLING2_KV.md#a-longer-chat-than-the-card-holds), with its accuracy).

### 21 Park chats in RAM
- **What:** another chat comes, and the first one's K/V and state wait in RAM. Its next turn reads only the new text.
- **Where:** the model implements `cells()`, `copy_cells()` and `move_cells()`; the server does the rest. Same bits as a chat that stayed.
- **The copy** (`src/oldgpu/cell_copies.*`, Tegel's own): most of the time goes into pages the kernel gives out and clears one by one on
  one thread, not into the link. Four threads fill the RAM from page-locked pieces of 4 MiB while the card sends the next ones, every card at once.
- **Checkpoints are handed over, not copied:** a parked chat takes the page-locked blocks its checkpoints already lie in (upstream 1b190d5af and
  2c3e59a12, slow4cyl; here with the disk tier on too, and for models without batch slots). Inkling, GTX 1080, chats of 7K tokens with 244 MiB a
  checkpoint, ABBA: going back to a chat takes 53 to 387 ms less, of 528 to 924. The next long prompt may take up to 0.9 % longer, because its
  checkpoints find no page-locked block free.
- **What comes back stays:** the RAM copy of a chat that returned is kept while there is room, and its next park copies only its new tokens.
- **On its way to disk it does not hold up the next chat** (`src/program/serve/park_route.hpp`): a chat for which the RAM cache has no room is
  copied to RAM all the same and written by the disk tier's thread, as long as its queue and the RAM above the reserve allow it. Before, the next
  request waited for the drive. Flash-Next, RTX 3070 + RTX 2070 SUPER (split), context 49,152, two chats of 10,000 to 12,000 and 42,000 to 44,000
  tokens in turns, 594 to 735 new tokens each, ABBA, the ten switches that wrote to the drive: 2.27 s until the first token before, 1.75 after.
  Reading the new text beside the write takes 3.5 % longer, which is in the 1.75. The route by copy is Basalt's; when it is taken is Tegel's.
- **How many:** eight chats share half of the RAM that is left after the load. One log of two days, in which several agents
  shared one slot, is the hard case: 717 of 752 requests went to another chat than the one before. The last chat alone in RAM would have served
  45 % of them, three 86 %, five 96 %. Who stays in one chat pays nothing: a chat is copied to RAM only when another one wants the card.
- **The start is stored once:** chats of one client begin with the same system prompt and tools. The first one parked makes a start of the cells
  below its root checkpoint; the buffers of the others have it as their head, and nobody writes it (`ConversationStart`). The last used one stays
  when no chat has it. A start holds a copy of the running state, so one is made only where the cells below the root take more than that: from about
  7,400 tokens for Inkling, 3,100 for Qwen4, 1,600 for NemoChonk (fp16 K/V, calculated). Where two system prompts part early (a date, a folder), the second one's checkpoint is taken there, so the third chat gains
  first. Replaying that log (calculated): text read again, in % of all, falls from 116 to 54 for NemoChonk with 6.6 GB for parked chats,
  and from 93 to 38 for Qwen4 with fp16 K/V and 17 GB. Tegel's own.
- **A shared start changes no bit:** a chat must get the bits of one read from its first token, wherever the server divided that read. Two things
  could move with the place of a cut, and both are fixed by the prompt alone now. (a) The arithmetic: up to 64 tokens exact, longer rounded.
  It goes by the piece of the prompt (the system prompt, the rest up to the turn's end, the tokens after that; `PromptPieces`), not by what is left
  of it to read, and the session tells the runtime (`Conversation::reading(tokens, rounded)`). A read is divided between the first two only
  where one of them is short. The tokens after the turn's checkpoint stay a piece of their own: a reply that is asked again reads only those,
  and must come out as the first time. (b) Blocks: Qwen4 and Flash-Next compute neighbouring rows of a long prompt together (the recurrence 16 on FP16
  tensor cores, the attention 8 on every card), counted from where a read begins. The runtime says so (`Conversation::block_rows()`, from the
  kernels' own constants), and a start ends at a multiple of it: at most 15 tokens are read again. The other models' kernels give a row the
  same bits wherever a prompt is divided, which their kernel tests check. `shared_start_bits_test` sends whole requests to a model whose rows
  are digests of all this. Tegel's own.
- **A dropped reply is read ahead:** a client that sends replies back without their thinking makes each turn read the last one again: on NemoChonk
  (two cards, a chat of 16K, a reply of 473 tokens) the turn's prompt takes 1,168 ms, without the reply 207. The idle engine reads it half a second after the
  reply. The server renders how the next prompt will begin; the engine puts the cells past the turn's checkpoint and the running state aside, reads, and
  either the next request goes on from there or all of it is put back. Bits: only a piece of more than 64 tokens is begun, so its arithmetic is
  certain, and the part ends at a multiple of the kernels' block from the checkpoint. `read_ahead_test` compares cells, state and answers
  with a server that does not read ahead. Another chat's short request that comes into the read had its first token after 309, 330 and 369 ms, against
  304, 318 and 344 after a cancelled read: within the spread, but three runs do not rule out about 10 ms more. Who gains: the chat page, which drops the thinking; not opencode over chat completions,
  which sends it back. Not on Qwen4: its server always has a batch slot. Tegel's own.
- **Gap:** a chat read back from disk has its cells to itself, and so has one that read the same words on its own.

### 49 Checkpoints that leave from where the state lies
- **What:** the server saves a chat's running state (recurrences, rings, convolution tails) after a turn and inside a long prompt, and the model goes on
  meanwhile. For that it used to snapshot the state into a buffer on the card, as large as the state, which lay idle between saves. Now the pieces
  leave from where they lie, up to 4 MiB at a time in the order in which the model writes them, and the model's stream waits, before it writes over
  a piece, for that one and those before it. The buffer's room goes to experts, or to the context of a dense model.
- **When:** the model has a state beside its K/V. A buffer was as large as this (calculated from the packs, at any context): Inkling 244 MiB, Gemma 4 300,
  Flash-Next 113, Qwen4 63, Nemotron 48, NemoChonk 30 a card and 11 for its drafter, Hy4.1-flash 23.
- **Where:** `include/basalt/core/leaving_state.hpp`; a stage names it in `leaving()` and calls `before_write()` with the memory it is about to write.
  It goes by addresses, so a chat switch, a window that changes places with the state before it, and a copy set aside need no rule of their own.
  A checkpoint whose host blocks could not be page-locked is made at once, as before.
- **Take care:** a write that is not announced spoils a checkpoint without a sign. `leaving_chat_test --model PACK` holds the copies up, runs what can
  follow a checkpoint, and asks for every piece that changed whether it was announced. Nemotron passes on a GTX 1080 (`--spec 4`, context
  36,864): 46 pieces, all of them asked for after a token, a window and a cut copy. A pass over several chats announces the state of each of
  them, not of the current one alone; with `--max-running 2` the test runs such a pass. Qwen4-35B-A3B UD-IQ4_XS passes on a GTX 1080, all 41
  pieces, and fails there without that. Inkling 2 Mini IQ4_NL passes there too (9ecc3e190), with two checkpoints inside a read of 18,000 tokens;
  before, the test's read fitted one chunk and took none. For the block drafter's context `oldgpu_dflash2_test` does the same without a model.
- **Muse** keeps the buffer: it is dense and lies on the card whole.

## Drafting

### 22 Lookup drafting
- **What:** where the reply repeats earlier text, the tokens that followed there are checked in one window. No extra model, no VRAM.
- **When:** files written again, quoted code. New text gains nothing. A window must cost far less than its rows one by one: 15.
- **Where:** `src/spec`, `src/model/conversation_session.cpp`; the model gives `window_rows()` and `keep()`, and `lookup_rows()` where a window of
  copies may be longer than a drafted one.
- **Measured,** a file written again / new text, against plain:

  | Model | Cards | Repeated | New text | Commit |
  |---|---|---|---|---|
  | Qwen4, 1,900 tokens before | RTX 3070 | x 1.76 | x 0.996 | 5988a11ac |
  | the same | GTX 1080 (PCIe x8) | x 1.71 | x 1.006 | 5988a11ac |
  | Flash-Next, 1,900 tokens before | RTX 3070 + RTX 2070 SUPER | x 1.59 | x 0.997 | 5988a11ac |
  | NemoChonk | the same, helper / split | x 1.59 / 1.50 | x 1.00 / 1.01 | 3cf8397c8 |
  | Nemotron, 2,700 tokens before | the same, split | x 2.00 | x 0.99 to 1.07 | 8a1cabd39 |
  | the same | RTX 3070 | x 1.49 | x 0.98 to 1.01 | 8a1cabd39 |
  | the same | GTX 1080 (PCIe x8) | x 1.57 | x 0.99 to 1.02 | dc6167b95 |

  Nemotron's new text is four replies: a story, a file explained, new code and a table
  ([NEMOTRON_CASCADE3.md](NEMOTRON_CASCADE3.md#windows-for-repeated-text)).

- **Wider windows of copies:** Muse checks up to 32 copied tokens in one window, 16 before (`kLookup`). With MLPs in host memory a window costs one
  crossing of them whatever its length. RTX 3070 alone, 39 of 52 MLPs in host memory, the server, a file of 2,742 tokens written again, 900 tokens,
  two runs each: 56.5 s to 47.3 s for the request, the same text (31a451e29 against 214b5977c). 624 of the 915 tokens came in whole copied
  windows, 39 of 16 rows before and 20 of 32 after. New text is equal (one card -1.5 %, two cards -0.6 %). The 27B's window has 4 rows.
- **The full width is timed once, whatever a guess says:** the price of a width not timed yet is a line through two near ones, and where windows of five
  rows paid, 16 was never tried. A copy likely to hold now takes its full width three times first. Nemotron on a GTX 1080, a file written again:
  11.8 to 9.9 ms a token (3ffc6242d; [times](NEMOTRON_CASCADE3.md#experts-that-follow-the-reply)). Not where a model states its prices (NemoChonk,
  Muse, the 27B without its layer drafter) and not where windows are not timed (the Qwen4 models, `--reproducible`). The other models take it too
  and have not been timed with it.
- **Every request's copies earn their width** (`WideCopy`, upstream 8d3a3c66b, there for sampled and constrained requests alone): they start at the
  drafted width, double while they hold and halve when a wide one breaks off. It acts where a model's copies may be wider than its drafts and
  are not read as a prompt: NemoChonk, Nemotron, Muse, and the 27B where its few-row kernel runs (`oldgpu_copy_windows_test`).
  NemoChonk and Nemotron check up to 16 copied rows so, 4 before. NemoChonk on an RTX 3070 and an RTX 2070 SUPER as a split, FP16 K/V,
  `--max-context 262144`, two runs a side (31e69fbbb against 51bc3e03a), the same texts: 512 tokens that repeat code of a chat of 22,500 tokens
  5,395 and 5,360 ms in place of 5,653 and 5,698, at 23,756 tokens 5,297 and 5,325 in place of 5,949 and 5,873; 256 tokens of prose level. The full
  width at once was no better on a GTX 1080 with Nemotron, 32 rows gave no more than 16, and prices stated for the widths made it worse.
- **Room for the rows:** what a recurrent layer reads of a window is kept until the server says how many rows stay. With memory of its own
  that is 5 MiB a row on each of the two cards in NemoChonk: 16 rows took ten experts' places a card, and a cold read of 22,500 tokens took 14.08 and
  14.05 s in place of 13.76 and 13.79. It now lies in the buffers of a prompt piece, 512 rows of which a written step uses 16 at most: the
  same places as before, and that read is not slower.
- **Each reply starts with little trust in copies:** the policy (`DraftPolicy`) outlives requests, and after a file written again the next short
  reply kept trying copies that did not hold. A new reply keeps two windows' weight of such successes, and all it knows of failures. Simulated:
  a JSON answer of 46 tokens after a file costs 5 to 8 % over plain writing instead of 10 to 15 %; a file written again costs the same.
- **Output:** the same tokens. The bits of a row must not depend on the rows beside it.
- **Copies read as a prompt** (`--copy-window ROWS`, off by default, up to 256; the idea is strata-relic's, KyokoTanaami, MIT, which verifies
  copied text in wide windows; written new here). A lookup window has 4 rows because the rows' path is exact and costs by the row. A long chunk
  costs about 170 ms and then 1 ms a row, in a prompt's arithmetic. So a copy that has held is verified in windows of up to ROWS tokens that are
  read as a prompt is. The width is earned (`HeldCopy`): a copy that held `s` tokens holds `w` more with a chance of `s / (s + w)`, and the width
  with the most tokens a millisecond of the server's own measured rounds is taken; the first wide window comes after a quarter of the session's
  widest (64 tokens of 256, also behind a short proposal), and a wide window that broke off doubles that wait.
  - **Why it gains, and what the single rows are for.** A wide window is fast because its rows are rounded as a prompt's are: above 64
    tokens the dense products take activations in 8 bits (13), RTX cards take FP16 attention (14) and a chunk's rows are rounded once for
    its experts (43). Up to 64 tokens a feed takes the rows' path, exact and with a written row's bits, but at a row's price for each row:
    a copy verified that way is the lookup with wider windows, not this option. So the gain and the other bits are one thing. The single
    rows at the end of a copy do not make the text the unflagged one; they are there for the token behind the copy alone.
  - **Where a copy ends:** the token behind a copy is no copy, and it is where the model is least sure. The cards go back to the copy they set
    aside before the window (recurrent state, K/V by position) and read the kept rows again: the whole blocks of 16 as before, which gives the
    same bits as the first read (`--diag-copy-check`: 65 of 65 windows the same), and at least the last 64 kept rows as single rows, the last
    one alone. The token behind the copy is drawn from that row, with the draw the window gave it; a window that held to its end ends the same
    way unless the copy goes on with the token its last row chose. Log probabilities and a guard's second draw read the rows before it as the
    window computed them.
    A copy that was cut can be cut again at an earlier row, when the reply's end token lies inside the kept rows. The rows read again
    therefore keep no state-before of their own, as a lookup window would: the set-aside copy stays the one from before the copy window, and
    the second cut gives the bits of a single cut there (`qwen4exp_copy_cut_test`, on a card). The server's status names the option under
    `rounding`, with the others that change output.
  - **Measured, the earlier form** (windows only, no single rows after a break; not what the flag does now), Qwen4 UD-IQ4_XS, a file written
    again with small changes, greedy, the server, one timed run, tokens a second, first ask / second ask (7f505a359 with the runtime's
    change; single card a9d777965040, pair 212cca9897ae):

    | Cards | Text | Lookup | Lookup + drafter | 64 rows | 128 rows | 256 rows |
    |---|---|---|---|---|---|---|
    | RTX 3070 | Python, 1,793 tokens, one name in 6 places | 156 / 155 | 155 / 155 | 292 / 288 | 300 / 296 | 302 / 299 |
    | RTX 3070 | C++, 3,018 tokens, 3 changes | 155 / 154 | 151 / 151 | 343 / 342 | 386 / 384 | 438 / 446 |
    | RTX 3070 + RTX 2070 SUPER, split | Python | 186 / 187 | 187 / 187 | 465 / 473 | 380 / 447 | 391 / 422 |
    | the same | C++ | 187 / 188 | 178 / 183 | 581 / 572 | 447 / 450 | 540 / 529 |

    Every arm wrote the same text. The Python text broke 6 windows a reply, the C++ text 3.
    These runs are from before the last 64 kept rows were read as single rows, and the pair's from before copy windows left the short
    prompt's help between cards. The pair with both (590c16ae820c, timed, two runs a width, first ask / second ask):

    | Text | 127 rows | 128 rows | 256 rows |
    |---|---|---|---|
    | Python | 252 / 289 and 238 / 279 | 257 / 272 and 258 / 272 | 294 / 341 and 302 / 347 |
    | C++ | 243 / 269 and 244 / 249 | 235 / 248 and 215 / 239 | 381 / 374 and 403 / 371 |

    The step between 127 and 128 rows is gone (it was 678 against 441 on the C++ text). The single rows after each break cost the pair
    much of what the windows gave: 256 rows now write 1.6 to 2.1 times the lookup's 187 of the table above, where 64 rows wrote 2.5 to
    3.1 times. The lookup alone was not timed again with this program.
  - **Output: not the same bits.** Rows inside a wide window are a prompt's rows (8-bit products, the prompt attention), so the reply may differ
    from the one written without the flag. It is the difference between a text read as a prompt and the same text written row by row, which
    the next request's read of this reply has too. That is why it is a flag, off by default, refused with `--reproducible`, and not in setup. An
    ordinary prompt and a reply without long copies keep their bits.
  - **The price, measured:** 21 public texts to write again with small changes (licences, standard library documentation), greedy, 20
    alternatives a token, RTX A4000, 16 texts with copied stretches of 200+ characters, 60 to 65 ends of a copy. KLD of the flag's row against
    the row written without it, over the texts with a one-sided 95 % bound; the limits set before the runs were an upper bound of 0.002 and
    the likeliest token the same in 99.7 % as the lower bound:

    | Read as single rows where a copy ends | The row behind a copy: KLD, bound | the same token, bound | 32 rows from there: KLD, bound | Replies that part |
    |---|---|---|---|---|
    | nothing (the window's own row) | 0.0046, 0.0101 | 96.9 %, 92.9 % | 0.00034, 0.00060 (42 texts) | 2 of 21 |
    | the last row | 0.0022, 0.0054 | 98.3 %, 95.2 % | 0.00014, 0.00028 | 1 of 21 |
    | the last 32 rows | 0.0016, 0.0039 | 100 %, 100 % | 0.00008, 0.00019 | 0 of 21 |
    | the last 64 rows (what is built) | 0.0006, 0.0014 | 100 %, 100 % | 0.00004, 0.00007 | 0 of 21 |

    The first two forms did not hold the limits on the row behind a copy, which is why the 64 rows are read again. On these 21 texts that form
    held them; on all 42 texts (35 with copied stretches, 173 ends of a copy) it does not hold the one for the likeliest token:

    | The built form, 42 texts | Rows | KLD, bound | the same token, bound |
    |---|---|---|---|
    | The row behind a copy | 173 | 0.0008, 0.0014 | 99.4 %, 98.4 % (one row) |
    | Rows 1 to 31 behind it | 4,546 | 0.00008, 0.00017 | 100 %, 100 % |
    | All rows from the first copied stretch | 60,032 | 0.00003, 0.00004 | 99.995 %, 99.990 % (three rows) |

    3 of the 42 replies part from the one written without the flag (one at the row behind a copy, two elsewhere); before the rows were read
    again 6 of 42 did. So the flag stays off by default: it is for those who take a reply that may differ in a token for the speed.
  - **Where it pays, beside exact windows of 8 rows** (RTX 3060 at 100 W, UD-IQ4_XS, greedy, the engine's own time, each arm twice in the
    order A B B A, a35559c17; the same tokens in every arm of every text):

    | Texts | Tokens | Without | `--copy-window 256` |
    |---|---|---|---|
    | 21 texts to return with small changes | 33,093 | 135.5 / 135.7 | 190.9 / 190.8 |
    | of them 16 code files with one name changed | | 150 to 164 | 220 to 307: 1.45 to 1.94 times |
    | of them 5 licences quoted in pieces | | 66 to 85 | 0.92 to 1.00 times: the worst 80 to 74 |
    | 16 ordinary answers (prose, questions, new code, chats) | 8,930 | 67.9 / 68.0 | 67.8 / 67.8 |

    A text quoted in pieces lost because each copy held just long enough to be tried wide and then ended: every wide window of such a
    reply broke off. So from the second wide window that breaks off in a row within a reply, the next waits for a copy twice as long as
    the one that just broke (at most 256 tokens), and a wide window that holds clears the wait. The same card, the five licences, 5,422
    tokens, each arm twice (the arm without the flag is a35559c17's, the two others 98d56a6ac's parent 40553aa94 without and with the wait):

    | | Without the flag | 256, before the wait | 256, with the wait |
    |---|---|---|---|
    | The five licences | 79.8 | 76.2 (0.956 times) | 80.1 (1.004 times) |
    | The worst of them | 79.6 / 80.0 | 72.9 / 73.7 | 80.4 / 79.6 |
    | All 21 texts | 135.5 / 135.7 | 192.7 / 191.6 | 196.0 / 194.1 |

    The 16 code files together are level with the wait (0.991 times, inside the spread of two runs); single files moved by up to a tenth
    either way. An ordinary answer copies nothing long and loses nothing.
  - **Not the same from run to run.** How wide a window is follows the times the server measures, and what is read wide is read in a
    prompt's arithmetic. So with the flag two runs of the same request can differ: here 1 of 126 replies did (one of four runs of one
    text; the other three and both runs without the flag wrote the same tokens). Setup may offer the flag to those who edit files, with
    these figures and the plain sentence that a reply can differ, also between two runs.
  - **On a pair of cards, with the drafter beside it** (RTX 3070 + RTX 2070 SUPER, split, UD-IQ4_XS, the DFlash 2 list drafter and the
    lookup in both arms, greedy, the server's own tokens a second, loads in the order without, 256, 256, without; e179a0cf5,
    223199bcd795):

    | Task | Without, two loads | 256, first load | 256, second load |
    |---|---|---|---|
    | A Python file of 7,600 characters returned with one name changed, first ask | 252.0 / 251.7 | 335.4 | 266.2 |
    | the same, asked again | 254.6 / 254.6 | 377.6 | 260.4 |
    | A C++ file of 9,600 characters returned with three changes, first ask | 252.2 / 252.7 | 499.5 | 465.7 |
    | the same, asked again | 253.8 / 253.4 | 502.2 | 491.8 |

    The Python file is unsteady: the same program gained a third in one load and a few percent in the other, because the width follows
    round times that few rounds had measured. Twelve chat answers of 300 tokens (four of them behind 2,000 tokens of prompt) in the same
    four loads: +0.13 % in the mean, the slowest -2.7 % inside its own spread of 4.9 % between two loads. In these runs no text changed:
    0 of 48 replies written with the flag differed from the reply without it (24 chat answers timed, 12 untimed, 12 returns of the two
    files). One pair of cards and one model; the default stays off.

### 23 Keep and replay recurrent state
- **What:** a refused draft must leave no trace. K/V rows are written over, a recurrent state is not: keep the state before the window and run it
  again over the kept rows. 22 and 24 need it.
- **When:** the model has a recurrence, convolution tails or ring buffers. Muse has none that need it.
- **Where:** `Stage::keep()` of `mistral5`, `qwen35` and `nemotronh` (the Mamba layers' state and convolution tails); what a window keeps is
  shared, `src/oldgpu/window.hpp`. Inkling needs its tails and rings.

### 24 The model's own drafter
- **Have it:** Qwen4 (`--mtp`), 27B (MTP layer), Muse (DFlash 2), NemoChonk (DFlash 2, `--mtp`). 27B on RTX 3070 with RTX 2070 SUPER, 640 tokens before: 21.9 to 35.2 tok/s
  (15ebd9db8). Qwen4 on a GTX 1080: code 18.7 % faster, prose 6.5 % slower. The policy must be able to stop.
- **Gaps:** a pack with a drafter is refused for Flash-Next. NemoChonk's release has a draft block, its GGUF does not; it takes the block drafter below. Inkling's drafter runs only on
  newer cards; on one 8 GB card a loss is calculated. Nemotron's pack has none.
- **Part of the output matrix:** a draft needs only frequent tokens. 27B reads the first 65,536 rows, Qwen4 a list. Muse's drafter reads all 202,048.
  Qwen4's list of 24,000 tokens is joined by the last 4,096 tokens of the chat. Measured on ten written agent turns (questions made up around
  files of this repository, at least one tool result made up too; not real sessions), 1,418 tokens where a draft was possible: 7.3 % lie outside the list,
  the chat's own tokens bring back two thirds of those, 2.3 % could not be drafted. Those were nearly all in two long explanations, and most of
  them are ordinary words with ids below 80,000. Reading the whole matrix gains about 2 % at most before its cost (calculated): not built.
- **A block drafter for NemoChonk (DFlash 2):** `--mtp FILE` too, from `convert.py --drafter`. It reads the normed inputs of the mixers 5, 21, 39 and 57
  and of the output head, for the chunks that reach into a prompt's last 2,048 tokens. Where the layers divide it lies on the second card and the
  first card's rows cross with the streams; with a helper card it lies there and all of them cross in host memory, so that the main card keeps its
  prompt chunks and, at a context of 262,144 with 8-bit K/V, room for the helper mode at all (calculated: 494 MiB, and 398 to 429 are free there).
  494 MiB kept free with chunks of 8,192 tokens (calculated): its matrices in 4 bits, 36,864 rows of the output matrix (the list's and the
  chat's own); a checkpoint no longer takes 11 MiB more for a copy of its context (49). The windows' prices are timed at the start, every row with another token, since the
  same tokens again would find their experts on the card. Code: `src/models/mistral5/oldgpu/drafter.*`, `src/model/window_prices.*`.
  The figures are on [the model's page](../models/mistral5.md): with a helper code 12 % faster than the lookup alone, a story 3 %,
  chat 5 %. The first build (3e69ecce1) had it on the main card, whose prompt chunks fell from 8,192 to 4,096 rows for want
  of 63 MiB: 17,673 tokens then took 10.1 s in place of 8.7 (with some other work on the PC), more than the drafts won back.
  - **What a step costs** (`--draft-log`, helper, 8-bit K/V, context 262,144, 67a712ca5): 21.2 ms for one row, 30.1 for two, 39.5 for
    three, 49.0 for four, and 2.4 for the drafter after every step. A lost draft costs hardly more than a kept one (two rows 30.7
    and 29.9 ms, three 39.2 and 39.7). A draft pays from a chance of about 0.4. So it is asked for 3 drafts: over the
    recorded tokens of 15 replies a fourth to seventh gave less than its rows cost, except in reasoning (calculated).
  - **Tried over the same recorded tokens, not taken** (calculated, differences under 2 points are the replay's own spread).
    Skipping the drafter's pass after steps that took no draft: one step long it changes nothing, longer pauses lose up to 3
    points, because a low first chance says little about the next (after one under 0.42 the next is over it in 66 % of chat). The
    selector's pair scores times 0.6, which Basalt does for Qwen4 (15ac95124): the same share of drafts held, 0.609 of the first
    ones in chat. Qwen4 was not tried here.
- **A block drafter for Qwen4 (DFlash 2):** `--mtp FILE` also takes a block drafter as a pack of its own (0.42 GB; 224 MiB on the card with the
  head, its selector's codebooks stay in RAM). Code: `src/oldgpu/dflash2.*` (shared with Muse), `block_pack.*` and `block_span.hpp` there, `block_*` in Qwen4's runtime.
  The text is plain decode's. RTX 2070 SUPER alone, UD-IQ4_XS, prompts of 2,078 to 2,244 tokens, 256 written, two starts a side in the order A B B A
  (dd4e259d5): code 79.1 to 103.1 tok/s, chat 80.4 to 87.5, a story 81.9 to 79.5; the second turn of each chat 77.9 to 105.8, 80.3 to 93.5, 83.8 to 81.1.
  With the RTX 3070: code 98.7 to 134.6, chat 98.8 to 111.1, the story 98.6 to 93.0 and 99.6 to 98.8 in its second turn. The drafter takes the
  place of 166 of 2,846 experts on the single card.
  **All these figures are without lookup drafting (22) on both sides (`--suffix-draft 0`),** to study the drafter. Users have the lookup by default. Against
  that default the drafter gives, on both cards (76b070335, five chats of the same kind, first and second turn, two starts a side): chat x 1.14 and
  1.20, code x 1.37 and 1.45, a short answer x 1.13 and 1.21, two stories x 0.98 to 1.00. These chats repeat little. In work with tools, whose
  replies quote files, the lookup alone brings much of the gain, so a figure for that must be taken against the default.
- **A drafter that rests.** On a story half of the drafts are kept, which does not pay, and the policy kept drafting: its rule was "not slower than
  plain rounds", and the windows' times vary by more than the difference. A model can now hand the policy a gain (`ModelSession::draft_gain`, Qwen4
  with a block drafter: 3 %): drafting goes on only when it beats plain rounds by that much. A plain round is timed again every 512 rounds, a drafting phase is judged by all its rounds (the running rate of the last few says "gains" after a patch of kept
  drafts), a probe ends after half its rounds when it is below nine tenths of plain, and a reply's first rounds are watched: a chat that turns
  from code to a story stops drafting there. A model that hands in nothing has the old rule. While the drafter rests, the rows of written
  tokens wait on the card and join its context in one pass before the next draft (`Dflash2::Setup::hold`), so a resting drafter costs the experts
  it displaced and little else. RTX 3070 with RTX 2070 SUPER, as above but five chats (3c3ee52a6): the story from 0.944 and 0.991 of plain to 0.984
  and 0.992, a second story 0.996 and 0.991, code 1.371 and 1.449 (was 1.364 and 1.439), chat 1.153 and 1.198 (was 1.125 and 1.214); both sides
  without the lookup.
- **A model's own prices for its windows.** The policy priced a window of t rows by a line through the widths it had timed, and it learned them
  by trying: windows one row wider than the best, and at a start eight rounds in a row without the drafter to time a plain round. Where a model's
  kernels make 3 to 8 rows cost the same, the line is wrong and the trials are lost steps. A session can now hand the policy two numbers for each
  width (`ModelSession::window_shape`: the window's check and the rest of the step; Muse times them at the load, see below). With them
  no width is tried for its price, no plain round is
  timed, and the drafter is asked for the drafts of the widest window that pays, from the first step and after a window that broke off (before,
  as many as the last window had rows, so a window grew a row a step); where a row costs a quarter of a token or more, for two more than the last window kept. Nor does a copy wait for a round of one row any more: without prices
  the policy times one such round before a copy window when none was timed in the last 64 rounds, and it did so with prices too, which cost a
  whole step for one token at the head of a run of copies (one of 39 ms in a 27B's step log, RTX A4000, before ten windows of 16 rows). On
  another card the table's ratios still hold the policy's prices together: what it times moves all widths alike, and a width that has run is
  priced by its own rounds. Only the one row goes by the table alone during a long run of copies, so where a row is cheaper against a window
  than the table says (experts off the card, a slow link), copies that break often are taken a little too readily until a plain round is timed
  again. Above the width up to which every size is worth its rows the policy offers whole tiles only; with prices it also offers a copy that
  ends inside a tile as it is, at the table's price, or cuts it to the last full size, whichever gives more (a 27B's check of 9 to 16 rows costs
  80 to 86 ms against 63 for 8). Such a window is paid for whether the copy holds or not, so with prices a greedy request earns it as a sampled
  one does (`WideCopy`, 22): the first copy stays in the drafter's window, one that held opens the wide one, a wide one that broke off closes it
  for two rounds, and a series goes as wide as the copies. With 16 rows from the first copy three chats of twelve texts had been 2 to 11 %
  slower than with 8 rows (timed, a 27B on an RTX A4000, 256 tokens after 2,048 read; six of 52 wide windows kept one token). Replayed on the
  host through the rule with that run's prices, the twelve texts are 4.5 % faster than with 8 rows in the mean and none more than 0.4 % slower
  (calculated, not timed; the replay proposes no series). Step logs of a dense 27B on an RTX A4000 with the policy before
  (db6c921d9767, 128 tokens written after 2,048 read): 7 of 41 steps were the timed plain rounds; in 15 of 33 steps of the run without them every
  offered draft was kept, so the offer was the limit. Replayed on the host through the new policy: no plain round, and of the windows offered
  68 to 72 of 73 to 78 keep their width. With the prices arriving (fcfe85dea, the same card and file,
  the 27B's new kernels on both sides): 31 steps for 128 tokens after 2,048 read where there were 40, 56.8 tokens a second against 49.2; after
  8,192 read 38 steps against 39 and 45.9 against 46.2, no gain. A model that hands in nothing keeps its
  windows; only its start changes: a plain round's price is the median of single rounds (a reply's first round counts, less its drafter's
  time), two drafted rounds apart until three are known, so a start has no block of plain rounds. It
  does no harm where a plain round is cheap and is meant for models whose plain round is dear (40 ms on the 27B): Qwen4 UD-IQ4_XS with its
  drafter on an RTX 3060, the first two replies after each of two starts, 256 tokens each, order A B B A (3ac61d4b3 against 005bce578): 87.0
  (the cold first arm), 90.1, 90.7 and 90.2 tokens a second, the same texts; the rounds of one row fell from 95 and 102 to 65 and 90 after one
  start and from 20 and 27 to 11 and 16 after the other. No gain is claimed for Qwen4.
  - **Timed at the load.** A model whose prices nobody wrote down has them timed on the running cards with the loaded file
    (`model::time_windows`, shared; Muse uses it): behind a prompt of 256 made-up tokens the model's own window runs at 1, 2, 3, 4, 6, 8, 9,
    12 and 16 rows, twice each, the faster time counts, and the widths between lie on straight lines. 8 and 9 are both timed because
    kernels made for a few rows end there, so a jump shows in the table and the policy prices it; no width is capped by a constant. The
    drafter's pass is timed the same way. The engine log gives the seconds this took and how far the two times of a width lay apart. Not
    under `--reproducible`, where the policy keeps its own first guess. The 27B keeps its written table: with timed prices its twelve texts
    were level on the card the table came from (RTX A4000, off, on, on, off, all replies equal: -0.2 % in the mean, one text 1.9 % slower
    with four more single-row rounds in both loads) and the load took about 2 s longer. Whether timing is better on other cards is not
    measured.
    Muse (IQ3_S with its DFlash 2 drafter, wholly on an RTX A4000, 28 answers of the gate's conversations, 871 to 2,105 tokens read
    and up to 300 written, loads in the order before, with, with, before, the engine's own time; dec922cea, 4a70103c0c68 against
    9aca2b13747b): every answer has the same tokens in the four loads and in a fifth without drafts. All 5,766 written tokens together:
    32.0 and 31.9 tokens a second before, 33.5 and 33.5 with the prices (+4.8 %). By answer the median is +5.2 %, 25 of 28 gain, the
    slowest is -3.0 %, and the plain mean of +12.5 % is carried by five short answers that gain 30 to 115 %. The two loads of an answer lie
    1.0 % apart in the median before (5.3 % at most, and one answer 53 %) and 0.4 % with the prices (2.5 % at most). The table that was timed: 46, 64, 72, 79, 83, 87, 88,
    89 ms for 1 to 8 rows and 114 to 130 for 9 to 16, so the policy now takes 8 rows where it took 3 to 5 while it learned, and 16 rows
    in 68 steps that kept 10 drafts each. The timing took 3.2 s of the load, and two times of a width lay 1 to 3.5 % apart.
    On an RTX 3070 and an RTX 2070 SUPER as a split, IQ3_S, FP32 rows, sixteen answers of 46 to 300 tokens behind 871 to 1,945 read, two
    loads a side (cd976f073826 against 70415ae8a989): the same tokens in all four. All 3,256 written tokens together 104.3 s before and
    101.1 s with the prices (+3.1 %); by answer the median is +1.1 %, ten gain (the most +27 %), five lie within -1.1 % and one of 46
    tokens is 8.1 % slower in both loads. The timing took 5.3 to 5.4 s of the load there. Most of that was the prompt before the windows,
    which went through the kernels for a few exact rows: read as a long prompt is (b02f152a6), the timing takes 2.5 to 2.6 s on this pair,
    8.0 to 8.5 s on the RTX 3070 alone (10.2 to 10.4 before) and 15.6 s on a GTX 1080 with 38 of the 52 MLPs in host memory (20.7 to 21.0
    before).
  - **Kept for the next start.** `--window-prices FILE` (the server names one in the model's cache folder) holds a line of times for each
    model file, set of cards with driver, power limit and link, CPU, program file and placement they were timed on
    (`model::window_prices`). A start that finds its line reads it; any other one, also with a damaged line, times and writes its own. The
    engine log says which it was. Muse IQ3_S with its drafter, 16,896 context, seconds from the start to ready:

    | Cards | Before | First start | From the second on |
    |---|---|---|---|
    | GTX 1080, 38 of 52 MLPs in host memory | 27.9, 28.2 | 22.9 | 7.2, 7.2 |
    | RTX 3070, 40 of 52 MLPs in host memory | not timed whole | 14.4 | 6.6, 6.6 |
    | RTX 3070 with RTX 2070 SUPER | 11.8, 8.3 | 7.1, 9.1 | 3.0 to 3.2 |

    The replies have the same tokens in every start of a setup. On two cards the times that the first card's work ahead goes by
    (`WorkAhead`) come from the same windows and stand in the line too. Without them the first reply after a start that read the prices
    was 5 % slower (200 tokens in 6.74 to 6.76 s against 6.35 to 6.43): it offered other widths and the drafter then rested for 16 rounds.
    With them it takes 6.38 s after either start, and on two more texts 0.3 and 0.7 % longer than after a timed one (10ede98c0).
    Why not one written table and the replies' own times: replayed on 1,562 logged steps, a table of other cards costs 0.5 to 8 % of the
    writing time and the policy does not get over it, since it never tries a width that the table calls dear; no table at all, as before
    the timing, costs 1 to 2.4 % and 3 to 5 % of the first 100 steps, after every start (calculated, not timed).
- **The 27B's block drafter against llama.cpp, by text.** One RTX A4000 at its 140 W limit, Qwen3.8-27B UD-IQ3_XXS with the DFlash 2
  drafter, Tegel d15290d81dca with `--spec 8 --kv fp16` (the model's prices, above) against llama.cpp b13708 with its best count of
  drafts (5 a step). Twelve texts, 2,048 tokens read cold, then the same first 32 tokens of the reply given to both and 256 written; one
  run a text (job dense-d12c). Tokens a second, drafts kept of offered, steps, tokens a step and ms a step; for Tegel also how many
  of its steps were windows from the prompt lookup (22), counted in the step logs of the same program on the same texts (job dense-d5):

  | text | llama.cpp | | | | | Tegel | | | | | | reply |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | | tok/s | kept | steps | tok/step | ms/step | tok/s | kept | steps | of them lookup | tok/step | ms/step | |
  | chat_a | 76.1 | 208 of 232 | 48 | 5.33 | 70.1 | 80.7 | 213 of 300 | 44 | 2 | 5.82 | 72.1 | differs |
  | code_cpp_model | 48.2 | 180 of 363 | 76 | 3.37 | 69.8 | 48.0 | 181 of 401 | 82 | 4 | 3.12 | 65.0 | same |
  | code_go_http | 71.2 | 205 of 248 | 51 | 5.02 | 70.5 | 97.0 | 220 of 261 | 40 | 23 | 6.40 | 66.0 | differs |
  | code_cuda | 73.4 | 206 of 240 | 50 | 5.12 | 69.7 | 93.0 | 219 of 273 | 41 | 20 | 6.24 | 67.1 | same |
  | prose_novel_en | 50.5 | 184 of 353 | 72 | 3.56 | 70.5 | 40.6 | 165 of 448 | 92 | 2 | 2.78 | 68.5 | differs |
  | prose_docs | 60.0 | 195 of 296 | 61 | 4.20 | 69.9 | 66.6 | 207 of 355 | 54 | 2 | 4.74 | 71.2 | differs |
  | prose_legal | 41.7 | 169 of 430 | 87 | 2.94 | 70.6 | 39.3 | 163 of 479 | 94 | 1 | 2.72 | 69.2 | differs |
  | prose_bash_manual | 66.1 | 201 of 267 | 55 | 4.65 | 70.5 | 87.5 | 214 of 280 | 43 | 21 | 5.95 | 68.0 | same |
  | prose_python_reference | 53.8 | 188 of 330 | 68 | 3.76 | 70.0 | 63.9 | 201 of 366 | 58 | 15 | 4.41 | 69.0 | same |

  Over the nine: 17.31 ms a token for llama.cpp and 16.27 for Tegel (57.8 and 61.5 tok/s by the mean of the times; 60.1 and 68.5 by the
  mean of the rates); Tegel is ahead on six, level on one and behind on two (the novel and the legal text, whose replies differ from
  llama.cpp's after the given start, so their drafts are not the same question). On the four texts with the same reply in both engines:
  17.1 against 14.7 ms a token (58.5 and 67.9 tok/s). Three texts are left out because Tegel's reply ended at the end-of-turn token
  before 256 (chat_b after 63 tokens, chat_c after 95, code_python after 50) while this harness makes llama.cpp write on past it
  (`ignore_eos`). Every Tegel reply is the plain one's, token for token (24.7 tok/s plain). A step costs the same in both engines, 65 to
  72 ms; the whole difference is in the tokens a step. Part of that is not the block drafter: Tegel also drafts from the prompt
  lookup, which this llama.cpp arm does not, and on the four texts where Tegel leads most (go, cuda, bash, the Python reference) 15 to
  23 of its 40 to 58 steps are lookup windows. On the five texts with at most 4 lookup windows the engines are level on three (chat_a
  80.7 against 76.1, docs 66.6 against 60.0, code_cpp 48.0 against 48.2) and Tegel is behind on the two whose replies differ.
  Each engine with and without lookup, the same card, texts and lengths (job dense-look1, d15290d81dca; Tegel as it comes and with
  `--suffix-draft 0`, twice each, 0.5 % apart at most; llama.cpp b13708 with its draft model alone, and with `--spec-type
  draft-dflash2,ngram-mod` and `draft-dflash2,ngram-simple`, which its help calls a "comma-separated list of types of speculative
  decoding to use"; once each; the box's other card was busy with another job throughout), tokens a second:

  | text | Tegel | Tegel, lookup off | llama.cpp, draft model | with ngram-mod | with ngram-simple |
  |---|---|---|---|---|---|
  | chat_a | 80.4 | 80.4 | 75.6 | 75.6 | 56.9 |
  | code_cpp_model | 47.9 | 48.4 | 48.1 | 46.2 | 45.8 |
  | code_go_http | 96.5 | 91.5 | 71.1 | 117.7 | 120.2 |
  | code_cuda | 92.8 | 86.6 | 72.8 | 117.0 | 120.1 |
  | prose_novel_en | 40.4 | 40.4 | 50.3 | 50.2 | 50.2 |
  | prose_docs | 66.2 | 66.7 | 59.5 | 59.5 | 52.6 |
  | prose_legal | 39.1 | 39.1 | 41.5 | 42.4 | 40.8 |
  | prose_bash_manual | 87.2 | 78.4 | 65.9 | 98.0 | 81.1 |
  | prose_python_reference | 63.8 | 54.7 | 52.5 | 55.1 | 63.5 |
  | the nine, by the mean of the times | 61.2 | 59.2 | 57.4 | 64.0 | 61.0 |

  Tegel's replies with and without lookup are the same token for token on all twelve texts. Drafter against drafter Tegel is 3 %
  ahead; with both engines at their best it is 5 % behind, and the loss is on text that repeats its prompt: on the Go and the CUDA
  text llama.cpp with ngram-mod drafts 9.8 tokens a check on average (5.1 with the draft model alone) and needs about 28 checks for
  the 256 tokens, where Tegel's copy windows end at the drafter's 8 rows and it takes 40 steps, 23 of them copies that all held.
  A traced step after 8,192 tokens by its parts (job dense-d3-trace; a traced run's times are parts, not speeds), Tegel with windows of
  7 and 8 rows against llama.cpp with 6: the model's products 56.3 ms against about 54, the drafter's layers 4.4 against about 3,
  attention 4.8 against 2.4, the recurrence 2.6 against 2.0, the rest 4.3 against about 7 (72.4 and 68.4 ms in kernels).
- **A chat keeps its drafter's context.** A block drafter reads the last 2,048 positions from keys and values of its own. They were not a part of
  the state a chat is parked, stored or taken back with, so a chat that came back was drafted from its newest rows alone. Counted on a GTX 1080
  with fixed window prices and without lookup, the second turn of seven written chats, 200 tokens each: 492 windows when the chat stayed on the
  card, 576 when another chat came between (2ba38d989), 496 with the context in the state (c21531a27). In windows that start at the same token every
  stated chance is then the same; the four windows are the policy's, which had learned from the other chat. A checkpoint copied inside a long
  prompt holds no context: the next chunk's rows take its cells. The ring is 256 cells longer than the window, not a chunk longer: the pair's
  second card holds 13 more experts for it. A state grows by 11 MiB, and a chat on disk belongs to the drafter it was written with
  (`Conversation::state_form()`).
- **A copy that did not get its window counts too.** The chance that copied tokens hold (22) was learned from the lookup's own windows. One copy
  that broke off can put it below 0.90, and then the drafter runs before every window; in a copy its drafts are as good, the lookup wins no
  window, and the chance stands still over replies. The proposal that lost is now compared with the tokens the window committed
  (`DraftPolicy::observe_unused()`, ours, not upstream's). Short code after a switch: 68 windows before, 51 after (GTX 1080).
- **Both together,** lookup and drafter on, the first 200 tokens after another chat, nine written texts, two runs a side in the order A B B A,
  the same texts (d9bc2f088 against 6a5ee62a9), tok/s:

  | | RTX 3070 + RTX 2070 SUPER | GTX 1080 (PCIe x8) |
  |---|---|---|
  | code / a file edited | 178.5 to 186.1 / 178.9 to 181.1 | 72.0 to 71.8 / 71.9 to 72.0 |
  | chat / a report | 116.5 to 122.4 / 112.5 to 115.4 | 48.7 to 49.1 / 49.5 to 49.0 |
  | a story / an essay | 97.2 to 97.2 / 109.8 to 106.2 | 47.1 to 47.7 / 49.1 to 49.4 |
  | short code / chat / explanation | 151.1 to 154.3 / 128.2 to 129.8 / 135.1 to 135.7 | 72.4 to 71.4 / 46.9 to 51.7 / 50.1 to 59.2 |
  | all nine | +1.5 % | +3.0 % |

  The larger state makes the read of such a turn 3 to 17 ms longer (about 165 to 175 ms on the pair, 350 to 365 on the GTX 1080). Without the second
  change the first one made code and edits 6 % slower on the pair.
- **A new token's head row comes from the card.** The drafter's listed head takes in the row of every token that enters the context. Read from the
  pack, it waits for the drive where RAM is short (a prompt of 2,104 tokens: 5.8 s instead of 2.3 on a PC with 31 GB), and as a copy it waits behind
  the experts on their way. The output matrix on the card has the same row: one launch copies it.
- **No small copy to the card while experts are on their way.** The block's 64 KB of embeddings took 4.3 ms as a copy: it waited behind the experts
  that the tier sends over the link. Read in place from page-locked memory by a kernel they take 0.05 ms, and a draft 2.6 ms instead of 8.4 (same card).
- **What a window's further row costs** (Qwen4, RTX 2070 SUPER, 2,048 tokens before, every draft right, synced after each stage, ms a window of 1, 2,
  3, 4 rows): experts 5.2, 9.1, 12.4, 15.9; recurrence 3.3, 4.0, 5.3, 6.1; hyper-connections 2.4, 3.9, 4.6, 4.9; attention 1.5, 2.0, 2.5, 2.9; router
  1.6, 1.9, 2.2, 2.4; head 1.1, 1.4, 1.8, 2.2; all 15.4, 22.7, 29.3, 35.3. A further row costs 6 to 7 ms of a plain token's 15.4, and more than half of
  that is its experts, of which 72 % are in RAM there. GTX 1080, 2,243 tokens before, the same way: experts 5.7, 9.6, 13.1, 17.0; recurrence 5.9, 8.5,
  9.9, 12.1; hyper-connections 4.3, 5.5, 6.5, 7.7; attention 2.8, 3.9, 4.8, 5.6; router 2.0, 2.8, 3.2, 3.8; head 1.9, 2.7, 3.5, 4.5; all 23.0, 33.4,
  41.5, 51.3. There too a further row is experts first (3.8 ms of 9.4), then the recurrence (2.1). RTX 3070, 2,048 before:
  experts 4.4, 7.3, 10.1, 13.0; all 14.5, 19.2, 24.3, 28.8: a further row 4.8 ms, 2.9 of it experts. With both cards, where 98 % of the routed
  experts are on a card, the experts of a window of 1, 2, 3 rows take 2.6, 4.1, 5.6 ms: about half of a single card's expert time is the
  experts it does not hold.

## Disk, RAM and CPU

### 25 Read n-gram rows ahead
Qwen4 and Flash-Next look up a large table on disk for each token. The rows of the coming chunk are read while the present one runs. 15,835 tokens,
GTX 1080 Ti, SATA SSD: 24.0 to 20.6 s (79fe2b438, 63096198a). No other model has such a table. Each thread asks for a few hundred rows ahead of
the ones it copies, not for a whole chunk: a system short of RAM drops pages before they are used, and they were read twice (aef2a8473).

### 26 Page-locked memory, huge pages
The link is fast only from page-locked RAM: `src/oldgpu/ram_experts.*` for experts, `HostMlps` for MLPs. No huge pages there: locking can take ten
times as long, and reading is hardly faster. Parked chats do use them.
The driver takes a page fault for each page it locks, on one thread, and that is most of a lock's time. So at the start threads fault the pages in just
ahead of it (`core::PagesAhead`): Linux 5.14 and later. Qwen4-35B-A3B, start of the program until ready, without and with it (1771b06e3, averages of two
starts, on the GTX 1080 with little free RAM of seven):

| Cards, context | Pack | Without | With |
|---|---|---|---|
| RTX 3070 with an RTX 2070 SUPER, 262,144 | in the page cache | 17.1 s | 13.7 s |
| the same | read from the drive | 16.4 s | 15.8 s |
| GTX 1080, 36,864, until the first token | read from the drive | 24.9 s | 23.3 s |
| the same, RAM nearly full | read from the drive | 24.3 s | 23.7 s |
AVX-512: technique 2 uses it where the CPU has it, for every type it covers, with the same bits (5eeccecb8, 49764483a). No model run has measured
it. The CPU's experts in 3 use AVX2 at most.

### 29 Fixed places in a RAM too small for all experts
- **What:** the most used experts of each card stay there for good and have no copy in RAM. RAM holds the others, each in a place of its own that
  never changes hands, so the link, the CPU, a split's other card and the experts sent for a written token read them as if RAM held all. The
  rest of the card's places follow the text as before. Only what exceeds both is read from the file, expert by expert.
- **How many may stay:** the places that neither the K/V of the full context nor a long chunk's buffers (5) ever take.
- **Where:** `steady_places()` and `hold_rest()` in Qwen4's runtime, `ExpertHeat::keep()`.
- **Before,** one GiB too little took the CPU's part, the other card's help and the experts sent for a token away together.
  Flash-Next, RTX 3070 with an RTX 2070 SUPER, split, context 8,192, two runs each, a81888d33 and 8ae1d9bb0:

  | RAM lacks | 134 / 404 / 704 new tokens, before | after | Writing after the turn of 404, before / after |
  |---|---|---|---|
  | nothing | 541 / 913 / 1,179 ms | 540 / 914 / 1,170 ms | 45.9 / 46.0 tokens a second |
  | 3 GiB | 1,194 / 2,503 / 3,049 ms | 564 / 922 / 1,187 ms | 33.2 / 43.2 |
  | 8 GiB, 1.7 of them read from the drive | 1,194 / 2,504 / 3,054 ms | 678 / 999 / 1,241 ms | 33.0 / 38.2 |

- **Reads of the drive:** once a layer's routes are known, `FileStream::only()` drops the reads ahead that no row needs.
- **Cost:** the experts that stay cannot make room for others.
- **Output:** same bits.

### 48 An invalid number ends the run
- **What:** a damaged file, or a page of it that the system read wrongly, can put infinity or NaN into a calculation. The run then ends with an
  error that says so, instead of a text that looks right.
- **Why it needs care:** a rounding takes the largest value of a group. `fmaxf` skips NaN, and a limit of 65,504 turns infinity into an ordinary
  scale, so both came out as plausible numbers.
- **Roundings:** compare magnitudes by their bits (`kernels::magnitude_bits`), where infinity lies above every finite value and NaN above that. The
  group's scale is then no number, and neither are the row's products. `kernels::half_held` holds finite values only.
- **Routers:** a row with such a logit gets the expert -1, and `RoutedExperts::run` ends the run. So each expert layer checks every row.
- **Dense models:** the norm before each sublayer sums a row's squares anyway. `add_norm` sets an `InvalidFlag` when that sum is not finite, and the
  stage reads it at the next chunk and before any result leaves the card.
- **Draws:** the host's sampler, the short list (17) and the picks on the card refuse such a row. In a drafter it costs only the draft; one with
  routed experts of its own (Qwen3.6) ends the run at its router.
- **N-gram table:** a start reads little of it, so each row is checked when it is read, by its scales alone (`oldgpu_table_check.hpp`). The error names
  the file, the row and the byte.
- **Output:** same bits for finite values.

## For a new model

1. **Start with the shared parts:** `Dense`, `RoutedExperts` with `RowExperts`, `HostMlps`, `SecondStage`, `top_logits`, `cells.hpp`. They bring 2, 3,
   4, 7, 8, 13, 15 and 26. Nemotron is the shortest example with experts, Qwen3.8-27B without.
2. **Fix the arithmetic first:** exact up to 64 tokens, rounded above, decided by the feed's length (13, 14). Compare with a reference before any
   speed work.
3. **Look at the model:** ungated ReLU (1)? Recurrent state (16, 23)? Sparse attention (20)? A drafter in the release (24)? Large vocabulary (12, 17)?
4. **Take what needs no new kernel:** 17, 5, 21, then 6.
5. **Draft:** 23, then 22, then 24.
6. **Two cards:** 10 and 9, then 11 and 12.
7. **Trace one long read and one written token,** then write new kernels for the part that is the limit: link, RAM or card.
8. **Fill in the model's column** and add what did not work below.

## Tried, no gain

| What | Result | Why |
|---|---|---|
| Qwen4: experts read ahead (4) for chunks under 128 rows too: those off the card that the chat's use makes at least as likely as not to be needed, four at a time (64053c980, not merged) | GTX 1080 (PCIe 3.0 x8), UD-IQ4_XS, chats of 5,400 to 8,300 tokens, 12 additions of real text a size, two runs each: 40 / 64 / 100 new tokens read 12.7 / 15.7 / 58.4 ms later (of 276 / 347 / 446) | many were not needed (236 of 372 in a read of 40 tokens, 192 of 480 in one of 100) and held the link up: the use so far does not tell which experts a few rows take |
| A shorter chunk borrows fewer of the upload ring's parts (5): none beside the side's own at 1,024 rows, one at 2,560, in place of five | Inkling 2 Mini, RTX 2070, the turns of (5), old new new old: whole turns 4,593 / 3,540 / 4,470 / 3,540 ms before, 4,612 / 3,532 / 4,545 / 3,548 with it; the replies found 1.4 to 2.5 points fewer experts on the card | the reads of the short turns were about 50 ms faster with fewer experts off the card, and the replies lost as much: fewer emptied places are fewer places for a reply's own experts |
| When a chunk's loan ends, every place a loan can take given out anew, to the experts the reply misses first (972d2cf6e; replaced by the prompt's use at 0.3, see 7) | Inkling 2 Mini, RTX 2070, 5457efcff against it: a reply's first 32 tokens found 64 to 69 % of their experts on the card in place of 61 to 66, turns with 64 written 0.7 to 2.4 % shorter | a gain, but only for turns whose read is long enough to borrow, and the weight gives more: against it 1.3 % on the same turns and 6.6 % where the questions are short |
| All uses so far scaled under one new use at the first written token after every read | same card, against 972d2cf6e: 74 to 84 % of a reply's experts on the card in place of 67 to 71; turns with 128 written 4.8 % shorter, with 64 level; the read of a short addition 90 to 110 ms later; after a question of 20 tokens the turn 6 to 8 % longer | the places change hands again after every read, and the next read wants the prompt's experts back |
| A half-life of 150, 50 or 25 tokens with the prompt's use at 0.3 | same card, against c4d8f65c9: turns with 64 written 2.5 / 5.1 / 5.2 % shorter; a read of 800 new tokens 0.6 / 3.6 / 5.7 % longer, and at 150 the reads after replies of 256 tokens 1.5 to 4.5 % longer; short questions with 25: level | the replies moved places from the looped layers to the others; with the places divided by passes it is a gain, see 7 |
| NemoChonk: a half-life of 300 tokens in place of 80 | RTX 3070 with RTX 2070 SUPER, layers divided, 262,144 context, fp16 K/V, UD-Q4_K_XL, loads old, new, new, old, same texts: on the text that chose it, 960 tokens written after 24,000 to 29,816, about 3 % less time; on others (a chat that changes its subject, prose, C++, 8,000 to 13,000 tokens) 28,680 and 28,878 ms before, 28,443 and 28,612 with it (0.9 %), a new chat's first two replies 6 to 7 % slower. RTX 2070 SUPER alone, 61,440: 1.6 % slower, as far apart as two equal runs | fewer places change hands (27 to 18 a step in that chat), but more of the missed experts never had one (27 to 38 %) |
| NemoChonk: another rule for who gets a place (recorded on that pair and calculated, not built) | an expert that a written step missed was on a card within the last 300 tokens in 33 to 38 % of the cases, before the last read in 35 to 56 %. Misses a step in the chat, prose and C++: 120 / 69 / 84 today, 129 / 66 / 91 if the last used stay, 65 / 32 / 45 with perfect foresight | more experts are in use than there are places: about half of the missed ones had been used within the last 32 tokens |
| Flash-Next: a half-life other than 25 tokens (replay of four recorded texts, 2,715 and 2,742 places, 400 written tokens each, not timed) | misses a token in the first 128, chat / code / foreign / after a long prompt: 57 / 78 / 78 / 151 with 25, 61 / 77 / 79 / 148 with 40, 114 / 85 / 121 / 169 with 300 | likely: a prompt's uses must fade before the reply's own experts get places |
| The read's experts brought back while the card idles between a reply and the next prompt, so that replies could use a half-life of 25 (replay and a calculation, not built) | about 3 % of a turn with a long read by the replay; but the half-life of 25 that it would make affordable writes 31 to 33 ms a token in place of 29 to 30 where questions are short | 12 place changes a written token cost the replies more than the hits bring; swapping 64 experts would take 46 ms on PCIe 3.0 x8 and 28 ms on 4.0 x8 (calculated) |
| The places a loan gives back kept for the experts that left, unless a miss shows 1.5 times the use of the coldest of them | same card and turns: 47 to 58 % of a reply's experts on the card in place of 60 to 68 %, a written piece 41 to 45 ms in place of 37 to 40 | the experts that left are mostly not the reply's, and after a read no miss shows 1.5 times a resident's use, so the places stayed empty |
| The router's top k by rank: every thread counts the keys that beat its own, in place of k rounds of a block-wide maximum | RTX 3060, same bits: 256 experts, one row 6.95 to 9.52 us, 512 rows 34 to 129; 128 experts level at one row, twice as slow from 64 rows | 256 comparisons for each of 256 threads are more work than 8 rounds; a partial selection in each warp is the next attempt |
| Qwen3.6's shared expert: its two input products queued before the router, so the card works while the host launches the routes and their copies | GTX 1080 (PCIe 3.0 x8, 180 W), UD-IQ2_M, loads old, new, new, old, 128 written after 2,048 / 8,192 / 16,384: 51.86 and 51.57 / 51.30 and 51.02 / 49.22 and 48.76 tok/s before, 51.51 and 51.37 / 50.86 and 50.85 / 48.92 and 48.68 after; same bits | not traced; likely the card was not waiting for the host there |
| The few-row kernel (41) nearer to llama.cpp's: one float sum a span (other bits), registers for 4 blocks a processor in place of 3, two spans a place in each warp's ring, a third place | RTX A4000 at 138 W, 17,408 x 5,120, 8 rows, ms, each beside the committed kernel in its own job: one sum IQ3_S 0.186 and 0.185, Q4_K 0.189 and 0.191; one sum with 4 blocks 0.205 and 0.207, 0.186 and 0.189; two spans a place (same bits) 0.230 and 0.191, 0.217 and 0.192; llama.cpp b13708 in those jobs 0.174 and 0.158. Located: the weights copied and nothing calculated 0.135 and 0.169, calculated without reading the activations 0.160 and 0.171 (kernel bench, not merged) | the copy of the weights into shared memory is Q4_K's floor, not the sums nor the number of blocks: its pass moves 296 GB a second with nothing calculated, theirs 317 with the product; two spans a place double a block's shared memory, so fewer blocks find room. Their way of copying was not reproduced: begin there |
| Inkling: the convolution after a visit's experts inside the next visit's first mix, for written rows (one launch less a visit, 47 of about 880 a token; the mix already runs the attention's convolution that way) | GTX 1080, same logits and text, a cold prompt of 2,047 tokens and 256 written, ms for the 256: 10,634 10,622, then 10,675 10,677, then 10,622 10,636, then 10,701 with it (0.5 % slower); one row a step (`--spec 0`) 10,653 and 10,447 against 10,701 and 10,714. Not timed on RTX cards | not traced; likely the one block of the mix takes longer over the channels than the launch it saves, which ran on nine blocks |
| Qwen4's hyper-connection reads of written rows with 16-bit inputs, beside the other products of `--row-inputs int16` (RTX 30) | RTX 3070, kernel alone, 1 / 2 / 3 / 4 / 8 rows: 16.6 / 18.8 / 21.6 / 24.3 / 37.2 us to 12.6 / 14.9 / 17.4 / 21.3 / 31.5, by calculation 1 to 3 % of a step. Written rows on RTX A4000, UD-IQ4_XS, against exact FP32 rows: 136 conversations KLD -0.0001 (at most +0.0006), nine texts at 32,000 tokens +0.0005 (+0.0016), but at 16,000 tokens +0.0023, at most +0.0048 (limit +0.002); first choice within the limit at each | too inexact at 16,000 tokens, so it was not timed in the engine and there is no flag for it |
| Qwen4's router and the shared expert's inputs in one launch | RTX 3060, us: 1 token 32.7 to 34.9 in two launches, 32.2 to 33.8 in one; 2 tokens 41 to 43 against 53; 4 tokens 61 against 85 | not traced; likely the BF16 and Q8_0 rows in one kernel hold more registers, so fewer blocks find room |
| Written experts, four weight rows a thread in place of two; the scales and high bits of a span read as words | 8 / 25 experts of IQ3_S, gate and up, RTX 3070: 27 to 29 / 71 to 73 us, 36 / 87 with four rows; words alone no gain | arithmetic is the limit there: about nine instructions a weight |
| Muse: every type's written rows in 8 bits (40), the head too | plain 45.9 to 43.6 ms a token (RTX A4000); 72 conversations within the limits (+0.00140, -0.16), the 5 of 16,000 tokens and more not: KL bound +0.00247 (limit +0.002), first choice -0.38 points (limit -0.3) | the head's 202,048 rows in IQ4_XS meet rounded activations last; not shipped |
| The same without Q8_0 and the head (K types and IQ4_XS in 8 bits) | 45.9 to 45.1 ms; 72 conversations +0.00105 and -0.20; at depth KL +0.00096 but first choice -0.71 points (five conversations, mean -0.16) | 0.8 ms is not worth a missed bound: Q3_K gains nothing on a capped card (0.278 against 0.221 ms a row), IQ4_XS 28 % |
| The tile of 40 without staging: a warp a chain, weights and codes read in place | 16 rows 1.68 to 1.76 ms (1,024 threads a block), 0.85 on an RTX 3070 with a quarter of a group decoded a thread (256 threads); staged 0.37 to 0.47 | four times the loads a weight of a single row, each its own cache line |
| 40's rows in blocks of 64 or 256 threads, 2 or 4 weight rows a block, a sum a warp | all slower than 128 threads on one row with a sum a thread (0.192 against 0.20 to 0.23 ms) | the row waits for memory; more threads a row add reads in flight, more rows a block take them away |
| Several matrices of a layer in one launch (40's rows) | 4,096-wide shapes 0.048 to 0.040 ms, the MLP's unchanged | a launch costs about 4 us; only small shapes notice |
| The few-row kernel of 41 reading its 16 weight rows front to back once, as llama.cpp's `mul_mat_q_few` does (a warp has the spans 2q and 2q + 1 of each eight), which needs another order of the float sums than 40's chains, and a row's bits may not depend on the window: so that order in all three kernels (32 chains) | Bits right on RTX 3070, RTX 2070 SUPER and RTX A4000 (every type against the CPU reference, tile and few-row kernel equal to the chains; the sums within 3.5e-07 of FP64's). Few-row kernel at 8 rows, kernels alone under steady load: RTX 3070 8 % faster at 17,408 x 5,120 and 10 to 20 % at 5,120 x 17,408 and 5,120 x 5,120 (IQ3_S, IQ4_XS, Q4_K); RTX A4000 at 140 W Q4_K and IQ4_XS 7 % and 12 to 15 % faster, IQ3_S and IQ3_XXS 6 to 10 % slower at the first shape and level at the second. The chains for one row lost: a warp a weight row 6 to 17 % (IQ3_S) and up to 50 % (Q4_K, RTX 2070 SUPER); four threads a chain that pass their terms round by shuffles 5 to 50 %, two rows 40 to 67 %. The tile was level | One row is the plain token, the common case: its 128 threads want 128 chains of their own, and the few-row kernel can hold only its warp's chains for its 128 outputs, 32 chains a warp being 128 sums a thread. An order by type would serve only the K types and IQ4_XS: 27 % of the 27B's few-row time, none of Muse's. Trial code kept outside the tree (jobs dense-walk3, home benches) |
| The few-row kernel of 41 taking 24 or 32 rows of activations in one pass over the weights (two more instances of the same kernel, the same order of sums, so each row's bits as for one row alone), for windows over 16 rows: the 27B's copies of the conversation, Muse's windows of 32 | Bits right on the RTX 3070 (every type against the CPU reference). Kernels alone, RTX 3070, IQ3_XXS, ms a product: at 17,408 x 5,120 24 rows 0.383 in one pass against 0.345 as 16 + 8, 32 rows 1.224 against 0.409 as two passes of 16; at Muse's 19,968 x 6,656 0.497 against 0.445 and 1.670 against 0.511. The mark fixed beforehand was a pass of 32 at no more than 1.4 times a pass of 16 (0.207); it is 5.9 times. Inferred, not read from the machine code: the 128 float sums a thread and row block no longer fit the registers. llama.cpp's kernel costs about 0.0026 ms for each row past 16 where ours costs 0.011, because it keeps one sum a row in another order; that order gives other bits than a row alone and would need its own accuracy gate. Not built into the engine, not run on the rented cards. |
| The block drafter's own layers through the few-row products of 41 in place of the int8 tile (27B, DFlash 2) | RTX A4000 at 140 W, UD-IQ3_XXS, `--spec 8`, old new new old, 128 written: 17.691 and 17.691 ms a token against 17.696 and 17.699 after 2,048 tokens, 21.883 and 21.870 against 21.769 and 21.750 after 8,192 (0.5 %); nine texts with 256 written 0.16 %. The drafter's pass fell from 8.9 to 8.4 ms of a 71 ms step; replies equal, kept drafts equal on eleven of twelve texts (job dense-d5) | A trace had the tile at 132 us a product against 64 in the few-row kernel's bench, 1.9 ms a step by calculation; a third of that arrived. Not taken: under 1 % |
| Written rows' attention (`gqa::attend_rows`: Muse, the DFlash 2 drafter) in chunks of 128 or 64 keys instead of 256. **Open, not closed** | one row, RTX A4000 at 140 W, Muse's kernel test with the constant changed (9bb6e6e1990e, f6f9d4444599, 2055e432e7c2), twice in mirrored order, ms for 256 / 128 / 64: a layer with a window, 4,096 keys seen, 0.044 / 0.024 to 0.027 / 0.025; the drafter's shape at 3,000 keys 0.034 / 0.021 / 0.015; a layer that sees all 6,000 keys 0.053 / 0.047 / 0.054; 16 rows 0.181 / 0.167 to 0.184 / 0.205 | half of a single row's time is the chain of reads inside a block where few keys are seen, and 128 takes it without slowing the windows; where every processor of the card has a block already it is bound by throughput. Worth about 1.0 ms of Muse's 43.8 ms plain token at 2,048 tokens (calculated: 39 layers with a window, 13 without), next to nothing with the drafter. It changes the order of the softmax's sums, so other bits and a full gate: to go with the next change of that kernel's bits |
| Qwen4's residual rows and expert outputs of a prompt in FP16, not FP32, in the card's memory | pair at 16,384 tokens +3.8 to +5.9 %, at 8,192 +3.2 %. Conversations within the limits, but at a depth of 16,000 tokens the KL bound against the exact arm was +0.0055 (limit +0.002; mean +0.0024, 8,955 rows) | 43 is what of it keeps the bits |
| Flash-Next's hyper-connections in INT8 | reading 8 to 10.5 % faster, not merged | mean KL rose by 0.0016, over the limit of 0.0008 |
| A long prompt leaves the expert tier alone | first 25 tokens 3 to 22 % slower | likely: the answer needs the prompt's experts |
| Qwen4: the experts' heat halves every 40 or 60 tokens in place of 25 | UD-IQ4_XS, a chat of 8,192 tokens and nine turns of 300 to 2,000 read, 128 or 256 written each, no drafts, same text: 60 writes 0.8 % faster on an RTX 2070 and 1.0 % on an RTX 3070 (its two runs 0.2 and 1.9 %, those with 25 0.7 % apart), 40 0.6 % on the RTX 2070; reads equal and 0.9 % faster | a replay of recorded choices has the same hits within 0.5 points and a third to half fewer uploads, likely those mostly fit beside the work; the limit set before the runs was 1 %, which the RTX 2070 misses and one of two runs on the RTX 3070 |
| First card runs the next window ahead (Qwen4 split) | with the MTP drafter in windows of 4, 26 Dec 2026: code +4.6 %, chat +0.4 %, prose -1.0 to -1.5 %. With a block drafter and the width rule of 38, calculated only, not built: +9.1 % over 14 texts if a run ahead costs nothing but 0.3 ms after a wrong guess, +4.7 % if each costs 1 ms more, +2.0 % if 2.5 ms, with some texts 1 to 10 % slower | a wrong guess is lost work, and the trial of 26 Dec lost about 2.5 to 6 ms a run ahead against its own calculation. The replay: every block of the DFlash 2 Agent drafter at each of 256 written tokens after 4,000 and 16,000 tokens of seven texts (two replies end early), RTX 3070 with RTX 2070 SUPER |
| Each reply's plain rounds after a failed drafter probe start at 16 again, not at the length the replies before it reached (up to 256) | nine texts after a chat switch, 200 tokens, two runs each: GTX 1080 +0.1 % (chat +11 %, story, essay and short chat -3 to -4 %), RTX 3070 with RTX 2070 SUPER +0.7 % (f8db32965 against 6a5ee62a9, not merged) | texts that draft badly pay for the probes |
| A trial of three ways for each length of Muse's draft windows | 128 tokens took 26 to 29 % longer, RTX 3070 | 16 lengths, each timed by trial walks (1f94cf8b6); the rule in 8 needs none |
| NemoChonk's split cut by the cards' measured rates (11) | 27 of 44 blocks on the RTX 3070: cold 60,000 tokens read 19 % sooner, a turn of 285 new tokens 3.5 to 6.6 % later (83de5c715) | the card with more layers holds a smaller part of their experts, and writing misses more |
| NemoChonk's prompt recurrence with 8 or 16 threads for a state row in place of 4 | alone, 2,048 rows: RTX 3070 4.20 ms, 2.82 with 8 and 3.43 with 16; RTX 2070 SUPER 4.10, 3.81 and 4.84. In the engine with 8, RTX 3070 with RTX 2070 SUPER, two runs each: split at 262,144, cold 12,000 tokens read in 9.96 against 9.89 s and 60,000 in 36.15 against 35.99 s; helper at 175,000, cold 16,000 in 14.28 against 14.37 s (763daa5a9 against 724ef32f0) | not traced. In a long chunk the recurrence runs beside the next piece's products (16); the sums change order, so a prompt's last bits would change |
| 16 rows in one pass of a window kernel | slower on RTX 20 and RTX 30 | not traced |
| Two or four weight rows a block for the 8-bit rows of 40 at 5,120 columns and more, whose warps change quarters from row to row | same bits; RTX 3060, RTX 3070 and RTX A4000 against the form each type has, mean of 9 to 12 cases: one row -1 to +8 %, two rows -2 to +1 %, only IQ3_S at two rows gains 4 to 5 %; at 2,048 columns up to 17 % slower at one row than two rows side by side | not traced |
| Qwen4's GDN projections (Q5_K, 8,192 and 4,096 outputs) as FP16 products on weights dequantized once a piece, as Basalt's prompt path does, on the 128 x 128 kernel of `backend_ext_wide_gemm.*` (RTX 3070, 8,192 tokens) | GDN 0.075 against 0.058 ms a token, the read 3,090 against 3,220 tok/s, two runs | the integer products on 8-bit rows are the faster ones: 1,204 + 632 us for 2,048 rows against 2 x 929 + 929 us; Basalt's own FP16 products take 0.037 ms a token for the two matrices, ours 0.027 |
| A window's FP32 product in tiles of 8 weight rows and 8 activation rows, the weights decoded once into shared memory | 8 rows, 4096 x 4096 IQ3_S, RTX 3070: 0.083 against 0.062 ms; Q3_K 0.089 against 0.045 (kernel bench, not merged) | likely: every FP32 weight is written to shared memory and read back |
| A prompt tile's next activations (and, for Q8_0, Q4_K, Q5_K and IQ4_XS, its next weights) read into registers before the dots of the tile it has, so that the card's memory answers while they run | same bits (22 formats, every launch of prefill_mmq_tiles_test). 4096 x 4096 with 512 rows, 8 bits, ms without and with: RTX 2070 SUPER Q8_0 0.449-0.456 / 0.460, Q4_K 0.498-0.505 / 0.537, Q5_K 0.534-0.545 / 0.541, IQ4_XS 0.422-0.437 / 0.435; RTX 3070 Q8_0 0.269-0.281 / 0.305-0.321, Q4_K 0.291-0.314 / 0.288-0.310, Q5_K 0.305-0.316 / 0.311-0.325, IQ4_XS 0.261-0.278 / 0.260-0.272; GTX 1080 (activations only, 16 experts of 1280 x 2560, 256 rows) Q8_0 1,799 / 1,830-1,841 us, Q4_0 1,738-1,796 / 1,782-1,798. The GTX 16 kernels on an RTX 2070 SUPER, activations only: Q8_0 0.887-0.905 / 0.852-0.868, IQ4_XS 0.874-0.888 / 0.845-0.854, Q4_K 0.968-0.977 / 0.930-0.948, Q5_K 0.973-0.997 / 0.962-0.972: 2 to 4 %, not taken | the tiles of a launch run with the activation tile varying fastest, so the blocks that run together read few weight tiles and one column block: the card's cache answers, there is no wait to hide, and the held values cost registers. A model kernel that walked the weight tiles first had gained 25 % (RTX 2070 SUPER) and 14 % (RTX 3070) and misled. On a GTX 1080 a tile loaded once is no faster than one loaded every step |
| Qwen4's GDN recurrence on a second stream beside the gate's product (prompt pieces of 512 rows) | same bits; RTX 2070 SUPER 2,915 -> 3,091 us a piece, RTX 3070 1,851 -> 1,978 us | likely: the recurrence's few warps lose their turns to the product's on the same SM |
| A tile of 128 x 128 for the FP16 tensor-core product (`weights_mma_kernel`), rows in cache-sized groups | same bits; 8192 x 2048 with 512 rows: RTX 2070 SUPER nothing beyond its drift (815 to 882 us), RTX 3070 608 -> 547 us but 256 x 8192 346 -> 1,500 us | not traced |
| The 16-bit rows of 37 with weights and codes read where they lie, nothing copied to shared memory (four threads a row walk its spans) | same bits; RTX A4000, IQ3_S 19,968 x 6,656, one row 0.216 -> 0.407 ms, 8 rows 0.437 -> 0.653 | each span waits for its own cache misses: the committed kernel loads the next span while it sums one |
| The tile of 39 in blocks of 256 or 512 threads | same bits; RTX A4000, IQ3_S 16 rows: 4,096 x 4,096 0.063 -> 0.072 and 0.073 ms; 19,968 x 6,656 0.406 -> 0.398 and 0.462 | staging the window's codes is not what the tile waits for |
| Qwen4's hyper-connection products as cuBLAS FP16 GEMMs on RTX 20 | 8,192 tokens: 0.540 against 0.541 ms a token; KLD -0.0015 ± 0.0007 against 16-bit rows | the FP32 to FP16 copy of the rows (43 us) and a dequantized copy for each read ate what cuBLAS won (74 + 114 us against 162 + 186); its sums depend on the row count; the own kernels of 31 came of it |
| Qwen4's block drafter gives the further drafts of its last block while the text follows it, instead of a new block each window | RTX 2070 SUPER, 128 tokens after 1,610 to 1,846, one start each: code 102.6 to 100.8 tok/s, chat 83.4 to 83.7, story 75.3 to 76.8 | a block's later drafts are kept less often than a new block's first ones, and a draft costs only 2.6 ms |
| One launch for the three steps of a shared expert | 13.3 to 20.8 us, RTX 3070 | not traced |
| Hyper-connections read in one launch on GTX 10 | 1 to 2 % slower | RTX cards do use it |
| CPU share limit raised from 512 to 1,024 pairs | no change (f231390a3) | not traced |
| A short chat gets a long one's K/V room back after 64 tokens although the server closed its thinking in between (Qwen4 split, context 262,144) | writing 0 to 1 % faster with 7,067 experts' places in place of 4,556 or 6,391; each visit 33 ms longer and the long chat's next first token 41 ms later (11e42a6b0) | the places that come back held the least used experts and start empty |
| Flash-Next on a split: the CPU also takes experts the tier wants but the other card computes, or any | turns of 134 to 704 new tokens 0 to 3 % faster, or 3 to 9 % slower; one run each (6addbdbee) | few are left on the second card, and the CPU is no faster than the two links |
| Chunks of up to 2,048 rows keep the pieces of 512 and the stages' own buffers (5, longer pieces) | RTX 2070 SUPER, 2,048 tokens cold: 1,729 against 1,697 tok/s. But the pair with an RTX 3070, whose chunks have 2,048 rows: 8,192 tokens 3,680 3,619 3,691 against 3,791 3,797 3,797, 2,048 tokens 2,420 2,409 2,338 against 2,465 2,514 2,472; RTX 2070, 1,109 new tokens after 8,191 kept: 803 against 755 ms, 4 runs each (fed0eed73, taken back) | the longer pieces gain more on the card than the longer loan costs on the CPU, except in the one case |
| NemoChonk with a helper and a K/V so large that a chunk's own buffers leave room for 4,096 rows: chunks of 7,168 rows that borrow (5), beside an upload ring of 4 experts in place of 16; the same with a longer ring for short chunks, in the room their buffers leave | RTX 3070 with an RTX 2070 SUPER, fp8, 262,144, a chat of 40,000 tokens. Two runs a side, a trial program: 24,000 cold 13.28 to 11.45 s, but 616 new tokens 0.92 to 1.18 s, 1,000 1.06 to 1.42, 4,000 2.18 to 2.44. A second series (two runs a side, one of today's): the same signs, more experts found on the card (70 to 75 % after 616 tokens) and whole turns 2 % shorter to 20 % longer. The longer ring changes nothing | not traced; likely the places a turn empties and fills again. The ring's length is not it |
| Flash-Next on a split reads 3,048 tokens in one chunk instead of two | 4,314 against 3,606 to 3,614 ms, one run (6addbdbee) | a chunk of over 2,048 rows has neither the CPU's part nor the other card's help |
| Nemotron's split cut by measured rates (11): 30 + 22 layers in place of 28 + 24, RTX 3070 with RTX 2070 SUPER | cold reads 8 % faster, but a turn of 600 new tokens and 500 written in a kept chat took 4,129 ms against 4,080 at 8,000 tokens and 3,661 against 3,611 at 16,000 (two runs each) | the second card keeps fewer of its experts, and writing is most of a turn; not merged (f4c270b48) |
| A long prompt's expert product by columns, skipping the 91 % of hidden values that round to zero (1) | 512 rows: 0.99 (RTX 3070) and 1.25 (RTX 2070 SUPER) of today's time; 2,048: 2.2 and 2.0; 4,096: 2.4 and 2.2 (kernel bench, not merged) | today's product runs on the int8 tensor cores; the scales alone cost the column product as much |
| Qwen4's n-gram rows of the known token asked for before the drafter runs, and those of the drafts a window leaves out with them | same bits. RTX 3070, UD-IQ4_XS with the block drafter, four texts of 256 tokens, rows not in RAM, an NVMe drive, two starts each in the order A C B B C A, mean of the texts: 110.5 tok/s before (A), 110.7 with the known token's (B), 106.9 with the drafts' too (C); a text differed by up to 19 % between two starts of the same program, as the windows are chosen by timing (40553aa94, not merged) | the drive answers while the first layers run. On a hard disk the rows of drafts that are left out would add up to 16 reads a token |
| Four weight rows for one read of the activations in a window's dense products (15), in place of two | RTX 3070, 8,192 x 2,048, 3, 4, 5 and 8 rows, us: Q5_K 41 46 76 88 to 63 73 271 305, IQ4_XS 42 46 74 82 to 79 90 163 189; Q4_K and BF16 equal or slower (kernel bench, not merged) | likely the registers: more sums a thread leave room for fewer blocks on the card (not looked at) |
| Other shapes of the FP32 kernel for a window's dense products (15): fewer activations held, a read ahead of its use, three blocks an SM in place of two, three or four weight rows a read | RTX 3060 at 100 W, Q5_K, 12,288 x 2,048, us: 4 rows 93 to 99, the best of ten others 106; 8 rows 149 to 176, the best of six others 174 (kernel bench, not merged) | not looked at |
| A window's dense products with activations in 8 bits (40) on today's 8-bit row kernels | RTX 3060 at 100 W, Q5_K, 12,288 x 2,048, us for 1, 4 and 8 rows: 96, 151 to 156, 176 to 184 against 61 to 80, 93 to 99, 149 to 176 in FP32; in Qwen4 a window of 4 rows 28.0 to 28.1 ms against 27.8 to 28.0, one of 8 45.0 against 46.2 (trial build, not merged; the text changes) | those kernels read one weight row a block and are made for the wide rows of a 27B |
| Qwen4's block drafter asked for its whole block every step, not for one draft more than the last window used; and the same with the model's own prices of a step by its rows, every width up to 8 weighed | RTX 3060 at 100 W, UD-IQ4_XS, twelve texts of 2,048 tokens, 256 written, up and down, all tokens over all time: as it is 92.0 and 92.7 tok/s, whole block 90.8 and 91.9 (-1.0 %), with prices 91.9 and 92.3; all texts equal | the drafter's pass takes 0.3 to 0.5 ms longer for 7 drafts than for 2 or 3, on every drafted step, and the wider windows bring no more than that; the prices alone had shown +0.6 % in an earlier run, so 0.6 % is the run's noise. Timed plain rounds and widths tried for their price are 0.2 % of Qwen4's time, so prices save nothing there either |
| Qwen4's long-chunk attention with two FP16 halves: the second halves' products summed in FP16 runs of 64 values (after Basalt's dense prompt attention, `src/models/deepseek41/kernels/prefill_attn.cu`, Basalt-Ampere 4aaccf2ab), a third value of `--prompt-attention` | kernel alone 7 to 27 % sooner on an RTX 3070 and about 10 % on an RTX 2070 SUPER, 1 to 7 % later on an RTX 3060 and an RTX A4000; a whole read on an RTX 2070 (UD-IQ4_XS, 16-bit K/V, cold, three forms in the order A B C C B A): 8,192 tokens 2,319 / 2,326 to 2,334 / 2,341 tok/s (+0.7 %), 16,384 tokens 2,229 / 2,251 to 2,228 / 2,272 (+0.4 %) | only cards whose tensor cores sum in FP32 at half the rate gain, and this kernel is a small part of their read; other last bits for under 1 % do not earn a value of the flag |
| A copy behind a match under 16 tokens stopped when one of the drafter's first two drafts differs from it and the drafter states a higher chance for its draft than the copies' kept share | Replays of step logs had given +0.6 % on a 27B's twelve texts (one chat +6.8 %) and nothing on Qwen4. Timed on twelve new prompts (Qwen3.8-27B UD-IQ3_XXS, RTX A4000, eight chats and four files, 256 written, off, on, on, off, all replies equal): mean -0.06 %, two texts 0.5 and 0.6 % slower. Only one copy was stopped in the twelve, and wrongly: the copy held 6 tokens and a copy of 16 rows behind it was lost | A draft the drafter gives 0.99 is still wrong where the text repeats itself, and the replay's gain came from one window. A drafter's chance does not say whether a copy holds |
| The kernel for the hidden values (50) on a GTX 1080, with tiles of 32, 48, 64 and 80 rows | kernels alone, us: 4,096 rows in 14 experts 1,367 with 80 rows, the best, against 1,345 for the three launches; 8,192 in 28 2,746 against 2,749 (0b106e6f8 took it out) | dp4a products are so slow there that the passes through memory hardly count. It also had other bits for five types of gate and up rows, which was not looked into |
| The gate and up product reading the chunk's codes where they lie (50), without the SwiGLU in the tile | 4,096 rows in 14 experts, RTX 3070, us: 486 to 530 in the first form and 363 to 372 in the best, against 350 to 390 for the gather and the product (kernel bench, not merged) | each weight tile reads scattered rows again, and the gather it saves takes only 46 |
| 50's last rows told to the dots as a bound, in place of a smaller tile | full tiles slower (kernel bench, not merged) | not looked at; likely the dots are no longer unrolled |
| The outputs of a sum (50, and `routed_add`) asked for four at a time | the sum with the read behind it, us: RTX 3070 1,264 against 1,239 one by one, RTX 2070 SUPER 1,783 to 1,800 against 1,769; the sum alone level (kernel bench, not merged) | not looked at |
