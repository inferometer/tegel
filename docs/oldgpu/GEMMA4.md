# Gemma 4 on GTX 10, RTX 20 and RTX 30 cards

An old-GPU build has a runtime of its own for Gemma 4, `src/models/gemma4/oldgpu`, with the shared kernels of `src/oldgpu`.
The upstream runtime needs FP8 and FP4 tensor cores.

**State: the 26B A4B runs, answers as llama.cpp does, and reads and writes faster than llama.cpp on the two 8 GB cards where both
were measured with one file: a GTX 1080 and an RTX 3070, unsloth's UD-IQ4_XS, prompts of 4,096 to 32,768 tokens
([Measured](#measured)).** With UD-IQ2_XXS on an RTX A4000 that holds every expert, an earlier commit read long prompts and wrote slower than
llama.cpp; that comparison has not been repeated. The comparison with the reference and with llama.cpp's output was made with UD-IQ2_XXS on
two RTX A4000 (sm_86, 16 GB). The exact path (up to 64 rows, and every written token) agrees with an independent reference layer by layer and
writes llama.cpp's tokens; the rounded path for long prompts is inside llama.cpp's own spread between two batch sizes on the texts tried,
which is a wide yardstick for a 2-bit file. On the RTX 2070 and the GTX 1080 the answers were compared only among its own settings and
programs, not with the reference: the kernel test passes there, and the accuracy check is owed. The 31B and the dense sizes have not run.

## Pack

The program has to be built with `gemma4` in `BASALT_MODELS`, or with every model.

A llama.cpp GGUF converts without a change to its weights (`tools/convert/gemma4_gguf.py`): the experts of the 26B A4B a
layer as `[gate_up | down]` in their own types, every other matrix in its GGUF type, the router with its input scale folded
once in float64, the tokenizer re-spelled as the checkpoint converter spells it.

```sh
.venv/bin/python tools/convert/convert.py --gguf models/gemma-4-26B-A4B-it-UD-IQ2_XXS.gguf --out models/gemma-4-26B-A4B-it-UD-IQ2_XXS.basalt --workers 4
```

The types of unsloth's small files, read from their public headers: experts IQ2_XXS or IQ3_S gate/up with IQ4_NL down rows
(rows of 704 values are not whole 256-value blocks), attention and MLP matrices Q5_K, Q6_K or Q8_0, the token table Q4_K or
Q8_0. An expert is 2,137,344 bytes in the UD-IQ2_XXS file and 2,818,816 in UD-IQ4_XS (calculated from the header); all 3,840
take 7.67 and 10.08 GiB. A type the kernels do not read stops the start with its name.

The converter refuses what llama.cpp's graph of this architecture computes and this runtime does not: a file whose
`gemma4.embedding_length_per_layer_input` or `gemma4.attention.shared_kv_layers` is not 0 (token inputs of its own for
every layer; layers that read an earlier layer's keys and values), and one with the query, key and value rows in one
`attn_qkv` matrix. The 26B and the 31B have 0 for both keys.

The pack of [the model's page](../models/gemma4.md) (FP8 and NVFP4 products) does not load here, and a pack made here does
not load in the upstream runtime. The assistant drafter's GGUF and the mmproj are not taken.

## What runs

- **Text only**, one conversation unless `--max-running` asks for more, K/V in FP16 (the precision the model was trained
  and released with; `--kv` takes `fp16` alone).
- **Layers.** A window layer keeps a ring of 1,536 positions (window 1,024 and 512 beyond it, a piece of a prompt's
  rows) of keys and values; a full
  layer keeps values only where the model's keys are its values (the 26B and the 31B), and the kernel derives each key
  from the value as it reads it. The 26B takes 10,240 bytes a position in its five full layers and 300 MiB for the rings of
  its 25 window layers (calculated): 0.31 GiB of full cells at 32,768 tokens, 1.25 GiB at 131,072. The full cells grow
  with the conversation in steps of 2,048 positions into VRAM that experts hold until then.
- **Attention on FP16 tensor cores** where every card of the run has them (RTX 20 and later), by the kernel Muse Glimmer
  shares (`src/oldgpu/gqa_cores`). Every sum is FP32. A longer prompt's rows: a block takes 64 queries of a key head
  through their keys once, with the softmax kept running; queries, the keys a full layer derives from its values and the
  softmax weights are rounded to FP16. Written rows and prompts of up to 64 tokens: a row's keys are divided over many
  blocks and joined in one order, and queries, derived keys and weights are two FP16 terms each (the value and what its
  rounding left), so the result is within FP32's own error of unrounded sums and a row has the same bits alone and in a
  window.
- **Attention in FP32** for every row on GTX cards, and on every card of a run that has one, with one order of sums
  (`src/models/gemma4/oldgpu/attend.cu`). A block takes up to 32 queries of a key head through one part of their keys, as a matrix
  product: keys, queries and values are staged in shared memory a slice at a time, and a read serves several sums. A score adds the
  values in rising order, a tile's weights add up warp by warp and a value's sum takes the keys in rising order, however many rows a
  block has, so the bits are those of the kernel before, which had a block for each row, part and head.
- **A prompt's last layer** computes its keys and values alone where nobody asks the rows' logits (the last token of a prompt is a
  decode window of its own; [technique 47](TECHNIQUES.md#47-a-prompts-last-layer-stops-at-the-keys-and-values)).
- **Experts.** The router's eight of 128 a token. Up to 64 rows are computed exactly in FP32, on the card for the experts
  it holds and on the CPU for the others; longer pieces of a prompt go through the shared tier's rounded products. No
  expert is ever left out. The router's result goes to the host first and the dense MLP of the same layer is computed while
  the host divides the experts.
- **Cards.** One card; a second as the experts' helper (`--gpu 0,1 --gpu-mode peer`); or the layers divided over two
  (`--gpu-mode split`). `--gpu-mode auto` chooses by what fits: the helper where it would hold experts that the main card
  has no room for and the main card reads a prompt in chunks of 1,024 tokens or more, else the split. Where the main card
  holds every expert a helper computes nothing; on two RTX A4000 the split then read and wrote faster (the table of both
  cards below). On two cards of unequal speed that is not measured, and `--gpu-mode peer` or one card stays a flag away.
  A dense Gemma 4 has no experts for a helper: its second card takes layers.
- **A written token's launches.** A single row's q, k and v are one launch and its gate and up another (the matrices lie one
  behind the other; each output is the sum its own matrix gives). With `--side-queues` the dense MLP of a layer runs in a
  queue of its own beside that layer's router and experts, which need nothing of it; the sums and their order stay, so the
  text does; a wrong choice between the two ways costs speed only. `auto` (the default) does not go by the kind of card.
  Where every expert is on a card, it times both ways when the model has opened: 24 ordinary tokens spread over the
  vocabulary (after 4 warm ones), each written in both ways at the same position, in the order one queue, beside, beside,
  one queue, so that neither way always finds warm caches. It takes the side queue where the median of the differences
  step by step is 1 % or more of the one queue's median; with `--spec` above 1 the same for windows of 4 rows, decided on
  their own. Where the two ways are more than 3 % apart after 12 steps, the rest is left out and the line says 12. A start
  line gives each way's median and 90th percentile, the gain step by step and how long the timing took (`--side-queues
  auto: a single row: the MLP beside; ms a step, median and 90th percentile of 24: one queue ..., the MLP beside ..., step
  by step +5.0 %; timed in ... s`). The steps leave nothing behind: the experts' tier counts no use, no lookup and no hit
  of them and moves no expert (`RoutedExperts::uncounted`, with a test), the conversation is emptied after them, and no
  prompt cache exists yet. Where experts are in RAM a start cannot time a text's tokens (below). There the two ways take
  turns on the written tokens of the replies themselves, in the order one queue, beside, beside, one queue: both give the
  same bits, so nothing is lost at the start and nothing has to be hidden from the counts. When each way has 128 steps
  (then 256) the medians decide: the side queue is kept for the run if its gain is a margin over 1 %, and its
  90th percentile is not over 3 % worse; one queue is kept if the gain is a margin under 1 %. The margin is 1 point or
  twice the standard error, whichever is larger: two starts on one RTX 2070 measured +5.4 % +- 0.3 and +3.7 % +- 0.4,
  further apart than their standard errors say. If 256 steps a way show neither, the way that texts measured stays:
  the side queue for single rows on RTX 20 and RTX 30 cards, one queue on GTX cards (none was measured) and for windows
  (not measured). So a gain near the line gives the same way at every start. A trial costs half of its steps in the
  slower way, once a start: 128 of the first 256 written tokens where the gain is clear, 256 of 512 where it is not. Only single
  rows are tried. Windows of drafted rows keep one queue, untimed, and the start line says so: the draft policy times
  the windows' widths itself and hardly ever fed the full width, so a trial of the windows had not ended after 45 replies
  (28,080 tokens) on an RTX 2070 and would only have disturbed that timing; the shared driver can still try windows for
  a model whose windows are measured. A step in which an expert took a place
  on a card or a K/V block was backed counts for neither way, but every step counts towards the end: after 512 written steps
  the trial closes on the clean ones it has, and with fewer than 128 a way it keeps the way measured on cards of that kind and
  says that too few were clean. The counts last over replies and chats. One line names
  the outcome (`--side-queues auto: a single row: the MLP beside after 128 steps a way of the replies: one queue 13.58 ms,
  the MLP beside 13.06 (...), gain +3.8 % +- 0.4 (standard error)`). While the ways take turns, a run's speed is a mix of
  both: a timed comparison sets `on` or `off`. The start timing is `time_side_ways()` and the trial `SideTrial` in
  `src/oldgpu/side_ways.hpp`, written for every model; the trial runs in the shared driver (`src/oldgpu/staged.hpp`).
  `on` and `off` skip all of it. Long prompts are not touched.
- **Windows of drafted tokens** are taken (up to 16 rows, verified in one forward) from the chat's own text
  (`--suffix-draft`); the model's own drafter is not written, so `--spec` is 0 unless given.
- **Several chats at once** (`--max-running N`, up to 8, with `--serve`). While several write, a token of each goes through the
  layers in one pass: the attention runs over each chat's own keys and values, every other product once for all rows, and a chat's
  tokens have the bits they have alone. Prompts are read one at a time. A further chat of the 26B takes 300 MiB for its rings and
  20 MiB for the first 2,048 positions of its full layers (calculated), which experts give up; past those positions all chats together
  have the room of one whole context, or each its own where a card has room for that beside its experts, or too few experts to
  hold it in their places. A chat that leaves the card gives its part back at once. A request that finds too little
  waits for a chat that writes, or that chat moves to RAM; with nothing else running it ends with an error. Drafted windows are
  for a chat that writes alone. Without the flag nothing changes.
  **Run with one released file**, gemma-4-26B-A4B-it UD-IQ2_XXS on an RTX 3070 (8 GB, 220 W, PCIe 4.0 x8; context 32,768, FP16
  K/V, program 9ecc3e190, 1 January 2027): with two and four chats at once, two turns each, and with three that share one
  context's room, every text and every row's logits were those of each chat alone. Prompts of 2,000 tokens, then 192 written
  each: one chat 94 tok/s, two 131 together, four 151 together (means of two starts). On two cards only the made-up model
  below has run. Setup does not offer it yet: `oldgpu_gemma4_chats_test` runs four chats
  over a small made-up model with experts in RAM and passes on a GTX 1080, an RTX 3070, an RTX 2070 SUPER and those two
  together, also when a chat is cancelled. The speed is not measured.
- **Without `--max-context`** the context is 32,768 tokens; the reserve a card keeps free is 512 MiB (a figure borrowed
  from Inkling 2 Mini on these cards, not measured for Gemma 4).

## Not written

- The assistant drafter (Google's `mtp` GGUF): its layers read the last window and full layers' caches of the model.
- Images, video and audio.
- INT8 options for K/V or scores; a journal to rewind a window layer's ring further than 64 positions (a longer
  rewind reads the prompt again from the last saved state).
- The output matrix's second half on the first card of a split (the last card computes all of it).

The dry run of the memory plan (`--gpu-plan`) gives per card the weights, the K/V at the start and at the whole context,
the experts it holds at both, and what is left to RAM.

## Measured

### On 8 GB cards, against llama.cpp

`gemma-4-26B-A4B-it-UD-IQ4_XS.gguf` (13,597,177,568 bytes), K/V in FP16, `--spec 0 --max-context 36864`, part of the experts in RAM. Every prompt read
cold after a warm-up prompt, 128 tokens written, greedy, by the engines' own counters; tok/s of both runs of an arm. llama.cpp has the same file, prompt ids, K/V and
context, and is shown with the settings that were its fastest of those tried on that card. The two cards had different versions of it.

GTX 1080 (180 W, PCIe 3.0 x8), commit 749f44a4a, in the order before, Tegel, Tegel, llama.cpp, llama.cpp:

| | reads 4,096 | 16,384 | 32,768 | writes after 4,096 | 16,384 | 32,768 |
|---|---|---|---|---|---|---|
| Tegel before (47b4b3fda), one run | 246 | 146 | | 33.7 | 26.6 | |
| Tegel | 951 / 940 | 703 / 692 | 548 / 532 | 36.3 / 36.2 | 33.2 / 33.1 | 29.6 / 29.6 |
| llama.cpp 7b923e60a, expert cache (1) | 598 / 590 | 474 / 470 | 358 / 354 | 28.4 / 28.6 | 28.3 / 28.4 | 25.4 / 25.5 |

RTX 3070 (220 W, PCIe 4.0 x8), 1,321 of 3,840 experts in VRAM, three jobs of one evening: before, (3), an earlier form, the same again, (3), before; then an earlier
form, (2), (2), another; then the commit of this table (2e0b9527d) twice. Two arms of one Tegel program were at most about 2 % apart:

| | reads 4,096 | 16,384 | 32,768 | writes after 4,096 | 16,384 | 32,768 |
|---|---|---|---|---|---|---|
| Tegel before (47b4b3fda) | 3,190 / 3,189 | 2,385 / 2,388 | 1,812 / 1,811 | 64.1 / 62.7 | 57.8 / 57.2 | 50.9 / 50.9 |
| Tegel | 3,778 / 3,766 | 2,984 / 2,985 | 2,353 / 2,355 | 64.8 / 64.5 | 60.6 / 60.7 | 54.6 / 54.4 |
| llama.cpp b13759, expert cache (2) | 1,817 / 1,808 | 1,914 / 1,910 | 1,791 / 1,790 | 51.7 / 51.6 | 53.5 / 53.6 | 48.2 / 48.1 |
| llama.cpp b13759, its own fit (3) | 1,972 / 1,962 | 2,035 / 2,065 | 1,932 / 1,943 | 16.5 / 21.6 | 16.4 / 18.9 | 16.6 / 20.9 |

(1) `-cmoe -lm none --moe-cache-mib 2600 --moe-cache-cpu-share 0.8 -ub 2048 -b 2048`. (2) the same with 2,800 MiB and share 0. (3) its own fit with `-ub 4096 -b 4096`.
Also tried, one run each at 4,096 and 16,384: its own fit with `-ub` 512, 2,048 and 4,096 on both cards, and on the RTX 3070 `--moe-cache-fit` and a share of
0.4. On the GTX 1080 one cache size and one share were measured; a cache of 3,400 MiB or more did not fit either card.

The logits of 48 written rows after 4,096 and after 16,384 tokens have the same hash before and after on the GTX 1080. On the RTX 3070 they do too (after 4,096 compared with the
form of the kernel before the last one, efdf36793). The kernel test
passes on the GTX 1080, an RTX 2070 SUPER, the RTX 3070, and the last two in one process. Not measured: an RTX 20 card's speed after these changes, two cards, other files.

### Accuracy and speed on two RTX A4000, an earlier commit

All on a rented PC with two RTX A4000 (140 W limit each), `unsloth/gemma-4-26B-A4B-it-GGUF` revision `c099eb48`,
`gemma-4-26B-A4B-it-UD-IQ2_XXS.gguf` (9,922,480,608 bytes, sha256 `52f98e6f...2343` as the repository states), all 3,840
experts in VRAM (7.67 GiB), K/V in FP16. llama.cpp is its public release build for Linux and CUDA.

**Is it right.**

- The converted pack's experts equal the GGUF's bytes for all 30 layers and 128 experts; `gemma4_oldgpu_parity` passes
  (110 cases; the tensor-core attention is at most 0.0083 of the largest value from a double-precision reference, the
  FP32 attention 2.4e-5).
- Exact path against a NumPy reference written from llama.cpp's graph, 19 prompt rows: every layer's output within
  2e-4 to 5e-4 of its norm. Greedy tokens against llama.cpp b13708 on three short prompts: 48 of 48, 48 of 48, 24 of 24.
- One known difference from llama.cpp: it scales a token's row by sqrt(width) in FP32 (53.066 for the 26B), the pack by
  that value rounded to BF16 (53.0) as the checkpoint's own code does. So the comparison is "equal until a near-tie",
  not bits. Otherwise the runtime follows llama.cpp's graph (`src/models/gemma4.cpp`): the router's input is
  rms(x) / sqrt(width) times `ffn_gate_inp.scale`, folded into the router's rows by the converter;
  `ffn_down_exps.scale` goes into an expert's weight; the rotary pairs are (i, i + hd / 2); a full layer without
  `attn_v` takes the key projection as its value.
- 40 replies of 160 tokens that the model wrote itself after prompts of 450 to 680 tokens, the last 128 rows of each
  (5,120 rows, the 256 most likely tokens a row):

  | Pair | KLD | Same first choice |
  |---|---|---|
  | llama.cpp read 8 tokens at a time against llama.cpp with its usual batches | 0.0130 | 97.48 % |
  | exact path against rounded prompt path | 0.0104 | 97.52 % |
  | llama.cpp (8 at a time) against the exact path | 0.0129 | 97.25 % |
  | llama.cpp (usual batches) against the rounded prompt path | 0.0109 | 97.77 % |

  Rounded against exact, both scored on llama.cpp's rows, paired over the 40 texts: KLD difference -0.0002, standard
  error 0.0014, one-sided 95 % upper bound +0.0021; first choice +0.20 points, lower bound -0.14. The bar of the other
  models is +0.002 and -0.3, so the KLD bound is not under the bar with 40 texts.
- **The scale at depth.** llama.cpp against itself (b13708, its usual batches against 8 tokens at a time), 8 replies of
  160 tokens after prompts of 8,031 and of 16,031 tokens of one manual, the last 128 rows of each (1,024 rows a depth):

  | Prompt tokens | KLD | Same first choice | Mean NLL of the two |
  |---|---|---|---|
  | 450 to 680 (the table above) | 0.0130 | 97.48 % | |
  | 8,031 | 0.0081 | 97.27 % | 0.1175 / 0.1143 |
  | 16,031 | 0.0099 | 96.78 % | 0.1322 / 0.1283 |

  So two correct programs are about 0.01 KLD and 97 % apart for this file at every depth tried, and a verdict on a Tegel
  path, which is a paired difference against the exact FP32 path with the bars above, is read beside these figures and
  not against zero. No error bar was computed for the two deep rows, and their prompts overlap, so whether 0.0081 and
  0.0099 differ is not known. For 80 more short texts llama.cpp's rows are there (10,240 rows); Tegel's are owed.
- **What this gate cannot see.** Two arithmetics of the same file are 0.01 KLD apart here on text the model wrote
  itself, and 0.23 to 0.30 on five conversations it would not have written (NLL 1 to 7), llama.cpp against itself
  included. The other models' gates resolve 0.001. So a gross fault of the rounded path is excluded, a small cost is
  not, and of Tegel's own paths nothing is known beyond 700 tokens of prompt except one text of 8,526 tokens.
- One card, the layers divided over two cards (`--gpu-mode split`), the second card as the experts' helper (`peer`) and
  the other card alone write the same 64 and the same 1,785 tokens (the model ended its text there); windows of drafted
  rows (`--spec 8`, `--spec 16`: 188 of 401 and 191 of 407 drafts kept) write them too.
- `--gpu-plan` says 11,103 MiB for a context of 16,896 tokens (before the ring grew by 88 MiB); `nvidia-smi` showed
  10,431 MiB at most during a start with a short prompt. A long prompt's peak has not been sampled.

**How fast.** Plain decoding (`--spec 0`), `--max-context 16896`, each prompt read cold and 128 tokens written, two runs
of each engine in turns (Tegel, llama.cpp, llama.cpp, Tegel); commit 17d37ee1e against llama.cpp b13759
(`-c 16896 -ngl 99 -ub 512 --fit off -ctk f16 -ctv f16 -fa on`). The other card ran somebody else's job meanwhile.

| Prompt tokens | Tegel reads, tok/s | llama.cpp reads | Tegel writes, tok/s | llama.cpp writes |
|---|---|---|---|---|
| 2,048 | 2,613 / 2,611 | 2,426 / 2,427 | 68.0 / 67.9 | 93.8 / 94.4 |
| 8,192 | 2,053 / 2,045 | 2,572 / 2,573 | 61.6 / 61.4 | 90.9 / 90.7 |
| 16,384 | 1,590 / 1,587 | 2,463 / 2,462 | 52.3 / 52.2 | 87.7 / 86.8 |

Both cards, same file and flags, in the order split, peer, llama.cpp, llama.cpp, peer, split (commit 17d37ee1e):

| Prompt tokens | Tegel `split` reads | Tegel `peer` reads | llama.cpp reads | `split` writes | `peer` writes | llama.cpp writes |
|---|---|---|---|---|---|---|
| 2,048 | 2,631 / 2,627 | 2,505 / 2,483 | 3,007 / 3,010 | 72.9 / 72.4 | 68.2 / 68.0 | 99.8 / 99.2 |
| 8,192 | 2,690 / 2,651 | 1,983 / 1,972 | 4,234 / 4,207 | 66.7 / 66.6 | 61.7 / 61.6 | 95.6 / 95.5 |
| 16,384 | 2,519 / 2,493 | 1,552 / 1,548 | 4,371 / 4,365 | 55.8 / 55.8 | 52.5 / 52.4 | 91.3 / 91.2 |

`peer` is one card's speed here: every expert of this file is on the first card already. Both engines read faster on
two cards than on one although the layers run one card after the other. That is odd; the suspected cause, not tested,
is the 140 W limit of these cards (one card alone read at 133 to 137 W with its clock held down, two cards each work
half the time), and the other card ran somebody else's job during the one-card runs. So compare engine with engine in
one table, not one table with the other.

What `--gpu-mode auto` takes there, old rule against new, same two cards and flags (`--spec 0 --max-context 16896`), in
the order old, new, new, old; the old rule took the helper, the new one the split ("gpu-mode auto: split, card 0 has
room for every expert and a helper card none to compute"), and both wrote the same texts:

| `--gpu-mode auto` | Reads 2,048 | Reads 8,192 | Writes after 2,048 | Writes after 8,192 |
|---|---|---|---|---|
| old: the helper | 2,533 / 2,492 | 2,008 / 1,980 | 68.9 / 68.1 | 62.1 / 61.6 |
| new: the split | 2,612 / 2,597 | 2,653 / 2,642 | 72.7 / 72.4 | 66.5 / 66.4 |

Tokens a second, prompts read cold, 128 written, two loads each. These figures are from the first form of the rule,
in Gemma 4's own fit. The rule is now asked through the shared layout (`LayAsk::helper_idle` in `src/oldgpu/lay.hpp`),
which Gemma 4 alone answers so far; a forced `--gpu-mode peer` is not asked. With that form the split case was not
started on a card again (the rented cards were returned): the layout's host test covers it (`oldgpu_staged_test`). On
the home pair of 8 GB cards, where the main card has no room for every expert, `auto` still takes the helper (one
start, measured with the new form).

**Where the time went, UD-IQ2_XXS on an RTX A4000, before the changes of this page's first table.** A kernel trace of 8,192 read and 128 written, before the ring grew (microseconds a token on
the card, Tegel against llama.cpp): reading: attention of the window layers 171 against 16, of the full layers 145
against 28, experts 79 against 144, dense products 82 against 91, router and weighted sum 63 against 29, all kernels
587 against 387. Writing: dense products 4,599 against 3,838, experts 2,606 against 1,889, attention of the full layers
2,393 against 616, of the window layers 2,069 against 1,204, output head 1,406 against 1,202, norms 1,072 against 974,
router and sum 793 against 433, all 16,026 against 11,256.

| What is slow | Seen | Remedy | Expected (calculated, not measured) |
|---|---|---|---|
| Window layers of a long prompt | 64 rows a launch, 16 blocks | Done: the ring keeps 512 rows beyond the window | Measured: reading +17 % at 2,048, +19 % at 8,192, +15 % at 16,384 |
| Full layers of a long prompt | 14.8 ms a launch of 512 rows at depth 4,000 against llama.cpp's 2.9 | Done, twice on RTX cards and once on GTX cards: techniques [44](TECHNIQUES.md#44-one-attention-kernel-on-tensor-cores-for-wide-heads-written-rows-in-two-terms) and [36](TECHNIQUES.md#36-fp32-prompt-attention-in-tiles) | Measured: the first table of this section |
| Attention of written tokens | Exact FP32: 482 us a full layer and 83 us a window layer against 118 and 46 | Done: tensor cores in two terms on RTX cards, tiles on GTX cards | One row at 8,192 keys: RTX 3070 135 us, GTX 1080 297 |
| Dense products of a written token | 170 launches a token against 87 | Query, key and value rows from one read of the input | Up to -0.7 ms |
| Experts of a written token | 51 and 37 us a launch against 35 and 28 | Not looked into | Up to -0.7 ms |
| Norms after attention and MLP | 18 and 15 us a launch against 3 | Fewer barriers a row | Up to -0.6 ms |
| Routes copied to the host in a written token | The card idles 14 us a layer between the router and the MLP (two small copies in the same stream) | The MLP in a second stream, or the routes written by a launch into page-locked memory | -0.4 ms |
| Router of a long prompt | 40 us a token against 2 | Done: tiles with the same sums ([28](TECHNIQUES.md#28-a-block-keeps-its-weights-while-many-rows-pass)) | Measured on a GTX 1080: 64.5 to 19.6 us a token |

**A written token's launches** (above). UD-IQ2_XXS, every expert in VRAM, `--spec 0 --max-context 16896`, prompts read cold,
128 tokens written, tok/s of the two runs of an arm; the arms of a job in turn, there and back; every arm wrote the same
text at each length. `base` is the program before both changes (63669eb6ed65), the other three are a922f5c48492 with
`--side-queues off` (the one launch for q, k, v alone), `on` and `auto`. Reading did not change.

| | prompt | base | one launch | + side queue (`on`) | `auto` | llama.cpp b13759 |
|---|---|---|---|---|---|---|
| RTX A4000, 140 W | 2,048 | 76.7 76.9 | 78.0 78.2 | 80.9 80.8 | 80.8 80.9 | 93.8 |
| | 8,192 | 73.5 73.6 | 74.7 74.8 | 77.3 77.2 | 77.2 77.3 | 90.8 |
| | 16,384 | 69.8 69.9 | 70.8 70.9 | 73.2 73.1 | 73.1 73.2 | 87.3 |
| RTX 3060, 100 W | 2,048 | 65.2 | 68.0 67.8 | 70.7 70.4 | 70.6 70.4 | 77.4 77.1 |
| | 8,192 | 61.9 | 64.1 63.8 | 66.3 66.1 | 66.2 66.1 | 75.1 75.0 |
| | 16,384 | 58.4 | 60.2 59.9 | 62.3 62.2 | 62.1 62.1 | 72.4 72.2 |

`auto` took the side queue in every start: 9.50 against 9.99 and 9.49 against 9.97 ms on the A4000, 10.73 against 11.35
and 10.75 against 11.38 on the RTX 3060 (these with the timing as it first was: means over 24 different tokens). The base ran once on the RTX 3060 in this job (its other start found the card
still held by a run before it); an earlier job there gave 65.7 / 62.1 / 58.6. llama.cpp's column is from other jobs on the
same cards (the A4000's as means of two). Both reference texts (64 and 2,119 tokens after one prompt) came out the same
with `off`, `on` and `auto`, with `--spec 0` and with `--spec 4`. In windows, one run each on the A4000: the 2,119 tokens
took 24.98 s with `off`, 24.04 s with `on` and 24.01 s with `auto` (which timed a window of 4 rows at 16.13 against
17.16 ms); the windows' widths are timed too, so the three runs did not draft alike (232 of 523, 242 of 576, 243 of 572
drafts kept). Not measured in this job: RTX 20 and GTX cards, two cards, experts in RAM (the next table has 8 GB cards). llama.cpp still writes 9 to 19 % faster on
these two cards, more the longer the context.

**With experts in RAM** (8 GB cards, the same file, `--spec 0 --max-context 8704`, FP16 K/V, prompts read cold, 128 tokens
written, program 9958d9c47948, ms a written token after 2,048 / 8,192; one run an arm, the same texts as above in every
arm):

| | experts on the card | `off` | `on` | in the other order: `on` | `off` |
|---|---|---|---|---|---|
| RTX 2070, 175 W, PCIe 3.0 x16 | 2,032 to 2,043 of 3,840 | 13.18 / 14.03 | 13.63 / 14.56 | 13.48 / 14.45 | 13.85 / 14.76 |
| RTX 3070, 220 W, PCIe 4.0 x8 | 2,216 | 11.21 / 11.84 | 11.04 / 11.74 | 11.10 / 11.77 | 11.29 / 11.94 |

On the RTX 2070 the arm that ran first was the faster one both times (about 3 %, cause not looked for), so these runs of
128 tokens show no difference there: 13.51 against 13.55 ms and 14.40 against 14.51 as means of the two orders. On the
RTX 3070 the side queue was faster in both orders: 1.5 and 0.8 %, then 1.7 and 1.4 %. Longer runs on the RTX 2070 settle it for that card
(e15de0f61ba4 with `--prompt-attention fast`, four loads in the order off, on, on, off, the same tokens in all four, the
time of every written token taken as its line arrived):

| RTX 2070, ms a written token (mean) | `off` | `on` | `on` | `off` | side queue |
|---|---|---|---|---|---|
| 624 tokens after 2,048 (95 % of the expert uses on the card) | 13.405 | 13.004 | 12.950 | 13.415 | 3.2 % less |
| 500 tokens after 8,192 (94 %) | 14.235 | 13.855 | 13.888 | 14.293 | 2.8 % less |

By the medians of the steps it is 3.7 to 4.0 % and 3.0 to 3.3 %; two runs of the same way were 0.0 to 0.4 % apart. Windows
were not measured there and keep one queue under `auto`; no GTX card was measured either, and there `auto` finds out for single rows
on the card it runs on.

A timing at the start does not answer for these cards. With one fixed token (the first form, which found the experts of
that token all on the card) it promised 7 to 10 % on both. With the 24 spread tokens it said the side queue was slower:
-2.9, -4.0, +0.2 and -3.7 % in four starts on the RTX 2070 (bb5648563bc7; windows of 4 rows -1.1 %), -4.3 to -2.5 % in
four on the RTX 3070. Counted on the RTX 2070 (a throwaway counter, 8fbc88b5a99b): of the 13,440 expert uses of such a
timing 3,518 were computed by the CPU and 1,456 sent up the link, 37 % off the card, where the texts had 5 to 9 %. Tokens
without a text route unlike a text, and as the timing must not move experts, none of theirs comes onto the card.

Measured with the trial on the RTX 2070 (8 GB, about 1,810 to 1,860 of 3,840 experts in RAM, `--prompt-attention fast`,
cold, 624 tokens written after 2,048 and 500 after 8,192): ten starts, each decided for the side queue at the first
check, 128 steps a way, with gains of +3.7 to +5.4 % (standard errors 0.3 to 0.5) and medians such as 12.74 ms in one
queue against 12.17 beside it. `auto`, `on` and `off` wrote the same text in each job. Three of the starts had `--spec 4`;
the windows' own trial, which that program still had, did not decide in them, nor in 45 replies of one load (41 to 45
drafted tokens a reply), and was taken out. Whole replies cannot be compared from these jobs: one arm ran 6 % slower
than its neighbour in both ways.

On the RTX 3070 (8 GB, 2,216 of 3,840 experts on the card, the same flags and text, 624 written after 2,048): two
starts, both decided for the side queue at the first check, +2.8 % +- 0.3 (10.55 ms against 10.26) and +3.0 % +- 0.2
(10.43 against 10.11); `auto`, `off` and `auto` wrote the same text. That is more than the 1.5 to 1.7 % of the 128-token
arms above, which compared whole arms.

The gain depends on how many experts are in RAM. One start on the same card with `--vram-reserve-mib 2048`, which left
about 1,220 experts on the card instead of about 2,000, overturned the family's rule: one queue, after 256 steps a way,
14.10 ms against 14.25 beside (90th percentiles 15.44 and 15.88), gain -1.0 % +- 0.7. That is the case the trial is
for; it is one start, and no second share of experts between the two was measured.

The trial's figures come from the step times above (simulated before it was written: ways in the order one, beside, beside, one, medians, the standard error of a median from the MAD): 64 steps
a way give a standard error of 0.5 to 0.6 % of a step, 128 give 0.4 %, 256 give 0.3 %, and the spread of the simulated
decisions fits those figures; a step's MAD is 1.1 to 2.3 % of its median.

## Owed before it is called working

1. Logits of short prompts equal on the three card families, and with every expert forced to the CPU. (The kernel test passes on a GTX 1080, an
   RTX 2070 SUPER and an RTX 3070, and the model runs on all three families.)
2. The accuracy gate with more texts until its bound decides, and with prompts of 8,000 and 16,000 tokens; if the
   rounded prompt path does not stay inside llama.cpp's own spread there, it goes behind a flag.
3. The accuracy of a file larger than UD-IQ2_XXS (UD-IQ4_XS runs, only its speed is measured), the 31B and a dense size.
4. Rewind and prefix reuse across the window layers' rings; park and restore.
5. `--gpu-plan` against the peak of a long prompt.
6. `verify_pack.py` does not know this pack's form (experts fused as gate and up, the folded router, rows left out): it
   reports problems on a correct pack.
7. The token ids of the engine's own prompts against llama.cpp's tokenizer (every run so far fed token ids).
8. The comparison with llama.cpp on a card that holds every expert, again: the A4000's tables are of an earlier commit.

Sources: Basalt's Gemma 4 runtime (the layer's order, the pack's keys), llama.cpp (the GGUF's names and types, its graph
for the two folds, MIT), FlashAttention's one pass with a running softmax as Basalt's prompt attention and Tegel's Muse
and Inkling kernels use it, Tegel's shared old-card parts ([techniques](TECHNIQUES.md)).
