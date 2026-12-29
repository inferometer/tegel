# Inkling 2 Mini on GTX 10, RTX 20 and RTX 30 cards

An old-GPU build runs Inkling 2 Mini on a runtime of its own, `src/models/inkling2/oldgpu`, with the shared kernels of
`src/oldgpu`. The upstream runtime needs FP8 and FP4 tensor cores.

## Pack

The program has to be built with `inkling2` in `BASALT_MODELS`, or with every model; the example in the [README](../../README.md) builds
two others.

The IQ4_NL GGUF of ggml-org converts without a change to its weights:

```sh
uv tool run --from huggingface-hub hf download ggml-org/Inkling-2-Mini-GGUF Inkling-2-Mini-IQ4_NL.gguf --local-dir models
.venv/bin/python tools/convert/convert.py --gguf models/Inkling-2-Mini-IQ4_NL.gguf --out models/Inkling-2-Mini-IQ4_NL.basalt --workers 4
```

Both files together take 35.3 GB of disk; the GGUF can go afterwards. Leave `--compat-bf16` out: with it the output head is stored as
BF16 and takes more VRAM. More about the types: [tensor types](TENSOR_TYPES.md).

The public `Inkling-2-Mini-NVFP4-MX8.basalt` of the [model's page](../models/inkling2.md) (19.6 GB) loads as it is, without its drafter.
It has been tried on one RTX 2070 SUPER with a text of 219 tokens. Its speed has not been measured.

## Cards

- **One card:** everything lies on it but the token embedding and the experts that do not fit, which stay in RAM. While tokens
  are generated the CPU computes those; for a prompt of more than 64 tokens they are copied to the card chunk by chunk (4,096 tokens).
  In a chunk of fewer than 512 tokens the CPU computes the experts that few rows use, with the card's integer products and the
  same bits, while the others are copied: on a GTX 1080 (PCIe 3.0 x8, Ryzen 5 2600) a cold prompt of 99 to 399 tokens was read
  19 to 23 % sooner (1,528 to 1,175 ms at 99 tokens, 2,798 to 2,277 ms at 399; commit 8dc8f5ae7 against 9a91f20fa, two runs each),
  one of 699 or 1,999 tokens as before. Not measured on other cards.
  Longer chunks have a CPU share too where it helps, by measured times
  ([LONG_CONTEXT.md](LONG_CONTEXT.md#the-cpus-part-of-a-long-prompts-experts)): on that GTX 1080 6,600 tokens are read in 27.0 s,
  against 27.9 s before it (8b0b0b82f and 214b5977c, two runs each, same texts). With the faster controllers and the lent places below
  it is 20.5 s (81aa438ce, two runs, same texts).
- **A second card as helper** (`--gpu 0,1 --gpu-mode peer`) holds and computes experts only.
- **A second card with layers of its own** (`--gpu 0,1 --gpu-mode split`): the first card runs the first layers, the second the rest, each with
  its K/V, its state and its experts. The core's three passes go from card to card through page-locked RAM, and a long prompt is cut in
  halves so that both cards work at once. The logits are those of one card for every cut and chunk. With two cards the mode must be named:
  without `--gpu-mode` the start is refused, so nothing chooses the helper where it is the slower way; `--gpu-mode auto` asks the engine
  to choose (below).
- **Which of the three,** on an RTX 3070 (PCIe 4.0 x8) with an RTX 2070 SUPER (PCIe 3.0 x8), Ryzen 5 3600XT, prompts read cold,
  `--max-context 16384`, commit 81aa438ce, means of two runs:

  | Mode | Layers | 8,191 tokens read | 1,999 tokens read | A token written after the 8,191 |
  |---|---|---|---|---|
  | One card (RTX 3070) | 24 | 4,122 ms | 1,228 ms | 24.2 ms |
  | Helper | 24, 0 | 6,122 ms (8,192 tokens) | 1,624 ms | 18.6 ms |
  | Split, default | 12, 12 | 4,686 ms | 1,732 ms | 18.2 ms |
  | Split, `--gpu-share 14,10` | 14, 10 | 4,198 ms | 1,652 ms | 18.3 ms |
  | Split, `--gpu-share 15,9` | 15, 9 | 4,017 ms | 1,588 ms | 18.2 ms |

  Both ways of using the second card write about a quarter faster than one card. One card reads short prompts fastest; at 8,191 tokens the
  split with the right cut is 2.5 % ahead of it. Cut at 15 layers it is ahead of the helper in every column. In the default split the second card copied
  17.4 GB of experts over its slower link while the first card waited (one traced read at bafa04ea1).
- **Where to cut:** the start times both cards for a moment, their products for a prompt chunk and their links from RAM, and cuts where the
  slower of the two is done soonest with a long prompt. For each cut it adds what a card computes and what it uploads: a card's kernels wait
  for the experts it has no room for, three times for a core layer (6 to 17), and the experts in the places a long chunk borrows are
  uploaded too. Cuts that leave a card much less of its experts than the most even one are left out. The start prints the rates, the cut and
  the times it expects (`the cards' products run at ...`). `--gpu-share A,B` sets the cut by hand (`--gpu-share 15,9` gives the first card
  15 of the 24 layers) and always wins. On the pair above the start chose 15 layers for the RTX 3070 and read 8,191 tokens in 4,066 and
  4,058 ms; by hand, 14 layers read them in 4,215 ms, 15 in 4,059, 16 in 4,201, 17 in 4,264 and 18 in 4,490 (one run each, same logits,
  commit c66ca724f; the hand-set runs 1232e095d to c66ca724f, which differ in the choice only). The times it prints are for the choice, not
  a forecast: they came out 19 to 38 % under the measured reads.
  An idle card runs slower for its first 0.2 s (its clock rises after that: an RTX 3070 by 10 %, an RTX 2070 SUPER by 19 %), so the cards
  work for 0.3 s before they are timed, both at once, and a cut whose time is within 2 % of the best one's gives way to the next higher
  cut. That makes the choice steadier, not fixed: the RTX 2070 SUPER's rate read 8,927 once against 9,712 G weights a second and the cut
  stayed at 15, but at a context of 16,384 two starts cut at 14 and at 15, near the 2 % border. The start prints the free memory and the
  times of the two best cuts. To compare two programs on a split, give both the same cut with `--diag-gpu-cut N`.
- **`--gpu-mode auto`** chooses among the three by a plain rule, with no estimate of speed: one card where it holds every expert (a second
  one then adds only its link); else the split, where a cut leaves both cards room for their layers; else the helper. If the chosen way
  does not start, it takes the next. The log says which and why (`gpu-mode auto: split: one card lacks room for the experts, and both take
  layers`). The rule stands on the table above, one pair of cards: the split wrote as fast as the helper and read faster. An estimate of
  each mode's speed was tried and is not in: against measured times its reading was off by 38 % under to 60 % over and its writing by 0.6
  to 3.1 times, differently by mode, because a pack's usage profile ranks the experts and does not say how often a token meets one.
  A second card far slower than the first, or on a far slower link, may make one card the better choice, which the rule does not see:
  compare `--gpu 0` with `--gpu 0,1 --gpu-mode auto` on a prompt and an answer as long as your own, and name the mode that wins.
- The log line `card N: experts: X of 3072 in VRAM` says how many fit. The most used ones get the places.
- A prompt chunk of more than 512 tokens keeps its rows in the places of the least used experts in VRAM, which leave the card for
  that chunk, so more experts fit: 1,140 in place of 956 on a GTX 1080 with `--max-context 4096`. There (PCIe 3.0 x8, 180 W, Ryzen 5 2600)
  600 tokens after a prompt of 1,999 were written 8.0 % sooner (23,360 to 21,628 ms) and 256 tokens after one of 159 6.8 % sooner
  (9,466 to 8,860 ms), and that prompt was read 6.9 % sooner; the 1,999 tokens were read 1.3 % later (7,752 to 7,855 ms), since the
  experts that left come back over the link. Commit ba2175732 against 214b5977c, two runs each, same tokens. On an RTX 3070 alone
  (PCIe 4.0 x8, Ryzen 5 3600XT, `--max-context 4096`, the same commits, two runs each): 600 tokens after a prompt of 1,999 were written
  10.7 % sooner (17,583 to 15,883 ms), 256 after one of 159 8.3 % sooner (6,321 to 5,838 ms), and the 1,999 tokens were read in 1,571 ms
  before and 1,567 ms after.
  A chunk borrows the places its own rows need, in pieces of 512: a turn of 600 tokens in a chat takes the places of 1,024 rows, not of
  the longest chunk, so fewer experts leave the card and come back.
- 512 MiB of each card stay free for the desktop and other programs, not the 1 GiB of the upstream runtime; `--vram-reserve-mib` changes it.
  Another 244 MiB of the first card are left for a copy of the conversation's state, which only the server takes.

`--max-context` is 32,768 unless given.

## K/V

The 8 visits of the full-attention layers keep every position: 32 KiB a token with `--kv fp16`, the default, and 17 KiB with
`--kv int8`. At 131,072 tokens that is 4.0 and 2.1 GiB. The 40 visits of the window layers keep the last 1,536 positions: 240 and
128 MiB (all calculated).

- **It grows with the chat,** like Qwen4's ([LONG_CONTEXT.md](LONG_CONTEXT.md)): 2,048 positions at the start, then 2,048 more at a time
  from the places of the least used experts, which get them back once a much shorter chat has written 64 tokens in a row. With the layers
  on two cards it grows on each. The logits do not change.
- **The start refuses** a context whose K/V can never fit beside the weights, and names the longest that does.
- **A prompt's chunks** are 8,192 tokens long (4,096 beside a helper card), and shorter where the K/V of the whole context leaves too little room for their
  rows beside it, first with fewer parts of the experts' upload ring. The log says so (`a prompt is read N tokens at a time`, `its upload
  ring has N parts`). Shorter chunks read slower, with the same logits: an expert is uploaded once a chunk and visit however many rows
  the chunk has. Measured, IQ4_NL, 8,191 tokens cold, context 36,864, chunks of 4,096 (63edd581e) against 8,192 with the places lent by
  rows, two runs each in the order A B B A, the same logits: RTX 2070 SUPER alone (PCIe 3.0 x8) 6,689 and 6,590 ms against 5,217 and
  5,224 ms, 27 % faster. On a rented RTX A4000 (16 GB, 2,496 experts in VRAM, so fewer uploads to save; a hint, not a home number):
  8,191 tokens 4,231 to 4,018 ms, 31,999 tokens 18,187 to 17,265 ms, 1,099 tokens 776 to 762 ms, and 2,047 tokens 1,154 to 1,165 ms,
  1 % slower.
  On the pair (RTX 3070 and RTX 2070 SUPER, cut at 14) the same read took 4,133 and 4,103 ms against 3,900 and 3,703 ms. The first
  tokens written after a cold read of that length come a little later, once: 512 tokens took 9,410 and 9,524 ms against 9,566 and
  9,547 ms on the pair (about 0.1 s, as much as with 128 tokens), and the first 64 of a chat's first reply on the RTX 2070 SUPER
  2,656 and 2,638 ms against 2,832 and 2,783 ms, against 1.3 s saved in the read before them. The cause is taken to be the experts of
  the borrowed places coming back to the card while the first tokens are written (not measured apart). In a chat's later turns (2,400,
  800, 2,298 and 762 new tokens after 7,262) no read was slower on the RTX 2070 SUPER, on the pair or on the RTX 3070 alone (two runs
  each, A B B A). One turn stands out and is not explained: the read of the 762 new tokens is 15 to 20 % faster on all three (RTX 3070:
  1,211 and 1,198 ms against 983 and 981 ms), where the 800 new tokens two turns earlier gain 2 to 4 %, and on the RTX 3070 the 64
  tokens written after it come 7 % later (1,938 and 1,911 ms against 2,043 and 2,100 ms), so that turn as a whole is 1 to 4 % faster.
  The other replies on the RTX 3070 are within 2 % (later), on the pair and the RTX 2070 SUPER level.
- **`--kv int8`** stores codes of 8 bits with an FP16 scale for every 64 values of a head, in the windows too, as the upstream runtime
  does. **It costs accuracy, so fp16 is the default.** Against exact arithmetic (the mean KL divergence of the last 512 rows of a text, RTX 2070
  SUPER, b7956fb2a and later with the same kernels): 0.0078 for int8 and 0.0049 for fp16 at 8,192 tokens (three texts), 0.0080 and 0.0054
  at 32,768 (two texts). The likeliest token stays the same in 96.7 % and 97.7 % of the rows at 8,192, and in 98.4 % and 98.5 % at 32,768.
  In three chats int8 stayed nearer to fp16 than on texts, 0.001 against 0.004 ([figures](../precision/inkling2.md#int8-in-chats-on-older-cards)).
  A chat stored on disk with one format is read again by a server with the other.
- **Not in RAM:** a token's attention reads the whole cache. At 131,072 tokens int8 that is 2.3 GB, about 0.18 s for each
  token over a link of 13 GB/s (calculated).

Measured on a GTX 1080 (8 GB, 180 W, PCIe 3.0 x8, Ryzen 5 2600) with `--max-context 131072`, prompts read cold, 64 tokens written, one run
for each number. Before: ec3e3d813, which reserved the K/V of the whole context at the start. After: b7956fb2a.

| | Experts at the start | At 131,072 tokens | After 300 tokens | After 8,000 | After 32,000 |
|---|---|---|---|---|---|
| Before, fp16: written | 263 | 263 | 14.9 tok/s | 13.0 | 12.4 |
| After, fp16: written | 1,154 | 256 | 24.6 | 23.2 | 19.0 |
| After, int8: written | 1,195 | 737 | 25.4 | 23.2 | 21.4 |
| Before, fp16: read | | | | 310 | 244 |
| After, fp16: read | | | | 311 | 245 |
| After, int8: read | | | | 306 | 234 |

Both fp16 programs wrote the same tokens. On a GTX 10 int8 reads a little slower: its FP32 prompt attention takes 13 to 16 % longer for
the full layers from 8,000 positions on.

The model has run on these cards:

| Cards | Longest prompt, tokens |
|---|---|
| One RTX 2080 Ti | 8,200 |
| One RTX 2070 SUPER | 32,000 |
| RTX 3070, with an RTX 2070 SUPER for experts | 130,899 |
| One RTX 3060 | 8,200 |
| Two RTX 3060, the second for experts | 8,200 |
| One GTX 1080 | 32,767 |
| One GTX 1080 Ti | 1,984 |
| One RTX 3070 | 300 with the generated ones |

### A longer chat than the card holds

`--kv zha` (experimental, off by default) is a trade for chats of 100,000 tokens and more on a small card, for one who accepts the loss it
brings, most of all in dialogue. **int8 stays the recommendation** wherever it fits; the start says so.

- **What it does:** the full layers' keys and values lie in RAM in 4 bits, and the card holds the last 1,024 to 1,087 of them in 8 bits and four
  summaries of every 64. A token reads the recent ones, the first 64 and up to 256 of the other chunks of 64, those that their summaries rank
  best: all of them in a chat of up to about 17,000 tokens, a sixth at 100,000. Every other chunk counts as its best summary. The windows stay
  in fp16.
- **Memory (calculated):** RAM 1.1 GiB at 131,072 tokens and 2.3 GiB at 262,144. On the card about 0.5 and 0.6 GiB, where int8 takes 2.1 and 4.2.
- **Accuracy in the long chats it is meant for (measured):** 3 times as far from fp16 as int8 in a coding agent's chat and 15 times in a
  dialogue between people, and the replies' likelihood gets measurably worse in both. Up to about 38,000 tokens it is 1.5 to 2.7 times as far,
  without a measurable loss. KL divergence from fp16 on an RTX A4000 (3dfa94465; int8 of the first four rows 1bd090a43), +- 95 % bounds:

  | Read | int8 | zha | Same likeliest token, int8 | zha | Negative log likelihood, zha |
  |---|---|---|---|---|---|
  | Four texts, 32,000 tokens | 0.0034 +- 0.0033 | 0.0058 +- 0.0062 | 98.3 % | 97.9 % | +0.002 +- 0.003 |
  | A coding agent, 34,911 tokens | 0.0009 +- 0.0006 | 0.0015 +- 0.0008 | 99.3 % | 99.3 % | -0.002 +- 0.004 |
  | A coding agent, 38,243 tokens | 0.0012 +- 0.0007 | 0.0019 +- 0.0007 | 99.4 % | 98.2 % | +0.002 +- 0.008 |
  | Two people over many days, 23,303 tokens | 0.0008 +- 0.0001 | 0.0021 +- 0.0009 | 98.6 % | 97.5 % | -0.001 +- 0.004 |
  | The second agent, at 91,600 to 123,900 tokens | 0.0009 +- 0.0003 | 0.0029 +- 0.0010 | 99.4 % | 98.5 % | +0.009 +- 0.008 |
  | The two people, at 96,000 to 115,300 tokens | 0.0011 +- 0.0002 | 0.0163 +- 0.0020 | 98.6 % | 92.4 % | +0.022 +- 0.015 |

  Chats: public ones that grew turn by turn, the first 48 tokens of 19 to 45 replies; the last two rows are the same replies behind other
  chats of the same kind. Texts: the last 512 rows of a cold read. Ten access codes in 130,700 tokens, at 5 to 95 % depth, were all found.
- **Limits:** three chats and four texts, with replies by another model or by people; fp16 is not exact itself.
- **The published method also stops at 16 % of the chunks,** which binds up to about 103,000 tokens; beyond, the two are the same. It was further
  off in the three short chats (0.0081, 0.0111 and 0.0207) and the texts (0.0148). Reading up to 256 costs 7 % of the reading speed and 3 to 4 %
  of the writing speed (24,000 and 60,000 tokens, 128 written, RTX A4000, both programs twice).
- **Speed (measured on an RTX A4000, 16 GB, where int8 fits too):** `--max-context 131072`, 128 tokens written, 3dfa94465, int8 / zha / zha /
  int8. After 100,000 tokens read cold zha wrote 40.0 and 40.1 tok/s and int8 33.4 and 36.1, and it read 1,434 and 1,437 against 1,306 and 1,313.
  After 8,000 it was slower: 47.0 and 42.8 against 49.3 and 47.8, read 1,726 and 1,722 against 1,853 and 1,875. An 8 GB card: not measured yet.
- **Not yet:** more than one chat at a time and layers divided between two cards (both stop the start). A second card can compute experts.

The method is CrownedSilverFox's (PolyStrata [#336](https://github.com/simplexai-labs/PolyStrata/pull/336), MIT, after
[arXiv 2610.42112](https://arxiv.org/abs/2610.42112)): most kernels are adapted from it. New here: a choice that does not depend on
the order threads finish in, so that a chat gives the same logits after a restore and however its prompt is cut into chunks.

### When to use split

- **Measured, one pair only** (RTX 3070 with RTX 2070 SUPER, the table above): with the best cut 8,191 tokens are read about as fast as on
  one card (2.5 % sooner), 1,999 tokens 29 % slower, and a token is written in a quarter less time. The brake on reading was the RTX 2070
  SUPER's link (PCIe 3.0 x8): 17.4 GB of experts crossed it in the traced read.
- **Expected, not measured:** more gain with two equally fast cards, with both on PCIe 4.0 or x16 links, and with more VRAM, where fewer
  experts cross the links. Less with one card or link much slower than the other.
- **To try it:** start with `--gpu-mode split` (or `auto`), then compare with one card and with `--gpu-mode peer` on a prompt as long as
  your own. `--gpu-share` with the layers next to the chosen cut shows whether the start chose well on your pair.
- Results from other pairs of cards are welcome on Inferometer: [`tegel bench`](../community.md) takes the same flags and uploads the
  run. Trouble with a pair goes to the [issues](https://github.com/inferometer/tegel/issues).

## Several chats at once

- **`--max-running N`** (2 to 4, with `--serve`) holds N conversations on the cards and runs their requests at the same
  time. Without the flag, or with 1, nothing changes: one conversation, the same bits, the same memory.
- **What a chat owns:** its position, its convolution inputs, its windows' rings and its caches of the full layers. A change
  of chat swaps which of them the layers work on and copies nothing.
- **How they run:** chats that write at the same time go through the weights together, a token of each in one pass:
  the mix, the projections, the router, the experts and the output run once for all rows, and each chat's rows attend
  over its own caches. On one card; with a second card that takes layers the chats take turns, a token each. A prompt is
  still read in one piece: the others wait for it.
- **Same output:** a chat's logits have the bits they have alone. Checked on a GTX 1080 (PCIe 3.0 x8, 180 W) with
  `--max-running 3 --max-context 32768`, with `--kv fp16` and with `--kv int8`: three chats of two turns each, prompts of
  279 to 5,254 tokens, 48 tokens written, greedy; all six answers and the logits of all 276 decoded rows were those the
  same chats got one after the other on a start without the flag. On an RTX A4000 with four chats and fp16, 800 rows were
  each decoded alone and beside one, two and three other chats: every row had one hash
  (`--exp concur9_logit_hash=1` prints them).
- **Memory:** every further chat takes room from the experts at the start, for its rings, its convolution inputs and the
  first 2,048 positions of its caches. On that GTX 1080 at 32,768 tokens of context, fp16: 1,154 of the 3,072 experts in
  VRAM with one chat, 1,030 with two slots, 912 with three: about 120 experts (0.55 GiB) a further chat. With int8:
  1,195 with one, 1,055 with three (70 experts, 0.33 GiB, a further chat).
- **Speed:** every chat has less than alone, all of them together more, and a chat stands still while another chat's
  prompt is read. Tokens a second of all chats together, each count twice, fp16, `--max-context 32768`, prompts read
  beforehand:

  | Card and start | 1 chat writes | 2 write | 3 write | 4 write |
  |---|---|---|---|---|
  | GTX 1080, no slots | 20.8, 22.0 | | | |
  | GTX 1080, `--max-running 2` | 20.1, 21.5 | 24.9, 24.9 | | |
  | GTX 1080, `--max-running 3` | 18.0, 18.6 | 23.1, 21.9 | 26.2, 24.8 | |
  | RTX A4000 16 GB, `--max-running 4` | 47.8 to 49.4 | 59.0, 59.5 | 67.2, 66.8 | 71.9, 72.0 |

  GTX 1080 (PCIe 3.0 x8, 180 W): three chats of about 4,155 tokens, 160 written each, over the whole round through the
  server. RTX A4000 (2,157 of 3,072 experts on the card): four chats of 3,700 to 4,000 tokens, 200 written each, through
  the engine's own lines, on a rented PC whose second card may have run another job. On the GTX 1080 a start with three
  slots is about a tenth slower for one chat than a start without: fewer experts are on the card. With cold prompts of
  3,253 to 4,649 tokens that start together, the reads (477 to 610 tokens a second, one after the other) stop the
  writers, and the third chat's first token comes after all three reads.
- **The caches share one context:** all chats together hold at most the K/V of one whole `--max-context` in the experts'
  last places; a growth past that is refused before anything moves (the tier's test). The server then moves idle chats
  to RAM, or lets a chat wait for another's window, and a chat that left the card gives back all but its first 2,048
  positions at once. Checked on that GTX 1080 with `--max-context 8192` and three chats that grew to 4,526, 5,673 and
  5,780 tokens: every turn was answered and reused its chat's start, nothing was refused. Chats that together pass the
  room swap through RAM every few tokens, which is slow; it was not timed. Where every expert fits beside one whole K/V
  but not beside N, the chats still share that one context's room, and the memory beside the experts stays unused.
- **A chat that its client closes** while others write leaves them as they are: checked with three chats on that GTX
  1080, the two others gave the text they give alone and the closed chat's next request reused its prompt.
- **Not with** `--kv zha` or `--vision`: the index and a prompt's pictures are one conversation's, and the start refuses
  them with `--max-running` 2 or more.
- **Not measured yet:** two cards (a helper card, divided layers), and RTX cards' speeds.

## Output

- Generated tokens, and prompts that add up to 64 tokens to a conversation, are computed in FP32, with the same bits on the card
  and on the CPU.
- A longer prompt rounds the activations for the integer products and uses FP16 tensor cores for attention. All its tokens are computed that
  way. When a GTX 10 card takes part, attention is FP32 on every card.
- That FP32 attention asks for a step's cache cells before it uses the first, since commit 025286502. On a GTX 1080 (PCIe 3.0 x8, 180 W, Ryzen 5 2600)
  a cold prompt of 1,999 tokens was read 17 % faster (7,726 and 7,748 ms before, 6,606 and 6,579 ms after, `--max-context 4096`, 128 tokens
  written) and one of 8,191 tokens 29 % faster (35.3 and 35.5 s before, 27.4 and 27.5 s after, `--max-context 16384`), with the same tokens,
  the same logits and the same speed of writing. Before: 214b5977c. Not measured on GTX 16 cards or beside an RTX card.
- The controllers of the looped layers keep a block's weights for up to 128 rows of a chunk, since commit 8f95abf37, with the same bits. Their
  kernels take half the time for 512 rows (RTX 3070 2.7 to 1.2 ms, GTX 1080 7.2 to 3.9 ms). On the GTX 1080 above a cold prompt of 1,999 tokens
  was read 4.0 % faster (6,586 and 6,584 ms before, 6,307 and 6,355 ms after) and one of 8,191 tokens 4.0 % faster (27.3 and 27.6 s before,
  26.4 and 26.4 s after), with the same tokens and logits and the same speed of writing. On an RTX 3070 alone (PCIe 4.0 x8, Ryzen 5 3600XT,
  `--max-context 16384`) the 8,191 tokens were read 13.5 % faster: 4,823 and 4,895 ms before, 4,284 and 4,280 ms after, same tokens.
- The controllers' two products have sums of an order of their own since commits a6f43c150 and c294610a7, and the router's product of a
  chunk runs in tiles since 09c63ddb0. This changes the controllers' bits and so the logits, by rounding noise only: every value stays
  FP32. The accuracy run that clears it (conversations and prompts of 16,000 and 32,000 tokens against the exact arm) has NOT run yet.
  The down product gives a warp a tile of rows and outputs (eight rows and four outputs from 32 rows on, four and four below, one output
  of one row for a written token); a lane adds every 32nd four of a row in order, the lanes' sums are folded in halves as Basalt-Ampere's
  controllers fold theirs, and the first and the second half of a lane's fours are summed apart. The up product keeps an output's
  weights in registers for a chunk and adds the rank's 64 products in 16 chains that join as a tree; a written token has a warp an
  output with a lane a chain. A row has the same bits alone, in a window and in a chunk, and the same on an RTX 3070, an RTX 2070 SUPER
  and a GTX 1080 (`inkling2_oldgpu_parity` holds a hash of them). Against FP64 the rms error is 2.257e-07 against 2.280e-07 before for
  the down product and 1.187e-07 against 1.205e-07 for the up product. The kernels alone, three controllers over 8,192 rows, before and
  after: down product RTX 3070 8.09 to 4.73 ms, RTX 2070 SUPER 10.46 to 4.96 ms, GTX 1080 27.39 to 10.83 ms; up product RTX 3070 4.59
  to 3.23 ms, GTX 1080 12.77 to 7.13 ms; one row, three controllers, both products: level (down 0.008 to 0.008 ms on the RTX 3070, 0.012
  to 0.008 on the RTX 2070 SUPER, 0.020 to 0.018 on the GTX 1080; up 0.007 to 0.007 and 0.019 to 0.020). The router's product (128
  experts, 8,192 rows, the same bits): RTX 3070 2.11 to 1.09 ms, GTX 1080 6.07 to 3.33 ms. In the engine, an RTX 3070 alone read a
  cold prompt of 8,191 tokens in 3,530 and 3,517 ms against 3,696 and 3,704 ms before (2,325 against 2,214 tok/s, 4.8 %; `--max-context
  36864`, 1,089 of 3,072 experts in VRAM, c294610a7 against 8eb54821f, A B B A). The 128 tokens written after it are no comparison: with
  other bits the two wrote different texts, which fetch other experts from RAM.
- That FP32 attention computes a cache cell's address by sums and stages the relative table's rows, since commit 855325e68, with the same
  bits over FP16 and over int8 cells. A 64-bit product for an address costs a GTX 10 ten instructions, and the bias read the table from the
  card's memory for every row and key. The kernel alone, 512 rows, before and after: a window layer 8.6-10.0 to 4.6 ms on a GTX 1080 and
  3.3-3.7 to 2.0 ms on an RTX 3070; a full layer over 8,000 keys 40.0 to 29.5 ms and 16.8-18.9 to 13.3 ms; over 32,000 keys 145 to 113 ms
  and 61.4 to 50.8 ms. A run of RTX cards alone does not use this kernel: it reads with FP16 attention on tensor cores, so its prompts do
  not change.
- The same kernel stages a tile's keys as the cache has them and the relative table by quads. Three blocks then run on a GTX 10's
  processor where two did, and a warp's 32 reads of the table no longer wait for two banks of shared memory. Same bits. The kernel alone,
  512 rows, before and after: a window layer 4.68 to 3.69 ms on a GTX 1080, 4.15 to 3.01 ms on an RTX 2070 SUPER and 2.04 to 1.66 ms on an
  RTX 3070; a full layer over 8,000 keys 30.0 to 25.7 ms, 26.6 to 21.2 ms and 13.3 to 11.8 ms. On the GTX 1080 a cold prompt of 8,190
  tokens (`--max-context 16384`) was read in 14.5 and 14.4 s against 15.6 and 15.4 s before (567 against 529 tok/s), the same logits.
- A long chunk's expert products read their small tables (bounds, rows, expert pointers) on the card, since commit f5190d70e, with the same
  bits. They lay in page-locked host memory, and on the GTX 1080 rounding 2,560 rows by row numbers kept there took 1.36 ms against
  0.13 ms with the numbers on the card. Every launch of every layer paid that.
- The two together on the GTX 1080 above, `--max-context 16384`, a cold prompt of 8,190 tokens: 24.5, 24.6 and 24.6 s before (383574e71,
  333 tok/s), 15.4 s after (531 tok/s), the same logits and tokens. With 32,000 tokens (`--max-context 36864`) 131.1 s at 6ef65dda2 and
  83.2 s at d9da715c9, the same logits.
- Where a prompt is cut into chunks, how many experts lie in VRAM, and a second card do not change the output. The first five rows of the
  table above gave the same tokens and the same probabilities for the same requests.

## Speed

| Cards | Experts in VRAM | Prompt read, tok/s | Generated, tok/s |
|---|---|---|---|
| RTX 2080 Ti, 300 W | 1,369 of 3,072 | 1,692 and 1,694 | 38.2 and 38.1 |
| RTX 3060, 120 W | 1,600 of 3,072 | 1,010 and 1,039 | 36.5 and 37.1 |
| Two RTX 3060, the second for experts, 120 W each | all | 1,049 and 1,052 | 47.5 and 47.2 |
| RTX 2070 SUPER, 215 W | 772 of 3,072 | 1,045 and 1,046 | 36.6 and 36.5 |

Two runs each with a cold prompt of 8,191 tokens and 128 generated ones, `--max-context 16384`; all gave the same tokens. The first three
rows are from commit 6ee00e193, with PCIe 3.0 x16 and server CPUs, a Xeon E5-2686 v4 and two E5-2673 v4 (20 threads used). The RTX 3060
allows 170 W and ran at the limit it had. The RTX 2070 SUPER ran commit 88bc0a08e, with PCIe 3.0 x8 and a Ryzen 5 3600XT. The prompt is source code that breaks off, and the output goes on with it.

A GTX 1080 Ti (250 W, PCIe 3.0 x16, Core i5-8500 with 5.76 CPUs for the container) held 1,493 of the 3,072 experts with `--max-context 8192`.
It read prompts of 1,984 tokens at 351 and 374 tok/s and wrote 128 tokens at 28.5 and 28.0 tok/s, at commit d7e754749 through the server.

### Against other engines on a GTX 1080

The same file for all, `Inkling-2-Mini-UD-Q4_K_XL`, on a GTX 1080 (8 GB, 180 W, PCIe 3.0 x8, Ryzen 5 2600, 45 GiB RAM): a cold prompt, 128
tokens written, a context of 36,864, drafting off, every expert computed. The engines ran one after the other and then in reverse order,
so each figure has two runs, both shown.

| Engine | Read 2,048 tokens, tok/s | Read 8,192 | Read 16,384 | Written, tok/s | Experts in VRAM |
|---|---|---|---|---|---|
| Tegel f5190d70e, the IQ4_NL file | 526 and 509 | 531 and 527 | 471 and 469 | 23.5 to 24.1 | 1,154 of 3,072 |
| Tegel f5190d70e | 490 and 491 | 488 and 487 | 436 and 436 | 23.5 to 25.4 | 1,154 of 3,072 |
| Tegel a4937b85d (c) | 240 | 245 and 245 | 229 | 23.8 to 25.4 | 1,154 of 3,072 |
| Tegel 6ef65dda2 | 236 (a) | 244 and 245 | 228 and 228 | 22.0 to 24.2 | 921 of 3,072 |
| RustingStrata 1.9.1 | 284 and 282 | 240 and 237 | 203 and 205 | 12.6 to 18.5 | none kept (its log) |
| PolyStrata 1d358f5 | 170 and 171 | 180 and 180 | 178 and 177 | 9.9 to 10.4 | 1,357 of 3,072 |
| llama.cpp b13708 | 116 and 117 | 117 (b) | 116 (b) | 11.9 to 12.5 | not in its log |

(a) Its other run, the first of the whole series, gave 214. (b) One run: the longer prompts were left out of the reverse order for time.
(c) A second series an hour later, against d9da715c9 (f5190d70e merged with it), which read 490, 485 and 486, and 435 tok/s there; one run
at 2,048 and 16,384 tokens. With the IQ4_NL file at 8,192 tokens: 321 tok/s against 529.

- Tegel: the command line with a token file, K/V in FP16. f5190d70e lets the K/V grow with the chat (0.30 GiB at the start); 6ef65dda2 takes
  1.36 GiB for the whole context at the start and so holds fewer experts. It counts 2,047, 8,191 and 16,383 prompt tokens.
- RustingStrata: `bench` on its CUDA backend, `--kv f16 --mtp 0 --spec-type none --tail-skip 0`.
- PolyStrata: `strata-poly` with the flags its setup writes for this card, `--attn-requant q5_k --loop-bf16`, without the setup's
  `--tail-skip 4`, and with `--no-draft --window 1 --lookup 0`. The two setup flags change its output a little.
- llama.cpp: `llama-completion -fa on -fitt 700 -t 6`, the same text as a prompt.
- What separates the Tegel rows: a4937b85d has the K/V that grows with the chat and so 233 more experts in VRAM than 6ef65dda2, and reads
  no faster for it. The step to f5190d70e is the two changes above: the attention's addresses and the tables on the card.
- Limits: one series on one day; two runs a figure; the outputs of the engines were not compared with each other.

## Checked against llama.cpp

The reference is llama.cpp at commit 29b52d398 on the CPU, with the same IQ4_NL GGUF the pack was made from. Its normal CPU
path rounds the inputs of every quantized product to 8 bits, and its flash attention rounds the queries to FP16. Both were
replaced in the test program: products of Q8_0, IQ4_NL and FP16 rows in FP32 without rounding, flash attention off.
Compared were the full logits of the first 64 tokens of one text. The engine, at commit 8fa766c84 on a GTX 1080, read them one at a time.

| Runs compared, 64 tokens | Mean KL | Largest KL | Same top token |
|---|---|---|---|
| Engine and exact llama.cpp | 0.00107 | 0.0132 | 64 of 64 |
| The same, tokens 0 to 36 only | 0.000000006 | 0.00000003 | 37 of 37 |
| Exact llama.cpp with FP32 and with double sums | 0.00030 | 0.0031 | 63 of 64 |
| Normal and exact llama.cpp | 0.0047 | 0.067 | 62 of 64 |

The last two rows use llama.cpp's flash attention. Up to token 36 the engine and llama.cpp agree to rounding noise. At token 37
the difference jumps, and the tokens after it carry it on. The likely cause is one expert out of 128 that wins or loses its place
by a rounding error; that token's routes were not compared. llama.cpp shows such jumps between two exact runs of its own.

After a 160-token prompt, read with rounded activations, 140 more tokens were compared on each card (exact products, llama.cpp's
flash attention): mean KL 0.0018 on the GTX 1080, with the same top token in 137 of 140, and 0.0018 on the RTX 3070, 140 of 140, on
another text.

Not compared with llama.cpp: other texts, long contexts (nothing past token 300, so the 1,024-token windows never filled), prompts of
more than one chunk, the second card. The second card gives the same output as one card alone.

## Pictures

The release reads images, no video. The pack needs the release's projector (`mmproj-Inkling-2-Mini-BF16.gguf` of ggml-org's
page, 642 MB), which a pack made without it takes afterwards, byte for byte; the converter refuses a projector of another model:

```sh
.venv/bin/python tools/convert/convert.py --mmproj models/mmproj-Inkling-2-Mini-BF16.gguf --into models/Inkling-2-Mini-IQ4_NL.basalt --undo-dir models/undo
```

Start with `--vision dynamic`. The encoder's weights (0.6 GB) wait in RAM. For a picture the encoder runs on the main card in
memory that the experts' last places lend, as a long chunk's buffers do, and the places are filled again before the prompt is read;
the experts of those places keep a copy in RAM, which is what `--vision` costs at rest, and no VRAM (2,494 instead of 2,496 experts
stayed on a 16 GB card). A picture's rows take the place of its cells' token rows as they are, without the embedding norm, as
upstream does. A pack without the projector, or a start without `--vision`, refuses a picture and reads text with the same bits as
before.

**A picture is read whole and on the card**, up to the release's limit of 10,609 cells of 40 pixels (4,120 x 4,120 pixels): the
encoder borrows the room from the experts' last places only while the picture is read (671 MiB for 196 cells, 1,073 MiB for 4,480,
1,234 MiB for 7,500, 1,400 MiB for 10,609), and no place is taken at the start. The experts of those places keep a copy in RAM,
up to 1.4 GiB more where the card holds every expert; the start's log line gives the limit, the room and the copies. A card whose
experts have less room gets a lower limit, the most cells that fit, and a larger picture is scaled down to it in the way the
release scales one over its own limit; the engine's log says so. `--image-full-size` reads such a picture at its own size on the
CPU instead: 199 s for 4,480 cells, 17 minutes for 10,530 (Core i7-13700). Where no card can lend room at all the CPU encodes,
and a picture of more than 1,024 cells is scaled down.

Measured on an RTX A4000 (commit 4edb0d3d1), the encoder alone: 1.35 s for 4,480 cells, 2.3 s for 6,400, 3.05 s for 7,500, 4.25 s
for 9,130 and 5.35 s for 10,609; the model then reads the picture's rows as a prompt (2.4 s for 4,480 rows, 3.9 s for 7,500).
Drawings of 4,480 and 7,500 cells and pages of ordinary print of 6,400, 7,500, 9,130 and 10,609 cells were answered right. One
kind of picture was read wrong: two lines in letters 7 to 8 cells high (about 300 pixels) in a picture of 10,530 cells came back as
"TEGEL 412 2" for "TEGEL 4172" and "waitut" for "walnut". The same letters were read right at 7,840 cells and smaller, and with
doubt in a cut of 5,346 cells. On that very picture the card's rows differ from Basalt's CPU tower by 1.2 % of their size (0.9 to
1.0 % on every other picture, the limit of the test is 2 %), so the encoder gives the model what Basalt's gives it; whether
Basalt's own runtime reads that picture right has not been run.

Measured on an RTX A4000, IQ4_NL, commit b55e626e4, with the engine's own products (no cuBLAS: FP16 tensor cores on RTX cards, FP32
rows and FP32 attention on GTX 10): three drawn pictures with known answers were all answered right (three red circles and two blue
squares; a number and a code word read from the picture; the tallest of four bars); pictures of 160 and 192 cells were encoded in 74
and 80 ms with 665 and 670 MiB borrowed; and a text's logits had the same bits without the projector, with it, and with `--vision`. On two
A4000 with split layers and with a helper card the same pictures were answered right too, with the same tokens as on one card
(commit 1e879bedd, whose encoder still took its products from cuBLAS). On an RTX 3070 the card's rows differ from the CPU encoder's
by 0.9 and 1.0 % of the rows' norm for pictures of 196 and 1,024 cells. No picture has been read by the model on a GTX 10 or RTX 20 card yet.

## Not there yet

At most four conversations at a time, which take turns ([several chats](#several-chats-at-once)); no video, no drafting, `--kv` fp16, int8 or zha only.
