# Inkling 2 Mini's K/V and long chats

How [Inkling 2 Mini](INKLING2.md) keeps a chat's keys and values on GTX 10, RTX 20 and RTX 30 cards: what they take, a chat longer than
the card holds, and several chats at once.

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

## A longer chat than the card holds

`--kv zha` (experimental, off by default) is for a chat too long for the card with int8, for one who accepts the loss it brings, most of all in
dialogue. **int8 stays the recommendation** wherever it starts; a start with zha then says so, and what int8 costs there. Where int8 fits
well, zha gains little speed, on an 8 GB card least.

- **What it does:** the full layers' keys and values lie in RAM in 4 bits, and the card holds the last 1,024 to 1,087 of them in 8 bits and four
  summaries of every 64. A token reads the recent ones, the first 64 and up to 256 of the other chunks of 64, those that their summaries rank
  best: all of them in a chat of up to about 17,000 tokens, a sixth at 100,000. Every other chunk counts as its best summary. The windows stay
  in fp16.
- **Memory (calculated):** RAM 1.1 GiB at 131,072 tokens and 2.3 GiB at 262,144. On the card about 0.5 and 0.6 GiB, where int8 takes 2.1 and 4.2.
- **262,144 tokens on one 8 GB card** (RTX 2070 SUPER, one start each, a prompt of 300 tokens): both formats start. With int8 1,102 of 3,072
  experts are on the card at first, about 140 once the context is full (calculated), and prompts are read in shorter chunks, 2,560 tokens;
  with zha it is 935 throughout. A chat that comes near this length was not run: neither its speed nor zha's accuracy beyond 123,900
  tokens is known, so nothing is recommended there.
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
  After 8,000 it was slower: 47.0 and 42.8 against 49.3 and 47.8, read 1,726 and 1,722 against 1,853 and 1,875.
- **On an RTX 2070 SUPER (8 GB), the same way:** after 100,000 tokens zha wrote 26.1 and 26.6 tok/s against int8's 25.2 and 25.1, and read 985
  and 978 against 970 and 974. After 8,000 it wrote 29.7 and 30.2 against 30.1 and 30.6, and read 1,111 and 1,091 against 1,217 and 1,216.
  So the gain depends on the card and its PC: about 15 % in writing on the first, 5 % here. What limits it here was not measured.
- **Not yet:** more than one chat at a time and layers divided between two cards (both stop the start). A second card can compute experts.

The method is CrownedSilverFox's (PolyStrata [#336](https://github.com/simplexai-labs/PolyStrata/pull/336), MIT, after
[arXiv 2610.42112](https://arxiv.org/abs/2610.42112)): most kernels are adapted from it. New here: a choice that does not depend on
the order threads finish in, so that a chat gives the same logits after a restore and however its prompt is cut into chunks.

## Several chats at once

- **`--max-running N`** (2 to 8, with `--serve`) holds N conversations on the cards and runs their requests at the same
  time. Without the flag, or with 1, nothing changes: one conversation, the same bits, the same memory. A larger N runs 8,
  with a warning.
- **What a chat owns:** its position, its convolution inputs, its windows' rings and its caches of the full layers. A change
  of chat swaps which of them the layers work on and copies nothing.
- **How they run:** chats that write at the same time go through the weights together, a token of each in one pass:
  the mix, the projections, the router, the experts and the output run once for all rows, and each chat's rows attend
  over its own caches. With the layers divided over two cards each card runs its layers for all rows, and the rows of
  all chats cross in one transfer. A prompt is still read in one piece: the others wait for it.
- **Same output:** a chat's logits have the bits they have alone. Checked on a GTX 1080 (PCIe 3.0 x8, 180 W) with
  `--max-running 3 --max-context 32768`, with `--kv fp16` and with `--kv int8`: three chats of two turns each, prompts of
  279 to 5,254 tokens, 48 tokens written, greedy; all six answers and the logits of all 276 decoded rows were those the
  same chats got one after the other on a start without the flag. On an RTX A4000 with four chats and fp16, 800 rows were
  each decoded alone and beside one, two and three other chats: every row had one hash
  (`--exp concur9_logit_hash=1` prints them). The same check with the layers divided over two RTX A4000
  (`--gpu-mode split`, 12 layers a card): 800 rows, one hash each. On an RTX 3070 with an RTX 2070 SUPER (14 and 10
  layers, `--max-running 2`): two chats of two turns, all four answers and the logits of all 184 decoded rows those of
  the same chats alone. On the GTX 1080 with `--max-running 8 --max-context 32768` and fp16 (commit 5578ed818): eight chats of two turns
  each, prompts of 122 to 5,325 tokens, 24 written: all 384 decoded rows had the logits of the same chats one after the other without the
  flag. There with two and with four chats (commit 9ecc3e190, prompts of 299 to 4,314 tokens, 32 written): every text, thoughts included,
  and all 116 and 232 decoded rows as alone, and each second turn went on from its chat's checkpoint. One chat without the flag, 2,048 tokens read and 32 written, has the same logits on either card
  alone and with the layers divided over both.
- **Memory:** every further chat takes room from the experts at the start, for its rings, its convolution inputs and the
  first 2,048 positions of its caches. On that GTX 1080 at 32,768 tokens of context, fp16 (commit 5578ed818): 1,271 of the 3,072 experts in
  VRAM with one chat and 794 with eight, 68 experts (0.30 GiB) a further chat. It was 0.55 GiB before checkpoints left the card
  without a second copy there, which the speeds below still had. The server holds 15 checkpoints of 244 MiB in RAM with eight chats, 6 with
  one.
- **Speed:** every chat has less than alone, all of them together more, and a chat stands still while another chat's
  prompt is read. Tokens a second of all chats together, each count twice, fp16, `--max-context 32768`, prompts read
  beforehand:

  | Card and start | 1 chat writes | 2 write | 3 write | 4 write |
  |---|---|---|---|---|
  | GTX 1080, no slots | 20.8, 22.0 | | | |
  | GTX 1080, `--max-running 2` | 20.1, 21.5 | 24.9, 24.9 | | |
  | GTX 1080, `--max-running 3` | 18.0, 18.6 | 23.1, 21.9 | 26.2, 24.8 | |
  | RTX A4000 16 GB, `--max-running 4` | 47.8 to 49.4 | 59.0, 59.5 | 67.2, 66.8 | 71.9, 72.0 |
  | 2 x RTX A4000, layers divided, `--max-running 4` | 52.1 to 52.5 | 63.6, 63.8 | 71.5, 71.7 | 77.1, 77.2 |

  GTX 1080 (PCIe 3.0 x8, 180 W): three chats of about 4,155 tokens, 160 written each, over the whole round through the
  server. RTX A4000 (2,157 of 3,072 experts on the card): four chats of 3,700 to 4,000 tokens, 200 written each, through
  the engine's own lines, on a rented PC whose second card may have run another job; the two cards together held all
  3,072 experts and ran nothing else. On the GTX 1080 a start with three
  slots is about a seventh slower (18.3 against 21.4 tokens a second) for one chat than a start without: fewer experts are on the card. With cold prompts of
  3,253 to 4,649 tokens that start together, the reads (477 to 610 tokens a second, one after the other) stop the
  writers, and the third chat's first token comes after all three reads.
- **The caches share one context:** all chats together hold at most the K/V of one whole `--max-context` in the experts'
  last places; a growth past that is refused before anything moves (the tier's test). The server then moves idle chats
  to RAM, or lets a chat wait for another's window, and a chat that left the card gives back all but its first 2,048
  positions at once. Checked on that GTX 1080 with `--max-context 8192` and three chats that grew to 4,526, 5,673 and
  5,780 tokens: every turn was answered and reused its chat's start, nothing was refused. Later (commit 9ecc3e190) with three chats of
  3,818 to 4,386 tokens in the same room: they took turns through RAM, and all six texts and 174 decoded rows were those of each chat alone. Chats that together pass the
  room swap through RAM every few tokens, which is slow; it was not timed. Where every expert fits beside one whole K/V
  but not beside N, the chats still share that one context's room, and the memory beside the experts stays unused.
- **A chat that its client closes** while others write leaves them as they are: checked with three chats on that GTX
  1080, the two others gave the text they give alone and the closed chat's next request reused its prompt.
- **Not with** `--kv zha` or `--vision`: the index and a prompt's pictures are one conversation's, and the start refuses
  them with `--max-running` 2 or more.
- **Not measured yet:** more than four chats on two cards or more than three with int8, a helper card with several chats, and the speeds on RTX 20 and RTX 30 cards.
