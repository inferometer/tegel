# Long contexts on cards before Blackwell

For Qwen4-35B-A3B and Qwen3.8-Flash-Next. The attention cache (K/V) of these models takes 20.5 and 24.6 KB of VRAM a token with
`--kv fp16`: 2.5 and 3.0 GiB at 128K (calculated for Flash-Next). On an 8 GB card that is most of the room the experts have.

**For contexts far beyond 32,000 tokens** Qwen4-35B-A3B has a more exact way to read on RTX 20 and RTX 30 cards: `--prompt-attention accurate`. The
default there, `fast`, reads 4 to 5 % faster on an RTX 3070 and lost nothing in our tests up to 32,000 tokens, but at 60,000 it was outside our
limits ([figures](PROMPT_ATTENTION.md)).

**In VRAM the K/V grows with the chat.** At the start it has memory for 2,048 tokens, and the experts have the rest. As the chat grows,
the experts' last places give way, 2,048 tokens at a time. So a large `--max-context` takes no experts from a short chat. When a
short chat follows a long one, the experts get the room back once an answer has written 64 tokens in a row. The server closes a thinking
that reached its budget with a prompt of its own, and the count begins again there, so a short answer may not get that far. Little is lost by
that: measured with Qwen4-35B-A3B-UD-IQ4_XS on an RTX 3070 with an RTX 2070 SUPER (`--gpu-mode split`, `--max-context 262144`), a short chat
after one of 54,000 tokens wrote 98.3 to 98.9 tokens a second with the room back (7,067 experts' places in place of 6,391) and 98.2 to 98.7
without, and after one of 198,000 tokens 97.7 to 98.0 (7,067 in place of 4,556) against 97.0 to 97.5. Giving the room back took about
30 ms of the answer, and the long chat's next first token then came 40 ms later (560 against 518 ms at 54,000 tokens). So it pays only
for a short chat that goes on for some hundreds of tokens. The memory stays with the engine all the time, so
another program cannot take it from a running chat. The start line `the K/V grows with the chat` gives the sizes and the experts that stay
at the full context. With the layers on two cards the K/V grows on each.

A step that fails ends neither the engine nor a chat. The room is asked for before a request is read and before each part of an answer,
on every card, before anything is computed. If a card cannot give it, the pages go back to the experts and the chat's K/V stays as it was:
a prompt is answered with a 400 that names the card (`the K/V could not grow to N tokens on CUDA1`), an answer under way ends where it
stands (a stream has the text written so far, then an error with the reason; without a stream the answer is a 500 with the reason), and a
parked chat keeps its copy. The same request sent again goes on from the tokens the chat already has. A step takes no new memory from
the card; the log has a warning if one ever does. `--diag-kv-fail N` makes the Nth step fail once, for a test.

Measured with Qwen4-35B-A3B-UD-IQ4_XS on a GTX 1080 Ti (11 GB) with `--max-context 131072`, fp16: a chat starts with 5,043 of 10,240
experts in VRAM instead of 3,296. With 2,048 prompt tokens and 128 generated, two runs each, it writes 51.6 tokens a second instead of
49.6.

A GTX 1080 (8 GB, PCIe 3.0 x8) with the same context starts with 3,188 experts instead of 1,441. With 2,047 prompt tokens and 256
generated, two runs each, 5d60ae043 reads 771 tokens a second and writes 48.0; 09262db76 read 718 and wrote 41.3. Part of that comes from
faster kernels: with a context of 17,000 the two write 48.2 and 45.6.

An RTX 3070 and an RTX 2070 SUPER with the layers on both and the same context start with 7,193 and 7,212 experts instead of 5,464 and
5,484. With 20,000 prompt tokens and 128 generated, two runs each, 6629b6519 reads 2,951 and 2,865 tokens a second and writes 95.2 and
95.6; 79fe2b438 read 2,563 and 2,775 and wrote 91.9 and 93.0.

The engine can keep the whole K/V in page-locked RAM instead. The card then holds the block index (1.3 and 1.5 KB a token) and, for
every attention layer, the blocks of cells it read lately: 20,480 cells, 0.4 and 0.5 GiB together. A token's attention reads at most
2,051 cells of a layer, which the index picks. The card fetches those it lacks before the attention runs. The arithmetic is the same,
so the output has the same bits as with the K/V in VRAM.

- **By itself** the engine does this only when the card cannot hold the K/V of `--max-context`. On 8 GB with `--kv fp16` that is so at
  262,144 for Qwen4 and at 131,072 for Flash-Next. Otherwise the K/V stays in VRAM, also where RAM would be faster. The start log says
  when it goes to RAM. When RAM has no room for it either, the start ends before loading and names the context that VRAM holds.
- **Just below the longest context the card holds**, few or no experts stay in VRAM: none at 237,568 with Qwen4 on an RTX 3070 (8 GB).
  `--kv-resident 20480` keeps about 2,500 there. The speeds were not measured.
- **On two cards** (`--gpu-mode split`) the layers are cut so that each card has room for the K/V of its layers at the whole context, beside
  the buffers of a prompt, wherever such a cut exists. A card without that room sets all of its K/V aside at the start and holds no expert.
- **`--kv-resident N`** does it with N cells of a layer on the card (at least 20,480). N equal to `--max-context` keeps all in VRAM.
  It pays in long chats: a GTX 1080 (`--max-context 131072`) writes 42.3 tokens a second with 120,000 tokens in use instead of 39.9, but
  44.3 instead of 45.4 with 4,000; the two are even at about 65,000 (calculated from these).
  With 6 GB of VRAM every prompt is read in 50 to 60 % of the time, and short chats are written about 5 % slower. Without it the room left at
  131,072 tokens is so small that prompts are read 512 tokens at a time instead of 8,192. `tegel setup` therefore writes it there. GTX 1080
  with 2 GB of its VRAM held by another program, Qwen4 UD-IQ4_XS, no drafter, 128 tokens written of which 112 are timed, A B B A, two runs
  each with the same text, commit 0a6818cd5:

  | Prompt, tokens | Read with it, seconds | Without it | Written with it, tok/s | Without it |
  |---|---|---|---|---|
  | 2,702 | 3.4, 2.9 | 5.2, 5.2 | 39.2, 40.6 | 42.5, 41.5 |
  | 22,181 | 24.6, 23.3 | 46.7, 46.7 | 38.2, 39.6 | 41.0, 39.9 |
  | 85,362 | 106.3, 104.8 | 213.5, 214.0 | 36.9, 38.4 | 35.4, 34.4 |
- **`--kv int8`** halves the RAM and the traffic, and changes the output.
- The RAM is taken at the start, for all of `--max-context`: 2.5 GiB (Qwen4) and 3.0 GiB (Flash-Next) at 128K, twice that at 256K.
  The start line `attention history in RAM` states the sizes.
- A pasted file is read a little slower, since a long prompt picks many more blocks than a generated token.

## What 128K and 256K cost a chat

Qwen4-35B-A3B UD-IQ4_XS, `--kv fp16`, no drafter, greedy, one run for each number, commit 84850e978. A cold prompt of 7,389 tokens, another of
59,867, then a next question in that second chat; 128 tokens written after each. At 262,144 the K/V lies in RAM on one card, and in VRAM
on the two. The text is the same at both contexts. Tokens a second:

| Cards | `--max-context` | Experts in VRAM at the start | 7,389 read / written after it | 59,867 read / written after it | Written after the next question |
|---|---|---|---|---|---|
| GTX 1080 (PCIe 3.0 x8) | 131,072 | 3,110 | 871 / 44.7 | 823 / 42.1 | 42.7 |
| | 262,144 | 2,662 | 905 / 44.2 | 768 / 42.0 | 41.9 |
| RTX 3070 (PCIe 4.0 x8) | 131,072 | 2,917 | 2,966 / 88.1 | 2,642 / 81.4 | 76.0 |
| | 262,144 | 2,469 | 3,092 / 84.8 | 2,566 / 80.2 | 77.3 |
| RTX 3070 with an RTX 2070 SUPER, `--gpu-mode split` | 131,072 | 7,113 | 3,571 / 105.0 | 3,888 / 97.3 | 95.9 |
| | 262,144 | 7,089 | 3,488 / 104.3 | 3,857 / 98.9 | 95.3 |

## Measured

Qwen4-35B-A3B IQ4_XS, `--kv fp16`, `--max-context 131072`, a chat of 99,035 tokens that goes on with a pasted file of 8,612 tokens and
128 generated ones. Every row has the same text. One run for each number, commit f6930cf88.

| Card | K/V | Experts in VRAM | Reading the file | Generation |
| --- | --- | --- | --- | --- |
| RTX 3070 (PCIe 4.0 x8) | RAM | 2,549 of 10,240 | 9.3 s | 53.6 and 58.3 tok/s |
| | VRAM | 1,211 | 9.1 and 9.3 s | 45.9 tok/s, and 36.2 in a run that something disturbed |
| RTX 2070 SUPER (PCIe 3.0 x8) | RAM | 2,459 | 12.5 s | 44.4 tok/s |
| | VRAM | 1,121 | 11.9 s | 41.7 tok/s |

On the 2070 SUPER the RAM pays after about 400 generated tokens for a file of this size, so there it is worth the flag for long
answers. On the two cards together generation gained nothing: 61 to 66 tok/s either way (commit 40819e557).

## A short turn on a long chat

A turn of 65 to about 2,500 new tokens is read as one chunk, and most of its time used to be the link: every routed expert that
is not on the card was uploaded whole (1.7 MB with Qwen4 IQ4_XS), though a turn of 134 tokens uses most of them for one or two
rows. Now the CPU computes those experts with the card's own integers while the link brings the others, divided as the next
section says. The outputs have the same bits wherever an expert is computed, and the expert tier admits what it
admitted before: an expert that enters the tier behind its upload still goes by the link. Covered types: IQ4_XS and Q4_K.
A chunk in which a second card helps is left to that card.

Qwen4-35B-A3B IQ4_XS on an RTX 3070 (PCIe 4.0 x8) with a Ryzen 5 3600XT, 3,048 tokens of chat kept, 64 tokens written after each
turn, time from the request to the first and to the 25th written token, the PC otherwise idle, two runs each, commit 632bc045f
against b79ed9a39:

| New tokens | First token before | now | Token 25 before | now |
| --- | --- | --- | --- | --- |
| 134 | 460 and 457 ms | 271 and 272 | 760 and 751 ms | 565 and 566 |
| 204 | 517 and 506 | 313 and 313 | 816 and 804 | 611 and 612 |
| 404 | 660 and 650 | 437 and 437 | 971 and 961 | 748 and 757 |
| 704 | 755 and 744 | 562 and 564 | 1,057 and 1,040 | 858 and 861 |

With the layers on that card and an RTX 2070 SUPER the first token of the same turns came 9 to 36 ms earlier (271 to 262 ms at
134 new tokens, 518 to 483 at 704). A turn of 64 tokens or fewer is computed in FP32 and is not changed by this.

## The CPU's part of a long prompt's experts

For the models with experts in RAM (Qwen4-35B-A3B, Qwen3.8-Flash-Next, Inkling 2 Mini, Nemotron Cascade 3, NemoChonk) the links,
the CPU and the cards work at once on a layer of a prompt of more than 64 tokens. An expert the CPU computes spares the link its
upload and the card its products, so a layer takes as long as the slowest of the three:

- the links: the uploads still to come, by the link's speed measured at the start;
- the cards: a time for an expert and one for a row, fitted to the launches of one layer in seven. Timing them all made a long
  read 1.0 % slower on a GTX 1080;
- the CPU: its times in the last layers, for whole experts on as many threads as it has.

The CPU gets the experts with the fewest rows, as many as make that maximum smallest, and none where they would save less than 1 %.
It is timed again now and then after layers without a share, for at most 0.5 % of their time, so a CPU that other programs held up
gets its part back. Nothing of this is set for a certain machine. `--prefill-cpu-share 0` turns the CPU's part off, another value up
to 1 sets it by hand; the output has the same bits either way.
