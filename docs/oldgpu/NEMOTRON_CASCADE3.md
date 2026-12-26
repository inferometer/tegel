# Nemotron Cascade 3 on GTX 10, RTX 20 and RTX 30 cards

An old-GPU build runs [Nemotron Cascade 3](../models/nemotron-cascade3.md) on a runtime of its own,
`src/models/nemotronh/oldgpu`, with the shared kernels of `src/oldgpu`. This page says how its output is computed and how it
compares with llama.cpp. Where to get the model and how to convert it: [the model's page](../models/nemotron-cascade3.md#pack).

## Output

- Generated tokens, and prompts that add up to 64 tokens to a conversation, are computed in FP32. Their bits do not depend on how the
  tokens are divided into calls or on whether the card or the CPU computes an expert.
- A longer prompt rounds the activations for the integer products, to 16 bits before the Q8_0 matrices and to 8 bits before the
  experts, and uses FP16 tensor cores for attention. All its tokens are computed that way, whatever the chunk size.
- Attention uses the tensor cores only when every card of the run has them (RTX 20 and later).

## Checked against llama.cpp

The reference is llama.cpp at commit 29b52d398 on the CPU, with the GGUF the pack was made from (Q8_0 matrices, Q4_0 experts).
llama.cpp's CPU path rounds the inputs of every quantized matrix to 8 bits. For the exact reference the Q8_0 matrices, all but the token
table, were unpacked to FP32 in the GGUF, so that their inputs are not rounded. The experts were left in Q4_0: their inputs are
still rounded.

Compared were the full logits of two texts on an RTX 2070 SUPER, engine commit 69e201b09:

| Engine against | Tokens | Mean KL | Median | Largest | Same top token |
|---|---|---|---|---|---|
| FP32 matrices | 298, read as one prompt | 0.0026 | 0.0006 | 0.082 | 293 of 298 |
| FP32 matrices | 62, read one at a time | 0.0038 | 0.0017 | 0.032 | 60 of 62 |
| FP32 matrices | 698 of a second text, read as one prompt | 0.0031 | 0.0014 | 0.042 | 669 of 698 |
| the GGUF as it is | 298, read as one prompt | 0.041 | 0.020 | 0.52 | 266 of 298 |

The output of each of the 52 layers was compared for the first 8 tokens, by its relative error (root mean square). That build was
816fcc27b with an added dump of the layers' outputs; its logits in the table's runs are bit for bit those of 69e201b09.

- With FP32 matrices the first layer, a Mamba-2 layer, agrees to four decimals for all 8 tokens. The first difference comes with
  the first expert layer, 0.001 to 0.006, where llama.cpp rounds.
- With the GGUF as it is, the first layer already differs by 0.006 to 0.010. Rounding the inputs in a double-precision
  recomputation of that layer gives the same size.
- The error jumps in single rows where one expert of the six differs: 9 of 184 choices. In 8 of them the sixth and the seventh score lie closer
  together than the scores of the two programs.

Not covered by a reference: other texts, anything past token 700, llama.cpp's CUDA path, and logits from a GTX 10 or RTX 30 card or
from two cards. A prompt of 4,637 tokens, which takes two chunks, gave the same logits in two runs, and the text went on sensibly; its
logits were not compared with llama.cpp's.

## Checked through the server

One run each on an RTX 2070 SUPER, temperature 0:

- **Chat** (commit 0213c9320): a short question without thinking and a calculation with thinking were answered correctly.
- **Tool calls** (commit 34ba5b988): one call ended the turn, with `tool_choice` auto and required; a question about two cities gave two calls, and one
  with `parallel_tool_calls: false`. With the tool's result the answer was right. Before that commit the
  same request repeated its call ten times, up to the reply's limit: the tool grammar, which is on by default, did not let the model end
  its turn after the line break it writes behind a call.

A continued chat and a cold read of the same text can differ slightly: the last token of each request is computed like a generated
one, in FP32, and stays in the state. With 2,100 tokens kept from the request before, the last 40 rows
of a prompt had a mean KL of 0.00036 (largest 0.0020) against a cold read at 2,561 tokens, and 0.0045 (largest 0.078) at 4,637
tokens; the top token was the same in all 40 rows both times. A test build that computed that one token like the rest gave equal
bits at 2,561, 4,100 and 4,637 tokens.

The kernels have a test of their own, `nemotronh_oldgpu_parity`, against double precision. It passed on a GTX 1080, an RTX 2070 SUPER and an
RTX 3070.

## Windows for repeated text

The model has no draft layer, so a server drafts only by lookup: where a reply repeats text of its conversation, the tokens that followed there
are verified in one pass of up to 4 rows (`--spec N` sets 2 to 8; `--spec 0`, `--suffix-draft 0` or `--reproducible` turn it off). A refused draft
leaves no trace: the Mamba layers' state and convolution tails are kept before a window and run again over the rows that stay.

- **Tokens:** plain decoding, windows of 4 with right drafts, windows of 6 with wrong drafts mixed in and windows of 8 that run every row gave
  the same 160 tokens after a 705-token prompt, on a GTX 1080, an RTX 2070 SUPER, an RTX 3070 and the two RTX cards with the layers divided
  (commit dc6167b95 on the GTX 1080, 856f8fc36 on the others). Through the server, five replies and a reply cut off inside its windows had the
  same text with and without windows.
- **Speed,** tokens a second written, without windows and with them, greedy, two runs each in the order A B B A, each run a new server:

  | Reply | RTX 3070 + RTX 2070 SUPER, layers divided | RTX 3070 | GTX 1080 (PCIe x8) |
  |---|---|---|---|
  | a file of 1,900 tokens written again with one change | 95.2 -> 190.5 | 62.8 -> 93.9 | 39.3 -> 61.7 |
  | a story, 500 tokens | 89.2 -> 88.3 | 59.2 -> 58.3 | 37.2 -> 36.9 |
  | the file explained, 500 tokens | 88.9 -> 88.8 | 57.6 -> 57.6 | 36.6 -> 36.4 |
  | new code, 600 tokens | 91.5 -> 98.3 | 58.1 -> 58.6 | 36.9 -> 37.7 |
  | a table from a text, 191 tokens | 94.8 -> 95.8 | 64.0 -> 62.7 | 39.6 -> 39.6 |

  Means of the two runs; the two runs of a kind differed by at most 1.3 %. RTX cards: commit 8a1cabd39 through the server, context 16,384. GTX
  1080: commit dc6167b95, the same prompts as token ids to the engine, since that PC has no server. The RTX 2070 SUPER alone was not timed.
- **Known cost:** text that repeats nothing can be written slightly slower, because the lookup still offers a few drafts there and most are
  refused. With experts on the CPU a refused window costs about one more token's time. The most measured was on the RTX 3070 alone: the story
  1.5 % slower and the table 2.0 % slower (60 ms of a three-second reply). `--spec 0` turns the windows off.

## The output head

The card lists a token's highest logits, and the host copies and searches the list in place of the whole vocabulary. With two cards each
multiplies a part of the output matrix (`src/oldgpu/head_part.*`, shared with NemoChonk). Against the commit before, same tokens, two runs
each, 2,048 and 8,000 tokens read cold in a context of 8,192:

| Cards | Written | Before | Now |
|---|---|---|---|
| RTX 3070 with RTX 2070 SUPER | 600 after 2,048 | 167.1 and 167.5 tok/s | 174.7 and 176.3 |
| the same | 128 after 8,000 | 98.2 and 97.4 | 100.4 and 100.8 |
| RTX 3070 alone | 600 after 2,048 | 98.2 and 98.9 | 99.7 and 100.2 |
| GTX 1080 alone | 600 after 2,048 | 58.2 and 58.2 | 58.4 and 58.3 |

The 600 tokens repeat much of their prompt, so the windows above write them faster than other text. Prompts read the same on all three. With
two cards the first one holds the matrix a second time and about 30 experts fewer.

## The CPU's share in long chunks

At 26b0ec12d new prompts of several thousand tokens read 11 to 16 % slower on one RTX 3070 than at ef487d22c (8,000 tokens 2.4 to 2.5 s
instead of 2.1 s, 14,000 tokens 4.7 s instead of 4.2 s): in a 4,096-token chunk the CPU's share of the experts was about 14 experts of 8
to 66 rows, 25 ms of CPU for 6 ms of uploads, and the card, not the links, bounds such a layer. The share is now left to the links where it
would cost the CPU more than twice its uploads (`HostShare::kMostLinks`): 8,000 tokens read in 2.08 s and 14,000 in 4.21 s, against 2.13 s
and 4.20 s at ef487d22c, and a turn of 300 new tokens keeps its gain, 0.48 s instead of 0.89 s (two runs each, 64 tokens written, same
texts). The 64 tokens after the 8,000-token read are written 3 % slower than at ef487d22c (17.9 against 17.4 ms a token).

**Known limit: the same rule makes an RTX 2070 SUPER alone (PCIe 3.0 x8) read 9 to 12 % slower.** Prompts read cold, 214b5977c against
26b0ec12d, the version before, same texts, one card alone:

| Card | Prompt | Context | 26b0ec12d | 214b5977c | Time |
|---|---|---|---|---|---|
| RTX 2070 SUPER 8 GB, PCIe 3.0 x8 | 2,048 | 32,768 | 1,982 and 1,978 ms | 2,217 and 2,218 ms | +12 % |
| the same | 14,000 | 32,768 | 7,808 and 7,877 ms | 8,552 and 8,554 ms | +9 % |
| RTX 3070 8 GB, PCIe 4.0 x8 | 2,048 | 16,384 | 1,027, 976 and 960 ms | 981, 981 and 981 ms | even |
| the same | 8,000 | 16,384 | 2,609 and 2,472 ms | 2,069 and 2,067 ms | -19 % |
| the same | 14,000 | 16,384 | 4,780 and 4,690 ms | 4,196 and 4,200 ms | -11 % |

The likely cause is that over the slower link the refused share would still have helped; no run with the limit off has tested that on this
card. On the RTX 3070 writing is even: 256 tokens within 1.1 %, three runs each. A rule from measured times, in place of the fixed number, is open.
