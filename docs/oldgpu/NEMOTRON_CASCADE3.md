# Nemotron Cascade 3 on GTX 10, RTX 20 and RTX 30 cards

An old-GPU build runs [Nemotron Cascade 3](../models/nemotron-cascade3.md) on a runtime of its own,
`src/models/nemotronh/oldgpu`, with the shared kernels of `src/oldgpu`. This page says how its output is computed and how it
compares with llama.cpp. Where to get the model and how to convert it: [the model's page](../models/nemotron-cascade3.md#pack).

## Output

- Generated tokens, and prompts that add up to 64 tokens to a conversation, are computed in FP32. Their bits do not depend on how the
  tokens are divided into calls or on whether the card or the CPU computes an expert.
- A longer prompt rounds the activations for the integer products, to 16 bits before the Q8_0 matrices and to 8 bits before the
  experts, and uses FP16 tensor cores for attention. All its tokens are computed that way, whatever the chunk size.
- Attention uses the tensor cores only when every card of the run has them (RTX 20 and later). In other runs a longer prompt's attention
  stays in FP32, in a kernel of its own that adds in another order than the one for generated tokens.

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
RTX 3070; the FP32 prompt attention for runs with a GTX card, which came later, has passed on the GTX 1080 alone.

## Windows for repeated text

The model has no draft layer, so a server drafts only by lookup: where a reply repeats text of its conversation, the tokens that followed there
are verified in one pass. A request's copies start at up to `--spec N` rows (2 to 8, default 4), or at 8 behind a match of 8 or more tokens, and widen up
to 16 while they hold; a periodic series may start at 16. `--spec 0`, `--suffix-draft 0` or `--reproducible` turn the windows off. A refused draft
leaves no trace: the Mamba layers' state and convolution tails are kept before a window and run again over the rows that stay.

Beside their logits the 16 rows take no VRAM of their own: what `keep()` reads again of them lies in rows of a prompt's buffer that a written step does
not use. A GTX 1080 wrote the same three replies with copies of up to 16 rows as with 4, and one that repeats code 9 % faster (trial build 801f4d4af,
context 32,768). The checks and speeds below are from builds whose copies had at most `--spec` rows.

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

How many of a long chunk's experts the CPU computes follows from measured times
([LONG_CONTEXT.md](LONG_CONTEXT.md#the-cpus-part-of-a-long-prompts-experts)). Two fixed rules came before it, and each suited only one
of two cards in the same PC (Ryzen 5 3600XT). Prompts read cold, one card alone, same texts, mean of two runs:

| Card | New tokens | Context | 26b0ec12d: no limit | 214b5977c: at most twice the uploads' time | 89880c42e: measured times |
|---|---|---|---|---|---|
| RTX 2070 SUPER 8 GB, PCIe 3.0 x8 | 2,048 | 32,768 | 1,984 ms | 2,260 ms | 1,997 ms |
| the same | 14,000 | 32,768 | 7,701 ms | 8,645 ms | 7,621 ms |
| RTX 3070 8 GB, PCIe 4.0 x8 | 8,000 | 16,384 | 2,540 ms | 2,067 ms | 2,049 ms |
| the same | 14,000 | 16,384 | 4,735 ms | 4,203 ms | 4,003 ms |

The first column's two rows for the RTX 3070 are from another day's runs. A turn of 300 new tokens takes 0.48 s on the RTX 3070 with either
of the last two rules, and took 0.89 s before the CPU had a share.

## Experts that follow the reply

A use of an expert counts half after 32 tokens, not 300, and a prompt's row 0.3 of a written token's; up to 24 experts are on their way to the card
beside written tokens, not 4, and straight from page-locked RAM ([TECHNIQUES.md](TECHNIQUES.md#7-expert-swaps-and-a-start-profile)). A card leaves 300 MiB
free, not 512, and a chat's checkpoints need no copy on it. GTX 1080 8 GB (PCIe 3.0 x8), Ryzen 5 2600, FP16 K/V, context 36,864, `--spec 0`, greedy,
one start each in the order old, new, new, old, the same text in all four:

| | da1864799 | 73a72c83b |
|---|---|---|
| experts on the card, of 2,944 | 865 | 914 |
| 2,001 tokens read cold | 2,184 and 2,144 ms | 2,118 and 2,124 ms |
| 256 tokens written after them | 24.0 and 23.5 ms a token | 18.9 and 18.9 |
| a turn of 170 new tokens behind that reply | 684 and 673 ms | 682 and 665 ms |
| 128 tokens written after it | 22.3 and 22.1 ms a token | 18.4 and 18.4 |
| 16,001 tokens read cold | 20,815 and 20,806 ms | 20,878 and 20,871 ms |
| 256 tokens written after them | 25.0 and 24.7 ms a token | 20.1 and 20.1 |
| a turn of 1,949 new tokens behind that reply | 3,869 and 3,855 ms | 3,843 and 3,854 ms |
| 128 tokens written after it | 26.0 and 25.5 ms a token | 21.0 and 21.0 |

Of the experts that a written token uses, 46 to 55 % were on the card before, 69 to 78 % now. The memory in use moved by 2 MiB between the
load and the end of these runs, so the program takes nothing of the 300 MiB; 285 were free. RTX cards have the same settings and have not been timed with them.

A server also checks copies of earlier text in windows of up to 16 rows (`--spec 4`, its default). The same card, 400 tokens written, `--spec 4`,
the same text in all runs, ms a token of every run:

| Reply | da1864799 | 73a72c83b and 493729a6b: the short memory alone | 3ffc6242d (twice) and 474f22ec7 |
|---|---|---|---|
| a file written again word for word | 10.6, 10.6, 10.5 | 11.8, 11.8, 11.8 | 9.9, 9.9, 9.9 |
| the file with eight names changed: a third of the copied rows are refused | 16.4, 16.2 | 15.4, 15.5, 15.5 | 15.6, 15.6, 16.1 |
| 40 invented records as JSON: half of them are refused | 20.5, 20.5 | 17.8, 17.7, 17.8 | 18.0, 17.9, 17.8 |
| a story, no copies | 22.7, 22.1, 22.2 | 18.9, 19.0, 18.9 | 19.0, 18.9, 18.9 |

- The rows of a window that are refused count as uses of their experts, and that costs nothing: counting only the rows that stay, when they are
  known, made the first reply 4 % and the second 2 % slower and left the other two as they were. Closed.
- With the short memory alone the first reply took 11 % longer than before. Its windows stayed narrow (317 copied tokens in 83 windows, before
  369 in 31): one row had become cheap, five paid, and the price of 16 was a guess from two narrow widths. The drafting policy now tries a copy's full width while
  that width has never been timed, also when a narrower one pays; the tries cost the second reply 1 to 4 % ([TECHNIQUES.md](TECHNIQUES.md#22-lookup-drafting)).

Where a written token's time goes (a trace on the same card, half-life 24, 128 tokens after 2,001; a trace is no speed): of 19.8 ms the
card computes 14.7, of which the Q8_0 matrices take 8.7 and the experts on the card 2.3. It stands still for 5.2, of which it waits 3.9 for
the CPU's experts and 0.6 for the first launch after the routes. The link carries 13.9 experts a token beside it, 12.0 ms.

## Long prompts on a GTX 1080

GTX 1080 8 GB (PCIe 3.0 x8), Ryzen 5 2600, Q4_0 experts, Q8_0 dense, FP16 K/V, context 36,864, `--spec 0`, greedy, one start each in the order old, new, new,
old, prompts read cold but for the kept chat:

| | da1864799 read | 88c6f4d67 read | da1864799 wrote 256 | 88c6f4d67 wrote 256 |
|---|---|---|---|---|
| 4,021 tokens | 1,040 and 1,040 tok/s | 1,307 and 1,303 | 44.9 and 44.8 tok/s | 52.5 and 52.4 |
| 16,146 | 770 and 770 | 1,201 and 1,196 | 41.8 and 41.8 | 45.4 and 45.4 |
| 32,645 | 565 and 565 | 1,016 and 1,011 | 44.4 and 44.5 | 46.2 and 45.1 |
| 301 new tokens in a kept chat of 4,364 | 347 and 348 | 379 and 379 | 48.0 and 47.9 | 51.2 and 51.2 |
| 901 new tokens in one of 5,520 | 566 and 564 | 609 and 604 | 46.7 and 46.6 | 47.2 and 47.1 |

The written columns also hold what the section above brought. They are not the same replies: the last bits of a long prompt changed (below), and
five of six replies took other words at some point, with other experts.

What changed:

- **Attention** used the kernel for written tokens, at 19 % of the card's FP32 rate. A run with a GTX card now has one for many rows
  ([36](TECHNIQUES.md#36-fp32-prompt-attention-in-tiles)), at about 60 %. By itself (959c3fd1e) it took 32,645 tokens from 564 to 873 tok/s, 16,146 from 768
  to 1,012 and 4,021 from 1,034 to 1,138.
- **The rest**, by itself (703389691): 8,000 tokens in 7.4 s, not 8.5, and 16,000 in 18.4, not 20.6, with the same logits. A trace of 8,000 tokens on 0.17.0 had
  shown the card at work for 94 % of the time, so the link was not the limit; of 9.2 s the Q8_0 matrices of the Mamba layers and the shared expert took
  3.1, the experts 2.0, attention 1.9. One card now reads 8,192 rows at a time, two still 4,096 ([6](TECHNIQUES.md#6-longer-chunks-where-the-link-is-the-limit)); products
  take 2,048 rows; Q8_0 products share a read of the weights between 64 rows ([13](TECHNIQUES.md#13-integer-products-for-prompts)); the sum of a row's experts keeps its places in
  registers ([35](TECHNIQUES.md#35-small-tables-on-the-card-not-in-host-memory)); the router's product shares its reads, and the squared ReLU is part of the rounding.

What it costs:

- A reply right after a long prompt is written 2.5 % slower than with chunks of 4,096 rows (703389691, 94 tokens after 16,000), probably because a chunk of 8,192
  borrows the places of 292 experts, not 172, and they come back while it is written.
- A checkpoint inside a prompt lies at the end of a chunk, so on one card they are 8,192 tokens apart. A prompt of 16,000 tokens read cold and then sent
  again with one token changed, da1864799 and 88c6f4d67, one run each: with token 15,900 changed 3,712 tokens again in 6.3 s against 7,808 in 7.2 s, with token 9,000 changed 7,808 tokens
  in 12.2 and 7.2 s. A prompt of 6,000 has none inside: with token 5,900 changed 1,904 tokens in 2.5 s against all 6,000 in 4.7 s. A chat that only
  grows reads its new tokens as before.
- A card a little too small for 8,192 lent rows takes a shorter chunk, down to 4,096, and keeps its experts: with 4,550 MiB free 7,680 rows and
  270 experts on the card (da1864799: 4,096 rows and 262; 99c352b57, which took a longer chunk in memory of its own first: 8,192 and 25).

The last bits of a prompt over 64 tokens changed, by the new attention alone. Written tokens and prompts of up to 64 tokens kept their bits, and a prompt read
in chunks of 1,501 rows has the bits of one read in chunks of 8,192 (745 rows of three prompts). Against the exact path, which reads every row in FP32 as if it were
written, whole rows of log probabilities, the same card:

| Text, rows compared | KL from the exact path, da1864799 | 88c6f4d67 | same first choice, da1864799 | 88c6f4d67 |
|---|---|---|---|---|
| chat of 4,096 tokens, 4,031 | 0.0069 +- 0.0004 | 0.0065 +- 0.0003 | 96.58 % | 96.95 % |
| code of 4,096, 4,031 | 0.0020 +- 0.0002 | 0.0021 +- 0.0003 | 98.71 % | 98.76 % |
| chat of 16,384, the last 1,024 | 0.0186 +- 0.0033 | 0.0225 +- 0.0051 | 95.02 % | 94.63 % |
| chat of 32,768, the last 1,024 | 0.0183 +- 0.0021 | 0.0171 +- 0.0020 | 94.43 % | 94.73 % |
| all 10,110 | 0.0073 | 0.0075 | 97.05 % | 97.21 % |

The loss on the texts' next tokens is that of the exact path within its error for both (-0.0001 and +0.0002 over all rows). Turning round the order of the new kernel's
sums moved the logits as much as the change of kernels did (mean KL 0.0004 to 0.018 on four texts), so that is how strongly this model answers any last bit.

RTX cards have not been timed with any of this. With RTX cards alone attention is as before.

## Experts by columns on cards without tensor cores

The routed experts (Q4_0) and the shared expert (Q8_0) end in a squared ReLU: 88.8 % and 86.1 % of their hidden values are zero when a token
is written. A run whose cards have no tensor cores stores their second matrix by columns and reads only the columns of the other values
([TECHNIQUES.md](TECHNIQUES.md#1-skip-the-zeros-after-a-squared-relu)). GTX 1080 8 GB (PCIe x8), Ryzen 5 3600XT, greedy, context 8,192, two
runs each in the order old, new, new, old, the same tokens in all:

| | 90e0f81ca | 961c559d9 |
|---|---|---|
| 2,048 tokens read cold | 2,944 ms | 2,957 ms |
| 128 tokens written after them | 44.0 tok/s | 52.7 tok/s |
| 2,048 tokens read after that answer | 2,544 ms | 2,643 ms |
| 600 tokens written after them | 58.1 tok/s | 70.8 tok/s |
| 8,000 tokens read cold | 11,671 ms | 11,460 ms |
| 128 tokens written after them | 37.7 tok/s | 44.8 tok/s |

A prompt right after an answer is read 4 % slower, since the places the answer turned to columns are turned back as the prompt meets them;
the answer's gain is many times that. Until the change below, RTX cards kept both matrices by rows: their long prompts paid more for the
turns than the zeros save.

Up to 0.16.0, a file whose expert layers mix Q4_0 with other types could write wrong text on GTX 10 and GTX 16 cards, and one
that mixes MXFP4 with others on every card: where the link takes more than 0.4 ms for an expert, one that came onto the card
while a reply was written was read in the wrong order. The file that setup offers has Q4_0 in every expert layer and was not
hit. Files whose dense matrices are not all Q8_0 are refused at the start, so they were not hit either.

## Written tokens on cards with tensor cores

The same columns on cards with tensor cores: the routed experts (Q4_0) and the shared expert (Q8_0) of a run whose cards have tensor cores now
lie by columns too, and the residual sum of a layer goes into the next layer's norm in one launch (`add_norm` in
`src/models/nemotronh/oldgpu/glue.cu`, the bits of the two launches, checked by `nemotronh_oldgpu_parity`). RTX 3070 alone (PCIe 4.0 x8),
Ryzen 5 3600XT, greedy, context 36,864, `--spec 0`, one start each in the order old, new, new, old, the same tokens in all:

| | c76186abc | now |
|---|---|---|
| 32 tokens written after 2,048, warm | 62.0 and 60.5 tok/s | 73.4 and 73.6 tok/s |
| 4,021 tokens read cold | 3,573 and 3,887 tok/s | 3,549 and 3,519 tok/s |
| 256 tokens written after them | 89.9 and 88.7 tok/s | 103.9 and 104.2 tok/s |
| 16,146 tokens read cold | 4,487 and 4,582 tok/s | 4,326 and 4,336 tok/s |
| 256 tokens written after them | 64.5 and 64.3 tok/s | 75.8 and 75.7 tok/s |

All token ids matched. Written tokens after a prompt are 16 to 18 % faster, and 32 after a warm-up 18 to 22 %; the 16,146-token read is
2 to 4 % slower, and 4,021 tokens lie within the old build's own spread. On a GTX 1080 the same texts, A B B A, read 16,146 tokens at 1,207
and 1,209 tok/s against 1,209 and 1,204, wrote 256 at 46.6 and 46.7 against 46.6 and 46.6, and every token id was equal. RTX 2070 SUPER
alone and two RTX cards were not timed with this.
