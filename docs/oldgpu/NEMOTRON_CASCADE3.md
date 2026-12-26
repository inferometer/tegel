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
