# Qwen3.8-27B on GTX 10, RTX 20 and RTX 30 cards

An old-GPU build runs the dense Qwen models (`qwen35`: Qwen3.8-27B, Qwen3.5) on a runtime of its own,
`src/models/qwen35/oldgpu`, with the shared kernels of `src/oldgpu`. The upstream runtime needs FP8 and FP4 tensor cores.
The routed-expert variant `qwen35moe` runs on the same runtime: unsloth's UD-IQ2_M file of Qwen3.6-35B-A3B was converted, verified
and timed on an RTX 3060 12 GB, an RTX 2070, an RTX 3070 and a GTX 1080 and answers as llama.cpp does (compared on the RTX 3060); a split over two cards gave the
same bytes, while the helper card, two cards' speeds and the other file sizes are untested ([Qwen3.6-35B-A3B on old cards](QWEN36_35B.md)).

## Pack

A llama.cpp GGUF of the model converts without a change to its weights when they are in Q8_0, Q2_K to Q6_K, Q4_0 to Q5_1 or IQ1 to
IQ4. In the toolkit's folder, after the build of the [README](../../README.md) with `qwen35` in `BASALT_MODELS` (its example builds
two other models), or with every model:

```sh
uv tool run --from huggingface-hub hf download unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-UD-Q3_K_XL.gguf --local-dir models
.venv/bin/python tools/convert/convert.py --gguf models/Qwen3.8-27B-UD-Q3_K_XL.gguf \
    --out models/Qwen3.8-27B-UD-Q3_K_XL.basalt --preserve-dense-quants --compat-bf16
bin/tegel serve models/Qwen3.8-27B-UD-Q3_K_XL.basalt --gpu 0,1 --gpu-mode split
```

The GGUF has 13.1 GB and the pack 15.2 GB, so 28.3 GB of disk while both are there. The pack does not need the GGUF.

`--preserve-dense-quants` keeps every projection in the type the GGUF has. A GGUF with Q2_0 tensors does not convert yet. A pack that an
earlier converter made from a GGUF with IQ1_S or IQ1_M matrices, such as UD-IQ3_XXS and UD-Q2_K_XL, holds them as Q8_0: convert it again,
and it gets about 1 GB smaller. `--compat-bf16` rounds the token
embedding and the 48-row a and b projections to BF16. The MTP layer comes along when the GGUF has it, and it drafts. Which types run
fast: [tensor types](TENSOR_TYPES.md).

The NVFP4 pack of the [model's page](../models/qwen38-27b.md) (21 GB) loads as it is, without a conversion. It has been tried on
one RTX 2070 SUPER only, with 57 of its 64 MLPs in host memory, where it read and continued a text of 640 tokens. Its speed has not been
measured.

## Cards

- **Two cards:** `--gpu 0,1 --gpu-mode split`. The first card holds the first layers and the second the rest with the output head and
  the drafter. The cut leaves both cards about the same free memory. `--gpu-share` sets it by hand; leave it out unless you have measured
  a better one. While the second card reads one chunk of a prompt, the first already works on the next.
- **One card that is too small:** the MLPs that do not fit stay in RAM, page-locked as far as the driver allows. While tokens are generated the CPU
  computes some of them and the card the others, which are copied to it ahead of the layers, so that the CPU and the link work at once; for a
  prompt all are copied to the card chunk by chunk (2,048 tokens instead of 512). An MLP in BF16 cannot stay there.
- The log line `card N: layers A to B, M of their MLPs in host memory` says what was chosen. No flag is needed.

`--max-context` is 16,384 unless given. The KV cache is fp16 and takes 64 KiB a position over the 16 attention layers.

**For long sessions take a smaller quant.** The context that two 8 GB cards (RTX 3070 and RTX 2070 SUPER) hold before MLPs go to host memory and
writing gets slow, calculated from the free memory of one server start and the sizes of the packs:

| GGUF of unsloth/Qwen3.8-27B-GGUF | GGUF | Pack | Context |
| --- | --- | --- | --- |
| UD-Q3_K_XL | 13.1 GB | 15.2 GB | about 22K tokens |
| UD-IQ3_XXS | 10.9 GB | 13.1 GB | about 54K |
| UD-Q2_K_XL | 9.9 GB | 12.1 GB | about 69K |

UD-IQ3_XXS has been run at `--max-context 49152`, on two RTX 3070 (120 W each, PCIe 3.0 x16, commit 500f5f485, one run): no MLP in host memory, 452
and 684 MiB of the cards still free. The server read a prompt of 43,127 tokens at 824 tok/s and wrote 128 tokens at 28 tok/s, with drafting.
The next question of the same chat took 43,122 of its 43,215 tokens from the cache and wrote at 30 tok/s.

The smaller ones are for more context. They should hardly write faster (calculated), because RTX 20 cards read the IQ2 and IQ3 types at 60 to 80 %
of the speed of IQ4_XS ([tensor types](TENSOR_TYPES.md)).

## Output

The arithmetic goes by how many prompt tokens are read in one go, which is what a request adds after the cached beginning of its
conversation; the server also stops at its checkpoints, so the last few tokens of a long prompt are often read by themselves.

- Up to 64 tokens, and every generated token, are computed with FP32 products unless their inputs are rounded (`--row-inputs`,
  below, the default on RTX 30 cards that hold the whole model), and with FP32 products the bits are the same on every card,
  wherever the layers are cut, and with or without drafting. `--row-inputs int8` is the faster form for a model that lies wholly
  on RTX 20 or RTX 30 cards: the matrices of the types IQ1 to IQ4 and Q2_K to Q6_K, the head among them, meet activations of
  8 bits, a scale every 32 values, and add up in integers
  ([40](TECHNIQUES.md#40-written-rows-in-8-bits-read-where-the-weights-lie)). It **changes the output** and is not the default:
  it passed on chats (below) and failed on long texts. `--row-inputs int16` rounds to 16 bits instead, every matrix of the layers and the
  head: on an RTX A4000 it wrote 43.6 ms a token where FP32 rows take 54.3 and `int8` 40.6 (20.1, 31.6 and 18.0 with the drafter),
  wrote FP32's text in every timed line, and lost nothing that was found on 72 chats and on six long texts after 16,000 and 32,000
  tokens ([46](TECHNIQUES.md#46-written-tokens-with-inputs-in-16-bits)). That run used UD-IQ3_XXS alone, a file with 70 % of its
  matrices' bytes in the types IQ1 to IQ3. So it is the default (`auto`) only for files led by those types (UD-IQ1_S to UD-IQ3_S,
  UD-Q2_K_XL), where every card of the run is an RTX 30 and the whole model lies on the cards; UD-Q3_K_XL (40 %), UD-IQ4_XS and the
  Q4 to Q8 files keep FP32 until they have a run of their own, and take `int16` by the flag. It is not timed on
  RTX 20, where `auto` stays FP32, and `--row-inputs fp32` is the way back. With MLPs in host memory or a GeForce 10 or 16 card in the run every product is FP32
  whatever the flag says. Windows of 16 copied tokens need the rounded rows on RTX 30 cards; with FP32 rows a copy window has
  the drafter's 8.

  The depth test of `int8` (29 Dec; against a run that writes every row exactly from the 64th token on, `int8` minus FP32 rows,
  nine texts of 995 rows, RTX A4000; the texts are not this model's own writing): **failed at both depths, under both readings**.

  | tokens before | KLD | at most (95 %) | first choice, points | at least (95 %) | limits |
  | --- | --- | --- | --- | --- | --- |
  | 16,000 | +0.00078 | +0.00139 | -0.34 | -0.46 | +0.002 and -0.3 |
  | 32,000 | +0.00153 | +0.00340 | -0.23 | -0.37 | +0.002 and -0.3 |

  The first choice is outside the limit at both depths, in eight of nine texts below zero at 16,000. The worst are the manual
  text (prose_bash_manual, -0.80 points at both depths) and the C++ source (code_cpp_model, -0.60 and -0.30). The KLD at
  32,000 is outside by one row of one text (+11.4 nats, where the exact run is near a tie). The second reading, fixed before
  the data (a row's KLD capped at 1 nat, that text left out), fails too: KLD +0.00077 (+0.00133) and +0.00032 (+0.00038),
  first choice -0.34 (-0.49) and -0.24 (-0.39). Against the exact run the FP32 rows choose the same first token in 99.54 and
  99.68 % of the rows, `int8` in 99.21 and 99.44 %. `tegel tune` offers `int8` with that price and keeps it only after a yes.

  The figures below are those of `--row-inputs int8`.
  UD-IQ3_XXS wholly on one RTX A4000 (140 W), context 16,896, FP16 keys and values, greedy, prompt read cold and ended where a reply
  starts, 128 tokens written, old new new old (75e4bce9df64 of 87c428d19 against 2c77c83bf262 with the switch): after 2,048 tokens
  55.67 and 56.00 ms a token before, 43.79 and 43.83 with it (-22 %); after 8,192 tokens 56.80 and 56.99 before, 44.75 and 44.78 with
  it (-21 %). Reading unchanged (711 to 739 tok/s). The price, on 72 conversations of 1,000 to 32,765 tokens, 9,216 rows, KL
  divergence to the BF16 model against the FP32 rows: 0.05632 against 0.05624, one-sided bound of the difference +0.00018 (limit
  +0.002); first choice right 91.07 and 91.06 %, bound -0.09 points (limit -0.3); the 5 conversations of 16,000 tokens and more:
  +0.00049 and 0.00. The BF16 reference was made layer by layer with the release's own code (transformers 5.27.1, its sha256
  4afa81d7b148e83f); the conversations' replies are Muse Glimmer's words, not this model's, the same for both sides.
  That was with the types IQ1 to IQ3 only. With IQ4, the K types and the head in 8 bits too, the prompt's recurrence in chunks
  ([30](TECHNIQUES.md#30-recurrence-in-chunks-on-tensor-cores)) and Q3_K's re-laid tile (42), the same card, file and settings,
  before, llama.cpp b13708, after, after, llama.cpp, before (5524375f57b2, and 574bc54175fe, a build that also held the add and
  norm in one launch and a read-ahead for BF16 rows that is not in the tree): reading 2,048 tokens 711 and 733 tok/s before, 808
  and 806 after, llama.cpp 776 and 765; reading 8,192: 707 and 710, 779 and 778, llama.cpp 776 and 770. Writing after 2,048
  tokens: 42.38 and 43.87 ms a token before, 40.10 and 40.25 after, llama.cpp 39.63 and 40.37; after 8,192: 44.21 and 44.79, 41.16
  and 41.19, llama.cpp 40.93 and 41.33. The price of the three together against the rows before, same reference and
  conversations: KL divergence 0.05646 against 0.05624, bound of the difference +0.00037; first choice right 90.99 and 91.06 %,
  bound -0.18 points; the 5 conversations of 16,000 tokens and more: bound -0.00047 and -0.07 points. The gate ran on UD-IQ3_XXS:
  a type that only another file of this model holds passed the kernel test and no gate of its own.
- The NVFP4 pack is a quantization-aware file: QUASAR trained it with weights and the inputs of every projection in 4 bits (W4A4;
  its `config.json` names `input_activations` of 4 bits, groups of 16 values, a float8 scale each, like the weights). Basalt on the
  newer cards reads prompts that way and writes with 16-bit activations. These cards have no product for 4-bit activations: a prompt
  of more than 64 tokens meets the NVFP4 matrices with activations of 8 bits, a scale every 32 values (the integer products below),
  and up to 64 tokens and every written token meet them in FP32. Both are finer than what the file was trained with.
  `--row-inputs int8` sends the written tokens to the NVFP4 matrices in 8 bits as well (400 matrices, 49 stay FP32). It
  **changes the output** and is off by default. Measured on two RTX A4000 at 140 W, layers split, FP16 keys and values, prompts
  read cold, 128 tokens written, against the FP32 rows (b993340c9a02 and 5cd6b08a5833): 58.84 to 47.94 ms a token after 2,048
  tokens, 61.42 to 50.47 after 16,384 (-18 %); with the drafter after 2,048 tokens 33.66 to 27.54 (one prompt). Its price, on 72
  conversations whose replies are Muse's words, 9,216 rows, KL divergence to the BF16 model against the FP32 rows: 0.01342
  against 0.01330, bound of the difference +0.00019 (limit +0.002); first choice right 95.15 and 95.27 %, bound -0.26 points
  (limit -0.3). The 5 conversations of 16,000 tokens and more missed the limit: first choice 95.78 against 96.56 %, bound -1.14
  points (5 rows of 640, each near a tie). The same first token as the FP32 rows in 99.44 % of the rows. It has no depth test:
  the file needs two cards of 16 GB. `--row-inputs int16`, the default on RTX 30 cards, has no rows for NVFP4 matrices: no
  run measured them in 16 bits. With this file the written rows are therefore FP32 by default, and each card's start line says
  for how many of its matrices a form holds and which types its rows read (`row inputs int8 for N of M matrices, the rest FP32:
  its rows read IQ1 to IQ3, IQ4, Q2_K to Q6_K and NVFP4`). `int8` has no rows for Q8_0, `int16` has.
- More than 64 tokens round the activations to 8 bits for the integer products, and use FP16 tensor cores for attention and for BF16 and
  MXFP8 matrices. This holds for all of them, whatever the chunk size and wherever an MLP sits. When a GTX 10 or GTX 16 card takes part, no
  card uses the FP16 cores.

## Drafting

A pack with the DFlash 2 block drafter ([z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)) drafts with it: up
to 7 tokens at once, from the rows of five of the model's layers, and `--spec N` checks windows of up to 8 tokens. It runs on the card with
the output head, with the code Muse Glimmer's drafter uses; with two cards the first card's rows cross to it with each chunk.

A window of copies needs no drafter (the server's prompt lookup, `--suffix-draft`), and where every MLP is on cards with the few-row
kernel it may hold 16 rows, the rows that kernel takes in one pass; elsewhere it ends at the drafter's 8 as before. The rows are the
written rows' arithmetic at every width, so the reply is the plain one. Checking 9 rows costs 80 ms, 11 rows 82, 16 rows 86 after
2,048 tokens (63 for 8): from 9 rows on the kernel holds two rows a thread, so the price steps there and is nearly level to 16. The
wider buffers take 38 MiB of the card. A request earns the width: its first copy stays within the drafter's 8 rows, a copy that held
opens 16, and a wide one that broke off closes it again for two rounds (the server's draft policy), because a wide window that keeps
one token costs a third more than a narrow one and chats lost by it before.

UD-IQ3_XXS wholly on one RTX A4000 (140 W), FP16 keys and values, 2,048 tokens read cold, then the same 32 tokens of the reply given
and up to 256 written, `--spec 8`, twelve texts, copies of 8 (the tree before, 8e0cf7418e39) against earned copies of 16
(2b1b7e35ef56), each twice in the order 8, 16, 16, 8, then once the policy without the 16 rows and once without the lookup (job
dense-look3; the two runs of an arm within 0.5 % on every text). All written tokens over all the time: 62.4 tok/s with copies of 8
and 64.7 with 16 (+3.7 %); the policy alone 62.5; without the lookup 60.6. Over the nine texts that write all 256: 61.2 and 63.7,
without the lookup 59.2. By text, tok/s with 8, with 16, without the lookup:

| text | written | copies of 8 | copies of 16 | no lookup |
| --- | --- | --- | --- | --- |
| code_go_http | 256 | 96.8 | 119.6 | 91.6 |
| code_cuda | 256 | 92.7 | 109.4 | 86.4 |
| prose_bash_manual | 256 | 87.3 | 96.1 | 78.5 |
| prose_python_reference | 256 | 63.7 | 68.8 | 54.6 |
| chat_a | 256 | 80.3 | 80.3 | 80.6 |
| chat_b | 63 | 81.0 | 81.0 | 81.2 |
| chat_c | 95 | 89.5 | 89.5 | 96.1 |
| code_python | 50 | 63.7 | 63.7 | 63.8 |
| code_cpp_model | 256 | 47.8 | 47.7 | 48.3 |
| prose_docs | 256 | 66.2 | 65.9 | 66.8 |
| prose_novel_en | 256 | 40.4 | 40.3 | 40.4 |
| prose_legal | 256 | 39.1 | 39.1 | 39.1 |

The four texts that repeat long stretches gain 8 to 24 %; no text loses more than 0.5 %. All twelve replies are those of
`--suffix-draft 0`, token for token, in every arm. On the same nine full texts llama.cpp b13708 with its draft model wrote 64.3 tok/s
with `ngram-mod` and 60.7 with `ngram-simple` in an earlier job on this card (dense-look2; its replies differ from ours on some
texts, so only the texts with equal replies compare exactly). The lookup itself costs where it finds nothing to keep: chat_c writes
96.1 tok/s without it and 89.5 with it.

Where every MLP is on cards with the few-row kernel (RTX 30 and newer), the model hands the server's draft policy the price of a step
by the rows it checks, so the first request already offers the widest window that pays. The prices are measured on one RTX A4000 at 140 W
with the UD-IQ3_XXS file (step logs of jobs dense-d2 and dense-d3, `--draft-log`): checking 1 row 40 ms, 2 rows 47, 3 rows 56, 4 rows 58
to 59, 5 rows 61 to 64, 8 rows 64 after 2,048 tokens and 68 after 8,192; the drafter after a step 8 to 9.5 ms (handed over as 8 and 10.5). The server's own times
replace them as steps are timed, so another card or file corrects itself. Measured with them, same card, cold, 128 tokens written,
`--spec 8`: 56.8 and 56.6 tok/s after 2,048 tokens (31 steps, 97 drafts kept of 203) against 49.2 without the prices (40 steps) and 24.4
plain; 45.9 and 45.9 after 8,192 (38 steps, 91 of 200) against 46.2 and 24.0. llama.cpp b13708 with the same files and its best count
of drafts (5 a step): 55.3 after 2,048 (another reply) and 46.0 after 8,192 (the same reply as ours). The reply is the plain one's in
every case.

Without it the MTP layer drafts one token a step, and `--spec N` checks windows of up to 4 tokens. Such a draft reads only the first 65,536
rows of the output head, since token ids run roughly by frequency.

`--spec 0` turns drafting off. A wrong draft costs time and never changes the text.

## Speed

Qwen3.8-27B UD-Q3_K_XL (15.2 GB) on an RTX 3070 (220 W, layers 0 to 40) and an RTX 2070 SUPER (215 W, layers 41 to 63), no MLP in host memory,
commit 15ebd9db8, one run each. Generation with `--max-context 4096`, the prompt of 8,192 with 9216, both cut by hand with
`--gpu-share 41,23`:

| | tok/s |
| --- | --- |
| 128 tokens after a prompt of 640, without drafting | 21.9 |
| the same with drafting, 83 of 141 drafts accepted | 35.2 |
| reading a prompt of 8,192 tokens | 1,280 |

The two cards take turns on a generated token, and nearly all of it is reading the weights once.

A larger context leaves less of the cards for the layers, 64 KiB a position, so a cut set by hand for one context can be wrong for another:
with the same `41,23` and a context of 16,384, 6 MLPs of the RTX 3070 went to host memory while the RTX 2070 SUPER had 1.2 GiB free. The
default cut left none there on two RTX 3070 (120 W each, PCIe 3.0 x16, commit 4fa51568e) with that context: 128 tokens after a prompt of 640
at 20.9 tok/s without drafting and 34.4 with it, two runs each.

**One 11 GB card leaves 20 to 25 MLPs to the CPU.** On a GTX 1080 Ti (250 W, PCIe 3.0 x16, Core i5-8500 with 5.76 CPUs for the container) with a
context of 8,192, commit d7e754749, through the server, prompts of 1,983 tokens read cold and 128 tokens written, two runs each:

| | MLPs in host memory | reading, tok/s | writing, tok/s |
| --- | --- | --- | --- |
| with drafting, 64 of 79 and 62 of 73 drafts accepted | 25 of 64 | 289 and 309 | 5.1 and 5.4 |
| `--spec 0` | 20 of 64 | 314 and 313 | 4.6 and 4.5 |

**One 8 GB card is slow with this pack.** One RTX 3070 (120 W, PCIe 3.0 x16, Xeon E5-2673 v3), context 4,096, 128 tokens after a prompt of 640,
two runs each. The older commit leaves every MLP in host memory to the CPU, the newer one shares them between the CPU and the card:

| | MLPs in host memory | 4fa51568e, tok/s | fc8622e5b, tok/s |
| --- | --- | --- | --- |
| without drafting | 46 of 64 | 4.5 and 4.5 | 4.9 and 4.7 |
| with drafting, 83 of 141 drafts accepted | 51 of 64 | 4.3 and 4.3 | 7.2 and 7.6 |

Through the server with a context of 9,216 (54 MLPs in host memory, 4fa51568e) the same card read prompts of 2,048 tokens at 581 and 583 tok/s and
of 8,192 at 638 and 647. Two cards are the better choice.

Since dbd615ce0 a drafted window is shared from the times the CPU and the link took before, without trial walks. Another RTX 3070 (220 W, PCIe
4.0 x8, Ryzen 5 3600XT), context 4,096, 51 of 64 MLPs in host memory, 128 tokens after a prompt of 640, two runs each against 214b5977c, the same
text: with drafting 6.86 and 6.71 tok/s before, 7.82 and 7.98 after; with `--spec 0` 5.1 and 4.8 before, 4.9 and 5.0 after.

The small Qwen3.5 models fit a card of 6 GB. On a GTX 1660 SUPER (130 W, PCIe 3.0 x16), context 17,000, without drafting, no MLP in host memory,
commit ebe81a749, tok/s, mean of two cold runs, 128 tokens written:

| | Reading 2,047 | Writing after it | Reading 15,999 | Writing after it |
| --- | --- | --- | --- | --- |
| Qwen3.5-4B UD-Q4_K_XL | 769 | 75 | 604 | 68 |
| Qwen3.5-9B UD-IQ3_XXS | 503 | 35 | 428 | 34 |
| Qwen3.5-9B IQ4_XS | 526 | 39 | 445 | 37 |

With a context of 32,768 the two smaller packs still fit that card whole. All three start with 65,536, the 9B ones with 8 and 20 of their 32
MLPs in host memory (not timed). With 131,072 none starts, and the error says how much memory is missing.

### One card that holds it

Qwen3.8-27B UD-IQ3_XXS (10.9 GB, the pack 13.1 GB) with every layer on one card, measured on 29 December 2026 on rented cards, commit
103acc477, the legacy build (CUDA 12.9) on all three. `--max-context 16896 --kv fp16`, drafting by default, the prompt a page of this
repository's docs with a request for a long summary, read cold through the engine without the server, 128 tokens written, two starts
(both given where they differ by more than 1 %):

| Card | Prompt tokens | Reading, tok/s | Writing, tok/s |
| --- | --- | --- | --- |
| RTX 2080 Ti 22 GB (250 W, at its limit; 1,690 to 1,760 of 2,100 MHz), driver 570 | 2,048 | 852, 836 | 38.6, 37.8 |
| the same | 8,192 | 810, 801 | 34.9, 34.6 |
| the same | 16,384 | 766, 759 | 36.4 |
| Tesla V100 16 GB (300 W, 1,470 to 1,530 MHz) | 2,048 | 328, 324 | 38.1 |
| the same | 8,192 | 311, 308 | 36.2 |
| the same | 16,384 | 290, 288 | 38.7 |
| Tesla P100 16 GB (300 W, 1,480 MHz) | 2,048 | 84 | 22.8 |

The RTX card computes a prompt on its tensor cores with 8-bit activations. The Tesla V100 has no tensor cores for Tegel and computes
it as a GTX 10 does, in integers with FP32 attention. The Tesla P100 has 48 KiB of shared memory a block, too little for the integer
product of this file's Q2_K matrices, which it computes in FP32 (the start warns); its longer prompts were not run, below 100 tok/s.
The longer the prompt, the more of a token's time is attention: on the RTX 2080 Ti a token cost 1.17 ms at 2,048 and 1.31 ms at
16,384, so the part that grows with the length is about 12 % at 16,384 (computed from these three lengths, not timed apart).

The logits of the three cards: the V100 and the P100 agree after 64 prompt tokens and differ after 2,048 (the Q2_K matrices). On RTX
cards the rows also meet IQ1 to IQ3 weights with 8-bit activations while the model writes, so the RTX 2080 Ti's logits differ from
those of a card without tensor cores from the first token. That card ran the legacy build because its driver, 570, is older than the
CUDA 13 builds need: the build's 13 kernel test programs pass there, tensor-core chunks included, and with Qwen4-35B-A3B it gives the logits
measured on other RTX cards. With this file its logits were not compared with a CUDA 13 build.

## Several conversations

With `--max-running N` (N from 2 to 8; 1, or leaving it out, is the single conversation as before) the server admits N requests.
On one card, when several conversations write together, one written token of each active conversation (one row per slot) runs in
one fused forward pass: the dense projections (qkv/z/ab/out, attention q/k/v/o) and the MLP read the weights once and compute all
rows together in the exact few-row arithmetic of decoded rows; the GDN scan and attention store/queries/attend loop over the rows,
each with its own conversation's state and K/V at its own position. With the layers divided over two cards the written pass falls back to the timesliced
loop (one conversation's token after another). Prompts still read one at a time.

Each conversation has its own recurrent state (the gated delta-net state and history) and its own K/V. For the dense model every
conversation's K/V is its own whole-context allocation, so N conversations reserve N times the K/V cells and the start's memory
check counts them (a start that does not fit is refused with its numbers). When N > 1 the drafters and multi-token windows are
off (`--spec` has no effect on them): every conversation decodes single plain rows, and its tokens and logits are the same bits as
its plain single-conversation decode on packs without the combined projections of `as_one()` (checked on the Q8_0 test
packs). Slot 0's allocations and the single-conversation code path are unchanged. `--vision` is
refused with several conversations: a picture's cells belong to one conversation. On a card that keeps MLPs in host memory a fused
pass sends all its rows through the hosted MLP together, not one conversation's row at a time. The fused dense path shares its
Stage/Model code with the routed model and was built here, not run on this model (no 27B pack on the test box).

## Not there yet

`--kv fp16` only, no `--kv-resident`, no rope scaling, and at most two cards.

`--kv int8` is refused for this model on these cards. The attention it shares with Qwen3.6-35B-A3B has 8-bit cells (codes with a scale
for each 32 values, 272 bytes a cell instead of 512), and there they are measured
([QWEN36_35B.md](QWEN36_35B.md#flags)); with this model, and beside its block drafter, they have not run.

A long prompt read in one piece and the same prompt cut by the conversation cache (the default: the server reads up to a state it keeps, then
the rest) have different last digits, because a long piece's rounding depends on the rows it holds. That is the server's and this runtime's
shared code; it was measured with Qwen3.6-35B-A3B ([there](QWEN36_35B.md#on-the-real-model): mean KLD 0.00133 between the two, both level
against llama.cpp), not with this model.

## Pictures and video

**Pictures: tested; video: not tested.**

`--vision` with a pack that holds the model's projector (`mmproj-BF16.gguf` of the GGUF's repository,
0.93 GB; `tools/convert/convert.py --mmproj FILE --into PACK --undo-dir DIR`). The tower's weights wait in RAM. A request's pictures are
encoded on the first card, on every card family and without cuBLAS: in its free memory when 256 MiB more than the encoder needs are
free, else in the end of the KV cache, whose cells of the conversation wait in RAM meanwhile and come back before the model runs; a KV
cache smaller than the encoder's need leaves the CPU encoder. The tower's layers stream through the region, so the need follows the
picture (about 245 MiB for 250 to 300 cells, measured below). Picture cells take the three-axis rotary positions of the release, and a saved
conversation names its pictures, so states of a start with `--vision` and of one without do not mix. Video comes as groups of two frames
through the same encoder.

Measured on an RTX A4000 (UD-IQ3_XXS, context 32,768): three drawn pictures with known answers (counted shapes, a number and a word
to read, the tallest of four bars) answered right in three placements each, a picture of 250 to 300 cells encoded on the card in 93 to
95 ms with 240 to 249 MiB borrowed, and the text's logits the same bits with and without `--vision` at 4,000 and at 64 tokens. Before
the tower's layers streamed the same pictures took 166 to 186 ms and 1,105 MiB. Not run yet: video, a saved conversation with
pictures, the loan from the KV cache (the card had the memory free), a GTX 10 card.

What the model itself misreads: a drawing of four lines of capitals and digits 64 pixels high (TEGEL / 4172 / code word: / WALNUT) in
pictures of 400 to 640 cells was read with a digit lost and the word changed, on each of seven grids. llama.cpp (b13040, UD-Q3_K_XL,
the same projector, on the CPU) misread the pictures of 400, 512 and 640 cells in the same way. The same drawing with letters of 128
pixels in 800 cells, and one line with the same number in 250 cells, were read right (the second by llama.cpp too). Tegel's encoder rows for these pictures
differ from llama.cpp's by 0.004 in the median cell and 0.10 in the worst (relative), so this is the model's reading, not the engine's.
