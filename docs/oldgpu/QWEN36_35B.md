# Qwen3.6-35B-A3B on GTX 10, RTX 20 and RTX 30 cards

An old-GPU build has [Qwen3.6-35B-A3B](../models/qwen36-35b-a3b.md) (`qwen35moe`) in `src/models/qwen35/oldgpu`, beside the dense Qwen
files, with the routed experts in the shared expert tier of `src/oldgpu`. Upstream needs FP4 tensor cores and 24 GB.

**Status:** unsloth's UD-IQ2_M file was converted and verified, answers as llama.cpp does and has speed tables from an RTX 3060 12 GB
and a GTX 1080, and from an RTX 2070 and an RTX 3070 with part of the experts in RAM ([On the real file](#on-the-real-model),
[Speed](#speed)), with the [drafter](#drafting) on the RTX 3060. Two cards: a split over an RTX 3070 and an RTX 2070 SUPER read and wrote
the same bytes; the helper card, `--gpu-mode auto` and two cards' speeds are owed. The other file sizes are untested. Numbers on this page that are not from those tests or from the synthetic one are
calculated from tensor sizes, and say so.

## Pack

A llama.cpp GGUF converts without a change to a value when its projections are quantized, which all the small files are. Every projection, the
experts and the token embedding keep the type and the bytes the GGUF has; the router stays FP32. In the toolkit's folder, after a build with
`qwen35` and `qwen35moe` in `BASALT_MODELS`:

```sh
.venv/bin/python tools/convert/convert.py --gguf models/Qwen3.6-35B-A3B-UD-IQ2_M.gguf \
    --out models/Qwen3.6-35B-A3B-UD-IQ2_M.basalt --compat-bf16
.venv/bin/python tools/convert/convert.py --verify models/Qwen3.6-35B-A3B-UD-IQ2_M.basalt \
    --gguf models/Qwen3.6-35B-A3B-UD-IQ2_M.gguf
bin/tegel serve models/Qwen3.6-35B-A3B-UD-IQ2_M.basalt
```

- The files of this page are in [unsloth/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) at revision
  `a483e9e6cbd5`. `tegel setup` lists UD-IQ3_XXS ([its test](#ud-iq3_xxs)) and downloads, converts and verifies it; while its accuracy
  in long chats is not measured, it stands behind every other model that runs on the PC, and its line says so.
- The pack has the GGUF's size, so twice that on disk while both are there.
- `--compat-bf16` is needed only where a file stores the 32-row a and b projections of the GDN layers in F16 (Unsloth's UD files do for the
  27B); they are then rounded to BF16. Without the flag such a file is refused with the tensors' names. Nothing else is rounded.
- The experts go to the pack's `experts` section, a blob [gate | up | down] an expert, as for the other mixture-of-experts models. A file whose
  gate and up rows differ in type is refused: the tier holds one type for both. None of the ten files whose headers were read does.
- **Drafter.** A GGUF with the next-token layer as its last block (`nextn_predict_layers` 1) brings it along. For a file without it,
  `--mtp-source FILE` takes the layer from a GGUF that holds it alone. Its 256 experts become the layer behind the model's 40 in `experts`
  and are placed like any other layer's. A pack without them does not draft. Conversion with `--mtp-source` has read bartowski's published file
  ([Drafting](#drafting)).
- `--mmproj` and `--vision` are refused with a sentence: this runtime reads no pictures yet.
- A pack made from the BF16 checkpoint for Blackwell cards (NVFP4 experts) is not read by this runtime's CPU path and has its drafter's
  experts in a section of their own: convert a GGUF.

## Which file for which card

Calculated from the tensor tables of the files (read from their headers) and from the memory the cards usually have free; not measured. The
share is of the experts' bytes; the rest stays in RAM, page-locked, and the CPU computes it or it is sent to the card when used.

| GGUF | file | experts | on one 8 GB card, 32K context | 8 GB, 128K | 12 GB, 128K | two 8 GB cards, 128K |
| --- | --- | --- | --- | --- | --- | --- |
| UD-IQ1_M (unsloth) | 10.1 GB | 7.8 GiB | 59 % | 35 % | 87 % | all |
| UD-IQ2_XXS (unsloth) | 10.8 GB | 8.4 GiB | 54 % | 33 % | 81 % | all |
| UD-IQ2_M (unsloth) | 11.5 GB | 9.1 GiB | 50 % | 30 % | 75 % | all |
| UD-Q2_K_XL (unsloth) | 12.3 GB | 9.8 GiB | 47 % | 28 % | 69 % | 97 % |
| UD-IQ3_XXS (unsloth) | 13.2 GB | 10.4 GiB | 42 % | 24 % | 63 % | 89 % |
| UD-IQ4_XS (unsloth) | 17.7 GB | 14.1 GiB | 28 % | 15 % | 44 % | 63 % |

The shares count the K/V at its full size for the context. A conversation starts with less of it backed, so a short one has more experts on the
card than the table says.

Measured of this table: UD-IQ2_M on 12 GB and on 8 GB ([below](#on-the-real-model)), and UD-IQ3_XXS on an RTX A4000 with 16 GB, which held
all 10,240 experts (10.35 GiB) at a context of 8,192. Calculated for 16 GB at 128K: about 94 % of that file's experts.

## Cards

- **One card:** every layer on it, the experts that fit by the start order (`--expert-profile`, else expert by expert through the layers),
  the others in RAM. The log line `card N: layers A to B, experts: M of T in VRAM` says what was placed.
- **Two cards:** `--gpu 0,1` with `--gpu-mode split` (the layers divided, each card with the experts of its own layers), `--gpu-mode peer`
  (every layer on the first card, the second holds and computes experts) or `--gpu-mode auto`. `auto` takes the split when both cards then
  have a place for every expert of their layers beside the K/V of the whole context, else the helper card, and falls back to the split when
  the first card alone has room for fewer than 1,024 prompt tokens at a time. That rule is calculated from the places the expert tier would
  make in the memory each card has free (a place is a little larger than the expert in the file); the 1,024 is NemoChonk's measured figure,
  borrowed. Which is faster for this model has not been measured. If a card ends with fewer places than experts after `auto` chose the
  split, the log warns and names `--gpu-mode peer`.
- A long prompt is read 2,048 tokens at a time where the card has the room, else in halves of that down to 512. The buffers that only a
  chunk over 512 tokens needs (146 MiB at 2,048 tokens, calculated from the shape) lie in the places of the least used experts while such a
  chunk runs; written tokens and short prompts have those places for experts. The start line says how many places are lent.

`--max-context` is 16,384 unless given, up to the model's 262,144. The K/V is FP16, the model's authors name no other, and takes 20,480 bytes
a position over the 10 attention layers (2.4 GiB at 128K), 22,528 with the drafter. It is backed 2,048 positions at a time as the
conversation grows and takes the places of the least used experts when it does; a short conversation gives them back.

## Output

- Generated tokens, and a prompt piece of up to 64 tokens, are computed in FP32. An expert gives the same bits on the card, on a helper card
  and on the CPU, so the output does not depend on where the experts lie or on how much of the K/V is backed.
- A longer prompt piece rounds the activations for the integer products and uses FP16 tensor cores for attention where every card has them, as
  for the dense model. The router's product is rounded with the others, so two experts whose scores are very close can change places
  against the FP32 path. That follows the piece's length alone.
- The router takes the 8 largest of 256 scores, the lower index among equals, and weights them by their softmax divided by the sum of the
  chosen eight. The shared expert is added with the weight sigmoid(x · g). This is the model's definition as llama.cpp's `qwen35moe` graph
  and Basalt's `moe_apply` have it.
- No option skips an expert or a layer.

## Drafting

With the drafter in the pack, `--spec N` checks windows of up to 8 tokens; without `--spec` the window is 4, the dense model's measured
choice, until this model's own is measured. `--spec 0` turns drafting off. A draft never changes the text. The drafter's layer routes through
its own experts, which take places in the tier by their use like the others.

The drafter is not in unsloth's files. bartowski publishes the model's own MTP layer as a file of its own
(`mtp-Qwen_Qwen3.6-35B-A3B-Q4_0.gguf`, 1.19 GB, in `bartowski/Qwen_Qwen3.6-35B-A3B-GGUF`), and the converter adds it with
`--mtp-source`; the pack of UD-IQ2_M grows from 11.53 to 12.01 GB and verifies against both files.

Measured on the RTX 3060 12 GB (power limit 100 W), UD-IQ2_M with that layer, `--kv fp16 --max-context 16896`, the conversation cache off,
each prompt read cold and 128 tokens written, `903d91354`, 29 December; loads in the order no drafts, `--spec 8`, `--spec 8`, no drafts,
then `--spec 4`:

| prompt tokens | written, no drafts | `--spec 8` | `--spec 4` | drafts kept (`--spec 8`) | steps for 128 tokens |
|---|---|---|---|---|---|
| 2,048 | 82.9 tok/s | 121.2 | 123.6 | 79 of 101 and 80 of 102 | 52 and 51 |
| 8,192 | 82.0 | 127.5 | 128.2 | 84 of 99 and 85 of 101 | 45 and 44 |
| 16,384 | 78.6 | 105.4 | 107.1 | 73 of 98 | 56 |

- Writing is 46, 56 and 34 % faster with drafts. Reading a prompt is unchanged (within 1 %).
- The text is the same with and without drafts at every length, over all five loads, and the scored rows of three conversations kept
  their bytes with the drafter in the pack, at `--spec 0` and at `--spec 8`.
- The policy asked for about two drafts a step whatever `--spec` allowed, and 75 to 85 % of them were kept. Whether a third and fourth
  draft would pay has not been measured.
- With the drafter the card holds 10,156 of 10,496 experts (the drafter's 256 included) at this context; without it, all 10,240.
- One text a length: these figures say nothing about kinds of text; the next table does.
- What a step costs by its width (the checked token and its drafts; step logs of `--spec 8`, `4`, `3` and `2`, RTX 3060, `cdb348c25`,
  at 2,048 and 8,192; about 2 ms more at 16,384): one row 15 ms, two 16 to 17, three 19 to 21, four 23.5 to 25, five 31 to 33, for
  1, 1.5 to 1.9, 2.3 to 2.6, 3.3 to 3.8 and 4 to 5 tokens. A row more costs more the wider the window is, and a step of one row costs
  3 ms more than a token of a load without the drafter (12 ms): the drafter's layer over the kept token and the next proposals.
  Limits of 8, 4, 3 and 2 wrote 127.7 / 122.8 / 103.6, 129.9 / 127.9 / 107.4, 123.2 / 119.5 / 103.7 and 116.5 / 115.7 / 104.4 tok/s
  (one run each), so the window of 4 that a load without `--spec` takes is the best of them.
- A load without `--spec` and one with `--spec 4` are the same (RTX 3060, `e5597727d`, loads in the order 4, none, none, 4): 130.0 and
  129.7 against 130.2 and 129.2 tok/s after 2,048, 127.4 and 127.1 against 127.1 and 127.1 after 8,192, 107.7 and 107.2 against 107.3
  and 106.8 after 16,384; no window wider than 4 in either step log, 150 windows each. The first load of a pack after a cold start
  measured 6 % low once (121.3 after 2,048).
- Where a one-row step's time goes (two traced loads at 8,192, RTX 3060, `e5597727d`; a trace gives shares, not speeds): a token of the
  load without drafts keeps the card busy 11.0 of 12.3 ms with 794 launches; a one-row step that follows a step without proposals has
  839 launches, 12.1 of 13.6 ms: the 45 more are the drafter's layer over the kept token (31 launches, 0.7 to 0.8 ms) and 14 launches
  of the delta-net layers' states. The two proposals after it are 0.7 to 0.8 ms each. The experts' launches cost the same in both
  loads, and the experts the drafter keeps off the card are not it: 155 of 48,968 lookups missed against 44 of 40,960, and the time
  the card idles in a pass grows by 0.15 ms. Only three such steps were in the trace.

**Against llama.cpp with the same layer, over kinds of text.** llama.cpp b13759 drafts with bartowski's file (`--spec-type draft-mtp -md
FILE --spec-draft-ngl 99`). With the drafter it does not fit the 12 GB card at `-ngl 99`; its fastest placement that loads is `-ngl 99
--fit off --n-cpu-moe 2`, and at most 2 or at most 4 drafts a step are its best settings (the default and 8 are slower). Tegel pays for
the room too: 10,156 of 10,496 experts on the card. Twelve texts (chats, code, prose), 2,048 tokens read cold and 256 written; for each
text llama.cpp first wrote a reply without drafts, and all three loads then continue that reply's first 32 tokens. RTX 3060 12 GB at
100 W, UD-IQ2_M, FP16 K/V, `903d91354`, one run a text. Ten texts are in the table; in the other two Tegel's reply ended before 256.

| text | llama.cpp, no drafts | at most 2 drafts | at most 4 | Tegel `--spec 8` | Tegel against llama.cpp's better |
|---|---|---|---|---|---|
| chat_a | 82.9 tok/s | 129.0 | 144.4 | 173.2 | +20 % |
| code_python | 82.2 | 110.4 | 97.9 | 124.4 | +13 % |
| prose_novel_en | 80.2 | 89.7 | 66.0 | 107.3 | +20 % |
| prose_docs | 83.0 | 109.7 | 110.9 | 118.6 | +7 % |
| code_cpp_model | 82.3 | 102.6 | 77.4 | 117.1 | +14 % |
| prose_legal | 81.6 | 104.9 | 81.7 | 88.0 | -16 % |
| prose_bash_manual | 81.0 | 113.8 | 99.4 | 122.7 | +8 % |
| chat_c | 82.7 | 111.1 | 106.2 | 135.3 | +22 % |
| code_go_http | 81.7 | 98.0 | 99.9 | 121.4 | +22 % |
| prose_python_reference | 82.6 | 109.2 | 108.8 | 120.3 | +10 % |
| all ten, by the time for a token | 82.0 | 106.9 | 95.1 | 119.7 | +12 % over at most 2 |

- The replies differ: after the same 32 tokens only chat_a's is the same text in all three loads, so the others compare kinds of text,
  not one text. llama.cpp's two drafted loads differ from each other as well (its windows are computed as batches, and this quant's
  first choices are close); Tegel's text does not depend on its drafts.
- Tegel is behind on the legal text (86 of 185 drafts kept there): fewer than half of its drafts are kept, and at most 2 drafts a
  step waste less on such a text than windows of up to 8.
- The same twelve texts and starts again, Tegel alone, with the window a load takes without `--spec` (4) beside `--spec 8` (29 Dec,
  `e5597727d`, one run a text, the same replies under both limits): the ten full texts by the time for a token 122.8 tok/s with a
  limit of 4 and 122.6 with 8; all twelve (2,821 tokens) 124.5 and 123.8. By text 4 against 8: within 3 % on nine, chat_a 168.7
  against 178.4, prose_docs 124.0 against 130.1, chat_b (121 tokens) 149.8 against 135.9. The legal text writes 90.0 and 89.1, the
  novel 110.3 and 108.0; without drafts Tegel was not run on these texts (83.5 after 2,048 on the speed text above).
- Reading the 2,048 tokens: 2,531 tok/s against 1,515 (llama.cpp with two layers' experts on the CPU).

## On the real model

Unsloth's `Qwen3.6-35B-A3B-UD-IQ2_M.gguf` (11.52 GB, revision `a483e9e6cbd5`; experts IQ2_XXS with IQ3_XXS or IQ4_XS, the other matrices
Q5_K and Q6_K), converted to a pack of the same size whose every section verified. RTX 3060 12 GB, `--kv fp16 --spec 0`, commit `441ff1d87`,
29 December. At a context of 8,192 all 10,240 experts were on the card (9.10 GiB) with about 0.7 GiB left.

- Five plain questions, answered greedily and read: four answers are llama.cpp b13759's text token for token (96, 24, 96 and 13 tokens). The
  fifth, why the sky is blue, is the same for 19 tokens and goes on with another correct sentence.
- Per-token log probabilities on the same token ids, ten conversations of 255 to 6,111 tokens, the last 128 written tokens of each (1,280
  rows, the 256 likeliest tokens a row):

| compared | first choice equal | mean KLD | NLL difference |
|---|---|---|---|
| llama.cpp on the card with itself, batches of 8 against its default | 98.59 % | 0.00350 | -0.0012 |
| llama.cpp on the card and this runtime, all but 64 prompt tokens decoded (FP32) | 98.36 % | 0.00326 | -0.0010 |
| llama.cpp on the card and this runtime, the prompt read as a long prompt | 97.97 % | 0.00328 | -0.0017 |
| llama.cpp on the CPU and llama.cpp on the card | 97.03 % | 0.00668 | +0.0029 |
| llama.cpp on the CPU with itself, batches of 8 | 97.58 % | 0.00622 | +0.0017 |
| llama.cpp on the CPU and this runtime, decoded | 97.73 % | 0.00607 | +0.0020 |
| llama.cpp on the CPU and this runtime, long prompt | 97.42 % | 0.00620 | +0.0012 |
| this runtime, decoded against long prompt | 98.36 % | 0.00245 | -0.0007 |

  This runtime is as near to llama.cpp on the card as llama.cpp on the card is to itself at another batch size, and llama.cpp's CPU and
  card backends differ from each other by twice as much (0.00668) as this runtime differs from llama.cpp on the card. A file of this size
  is that sensitive to rounding.
- With room for 4,717 of the 10,240 experts on the card, the rest in RAM, all 1,280 rows had the same bytes as with every expert on the
  card, decoded and with the long prompt. Tokens decoded in windows of 1 and of 16 from the first token on had the bytes of the decoded
  rows (three conversations).
- With the conversation cache on (the default), a long prompt is read up to a state the server keeps and the rest in a second pass, and
  a long piece's rounding depends on the rows it holds. So a prompt read in one piece (`--prompt-cache 0`) and the same prompt cut by the
  cache differ in their last digits: mean KLD 0.00133 between them, first choice equal in 98.83 % of the rows, a fifth of what llama.cpp
  differs from itself. Against llama.cpp on the CPU the two are level: 97.42 % and 0.00620 in one piece, 97.58 % and 0.00627 cut by the cache. That
  the cache is the cause was tested on four conversations: with only the cache switched on they differ from `--prompt-cache 0` (0 of 4 the
  same bytes) and repeat exactly in a second load (4 of 4), and the server's log shows one kept state inside each prompt.
- Since the gated delta net reads long prompts in chunks (commit `903d91354`), a long prompt's rows have other last digits again (mean KLD
  0.00241 against before); against llama.cpp on the card they are level with before, 98.05 % and 0.00335 (before 97.97 % and 0.00328). Decoded rows kept their bytes (3 of 3).
  The rows since that commit are the reference; the first build's read rows are not comparable any more.
- Between RTX cards nothing changes a bit: an RTX 3070 with 8 GB (5,940 of the 10,240 experts on the card, PCIe 4.0 x8, `b3ce540ed`)
  read and wrote the first three conversations with the bytes of the RTX 3060 that holds every expert (3 of 3 each).
  The same card with an RTX 2070 SUPER in `--gpu-mode split` (20 layers each, every expert on its card, `b3ce540ed`): the same bytes,
  written and read (3 of 3 each).
  An RTX 2070 with 8 GB (sm_75, 5,524 of 10,240 on the card) did the same with `b3ce540ed`, with `--prefill-cpu-share` 0, 1 and
  not set (`9e56b6f0b`, all ten conversations read), with `--side-queues on` (`2e4268d8c`) and with `auto` taking the queue (`2f1be369a`).
- The kernel tests passed on that card: `oldgpu_kernels_test` 176 checks, `oldgpu_dense_parity` 532, `oldgpu_hybrid_parity` 60,
  `oldgpu_experts_test` 120, `qwen35_oldgpu_moe_test` 25, `oldgpu_routing_parity`.

llama.cpp ran on the CPU in the first run: its CUDA libraries were not on the library path, and it then falls back without a message (read
from its log afterwards: 65 tokens a second read, no line of a CUDA device). The five answers are from that run. Its rows were computed again
on the card (10,957 MiB of it in use), same GGUF and token ids; both references are in the table.

The speeds in that run's log come from prompts of a few dozen tokens and are not benchmarks.

### UD-IQ3_XXS

Unsloth's `Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf` (13.21 GB, the same revision; experts IQ2_S with IQ3_XXS in 37 layers and IQ4_XS in 3, every
other matrix Q6_K) on one RTX A4000 with 16 GB (Ampere, sm_86; power limit 140 W, Core i7-13700, a rented PC), `--kv fp16 --spec 0`,
commit `903d91354`, llama.cpp b13759 on the card, 29 December. All of it measured. The pack has 13,222,256,082 bytes and every section
verified. At a context of 8,192 all 10,240 experts were on the card (10.35 GiB).

- The five questions: three answers are llama.cpp's text token for token (85, 24 and 13 tokens). The sky answer is the same for 45 of 74
  tokens, and 17 times 23 for 16 of 96, then worked out by the same method in other words.
- Per-token log probabilities as above: the same ten conversations of 255 to 6,111 tokens, the last 128 written tokens of each, 1,280 rows.

| compared | first choice equal | mean KLD | NLL difference |
|---|---|---|---|
| llama.cpp on the card with itself, batches of 8 against its default | 98.52 % | 0.00275 | +0.0004 |
| llama.cpp on the card and this runtime, all but 64 prompt tokens decoded (FP32) | 98.91 % | 0.00272 | +0.0005 |
| llama.cpp on the card and this runtime, the prompt read as a long prompt | 99.06 % | 0.00249 | +0.0029 |
| this runtime, decoded against long prompt | 98.75 % | 0.00222 | +0.0024 |
| this runtime, long prompt in one piece against read in pieces of 512, 1,536 and 3,072 tokens | 99.30 % | 0.00102 | -0.0020 |

  So this file too is as near to llama.cpp as llama.cpp is to itself at another batch size. The long prompt's NLL is 0.0029 above
  llama.cpp's on these rows, the decoded rows' 0.0005; the KLD and the first choices do not show a loss, and 1,280 rows do not tell
  whether that is more than chance.
- With 6,500 MiB of the card left to the runtime (`--vram-reserve-mib`), about what an 8 GB card has, 3,756 of the 10,240 experts were on
  the card and the rest in RAM: all 1,280 rows had the same bytes as with every expert on the card, decoded and with the long prompt
  (10 of 10 conversations each). Tokens decoded in windows of 1 and of 16 had the bytes of the decoded rows (3 of 3 each).
- The kernel tests passed on the card: `oldgpu_kernels_test` 176 checks, `oldgpu_dense_parity` 532, `oldgpu_hybrid_parity` 64,
  `oldgpu_experts_test` 120, `qwen35_oldgpu_moe_test` 25, `oldgpu_routing_parity`.

Not measured with this file: any speed, prompts longer than 6,111 tokens, 8-bit K/V, the drafter, two cards, a GTX card and a real card
of 8 or 12 GB. The speed table against llama.cpp on that card and the
long prompts are a job that has not run yet.

## Speed

RTX 3060 12 GB (power limit 100 W, Ryzen 7 3700X), UD-IQ2_M, `--kv fp16 --spec 0 --max-context 16896`, the conversation cache off, each prompt
read cold and 128 tokens written, the same GGUF and token ids for both programs, 29 December. This runtime at `903d91354`, every expert on
the card (11,147 MiB): two loads in the order A B B A around llama.cpp's automatic placement. llama.cpp b13759 with every layer on the
card (`-c 16896 -ub 512 -ctk f16 -ctv f16 -fa on -ngl 99 --fit off`, 11,283 MiB): two loads of a later run on the same machine, 0.3 %
apart. The mean of each one's two loads:

| prompt tokens | read, this runtime | read, llama.cpp | written, this runtime | written, llama.cpp |
|---|---|---|---|---|
| 2,048 | 2,617 tok/s | 1,786 | 83.0 tok/s | 87.3 |
| 8,192 | 2,421 | 1,829 | 81.6 | 84.4 |
| 16,384 | 2,199 | 1,764 | 78.3 | 80.8 |

- Reading is 1.47, 1.32 and 1.25 times llama.cpp's. Writing is 5, 3 and 3 % slower: 12.0 ms a token against 11.4 at 2,048.
- The two programs were not timed in one interleaved run: llama.cpp's figures above come from a run of its own after the A B B A one.
- Left to place the model itself, llama.cpp kept some tensors of the last layers in host memory (10,941 MiB on the card) and was slower:
  1,707 / 1,742 / 1,679 read and 80.0 / 79.5 / 76.1 written, its two loads 6.7 % apart in writing at 2,048. That was the B of the
  A B B A run; the table has its faster placement.
- The load average was 7.7 when the first load of the A B B A run began and 2.9 by the last, so the machine had not been idle before it.

**The same card with room for fewer experts** (`--vram-reserve-mib`, one load each, 256 tokens written; a 12 GB card held back: its link and CPU are its own):

| experts on the card | read 16,384 | read 8,192 | written after 16,384 | after 8,192 | written tokens' experts found on the card |
|---|---|---|---|---|---|
| 10,240 of 10,240 | 2,099 tok/s | 2,410 | 78.4 tok/s | 80.8 | 99.9 % |
| 4,704 (6,500 MiB of the card in use) | 2,238 | 2,445 | 77.6 | 81.5 | 87.5 to 90.8 % |
| 2,615 (4,600 MiB in use) | 2,231 | 2,443 | 73.7 | 78.5 | 66.8 to 73.4 % |

- A second load with 4,704 experts gave the first one's figures within 0.2 %.

**The memory of a 6 GB card, not such a card:** the same RTX 3060 with `--vram-reserve-mib 6656`, which leaves it 6,144 MiB less the
512 the model keeps free: 3,750 of 10,240 experts on the card. Ryzen 7 3700X (8 cores), loads in the order all, six, six, all, then
the six-sized load with 4 and with 2 CPU workers (`--pool-workers`); 128 tokens written, cold, FP16 K/V, no drafter, `e5597727d`:

| | read 2,048 / 8,192 / 16,384 | written | written tokens' experts found on the card |
|---|---|---|---|
| every expert on the card | 2,614 / 2,422 / 2,207 tok/s | 83.5 / 82.8 / 78.2 tok/s | 99.9 % |
| 3,750 experts, 8 CPU workers | 2,686 / 2,498 / 2,246 | 81.7 / 80.5 / 77.9 | 75 to 80 % |
| 3,750 experts, 4 workers | 2,660 / 2,473 / 2,229 | 78.1 / 76.4 / 74.8 | 75 to 80 % |
| 3,750 experts, 2 workers | 2,649 / 2,463 / 2,219 | 72.2 / 69.7 / 69.6 | 75 to 80 % |

- With a quarter of a token's experts computed by the CPU, writing is 0 to 3 % slower with eight workers, 4 to 8 % with four and 11 to
  16 % with two. Reading is 2 to 3 % faster than with every expert on the card (see below for why).
- A real 6 GB card has its own link and usually an older CPU; none has run this model.
- With experts in RAM the link carried up to 6.2 GB/s (4,704) and 10.4 GB/s (2,615) to the card while reading, and 8 to 9 cores of the
  CPU were busy in both phases, against 1 to 4 with every expert on the card.
- The load with every expert read slower than those with fewer. It is not the order of the loads: in three reads of 16,384 each, every
  expert on the card gave 2,185 to 2,198 tok/s, 9,748 of them 2,194 to 2,201, 8,868 of them 2,205 to 2,213 and 4,704 of them 2,226 to
  2,238. Room for the K/V does not explain it either (9,748 leave more room than the K/V takes). Two traces of a read of 8,192 show
  what does: with experts in RAM the CPU computes a share of the chunk's rounded products beside the card, and the card's own products
  take 1,868 ms in place of 2,043 (traced, so only the ratio counts). With every expert on the card the CPU has no share, because that
  share is taken from the experts on their way to the card. Giving the CPU a share of the residents' pairs too would bring at most this
  2 % and may cost on a slower CPU; it is not built.

**A real 8 GB card: GTX 1080** (Pascal, no tensor cores; PCIe 3.0 x8, 180 W, Ryzen 5 2600, DDR4; `9f3ba7cc2`, UD-IQ2_M, FP16 K/V, no
drafter, cold, two loads; 6,273 of 10,240 experts on the card, 9.10 GiB in RAM, 6 CPU workers):

| Prompt | Read, tok/s | Written, 128 tokens, tok/s |
|---|---|---|
| 2,048 | 1,180 / 1,169 | 51.9 / 51.8 |
| 8,192 | 985 / 976 | 51.3 / 51.1 |
| 16,384 | 788 / 781 | 49.3 / 48.9 |

- 93 to 95 % of a written token's experts were on the card. llama.cpp has not run this file on that PC.
- Its written rows of three conversations are the RTX 3060's, byte for byte. Its read rows repeat exactly from load to load but are
  not an RTX card's: a GTX card has no FP16 tensor cores, so it takes a prompt's recurrence row by row in FP32 where an RTX card
  solves 16 rows at once with FP16 products ([technique 30](TECHNIQUES.md)), and it computes a long piece's attention in FP32 too.
  The two were not separated. Against the RTX 3060's rows of the same code (`32933aaad`, 384 rows): first choice equal in 98.44 %,
  mean KLD 0.00199, the same NLL (0.2026).
- CPU workers there (`--pool-workers`, 39 % of the experts in RAM, six cores; loads in the order all, 2, 4, 4, 2, all; `e5597727d`):
  four workers read and write within 1 % of all six (written 51.5 / 50.8 / 48.7 tok/s against 51.8 / 51.1 / 49.0) with 2.7 threads
  busy over a load in place of 3.7; two workers write 2 to 4 % slower (50.0 / 48.9 / 47.7) and read 1 to 3 % slower, with 2.0 busy.
- No 6 GB card has run this model.

**An RTX card of 8 GB: RTX 2070** (Turing, sm_75; PCIe 3.0 x16, 175 W, Ryzen 7 5800X, 31 GB of RAM; UD-IQ2_M, FP16 K/V, cold;
about 5,500 of 10,240 experts on the card, 9.10 GiB in RAM, 8 CPU workers). The PC ran other work beside (load average 5 to 8),
and whole loads differ by up to 6 % there, so pairs in the order off, auto, auto, off carry the comparison (`2f1be369a`):

| Prompt | Read, tok/s | Written, one queue (`--side-queues off`) | Written, `auto` | With drafts (`--spec 4`), one queue | With drafts, `auto` |
|---|---|---|---|---|---|
| 2,048 | 2,541 / 2,684 / 2,551 / 2,536 | 83.4 / 83.9 tok/s | 92.7 / 87.8 | 107.7 / 131.7 | 135.6 / 137.6 |
| 8,192 | 2,303 / 2,453 / 2,322 / 2,309 | 82.4 / 82.7 | 90.9 / 85.7 | 112.5 / 126.7 | 129.5 / 130.8 |
| 16,384 | 2,038 / 2,159 / 2,041 / 2,035 | 74.1 / 80.7 | 89.4 / 84.8 | 101.9 / 111.3 | 110.0 / 114.6 |

- The first `auto` load read 6 % faster too, so it ran while the PC was quieter; the second pair (87.8 / 85.7 / 84.8 against
  83.9 / 82.7 / 80.7) is the fair one: 4 to 5 % for single rows. With drafts the first one-queue load is odd: it wrote the same
  text with fewer and shorter windows accepted (81 of 100, 62 of 69, 58 of 71 drafts against 85 of 106, 84 of 108, 73 of 97 in
  the other loads) and was 10 to 18 % slower; the cause is not found. Against the second, `auto` wrote 1 to 4 % faster.
- The handed-in program (`5d34fac00`, one load each): read 2,528 / 2,323 / 2,036 tok/s and wrote 87.6 / 86.5 / 84.6; with
  `--spec 4` read 2,661 / 2,413 / 2,138 and wrote 143.8 / 137.2 / 120.1. Every load of this block wrote the same three texts.
- The written and the read rows of three conversations are the RTX 3060's, byte for byte ([Checked](#checked)).
- llama.cpp has not run this file on that PC.

**RTX 3070** with 8 GB (Ampere; PCIe 4.0 x8, 220 W, Ryzen 5 3600XT; `b3ce540ed`, before the side queue's rule, one load, no
drafter; 5,933 of 10,240 experts on the card): read 4,170 / 3,884 / 3,479 tok/s at 2,048 / 8,192 / 16,384 and wrote 95.3 / 96.2 /
94.4; with `--spec 4`, one load, 180.0 / 180.0 / 151.1 (84 of 104, 85 of 105 and 75 of 109 drafts accepted). Its rows are the
RTX 3060's too.

## Several conversations

With `--max-running N` (N from 2 to 8; 1, or leaving it out, is the single conversation as before) the server admits N requests.
On one card, when several conversations write together, one written token of each active conversation (one row per slot) runs in
one fused forward pass: the dense projections (qkv/z/ab/out, attention q/k/v/o), the shared expert, the router and the routed
experts read the weights once and compute all rows together in the exact few-row arithmetic of decoded rows. The GDN scan
(inputs, history, recurrence, close) and attention store/queries/attend still loop over the rows, each using its own
conversation's recurrent state and K/V cells at its own position; no batched mixer kernel is claimed. With the layers divided over two cards
the written pass falls back to the earlier timesliced loop (one conversation's token after another); a helper card that only computes
experts is one stage and runs the fused pass. Prompts still read one at a time.

Each conversation has its own recurrent state (the gated delta-net state and history) and its own `PooledKv` K/V. The first
2,048 positions (or the whole context, if shorter) of every conversation's K/V are backed at start, and further growth runs
through the experts' tier with the `more_kv`/`hold_kv` rule (as NemoChonk and Inkling 2 Mini do): an active conversation grows
into the room it needs, an idle or trimmed one gives room back, and all conversations' growth together shares the room of one
conversation's growth (from 2,048 to the whole context) in the experts' places, so with every conversation's first step the
total is one whole context plus the other conversations' first steps. The start's fit check counts every conversation's first
K/V step, that one growth and its state. When N > 1 the drafters and multi-token windows are off (`--spec` has no effect on them): every
conversation decodes single plain rows, and its tokens and logits are the same bits as its plain single-conversation decode on packs without the combined projections of `as_one()` (checked on the Q8_0 test packs; NVFP4 was not timed with several conversations).
Slot 0's allocations and the single-conversation code path are unchanged.

Checked on an RTX 2070 (8 GB) with UD-IQ2_M, context 8,192, `--kv fp16`, eight conversations of 44 to 1,152 prompt tokens and 8
written tokens each, `--spec 0`: all 8 turns' texts and all 64 decoded rows' logit hashes were the same alone and concurrently
(the start placed about 3,900 experts on the card against about 5,500 for one). The same gate was repeated with the fused pass
enabled (`fused written pass: 8 conversation rows in one forward`): all 8 texts and all 64 decoded rows' hashes were again
identical, including a two-conversation case with a 2,512-token prompt crossing the first K/V step. With the default drafter the
same 8 texts were equal and the 64 plain rows' hashes equal. Speed with several conversations has not been measured.

## Checked

`qwen35_oldgpu_moe_test` runs the runtime on three synthetic packs (`tools/convert/make_tiny_qwen35moe_packs.py`: a GDN layer and an attention
layer of width 256, 8 or 64 experts, 2 used a row, random Q8_0 weights). On an RTX 3070 (sm_86):

- A pack whose 8 experts are all one MLP, with a shared expert that adds next to nothing, gives the logits of the dense model with that
  MLP, which the dense runtime computes: 40 prompt rows and 8 written tokens within 1e-5 of the logits' size, and written tokens up to
  position 2,140, past the first step of the growing K/V, within 2.4e-6.
- With 64 different experts: a prompt of 40 tokens has the same bits read at once, read in parts of 7 and 33, and written token by token.
  A prompt of 2,100 tokens with 4 tokens written behind it has the same bits in two reads.
- With the card kept as full as the runtime allows, 79 % of the experts had no place on it after a prompt of 6,200 tokens. That prompt,
  the tokens written behind it and a short prompt afterwards had the same bits as with every expert on the card.
- Windows of the drafter's own drafts, of right tokens and of wrong ones write the 41 tokens that plain decoding writes. The 30 draft
  rows that were kept were the right tokens the test fed: a drafter of random weights guessed none, so this shows that drafting runs
  and does no harm, not that it predicts.

The same checks passed on an RTX 2070 SUPER (sm_75), with 77 % of the experts off the card in the third.

After the long chunks' buffers moved out of the stage's own memory, the test passed again on the RTX 3070 (25 checks), with two additions:
what `--gpu-mode auto` asks of a card, to the byte, and a card that holds 23 % of the experts while it reads 1,024 tokens at a time, which
gave the bits of the card that holds all. In every load of that run the long chunks' buffers had memory of their own: the tiny pack's
experts are too few to borrow places from, and the test's output says so. Experts' places borrowed for a chunk have therefore not run in
this runtime (the shared tier's code for it is tested with Nemotron Cascade 3 and NemoChonk).

`oldgpu_routing_parity` checks the gated sum against a double-precision definition and the card against the host, bit for bit, and
`oldgpu_hybrid_parity` that K/V heads reserved apart give the bits of heads end to end; both passed on an RTX 3070 and an RTX 2070 SUPER.
The converter's test (`tools/convert/test_convert_qwen35moe.py`) compares every byte of a pack with its synthetic GGUF.

Not checked: the real model beyond [the runs above](#on-the-real-model); two cards with a helper card (`--gpu-mode peer`) or as `auto` lays them out;
expert types other than those of the two files above in this model's layers (the tier's own tests cover the types); conversations longer than 6,200 tokens; the server.

**Still owed:** the rows of two cards with a helper card and as `auto` lays them out; two cards' speeds; an RTX 3070's speeds
with the side queue; a trial of the two ways on an RTX 30 card, and one with drafts that decides; the same text with `--spec 0` and `--spec 8`.

## Flags

All exist for other models: `--max-context`, `--spec` (0 to 8), `--expert-profile`, `--prefill-cpu-share`, `--vram-reserve-mib` (512 MiB
unless given, the other expert runtimes' figure; 700 on Windows and WSL2, whose drivers page device memory), `--gpu`, `--gpu-mode`, `--gpu-share` (a split's cut). `--kv` takes `fp16`, the default and the model's own precision, or `int8`: the attention's cells as codes of 8
bits with a scale for each 32 values, 272 bytes a cell instead of 512 (1.33 GiB in place of 2.50 at 131,072 tokens). `int8` rounds what
the model computed. Measured on the RTX 3060 with UD-IQ2_M (`cc16aab6b`, 1,280 scored rows, two loads each in the order FP16, int8, int8,
FP16): against FP16 the first choice is the same in 98.98 % of the written rows (KLD 0.00114) and 99.06 % of the read ones (0.00229),
which is what two FP16 programs differ by (0.00241); against llama.cpp on the CPU it stands where FP16 stands (97.42 % and 97.73 %
against 97.73 % and 97.34 %). Reading is slower, 2,572 / 2,349 / 2,100 tok/s against 2,605 / 2,415 / 2,196 at 2,048 / 8,192 / 16,384,
and writing 82.1 / 81.0 / 76.6 against 82.6 / 81.4 / 78.4. That card holds every expert with either, so there it only costs; what it
gains where the K/V takes experts' places has not been measured, and it stays off unless asked for.

`--prefill-cpu-share` 0 to 1 sets the CPU's share of a prompt's experts that are in RAM; not set, each layer goes by the measured
times of the CPU, the card and its link. The rows do not change with it (RTX 2070, `9e56b6f0b`: 0, 1 and not set gave the same
bytes in ten conversations read and three written). What it moves, measured on that card while reading (`2e4268d8c`): with 0 one
core is busy and 3.3 to 5.1 GB/s go to the card; with 1, 8.0 to 8.7 cores and 0.8 to 1.5 GB/s; not set, 7.7 to 8.6 cores and 1.3
to 2.0 GB/s. The reading speeds lay within that PC's spread from load to load (1,888 to 2,000 tok/s at 16,384), so none is
called faster. The dense Qwen3.8-27B has no experts and refuses the flag.

`--side-queues auto` (the default), `on` or `off`: the shared expert of a layer runs in a queue of its own beside the routed experts
when a token is written, and the text does not change by it (the scored rows are the same bytes with `auto`, `on` and before). `auto`
times only where every expert is on a card: there it writes 24 different tokens in both ways at the start, and as many windows of 4
where a drafter is there (half of them where the answer is plain), and takes the queue where it saves 1 % or more step by step; a
start line gives the times (`--side-queues auto: a single row: one queue; ms a step, ...`). With experts in RAM it does not time at the start,
because the start's tokens use far more experts off the card than a text does ([GEMMA4.md](GEMMA4.md)): there the two ways take
turns on the first written tokens of the replies (128 or 256 steps a way, single rows and full windows apart; half of them run the
slower way, once a start: at most 256 single rows and 256 full windows), and a line then names the way kept. A window narrower
than the full one is not timed, counts towards no end and runs the way kept so far, so with a drafter the windows' trial can stay open for long. Only a step in which the K/V grows is left out; a step that brings an expert onto the card counts, because three written steps in four do (535 of 700 on an RTX 2070). Unless the steps show the other way by a margin, that is the way
texts measured for the placement: the side queue on one RTX 20 card, one queue everywhere else. Until the line a run's speed is
a mix of both, so a timed comparison sets `on` or `off`. On the RTX 3060, which holds every
expert, `auto` took the queue in every start and wrote 3 to 5 % faster without drafts (83.5 / 82.5 / 78.8 to 87.8 / 86.7 / 82.8 tok/s
after 2,048 / 8,192 / 16,384 in its second load) and 1 to 4 % faster with windows of up to 4 (the timing of `ebe2b05dd`). With experts
in RAM: an RTX 2070 (8 GB, 175 W, 47 % of the experts in RAM, `2e4268d8c`, 600 tokens written behind 2,048, loads off, on, on, off
after two that do not count, the same tokens in all) wrote a token in 10.97 and 10.97 ms with `off` and 10.35 and 10.36 with `on`
(5.6 %), and with windows of up to 4 in 7.19 and 7.61 against 7.01 and 7.30 (3.3 %), so on one RTX 20 card the queue is the way kept; on the GTX 1080
`on` and `off` are within 1 %, so there it is one queue
([technique 44](TECHNIQUES.md#44-experts-of-a-few-tokens-in-several-queues)), and so it is on RTX 30 and GTX 16 cards and on two
cards with experts in RAM, which have not been measured. The trial on that RTX 2070 (`e9b7f0dd4`): five starts
without drafts each decided at the first check, after 128 steps a way, for the shared expert beside, with gains of +4.2 % +- 0.9,
+4.8 +- 0.8, +5.1 +- 0.8, +4.9 +- 0.8 and +6.0 +- 0.8 (standard errors). A drafted start of 706 written tokens held too few single
rows and full windows to decide; no trial has ended by its bound on a card, and no other card has run one. The rows written for the timing leave nothing in the experts' counts.
