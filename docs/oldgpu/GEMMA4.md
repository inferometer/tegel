# Gemma 4 on GTX 10, RTX 20 and RTX 30 cards

An old-GPU build has a runtime of its own for Gemma 4, `src/models/gemma4/oldgpu`, with the shared kernels of `src/oldgpu`.
The upstream runtime needs FP8 and FP4 tensor cores.

**State: written and compiled, never run on a model.** The glue kernels and the FP32 attention pass their parity test on
an RTX 3070 (sm_86) and an RTX 2070 SUPER (sm_75); the tensor-core attention for long prompts was written after that run
and has not run on any card. The code compiles for sm_61, sm_75 and sm_86. No Gemma 4 file has been converted or loaded,
so there is no speed figure and no accuracy figure on this page, and the first run may find faults a compiler cannot.
What has to be run first is listed [below](#owed-before-it-is-called-working).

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

- **Text only**, one conversation, K/V in FP16 (the precision the model was trained and released with; `--kv` takes
  `fp16` alone).
- **Layers.** A window layer keeps a ring of 1,088 positions (window 1,024 and 64 beyond it) of keys and values; a full
  layer keeps values only where the model's keys are its values (the 26B and the 31B), and the kernel derives each key
  from the value as it reads it. The 26B takes 10,240 bytes a position in its five full layers and 213 MiB for the rings of
  its 25 window layers (calculated): 0.31 GiB of full cells at 32,768 tokens, 1.25 GiB at 131,072. The full cells grow
  with the conversation in steps of 2,048 positions into VRAM that experts hold until then.
- **Attention in FP32** for every written row and for prompts of up to 64 tokens, on every card, with one order of sums,
  so that a card's result has the bits of the host reference's order and a row has the same bits alone and in a window.
  This kernel gives each row blocks of its own, so each row reads all its keys again: 205 MB of cells a row in the 26B's
  25 window layers, and 20 KB a position of depth in its five full layers (calculated from the cells' sizes).
- **A longer prompt's attention on FP16 tensor cores** where every card of the run has them (RTX 20 and later): a block
  takes 64 queries of a window layer's key head, or 32 of a full layer's, through their keys once, with the softmax kept
  running. Queries, the keys a full layer derives from its values and the softmax weights are rounded to FP16; the sums
  are FP32. Calculated, not measured: a window layer's row reads 0.64 MB of cells in place of 8.2 MB. On GTX cards a
  long prompt keeps the FP32 kernel. `BASALT_GEMMA4_ATTEND=fp32` in the environment keeps it on RTX cards too, for the
  comparison this kernel still owes; it is not a setting.
- **Experts.** The router's eight of 128 a token. Up to 64 rows are computed exactly in FP32, on the card for the experts
  it holds and on the CPU for the others; longer pieces of a prompt go through the shared tier's rounded products. No
  expert is ever left out. The router's result goes to the host first and the dense MLP of the same layer is computed while
  the host divides the experts.
- **Cards.** One card; a second as the experts' helper (`--gpu 0,1 --gpu-mode peer`); or the layers divided over two
  (`--gpu-mode split`); `--gpu-mode auto` chooses by what fits. A dense Gemma 4 has no experts for a helper: its second card
  takes layers.
- **Windows of drafted tokens** are taken (up to 16 rows, verified in one forward) from the chat's own text
  (`--suffix-draft`); the model's own drafter is not written, so `--spec` is 0 unless given.
- **Without `--max-context`** the context is 32,768 tokens; the reserve a card keeps free is 512 MiB (a figure borrowed
  from Inkling 2 Mini on these cards, not measured for Gemma 4).

## Not written

- The assistant drafter (Google's `mtp` GGUF): its layers read the last window and full layers' caches of the model.
- Images, video and audio.
- Rows that share their keys on GTX cards (the FP32 kernel reads them once a row); tensor-core attention for written
  rows; INT8 options for K/V or scores; a journal to rewind a window layer's ring further than 64 positions (a longer
  rewind reads the prompt again from the last saved state).
- The output matrix's second half on the first card of a split (the last card computes all of it).

The dry run of the memory plan (`--gpu-plan`) is written and has not run: per card the weights, the K/V at the start and
at the whole context, the experts it holds at both, and what is left to RAM.

## Owed before it is called working

1. `gemma4_oldgpu_parity` on an RTX card again: its `attend_chunk` cases (against the reference in double precision, a
   row alone against the same row in a chunk, the second card against the first) have never run, and the limit of the
   first, 2 % of the largest value, is a guess to be replaced by what the run prints. Then the whole test on a GTX 10
   card (sm_61); the older cases have passed on sm_75 and sm_86.
2. A converted UD-IQ2_XXS 26B loads and answers; the token ids of the engine's prompts equal llama.cpp's tokenizer's.
3. Logits of short prompts equal bit for bit on the three card families, and with every expert forced to the CPU.
4. Greedy tokens against llama.cpp on the same GGUF. Its graph (`src/models/gemma4.cpp`) has since been read: the
   router's input is rms(x) / sqrt(width) times `ffn_gate_inp.scale`, which the converter folds into the router's rows;
   `ffn_down_exps.scale` multiplies an expert's output, which this runtime multiplies into the expert's weight; the
   rotary pairs are (i, i + hd / 2); a full layer without `attn_v` takes the key projection as its value. One known
   difference: llama.cpp scales a token's row by sqrt(width) in FP32 (53.066 for the 26B), the pack by that value
   rounded to BF16 (53.0) as the checkpoint's own code does, so the comparison is "equal until a near-tie", not bits.
5. KLD of the rounded prompt path against the exact one at 8,192 and 32,000 tokens, with the tensor-core attention and
   with `BASALT_GEMMA4_ATTEND=fp32`: the difference is what the FP16 queries and weights cost.
6. Rewind and prefix reuse across the window layers' rings; split against one card; park and restore.
7. `--gpu-plan` against what a start then takes on each card.
8. Then speed, with the standard shapes and their labels.

Sources: Basalt's Gemma 4 runtime (the layer's order, the pack's keys), llama.cpp (the GGUF's names and types, its graph
for the two folds, MIT), FlashAttention's one pass with a running softmax as Basalt's prompt attention and Tegel's Muse
and Inkling kernels use it, Tegel's shared old-card parts ([techniques](TECHNIQUES.md)).
