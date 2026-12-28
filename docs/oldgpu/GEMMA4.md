# Gemma 4 on GTX 10, RTX 20 and RTX 30 cards

An old-GPU build has a runtime of its own for Gemma 4, `src/models/gemma4/oldgpu`, with the shared kernels of `src/oldgpu`.
The upstream runtime needs FP8 and FP4 tensor cores.

**State: written and compiled, never run on a model.** The kernels pass their parity test on an RTX 3070 (sm_86) and an
RTX 2070 SUPER (sm_75); the code compiles for sm_61, sm_75 and sm_86. No Gemma 4 file has been converted or loaded, so there is no speed figure and no
accuracy figure on this page, and the first run may find faults a compiler cannot. What has to be run first is listed
[below](#owed-before-it-is-called-working).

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
- **Attention in FP32** on every card, with one order of sums, so that a card's result has the bits of the host
  reference's order and a row has the same bits alone and in a window.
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
- FP16 tensor-core attention for a prompt's chunks on RTX cards; INT8 options for K/V or scores; a journal to rewind a
  window layer's ring further than 64 positions (a longer rewind reads the prompt again from the last saved state).
- A dry run of the memory plan (`--plan`).

## Owed before it is called working

1. `gemma4_oldgpu_parity` on a GTX 10 card (sm_61); it has passed on sm_75 and sm_86.
2. A converted UD-IQ2_XXS 26B loads and answers; the token ids of the engine's prompts equal llama.cpp's tokenizer's.
3. Logits of short prompts equal bit for bit on the three card families, and with every expert forced to the CPU.
4. Greedy tokens against llama.cpp on the same GGUF: this decides whether the expert scale and the router's scale are
   applied where llama.cpp applies them (its graph was not read for this runtime; the folds follow the checkpoint).
5. KLD of the rounded prompt path against the exact one at 8,192 and 32,000 tokens.
6. Rewind and prefix reuse across the window layers' rings; split against one card; park and restore.
7. Then speed, with the standard shapes and their labels.

Sources: Basalt's Gemma 4 runtime (the layer's order, the pack's keys), llama.cpp (the GGUF's names and types, MIT),
Tegel's shared old-card parts ([techniques](TECHNIQUES.md)).
