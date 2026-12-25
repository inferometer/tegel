# Tensor types on old GPUs

Which quantization types run fast on GTX 10, RTX 20 and RTX 30 cards, per model. This is read from the code, not from a
benchmark of every type. Where a type is called slow, no speed is given because none was measured.

A pack usually mixes types. One slow type in a few small matrices costs little; in the routed experts it costs a lot,
because most of a token's work is there.

## By model

| Model | Routed experts | Dense matrices | State |
|---|---|---|---|
| Qwen4-35B-A3B, Qwen3.8-Flash-Next (`qwen4exp`) | the types of the next table | the same types, and F32, F16, BF16 | tuned |
| NemoChonk / Mistral 5 Nano (`mistral5`) | MXFP4, or the types of the next table | Q8_0, MXFP8 and BF16, or the types of the next table | tuned for MXFP4 with Q8_0; not run on GTX 10 |
| Nemotron Cascade 3 (`nemotronh`) | run with Q4_0 | run with Q8_0 | runs, not tuned |
| Qwen3.8-27B (`qwen35`) | none (dense) | Q2_K to Q6_K, Q4_0 to Q5_1, Q8_0, Q2_0, IQ2, IQ3, IQ4 | decoded value by value: expect it to be slow |
| Every other model | | | not brought up on old GPUs yet |

NemoChonk GGUFs with other expert types (the IQ2 and IQ3 builds) keep them when converted without `--compat-bf16`; that
flag rounds the experts again to MXFP4, for the runtime of newer cards, which reads nothing else.

MXFP4 is the fastest expert type for NemoChonk when the experts do not all fit on the cards. About 84 % of an expert's
hidden values are zero after its squared ReLU, so RAM holds the second matrix by columns and the CPU reads only the
columns of the others. The IQ types store four or eight neighbours of a row as one code and cannot be laid out that way.
They need less memory instead.

## Qwen4 and Qwen3.8-Flash-Next

| Type | Prompt chunks over 64 rows, card | Generation, card | Experts on the CPU (AVX2) |
|---|---|---|---|
| IQ4_XS, IQ4_NL, Q4_K | fast | fast | fast |
| IQ3_S, IQ3_XXS | fast | fast | fast |
| IQ2_S, IQ2_XS, IQ2_XXS, Q2_0 | fast | fast | fast |
| Q8_0 | fast | fast | fast |
| Q5_K, Q6_K | fast | fast | fast |
| Q2_K, Q3_K, Q4_0, Q4_1, Q5_0, Q5_1 | not supported | not supported | fast |
| NVFP4, MXFP4, MXFP8, IQ1_S, IQ1_M | not supported | not supported | fast |

- "Fast" means a kernel written for the type: integer tensor cores on RTX 20 and RTX 30, byte dot products on GTX 10,
  AVX2 on the CPU. All of them read the packed weights in place.
- A prompt product takes the fast path when its rows are a multiple of 256 values wide. Others take the per-row kernels.

## Models on the shared expert tier

NemoChonk's experts run on `src/oldgpu/experts.*`, which other models can join. It reads:

- the types listed in `src/oldgpu/row_formats.cuh` (Q8_0, Q4_K, Q5_K, Q6_K, IQ2, IQ3, IQ4, Q2_0), each side of an expert in
  a type of its own, and MXFP4 where the activation is capped;
- prompts over 64 tokens on the integer products, generation in FP32 with the CPU's bits.

A layer whose down experts are Q4_K or Q5_K stays on the slower FP32 rows in long chunks too, unless caps keep its hidden
values small. These types need the sum of every 32 inputs, and the integer kernels hold that sum in FP16, which ends at 65504.
Qwen4's prompts use the same kernels without that rule: its Q4_K experts have no caps, and its sums stay far below the limit.
Recorded in the kernels over 7,255 tokens of C++, Python, Japanese, English prose, a tool's JSON, a diff in a chat and odd
repeats (UD-IQ4_XS, RTX 3070): at most 174 in the down experts (layer 39) and 51 in the Q5_K matrices. A larger sum would be held
at 65504, an approximate product without a warning.

Experts off the cards lie in page-locked RAM, each in a place of its own size. RAM that is left keeps copies of experts on the
cards: at most half of it, and none that leaves less than 11 GiB available. What RAM cannot hold is read from the file.
In a pack with experts of several sizes each size keeps the number of card places it starts with: a hot expert replaces one of
its own size only.

## What was run

| Pack | Experts | Other quantized matrices |
|---|---|---|
| Qwen4-35B-A3B UD-IQ4_XS | IQ4_XS, Q4_K, a few Q5_K | Q8_0, Q6_K, Q5_K, BF16 |
| Qwen3.8-Flash-Next GSQ-RCO-IQ3_XXS | Q2_0, IQ2_XXS to IQ3_S, IQ4_NL | IQ3_S, IQ4_XS, IQ4_NL, Q4_K to Q6_K, Q2_0, BF16 |
| NemoChonk UD-Q4_K_XL | MXFP4 | Q8_0 |
| Nemotron Cascade 3 | Q4_0 | Q8_0 |

## Same output on every card?

For Qwen4 and Flash-Next, up to 64 prompt tokens read at once and every generated token give the same bits on all cards.
Longer prompts are read with rounded activations: RTX 20 and RTX 30 agree, a GTX 10 differs slightly from them, because
its prompt attention has no tensor cores to use. In a split of a GTX 10 and an RTX both cards leave them out, so the
output does not depend on which card has which layer.

## NVFP4 and FP8

These need the FP4 and FP8 tensor cores of newer cards. Old cards have none, so the types bring no speed here: the
shared codec decodes NVFP4 on RTX 20 and RTX 30 and repacks it to Q8_0 on GTX 10, and the Qwen4 backend refuses it.
MXFP4 is the exception in NemoChonk, where it has kernels of its own on the integer cores and on the CPU.

## Choosing a pack

- Qwen4 and Flash-Next: experts in IQ2, IQ3, IQ4, Q4_K or Q2_0. The smaller the experts, the more of them fit on the card.
- NemoChonk: MXFP4 experts with Q8_0 dense matrices, converted without `--compat-bf16`. With less than 64 GB of RAM, an
  IQ3 build.

The lists are in `linear_format_supported` (`src/models/qwen4exp/backend_ext.cpp`), `src/oldgpu/row_formats.cuh`,
`mmq::supported` (`src/prefill/moe_mmq.cu`) and the switches at the end of `src/backend/common/cpu_expert_avx2.cpp` and
`cpu_expert_rows_*.cpp` beside it. A change to one of them changes this page.
