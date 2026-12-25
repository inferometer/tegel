# Tensor types on old GPUs

Which quantization types run fast on GTX 10, RTX 20 and RTX 30 cards, per model. This is read from the code, not from a
benchmark of every type. Where a type is called slow, no speed is given because none was measured.

A pack usually mixes types. One slow type in a few small matrices costs little; in the routed experts it costs a lot,
because most of a token's work is there.

## By model

| Model | Routed experts | Dense matrices | State |
|---|---|---|---|
| Qwen4-35B-A3B, Qwen3.8-Flash-Next (`qwen4exp`) | the types of the next table | the same types, and F32, F16, BF16 | tuned |
| NemoChonk / Mistral 5 Nano (`mistral5`) | MXFP4 only | Q8_0, or MXFP8 and BF16 | tuned for a card and its helper; not run on GTX 10 |
| Nemotron Cascade 3 (`nemotronh`) | run with Q4_0 | run with Q8_0 | runs, not tuned |
| Inkling 2 Mini (`inkling2`) | IQ4_NL, Q8_0; the others of the shared tier have not been run | Q8_0; BF16 has not been run | runs on one card, not tuned, no drafter; the second card's experts have not been run: [its page](INKLING2.md) |
| Qwen3.8-27B, Qwen3.5 (`qwen35`) | none (dense) | Q2_K to Q6_K, Q4_0 to Q5_1, Q8_0, Q2_0, IQ1 to IQ4 | runs on every card, alone or split over two: [its page](QWEN38_27B.md) |
| Every other model | | | not brought up on old GPUs yet |

NemoChonk GGUFs with other expert types (the IQ2 and IQ3 builds) convert only with `--compat-bf16`, which rounds the
experts again to MXFP4. The pack is then as large as a 4-bit one and no more accurate than its source, so there is no
reason to use them yet.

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
- prompt chunks over 64 rows on the integer products, generation in FP32 with the CPU's bits.

A layer whose down experts are Q4_K or Q5_K stays on the slower FP32 rows in long chunks too, unless caps keep its hidden
values small. These types need the sum of every 32 inputs, and the integer kernels hold that sum in FP16, which ends at 65504.

Experts off the cards lie in page-locked RAM, each in a place of its own size. RAM that is left keeps copies of experts on the
cards: at most half of it, and none that leaves less than 11 GiB available. What RAM cannot hold is read from the file.

## The shared kernels

`src/oldgpu` and `src/prefill` hold the kernels that every model may use. A model still has to call them, so a type listed
here is not yet a type that each model above runs.

| Type | 1 to 64 rows, FP32 (`row_product`) | Long prompt chunks (`prefill::mmq`) |
|---|---|---|
| Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 | yes, any width in blocks | yes |
| Q3_K, Q4_K, Q5_K, Q6_K | yes | yes |
| Q2_K | yes | RTX 20 and RTX 30, with 8-bit activations only |
| IQ2_XXS to IQ4_XS, IQ4_NL, Q2_0 | yes | yes |
| IQ1_S, IQ1_M, NVFP4, MXFP4, MXFP8 | yes | yes |

The rows have the bits of the CPU's rows of the same type, whatever the card and the number of rows. The shared expert
tier (`row_experts`) runs the K, classic and IQ2 to IQ4 types. `oldgpu_types_bench`
prints the speed of each type on a card.

## What was run

| Pack | Experts | Other quantized matrices |
|---|---|---|
| Qwen4-35B-A3B UD-IQ4_XS | IQ4_XS, Q4_K, a few Q5_K | Q8_0, Q6_K, Q5_K, BF16 |
| Qwen3.8-Flash-Next GSQ-RCO-IQ3_XXS | Q2_0, IQ2_XXS to IQ3_S, IQ4_NL | IQ3_S, IQ4_XS, IQ4_NL, Q4_K to Q6_K, Q2_0, BF16 |
| NemoChonk UD-Q4_K_XL | MXFP4 | Q8_0 |
| Nemotron Cascade 3 | Q4_0 | Q8_0 |
| Inkling 2 Mini IQ4_NL | IQ4_NL, Q8_0 | Q8_0 |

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
- NemoChonk: MXFP4 experts with Q8_0 dense matrices, converted without `--compat-bf16`.
- Inkling 2 Mini: IQ4_NL, converted without `--compat-bf16`, which keeps the head in Q8_0.

The lists are in `linear_format_supported` (`src/models/qwen4exp/backend_ext.cpp`), `src/oldgpu/row_formats.cuh`,
`mmq::supported` (`src/prefill/moe_mmq.cu`) and the switches at the end of `src/backend/common/cpu_expert_avx2.cpp` and
`cpu_expert_rows_*.cpp` beside it. A change to one of them changes this page.
