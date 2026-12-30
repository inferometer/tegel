# Tensor types on old GPUs

Which quantization types run fast on GTX 10, RTX 20 and RTX 30 cards, per model. This is read from the code, not from a
benchmark of every type. Where a type is called slow, no speed is given because none was measured.

A pack usually mixes types. One slow type in a few small matrices costs little; in the routed experts it costs a lot,
because most of a token's work is there.

## By model

| Model | Routed experts | Dense matrices | State |
|---|---|---|---|
| Qwen4-35B-A3B, Qwen3.8-Flash-Next (`qwen4exp`) | the types under "Experts" in [their own table](#qwen4-and-qwen38-flash-next) | those under "Dense matrices" there: fewer | tuned |
| NemoChonk / Mistral 5 Nano (`mistral5`) | MXFP4, or the types of the next table | Q8_0, MXFP8 and BF16, or the types of the next table | tuned for MXFP4 with Q8_0; not run on GTX 10 |
| Nemotron Cascade 3 (`nemotronh`) | run with Q4_0 | run with Q8_0 | runs, not tuned |
| Inkling 2 Mini (`inkling2`) | IQ4_NL, Q8_0, and NVFP4 with MXFP8 of the public pack; the others of the shared tier have not been run | Q8_0; output head also BF16 | runs on one card, or with a second one for experts; not tuned, no drafter: [its page](INKLING2.md) |
| Gemma 4 (`gemma4`) | as the GGUF stores them (unsloth: IQ2_XXS, IQ2_S, IQ3_S, IQ4_XS gate/up with IQ4_NL or Q8_0 down); run with unsloth's UD-IQ2_XXS and UD-IQ4_XS files of the 26B A4B | as the GGUF stores them: Q8_0 of any width, the other row types in widths of 256s; token table Q4_K, Q8_0 | the 26B A4B runs; UD-IQ2_XXS answers as llama.cpp does (RTX A4000), and an earlier version read 2,048 tokens faster than llama.cpp there, longer prompts slower; UD-IQ4_XS, with part of the experts in RAM and prompts of 4,096 to 32,768 tokens, reads and writes faster than llama.cpp on a GTX 1080 and an RTX 3070, its accuracy is not measured; no other size yet: [its page](GEMMA4.md) |
| Qwen3.8-27B, Qwen3.5 (`qwen35`) | none (dense) | Q2_K to Q6_K, Q4_0 to Q5_1, Q8_0, IQ1 to IQ4; the converter refuses Q2_0 | run with IQ1_S to IQ4_XS and Q3_K to Q6_K, on 8 GB alone and split over two; the public NVFP4 pack tried once: [its page](QWEN38_27B.md) |
| Qwen3.6-35B-A3B (`qwen35moe`) | as the GGUF stores them, gate and up of one type; run with unsloth's UD-IQ2_M (IQ2_XXS with IQ3_XXS or IQ4_XS down) and UD-IQ3_XXS (IQ2_S with IQ3_XXS or IQ4_XS down) | as the 27B's; run with Q5_K and Q6_K, the head also Q4_K | UD-IQ2_M runs on an RTX 3060 12 GB, an RTX 3070, an RTX 2070 and a GTX 1080 with experts in RAM, and split over an RTX 3070 with an RTX 2070 SUPER; UD-IQ3_XXS was run on an RTX A4000 16 GB only, for accuracy, not for speed: [its page](QWEN36_35B.md#ud-iq3_xxs) |
| Muse Glimmer 1.5 (`museglimmer`) | none (dense) | the GGUF's own types; run with GSQ-RCO-IQ3_S, and the public NVFP4 pack tried on one card | runs on one card with MLPs in host memory, or split over two; not tuned: [its page](../models/museglimmer.md#cards-without-fp4-tensor-cores) |
| Every other model | | | not brought up on old GPUs yet |

NemoChonk GGUFs with other expert types (the IQ2 and IQ3 builds) keep them when converted without `--compat-bf16`; that
flag rounds the experts again to MXFP4, for the runtime of newer cards, which reads nothing else.

MXFP4 is the fastest expert type for NemoChonk when the experts do not all fit on the cards. About 84 % of an expert's
hidden values are zero after its squared ReLU, so RAM holds the second matrix by columns and the CPU reads only the
columns of the others. The IQ types store four or eight neighbours of a row as one code and cannot be laid out that way.
They need less memory instead.

## Kernels any model can call

`oldgpu::row_product` (`src/oldgpu/row_product.hpp`) multiplies 1 to 64 rows of activations with a packed matrix in FP32,
for generation. The bits are the same for any number of rows, on every card, and on the CPU. `prefill::mmq`
(`include/basalt/prefill/moe_mmq.hpp`) does long prompt chunks on the integer tensor cores of RTX 20 and RTX 30 and with byte
dot products on GTX 10 and GTX 16. The shared expert tier (`row_experts`) runs routed experts in the K, classic and IQ1 to IQ4 types
and in NVFP4, MXFP4 and MXFP8; Qwen4 and Flash-Next generate with it too, also in F32, F16 and BF16. All of them read the weights
as the pack stores them. A model has to call them: the tables above and below say which do.

GTX 16 cards (TU116 and TU117) count as sm_75 like RTX 20 but have no tensor cores. They run the tensor core instructions with the
right bits, only many times slower. So Tegel reads long prompts on them by the arithmetic of a GTX 10, with byte dot products and
FP32 attention, and says so in the log ("CUDA0 has no tensor cores"). Measured on a GTX 1660 SUPER (6 GB, 130 W):

| | With the code of RTX 20 (6ee00e193) | As a GTX 10 (b1aa53c65) |
|---|---|---|
| 512 rows times an IQ4_XS matrix of 4096 x 4096, 8-bit activations | 8.2 ms | 2.0 ms |
| Qwen4-35B-A3B UD-IQ4_XS, reading 2,047 tokens | 163 tok/s | 627 tok/s |
| the same, reading 15,999 tokens | 156 tok/s | 625 tok/s |

`oldgpu_types_bench` gives the first row; an RTX 2070 takes 0.72 ms there. The others are means of two cold runs with a context of
17,000 and K/V in FP16, programs with sha256 5260317a318d and 733a5614b2b8.

| Type | A few rows | Prompt chunks |
|---|---|---|
| Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 | yes, any width in blocks | yes |
| Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, Q2_0 | yes | yes |
| Q2_K | yes | yes, with 8-bit activations only |
| IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S | yes, through shared memory (`row_block.cuh`, `row_grid.cuh`) | yes |
| NVFP4, MXFP4 | yes, through shared memory (`row_fp4.cuh`) | yes |
| MXFP8 | yes | on the FP16 tensor cores of RTX 20 and RTX 30, in NemoChonk's dense layers and in routed experts; else FP32 rows |
| NVFP4_PLANES, int8 rows, FP8 rows | as the type they become at load: see below | the same |

Packs for newer cards hold some matrices in forms of their own. They become blocks while they load:

| Form | Becomes | Exact |
|---|---|---|
| NVFP4_PLANES with one FP32 scale (Qwen3.8-27B, Muse Glimmer) | NVFP4; the scale multiplies the outputs | yes |
| FP8 rows with an FP32 scale each (the head of Qwen3.8-27B) | MXFP8; the scales multiply the outputs | yes |
| int8 rows with an FP32 scale each (`dense_i8` and `head_i8` of Qwen4) | Q8_0 | the scale is rounded to FP16 |
| FP8 rows with a BF16 scale each (`hc_fp8` of Qwen4) | BF16 | each weight is rounded to BF16 |

The kernels and the conversions are tested. The public NVFP4 packs of Qwen3.8-27B, Qwen4 and Muse Glimmer have
been tried with short texts; no other pack with these forms has been run yet. What the roundings change was measured with Qwen4, over 250 positions
of a 1,000-token text, against a run with each int8 and FP8 row's exact values: mean KL 0.009, median 0.002, at most 0.40, and the same
likeliest token at 243. UD-IQ4_XS, another quantization of the model, is 0.13 away from that run.

Generation speed in GB/s of packed weights for 1 / 2 / 4 rows, as `oldgpu_types_bench` prints it: the fastest of a few passes
over 256 MB of matrices of 4096 x 4096 with random weights. The weights count once: two rows at 100 GB/s take as long as one
row at 100. The first line is a plain read of the same memory in the same run.

| Type | RTX 3070 | RTX 2070 | GTX 1080 |
|---|---|---|---|
| plain read | 421 | 423 | 250 |
| Q2_K | 243 / 213 / 126 | 183 / 130 / 96 | 106 / 90 / 51 |
| Q3_K | 307 / 269 / 172 | 234 / 158 / 128 | 138 / 112 / 68 |
| Q4_K | 357 / 339 / 189 | 297 / 209 / 154 | 159 / 130 / 86 |
| Q5_K | 368 / 358 / 226 | 342 / 250 / 190 | 166 / 143 / 94 |
| Q6_K | 378 / 369 / 244 | 358 / 256 / 211 | 189 / 144 / 111 |
| Q4_0 | 339 / 322 / 201 | 208 / 181 / 137 | 142 / 104 / 75 |
| Q4_1 | 366 / 353 / 209 | 299 / 217 / 167 | 179 / 157 / 97 |
| Q5_0 | 350 / 340 / 207 | 260 / 190 / 153 | 155 / 117 / 86 |
| Q5_1 | 366 / 367 / 231 | 323 / 227 / 185 | 190 / 156 / 110 |
| Q8_0 | 380 / 377 / 259 | 347 / 272 / 220 | 176 / 133 / 110 |
| Q2_0 | 226 / 207 / 115 | 151 / 115 / 67 | 95 / 79 / 48 |
| IQ1_S | 120 / 104 / 81 | 86 / 66 / 50 | 57 / 56 / 34 |
| IQ1_M | 135 / 106 / 81 | 93 / 76 / 55 | 63 / 60 / 35 |
| IQ2_XXS | 143 / 125 / 86 | 113 / 98 / 65 | 70 / 66 / 38 |
| IQ2_XS | 166 / 133 / 103 | 101 / 100 / 70 | 73 / 71 / 45 |
| IQ2_S | 179 / 140 / 108 | 112 / 100 / 73 | 78 / 80 / 48 |
| IQ3_XXS | 197 / 150 / 109 | 135 / 119 / 86 | 87 / 82 / 49 |
| IQ3_S | 221 / 175 / 138 | 148 / 123 / 93 | 99 / 96 / 60 |
| IQ4_NL | 307 / 269 / 180 | 198 / 161 / 135 | 152 / 96 / 68 |
| IQ4_XS | 303 / 277 / 185 | 228 / 193 / 129 | 146 / 118 / 73 |
| NVFP4 | 292 / 255 / 203 | 235 / 192 / 132 | 140 / 101 / 74 |
| MXFP4 | 288 / 225 / 182 | 172 / 165 / 131 | 90 / 74 / 63 |
| MXFP8 | 391 / 384 / 327 | 352 / 345 / 228 | 159 / 151 / 145 |

The types that go through shared memory gain with the number of matrix rows. One row of activations times 17408 x 5120, and
in brackets the same with the common decoder of the other types (`row_dot.cuh`):

| Type | RTX 3070 | RTX 2070 | GTX 1080 |
|---|---|---|---|
| IQ1_S | 183 (145) | 109 (55) | 74 (41) |
| IQ1_M | 203 (146) | 119 (56) | 77 (46) |
| IQ2_XXS | 230 (147) | 159 (62) | 92 (40) |
| IQ2_XS | 270 (172) | 138 (76) | 96 (53) |
| IQ2_S | 268 (135) | 150 (64) | 106 (48) |
| IQ3_XXS | 288 (205) | 178 (92) | 116 (47) |
| IQ3_S | 335 (216) | 160 (87) | 126 (58) |
| NVFP4 | 375 (315) | 273 (247) | 168 (96) |
| MXFP4 | 365 (249) | 257 (183) | 152 (89) |

A single small matrix is the exception: 1280 x 2560 in NVFP4 runs at 110 GB/s on the RTX 2070, and at 166 with the common
decoder.

## Qwen4 and Qwen3.8-Flash-Next

| Type | Experts, on the card | Experts, on the CPU (AVX2) | Dense matrices | Run with a model |
|---|---|---|---|---|
| IQ4_XS, IQ4_NL, Q4_K | fast | fast | fast | yes |
| IQ3_S, IQ3_XXS | fast | fast | fast | yes |
| IQ2_S, IQ2_XS, IQ2_XXS, Q2_0 | fast | fast | fast | yes |
| Q5_K | fast | fast | fast | yes |
| Q6_K, Q8_0 | fast | fast | fast | dense only |
| Q3_K | fast | fast | fast | experts, one question of 36 tokens |
| Q2_K | fast | fast | refused | yes, one question of 36 tokens |
| Q4_0, Q4_1, Q5_0, Q5_1 | fast | fast | fast | not run |
| MXFP4 | fast | fast | refused | not run |
| F32, F16, BF16 | FP32 rows: slow in prompts over 64 tokens (the 35B-A3B's BF16 matrices: FP16 on the tensor cores of RTX cards) | one value at a time: slow | fast | BF16, dense only |
| IQ1_S, IQ1_M | fast | fast | refused | yes |
| NVFP4 | fast | fast | refused | yes, short texts |
| MXFP8 | fast in generation; prompts over 64 tokens on the FP16 tensor cores, and slow in FP32 rows when a card of the run is a GTX 10 or GTX 16 | fast | refused | yes, 1,000 tokens |

- "Refused" means that the program stops at the start and names the type.
- The gate, up and down rows of a layer's experts may each have a type of their own (Unsloth's UD-IQ1_S has gate rows in IQ1_S
  and up rows in IQ2_XS). NVFP4 goes only with itself. MXFP8 for one of gate and up reads long prompts in FP32 rows, which is slow.
- Every type that loads runs with messages of any length: the kernel tests compute each expert type on the card and
  compare it with the CPU.
- Dense matrices in Q3_K, Q4_0, Q4_1, Q5_0 and Q5_1: the kernels are tested, but no model that has them has been started.
  Flash-Next GSQ-RCO-Q2_0 is such a file, with Q3_K and a little Q4_0 and Q5_0.
- The public NVFP4 pack for newer cards holds its dense matrices as int8 and FP8 rows, which become Q8_0 and BF16: see the forms
  above. Its own draft layer does not
  load here; a separate draft file (`--mtp`) does.
- The CPU reads the token embedding and the n-gram table, in every type of the table but IQ1_S, IQ1_M, NVFP4 and MXFP8. The
  n-gram table of Qwen4's UD-Q5_K_S, UD-Q5_K_M and UD-Q5_K_XL is in Q5_1; none of these three files has been started yet.
- "Fast" means a kernel written for the type: integer tensor cores on RTX 20 and RTX 30, byte dot products on GTX 10 and GTX 16,
  AVX2 on the CPU. All of them read the packed weights in place.
- Of a long prompt's experts in RAM the CPU can compute a part while the link brings the others, when both matrices of the
  layer's experts are in these types: Q4_K, IQ4_XS, Q4_0, IQ4_NL, MXFP4, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS and Q2_0. There
  is AVX2 and AVX-512 code for each, and the output is the card's in both. Layers in other types go by the link alone.
- A prompt product takes the fast path when its rows are a multiple of 256 values wide. Others take the per-row kernels.

UD-IQ1_S on an RTX 3070 against llama.cpp (14e7c7a) on the CPU, with the same GGUF and 2,000 tokens of one text:

| Read | Rows compared | Mean KL | Median | Largest | Same top token |
|---|---|---|---|---|---|
| one token at a time | 2,000 | 0.0105 | 0.0045 | 0.44 | 1,911 |
| in chunks of 100 | 20 | 0.0112 | 0.0055 | 0.051 | 20 |

Read in messages of 7 or of 40 tokens, the logits after each message have the bits of the reading by single tokens (336 rows).
The loss a token is 1.411 with llama.cpp and 1.412 here. llama.cpp's CPU path rounds the inputs of every quantized matrix to 8 bits,
the reading by single tokens here does not, so part of the KL is that rounding. The weights are the same: 177 million IQ1_S and
IQ1_M values of the file, every 97th row, are decoded to ggml's bits.

## Models on the shared expert tier

NemoChonk's experts run on `src/oldgpu/experts.*`, which other models can join. It reads:

- the types listed in `src/oldgpu/row_types.hpp` (Q8_0, Q2_K to Q6_K, Q4_0 to Q5_1, IQ1 to IQ4, Q2_0, NVFP4, MXFP4, MXFP8, F32,
  F16, BF16), each side of an expert in a type of its own; NVFP4 goes with itself only, since the scales of its three matrices
  lie behind each expert;
- prompts over 64 tokens on the integer products, MXFP8 on the FP16 tensor cores, generation in FP32 with the CPU's bits. The
  server may read a prompt in parts, up to a checkpoint and then the rest; each part counts by its own length. The rows of a
  dense product are rounded to 8 bits, for Flash-Next to 16 bits, or to 8 with `--prompt-products fast` on runs whose cards are all RTX ([measured](../precision/qwen38-flash-next.md#old-gpu-prompts)).
  The 35B-A3B's GDN recurrence then takes 16 rows at once on the FP16 tensor cores of RTX cards, the state in FP32, and its
  hyper-connections' Q8_0 and Q6_K matrices are multiplied there as FP16 values.

A layer whose down experts are Q4_K or Q5_K stays on the slower FP32 rows in long chunks too, unless caps keep its hidden
values small. These types need the sum of every 32 inputs, and the integer kernels hold that sum in FP16, which ends at 65504.
Qwen4's prompts use the same kernels without that rule: its Q4_K experts have no caps, and its sums stay far below the limit.
Recorded in the kernels over 7,255 tokens of C++, Python, Japanese, English prose, a tool's JSON, a diff in a chat and odd
repeats (UD-IQ4_XS, RTX 3070): at most 174 in the down experts (layer 39) and 51 in the Q5_K matrices. A larger sum would be held
at 65504, an approximate product without a warning. In the dense Qwen3.8-27B (UD-Q3_K_XL, 8,000 tokens of code, Japanese, prose and
tool output, RTX 2070) the largest sum was 434, before a down matrix of layer 58; prompts with chat marks were not measured.

Experts off the cards lie in page-locked RAM, each in a place of its own size. RAM that is left keeps copies of experts on the
cards: at most half of it, and none that leaves less than 11 GiB available. What RAM cannot hold is read from the file.
In a pack with experts of several sizes each size keeps the number of card places it starts with: a hot expert replaces one of
its own size only.

The prompt chunks of NemoChonk and Nemotron over 512 tokens borrow the last places of each card for their buffers. The experts there leave the
card, keep their copies in RAM, and generation fills the places again as it uses experts. The start line says how many places
are lent. Inkling 2 Mini, Gemma 4 and Qwen3.6-35B-A3B lend in the same way.

## What was run

| Pack | Experts | Other quantized matrices |
|---|---|---|
| Qwen4-35B-A3B UD-IQ4_XS | IQ4_XS, Q4_K, a few Q5_K | Q8_0, Q6_K, Q5_K, BF16 |
| Qwen4-35B-A3B UD-IQ1_S | IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, a few Q4_K | Q4_K, Q5_K, Q8_0, BF16 |
| Qwen4-35B-A3B GSQ-RCO-Q3_K, one question of 36 tokens on an RTX 2070 SUPER | Q3_K, Q2_K, a few Q2_0 and Q5_K | Q8_0, Q4_K, BF16 |
| Qwen3.8-Flash-Next GSQ-RCO-IQ3_XXS | Q2_0, IQ2_XXS to IQ3_S, IQ4_NL | IQ3_S, IQ4_XS, IQ4_NL, Q4_K to Q6_K, Q2_0, BF16 |
| NemoChonk UD-Q4_K_XL | MXFP4 | Q8_0 |
| NemoChonk GSQ-RCO-IQ3_S | IQ3_S, IQ3_XXS, IQ2_S, IQ2_XXS | Q8_0, Q4_K, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XXS, BF16 |
| Nemotron Cascade 3 | Q4_0 | Q8_0 |
| Inkling 2 Mini IQ4_NL | IQ4_NL, Q8_0 | Q8_0 |
| Muse Glimmer 1.5 GSQ-RCO-IQ3_S with its DFlash 2 drafter | none (dense) | IQ1_S to IQ4_XS, Q2_0, Q2_K, Q3_K, Q4_K, Q8_0, BF16; the drafter Q4_K and BF16 |

On the CPU, the AVX2 rows gave the bits of the scalar decoder on real experts of Q2_K to Q5_K, Q4_0, Q8_0, Q2_0, the IQ2,
IQ3 and IQ4 types, NVFP4, MXFP4 and MXFP8. Q6_K, Q4_1, Q5_0, Q5_1, IQ1_S and IQ1_M were compared on random blocks only: no
pack at hand has such experts.

## Same output on every card?

For Qwen4 and Flash-Next, up to 64 prompt tokens read at once and every generated token give the same bits on all cards.
Longer prompts are read with rounded activations: RTX 20 and RTX 30 agree. A GTX 10 or GTX 16 differs from them, because it has no
tensor cores: its attention, the GDN recurrence, the hyper-connections and the BF16 products take other steps there. How far apart
the texts are was not measured. In a split of such a card and an RTX both cards leave them out, so
the output does not depend on which card has which layer.

GTX 10 and GTX 16 agree with each other: with the Qwen4 pack of the README's steps a GTX 1660 SUPER and a GTX 1080 Ti give the same
logits after 4,000 prompt tokens (measured on 25 December 2026, not since; that pack has no Q3_K matrix, and with one the two differ, see below). To check a GTX 16, compare it with a GTX 10, not with an RTX card. Q2_K matrices round their
activations to 8 bits on every card: the kernel test's chunks of Q2_K have the same bits on a GTX 1080, an RTX 2070 and an RTX 3070.
Up to v0.10.0-tegel.3 a GTX 10 or a Tesla P100, whose blocks have 48 KiB of shared memory, read them in FP32 rows. One version
longer the cards without tensor cores (GTX 10, GTX 16, Tesla P100 and V100) kept Q3_K's own tile layout, where a scale is
applied per 16 values. GTX 16 keeps that layout until one has run the other, so with a pack that has Q3_K matrices a GTX 16
and a GTX 10 no longer agree. On GTX 10, P100 and V100 both are now as on RTX cards: Q2_K as an integer product, Q3_K as bytes with one scale per 32 values (the same
integers, so as near to the FP32 rows as before: 5.356e-3 of a row either way on a GTX 1080, measured with random weights and
inputs, not with a model's). So older logits of a pack with Q2_K or Q3_K matrices after a prompt of more than 64 tokens are void
on those cards. Muse Glimmer 1.5 GSQ-RCO-IQ3_S on a GTX 1080 (K/V FP16, context 16,896, no drafting,
32 tokens written, 26 MLPs in host memory): 64 tokens 4a72fefb6a786b34 (unchanged), 2,048 tokens f161afd3e3dc7d8a (was
5e49feaa8dbcc23b with Q2_K's change alone, b8147fc252128cfc before both); the same pack at context 4,096 after another 2,048
tokens 2b6c6f8d3642eb87 (was 58e2238f181b05b8, and 1f33b8a07c14ed3b before both). The Tesla V100 gave the GTX 1080's two
hashes before Q3_K's change and has not been run since; it runs the same code. With Qwen4-35B-A3B UD-IQ4_XS, which has no Q2_K, a Tesla V100, a Tesla P100 and a GTX 1080 give the same logits
after 64, 4,000 and 8,192 prompt tokens.

## NVFP4 and FP8

These are made for the FP4 and FP8 tensor cores of newer cards, which old cards lack. NVFP4 and MXFP4 run on the integer
cores instead, like the other types, and MXFP8 on the FP16 tensor cores of RTX 20 and RTX 30. A GTX 10 or GTX 16 computes MXFP8 in FP32
rows. Eight matrices of 6144 x 2304, 64 rows each, in 10^12 multiplications a second: 5.9 on the RTX 2070 and 10.0 on the RTX
3070; in FP32 rows 0.39 on both. For a model without a backend of its own the shared codec decodes NVFP4 on RTX 20 and RTX 30
and repacks it to Q8_0 on GTX 10.

## Choosing a pack

- Qwen4 and Flash-Next: experts in IQ2, IQ3, IQ4, Q4_K or Q2_0. The smaller the experts, the more of them fit on the card.
- UD-IQ1_S of Flash-Next has one layer whose gate rows are in IQ2_S and up rows in IQ2_XXS. These cards read that, but nobody has run the file on them.
- The UD-IQ1_S of Qwen4 that unsloth published on 28 December 2026 has gate rows in IQ1_S or IQ1_M and up rows in IQ2_XS in 20 of its 40 layers.
  It gave the same logits on an RTX 3070, on an RTX 2070 SUPER and on both. `tegel setup` downloads this one (22.6 GB). Speeds and the comparison
  with llama.cpp for UD-IQ1_S, here and on other pages, are of the file before it, at revision `3260a77d6` (22.0 GB).
- How far four sizes of Qwen4 are from the unrounded model (BF16), on the same 17,408 answer tokens of 136 conversations of 800 to 32,000
  tokens, one RTX A4000, K/V in fp16, ± one standard error over the conversations:

  | Pack | Size | Mean KLD | Loss a token (BF16: 0.150) | Same most likely token | Commit |
  |---|---|---|---|---|---|
  | UD-Q4_K_XL (v3.5) | 37.2 GB | 0.0349 ± 0.0039 | 0.165 | 95.7 % ± 0.4 | ebbd340a8 |
  | UD-IQ4_XS | 32.6 GB | 0.0484 ± 0.0052 | 0.180 | 94.8 % ± 0.4 | fe9596796 |
  | UD-IQ3_XXS (v3.5) | 29.5 GB | 0.0636 ± 0.0064 | 0.197 | 93.9 % ± 0.5 | ebbd340a8 |
  | UD-IQ1_S (v3.5) | 22.6 GB | 0.293 ± 0.024 | 0.455 | 85.9 % ± 0.9 | ebbd340a8 |

  UD-IQ1_S is clearly the least accurate, and this file has not been compared with another program. On UD-IQ4_XS llama.cpp b13759 has KLD 0.0493
  and the same first choice in 94.66 %, Tegel's release arithmetic 0.0488 and 94.70 % (same conversations): a difference within the noise
  (KLD -0.0005 ± 0.0009). llama.cpp read UD-IQ3_XXS with nearly the same result on five of the conversations (640 tokens: the same first choice
  in 98.3 %, the loss here 0.006 ± 0.004 higher).
- UD-Q6_K and Q8_0 of Qwen4 (51 and 60 GB) have run on an RTX 3070 with an RTX 2070 SUPER, split, in a PC with 60 GB of RAM and with prompts up to 8,046
  tokens (v0.10.0-tegel.1). They have not been run on one card or on GTX 10 and GTX 16.
- UD-IQ1_S of Qwen4, the smallest of unsloth's files, is clearly less accurate than the larger ones: take it only where nothing larger starts. On a
  card of 6 GB take UD-IQ4_XS when the RAM is there (32 GB), since the small file gains little speed. With 16 GB take UD-IQ3_XXS: what does not fit
  in RAM and VRAM is [read from the SSD](MEMORY.md#qwen4-35b-a3b-on-a-pc-with-16-gb-of-ram), less than with UD-IQ4_XS. GTX 1660 SUPER, context
  17,000, prompts of 2,047 and 15,999 tokens, 128 written, two runs each (b1aa53c65):

  | Pack | Size | Experts on the card | Experts in RAM | Reading, tok/s | Writing, tok/s |
  |---|---|---|---|---|---|
  | UD-IQ4_XS | 32.6 GB | 1,592 of 10,240 | 13.2 GiB | 627, 625 | 49.7, 49.7 |
  | UD-IQ1_S | 22.0 GB | 4,073 of 10,240 | 3.4 GiB | 590, 581 | 58.2, 57.3 |

  UD-IQ1_S through the server with less and less free RAM, context 8,192, K/V in int8, two prompts of 5,511 tokens, 256 written, the file
  not in RAM before the start, on two NVMe drives as one. The text was the same in every row. A slower drive will hurt more with 8 GiB.

  | Free RAM | Experts the card lacks | Reading, tok/s | Writing, tok/s | Read from the drive |
  |---|---|---|---|---|
  | 60 GiB | in RAM | 572, 588 | 53.6, 53.9 | 9 GiB |
  | 14 GiB | in RAM | 575, 592 | 53.9, 53.9 | 9 GiB |
  | 10 GiB | in the mapped file | 557, 583 | 51.9, 51.8 | 9 GiB |
  | 8 GiB | in the mapped file | 215, 425 | 48.2, 47.9 | 77 GiB |

- NemoChonk: MXFP4 experts with Q8_0 dense matrices, converted without `--compat-bf16` ([download and
  commands](../model-file/mistral5.md#gguf-conversion-nemochonk)). An IQ3 build only when the RAM is too small for that one (less than 64 GB): it is
  clearly less accurate, and on an RTX 3070 with an RTX 2070 SUPER no gain in speed is expected (inferred from the kernels' times; no timed run
  yet). The one in the table is `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf` (40 GB) of
  [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF).

  | Pack | Size | Mean KLD | Same most likely token | Perplexity above the original | Commit |
  |---|---|---|---|---|---|
  | UD-Q4_K_XL, dense matrices in Q8_0 | 49.7 GiB | 0.0070 ± 0.0005 | 96.9 % | +0.65 % | 37503f2d8 with uncommitted changes |
  | GSQ-RCO-IQ3_S | 37.2 GiB | 0.0499 ± 0.0035 | 92.1 % | +5.80 % | 85dcb1c3d |

  Measured against the released weights in vLLM, on 61,830 answer tokens of the same 60 conversations, RTX 3070 with the RTX 2070 SUPER as helper. The
  two scores come from different builds. On two prompts (64 and 706 tokens) the first build's logits are the same, bit for bit, as those of
  bf9d4acaf, which is newer than the second build.
- Inkling 2 Mini: IQ4_NL, converted without `--compat-bf16`, which keeps the head in Q8_0.

The lists are in `linear_format_supported` (`src/models/qwen4exp/backend_ext.cpp`), `src/oldgpu/row_types.hpp`,
`mmq::supported` (`src/prefill/moe_mmq.cu`) and the switches at the end of `src/backend/common/cpu_expert_avx2.cpp` and
`cpu_expert_rows_*.cpp` beside it. A change to one of them changes this page.
