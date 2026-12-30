# Speed: our own short tests

Short tests made while the kernels were written, on our PCs and on rented ones, each row on the commit it names. They are not
[Inferometer](https://inferometer.fyi) runs, so nobody else can look up their settings; the runs that can be checked are in the
[README](../../README.md#speed). To add your card, upload a run with [`tegel bench`](../community.md) instead of a row here. Compare
rows only where prompt length and context agree.

Tokens per second for one conversation, the prompt read cold, then 128 tokens written. Mean of two runs.

| Card | Model | Prompt tokens | Reading | Writing | Commit |
|---|---|---|---|---|---|
| GTX 1080 8 GB (180 W, PCIe 3.0 x8), Ryzen 5 2600 | Qwen4-35B-A3B UD-IQ4_XS | 2,047 | 825 | 48.2 | 5d60ae043 |
| the same | the same | 15,999 | 791 | 46.7 | 5d60ae043 |
| the same, `--max-context 131072` | the same | 2,047 | 771 | 48.0 | 5d60ae043 |
| GTX 1080 Ti 11 GB (250 W, PCIe 3.0 x16), Core i5-8500 | the same | 2,047 | 1,032 | 52.8 | c27596a3f |
| the same | the same | 15,999 | 887 | 51.0 | c27596a3f |
| the same | the same | 1,911 | 982 | 55.4 | 9e15374ac |
| the same | the same | 59,999 | 543 | 45.1 | d7e754749 |
| the same | Qwen3.8-27B UD-Q3_K_XL | 1,983 | 299 | 5.2 | d7e754749 |
| the same | Nemotron Cascade 3 Q4_0, experts Q8_0 | 1,988 | 1,039 | 48.5 | d7e754749 |
| the same | Inkling 2 Mini IQ4_NL | 1,984 | 363 | 28.3 | d7e754749 |
| Tesla P100 16 GB (300 W, PCIe 3.0 x16), 2x Xeon Gold 6134 | Qwen4-35B-A3B UD-IQ4_XS | 2,047 | 446 | 56.9 | 2ee63efab |
| the same | the same | 15,999 | 469 | 54.6 | 2ee63efab |
| Tesla P100 16 GB (300 W, 1,480 MHz, PCIe 3.0 x8), 2x Xeon Gold 6134 | Qwen4-35B-A3B UD-IQ4_XS | 2,048 | 528 | 61.7 | 103acc477 |
| the same | the same | 16,000 | 570 | 61.5 | 103acc477 |
| the same | Qwen3.8-27B UD-IQ3_XXS | 2,048 | 84 | 22.8 | 103acc477 |
| the same | Muse Glimmer 1.5 GSQ-RCO-IQ3_S | 2,048 | 81 | 17.1 | 103acc477 |
| Tesla V100 16 GB (300 W, 1,530 MHz, PCIe 3.0 x16), 2x Xeon Gold 6138 | Qwen4-35B-A3B UD-IQ4_XS | 2,048 | 2,160 | 95.8 | 103acc477 |
| the same | the same | 16,000 | 2,198 | 82.8 | 103acc477 |
| the same | Qwen3.8-27B UD-IQ3_XXS | 2,048 | 326 | 38.1 | 103acc477 |
| the same | the same | 8,192 | 309 | 36.2 | 103acc477 |
| the same | the same | 16,384 | 289 | 38.7 | 103acc477 |
| the same | Muse Glimmer 1.5 GSQ-RCO-IQ3_S | 2,048 | 199 | 32.5 | 103acc477 |
| the same | the same | 8,192 | 194 | 36.6 (with copies) | 103acc477 |
| the same | the same | 16,384 | 189 | 32.0 (with copies) | 103acc477 |
| RTX 2080 Ti 22 GB (250 W, at its limit; PCIe 3.0 x16), driver 570, 2x Xeon E5-2682 v4 | Qwen3.8-27B UD-IQ3_XXS | 2,048 | 844 | 38.2 | 103acc477 |
| the same | the same | 8,192 | 805 | 34.7 | 103acc477 |
| the same | the same | 16,384 | 762 | 36.4 | 103acc477 |
| the same | Muse Glimmer 1.5 GSQ-RCO-IQ3_S | 2,048 | 779 | 30.7 | 103acc477 |
| the same | the same | 8,192 | 753 | 37.8 (with copies) | 103acc477 |
| the same | the same | 16,384 | 731 | 29.8 (with copies) | 103acc477 |
| the same | Qwen4-35B-A3B UD-IQ4_XS, every expert in VRAM | 2,048 | 4,047 | 90.2 | 103acc477 |
| the same | the same | 16,000 | 3,947 | 99.7 | 103acc477 |
| GTX 1660 SUPER 6 GB (130 W, PCIe 3.0 x16), Xeon E5-2673 v4 | the same | 2,047 | 627 | 49.7 | b1aa53c65 |
| the same | the same | 15,999 | 625 | 49.7 | b1aa53c65 |
| the same | Qwen4-35B-A3B UD-IQ1_S | 2,047 | 590 | 58.2 | b1aa53c65 |
| the same | the same | 15,999 | 581 | 57.3 | b1aa53c65 |
| RTX 2080 Ti 11 GB (300 W, PCIe 3.0 x16), Xeon E5-2686 v4 | Qwen4-35B-A3B UD-IQ4_XS | 2,047 | 1,917 | 99.5 | af62b3183 |
| the same | the same | 15,999 | 2,157 | 97.9 | af62b3183 |
| RTX 3060 12 GB (120 W, PCIe 3.0 x16), 2x Xeon E5-2673 v4 | Qwen4-35B-A3B UD-IQ4_XS | 2,047 | 1,234 | 53.8 | 6ee00e193 |
| the same | the same | 15,999 | 1,383 | 50.8 | 6ee00e193 |
| Two RTX 3060 12 GB (120 W, PCIe 3.0 x16 each) | the same | 2,047 | 1,427 | 73.4 | 6ee00e193 |
| the same | the same | 15,999 | 2,166 | 72.5 | 6ee00e193 |
| RTX 2070 SUPER 8 GB (215 W, PCIe 3.0 x8), Ryzen 5 3600XT | Qwen4-35B-A3B UD-IQ4_XS | 8,191 | 2,672 | 67.7 | e3696ee09 |
| the same | the same | 16,383 | 2,632 | 71.4 | e3696ee09 |
| RTX 3070 8 GB (220 W, PCIe 4.0 x8), the same PC | the same | 8,191 | 3,851 | 74.7 | e3696ee09 |
| the same | the same | 16,383 | 3,573 | 78.0 | e3696ee09 |
| RTX 3070 with the RTX 2070 SUPER, layers split | the same | 8,191 | 4,557 | 91.4 | e3696ee09 |
| the same | the same | 16,383 | 4,810 | 89.3 | e3696ee09 |
| RTX 3070 8 GB (220 W, PCIe 4.0 x8), Ryzen 5 3600XT | Qwen3.8-Flash-Next GSQ-RCO-IQ3_XXS | 1,999 | 497 | 33.2 | b99933a3a |
| RTX 3070 with an RTX 2070 SUPER 8 GB (215 W, PCIe 3.0 x8) | the same | 1,999 | 451 | 39.4 | b99933a3a |
| RTX 3070 8 GB (220 W, PCIe 4.0 x8), Ryzen 5 3600XT | Nemotron Cascade 3 Q4_0, experts Q8_0 | 2,048 | 2,103 | 59.6 | 214b5977c |
| the same | the same | 16,000 | 3,672 | 59.5 | 214b5977c |
| RTX 2070 SUPER 8 GB (215 W, PCIe 3.0 x8), the same PC | the same | 2,048 | 1,253 | 58.3 | 214b5977c |
| the same | the same | 16,000 | 1,885 | 55.1 | 214b5977c |
| RTX 3070 with the RTX 2070 SUPER, layers split | the same | 2,048 | 2,519 | 87.8 | 214b5977c |
| the same | the same | 16,000 | 4,482 | 83.6 | 214b5977c |

K/V in FP16. Nemotron: context 17,000. Qwen4: context 17,000 where the row names no other, the pack made by the steps of the README; the GTX 1080 wrote 256 tokens; the GTX 1660 SUPER ran in a container with 19.2 CPUs, the
Tesla P100 in one with 7.7, the RTX 2080 Ti in one with 34.5; the latter wrote a whole answer of 460 tokens and 600 tokens of a longer one. Flash-Next: context 8,192, 256 tokens written, 48 GB of free RAM. Its prompts are the first after a start,
which also loads code onto the cards, and single reads came out 17 to 24 % slower than the others: the RTX 3070 read at 441 and at
553 tok/s.

The GTX 1080 Ti ran in a container with 5.76 CPUs. Its prompt of 59,999 tokens had a context of 65,536; 543 is one run, the writing the mean
of two, and a third run wrote at 31.7 for a reason not found. The other three models ran through the server with a context of 8,192, the
first prompt right after the start and a short chat. Qwen3.8-27B drafted; the CPU computed 25 of its 64 MLPs.

Qwen4 looks up parts of its n-gram table for every token, and a text the PC has not read before takes them from the drive. From a SATA SSD
the GTX 1080 Ti read such a text at 587 tok/s with 2,047 tokens, 580 with 15,999 and 454 with 59,999 (d7e754749); its rows
in the table are for texts whose parts were in RAM.

The row with 1,911 prompt tokens: through the server with a context of 32,768, 600 tokens written, the mean of four runs. The rows of
e3696ee09: context 36,864, no drafting, 128 tokens written, the mean of two runs after one that warmed up the PC, in turns with two older
versions. v0.10.0-tegel.1 read the same prompts at 1,736 and 1,678 tok/s (RTX 2070 SUPER), 2,336 and 2,323 (RTX 3070) and 2,804 and 2,969
(both). fe9596796 rounded the attention once and read them 0 to 8 % faster, but missed the accuracy limits at 60,000 tokens
([techniques](TECHNIQUES.md)).

A short prompt read cold is the one case in which this unequal pair lost to its faster card: with Qwen4 UD-IQ4_XS the two cards
read about 2,000 tokens 9 to 14 % slower than the RTX 3070 alone. 1,911 tokens through the server: 1,464 tok/s against 1,607
(9e15374ac and b99933a3a alike). 2,047 tokens: 1,211 ms to the first token against 1,065 (b79ed9a39, context 8,960, two runs
each). With 3,048 tokens the pair was level or ahead (1,373 against 1,402 ms), a new turn of 134 to 704 tokens in a kept chat came
3 to 20 % sooner, and it wrote faster in every row above. `tegel tune` measures both ways on the cards it runs on.

The rows of 103acc477 on the Tesla P100 and the Tesla V100 (29 December 2026, rented, in containers): the legacy build for sm_60 to
sm_86, prompts read cold through the engine without the server, two starts each. The clock in the row is the card's highest; the
V100 ran at 1,472 to 1,530 MHz and up to 79 C under load, the P100 at 1,480 MHz, its link at x8 of 16 lanes. Qwen4: context 17,000,
the pack of the README's steps, 7,947 (V100) and 8,068 (P100) of 10,240 experts in VRAM, drafting as the pack decides. Its rows are
with `--pool-workers 12` on the V100 (a container with 19.2 CPUs of 2x 20 cores) and `--pool-workers 4` on the P100 (7.68 CPUs of
2x 8 cores). With the automatic count the P100 wrote the same (62.3 and 60.8 tok/s, 6 workers), but the V100's container was
throttled in most requests and wrote at 45 to 94 tok/s over four starts: no result. Reading was the same either way. Qwen3.8-27B and
Muse Glimmer 1.5: context 16,896, every layer on the card, drafting by default (Muse with its DFlash 2 drafter), the prompt a page of
this repository's docs and a request for a long summary. On the V100, Muse began its answer after 8,192 and 16,384 tokens with the
page's own words, so those two writing speeds hold copies. On the P100 only 2,048 tokens were read: under 100 tok/s the longer
prompts were not started. Both files hold Q2_K matrices, which a card with 48 KiB of shared memory a block reads in FP32
([tensor types](TENSOR_TYPES.md#kernels-any-model-can-call)); the V100 has the integer tile for them. The two cards have no tensor
cores for Tegel: both compute attention in FP32, and Qwen4's logits are those of a GTX 1080 on both.

The RTX 2080 Ti with 22 GB of the same day (rented, a container with 15.4 CPUs): its driver, 570, is older than the CUDA 13 build
needs, so it ran the legacy build (CUDA 12.9), whose code for RTX 20 has the tensor-core kernels. Same prompts, flags and method as the
two Tesla cards; the figures of the 27B and of Muse are the mean of two starts, which differ by 1 to 2 %. With them the card drew 244
to 250 W of its 250 W limit and ran at 1,690 to 1,760 MHz of 2,100 (memory clock 6,800 MHz), so these are the figures of that limit.
Muse's answers after 8,192 and 16,384 tokens begin with the page's own words here too. Qwen4 with `--pool-workers 12`: one start. The
start before it, the first after the pack was made, read the 16,000 tokens at 2,035 tok/s with the card 45 % busy; its log counts
264 MB of n-gram rows read from the drive for that prompt, against 4 MB in the later starts, so it is left out. With
`--prompt-attention fast` two starts read 16,000 tokens at 4,125 and 4,138 tok/s and 2,048 at 3,888 and 4,083, and wrote 101 to 103
tok/s. Qwen4's logits there are those of the other RTX cards: after 64, 4,000 and 8,192 prompt tokens the same as measured before on
an RTX 3070 and an RTX 2070 SUPER.

The single RTX 3060 read the 2,047 tokens at 1,104 and at 1,364 tok/s. The runs on the RTX 3060 used 20 threads of the Xeons.
