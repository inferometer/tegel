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
| RTX 2060 6 GB (172 W, PCIe 3.0 x16) | LFM3-1.7B QAD-Q4_0, no drafter | 1,787 | 6,247 | 163.4 | 9211044b2 |
| the same | the same | 14,268 | 6,164 | 148.1 | 9211044b2 |

K/V in FP16. Nemotron: context 17,000. LFM3: context 32,768, through the server, the card also drove a desktop. Qwen4: context 17,000 where the row names no other, the pack made by the steps of the README; the GTX 1080 wrote 256 tokens; the GTX 1660 SUPER ran in a container with 19.2 CPUs, the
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

The single RTX 3060 read the 2,047 tokens at 1,104 and at 1,364 tok/s. The runs on the RTX 3060 used 20 threads of the Xeons.
