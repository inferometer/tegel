# Long contexts on cards before Blackwell

For Qwen4-35B-A3B and Qwen3.8-Flash-Next. The attention cache (K/V) of these models takes 20.5 and 24.6 KB of VRAM a token with
`--kv fp16`: 2.5 and 3.0 GiB at 128K (calculated for Flash-Next). On an 8 GB card that is most of the room the experts have.

The engine can keep the whole K/V in page-locked RAM instead. The card then holds the block index (1.3 and 1.5 KB a token) and, for
every attention layer, the blocks of cells it read lately: 20,480 cells, 0.4 and 0.5 GiB together. A token's attention reads at most
2,051 cells of a layer, which the index picks. The card fetches those it lacks before the attention runs. The arithmetic is the same,
so the output has the same bits as with the K/V in VRAM.

- **By itself** the engine does this for a `--max-context` above 40,960 when the card cannot hold the K/V, or when both of these hold:
  - The experts that fit in its place save at least a quarter more time than fetching blocks can cost. That is so for one card with
    few experts on a fast link, and not for two cards that hold half the experts, or a card on a slow link.
  - RAM has room for the K/V and every expert that is not on the card. With 16 GB of RAM it has not: the K/V stays in VRAM, since
    in RAM it would leave more experts to the SSD.

  The start log gives the estimate and the choice. When neither a single card nor RAM can hold the K/V, the start ends and
  says what to change. Flash-Next never moves it by itself: there it is untested.
- **`--kv-resident N`** does it with N cells of a layer on the card (at least 20,480). N equal to `--max-context` keeps all in VRAM.
- **`--kv int8`** halves the RAM and the traffic, and changes the output.
- The RAM is taken at the start, for all of `--max-context`: 2.5 GiB (Qwen4) and 3.0 GiB (Flash-Next) at 128K, twice that at 256K.
  The start line `attention history in RAM` states the sizes.
- A pasted file is read a little slower, since a long prompt picks many more blocks than a generated token.

## Measured

Qwen4-35B-A3B IQ4_XS, `--kv fp16`, `--max-context 131072`, a chat of 99,035 tokens that goes on with a pasted file of 8,612 tokens and
128 generated ones. Every row has the same text. One run for each number, commit f6930cf88.

| Card | K/V | Experts in VRAM | Reading the file | Generation |
| --- | --- | --- | --- | --- |
| RTX 3070 (PCIe 4.0 x8) | RAM, its default | 2,549 of 10,240 | 9.3 s | 53.6 and 58.3 tok/s |
| | VRAM | 1,211 | 9.1 and 9.3 s | 45.9 tok/s, and 36.2 in a run that something disturbed |
| RTX 2070 SUPER (PCIe 3.0 x8) | RAM | 2,459 | 12.5 s | 44.4 tok/s |
| | VRAM, its default | 1,121 | 11.9 s | 41.7 tok/s |

On the 2070 SUPER the RAM pays after about 400 generated tokens for a file of this size, so there it is worth the flag for long
answers. On the two cards together generation gained nothing: 61 to 66 tok/s either way (commit 40819e557).
