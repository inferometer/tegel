# Long contexts on cards before Blackwell

For Qwen4-35B-A3B and Qwen3.8-Flash-Next. The attention cache (K/V) of these models takes 20.5 and 24.6 KB of VRAM a token with
`--kv fp16`: 2.5 and 3.0 GiB at 128K (calculated for Flash-Next). On an 8 GB card that is most of the room the experts have.

The engine can keep the whole K/V in page-locked RAM instead. The card then holds the block index (1.3 and 1.5 KB a token) and, for
every attention layer, the blocks of cells it read lately: 20,480 cells, 0.4 and 0.5 GiB together. A token's attention reads at most
2,051 cells of a layer, which the index picks. The card fetches those it lacks before the attention runs. The arithmetic is the same,
so the output has the same bits as with the K/V in VRAM.

- **By itself** the engine does this for a `--max-context` above 40,960 when the card cannot hold the K/V, or when the experts that fit
  in its place save more time than fetching blocks can cost. That is so for one card with few experts on a fast link. Two cards
  that hold half the experts, or a card on a slow link, keep the K/V in VRAM. So does a PC without enough free RAM. The start log
  gives the estimate and the choice. Flash-Next never does it by itself: there it is untested.
- **`--kv-resident N`** does it with N cells of a layer on the card (at least 20,480). N equal to `--max-context` keeps all in VRAM.
- **`--kv int8`** halves the RAM and the traffic, and changes the output.
- The RAM is taken at the start, for all of `--max-context`: 2.5 GiB (Qwen4) and 3.0 GiB (Flash-Next) at 128K, twice that at 256K.
  The start line `attention history in RAM` states the sizes.
- A new turn is read a little slower, since a long prompt picks many more blocks than a generated token.
