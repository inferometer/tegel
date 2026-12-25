# Long contexts on cards before Blackwell

For Qwen4-35B-A3B and Qwen3.8-Flash-Next. The attention cache (K/V) of these models takes 20.5 and 24.6 KB of VRAM a token with
`--kv fp16`: 2.5 and 3.0 GiB at 128K. On an 8 GB card that is most of the room the experts have, and Flash-Next would not start.

With `--max-context` above 40,960 the engine therefore keeps the whole K/V in page-locked RAM. The card holds the block index
(1.3 and 1.5 KB a token) and, for every attention layer, the blocks of cells it read lately: 20,480 cells, 0.4 and 0.5 GiB together.
A token's attention reads at most 2,051 cells of a layer, which the index picks. The card fetches those it lacks before the attention
runs. The arithmetic is the same, so the output has the same bits as with the K/V in VRAM.

- `--kv-resident N` sets the cells a layer keeps on the card (at least 16,448). `--kv-resident` equal to `--max-context` keeps all of
  it in VRAM. The engine also does that by itself when the card has room for the whole K/V and all experts.
- `--kv int8` halves the RAM and the traffic. It changes the output a little.
- The RAM is taken at the start, for all of `--max-context`: 2.5 GiB (Qwen4) and 3.0 GiB (Flash-Next) at 128K, twice that at 256K.
- The start line `attention history in RAM` states the sizes.
