# Pictures and video on GTX 10, RTX 20 and RTX 30 cards

Qwen4-35B-A3B and Qwen3.8-Flash-Next read pictures and video on these cards, and this page is about those two. Inkling 2 Mini
reads pictures with a tower of its own, answered right on RTX A4000 cards and not yet run on a GTX 10 or RTX 20
([its page](INKLING2.md#pictures)). Qwen3.8-27B and Muse Glimmer 1.5 read pictures with the code on their own pages, answered right on an RTX A4000; their video
is not tested ([27B](QWEN38_27B.md#pictures-and-video), [Muse](../models/museglimmer.md#cards-without-fp4-tensor-cores)). NemoChonk's pictures are written and have not run with the model
([its page](../models/mistral5.md#on-rtx-20-and-rtx-30-cards)). The other models of an old-GPU build read text only. Video needs
FFmpeg's libraries on the machine ([video](../running.md#video)). What a picture is and how a client sends one: [vision](../running.md#vision---vision).

## The vision tower

A pack made with `--no-vision`, as the README makes it, has no tower. It is added to the pack that exists, without
converting again: download the model's projector in BF16 (`mmproj-BF16.gguf` of
[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), 0.9 GB) and run

```sh
.venv/bin/python tools/convert/convert.py --mmproj mmproj-BF16.gguf --into models/Qwen4-35B-A3B-UD-IQ4_XS.basalt --undo-dir undo-tower
```

The file grows by the tower and no other part of it moves. `--roll-back --into PACK --undo-dir undo-tower` puts the pack
back bit for bit. A pack of several parts is refused: join it first (`tools/resplit.py`). Flash-Next's projector is
`mmproj-Qwen3.8-Flash-Next-BF16.gguf` of
[ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF), 0.9 GB, added the
same way.

## Starting

`"vision": "dynamic"` in the model's entry, or `--vision dynamic` on the command line. Only `dynamic` has run on these
cards; `cpu` and a GPU number start Basalt's separate encoder program, which no old-GPU test has started.

## What it costs

- **Without a picture, nothing on the card.** A text gives the same logits with and without `--vision` (GTX 1080: 64 + 16
  and 8,192 + 128 tokens, the reference hashes; RTX A4000: 4,000 + 4 and 64 + 16).
- **RAM:** the tower's weights wait page-locked, 0.84 GiB, and the start counts them before it gives RAM to the experts.
  The program's peak grew by 1.7 GiB (GTX 1080 PC, 19.5 to 21.3 GB): the other half is the file's own pages, read once
  at the start, which the system takes back when RAM is short.
- **With a picture:** the encoder borrows the last places of the expert tier for as long as the request's pictures are
  read: 211 MiB for a picture of 256 tokens, 339 MiB for 1,024 tokens. The tower's 27 layers stream through two places of
  that region, so it never holds the whole 0.86 GiB. The experts that lay there come back when a token needs them. Without
  enough places the CPU encodes the picture.
- No cuBLAS is needed: the products are Tegel's own on every card.

| Card | 256 tokens | 1,024 tokens |
|---|---|---|
| RTX A4000 | 72 ms | 260 ms |
| RTX 2070 SUPER | 129 ms | 387 ms |
| GTX 1080 | 0.67 s | 4.5 s |
| CPU (Ryzen 5 2600, 6 threads) | 4.2 s | 28.5 s |

Measured with `oldgpu_pictures_parity` on a drawn picture, the second of two runs. A picture of 448
by 640 pixels is 280 tokens. The card's rows differ from the CPU's by 1 % (relative L2), as Basalt's encoder with cuBLAS
does (0.7 % on another picture): the card rounds activations to BF16 and attention inputs to FP16.

### Pictures in a chat that goes on

A picture is encoded once and read once as long as the chat only grows: the server knows a picture by its bytes, and a kept chat
by its tokens and by the pictures at their places. So send the same bytes each time (do not compress a screenshot anew for every
request), append new turns, and do not edit what stands before a picture: a changed system line or a dropped old turn makes the
model read every picture after it again, at the price of as many prompt tokens as the picture has cells. This follows from the
code and is not timed yet.

## What was tested

Three drawn pictures with one right answer each (shapes to count, printed text, a bar chart), on a GTX 1080 and an RTX
A4000: all answered right, by the one-shot prompt and through the server, with the lookup drafter on; a second turn on
a chat with a picture reuses the picture's cells; two pictures in one message; a chat with a picture continued from disk
after the server started again. On the GTX 1080, card and CPU encoder gave the same answers. A drawn clip of four seconds
(a disc that moves over a printed word) on the RTX A4000: direction and word right, a second turn reuses the clip's cells.
Decoding and encoding its 32 frames took 0.3 s there.

Two cards with the layers split: Qwen4 on two RTX A4000 kept its text bits and answered the pictures one-shot, through
the server and from disk. On an RTX 3070 with an RTX 2070 SUPER (`max-context` 131072, with the DFlash 2 drafter, as
`tegel setup` starts it) the three pictures and a second turn were answered right too; 250 to 300 tokens each took 79 to
99 ms on the RTX 3070 and borrowed 210 to 219 MiB (ec5b95f49). A picture of 3840 by 2160 pixels, 3,995 tokens, took 1.7 s there
and borrowed 832 MiB (one run, 73f167e31). Flash-Next on the same pair kept its text bits with
`--vision` and answered the seven picture requests and the clip right.

## Limits

- A conversation saved to disk without `--vision` is not continued with it, and the other way round.
- A DFlash 2 drafter counts positions as text does. After a picture its drafts may be accepted less often; the output is
  the model's own either way. Not measured.
- GTX 10 cards have no FP16 tensor cores: products and attention run in FP32 there, which is why a large picture takes
  seconds.
