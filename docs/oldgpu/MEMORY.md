# What each model needs

For a PC with one card of 6 or 8 GB and 16 to 64 GB of RAM. The start checks the machine before it loads anything and logs
what goes where. A context that does not fit on one card is refused with the longest that does.

| Model and pack | Disk | Free VRAM, context 8,192 / 32,768 | Longest context on 6 / 8 GB | Free RAM for every expert |
|---|---|---|---|---|
| Qwen4-35B-A3B, IQ4_XS | 30.4 GiB | 2.7 / 3.2 GiB | 142,336 / 233,472 | 21 GiB |
| Qwen3.8-Flash-Next, IQ3_XXS | 72.7 GiB | 4.5 / 5.1 GiB | 48,128 / 124,928 | 45 GiB |
| Mistral 5 Nano (NemoChonk Nano 95B), UD-Q4_K_XL, dense layers in Q8_0 | 49.7 GiB | 5.6 / 5.8 GiB | does not fit / 165,888 | 50 GiB |

Calculated from the packs by the start check, except NemoChonk's VRAM needs, calculated by hand: fp16 K/V in VRAM, the default VRAM reserve included, and for the
longest context 5.5 GiB of free VRAM (6 GB) and 7.4 (8 GB; NemoChonk 7.1). `--kv int8` (Qwen4 and Flash-Next) reaches about 1.8
times the context, and a K/V in RAM more than that ([LONG_CONTEXT.md](LONG_CONTEXT.md)). VRAM beyond the need holds experts, and each
GiB of them makes a token faster.

The most used experts lie on the card, the next in RAM, and the others are read from the SSD when they are needed. The output is the
same wherever an expert lies.

Mistral 5 Nano has two limits on one 8 GB card. With 7.1 GiB free:

- **Up to 51,200** it reads a long prompt 8,192 tokens at a time.
- **Up to 165,888** it still starts, but reads fewer at a time, at the end 512. The answers are the same and long prompts take far
  longer: every chunk reads up to 26 GiB of experts from the SSD again when the PC has 32 GB of RAM. There, 2,612 tokens took 36
  seconds at 32,768 and were not done after 125 at 165,888 (one run each, the start included in the 125).

In the second case the start warns and names the context that keeps the speed.

## Start

The same command starts each of them; only the pack's name changes. The model's page says where to get the pack and how to convert it:
[Qwen4-35B-A3B](../models/qwen4-35b-a3b.md), [Qwen3.8-Flash-Next](../models/qwen38-flash-next.md), [Mistral 5 Nano](../models/mistral5.md).

```sh
bin/tegel serve models/Qwen4-35B-A3B-UD-IQ4_XS.basalt --max-context 32768
```

Nothing has to be set for a small card or little RAM: the start measures both and logs where the experts lie. `--max-context 8192` leaves
more room for them.

## Qwen4-35B-A3B on a PC with 16 GB of RAM

It runs, and how fast depends on the SSD. All 16.3 GiB of experts lie in RAM when about 21 GiB are free at the start; a 16 GB PC has
about 13. Then a server first sets RAM aside for its conversations, and as many experts as fit in the rest are held. With 11 GB
for the program, an 8 GB card has 4.3 GiB of the experts, the RAM 8.2, and 3.8 GiB stay on the SSD. With 24 GB of RAM (21.5 GiB free) it
wrote about 12 % slower than with more, with an 8 GB card imitated on a larger one (6ee00e193).

- **A prompt or turn of more than 64 tokens** reads the ones it uses of those on the SSD, a long one nearly all, and again after every
  8,192 tokens of it. All 3.8 GiB take 4 seconds at 1,000 MB/s and 20 at 200 MB/s (calculated).
- **A generated token** reads about 15 MB of experts, and 16 rows of 4 KB of the n-gram table, unless RAM still has them. The
  rows are few, but every token waits for them: what counts is how quickly the SSD answers.

Measured with the program limited to 11 GB on a PC with an RTX 2070 and a Fanxiang S501Q 1TB (NVMe): the IQ4_XS pack, one prompt
of 1,999 tokens, 128 generated, `--max-context 8192`. Other programs were compiling beside it, so these runs show a range and
are no benchmark:

| Run | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Prompt, tokens a second | 429 | 66 | 482 | 66 | 165 | 201 | 74 | 495 |
| Generated tokens a second | 7.5 | 8.9 | 9.8 | 2.5 | 1.6 | 1.8 | 2.4 | 29.9 |

In run 8 the n-gram rows were probably still in the PC's RAM, from the same prompt just before; a new text does not have that.
In the others the drive makes the difference: it read at over 1,000 MB/s at some times and at about 100 at others, also when no
other program read from it. Why is not known. The same PC with all experts in RAM generated 51 to 56 tokens a second, and 8 to 9
when the n-gram rows had to come from the SSD while it was slow.

On a PC with an RTX 3070 (PCIe 4.0 x8) and a Samsung 970 EVO Plus (NVMe), the same prompt and settings with nothing else running, once
with 11 GB: prompt 1,201 tokens a second, 44.5 generated. With all experts in RAM: 1,306 to 2,047, and 77.2 to 77.7 (four runs).

So at 16 GB the drive decides the speed. A drive that stays fast, or 32 GB of RAM, helps more than any setting.

A long context takes room from the experts: at 131,072 tokens the K/V has about 2.7 GiB. On one card it takes that from them only as
the conversation grows. RAM holds the K/V when the card cannot, or with `--kv-resident`
([LONG_CONTEXT.md](LONG_CONTEXT.md)). In RAM, the SSD had 6.8 GiB of the experts: a prompt
of 100,000 tokens was read at 175 tokens a second that way, and an answer came at 0.9. Leave `--max-context` at what you use.

## Qwen3.8-Flash-Next with less RAM than its experts need

The IQ3_XXS pack has 40 GiB of experts. All lie in RAM when the system has about 46 GiB available at the start ("available" in `free -g`).
With less, the experts used most stay on the card or cards and have no copy in RAM. Two cards with 8 GB each make up for about 6 GiB that way
at a context of 8,192, for 3.6 at 131,072 and for 3.0 at 262,144; one card with 8 GB for about 1 at 8,192. Only what is missing beyond that is
read from the SSD. The start says so in a line that begins with "RAM holds".

Measured with an RTX 3070 and an RTX 2070 SUPER, `--gpu-mode split`, a context of 8,192 and a Ryzen 5 3600XT, two runs each (8ae1d9bb0): the
time to the first token of a cold prompt and of turns in a kept chat, and the tokens a second of the 128 written after each.

| RAM lacks | Read from the SSD | Cold, 3,048 tokens | Turn of 134 | Turn of 404 | Turn of 704 |
|---|---|---|---|---|---|
| nothing | nothing | 3,524 ms, 44.7 | 540 ms, 44.0 | 914 ms, 46.0 | 1,170 ms, 49.7 |
| 3 GiB | nothing | 3,532 ms, 42.0 | 564 ms, 42.2 | 922 ms, 43.2 | 1,187 ms, 47.8 |
| 8 GiB | 1.7 GiB | 3,599 ms, 35.4 | 678 ms, 38.6 | 999 ms, 38.2 | 1,241 ms, 43.5 |

The RTX 3070 alone, one run each:

| RAM lacks | Read from the SSD | Cold, 3,048 tokens | Turn of 134 | Turn of 404 | Turn of 704 |
|---|---|---|---|---|---|
| nothing | nothing | 3,560 ms, 35.3 | 740 ms, 34.3 | 1,209 ms, 35.7 | 1,461 ms, 40.6 |
| 3 GiB | 1.9 GiB | 3,931 ms, 31.1 | 900 ms, 32.8 | 1,321 ms, 32.4 | 1,560 ms, 36.8 |
| 8 GiB | 6.5 GiB | 4,980 ms, 25.2 | 1,260 ms, 29.9 | 1,633 ms, 29.3 | 1,878 ms, 34.3 |
| 15 GiB, as on a PC with 32 GB | 14.4 GiB | 5,129 ms, 15.3 | 1,713 ms, 20.8 | 2,434 ms, 20.4 | 2,815 ms, 27.4 |

The rows of 3 and 15 GiB are from c8273170e. A slower SSD makes the lower rows slower.
## Getting the most of little RAM

- Keep the pack on the fastest SSD, never on a hard disk or a network drive. Reading does not wear an SSD
  ([SSD_WEAR.md](SSD_WEAR.md)).
- Close programs that hold RAM before the start: what is free then decides how many experts are held.
- Under WSL2, Linux gets half of the PC's RAM unless `%UserProfile%\.wslconfig` says otherwise (`[wsl2]`, `memory=26GB` on a 32 GB
  PC). The pack belongs in the Linux file system, not under `/mnt/c`.

| Message or symptom | What to change |
|---|---|
| "a context of N tokens takes ..." | `--max-context` as the message says, `--kv int8`, or `--kv-resident 20480` |
| "RAM holds ... of the ... GiB of experts" | the line says how much more free RAM would hold all, or end the reads from the SSD |
| "... GiB come from the SSD for every prompt or turn ..." | less RAM in use elsewhere, a smaller `--max-context`; `--ram-reserve-mib` (default 2048) sets what stays free |
| "only N GiB of RAM stay for everything else, under M GiB" | the start took what `--ram-reserve-mib` allows and less than 4 GiB, or a tenth of the PC's RAM, stays: the line names the reserve that keeps that much, and how many GiB of experts then come from the SSD. The setup writes as reserve what the model leaves free, a tenth of the RAM at most, 2 GiB at least |
| "no expert profile: the experts are placed while the first prompt is read" | information, nothing to repair: there is no file `data/profiles/<name>.prof` for this pack ("no expert profile for NAME" says which name), and the tier moves the busy experts to the cards while it reads the first prompt (Nemotron on a GTX 1080: 64.4 against 64.5 % of the experts found on the card after a first prompt of 200 tokens, with and without a profile). `--expert-profile FILE` gives one |
| "this file system reads the pack through the page cache only" | the pack on a local drive with a file system that allows direct reads |
| another program needs the RAM | `--ram-reserve-mib N`: N MiB stay free. Qwen4-35B-A3B and Flash-Next also have `--resident-budget-gib N`: at most N GiB of experts are page-locked, and `--mmap-experts`: none. The page cache holds others while RAM is free |
| "RAM has no room for experts beside the reserve" | close programs first: every prompt would read all experts from the SSD |
| "page-locking more was refused" | nothing where RAM has room: the experts are read through the page cache, a little slower |
| the desktop stutters while a model is loaded | `--vram-reserve-mib 700`: 300 MiB stay free without it, 700 on Windows and WSL2 |
