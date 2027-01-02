# The setup

```sh
bin/tegel setup            # questions in the terminal
bin/tegel setup --web      # the same in the browser
```

It takes a PC from the unpacked archive to a running model. Both ways do the same steps. On Windows a double click on `bin\tegel.exe` opens the
browser, as long as there is no `basalt_config.json` in Tegel's folder; with one, it starts Tegel. Nobody has tried this on Windows yet.

## The steps

1. **This PC.** `tegel doctor` checks the driver, the card and Python. If one of them is missing, setup says how to get it and stops.
2. **Model and size.** What is in the models folder already comes first, under "On this PC". It needs no download, and choosing it leads
   straight to step 5, or to step 3 if it has a drafter or can read pictures. A `.basalt` file you made yourself is listed too, if its model family is one that setup knows. Below that, each
   model comes in one or more sizes, called quants, with the Hugging Face account that made the file. Each size shows its download, what it
   takes of this PC's VRAM and RAM for a chat of up to 128K tokens, and whether it fits. [Which one is recommended](#which-size-is-recommended).
   A model that Tegel cannot run on your cards is not in the list. A model that still owes a test stands behind all the others that
   run, and its line says which: now [Qwen3.6-35B-A3B](oldgpu/QWEN36_35B.md#ud-iq3_xxs), not measured in chats past 6,000 tokens.
3. **What it is for,** only for a model with a drafter: coding, chat, writing stories or a mix. The answer sets whether the
   [drafter](#the-drafter) is recommended; the next question lets you change that. For Qwen4-35B-A3B and Qwen3.8-Flash-Next this step
   also asks whether the model is to read [pictures](#pictures).
4. **Download and conversion.** The files come from Hugging Face, at a fixed version, and are checked by their SHA-256. Tegel then makes its own
   `.basalt` file from them and compares the two. After that it offers to delete the downloads; without a yes they stay. Until the comparison
   has passed, the file is called `NAME.basalt.unchecked`. If you stop setup before that, the next start compares it when you choose the model.
5. **Settings.** Three choices, and a fourth to set the values yourself. *Recommended* gives a chat up to 128K tokens (131,072), *Longer
   context* up to 256K (262,144) where the model and the memory allow it. *Leave room for other programs* keeps the 128K, but leaves 1 GB of
   each card free where it can, and unloads the model after 10 minutes without a question. By hand you can change the context, the cards,
   the memory left free, the port and, for Inkling 2 Mini, NemoChonk Nano and Qwen4-35B-A3B without pictures, how many chats write at the same time, up to 4, with Inkling up to 8
   ([Inkling 2 Mini](oldgpu/INKLING2_KV.md#several-chats-at-once), [NemoChonk](models/mistral5.md#on-rtx-20-and-rtx-30-cards),
   [Qwen4](models/qwen4-35b-a3b.md#several-chats-at-once-on-gtx-10-to-rtx-30-cards): `max-running`). More than one was run with chats
   up to 32K only, with NemoChonk only two at a time on two 8 GB cards, and with Inkling more than four only on one card. The settings are written to `basalt_config.json`. A file that is there already is never replaced without
   asking, and the old one is kept beside it.
6. **Start.** Setup shows the command to start Tegel later, and starts it now if you like. Before that it offers to [tune](#tune), where there
   is something to tune; Enter alone means later. The page only shows the command for it. Tune asks before it keeps a setting that
   [rounds more](#settings-that-round-more).

You can stop at any time. What is downloaded stays, and the next setup goes on from there. In the browser, closing the page stops nothing;
setup ends by itself after ten minutes without a page and without work.

## Which size is recommended

A 4-bit file (IQ4, Q4), the smallest of them, if it fits this PC with a chat of 128K tokens and leaves 2 GB of RAM free. If it does not, a
3-bit file that fits. A larger file is never recommended, but it stays in the list with its numbers. Fewer
of its experts fit in VRAM, so it writes slower.

A file under 3 bits, such as UD-IQ1_S of Qwen4, is never recommended: it is clearly less accurate. Where no larger file fits well, setup
selects the smallest one of 3 bits or more that starts, without recommending it, and says how much of it is read from the SSD. Only where
none of those starts does it select the smaller one. If a larger one would start and only the disk has no room for it, setup says so and asks
before it takes the smaller one.

For Qwen4-35B-A3B that means (calculated for a chat of 128K tokens, with 13 of 16 GB of RAM free, 20.5 of 24, or 27 of 32):

| VRAM | 16 GB of RAM | 24 GB of RAM | 32 GB of RAM or more |
|---|---|---|---|
| 6 GB | UD-IQ3_XXS, 5.1 GB read from the SSD | UD-IQ3_XXS, recommended | UD-IQ4_XS, recommended |
| 8 GB | UD-IQ3_XXS, 3.3 GB read from the SSD | UD-IQ4_XS, recommended | UD-IQ4_XS, recommended |
| 10 GB | UD-IQ3_XXS, 1.2 GB read from the SSD | UD-IQ4_XS, recommended | UD-IQ4_XS, recommended |
| 12 GB | UD-IQ3_XXS, recommended | UD-IQ4_XS, recommended | UD-IQ4_XS, recommended |
| 16 GB, or two cards of 8 GB | UD-IQ4_XS, recommended | UD-IQ4_XS, recommended | UD-IQ4_XS, recommended |

How fast UD-IQ3_XXS writes while it reads from the SSD has not been measured.

Setup recommends a smaller file before a shorter context: the instructions and tools of a coding agent alone can fill much of 32K.
If a file fits only with a shorter one, of 8K at least, it stands under "Not recommended on this PC" with the longest chat that does fit. It can be
chosen; setup then asks once and sets that limit.

## What a size takes

The numbers are calculated from the sizes of the model's parts, for a chat of 128K tokens, or for the model's longest one if that is shorter:

- **VRAM:** the model without its experts, the conversation, and the program's buffers; with two cards, on both together. VRAM beyond
  that holds experts, and RAM then needs less. If the conversation of Qwen4-35B-A3B or Qwen3.8-Flash-Next does not fit, [it lies in RAM](oldgpu/LONG_CONTEXT.md), and the numbers show it there.
  Setup also puts it there (`kv-resident`) where it would fit but leave no VRAM for experts, and RAM has room for both, as with 6 GB of VRAM.
- **RAM:** the experts that are not in VRAM, and 4 GB beside them: 2 GB for the program and 2 GB that it leaves free. It is compared with what
  is free now, so closing other programs can change the answer.
- **Slower: ... read from the SSD:** the experts do not all fit in RAM, and the missing ones are read when they are needed.
- **Slower: ... leaves no room for experts:** a chat that fills `max-context` takes the VRAM that would hold them, and the CPU computes them.
  In [Inkling 2 Mini](oldgpu/INKLING2_KV.md#kv) the chat grows into that VRAM, so a short one still has them.
- **Slower: ... run from RAM:** a model without experts does not fit in VRAM, and a part of its layers is computed from RAM.
- **Very slow here:** more than a third of such a model runs from RAM. Setup advises against it, names a model that fits, and sets it up if you
  say so. The speed stands there if it was measured on such a card: Muse Glimmer 1.5 GSQ-RCO-IQ3_S on a GTX 1080 wrote 3.1 to 3.7 tok/s and read
  149 to 172 (prompts of 2,048 and 8,192 tokens, 64 written, `max-context` 16,896, with and without its drafter, one run each, 28 December 2026,
  commit ec3e3d813). With a longer `max-context` more of it lies in RAM. Where chats of 36K tokens or more leave all of the
  model in VRAM, "Faster, shorter chats" is a choice in the settings, with the longest such chat. Qwen3.8-27B UD-IQ3_XXS on an
  RTX 3070 with an RTX 2070 SUPER gets 40K that way, and answered a prompt of 37,318 tokens right (one run, commit 73f167e31).
- **Not recommended: ... does not fit, ... does:** the file runs only with chats of up to the second length, and the numbers are for that one.
- **Does not fit:** even that is not enough, and the size cannot be chosen. About 0.6 GB of each card count as taken by the driver and a desktop.

- **This is close to the limit: the start will tell for certain:** setup's own sum leaves less than 5 % of the memory.

This is setup's sum, from the files' sizes. When the pack is made, setup asks the program itself, with the function that its start uses
(`--gpu-plan`): settings that would not start are not offered, and the chat gets the longest length that does. Values you set yourself are
asked about too. If they fit only once other programs give back the cards' memory, setup says how much. So far only Nemotron Cascade 3 has
such an answer on cards before RTX 40; for the other models setup's sum stands.

Qwen4-35B-A3B also has an n-gram table that stays in the file: 11 GB in the sizes up to UD-Q4_K_XL, 20 GB in UD-Q6_K and Q8_0. A token waits for its
rows unless RAM has kept them, so RAM beyond the shown number still helps.

[What each model needs](oldgpu/MEMORY.md) has more on this.

## The drafter

A drafter is a small extra model that proposes the next words. The model checks each of them, so its answers stay the same and only the speed
changes. What setup shows was measured with the same prompts with and without it. It is recommended for the uses that got faster, and off for
those that did not. For Qwen4-35B-A3B it is a file of its own. Setup names its repository and licence, downloads 0.8 GB, makes a file of 0.4 GB
from it and sets it as `mtp`. It takes about 0.2 GB of the card. Muse Glimmer and Qwen3.8-27B have theirs in the model's file, and `spec` turns it on or off.

For Qwen4-35B-A3B these are the figures behind it, in tokens written a second without / with the drafter. Both have lookup on, which repeats
text from the chat and is on by default. The RTX cards are in one PC, the GTX 1080 in another. Two starts each, 256 tokens written (400 with
tools), `max-context` 131072 on one card and 262144 on two:

| Text | GTX 1080 | RTX 2070 SUPER | RTX 3070 | both RTX |
|---|---|---|---|---|
| A question on code, 4,151 new tokens in a chat of 17,492 | 47 / 54 | 76 / 94 | 84 / 111 | 99 / 126 |
| A coding assistant with tools explains a file, 1,913 new tokens | not measured | not measured | not measured | 103 / 130 |
| A coding assistant with tools writes a file, 2,937 new tokens | not measured | not measured | not measured | 108 / 129 |
| A chat question, about 340 new tokens in the same chat | 45 / 49 | 78 / 84 | 83 / 99 | 96 / 108 |
| A story, about 320 new tokens in the same chat | 47 / 46 | 80 / 82 | 86 / 92 | 97 / 98 |

This is UD-IQ4_XS with K/V in fp16, 28 December 2026, commit 6ef65dda2, on the GTX 1080 commit 42d5c6c1b. There the drafter costs a story
2 %, so setup leaves it off for stories on a GTX 10 card.

## Pictures

Qwen4-35B-A3B and Qwen3.8-Flash-Next can read pictures that you send them. Setup asks whether you want that; Enter alone means no. For a yes it
downloads one more file of 0.9 GB, the BF16 `mmproj` of the model's repository, adds it to the model's own file and sets `vision` to `dynamic`.
Nothing else in that file changes. If the model's file in the models folder is a symbolic link, the file it points to is the one that changes:
the question says so and names it. If the step is cut off, setup puts the file back as it was, at the latest the next time you set this model up.

The added part stays in RAM. It takes card memory only while a picture is read: the experts lend it about 215 MiB for a picture of 256 tokens,
340 MiB for one of 1,024 and 832 MiB for one of 3,995; the largest has 4,096. The last was measured with Qwen4 only. [Pictures](oldgpu/PICTURES.md)
has the times, what was tested, and the command to do it by hand.

For a model you have already, start setup again and choose it under "On this PC". To turn it off, take `vision` out of the settings file.
A chat kept on disk is read again from the start after such a change.

## Tune

```sh
bin/tegel tune                 # the model in basalt_config.json; with several, add its alias
bin/tegel tune --for coding    # the answer to its question: coding, chat, stories or mix
bin/tegel tune --full          # everything there is to try, with longer chats and without the time limit
bin/tegel tune --undo          # the settings from before it
bin/tegel tune --allow-rounding    # keep what rounds more and is faster, without the question
```

The engine sets most things by itself at each start. Tune measures what it does not, or what it can only calculate. It first lists what it
will try, with the rest in one line (with `--full` also why), and tries it in this order:

| Setting | Choices | Tried where |
|---|---|---|
| Cards (`gpu`, `gpu-mode`) | one or both | the PC has two, and one alone holds as much of the model in memory |
| First card (`gpu`) | either | two different cards are used |
| Drafting (`mtp`, `spec`, `suffix-draft`) | the drafter, repeats from the chat, both or none | the model has one of them, and the drafter's file is there |
| Second card (`gpu-mode`) | a part of the layers, or experts only | the model can do both: NemoChonk and Inkling |
| Layer cut (`gpu-share`) | where the engine puts it, or 2 layers to either side; if one is faster, 2 more that way | two cards share the layers |
| CPU threads (`pool-workers`) | all cores, the performance cores, the cores of one die of 6 or more | the CPU computes a part of the model, and its cores are not alike |
| N-gram table (`ple-io`) | on the drive or in RAM | Qwen4-35B-A3B and Flash-Next on Linux, with RAM to spare for the whole table |
| Long chats (`kv-resident`) | the chat in VRAM, or in RAM with more experts in VRAM | only with `--full`, for coding and a mix, where VRAM can hold the chat |

It starts the model on a free port with each choice and times whole turns, in the order A B B A. A choice that is slower at its first run, or
that changes nothing on this PC, is not run again.

- **Coding and a mix:** a question with about 4,000 new tokens in a chat of about 16,000. With `--full` it is 12,000 new tokens in a chat of
  60,000, which is what agents send most. For a mix it is one turn each of code, chat and story, and the last two bring about 300 tokens.
- **Chat and stories:** the next turn of about 300 tokens in a chat of about 4,000, which is what a chat mostly consists of, and a new
  chat of about 2,000 tokens.
- **The four settings about cards:** the first reading of the kept chat counts in the turn too, read anew by every start: 16,000 tokens
  for coding and a mix (60,000 with `--full`), 4,000 for chat and stories. Two cards can read a short prompt slower than one of them
  and a long one or a next turn faster ([measured](oldgpu/SPEED.md) on an unequal pair).
- It writes 256 tokens after each, fewer on a slow PC, and 480 with `--full`.
- **N-gram table:** each start first reads about 30,000 tokens of other text, so that the system's page cache holds what earlier chats leave
  there. The result says how much RAM the table keeps.

A setting changes only if both of its runs were faster than both of the other's, by at least 3 % and by more than twice what the runs
of one choice differ. Otherwise the present one stays. The time of the whole turn decides; the result shows reading and writing apart. None of
the settings above changes the model or its precision. With other cards an answer can still get other words, since not every kind of card rounds alike.

### Settings that round more

Some options of the engine are faster on one card and not on another, and change what the model writes a little. Tune measures them last,
in the same way, on the settings that won. Tune never switches one on by itself:

| Setting | Choices | Tried where |
|---|---|---|
| Output matrix (`head-shortlist`) | every word scored, or an estimate first and the exact score of the likeliest only | Qwen4-35B-A3B with an output matrix in Q6_K |

- The options that a model's defaults already contain are not tried: Qwen4-35B-A3B rounds a long prompt's attention once on RTX cards
  (`prompt-attention`, [figures](oldgpu/PROMPT_ATTENTION.md)) and a written token's inputs to 16 bits on RTX 30 cards (`row-inputs`). A value
  that your settings name stays as it is. Tune asked about the first one before 0.16.0. A "no" from then is not in the settings: to keep
  two roundings, set `"prompt-attention": "accurate"`.
- Where one is clearly faster, tune shows the turn with reading and writing apart, says in a sentence what the model's accuracy test found,
  and asks. Enter alone keeps the exact form; `?` shows the figures below.
- Without a terminal, as in a script, it only reports. `--allow-rounding` is the yes in advance. The answer stands in `basalt_config.tune.json`.
- The server says which are in force, defaults too (`rounding` in `/v1/status`). If it does not name the one that is tried, that one is dropped.
- A model has such a setting only with an accuracy test that passed on chats (`rounding` in `data/setup-models.toml`). With a file of
  another size or maker the speed is still measured on your file, and tune says that the accuracy was measured with another.

What the tests measured, Qwen4-35B-A3B `UD-IQ4_XS`: the option minus the exact form, both against FP32 arithmetic (the conversations of the second table against the BF16 model), bound at 95 % on one side (limits: KLD +0.002, best token -0.3 points):

| One rounding, on | KLD | at most | best token, points | at least |
|---|---:|---:|---:|---:|
| 136 conversations | -0.0004 | +0.0004 | +0.08 | -0.10 |
| 9 texts at 16,000 tokens | -0.0015 | +0.0005 | +0.01 | -0.16 |
| 9 texts at 32,000 tokens | -0.0008 | +0.0006 | +0.16 | -0.21 |
| 8 texts at 60,000 tokens | +0.0016 | **+0.0030** | -0.04 | **-0.38** |

This was measured with written rows in FP32. With the 16-bit rows of RTX 30 cards the bounds of the best token at 16,000 and 32,000
tokens are -0.33 and -0.42. So on long texts a small loss is not ruled out ([how it was measured](precision/qwen4-35b-a3b.md)). If you work with contexts far beyond
32,000 tokens, you can set `"prompt-attention": "accurate"`.

| Inputs in 16 bits, on | KLD | at most | best token, points | at least |
|---|---:|---:|---:|---:|
| 136 conversations | -0.0003 | +0.0001 | +0.01 | -0.04 |
| 9 texts at 16,000 tokens | +0.0004 | +0.0009 | +0.03 | -0.06 |
| 9 texts at 32,000 tokens | -0.0000 | +0.0000 | +0.17 | +0.05 |
| 8 texts at 60,000 tokens | -0.0017 | +0.0010 | +0.05 | -0.02 |

All four are inside the limits ([more](oldgpu/TECHNIQUES.md#46-written-tokens-with-inputs-in-16-bits)). The likeliest words only: in the
17,408 positions of 136 conversations none of the 20 likeliest tokens was missed with the margin of 4. A miss in fewer than one
position of 5,800 would not have shown; KLD was not measured ([more](oldgpu/TECHNIQUES.md#34-an-estimate-before-the-output-matrix)).

Choices inside the kernels that keep every bit (how a card queues its work, which cores multiply) are not tune's: the engine makes them itself.

An example: Qwen4-35B-A3B UD-IQ4_XS with its drafter on a GTX 1080, `max-context` 131072, K/V in fp16. The turn is the one for coding, 4,000 new
tokens in a chat of 16,000 and 256 written. One PC, two runs, lookup alone one run, 28 December 2026:

| Drafting | reading | writing | the turn |
|---|---|---|---|
| The drafter and repeats from the chat (lookup) | 5.1 s | 4.4 to 4.6 s | 9.5 to 9.7 s |
| The drafter alone | 5.1 s | 4.4 to 4.5 s | 9.6 s |
| Repeats from the chat alone | 5.0 s | 5.5 s | 10.6 s |

Nothing was changed: the first two are too close to decide, and the third was slower at its first run.

The same turn on an RTX 3070 with an RTX 2070 SUPER, the layers on both, in the 5 minutes that tune takes by itself (28 December 2026, commit
b9f7a174d). Each value is one run, those of the cards' order and of the first line two:

| Choice | reading | writing | the turn |
|---|---|---|---|
| As setup wrote it: both cards, RTX 3070 first, 23 of 40 layers there, drafter and lookup | 1.47 to 1.49 s | 1.81 to 1.82 s | 3.29 to 3.30 s |
| RTX 3070 alone | 1.57 s | 2.13 s | 3.70 s |
| RTX 2070 SUPER first | 1.48 s | 1.79 to 1.80 s | 3.27 to 3.28 s |
| Lookup alone | 1.45 s | 2.44 s | 3.89 s |
| Drafter alone | 1.48 s | 1.83 s | 3.30 s |
| 25 of 40 layers on the first card | 1.52 s | 1.80 s | 3.32 s |

Nothing was changed: two were slower and the others too close to decide. 21 layers and the n-gram table in RAM were not reached.

After the first start tune says for which settings 5 minutes are enough on this PC. If a start is so slow that they would not decide even
one, it takes the time for the first. The cards must be free: if another program holds 0.5 GB or more of a card that
would be measured, tune names it, leaves it alone and measures nothing. A choice whose server does not start, or fails in a question, loses. Ctrl+C
stops it and changes nothing. The old settings file stays beside the new one under another name; comments in it are not in the new one. The numbers, with date, version and model, are
in `basalt_config.tune.json`. They are for this PC only. `--undo` does nothing if the settings were changed after the tune.

## Chats on disk

Tegel keeps chats in RAM. For a model whose runtime was seen to restore a chat after a restart, setup also offers to keep them on a drive.
It is off unless you turn it on, and setup says first what it costs:

- what is written on a day for this model: with two chats of 100,000 tokens, and with agents at work all day. Both are calculated, the
  second one from two days of one user's log
- for every drive with enough free room: its kind (NVMe SSD, SATA SSD, hard disk, USB drive), how long a chat of 100,000 tokens takes to
  come back at the usual speed of such a drive, and how many years of such writing an SSD of this size is rated for. Makers of common
  ones rate them for 600 TB for each TB; your drive's own figure is on its data sheet
- a chat of less than 8,192 tokens is not saved: after a restart it is read again
- the files hold the chats, not encrypted. On Linux only your account can read them, on Windows only below your user folder. For another
  folder there, and for a drive with a Windows file system on Linux, setup says that other accounts of the PC may be able to

If RAM is often short, more RAM is the best answer: a chat in RAM writes nothing. After that comes a hard disk that is already there, then a
second SSD. The terminal takes any folder; for another one than the page shows, set `conversation-cache-dir` in the settings file.

To turn it off again, take `conversation-cache-disk-mib` out of the settings file. The files stay: delete the folder while Tegel is not running.
[SSD wear](oldgpu/SSD_WEAR.md) says what is written and when.

## A newer version of a file you have

Setup names each file by its version on Hugging Face and its checksum. When the list moves to a newer version, the pack you have stays as it is,
is shown first under its own name with "On this PC", and works as before. Setup neither replaces nor deletes it. The newer one gets a name of its own.

On 28 December 2026 Unsloth replaced eleven sizes of Qwen4-35B-A3B with files made by "Unsloth Dynamic v3.5". Of the six sizes that setup
offers this changed four. How often each picks the same next token as the full-precision model was measured on
[136 conversations](oldgpu/TENSOR_TYPES.md#choosing-a-pack):

- UD-IQ1_S is the new file, `...-UD-IQ1_S-v3.5.basalt`: 85.9 %. It is 0.6 GB larger than the one before, and in 20 of its 40 layers the
  experts' gate rows are in another type than their up rows.
- UD-IQ3_XXS and UD-Q4_K_XL are the new files: 93.9 % and 95.7 %. Setup did not offer the ones before.
- UD-Q6_K is the new file, `...-UD-Q6_K-v3.5.basalt`, with the same tensor types and the same size as before. It has not been measured.

UD-IQ4_XS (94.8 %) and Q8_0 (not measured) are the same files as before.

## Another model from Hugging Face

The last choice takes a link to a repository with GGUF files, a link to one of its files, or `owner/repository`. It works only for the model
families in [the README's tables](../README.md#models-on-old-cards), also for other versions and sizes of them.

- After you pick a size, setup reads only the beginning of the files, up to 40 MB each, and the converter judges by it whether Tegel can use
  them on your card. If not, it says why, and nothing large is downloaded.
- If it can, setup shows how large Tegel's own file gets, what the size takes and whether it fits, and asks before it downloads. Until then
  the need is estimated from the file sizes alone, so a size with a calculated need is recommended before the others.
- The context is 128K here too, or the longest one that the file names, if that is shorter.
- A few checks need the values in the file, so in rare cases the conversion still refuses it after the download.
- Drafters and image parts in the repository are left out. BF16 and F32 files are listed only if there is nothing else, or by a link to
  the file.
- Repositories that are private or ask for a login do not work here: [by hand](install.md#by-hand).

## Where things are

| Option | Default | Holds |
|---|---|---|
| `--models-dir DIR` | `models` in Tegel's folder | the downloads and the `.basalt` files; take another disk with this |
| `--config FILE` | `basalt_config.json` in Tegel's folder | the settings, see [configuration](configuration/index.md) |

The page of `--web` can be opened only on this PC, and other websites cannot use it.

## Start it later

`bin/tegel open` starts Tegel with the settings in its folder and opens the browser; without settings it opens the setup. For an entry in the
menu of a Linux desktop, run this once in Tegel's folder, and again after moving it:

```sh
sed "s|@DIR@|$PWD|" data/tegel.desktop > ~/.local/share/applications/tegel.desktop
```
