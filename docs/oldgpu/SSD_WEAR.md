# SSD wear

What Tegel writes to your drive, and how much of the drive's life that costs. Flash wears from writes. Reading a model,
experts or a lookup table from the SSD, however often, costs practically nothing.

## What writes

| What | When | How much |
|---|---|---|
| Downloading a model | once | the size of the file |
| Converting it to a pack | once | about the size of the file again |
| Saved chats on disk | only with `--conversation-cache-disk-mib`, **off by default** | the next table |
| Session dates, one small file | Muse Glimmer only: at the first answer of a session that has a name | at most about 50 KB (calculated) |
| Swap | when RAM runs out | set by the system, not by Tegel; can be the largest of all |

Apart from that file, decoding and reading prompts write nothing. Chats parked in RAM write nothing either, unless RAM runs short and the system moves them to
swap. A higher locked-memory limit keeps them in RAM (`memlock` in /etc/security/limits.conf, `LimitMEMLOCK=infinity` for a service).

## Saved chats

A chat of at least 8,192 tokens is written at these moments, and at no other:

- after five minutes without a request, the chat that is still loaded (one save for a pause, however many turns came before it);
- when it has to leave RAM: pushed out by newer chats, no room in the RAM budget, or RAM short on the machine;
- when the model goes to sleep (`--idle-sleep`);
- when the server ends or unloads the model.

Each loaded chat is saved once after its last turn, however long the pause. A request that comes during a save from the card
ends it, so nobody waits for the drive; the next pause saves the chat and uses the blocks already written. A save refused for lack
of RAM or disk room is tried again after ten minutes, then twenty, then forty, then every hour.

Switching between chats that fit in RAM writes nothing (measured: Qwen4-35B-A3B on an RTX 3070 with an RTX 2070 SUPER, chats of
11.9K, 9.8K and 28 tokens, six switches, 0 MiB). A crash or a power cut loses what came after the last save: the
next request reads those turns again, once, and a chat that only waited in RAM is read again whole.

Measured with a first save and all its checkpoints, fp16 KV:

| Chat | Qwen4-35B-A3B | Qwen3.8-Flash-Next |
|---|---|---|
| 11.8K tokens | 0.42 GiB | 0.62 GiB |
| 27K tokens | 0.85 GiB | 1.20 GiB |
| 82K tokens | 2.33 GiB | not measured |

That is about 30 KB a token for Qwen4. The K/V is stored in blocks of 4,096 tokens that later saves of the same chat reuse,
so a later save writes the new checkpoints, the running state and the unfinished block only. Measured with Qwen4-35B-A3B on an
RTX 3070 with an RTX 2070 SUPER, on the 27K chat:

| What happens | Written |
|---|---|
| Its first save | 873 MiB |
| A pause of five minutes after a turn of about 500 tokens | 123 to 148 MiB |
| An early message edited, which made 16K of its 28K tokens new, then a pause | 526 MiB |
| A chat leaves RAM that the disk holds as it is | nothing |

With another `--kv`, and for Qwen4 with another block drafter (`--mtp`) or without the one it had, a chat's file does not fit: the chat is
read once more and saved once more, and the old file stays for a server with the old setting until the budget needs its room.

One save covers all turns since the last one, however many there were. Add up your own day from these: first saves, pauses, edits.

### How much the disk keeps

Saving is off until `--conversation-cache-disk-mib` gives it a budget, for example `32768` for 32 GiB; 0, the default, turns it
off again. Earlier versions of a chat stay on the disk, and every save adds what it wrote to the folder. Only when the budget is
used up are chats and versions deleted, the longest unused first. A lower budget therefore frees space at the next start, but it
does **not** lower the amount written.
`POST /v1/cache/clear` empties the folder.

### Where they lie, and who can read them

In `conversations` inside the model's cache folder (`~/.cache/basalt/<model>/conversations`), or in the folder of `--conversation-cache-dir`.
They hold your chats: the tokens as they are, not encrypted. Only your own user can read them (files 0600, folders 0700). To delete them, use
`POST /v1/cache/clear` while the server runs, or delete that folder while it does not.

## What that means for a drive

Makers state endurance as TBW, terabytes written. A common figure for a 1 TB consumer drive is 600 TBW. Small, old and
QLC drives can have much less: look yours up. Calculated, not measured, from the sizes above for Qwen4 and 600 TBW:

| Use a day | Written a day | Time to 600 TB |
|---|---|---|
| 5 new chats of 27K tokens, 30 pauses over five minutes | 9 GB | about 180 years |
| 20 first saves of 27K tokens | 18 GB | about 90 years |
| 100 first saves of 82K tokens | 250 GB | about 6.6 years |
| Agents at work all day: three or four chats of 50K to 200K tokens in turn, more than RAM holds | 220 to 235 GB | 7 years |

The last line is a forecast for Qwen4: one log of two days, in which several agents shared one slot, replayed on these rules, with fp16 K/V and 12 to 17 GB for parked
chats. NemoChonk's K/V is smaller: 93 to 96 GB, 17 years. With room in RAM for the chats in use most of it is not written, and a single chat
writes far less: the first lines.

Drives also write somewhat more inside than they are sent, more so when nearly full.

## Keeping it low

- Prefer RAM for chats you switch between (`--conversation-cache-mib`); the disk is for keeping them over a restart.
- Raise `--conversation-cache-disk-min-tokens` so that only long chats, which are slow to read again, are saved.
- `--conversation-cache-dir` puts them on another drive. A hard disk will do: a chat lies in files of 4,096 tokens each, written and read from
  front to back. Calculated for 150 to 250 MB/s, a chat of 100,000 tokens returns in 4 to 6 s (NemoChonk, fp16 K/V) or 9 to 15 s (Qwen4, fp16), and
  reading it again takes 25 s or more. On a drive that rotates one thread reads instead of eight (`--conversation-cache-disk-readers`).
  None of this has been tried on a hard disk yet.
- Do not let the machine swap: `vmstat 5` shows it in the column `so`. Leave more RAM free, or use a smaller model.
- At its end the server logs how much it wrote since the start. `sudo smartctl -a /dev/nvme0` shows the drive's own total
  (`Data Units Written`) and `Percentage Used`.
