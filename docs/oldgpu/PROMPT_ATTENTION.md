# `--prompt-attention`: how a long prompt's attention rounds

For old-GPU builds on RTX 20 and RTX 30 cards. When the engine reads a long part of a prompt (more than 64 tokens at once), the
attention's products run on the cards' FP16 tensor cores. FP16 holds 11 bits of a value, so queries and softmax weights must be
rounded, and there are two ways to do it:

- **`accurate`**: each value as two FP16 terms, the value and what its rounding left, and a product for each. The sums
  are FP32. The result is within FP32's own error of the unrounded sums.
- **`fast`**: each value rounded to FP16 once. Fewer products, so a long prompt is read sooner, and the output changes a little.

**`auto`**, the default, is the model's own choice: `fast` for Qwen4-35B-A3B (since Tegel 0.16.0; before that it was `accurate`), and
`accurate` for Gemma 4 and Qwen3.8-Flash-Next. On these cards a form that you name is always taken, or refused where
the model lacks it.

Rows the model writes, and prompt parts of up to 64 tokens, do not depend on the flag. On GTX cards, and on RTX cards that run
beside one, the attention is FP32 and the flag changes nothing. Where `fast` is in force, by default too, the engine's log says so at
the start, and `rounding` in `/v1/status`, in `/benchinfo` and in a benchmark's result names `prompt-attention`. A chat that
Qwen4-35B-A3B stored on disk with one form is not read with the other: its next message reads the whole chat again, once.
That holds for its chats from before 0.16.0 too, unless the server runs with `accurate`. Chats from GTX cards are read as before.

A figure below is measured on the card named. Where a figure is missing, it has not been measured yet.

## Qwen4-35B-A3B

`fast` is the default where every card of the run is an RTX 20 or RTX 30. It reads sooner. In our tests nothing was lost on
136 conversations; at 16,000 and 32,000 tokens no loss was proven, but a small one is not ruled out, and at 60,000 tokens it is outside our limits. If you work with contexts far beyond 32,000 tokens, you
can choose `accurate`: `--prompt-attention accurate`, or `"prompt-attention": "accurate"` in `basalt_config.json`.
If you answered no to one rounding in `tegel tune` before 0.16.0, set it too: that answer is not in the settings. The accuracy below was
measured with `--kv fp16`, and that of `--kv int8` with two terms; `fast` and `--kv int8` together have not been measured.

| | `accurate` | `fast` (default) |
| --- | --- | --- |
| Off the FP32 sums (kernel test) | within 2e-5 | one FP16 rounding |
| Reading 8,192 tokens, RTX 3060 12 GB at 100 W, UD-IQ4_XS | 2,360 tok/s | 2,415 tok/s (+2.3 %) |
| Reading 16,384 tokens, same card | 2,248 tok/s | 2,317 tok/s (+3.1 %) |
| Reading 8,192 tokens, RTX 3070 at 220 W on PCIe 4.0 x8, UD-IQ4_XS | 3,958 and 3,908 tok/s | 4,091 and 4,102 tok/s (+4.1 %) |
| Reading 16,384 tokens, same card | 3,779 and 3,769 tok/s | 3,949 and 3,953 tok/s (+4.7 %) |
| Reading 4,115 new tokens after 17,490 kept, RTX 2070, in a served chat | 2.09 s | 1.99 s (5 % faster) |
| Accuracy against the exact arithmetic | the reference | inside the limits on 136 conversations; at 16,000 and 32,000 tokens inside them with written rows in FP32, and with 16-bit rows (the default on RTX 30) KLD inside and the best token at least -0.33 and -0.42 points for a limit of -0.30; outside at 60,000 (KLD +0.0016, at most +0.0030 for a limit of +0.0020; best token -0.04 points, at least -0.38 for a limit of -0.30) |

The RTX 3070's values are one start each in the order `accurate`, `fast`, `fast`, `accurate`, 16-bit K/V. The 128 tokens written
after each prompt differed too, although the flag does not touch single tokens: 75.9 and 77.4 tok/s against 78.7 and 78.5 after
8,192 tokens (+2.6 %), 82.2 and 82.5 against 80.3 and 80.4 after 16,384 (-2.4 %). After 16,384 tokens the experts that the prompt
left on the card explain the direction: the written tokens found 88.8 and 88.5 % of their experts there with `accurate`, 86.0 and
85.9 % with `fast`. After 8,192 tokens they do not (85.0 and 85.6 % against 84.0 and 83.9 %, yet `fast` wrote faster): unexplained.

The RTX 2070's values are from `tegel tune`, nine starts with `fast` and each about 5 % faster than the starts beside it. On that
PC the first one or two starts after a pause, and all starts of a period in which another program held 50 to 100 MiB of the card,
read about 6 % slower with either setting (2.21 to 2.23 s). The cause is not known.

Details and the table of every depth: [precision](../precision/qwen4-35b-a3b.md). Qwen3.8-Flash-Next refuses `fast`.

## Gemma 4 26B A4B

`accurate` is the default (`auto`). `fast` gains more here than on Qwen4, and it missed one of the two limits on long prompts, by
the width of the measurement and not by a measured loss; so it is worth trying where prompts are long.

| | `accurate` | `fast` |
| --- | --- | --- |
| Off the exact sums (kernel test, RTX 2070 SUPER and RTX A4000, largest error over 15 layer shapes) | 0.004 % of the largest value | 0.51 % |
| A full layer's attention, 512 rows over 8,192 keys, RTX 3070 | 10.9 ms (13.2 before 2e0b9527d) | 5.3 ms |
| the same, RTX A4000 | 12.2 ms, before 2e0b9527d | 5.3 ms |
| the same, RTX 2070 | 22.6 ms | 12.3 ms |
| A window layer's attention, 512 rows, RTX 3070 / RTX 2070 | 0.59 / 0.86 ms | 0.39 / 0.61 ms |
| Reading 2,048 tokens, RTX 3070 8 GB at 220 W, UD-IQ2_XXS, both before 2e0b9527d | 3,564 and 3,556 tok/s | 3,797 and 3,777 tok/s (+6 %) |
| Reading 8,192 tokens, same card and version | 3,071 and 3,063 tok/s | 3,604 and 3,585 tok/s (+17 %) |
| Reading 2,048 tokens, RTX 2070 8 GB at 175 W, UD-IQ2_XXS | 2,058 and 2,058 tok/s | 2,161 and 2,142 tok/s (+5 %) |
| Reading 8,192 tokens, same card | 1,783 and 1,782 tok/s | 2,007 and 2,002 tok/s (+12 %) |
| Reading 2,048 / 8,192 / 16,384 tokens, RTX A4000, UD-IQ2_XXS | not measured yet | 3,102 / 2,976 / 2,734 tok/s |
| Accuracy against the FP32 attention, 120 short conversations | KLD +0.0002, at most +0.0014; best token 0.00 points, at least -0.19: inside | KLD -0.0005, at most +0.0006; best token +0.12 points, at least -0.06: inside |
| Accuracy against the FP32 attention, 39 conversations of 8,000 and 16,000 tokens | KLD -0.0003, at most +0.0006; best token +0.20 points, at least -0.14: inside | KLD -0.0002, at most +0.0008: inside; best token -0.04 points, at least -0.40: outside |

The limits are a KLD of at most +0.002 and a best token of at least -0.3 points, each at the 95 % bound, against the same
engine with FP32 attention everywhere. All three are scored on llama.cpp's output for the same text (b13708, and b13759 for 23
of the 39 long conversations, both on CUDA). With 39 conversations the bound of the best token lies 0.36 points under the
measured difference, so `fast` would have needed a gain of 0.06 points to pass; what it shows is no loss that could be measured,
and no proof that there is none.

The price of `accurate` sits in the model's five full layers, whose heads have 512 values, and it grows with the prompt: with
two terms a value the kernel has twice the products, and on an RTX 30 card a block holds half as many queries. Since 2e0b9527d
those cards have a block plan of their own for it, with the same bits ([technique 44](TECHNIQUES.md#44-one-attention-kernel-on-tensor-cores-for-wide-heads-written-rows-in-two-terms)),
so `fast` should gain less there than the +6 and +17 % of the table (concluded from the kernels' times, reads not measured again). An RTX 20 card
has less memory a block; there a block keeps its queries in the place of its output and holds 64 of them in either form, which
brought `accurate` on the RTX 2070 from 1,893 to 2,058 tok/s at 2,048 tokens and from 1,383 to 1,783 at 8,192, with the same
bits. Both cards' speeds are two starts a form, in the order `accurate`, `fast`, `fast`, `accurate`; 16-bit K/V, no drafts, each
prompt read cold. Both PCs hold a little more than half of the experts on the card. The tokens written after a prompt cost the
same with either form (11.3 and 12.0 ms on the RTX 3070, 12.5 and 13.4 ms on the RTX 2070), and they do not depend on the flag:
written rows have a form of their own on the tensor cores, which stayed inside both limits on the short and on the long
conversations (KLD at most +0.0002, best token at least -0.21 points).

For comparison, llama.cpp b13759 read the same prompts on the RTX A4000 at 2,382 / 2,548 / 2,444 tok/s.

## Other models

Muse Glimmer 1.5 does not take this flag: its prompt rows keep their own kernel. Its written rows have a flag of their own,
`--written-attention` ([configuration](../configuration/index.md)). No other model has the two forms.
