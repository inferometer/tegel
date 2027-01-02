# Configuration reference

Every setting: server options, engine flags, and the sampling fields. Effects on speed and precision: [running](../running.md),
[precision](../precision/index.md).

- [How settings are given](#how-settings-are-given) · [Automatic settings](#automatic-settings) · [Server](#server) · [Model and GPUs](#model-and-gpus)
- [Context and KV](#context-and-kv-cache) · [Expert cache](#expert-cache-and-memory) · [Prompt](#prompt-processing) · [Drafting](#drafting)
- [Slots](#slots) · [Conversation cache](#conversation-cache) · [Vision](#vision) · [Control vectors](#control-vectors)
- Pages: [models and the router](models.md), [sampling](sampling.md), [adaptive tier](adaptive.md), [examples](examples.md), [checking a config file](config-check.md), [doctor's JSON report](doctor-json.md), [diagnostics](diagnostics.md) (diagnostic and measurement flags, `basalt-bench`, `basalt-plan`, environment variables)

## How settings are given

```sh
bin/tegel serve --config basalt_config.json [options]
bin/tegel serve MODEL.basalt [--python PY] [options]
```

- **Server options** (the Python server): model, address, port, slots, vision, logging. `--name value` on the command line.
- **Engine flags** (`bin/tegel --help`): context, KV, expert cache, prefill, speculation. Given like any flag; the server passes them
  on in order and asks the engine which it accepts.

A config file is one JSON object. Outside a quoted string, `//` starts a comment that runs to the end of the line.
`models` lists the models; `engine` applies to every model that takes it; `server` is shared:

```json
{ "version": 2, "models": [{ "model": "model.basalt", "kv": "int8" }],
  "engine": { "resident-experts": true }, "server": { "port": 8080 } }
```

- Where a setting goes in a config file: `server` is the `server` block; `entry or engine` is a model entry or the top-level
  `engine` block, which sets it for every model whose entry does not set its own; `entry only` is a model entry only.
- **Flash-Next** in the rows below names the `qwen4exp` engine, which also runs Qwen4-35B-A3B: a row for Flash-Next applies to both unless it names a value for one.
- Keys are flag names without dashes. Switches are `true`. A repeatable option (`allowed-host`, `cors-origin`, `image-url-host`,
  `image-dir`) takes a list. The paths of `model` and `mtp` are relative to the file.
- A model's runtime for cards before RTX 40 does not read every flag that the model takes. The start then says `--X has no effect on this card`.
- Numbers are strict. An integer flag or config value takes a whole number only: `8k`, `1e9`, `0x10` and `32768.0` are refused
  with `--X needs an integer within range`. A real-valued flag refuses `nan` and `inf`.
- [`basalt_config.schema.json`](basalt_config.schema.json) is the file's JSON Schema: the keys of each block and the type of each
  value, for an editor's completion and checks. The server's own checks of a value stay the server's.
- A row that names its models (Flash-Next only, DeepSeek only, ...) stops the start in a model entry or on the command line of another model; in the top-level `engine` it is left out for that model, with a start line ([checks at start](models.md#checks-at-start)).
- Precedence: command line, then config file, then defaults; `--model` and `--alias` do not go with `--config` (its entries name the models).
  A wrong block or an unknown name stops the start. `api-key` and `api-key-file` cannot be in a file.
- The defaults are the fastest settings that need no knowledge of the machine. The keys that change output or memory (8,192 context,
  fp16 KV) are kept for you to set.

## Automatic settings

When left out, the engine picks `peer-exclusive`, `resident` (`resident-budget-gib`), `pool-affinity` and `pool-workers`. A given value
always wins. It prints one `[server] auto` line, where `ram-experts` is the `resident` amount (the experts held in RAM, not the whole model):

| Setting | Rule |
| --- | --- |
| `peer-exclusive` | Flash-Next only. On only with a peer card, when the full expert set does not fit in free RAM but the set without the peer's share does |
| `resident` | Flash-Next only. Free RAM above the safety floor, capped at the experts the GPUs do not hold. On Windows and WSL2, when the copy is page-locked, its whole arena (the experts, the adaptive swaps' free places and the prompt path's lend region) is also capped at 45% of the machine's total RAM: the cap packs the hottest experts first, and keeps the lend region when the cap holds the whole set and the experts run on one card (a peer start pins the experts and places alone) |
| `pool-affinity` | `auto` |
| `pool-workers` | physical cores minus the host thread; on hybrid CPUs, P-cores minus one plus the E-cores (low-power E-cores take no worker where the Linux kernel lists them), and the first decode windows measure that count against the one with half the E-cores and keep the faster of the two (one info line names it; Inkling 2 Mini runs the half-E-core count unmeasured) |

On a hybrid CPU with neither `pool-workers` nor `pool-affinity` given, the pool times two counts on the first decode
windows: P-cores minus one plus half the E-cores, and P-cores minus one plus every E-core. It keeps the faster of the
two; a result within 2% keeps the smaller count. A given `pool-workers` skips the measurement and runs that count. The
measurement compares only those two counts and does not try a count between them. On some hybrid CPUs a count between
the two is faster than both, so the automatic pick need not land on the fastest count for a given CPU, model and
quantization;
there it can pay to try a few values of `--pool-workers` with `basalt-bench`.

On cards before RTX 40 the experts are computed by one thread on each physical core. Under a CPU quota, as Docker's
`--cpus` or a rented machine sets it, they are fewer: the threads and the one that waits for them fill at most 85 % of
the quota, because a group that spends its quota stands still until the next 100 ms. The start log then names the
number and the quota.
Nothing is measured there: `tegel tune` tries [other counts](../setup.md#tune) on a CPU whose cores are not alike.

## Server

Command line `--name`; the Where column says which config block takes it.

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `model` | entry only | path | required | The `.basalt` file: weights, tokenizer, chat template, drafter, vision projector and default sampling. |
| `alias` | entry only | string | name in the file | The model name the API reports. |
| `host` | server | address | `127.0.0.1` | Listen address. `0.0.0.0` serves the network; never without `api-key`. |
| `port` | server | integer | `8080` | TCP port. |
| `pool-spread` | server | switch | off | In request pools, route requests without a session ID by load first (a replica with room and no prompt read first), with prompt-prefix matching as the tie-break. |
| `web-host` | server | address | `127.0.0.1` | The page's listen address. Needs `web-port`. |
| `web-port` | server | integer, not `port` | none (one port) | The page's own port. The page, its data, `/status` and the model controls listen on `web-host`/`web-port` and the client APIs (`/v1/*`, Anthropic, Kobold, `/metrics`) on `host`/`port`; each answers 404 for the other's routes, `/health` answers on both, and `api-key` guards both. Omitted: one port serves everything. [running](../running.md#the-page-on-its-own-port---web-port) |
| `api-key` | command line | string | none | Require this key on `/v1/*` (`Authorization: Bearer` or `x-api-key`). Command line only. |
| `api-key-file` | command line | path | none | Read that key from the first line of this file, which keeps it out of the process list. Not with `api-key`. Command line only. |
| `allowed-host` | server | string, repeatable | none | Also answer to this `Host` name; `"*"` turns the check off. |
| `cors-origin` | server | string, repeatable | none | Let web pages from this origin call `/v1/*`. |
| `fit-max-tokens` | entry or engine | switch | off | Clamp `max_tokens` to the remaining context instead of a 400. |
| `open` | server | switch | off | Open the web page when ready. |
| `lazy` | server | switch | off | Start unloaded; load on the first request. Drops a sidecar encoder. |
| `idle-unload` | entry or engine | seconds | off | Unload after this long idle. Frees VRAM for other programs. |
| `idle-sleep` | entry or engine | seconds | off | Sleep after this long idle: VRAM freed, RAM kept, wake in seconds. Linux only. [running](../running.md#sleep---idle-sleep) |
| `model-cache-mib` | server | MiB | off | Park a model the router switches away from in RAM, up to this many MiB over all parked models (least recently used out first), so switching back is a RAM copy and not an SSD load. Several models and Linux only. [models](models.md#parking-models-in-ram) |
| `max-loaded-models` | server | integer, at least 1 | `1` | The most models loaded at once. A request for a loaded model runs at once; one for another model loads it, first ending the models on its cards and, with the count full, the least recently used idle one. Two loaded models never share a card. [models](models.md#several-models-loaded-at-once) |
| `max-queue` | server | integer | off | The most requests waiting for their model's turn; one more gets a 429 with `Retry-After`. [models](models.md#queue-limits) |
| `queue-timeout` | server | seconds | off | The longest a request waits for its model's turn; then it gets a 503 with `Retry-After`. [models](models.md#queue-limits) |
| `turn-order` | server | `short-first` or `first-come` | `short-first` | Who goes next when several requests wait for a one-slot model. With `max-queue` or `queue-timeout` the order stays first come. [models](models.md#turn-order) |
| `turn-passes` | server | integer | 1 | With `turn-order short-first`: how many later requests may go before a waiting one, then it is next, whatever it has to read. 0 gives arrival order. [models](models.md#turn-order) |
| `min-free-vram-mib` | entry or engine | integer | off | Load an unloaded model only when this much VRAM is free; else 503. |
| `grammar` | entry or engine | switch (`--no-grammar`) | on | Hold tool calls and JSON formats (`json_object`, `json_schema`) to their schema inside the engine. Without it, other JSON formats are refused with 400. |
| `script-filter` | entry or engine | `off`, `auto`, `ban-cjk`, `ban-latin` | off | Suppress cross-lingual script leakage (CJK, Hangul, Kana, Cyrillic, Thai, Arabic, Hebrew, Devanagari) in `--serve` without touching the unhit hot path (hits incur one masked redraw): `auto` applies a `-10` logit penalty on scripts absent from the system/last user turn with adaptive unlock; `ban-cjk` hard-bans (`-inf`) CJK/Hangul even on Chinese/Korean prompts; `ban-latin` keeps Latin inside code spans and fences. Overridable per request via `script_filter`. |
| `max-payload-mib` | server | MiB | `256` | Largest request body the server reads; a bigger one gets a 413. |
| `health-loading` | server | `200` or `503` | `200` | The answer of `GET /health` while a model loads (the start-up load, a swap, a wake): `200` answers 200 with `"loaded": false` and the load's percent; `503` answers 503 with the same fields plus `progress` (0..1) and `message`, for a proxy in front that takes any 200 as ready. |
| `debug` | server | switch | off | One log line per request, and the raw model text. |
| `request-lines` | server | switch | off | Echo the per-request summary on stdout. |
| `gbnf-grammar` | server | `on`, `off` | off | `on`: a request on any generation API may hold its text to its own `grammar` (GBNF) or `grammar_schema` (a JSON schema); off: such a request gets a 400. The grammar of tools and response formats is `grammar`'s either way. [sampling](sampling.md#the-optional-samplers-and-raw-grammars) |
| `more-samplers` | server | `on`, `off` | off | `on`: a request may set `tfs`, `typical`, `top_a`, `xtc_*`, `dynatemp_*` and `smoothing_*` (they need `top_k` 1 to 64); off: such a request gets a 400. [sampling](sampling.md#the-optional-samplers-and-raw-grammars) |
| `session-headers` | server | comma-separated header names | none | HTTP headers read first for a request's session id, before the built-in list (`x-opencode-session-id`, `x-session-id`, `x-claude-code-session-id` and others); the request body's `session_id` comes last. The id picks the slot that keeps the conversation. |
| `force-call-on-reopen` | server | switch | off | For a model that thinks in blocks: when tools are offered and it opens a second thinking block before saying anything or calling a tool, close the block and force a call, as `tool_choice` `required` would. Off: the model decides. |
| `temperature`, `top-p`, `top-k`, `min-p`, `presence-penalty`, `frequency-penalty`, `repetition-penalty`, `penalty-last-n`, `seed` | entry or engine | number (`top-k`, `penalty-last-n`, `seed`: integer) | the model file's `sampling`, else the engine's | Default for a request that leaves the field out. See [sampling](sampling.md). |
| `tfs`, `typical`, `top-a`, `xtc-threshold`, `xtc-probability`, `dynatemp-min`, `dynatemp-max`, `dynatemp-exponent`, `smoothing-factor`, `smoothing-curve` | server | number | the model file's `sampling`, else off | Default for a request that leaves the field out; needs `more-samplers` `on` when it switches the sampler on. Ranges: [sampling](sampling.md). |
| `thinking-temperature` | server | number >= 0 | the model file's `sampling`, else off | Default `thinking_temperature` for a request that leaves it out: the thinking block's temperature; `temperature` applies after `</think>`. See [sampling](sampling.md). |
| `reasoning-effort` | entry or engine | `none`, `low`, `medium`, `high`, `xhigh` or `max` | unset (the template's default) | Reasoning effort for requests that name no effort, thinking switch or budget. See [sampling](sampling.md). |
| `reasoning-budget-tokens` | entry or engine | integer | `0` | Thinking budget for requests that name none. A request's own value wins. |
| `reasoning-wrap-up` | entry or engine | `model` or `bare` | `model` | At the thinking budget, `bare` writes only the closing marker. `model` adds the model's wrap-up sentence if available and it fits. See [sampling](sampling.md#thinking). |
| `thinking-loop-tokens` | entry or engine | integer | `256` | End thinking when one token repeats this many times in a row; `0` turns it off. |
| `thinking-max-codeblocks` | entry or engine | integer | `0` | End thinking once it completes this many fenced code blocks (` ``` `); `0` turns it off (e.g. `6` to `8`). |
| `answer-room` | entry or engine | `auto` or integer | `auto` | Output tokens kept for closing the thinking and the answer: `auto`, or a fixed number (`0`: none). See [sampling](sampling.md#thinking). |
| `config` | command line | path | none | The config file. Command line only. |
| `totals-file` | server | path, `none` or `off` | `<config>.totals.json` next to the config; with several models `<config>.totals.<model>.json` (the model's name lowercased, letters, digits and dots) | File that keeps the request and token counts across restarts. `none` or `off`: not kept. With no config file and no `totals-file`, the counts are not kept either. |
| `totals-reset` | server | switch | off | Start the totals fresh: the current file moves to `.prev.json`. |
| `cost-in`, `cost-out` | server | USD per million tokens, at least 0 | `0` | Price of a million input and output tokens, for the dollar figure in the totals. |
| `cost-cache-write`, `cost-cache-hit` | server | USD per million tokens, at least 0 | `cost-in` | Price of a million new (written) and reused (cache-hit) input tokens. A price given on the command line wins over the one saved in the totals file; `POST /api/pricing` changes them while the server runs. |
| `mock-engine` | server | switch | off | Run a scripted engine instead of a model, for clients and tests; `model` is not needed. |
| `script` | server | string, repeatable | a short greeting | The mock engine's answers, in turn; the last one repeats. |
| `tokenizer` | server | directory | `pack/full/tokenizer` | The mock engine's tokenizer (a byte tokenizer if absent). |

### JSON Schema patterns

The grammar converter supports a subset of regular expressions, anchored with `^` and `$`; a string
field's `pattern` becomes a GBNF rule the model must satisfy. Supported: literal text, `.`,
character classes with ranges and negation (`[a-z]`, `[^0-9]`), the shorthand classes `\d` (`[0-9]`),
`\D`, `\w` (`[A-Za-z0-9_]`), `\W`, `\s` (the ASCII whitespace: space, tab, LF, VT, FF, CR) and `\S`,
groups `(...)` and `(?:...)`, alternation `|`, and the quantifiers `*`, `+`, `?`, `{m,n}` (a trailing
`?` is accepted and, the match being anchored, does not change which strings pass). The escapes
`\n`, `\t`, `\r`, `\\`, `\"`, `\[`, `\]`, `\-`, `\xNN`, `\uNNNN` and `\UNNNNNNNN` name the character
they spell. A shorthand also works inside a class (`[\d]` is `[0-9]`).

The pattern matches the decoded string value; the grammar rule matches its JSON encoding. Printable
characters appear raw; `"`, `\` and the control characters appear as their JSON escapes (`\"`, `\\`,
`\t`, `\n`, `\r`, `\f`, `\b`, and `\u00xx` for the control characters without a short escape). A
pattern string therefore always stays inside its quotes and always decodes to valid JSON: `.` and
negated classes cannot swallow the closing quote or a separator, and a raw control byte can never
appear inside the string.

Not supported: the word-boundary assertions `\b` and `\B`, the lookaround forms `(?=`, `(?!`, `(?<=`
and `(?<!`, an anchor inside the pattern, an unanchored pattern, and a negated shorthand (`\D`, `\W`,
`\S`) inside a character class.

If the converter meets a pattern outside this subset it accepts any string for that field and logs a
warning once per grammar (`basalt grammar: warning: unsupported JSON Schema pattern ...`). The request
can still succeed, so a 200 response is not evidence the pattern was enforced. Validate the result in
your application if you rely on the pattern.

### Allowed tools in Responses requests

`/v1/responses` accepts `tool_choice` with `type: "allowed_tools"` and `mode: "auto"` or `"required"`.
List names and types of function or custom tools declared in the same request. For a tool in a
namespace, supply its `namespace` alongside its `name`. The server offers only these tools to the model.

## Model and GPUs

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `gpu` | entry or engine | `"0"`, `"0,1"`, `"all"` | GPU 0 alone | Cards, numbered as `nvidia-smi`. The first is the main card; `all` is every visible card in order. Unset with more cards visible: one warning at start. `tegel` and `basalt-bench` take it too. [GPUs](gpus.md) |
| `gpu-mode` | entry or engine | `"peer"`, `"split"`, `"auto"` (Mistral 5 Nano and Qwen3.6-35B-A3B, old-GPU build), `"pool"` (server only); `"tensor"` parses but every model refuses it | none | What the cards do together. Required when `gpu` names two or more cards, an error with one. `tegel` and `basalt-bench` take it too. [GPUs](gpus.md#modes) |
| `gpu-share` | entry or engine | `"3,1"` | by the mode | Relative shares, one positive number per card in the order of `gpu`. `tegel` and `basalt-bench` take it too. [GPUs](gpus.md#shares) |
| `peer-reserve-mib` | entry or engine | MiB, or a list | 600 | VRAM each peer card keeps free (a list gives one value per peer, in `gpu` order) after its experts and prompt buffers. Raise it when the start says the peer's buffers do not fit. [GPUs](gpus.md#two-16-gb-cards) |

## Context and KV cache

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `max-context` | entry or engine | tokens | 8192 | Longest context. Every slot reaches it. The KV cache grows with it. |
| `kv` | entry or engine | Flash-Next and Qwen4-35B-A3B: `fp16`, `int8`, `nvfp4`, `k8v4`, `k8v5` (experimental); DeepSeek: `fp8`, `fp16`; Qwen3.8-27B: `fp16`, `int8`, `nvfp4`, `k8v5` (experimental); Qwen3.6-35B-A3B: `fp16`, `int8`, `nvfp4`, `k8v5` (experimental); Hy4-flash: `fp16`, `fp8`, `f32`; Inkling 2 Mini: `fp16`, `fp8`, `int8`, `nvfp4`; ERNIE-5.5-Flash: `fp8`, `fp16`; Gemma 4: `fp16`, `fp8`; Mistral 5 Nano: `fp8`, `int8`; Muse Glimmer 1.5: `fp16`, `fp8`, `int8`, `nvfp4`; Nemotron Cascade 3: `fp16` | Flash-Next `fp16`, Qwen4-35B-A3B `fp16`, DeepSeek `fp8`, Qwen3.8-27B `fp16`, Qwen3.6-35B-A3B `fp16`, Hy4-flash `fp16`, Inkling 2 Mini `fp16`, ERNIE-5.5-Flash `fp8`, Gemma 4 `fp16`, Mistral 5 Nano `fp8`, Muse Glimmer 1.5 `fp16`, Nemotron Cascade 3 `fp16` | KV storage. Qwen3.8-27B: `int8` takes about half of `fp16`'s memory per position, `nvfp4` about a quarter, on one card and not with `kv-resident` ([guide](../models/qwen38-27b.md#memory)). An old-GPU build keeps Qwen3.8-27B, Qwen3.6-35B-A3B, Muse Glimmer 1.5 and Gemma 4 in `fp16` alone, takes `fp16` (its default) or `fp8` for Mistral 5 Nano and Hy4-flash, and `fp16` or `int8` for Flash-Next, Qwen4-35B-A3B and Inkling 2 Mini; another value stops the start. For Inkling 2 Mini on such a card `int8` costs accuracy measurably ([figures](../oldgpu/INKLING2_KV.md#kv)), and `zha` (experimental) is for chats too long for the card with `int8`: in chats of 92,000 tokens and more it was 3 times (a coding agent) to 15 times (a dialogue) as far from `fp16` as `int8`, with a measurable loss of likelihood ([what it does](../oldgpu/INKLING2_KV.md#a-longer-chat-than-the-card-holds)). Flash-Next and Qwen4-35B-A3B: `int8` halves VRAM (recommended for Qwen4-35B-A3B; `fp16`, `int8` and `nvfp4` are the measured values, [guide](../models/qwen4-35b-a3b.md#memory-and-cards)); `nvfp4` is 4-bit after rotation (E2M1 codes with an E4M3 scale per 16 values), about half of `int8`'s memory, and shares windows resident or streamed; `k8v4` keeps K int8 and V 4-bit (816 bytes per cell against `int8`'s 1,056); `k8v5` rotates both sides and packs K as Q8_0 and V as Q5_1 (Flash-Next 928 bytes per cell, 45.3% of fp16; Qwen3.8-27B 29 KiB per position against `int8`'s 33; Qwen3.6-35B-A3B 9.1 KiB against 10.3); `k8v4` does not run with `kv-resident`, and `k8v5` keeps every cell on one card. DeepSeek: `fp8` rounds as the model's reference (FP8 window rows, FP4 compressed rows and index keys, 920 bytes per position); `fp16` keeps the unrounded values (3,200 bytes per position). Hy4-flash: `fp8` stores the sparse layers' latent rows as FP8, `f32` keeps them in fp32 (twice `fp16`'s memory). Inkling 2 Mini: `fp8` halves the full-attention caches (E4M3, unit scale), `int8` stores signed 8-bit codes with an fp16 scale per 64 channels (18 KiB per position), and `nvfp4` stores E2M1 codes with an E4M3 scale per 16 channels on the 8 full-attention visits (10 KiB per position; fixed sliding-window rings stay FP8; [guide](../models/inkling2.md#memory)). ERNIE-5.5-Flash: `fp8` stores compressed HCA rows (128:1), FP8 MLA-DSA latent rows and MXFP4 indexer keys (~4.5 KB per position vs. ~8.7 KB in `fp16`; [guide](../models/ernie55.md#memory)). Gemma 4: `fp8` stores the attention caches as unit-scale E4M3 ([guide](../models/gemma4.md)). Muse Glimmer 1.5: `int8` stores signed 8-bit codes with an fp16 scale per 64 channels (272 bytes per position and layer against `fp16`'s 512), `fp8` unit-scale E4M3, `nvfp4` Meta's recipe: the 13 global layers store E2M1 codes with an E4M3 scale per 16 channels (144 bytes per position and layer) and the 39 window layers keep fp16 ([guide](../models/museglimmer.md#memory)). Mistral 5 Nano: `fp8` stores the sparse attention's rows as the release does (E4M3 with a power-of-two scale per 128 channels, 528 bytes per position and layer), `int8` the same rows as signed 8-bit codes with a scale per 128 channels; an old-GPU build takes `fp16`, its default (1,024 bytes), or `fp8`. Nemotron Cascade 3: `fp16` only (the model integration is scaffolding; loading refuses with the remaining backend gaps). A model refuses another model's values, naming the accepted ones; `/v1/models` lists them per model as `kv` ([models](models.md#requests-and-turns)). |
| `kv-resident` | entry or engine | cells (Flash-Next and Qwen4-35B-A3B: min 20,480) or `0` | 0 | Qwen3.8-Flash-Next, Qwen4-35B-A3B and Qwen3.8-27B. Keep N cells of KV in VRAM and the rest in pinned RAM. Flash-Next and Qwen4-35B-A3B: each slot streams its own K/V this way; `int8`, `k8v5` and `nvfp4` slots share batch windows, and the output is bitwise the resident cache's. On cards before Blackwell `0` streams a context whose K/V does not fit in VRAM ([long contexts](../oldgpu/LONG_CONTEXT.md)). Qwen3.8-27B: each attention layer keeps its first N positions on the card and every decoded token reads the rest over the bus, so decode slows with each one ([guide](../models/qwen38-27b.md#memory)); output is unchanged. |
| `kv-disk` | entry or engine | directory | none (off) | Qwen3.8-Flash-Next and Qwen4-35B-A3B. Back streamed INT8 K/V blocks on disk in `DIR` (unbuffered `DirectFile` I/O), keeping only VRAM resident slots, compact scales, and a small staging ring in RAM. Requires `--kv int8`, an explicit positive `--kv-resident N` (min 20,480), and a single active conversation. |
| `rope-scaling` | entry or engine | `none`, `linear`, `yarn` | model's, else `none` | Flash-Next and Qwen3.8-27B. Extend past the trained length (Qwen3.8-27B: `--max-context` up to 262,144 x `rope-scale`). Fixed for the run, and it changes every position's rotation, short prompts too ([precision](../precision/qwen38-27b.md#context-past-262144)). |
| `rope-scale` | entry or engine | number | model's, else 1 | Flash-Next and Qwen3.8-27B. Factor for `linear` and `yarn`. |
| `rope-freq-base`, `rope-freq-scale` | entry or engine | number | 0 (model's own) | Flash-Next and Qwen3.8-27B. Raw RoPE values. Leave at 0 unless you know them. |
| `yarn-orig-ctx`, `yarn-ext-factor`, `yarn-attn-factor`, `yarn-beta-fast`, `yarn-beta-slow` | entry or engine | number | 0 (the model's 262144), auto, 1, 32, 1 | Flash-Next and Qwen3.8-27B. YaRN parameters, as in llama.cpp. |

## Expert cache and memory

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `vram-reserve-mib` | entry or engine | MiB | unset: each model's own spare (700 on Flash-Next, which lowers it to 300 on a card with too few slots; 544 on Qwen4-35B-A3B (700 on Windows and WSL2, which page device memory), also lowered to 300 on a card with too few slots; 1 GiB on Gemma 4, Inkling-2-Mini and Muse Glimmer 1.5; 1536 on Hy4-flash with one card, 512 a card on a split; 512 MiB on Mistral 5 Nano; 300 MiB on Nemotron Cascade 3; 512 MiB on Qwen3.6-35B-A3B (old-GPU build)) | VRAM kept free on the main card for graphs, scratch and the head. Flash-Next and Qwen4-35B-A3B count what they load after the expert cache (the windows' buffers and graphs, what the first requests allocate) beside it, so that much is free once the engine is ready and between requests, and only a request's scratch comes out of it. On GTX 10 to RTX 30 cards the two Qwen4 models, Nemotron Cascade 3 and Inkling-2-Mini leave 300 MiB and the other models with experts 512, each of them 700 on Windows and WSL2. A value given means the same on every model and is kept, 0 included. The one exception is a floor the model needs (128 MiB on Linux, 256 on Windows and WSL2, which a driver pages below; GLM's late-loading room can set it higher): a smaller value is raised to it, and the start log's `VRAM reserve` line says so. Inkling-2-Mini sizes its spill and sessions against the asked reserve and refuses a load that cannot meet it. |
| `resident-experts` | entry or engine | switch | on with a profile | Qwen3.8-Flash-Next and Qwen4-35B-A3B. Keep experts the GPU does not hold in page-locked RAM. Falls back to a file mapping when RAM is short. |
| `resident-budget-gib` | entry or engine | GiB | auto | At most N GiB of experts in RAM, hottest first. |
| `mmap-experts` | entry or engine | switch | off | Qwen3.8-Flash-Next and Qwen4-35B-A3B. Use a file mapping instead of the RAM copy. The first rounds after a restart run slower while pages fault in, so drop them from benchmarks. |
| `shared-expert-arena` | entry or engine | file path | off | Qwen3.8-Flash-Next and Qwen4-35B-A3B. One shared file for the resident arena across processes (put it on `/dev/shm`). |
| `expert-profile` | entry or engine | file | `data/profiles/<arch>-<layers>x<experts>.prof` | Which experts start in VRAM. |
| `expert-profile-save` | entry or engine | file | off | Qwen4-35B-A3B and Flash-Next. Save the adaptive tier's learned placement on exit and between requests. The next start reads it. |
| `expert-profile-save-every` | entry or engine | minutes | 10 (`0` = on exit only) | Minimum minutes between saves. A periodic save waits for the last active request to finish. Zero saves on exit only. |
| `resident-cpu-experts` | entry or engine | switch | off (implied by `resident-experts`) | Qwen3.8-Flash-Next and Qwen4-35B-A3B. With `mmap-experts`: keep RAM-resident experts in ordinary RAM. |
| `vram-elastic` | entry or engine | switch | off | Flash-Next only. Hold the expert cache in segments so `POST /v1/vram` can lend VRAM between requests ([queued while a request runs](../running.md#lending-vram-post-v1vram)). |
| `vram-segment-mib` | entry or engine | MiB, at least 64 | 512 | Flash-Next only. Segment size for `vram-elastic`. |
| `ple-io` | entry or engine | `direct`, `ram` | `direct` | Qwen4-35B-A3B, DeepSeek and Hy4-flash (the models with an n-gram table). `direct`: rows are read from the SSD in 4 KiB reads, so the table takes no RAM of its own. On cards before RTX 40 `direct` reads through the system's page cache, which keeps in RAM what was read for as long as nothing else needs the room; `ram`: the whole table is locked in RAM at start (in transparent huge pages where the system gives them), which reads its rows faster and takes the RAM. A rotational disk needs `ram`. On Linux the GPU driver holds the lock, so the process's locked-memory limit (`ulimit -l`, systemd `LimitMEMLOCK`) does not cap it. On cards before RTX 40 a start with `ram` is refused when the table does not fit into the free RAM. |
| `ple-row-cache` | entry or engine | rows | 1048576 (`0` = off) | Qwen4-35B-A3B. Bounded cache of fetched n-gram rows, 90 bytes each. |
| `ple-inflight` | entry or engine | integer, at least 1 | 256 | Qwen4-35B-A3B. Outstanding SSD reads of the n-gram table with `ple-io direct`. |
| `expert-cache` | entry or engine | `auto` or a count | `auto` | Expert blobs kept in VRAM. `auto` takes what fits after weights, session and reserve. A count is honoured exactly or the start is refused with a one-line message (what fits, the free VRAM, the reserve); it is never trimmed. |
| `ram-reserve-mib` | entry or engine | MiB | 2048 | RAM left free for the rest of the system. The expert tiers take what is above it after the engine's own host buffers, and the serving RAM guard holds it. `0` keeps nothing and turns the guard off. [memory floors](../running.md#memory-floors) |
| `adapt-every` | entry or engine | windows | 1 on a server, 4 with `gpu-mode split` (`0` = off) | Qwen3.8-Flash-Next and Qwen4-35B-A3B. An adaptive round every N windows. [adaptive](adaptive.md) |
| `adapt-swaps` | entry or engine | integer | 96 (`0` = off) | Qwen3.8-Flash-Next and Qwen4-35B-A3B. Most experts one round swaps into the main GPU. [adaptive](adaptive.md) |
| `peer-adapt-swaps` | entry or engine | integer | `adapt-swaps` | Qwen3.8-Flash-Next and Qwen4-35B-A3B. Most experts one round swaps into the peer card. |
| `adapt-decay` | entry or engine | number | 0.85 (0.7 with `gpu-mode split`) | Qwen3.8-Flash-Next and Qwen4-35B-A3B. Factor applied to routing counts after each round. [adaptive](adaptive.md) |

## Prompt processing

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `prefill` | entry or engine | `auto`, `auto:N` (N = 8192, 16384, 32768 or 65536; another N rounds down to one of them, at least 8192), or tokens | `auto` | Prompt chunk size. Flash-Next, on newer cards only; on GTX 10 to RTX 30 cards NemoChonk, Nemotron Cascade 3 and Hy4-flash: `auto`, or the longest chunk in tokens, 512 or more, rounded down to a multiple of 512. A longer chunk reads a long prompt faster and may keep fewer experts in VRAM. The start shortens one that does not fit and says so. |
| `prefill-cpu-share` | entry or engine | 0 to 1 | 0.6; on GTX 10, GTX 16, RTX 20 and RTX 30 cards by measured times | Qwen3.8-Flash-Next and Qwen4-35B-A3B; on GTX 10 to RTX 30 cards also Inkling 2, Nemotron Cascade 3, NemoChonk, Qwen3.6-35B-A3B and Gemma 4. Share of streamed prompt experts the CPU computes. Fixed, so output is the same run to run. On GTX 10 to RTX 30 cards, not set, each layer gets the share that ends it soonest by the measured times of the CPU, the card and its link, and none where the card is what it waits for; `0` leaves all to the card, another value is that part of the experts not in VRAM, those with the fewest rows first, as far as the CPU's buffers take them. The output there is the same for every value. |
| `row-inputs` | entry or engine | `auto`, `fp32`, `int16`, `int8` | `auto` | An old-GPU build. How the large products of written tokens (layers, output matrix, experts) read their inputs, with a drafter and without: `fp32` as they are, `int16` and `int8` rounded to 16-bit or 8-bit steps of the largest of 32 neighbours, about 5e-5 or 5e-3 of a product. **Rounding changes output**: some replies are worded differently. `auto` is the model's own rule for the cards of the run, `fp32` the way back to the exact products, and a value that a model lacks is refused. **Qwen4-35B-A3B** (`auto`, `fp32`, `int16`): `auto` is `int16` where every card of the run is an RTX 30, which writes 8 % faster without drafts and 11 % faster with them (RTX 3060), else `fp32`, for GTX 10 and RTX 20 cards are slower with `int16`. No accuracy was lost with it on 136 conversations and at 16,000, 32,000 and 60,000 tokens (UD-IQ4_XS). One form for the whole run, its cards and the CPU; on a CPU without AVX2 the experts stay in FP32. [speed and price](../oldgpu/TECHNIQUES.md#46-written-tokens-with-inputs-in-16-bits) **Qwen3.8-Flash-Next** (`auto`, `fp32`, `int16`): `auto` is `fp32` on every card, for the accuracy of `int16` is not measured for this model. **Muse Glimmer 1.5 and Qwen3.8-27B** (all four values): `auto` is `int16` where every card of the run is an RTX 30, no MLP lies in host memory and the file is led by the types IQ1 to IQ3 (over half of the bytes of the layers' and the output matrices), else `fp32`; the start's line names the form, how many of the card's matrices it reaches, the types its rows read where it does not reach them all, and the reason, and `int16` is not taken for a file that has no matrix with 16-bit rows. Inputs are rounded only where the whole model lies on RTX 20 or RTX 30 cards; with an MLP in host memory every row stays in FP32. Muse with `int8` chose another first token in 0.40 % more of the positions after 16,000 tokens and 0.18 % more after 32,000 (the limit is 0.3). The 27B with `int8` passed on chats and failed on long texts (first choice -0.34 points after 16,000 tokens). Its NVFP4 file with `int8` wrote 47.94 ms a token where FP32 rows take 58.84 (two RTX A4000, after 2,048 tokens) and passed on 72 chats, but the five of 16,000 tokens and more missed the limit (first choice at least -1.14 points) and it has no depth test; `int16` has no rows for NVFP4 matrices, so that file's rows are FP32 unless `int8` is asked for. `int16` rounds every matrix of the layers and the head, lost nothing that was found on chats and after 16,000 and 32,000 tokens for either model (RTX A4000), and writes 14 % (Muse) and 25 % (the 27B) more tokens a second than `fp32` without drafts, 38 % and 57 % more with them; with an RTX 20 card in the run `auto` stays `fp32`: Muse split over an RTX 3070 and an RTX 2070 SUPER wrote 2 to 3 % faster with `int16` without drafts and 4 % slower with them, and the 27B is not timed there. The accuracy runs used one file of each model (Muse GSQ-RCO IQ3_S, the 27B UD-IQ3_XXS, 67 and 70 % of their matrices' bytes in IQ1 to IQ3), and the default reaches as far as they do: a file led by higher types (the 27B's UD-Q3_K_XL, UD-IQ4_XS, the Q4 to Q8 files) keeps `fp32` until it has a run, and takes `int16` by the flag. [figures](../oldgpu/TECHNIQUES.md#46-written-tokens-with-inputs-in-16-bits), [8-bit rows](../oldgpu/TECHNIQUES.md#40-written-rows-in-8-bits-read-where-the-weights-lie) |
| `window-prices` | entry or engine | file | in the model cache folder | An old-GPU build. Muse Glimmer times once what a step with 1 to 16 rows costs, which says how many drafted tokens a step is worth checking, and keeps the times in this file. A start with another model file, card, driver, power limit, division of the layers, number of CPU workers or program times them again; so does one that finds the file missing or damaged. Delete the file to have them timed again, for example when something else was using the card. The texts do not depend on them. With `reproducible` nothing is timed or read. |
| `prompt-attention` | entry or engine | `auto`, `accurate`, `fast` | `auto` | An old-GPU build, RTX 20 and RTX 30 cards. How the attention of a prompt part of more than 64 tokens rounds its queries and softmax weights: `accurate` keeps two FP16 halves, `fast` rounds once and reads long prompts sooner, `auto` is the model's own: `fast` for Qwen4-35B-A3B, `accurate` for Gemma 4 and Qwen3.8-Flash-Next. **`fast` changes output** a little. On GTX cards, and on RTX cards that run beside one, the attention is FP32 and the flag changes nothing. **Qwen4-35B-A3B** (UD-IQ4_XS, 16-bit K/V): `fast` read 8,192 and 16,384 tokens 4.1 % and 4.7 % faster on an RTX 3070 and 2.3 % and 3.1 % faster on an RTX 3060 held at 100 W. It stayed inside the project's limits on 136 conversations; at 16,000 and 32,000 tokens no loss was proven, but with the 16-bit written rows of RTX 30 cards a small one is not ruled out (best token at least -0.33 and -0.42 points for a limit of -0.30); at 60,000 it missed the limits (KLD +0.0016, at most +0.0030 for a limit of +0.0020; best token -0.04 points, at least -0.38 for a limit of -0.30): who works with contexts far beyond 32,000 tokens can choose `accurate`, which is within 2e-5 of FP32's sums; see [precision](../precision/qwen4-35b-a3b.md). **Qwen3.8-Flash-Next** refuses `fast`, since its best token did not hold with it at 32,000 tokens. Conversations that Qwen4-35B-A3B stored on disk with one form are not read with the other. **Gemma 4** has the same two forms for the same prompt parts: `accurate` is within 2e-4 of FP32's sums, `fast` within 2e-2. `fast` gains far more there than on Qwen4, because Gemma 4's five full layers have heads of 512 values: the 26B A4B (UD-IQ2_XXS) read 2,048 and 8,192 tokens 6 % and 17 % faster on an RTX 3070 and 5 % and 12 % faster on an RTX 2070. Against the FP32 attention `fast` stayed inside the project's limits on 120 short conversations; on 39 conversations of 8,000 and 16,000 tokens its KLD stayed inside (-0.0002, at most +0.0008) and its best token did not (-0.04 points, at least -0.40 for a limit of -0.30), so `auto` is `accurate`; see [prompt attention](../oldgpu/PROMPT_ATTENTION.md). |
| `prompt-products` | entry or engine | `accurate`, `fast` | `accurate` | Qwen3.8-Flash-Next on an old-GPU build, on runs whose cards are all RTX 20 or RTX 30. How a prompt part of more than 64 tokens multiplies its dense matrices: `accurate` rounds the rows to 16 bits and computes the hyper-connections and the other BF16 matrices in FP32, `fast` rounds the rows to 8 bits and computes the BF16 matrices as FP16 values on the tensor cores. Measured on an RTX 3070 with an RTX 2070 SUPER (GSQ-RCO-IQ3_XXS): 8,646 new tokens at 1,377 tok/s for 1,089 (+27 %, the RTX 2070 SUPER held at 215 W), 10,000 to 11,130 new tokens behind 60,968 kept ones at 1,054 tok/s for 878 (+20 %, at 240 W), writing unchanged. **`fast` changes the output**: against FP32 it stayed inside the project's limits on 14 texts of 12,000 to 16,000 tokens, and on 16 texts at 60,000 no loss was shown, and safety was not shown either (KLD -0.015, at most +0.010 for a limit of +0.002; best token +0.94 points, at least -0.57 for a limit of -0.30); see [precision](../precision/qwen38-flash-next.md). Refused for Qwen4-35B-A3B, which computes its prompts this way without it. With a GTX card in the run it changes nothing. Conversations stored on disk with one setting are not read with the other. |
| `written-attention` | entry or engine | `fp32`, `cores` | `fp32` | Muse Glimmer 1.5 on an old-GPU build, RTX 20 and RTX 30 cards. The kernel of the attention of written rows and of prompt parts of up to 64 tokens: `fp32` is the FP32 kernel, `cores` the FP16 tensor cores with queries and softmax weights as two FP16 terms each and FP32 sums, so the sums stay within FP32's own error; the bits differ. Ignored where a card of the run has no tensor cores. [techniques](../oldgpu/TECHNIQUES.md) |
| `prompt-weights` | entry or engine | `exact`, `bytes` | `exact` | How prompt parts of more than 64 tokens read a pack's Q2_K, IQ2_XS and IQ2_S matrices (the matrices of dense models and the experts alike). `bytes` rounds each weight to a byte under one scale for 32 neighbours, as llama.cpp's loaders do, so that these matrices take one integer product for 32 values where the exact form takes two: measured on an RTX A4000 at 140 W, Muse Glimmer 1.5 (GSQ-RCO-IQ3_S, 17 % of its weights in these types) read 2,048, 8,192 and 16,384 tokens 4.7 %, 4.2 % and 4.2 % sooner. It changes the output: a weight moves by up to 1 % of its block's largest (0.5 to 0.75 % of the weights' size on average), and with Muse after 16,000 and 32,000 prompt tokens the written rows kept their KLD and lost 0.15 and 0.08 points of first choices (six texts, lower bounds -0.25 and -0.20, the gate undecided; conversations not measured: [entry 42](../oldgpu/TECHNIQUES.md)), so it is off unless asked for. Written tokens keep the exact weights, and so do layers that a dense model keeps in host memory. The CPU takes no share of a prompt's IQ2_XS and IQ2_S experts while it is on (it has the exact weights only), so the same prompt gives the same result whatever the share. The start says when a pack's matrices take it, and the status line then carries `rounding=prompt-weights`; a pack without these types is read the same either way. [techniques](../oldgpu/TECHNIQUES.md) |
| `short-read` | entry or engine | tokens | 64 (`0` = off) | Flash-Next only. A fresh part of at most N tokens is read through decode windows. |
| `no-prompt-skip` | entry or engine | switch | off | DeepSeek only. Run every row through every layer. Slower; the same math. [precision](../precision/deepseek41.md#prompt-skip) |

## Drafting

`spec` 0 (`--spec 0`) turns speculative drafting off. Unless `relaxed-drafting` is on, output is exactly plain decoding's.

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `spec` | entry or engine | integer | 8 (MTP; 4 on Mistral 5 Nano), 6 (DeepSeek DSpark / Hy4 DFly2), 16 (Qwen3.8-27B, Muse Glimmer 1.5 30B), 8 (Inkling 2 Mini / ERNIE-5.5 DSpark), else 0 | Verify windows of at most N tokens (Qwen3.8-27B: up to 16; 4 on an old-GPU build, where Qwen3.6-35B-A3B starts with 4 and takes up to 8). `0` or `1` turns it off. An old-GPU build has no draft layer for Flash-Next and Mistral 5 Nano, and Qwen4-35B-A3B's is the `mtp` pack. Without one, a server of Qwen4-35B-A3B, Flash-Next, Mistral 5 Nano or Nemotron Cascade 3 there drafts only by lookup in the conversation: by default for all but Flash-Next, and for Flash-Next on two cards; Flash-Next on one card when `suffix-draft` or a `spec` above 1 is given. |
| `drafter` | entry or engine | `dmtp`, `dflash2`, `mtp` | `dmtp` on one card or beside a peer when the pack has its section, else `dflash2` | A pack with both an MTP and a DFlash 2 block drafter (Qwen4-35B-A3B): which one drafts. `dmtp`: the MTP drafts the first token and a DFlash 2 block the rest behind it; `dmtp` does not run with a layer split. |
| `draft-vocab` | entry or engine | file or `none` | Inkling 2 Mini: the shipped `data/draft-vocab/inkling2-dflash2.txt`; Mistral 5 Nano: the shipped `data/draft-vocab/mistral5-mtp.txt`; Qwen4-35B-A3B: the pack's | The token list the drafter's head scores. Inkling 2 Mini and Mistral 5 Nano: a text list of ids (the DFlash 2 drafter's, the MTP block's), `none` scores the whole vocabulary. Qwen4-35B-A3B: int32 ids (the converter's `--draft-vocab` form, checked at start) in place of the pack's `mtp/draft_vocab`; a head that scores the whole vocabulary refuses it. [drafting](../models/qwen4-35b-a3b.md#drafting) |
| `draft-experts` | entry or engine | DeepSeek: 32, 64, 96, 128, or 0; ERNIE-5.5-Flash: 0 to 128 | DeepSeek 32; ERNIE-5.5-Flash sized by the main card's free VRAM | DeepSeek and ERNIE-5.5-Flash. DeepSeek: experts each drafter stage keeps (`0` = all 128). ERNIE-5.5-Flash: hot drafter experts each stage caches on the main card (`0`: none; a larger value is 128; a negative one is the default). |
| `copy-window` | entry or engine | tokens, up to 256 | 0 (off) | Qwen4-35B-A3B on an old-GPU build, `--serve`. A copy from the conversation that has held (a file written again with small changes) is verified in windows of up to N tokens, which are read as a prompt is: in a prompt's 8-bit arithmetic. Where a copy ends, the last 64 rows are read again as single rows and the next token is chosen from them. The reply may still differ from the one written without the flag, as a text read as a prompt differs from the same text written row by row: on 42 texts 3 replies did, and the row behind a copy had a KLD of 0.0008. The width of a window follows measured times, so two runs of the same request can differ too. The server widens a window only while the times it measures say it pays. Refused with `--reproducible` and with `--max-running` 2 or more. [techniques](../oldgpu/TECHNIQUES.md) |
| `side-queues` | entry or engine | `auto`, `on`, `off` | `auto` | Qwen4-35B-A3B on an old-GPU build. Runs the experts of a written token or a draft window in several queues of the card at once; the output stays the same. `auto`: RTX 30 cards use it throughout, RTX 20 cards for single tokens, GTX 10 cards only for the experts of draft windows, GTX 16 cards, which were not measured, not at all. `on` and `off` are for trying it on another card. [figures](../oldgpu/TECHNIQUES.md#44-experts-of-a-few-tokens-in-several-queues) Gemma 4 on an old-GPU build: the dense MLP of a layer in a queue beside its router and experts; `auto` times both ways at the start where every expert is on a card, takes the queue if it gains 1 %, and says the times in a start line; with experts in RAM the two ways take turns on the first tokens written singly (128 or 256 a way; half of them run the slower way, once a start), while windows of drafted tokens keep one queue; a line then names the way kept, which is the one measured on cards of that kind (the side queue for single rows on RTX 20 and RTX 30 cards) unless the tokens show the other by a margin; until then a run's speed is a mix of both, so a timed comparison sets `on` or `off`. Qwen3.6-35B-A3B on an old-GPU build: the shared expert of a layer in a queue beside its routed experts, for a single written row and for windows, chosen in the same two ways, windows too; with experts in RAM the way kept unless the tokens show the other is the side queue on one RTX 20 card and one queue elsewhere (a GTX 10 card gained under 1 %, other cards and two cards are not measured). A wrong choice costs speed only. |
| `suffix-draft` | entry or engine | tokens | 3 (`0` = the drafter only) | Every model but GLM. Prompt lookup: fill a window from an earlier repeat of at least N tokens. Its index takes host RAM by `max-context`: 64 MiB per slot at 262,144 tokens. |
| `mtp-max-t` | entry or engine | integer | 0 (= `spec`) | Flash-Next only. Caps the MTP's own windows. |
| `mtp` | entry or engine | file | none | Qwen4-35B-A3B and NemoChonk Nano on the GPUs the old-GPU runtime serves. A drafter as a pack of its own, on the card with the output head, for NemoChonk on the helper card where there is one: Qwen4's draft layer (`convert.py --mtp-only`; its experts and head rows take about 0.65 GB), or for either model a DFlash 2 block drafter (`convert.py --drafter DIR --out FILE`), which drafts a block of tokens from the layers' rows of the last 2,048 tokens. A window holds at most 3 of its drafts, and drafting pauses where it does not pay. |
| `mtp-window` | entry or engine | cells | 32768 (`0` = all) | Qwen3.8-Flash-Next and Qwen4-35B-A3B. The MTP drafter attends to the last N cells. |
| `relaxed-drafting` | entry or engine (`[P]`) | `true` or 0 to 1 | off | Flash-Next only. **Changes output.** Under sampling, keeps a draft the model gives probability P or more. Greedy, `logit_bias`, JSON and tool calls stay exact. [precision](../precision/qwen38-flash-next.md#relaxed-drafting) |
| `head-shortlist` | entry or engine (`[MARGIN]`) | `true` or 0 to 64 | off | Qwen4-35B-A3B on GTX 10 to RTX 30 cards. **Changes output.** Scores only the tokens an estimate puts within MARGIN logits of the 64th best; alone, MARGIN is 4. On 17,408 output rows of 136 conversations it missed none of the 20 likeliest tokens. Needs an output matrix in Q6_K. [price](../oldgpu/TECHNIQUES.md#34-an-estimate-before-the-output-matrix) |
| `route-tail-skip` | entry or engine (`[R]`) | `true` or 1 to k-1 (k: the model's routed experts per token; 1 to 9 on Flash-Next and Qwen4-35B-A3B) | off | Flash-Next, Qwen4-35B-A3B, DeepSeek, Hy4-flash and ERNIE-5.5-Flash. **Changes output.** Skips experts no GPU holds when they rank R or lower in every window entry; alone, R is k-1. Flash-Next and Qwen4-35B-A3B: needs the device MoE tail. [precision](../precision/qwen38-flash-next.md#lossy-routing-flags) |
| `route-prior` | entry or engine (`[LAMBDA]`) | `true` or 0 to 16 | off | Flash-Next, Qwen4-35B-A3B, DeepSeek, Hy4-flash and ERNIE-5.5-Flash. **Changes output.** Adds LAMBDA to held experts' router scores; alone, LAMBDA is 0.5 (DeepSeek 0.1, Hy4-flash 0.01, ERNIE-5.5-Flash 0.05). Flash-Next and Qwen4-35B-A3B: needs the device MoE tail. [precision](../precision/qwen38-flash-next.md#lossy-routing-flags) |

## Slots

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `max-running` | entry or engine | 1..64 | 1 | The most requests that run at once, vLLM's `max_num_seqs` (running.md). 1 given is the same as leaving it out, on every model. The batch windows and the slots' shared buffers are sized for it at start, so more slots reserve more memory. Slots come from the model's KV pool, made beside one conversation of the whole `max-context`, on one card or several: a card that cannot hold them all beside it gets fewer (the start log says how many), never a smaller context. GLM and ERNIE run one slot and refuse it. |
| `kv-pool` | entry or engine | true, `"full"` or a token count | true | A model with a KV pool backs every slot's cells from one pool, each slot reaching the whole `max-context`. `true`: it grows and shrinks with the conversations. A count (`300000`, `"300k"`, `"1M"`): that many tokens of KV held from start, a floor; above it the pool grows and shrinks as with `true`. `"full"`: each of `max-running` slots holds its whole `max-context`, all allocated at start and never trimmed (`max-running` 1 holds one). A floor that does not fit is refused with the largest count that does. |

With `max-running` set, the JSON `/metrics` response gives `engine.batch_slots_asked` and `engine.batch_slots_granted`
at each start. A solo engine grants one request. In a request pool these figures describe the first replica,
while `live.slots.total` counts the whole pool.
In `/v1/status`, `concurrency.serving` is the capacity and `concurrency.requested` is the requested number,
or the capacity when there is no explicit request.

When the engine reports a memory limit, `engine.batch_slots_reason` names it. For `whole_context_slot_does_not_fit`,
`batch_slots_needed_mib` covers one conversation plus a full-context slot on `batch_slots_cuda` (the start log's CUDA
index). For `slot_budget` and `slot_allocation_failed` it covers the next slot alone. `batch_slots_free_mib` gives the
free memory when measured and `batch_slots_kept_mib` the amount set aside in the budget.

## Stalled requests

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `stall-seconds` | entry or engine | seconds | 60 (`0` = never) | End the engine when a served request's heartbeat (a token, a prompt chunk, a verify window) stops for this long, so the server starts it again instead of a stuck kernel holding the GPU. Raise it on a pack whose prompt layers read experts from the SSD: such a layer can take longer than a decode step, and at the default it is ended mid-read (#1076). On an RTX 30 or older, the models with experts give a heartbeat for every layer of a prompt chunk; where such a layer waits for rows of an n-gram table on a slow drive, every group of 256 rows that arrives is one too; Muse Glimmer and Qwen3.8-27B give one for each chunk only, 512 tokens as a rule. |

## Conversation cache

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `prompt-cache` | entry or engine | integer | 6 | Conversation checkpoints a conversation keeps, about 118 MB of RAM each on Flash-Next. `0` reads every prompt from the start. |
| `checkpoint-pool-mib` | entry or engine | MiB | 4096 | Page-locked RAM the checkpoints of every slot share, held from start (never more than the slots can hold). The pool is capped by the host RAM the load leaves; Flash-Next holds one conversation's checkpoints before its RAM copy, so the slots never take RAM from the experts. Past it the least recently used checkpoint leaves. An asked pool below two checkpoints stops the start; one that the RAM cap leaves below two is turned off with a warning, and the start goes on without a pool. |
| `prompt-cache-every` | entry or engine | tokens | 16384 (`0` = off) | Flash-Next only. Also checkpoint every N freshly read tokens (RAM only). |
| `prompt-cache-root` | entry or engine | tokens or `at:N` | 2048 (`0` = never) | Checkpoint the end of the system prompt when it is at least this long: other chats that begin with it start there. Where a new chat's system prompt parts from a kept chat's earlier (a date, a folder), the checkpoint is taken at that point. `at:32768` takes it after 32,768 tokens in every longer prompt. Qwen4-35B-A3B and Flash-Next take it at the next lower multiple of 16 tokens on cards before Blackwell, so that a shared start changes no result. |
| `read-ahead` | entry or engine | `auto`, `on`, `off` | auto | A client that sends replies back without their thinking makes the engine read each of them again at the next turn. With this the engine does so half a second after the reply, while no request is there, and stops as soon as one comes. A request that goes on otherwise finds the chat as it was. `auto`: on models where it was measured to pay (NemoChonk); `on`: on every model on cards before Blackwell that keeps one chat on them without a batch slot (Qwen4 always has one, so nothing is read ahead there; the log says so). |
| `turn-token` | entry or engine | token id | the pack's | The token that opens a chat turn; checkpoints go at the last one. |
| `tail-role-token` | entry or engine | token id | -1 (off) | A short trailing turn that opens with this token keeps the checkpoint in front of it. |
| `conversation-cache-mib` | entry or engine | MiB | 0 (off); on cards before Blackwell half of the RAM left after the load | RAM budget for parked conversations, including the idle slots' own, held page-locked as far as the RAM allows while they stay parked. |
| `conversation-cache-prefault-mib` | entry or engine | MiB | 0 (off) | Optional background preparation of host buffers for Qwen4 conversation parking. The ready and in-flight buffers share the RAM cache budget when enabled. |
| `conversation-cache-slots` | entry or engine | integer | 8 | Most ordinary parked conversations; idle slots have their own count limit within the same RAM budget. |
| `conversation-cache-min-free-mib` | entry or engine | MiB | 2560 | Physical RAM kept free when parking. |
| `conversation-cache-min-tokens` | entry or engine | tokens | 0 | Park only conversations of at least this many tokens. |
| `conversation-idle-seconds` | entry or engine | seconds | 0 (never) | An idle conversation leaves VRAM once it has had no turn for this long: to RAM or the disk tier when one takes it, else it is dropped. Its cells go back to the KV pool and the expert cache. When a running request wants its room, an expired conversation no tier takes is dropped too, where without this setting it stays in VRAM. |
| `conversation-cache-eviction` | entry or engine | `lru` or `value` | `lru` | Which parked conversation leaves the RAM cache first under pressure: the oldest, or the one whose reuse saves the least prompt reading per MiB kept. |
| `conversation-cache-park-mode` | entry or engine | `auto`, `stream` or `image` | `auto` | How a park reaches the disk tier. `auto` hands the writer a whole image, so the next request does not wait for the drive, and writes from the session when neither the RAM tier nor the writer's queue (`conversation-cache-disk-queue-mib`, above the RAM guard's floor) can take one; `stream` does that wherever the disk tier will take it, the RAM tier keeping only what streaming cannot; `image` always admits the whole image into RAM first, held until the writer has it. [running](../running.md#conversations-on-disk---conversation-cache-disk-mib) |
| `conversation-cache-disk-mib` | entry or engine | MiB | 0 (off) | Disk budget for parked conversations. [running](../running.md#conversations-on-disk---conversation-cache-disk-mib) |
| `conversation-cache-disk-queue-mib` | entry or engine | MiB | 4096 | RAM limit for queued snapshots, including the one being written. Direct writes from a session bypass this limit; a park that neither the RAM tier nor this queue takes is written from the session (`conversation-cache-park-mode`). Set `conversation-cache-disk-mib` to 0 to disable disk caching. [running](../running.md#conversations-on-disk---conversation-cache-disk-mib) |
| `conversation-cache-disk-readers` | entry or engine | integer | 0 (automatic) | Threads that read a conversation back from disk. `0`: one where the system says that the drive rotates, else 8. Set it where the system cannot tell, such as a hard disk in a USB case or behind a RAID. Not tried on a hard disk yet. |
| `conversation-cache-disk-min-tokens` | entry or engine | tokens | the model's floor (8192 for most) | Store on disk only conversations of at least this many tokens; RAM parking is unchanged. |
| `conversation-cache-dir` | entry or engine | directory | model cache folder | Another folder for the disk tier. |

When `conversation-cache-mib` is enabled, every parked conversation counts toward that RAM budget, including idle slots' own. Idle-slot parks keep their own count limit (up to the larger of `max-running` and `conversation-cache-slots`). Retained K/V is dropped before evicting any park for space, with ordinary parks evicted before idle-slot parks. An image larger than the available RAM budget cannot enter the cache; the disk tier may take it instead. With the RAM tier disabled, idle-slot parks still use the physical RAM admission floor. The `conversation` object of `/metrics` counts both kinds of park in `parked` and `bytes`.

## Vision

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `vision` | entry or engine | `off`, `dynamic`, `cpu`, GPU number | `off` | Image input. A GPU number runs a sidecar on that card (a slice of its expert cache). `cpu` is slow. Needs a model with a vision projector. 32 MiB and 64 megapixels per image. [running](../running.md#vision---vision) |
| `vision-exe` | entry or engine | path | none | The sidecar encoder executable of a GPU-number or `cpu` `vision`. Default: `basalt-vision` (with the engine's suffix, `.exe` on Windows) beside the engine binary. |
| `media-cache` | entry or engine | switch | off | With `vision` `dynamic`: an image seen before is sent to the engine as the embeddings it still holds, not encoded again, when the engine supports it. |
| `image-full-size` | entry or engine | switch | off | Inkling 2 Mini on an old-GPU build, with `vision`. The card reads a picture of as many cells of 40 pixels as its experts lend room for, up to the release's 10,609; the start's log line states that limit. A picture above it is read at its own size on the CPU: minutes a picture, and a read that has begun cannot be stopped, not by a request that was given up either, and holds other requests until it ends. Off, such a picture is scaled down to the limit, and the engine's log says so. |
| `image-url-host` | server | `HOST` or `HOST:PORT`, repeatable | none | Allow `http(s)` image URLs on this host from other machines. [image sources](image-sources.md) |
| `image-dir` | server | directory, repeatable | none | Allow image files under this directory from other machines. [image sources](image-sources.md) |
| `image-remote-only` | server | switch | off | Treat this machine's requests as remote too. [image sources](image-sources.md) |
| `video-max-tokens` | entry or engine | 64 to 262144 | the model's own video budget, else 8192 | The most image tokens one video takes over all its frames. Video needs `vision` and FFmpeg 6, 7, 8 or 9 on the machine. [running](../running.md#video) |

Diagnostic flags: [diagnostics](diagnostics.md).

## Control vectors

A GGUF control vector added to the residual stream. The server's `sampling.experimental_speed_projection` switches it for
its requests: `false` runs them as the stock model, bit for bit. One engine has one switch, which every running slot shares.
A split or a peer's prompt stage keeps it on every card: each stage applies the vector to the steered layers it reads.

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `control-vector` | entry or engine | file | off | Flash-Next only. A vector at scale 1. |
| `control-vector-scaled` | entry or engine | `FILE:SCALE[,...]` | off | Flash-Next only. Vectors with their scales. |
| `control-vector-layer-range` | entry or engine | `A B` | 1 to last layer | Flash-Next only. Layers it applies to, inclusive. |
| `cvec-mode` | entry or engine | `add`, `project` | `add` | Flash-Next only. `add`: h += s v. `project`: h -= s (h.v) v. |
| `cvec-dir` | entry or engine | `per-layer`, `single:L` | `per-layer` | Flash-Next only. Each layer's own direction, or layer L's everywhere. |

## Thinking in Responses output

`/v1/responses` sends a reasoning item's thinking on exactly one channel, chosen by `reasoning.summary`:

| `reasoning.summary` | The thinking arrives as | Events |
|---|---|---|
| `auto`, `concise`, `detailed` | the item's `summary` (one `summary_text` part); no `content` | `response.reasoning_summary_part.added`, `response.reasoning_summary_text.delta` / `.done`, `response.reasoning_summary_part.done` |
| omitted, `null`, `none` | the item's `content` (one `reasoning_text` part); `summary` is `[]` | `response.reasoning_text.delta` / `.done` |

The summary channel carries the raw thinking at every level: Basalt does not summarize it. Codex asks for `auto` and
shows the thinking as its reasoning summary. Clients that read `reasoning_text`, as open-weight servers send it, omit
`reasoning.summary`. Any other value is refused (400). A reasoning item sent back in `input` reaches the prompt once,
from its `content`, else Basalt's own `encrypted_content`, else its `summary`.

## Imported Responses history

`/v1/responses` replays explicit `input_text` from an `agent_message` item as assistant history.
Basalt marks encrypted parts as unavailable without decoding them. An agent message with no readable
text is skipped. If no readable conversation remains, send the retained history or a new user message.
