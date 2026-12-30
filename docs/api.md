# The API reference

The server answers its own API's OpenAPI 3.1 document at `/openapi.json`, and renders it at `/docs` (Swagger UI)
and `/redoc` (ReDoc). The pages ask a CDN for their UI and this process for the document, by a relative URL: a
server behind a proxy prefix serves all three, and an offline server still serves `/openapi.json` (the two pages
then have no UI to draw). The browser checks the scripts and stylesheet against the SHA-384 hashes in
`serve/api/openapi.py`. When updating a UI version, refresh its hashes from the matching npm package and
check that both pages still render.

- The document names the generation routes (`/v1/chat/completions`, `/v1/completions`, `/v1/messages` and
  `/v1/messages/count_tokens`, `/v1/responses`), the model list (`/v1/models`, `/v1/models/{model}`), the
  tokenizer (`/tokenize`, `/detokenize`), the server's own figures (`/health`, `/metrics`, `/props`, `/slots`,
  `/status`, `/v1/status`) and the controls (`/v1/load`, `/v1/unload`, `/sleep`, `/wake`, `/pause`, `/v1/vram`,
  `/v1/trace`, `/v1/cache/clear`, `/v1/answer_now`), with the llama.cpp and KoboldCpp compatibility routes
  (`/apply-template`, `/api/v1/generate`, `/api/extra/generate/stream`, `/api/extra/tokencount`).
- `/benchinfo`, outside that document, describes the server to a benchmark client in Inferometer's format, version 1.1: the
  engine's version, the model with its quantization, its source file and the size of each part (experts, the other weights, n-gram
  table, drafter, vision), the machine's cards and which of them run it, the settings in effect (`rounding` names those that round more
  than the exact form, a model's defaults too), what the API can do and how the prompt cache behaves. The old-GPU runtimes also say
  how much of each part is in VRAM, in RAM or read from the file. A part held in two places counts in both. Paths are never included.
- On `/v1/responses`, replayed `compaction` or `context_compaction` snapshots leave one
  `[Compacted context unavailable]` notice in the system prompt. Send readable conversation items too.
  A snapshot alone returns HTTP 400.
- A `system` or `developer` message after the first keeps its role and its place on Muse Glimmer and Mistral 5 Nano,
  whose prompt formats take a system turn anywhere. On the other models it is sent as a user message in its place, and so
  is one that holds a picture.
- On `/v1/messages`, set `"is_error": true` on a failed `tool_result`. The model sees `[tool error]`
  before the result, including any pictures. Omitting the flag or setting it to `false` leaves the result unchanged.
- On `/v1/messages` and `/v1/messages/count_tokens`, tools with `defer_loading: true` stay out of the prompt
  prefix. A client-side search returns `{"type": "tool_reference", "tool_name": "read_file"}` blocks inside
  `tool_result.content`. Keep the deferred definitions in `tools` on later turns so each search result can
  include the matching schemas. Expanded references together may take up to 64 MiB per request.
  The grammar and reply parser use the full tool list.
- `tool_choice: "none"` keeps the tool declarations in the prompt, so the conversation's prefix stays reusable, and asks
  the model at the end of the history to answer without them.
- A call the model writes when the request declares no tools, or with `tool_choice: "none"`, comes back as text in the
  answer or the thinking, not as `tool_calls`.
- With `grammar` on (the default) a reply cannot end inside a call that has begun; only `max_tokens` or a stop cuts one off.
  A call cut off that way is not reported as finished: the reply ends with `finish_reason: "length"` (Messages:
  `stop_reason: "max_tokens"`), and the arguments a client was already streamed stay incomplete JSON. Two exceptions, so check the
  reason before you run a call: a file that quotes closing tags (`</parameter></function></tool_call>`) with no opening before them
  counts as finished when the cut falls right behind them, and the streamed arguments of some other call formats (DeepSeek, Gemma 4,
  GLM-5.3-Flash, Hy4-flash and ERNIE-5.5-Flash) are closed into valid JSON at the cut.
  In a reply the model ended, a file that quotes the opening of a call (`<tool_call><function=…><parameter=…>`) is written as it
  stands, unless other text and the opening of a call follow it: the file may then quote a whole call, and would be cut at its end.
  Such a file, then prose, then other calls in the same reply therefore gives none of these calls (streaming: the first stays
  unfinished); with nothing but white space between the calls, all are given. That goes for the calls that Inkling 2 Mini writes as XML
  (`<invoke name=…>`) too: they are then text of the answer, and are not asked for again.
  Inkling 2 Mini's markers (`<|end_message|>` and the like) are read as tokens, so a file or an answer may spell them. If the model
  writes the marker's own token inside a call's JSON, the call ends there, with no arguments (streaming: with unfinished ones).
  With `--no-grammar`, or for a call in a form the grammar does not follow, a Qwen or Nemotron reply that ends in markup that
  is no call is asked for once more, and so is a Mistral 5 Nano reply that ends inside a call. A client that streams and already
  has the call's start keeps an unfinished call instead: what was sent cannot be taken back. A reply is asked for once, and not
  after a call that is finished: an open call is then dropped. Text the new reply repeats from the start of what was already sent
  is not sent again. A call that lacks only its closing `</tool_call>` when the model
  ends the reply is complete, streaming or not, if it has every parameter its tool requires and its file quotes no opening that it
  leaves open; what follows its `</function>` is not part of it.
- `ignore_eos: true` on `/v1/chat/completions` and `/v1/completions` never chooses an end token: the reply runs to `max_tokens`
  or the context, or to a `stop` string. With a grammar (tools or a JSON format with `grammar` on, or `grammar` itself) it returns HTTP 400.
- A field that a generation route (`/v1/…`) does not know is ignored, and named once in the server's log.
- `/v1/messages/count_tokens` counts visual tokens using the same encoder and image access rules as
  `/v1/messages`. A count with images can load the model and reads the images. A text-only count needs
  no model load. Neither generates a reply.
- `POST /pause` refuses new inference and load requests with 503 and `Retry-After`. Existing requests continue, and health
  and status remain available. Send `{"unload": true}` to release loaded models too. If the response says `"unload": "busy"`,
  retry after requests drain. A successful server-wide `POST /wake` resumes admission.
- To serialize requests for one conversation on a batched engine, send `x-session-conversations: 1` alongside
  a stable session identifier such as `x-opencode-session-id`. This also applies to raw completions and Kobold
  generation. Give independent workers distinct identifiers to let them run concurrently.
- A session identifier also pins Muse Glimmer's `Current date:` line: the date of the session's first render is
  kept for the session, so the prompt prefix survives midnight. An explicit `chat_template_kwargs.current_date`
  wins and becomes the pin; a request with no session identity uses the current date each render.
- Streaming is described per route: `stream: true` answers `text/event-stream`, each API in its own event shape.
- When `max_tokens` cuts off a tool call, the server leaves partial streamed arguments open. Check the finish reason
  before running a tool. The arguments may already be valid JSON when the stream ends before the call's closing marker.
  A truncated reply ends with `length` (`max_tokens` on `/v1/messages`, `incomplete` on `/v1/responses`).
  A non-streaming reply omits the unfinished call.
- Authentication follows the server's `--api-key`: `Authorization: Bearer KEY` or `x-api-key`. The document and
  the two pages need no key; they carry none of the server's state.
- Basalt's fields beyond OpenAI's (the reasoning effort tiers, `thinking`, `repetition_penalty`,
  `penalty_last_n`, `session_id`) are named in each request's schema and kept where the model takes them.
- The three routes answer on both listeners of `--web-port`, as `/health` does: the API's documentation belongs
  to the API's port.

`serve/tests/test_openapi.py` holds the routes the document must name, so a route added without a word in the
document fails a test.
