# ZHA long-context attention on old GPUs (Z1 port)

Fork-owned port of the shared ZHA hierarchical attention from **Basalt-Ada**
([KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada), commit `c9a6803ac`,
MIT License, Copyright (c) 2026 Jesús Gulfo; donor files `include/basalt/kernels/zha.hpp`,
`src/kernels/cuda/zha.cu`, `tests/kernels/zha_test.cpp`). See `THIRD_PARTY_LICENSES`.

The idea came from elsewhere: CrownedSilverFox's ZHA index (arXiv 2610.42112) for Inkling 2's full-attention layers in
PolyStrata ([#336](https://github.com/simplexai-labs/PolyStrata/pull/336), 25 Nov 2026), a month before Basalt-Ada's. No
code of it is used in the files below. `--kv zha` of Inkling 2 Mini is that method, in `src/oldgpu/zha*`
([INKLING2_KV.md](INKLING2_KV.md#a-longer-chat-than-the-card-holds)), and uses none of these files.

This is an **approximate, output-changing, explicit opt-in** attention/KV mode. ZHA has **no
measured model-quality or speed result** here: only synthetic kernel implementation tests were run.
Do not describe it as lossless and do not use it for quality-gated baselines.

Files:

- `include/basalt/backend/stages/zha.hpp` - CUDA-free public API, constants/formulas, capability
  flags, `ZhaOps` extension table, `ZhaCache`/`ZhaLayer`/`ZhaQuery`, host validation declarations.
- `src/backend/common/zha/zha_host.cpp` - CUDA-free validation helpers (explicit `Result`, no throws).
- `src/backend/common/zha/zha.cu` - kernels + `ZhaCache` ownership + `zha::ops()` table; compiled into
  `basalt_backend_common` for every profile architecture.
- `tests/backend/zha_reference.hpp` - host double-precision reference and synthetic row helpers.
- `tests/backend/zha_test.cpp` - host unit test (CMake target `backend_zha_test`).
- `tests/backend/zha_gpu_test.cu` - GPU implementation test (target `tegel_zha_gpu_test`).

## API and registration

`ZhaOps` is a POD version-1 extension table (`abi_version == 1`) with `caps`, `init`, `bind`,
`rebuild`, `attend`, `release`. It is implemented once for all old-GPU backends because the kernels
are plain scalar/warp CUDA (no tensor-core, TMA, mbarrier, cp.async, dp4a or bf16 intrinsic
dependency; BF16 output uses explicit round-to-nearest-even bit conversion). Model-owned extension
registration can use the existing per-arch registries with:

```cpp
// Future Inkling/Muse old-GPU adapter (plan/startup; not wired yet).
static const basalt::backend::ExtensionEntry kZhaExt[] = {
    basalt::backend::zha::extension_entry("inkling2"),
    basalt::backend::zha::extension_entry("museglimmer"),
};
basalt::backend::arch::ampere::register_extension_table(kZhaExt, 2);
// same table into turing (modern/legacy), pascal and volta (legacy), as qwen35 does
```

or call `zha::ops()` directly. No model adapter is wired yet (Inkling/Muse old-GPU runtimes are
absent); `--kv zha` remains refused by generic codec/profile paths until a model explicitly
advertises `KvFormat::Zha` and maps global layers through this extension.

Public lifecycle mirrors the donor `Cache`/`Layer`/`Query`/`attend` API but returns `Result`
instead of throwing (`std::runtime_error`/`std::logic_error` never escape):

```cpp
basalt::backend::zha::ZhaCache cache;
ZhaConfig cfg{ink, heads, slots, layers, context, available_pinned_bytes};
Result r = cache.init(cfg);                 // validates + probes mapped host/UVA, allocates leaves/scratch
ZhaLayer layer;
r = cache.bind(slot, ks, vs, zha::summary_step(heads), layer); // once per bound global layer
r = cache.rebuild(positions, stream);       // after checkpoint restore
r = cache.attend(layer, query, rows, stream);
r = cache.release();
```

`ZhaQuery` fields match the donor: device `pos[rows]`, FP32 `q[rows][q_heads][128]`,
`q_heads` (positive multiple of `layer.heads`), `scale`, FP32 `out` or uint16 BF16 `bf16`, optional
recent-only `rel[rows][q_heads][16]` + `table[16][1024]`, `sink[rows][q_heads]`, output `gate`
with row stride `ld >= q_heads*128`. `pos` must be a consecutive causal run starting at `pos[0]`
with `pos[r] = pos[0] + r`; `attend` reads the device positions back to host and validates every
position in `0..context-1`, contiguity and `pos[0]+rows <= context` before launching any kernel
(`validate_positions`, explicit `Result` error on violation). This readback synchronizes the stream,
so ZHA calls are **not CUDA-graph-capturable** in this revision (donor graph replay is documented as
unsupported rather than silently risking out-of-range leaf/summary reads).

Public API additions from the round-4 safety pass (source-compatible with existing callers;
`ZhaOps` v1 function-pointer layout/version is unchanged): `ZhaCap::Portable`,
`ZhaLayer::owner_generation` (appended, default 0; populated by `bind`), `ZhaCache::capabilities()`
and `validate_positions()`. `ZhaOps::attend`/`ZhaCache::attend` now require a layer produced by
`bind` on an active cache (foreign, modified, unowned or post-release layers are refused), so
manually constructed layers are no longer accepted by the extension attend path.

### Capability flags and restrictions

`base_caps()` is static and reports only compiled implementation/restriction flags; it never sets
`Available`, `MappedHostSupported` or `Portable`. `ZhaOps::caps(device_index, out)` probes
`cudaDevAttrCanMapHostMemory` + `cudaDevAttrUnifiedAddressing` on the target device (returns Error
on an invalid/missing device; returns Ok with the flags unset when attributes are unsupported) and
advertises `Available` + `MappedHostSupported` + `Portable` **only** when both are usable on that
card. `ZhaCaps::Portable` is therefore a runtime mapped-host/UVA capability, not a blanket claim
that every card is supported; `Implementation` means the kernels are compiled in, and callers
still select the card through the old-GPU backend/profile whose fatbin carries that architecture. `init` repeats the
probe, stores the runtime caps, and returns `Refused` clearly if mapped pinned host memory/UVA is
unavailable; `ZhaCache::capabilities()` returns the probed caps while active and `base_caps()` (no
runtime claims) otherwise.

Flags (`ZhaCap`): `Implementation`, `OptIn`, `Lossy`, `MappedHostRequired`,
`MappedHostSupported`, `Available`, `Portable`, `SingleGpu`, `SingleSession`, `SingleSlot`,
`RequiresSpecZero`, `SupportsRebuild`, `CallerPromptChunking`, `SupportsBf16Output`,
`SupportsRelativeBias`, `SupportsSink`, `SupportsGate`.

Enforced restrictions:

- **Explicit opt-in, lossy**: only for dense causal GQA `head_dim=128`, KV heads `1..8`, two
  hardcoded native INT8 layouts (Inkling `ink=true`, Muse `ink=false`).
- **Single GPU / one session / one slot owner / spec 0** (no drafting, verify windows, tree masks,
  batch windows or multi-session sharing; `ZhaCache` owns one host region and one bind per layer).
- **Active-device binding**: `init` records the current CUDA device that owns the leaves/scratch;
  `bind`, `rebuild` and `attend` (including `ZhaOps::attend`) require the current device to match
  and return an explicit `"active CUDA device X differs from cache allocation device Y"` error
  otherwise. `release()` temporarily switches to the allocation device to synchronize/free and
  restores the caller's active device.
- **Single stream per cache**: the first `rebuild`/`attend` fixes the stream handle; a later call
  with any different stream handle returns an explicit `"single-stream restriction"` error because
  the staging buffer and per-layer tail rings/tags are shared. Concurrent calls on the same stream
  are serialized by a per-cache mutex so each call's four kernels enqueue contiguously; no two
  streams can corrupt the shared staging. Real multi-stream support requires per-stream staging and
  is not implemented.
- **Context** `1024..1048576`; **rows per attend call** `1..8192`. `rows <= 0 || rows > 8192`
  returns `Status::Error` with a chunking message instead of the donor throw.
- **Device-position validation**: every attend call reads back `pos[rows]` (D2H) and validates
  `0 <= pos[r] < context`, exact contiguity `pos[r] == pos[0] + r`, and
  `pos[0] + rows <= context` before any kernel; this bounds staged leaf rows, far-refinement rows,
  completed chunk summaries and ring slots. Out-of-range/non-contiguous positions return explicit
  errors without launching kernels.
- **Ownership generation**: `bind` stamps the layer with the cache's unique init generation;
  `ZhaCache::attend` and `ZhaOps::attend` verify the generation and every layer field against an
  active cache's bound record. After `release()` (or re-init with a new generation) old layers are
  refused with an explicit error instead of dereferencing freed leaves/scratch.
- **Caller-side prompt chunking**: prompts/prefill longer than 8192 rows must be issued as
  sequential `attend` calls of at most 8192 rows over the same consecutive positions (`remember`
  and `summarize` carry state across calls; splitting on 64-row boundaries is recommended). Not
  automatic inside `attend` because `pos` is a device pointer; the caller chunks rows and passes
  each chunk's consecutive position run. The GPU test checks two 64-row calls equal one 128-row
  batch.
- **`summary_step_bytes == zha::summary_step(heads)`** and `ks`/`vs` each point to a per-layer
  summary array of at least `summary_array_bytes(heads, context)` bytes (`step*context`); `ks != vs`.
  This intentionally fixes a donor wiring trap: Ada `museglimmer/session.cpp` passes the pooled
  multi-layer stride (`full_cs`) and offsets `ks/vs` by `full_next*step*chunk`, which mismatches
  per-layer contiguous summary arrays when more than one global layer shares the pool. Future
  Muse/Inkling adapters must allocate each layer's `ks`/`vs` as `summary_array_bytes` (or pass a
  pool base plus exact per-layer array offsets) and pass `summary_step(heads)`.
- **`available`** only compares leaf bytes against the caller-supplied pinned RAM budget; it does
  not reserve OS/vision/expert memory. Leaves are allocated for the full configured context at
  `init` and are left uninitialized for the model to fill.

`init` failure cleans up its allocations; `release()` synchronizes the allocation device
(`cudaDeviceSynchronize`, with the active device temporarily switched if needed) before freeing
leaves/scratch and returns any synchronization/free error (if the synchronize fails the cache stays
active and allocated so no in-flight kernel can use freed memory). `release()` marks the cache
inactive/unregisters its generation, allows a new `init`, and does not race with `attend`/`bind`/
`rebuild`/`ops->attend` thanks to the per-cache mutex + generation registry; `init`/re-init or the
destructor must not be called concurrently with other `ZhaCache` methods on the same object.
`ZhaCache` is non-copyable. Invalid layer/query/config calls return `Result` errors naming the
reason; `rebuild(positions)` requires `0 <= positions <= context`. After `release()`,
`initialized()`/`capabilities()` and leaf/scratch accessors report uninitialized/`base_caps()`/null.

## Algorithm (donor-identical)

Constants: `chunk=64`, `recent=1024`, `ring=recent+chunk=1088`, `max_rows=8192`,
`summary_group=16` chunks, `head_dim=128`.

`attend` enqueues four kernels on `stream`:

1. `stage_rows`: stages positions `start..pos[0]+rows-1` into the shared device stage, where
   `start = max(0, floor((pos[0]+1-recent)/64))*64`. Rows `i < pos[0]` whose ring tag matches
   (`tags[i % 1088] == i`) are copied from the device recent tail; all other staged rows are read
   from the mapped host leaves. Rows `pos[0]..pos[0]+rows-1` are always read from leaves.
2. `remember`: stores the last `min(rows, 1088)` staged rows into this layer's device tail ring and
   writes their tags, so subsequent calls hit the recent window on device.
3. `summarize`: for every chunk `c` completed by the call
   (`(c+1)*64 <= pos[0]+rows`), accumulates the FP16 mean K and mean V per head from the leaves into
   `ks`/`vs` at `c * summary_stride`, `summary_stride = summary_step(heads)*64` bytes. One block per
   chunk, 32 threads per KV head, `blockIdx.y` selects K or V.
4. `attend_rows` (grid `rows × q_heads`, 8 warps):
   - recent window `[far*64 .. pos]`, `far = max(0, (pos+1-recent)/64)`: exact INT8 attention from
     staged rows; optional relative bias `rel[qh][0..15] · table[l][pos-i]` is applied only when
     `pos-i < 1024` and only to recent rows;
   - far chunks in groups of 16: score each group chunk's FP16 mean-K summary; the highest-scoring
     chunk is refined over its 64 individual INT8 K/V rows read from the mapped host leaves; every
     other chunk contributes its mean-V summary with virtual score `summary_score + ln(64)`
     (`4.15888308336f`) and count 64;
   - warps merge log-sum-exp partials; optional `sink[qh]` is pushed with zero value; optional
     `gate` applies `v /= 1 + exp(-gate)`; output is FP32 or explicit RNE BF16.
   - Tie-break for the best far chunk is the first strictly-greater score (donor `score > top`).
   - GQA grouping: query head `head` uses KV head `head / (q_heads / kv_heads)`.

`rebuild(positions, stream)` resets every bound layer's tags to `0xffffffff` and recomputes all
completed chunks `0 .. floor(positions/64)-1` from the leaves. Stale tail rows/summaries are
ignored/overwritten, restoring a session after checkpoint restore. The GPU test verifies
`rebuild(n)` + single-row replay matches the analytic reference and the pre-restore batch row.

## Row layouts, summaries and sizes

`row_bytes(ink, heads)`:

- Inkling (`ink=true`): per KV head `[128 int8 codes][2 fp16 scales][12 pad]` -> `heads * 144` B.
  Head `h` starts at `h*144`; scales at `h*144 + 128 + {0,2}` (one per 64 channels).
- Muse (`ink=false`): `[all heads: heads*128 int8 codes][heads*2 fp16 scales]` padded to 16 B ->
  `round_up(heads*132, 16)` B. Head `h` codes at `h*128`; its two scales at
  `heads*128 + h*4 + {0,2}`.
- Scale lane mapping: channels `0..63` use scale 0, channels `64..127` use scale 1; decoded value
  = `int8(code) * fp16(scale)`.

Leaf placement per bind order index `i` (0-based, `layers` = configured global-layer count):

- Inkling: `k = base + 2*context*row*i`, `v = k + context*row`, token stride `row`.
- Muse: `k = base + 2*row*i`, `v = k + row`, token stride `2*layers*row` (per-token layout
  `[layer][K row][V row]` across all global layers).

Summary layout:

- `summary_step(heads) = ((heads * 128 * 2 / 64) + 15) & ~15` bytes per position per summary array:
  heads 1..4 -> 16 B, heads 5..8 -> 32 B (donor: Inkling 8 heads = 32 B, Muse 2 heads = 16 B).
- One completed chunk per array occupies `summary_step(heads) * 64` bytes (written region is
  `heads*128` FP16 values = `heads*256` B at offset 0 of the chunk slot; padding remains).
- Per-layer array size for a full context: `summary_step(heads) * context` bytes; K and V together
  `2 * summary_step(heads) * context` bytes per layer.
- Device scratch: shared stage `2*(max_rows+ring)*row` bytes, then per bound layer a tail ring
  `2*ring*row` bytes followed by `ring*4` tag bytes, block size `ring*(2*row+4)`.

Exact formulas (all in `zha.hpp`):

```
row            = row_bytes(ink, heads)
leaf_bytes     = 2 * layers * context * row
scratch_bytes  = 2 * (max_rows + ring) * row + layers * ring * (2 * row + 4)
summary_pool   = 2 * layers * context * summary_step(heads)
summary_chunk  = summary_step(heads) * chunk
completed_chunks(positions) = positions >= 64 ? positions / 64 : 0
```

Computed sizes (no allocations/measurements performed by this doc):

| Model layout | row | layers | Host pinned leaves @64K / 256K / 1M | Device scratch | Device summaries @64K / 256K / 1M |
|---|---:|---:|---|---:|---|
| Inkling 2 Mini (`ink=true`, 8 KV heads) | 1152 B | 8 | 1,152 MiB / 4,608 MiB / 18 GiB | 41,469,952 B (~39.55 MiB) | 32 MiB / 128 MiB / 512 MiB |
| Muse Glimmer 1.5 (`ink=false`, 2 KV heads) | 272 B | 13 | 442 MiB / 1,768 MiB / 7,072 MiB | 12,799,232 B (~12.21 MiB) | 26 MiB / 104 MiB / 416 MiB |

## PCIe traffic model (logical bytes; no measurement claim)

All leaves are `cudaHostAlloc(..., cudaHostAllocMapped)` pinned memory exposed through UVA; the
GPU reads/writes them over PCIe, there is no explicit copy in `attend`. Let `H = heads`,
`Q = q_heads`, `R = rows`, `groups = ceil(far / 16)`. Per bound layer per `attend` call:

- **Leaf population** (caller/model native cache writes, before `attend`): new K and V rows are
  written into mapped leaves, `2 * row * R` host-bound write bytes (plus any model-specific write
  path; this extension only reads leaves).
- **`stage_rows`** (host/device read from leaves into stage): every staged row that is not a tail
  ring hit is read as full K+V rows = `2 * row` bytes/token.
  `host_bytes_stage = (staged_rows - tail_hits) * 2 * row`, where
  `staged_rows = pos[0] + R - start`, `start = max(0, floor((pos[0]+1-1024)/64))*64`, and tails
  are at most `recent + chunk - 1` positions; in steady decode with warm tail the recent window
  hits the ring and only the new row(s) `2*row*R` are read from leaves. Cold start, rewind or a
  ring miss reads the recent window from leaves as well.
- **`summarize`** (host read from leaves): each completed chunk reads K and V code/scale payload
  for every KV head and token: logical `2 * (132 * H) * 64` bytes per completed chunk (132 bytes =
  128 code bytes + 4 scale bytes per head; upper-bounded by `2*row*64` with padding/cache lines).
  Chunks completed by the call: up to `ceil(R/64)+1` blocks considered, only those with
  `(c+1)*64 <= pos[0]+R`.
- **Far refinement** in `attend_rows`: for each far group each warp selects one best chunk per
  query head and reads its 64 K+V rows for that query head from the leaves:
  `groups * Q * 64 * 2 * 132` logical bytes (`132` = 128 code bytes + 4 scale bytes for the head).
  Summaries themselves are scored from device `ks`/`vs` (no PCIe). GQA query heads each refine
  independently (no sharing of the selected chunk across query heads).
- **Device-local**: `remember`, summary storage writes (`ks`/`vs`), recent attention staging and
  output writes stay on the GPU; summary pool is `2 * layer_summary_array` bytes of VRAM (not
  counted in `scratch_bytes`).

Physical PCIe traffic can exceed these logical payloads due to cache-line/sector granularity,
separate scale loads and host-memory paging. The saving is VRAM: the global layers' exact INT8
row storage moves to host RAM; the cost is the per-call PCIe traffic above. No bandwidth/latency
or model speed measurement has been made.

## Validation performed (synthetic implementation checks only)

Host test `backend_zha_test` covers formulas/sizes (including exact numbers above), all config/bind/
query/rows/rebuild/position-bounds-and-contiguity restrictions, capability flags (including
`base_caps()` never claiming runtime `Portable`/`Available`), row encode/decode layouts, FP16
summary rounding, and a host double-precision simulation of summary rebuild after restore (stale
summaries overwritten from leaves reproduce identical reference output).

GPU test `tegel_zha_gpu_test` (skip code 77 without GPU) runs:

- donor constant-channel fixture, `n=2176`, `rows=128`, both layouts, analytic reference
  (threshold `1e-5`), single-row replay equality, `rebuild(n)` + replay, and caller chunking 2×64
  rows vs 128 rows;
- random realistic channels/scales with two bound layers (non-zero leaf offsets and Muse
  interleaved stride), recent+far groups, branches (Inkling rel+table+sink; Muse gate+sink+bf16),
  compared to the host double reference (FP32 tolerance `5e-4`; BF16 relative `2e-2`);
- extension table caps/lifecycle, `extension_entry` lookup, explicit error checks (invalid
  config, duplicate/beyond-layer bind, mismatched summary_step, rows 0/8193, rebuild bounds) and
  re-init after release;
- round-4 safety checks: runtime `Portable`/`Available`/`MappedHostSupported` only on supported
  cards and invalid-device `caps` refusal, modified/foreign/unowned layer refusal, stale layers
  refused after release and re-init, out-of-range/non-contiguous device positions refused before
  launch, single-stream enforcement (second stream `attend`/`rebuild` refused), release while
  kernels are in flight synchronizes and frees safely, and on the dual-visible 3070+2070S run the
  active-device mismatch checks for bind/rebuild/attend plus device-restoring release.

Compiled legacy (CUDA 12.9, `sm_60;61;70;72;75;80;86`) and modern (CUDA 13, `sm_75;80;86`);
verified ELF cubins with `cuobjdump --list-elf`. Run on 2026-12-22:

- RTX 3070 sm_86, RTX 2070 SUPER sm_75, GTX 1080 sm_61 (testbench) and modern 3070/2070S all
  pass with identical synthetic worst absolute errors: constant Muse `5.9008798e-08`, constant
  Inkling `5.9612969e-08`, random Muse `8.346446e-05` (bf16 max_rel `0.003773`, max_abs
  `0.2487` on values of order 10+), random Inkling `0.00025570365`; replay/chunk diffs `0`.
  These are implementation checks, not model quality or speed numbers. Re-run after the round-4
  safety changes on the same three cards (legacy) plus modern 3070: all PASS, including the new
  safety/lifecycle/device-mismatch checks (dual-visible 3070+2070S run passed the active-device
  mismatch branch).

## Limitations / known gaps

- Not wired into any model adapter, CLI flag or pack loader (`--kv zha` still not accepted by
  generic paths); K/V leaf population, layer dispatch (global vs window layers), prompt/decode
  callers, summary KV-pool allocation, memory planning and restore hooks are Z2/Z3 work.
- Single GPU/session/slot, `spec 0`, no batch/tree masks. Single stream per cache: multi-stream
  staging/ring buffers are not implemented (a second stream handle is rejected, not queued).
- Device positions are read back and stream-synchronized on every attend for range/contiguity
  safety, so CUDA graph capture/replay of ZHA calls is unsupported (and each attend incurs a host
  sync; no speed claim).
- `ZhaCache` requires the active CUDA device to stay on the allocation device for bind/rebuild/
  attend; release temporarily switches to the allocation device and restores the caller's device.
  Re-init/destructor are not concurrent with other `ZhaCache` methods; concurrent `ops->attend`
  and stale-layer checks are generation-guarded.
- `ZhaLayer::owner_generation` is appended; `ZhaOps::attend` refuses manually constructed or
  unbound layers (only layers from `bind` on an active cache are accepted). `ZhaOps` v1 signature
  is unchanged.
- Hardcoded two native INT8 layouts/head_dim 128; no Qwen35 head_dim 256 / MLA / FP8 support.
- Approximate/lossy; no quality (KLD/PPL/needle/task) or speed/PCIe measurements; relative bias
  applies only to recent rows (`pos-i < 1024`), selected chunk scoring ignores bias, non-selected
  summaries use mean K/V with ln(64) weight.
- Pinned leaf memory is allocated for the full context at init and is caller-budgeted; host
  mapped memory/UVA required (refused cleanly if unavailable; `Portable` is runtime-probed).
  Leaves are uninitialized after `init`.
- Summary arrays must be per-layer contiguous with exact `summary_step(heads)`; pooled adapters
  must pass the right base/stride (see donor Muse mismatch note above).
- `ZhaCache` is non-copyable/non-movable and owns one host/device allocation set; no sharing
  across entries.

## Remaining Z1-Z6 work

- **Z1 (remaining)**: model-side registration of `zha::ops()` via `extension_entry`/arch registry
  when an adapter exists; keep capability/refusal reporting through doctor/model plan; capture
  validation; optional automatic prompt chunk splitting helper; graph-capture-compatible position
  validation design if capture becomes a requirement (current host readback synchronizes).
- **Z2 Inkling2 integration**: add `zha` as experimental/lossy `kv_formats`, enforce `--spec 0`,
  `--max-running 1`, single GPU/session, context/row limits; allocate host pinned leaves and
  per-layer summary arrays in the KV pool/memory plan; route global layers (Inkling `ink=true`,
  8 KV heads, row 1152, summary_step 32) to `attend` with FP32 output, relative bias table, sink;
  keep window layers on existing attention; rebuild on restore/cells; prompt chunk <=8192.
- **Z3 MuseGlimmer integration**: same for `ink=false`, 2 KV heads, row 272, summary_step 16,
  output gate + BF16 output; fix the donor pooled summary stride when binding layers; port only
  ZHA hunks, not unrelated donor prompt changes.
- **Z4 accuracy protocol**: phase-0 <=1024-token equivalence vs `--kv int8` (recent-only exact
  path), then paired NLL/KLD/needle/task deltas vs `--kv int8`/`fp16` on long contexts; greedy
  determinism fixed placement; checkpoint restore equivalence; gate acceptance explicitly (must
  not claim lossless).
- **Z5 speed/memory benchmark**: solo 3070/2070S/1080 benchmark-grade metadata (actual prompt
  tokens, depth, >=128 generated, cold cache, flags/profile), host pinned RSS + VRAM before/after,
  PCIe traffic where measurable, and expert-placement side effects; abort any prefill run pacing
  <100 tok/s; report ZHA vs int8/fp16; no smoke-test throughput claims.
- **Z6 expansion**: only after Z1-Z5: parameterize `head_dim`/layout descriptors for qwen35 dense
  (head_dim 256) or other models if justified; update support matrix/docs/defects.
