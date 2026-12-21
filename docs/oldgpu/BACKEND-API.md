# Inferrum backend T0 drafter / ZHA API (D0)

This note documents the T0 host boundary additions for D0 (API-only: no kernels, model config or
backend arch wiring). Stage ABI version is `kStageApiVersion = 2`; the appended fields/values keep
default initialization of existing `DrafterOps`/`DrafterPlan` code source-compatible.

## Drafter kinds, capabilities and arms

`include/basalt/backend/stages/drafter.hpp`:

- `DrafterKind` covers every upstream arm. Existing values are preserved
  (`Mtp=0`, `DFlash2=1`, `DSpark=2`, `Lookup=3`, `Custom=4`); appended arms are
  `DMTp=5`, `DFly2=6`, `UBTree=7`, `Assistant=8`, `NextN=9`, `Composite=10`.
  `drafter_kind_name()` / `drafter_kind_from_name()` roundtrip canonical lowercase names
  (`mtp`, `dflash2`, `dspark`, `lookup`, `custom`, `dmtp`, `dfly2`, `ubtree`, `assistant`,
  `nextn`, `composite`); `drafter_kind_bit()`/`drafter_kind_valid()` expose mask helpers.
- `DrafterCaps` is a POD capability descriptor with default refusal (no kinds, `max_window=0`,
  all optional flags false):
  - explicit `supported_kinds` bitmask, `max_window`, `max_draft`;
  - `tap_layers` (bit L = target layer L, layers 0..63; helpers `drafter_caps_has_tap`);
  - `verify_req` bits (`DrafterVerifyReq`: target window, tree mask, target taps, rollback,
    per-row positions);
  - exactness flags `exact_greedy` / `exact_sampled`, plus `multi_layer`, `multi_slot`,
    `tree_verify`, `draft_vocab`, `host_only`, `deterministic`.
- `DrafterArmDesc` describes one offered arm (`kind`, selector `name`, required `pack_section`,
  its `DrafterCaps`, `available`, `is_default`, model `flags`). `drafter_arm_name()` falls back
  to the canonical kind name when `name == nullptr`.
- `DrafterOps::caps` is an optional plan-time (host-only, never per-token) capability callback
  appended after the legacy plan/step/batch_step/commit callbacks. Legacy/fake backends leave it
  null; `device_drafter_caps(Device&)` then returns empty caps. Real old-GPU backends keep their
  drafter `info.available = false` and null callbacks until a model extension implements one.
- `DrafterSelectPolicy` (`allow_lossy = false`, `require_multi_slot = false`) and
  `drafter_arm_check()` / `drafter_select_arm()` validate an explicit request or pick an
  eligible default/first arm. Selection refuses (with an actionable message and cleared
  `DrafterSelection`): unknown or unavailable arms, kinds not advertised by the backend, zero/
  overflowing windows or draft counts, missing target tap layers, missing verify features,
  tree/multi-slot/draft-vocab requirements, and lossy arms unless `allow_lossy` is set.

### What stays model-extension owned

Generic T0 only carries the enum/names, capability and arm descriptors, selection/refusal policy,
and the legacy simple `DrafterOps`/`DrafterPlan`/`DrafterArgs` contract. Complex drafters stay
model-owned extensions via `include/basalt/models/<model>/backend_ext.hpp` (POD function-pointer
structs registered through `OpTable::extension`; see `include/basalt/backend/ext.hpp`):

- per-pack weight sections, multiple drafter layers, conv/selector/head/top-k weights and draft
  vocabulary maps;
- target hidden-state taps (`tap_layers`), per-layer KV rings/state, per-slot state handles,
  checkpoint/restore and captured-graph preparation/warmup;
- branching tree state/masks (UBTree), rollback semantics, verification requirements
  (`verify_req`) and target verify-window integration;
- composite/cascade sequencing (e.g. DMTp = MTP first token + block drafter behind it).

Host suffix lookup (`DrafterKind::Lookup`, `host_only=true`) is the only host-owned arm and needs
no GPU kernels. Model adapter pack-section detection and arm-list population are D2 work.

## KV format ZHA

`include/basalt/backend/types.hpp`:

- `KvFormat::Zha` is appended after `KvFormat::K8V5` (value 7; existing values preserved).
  `kv_format_name(KvFormat::Zha)` is `"zha"` and `kv_format_from_name("zha")` roundtrips.
- Parsing is never acceptance. `KvFormatCaps` defaults to empty (refuses every format);
  `KvFormatCaps::legacy()` advertises only `F32`/`F16`/`INT8` and explicitly omits opt-in ZHA;
  `advertise()`/`withdraw()`/`supports()` manage explicit bits. `kv_format_from_name_advertised()`
  returns nullopt unless the caps advertise the parsed format. `kv_format_is_opt_in()` marks Zha.
- `CodecProfile::kv_formats` defaults to legacy; `codec::supports_kv()` consults it. Generic old-GPU
  profiles and arch codecs refuse Zha; a model/backend must explicitly advertise Zha through
  `KvFormatCaps`/`CodecProfile::kv_formats` or its `CodecOps::supports_kv` callback (and the model's
  `kv_formats()` list) before it is usable. `device_kv_format_caps(Device&)` queries only formats
  the backend explicitly advertises. The scalar KV reference path refuses Zha clearly.
- ZHA attention/KV layout and its `ZhaOps`/model-extension contract, conversion/flag wiring and
  accuracy/perf gates remain follow-up Z/D work; no generic path accepts `--kv zha` today.

## Tests

`tests/backend/backend_caps_test.cpp`, `backend_codec_test.cpp`, and
`backend_drafter_test.cpp` cover all kind/name roundtrips, numeric preservation, caps/arm
selection and refusal edge cases, default/unavailable backends, ZHA roundtrip and explicit
capability refusal. `tests/backend/run_host_tests.sh` includes the new drafter test.

## Follow-ups (D2-D7)

- D2 model adapters: pack-section detection, arm descriptor population, `auto`/explicit selection
  via the helpers, logs/refusal messages, flag schema consistency.
- D3 host suffix lookup integration across old backends and greedy identity/speed gates.
- D4 verify/tap contract and capture-safe warmup for model verify extensions.
- D5 first neural arm (MTP for Mistral5/Qwen4/Qwen35moe or dense fallback) as a model extension.
- D6 block drafters DFlash2/DMTp/DSpark with per-arm parity/memory/bench gates; multi-arm only when
  memory allows. D7 CI/docs/support matrix and benchmark metadata gates.
- ZHA: `ZhaOps` model-extension ABI/layout, model registration, flags/conversion docs and GPU
  quality/perf gates (Z0-Z6).
