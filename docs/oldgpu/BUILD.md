# Tegel old-GPU build (CUDA 12.9 legacy + CUDA 13 modern)

Fork-owned build documentation for the two release profiles. Toolchain
installation (g++-13, CUDA 12.9 glibc math header patch) is in
[TOOLCHAIN.md](TOOLCHAIN.md). Which quantization types run fast is in [TENSOR_TYPES.md](TENSOR_TYPES.md).
How much VRAM, RAM and disk each model needs, and what a PC with 16 GB of RAM can expect: [MEMORY.md](MEMORY.md).
Which speed techniques each model has, which it lacks, and where to begin with a new model: [TECHNIQUES.md](TECHNIQUES.md).

This page is the developers' record of how the build was brought up. To build and run a model, follow the
[README](../../README.md): it has the cards, drivers, toolkits, build steps and measured speeds. Models run on
GTX 10, RTX 20 and RTX 30 cards today, on the old-GPU runtimes in `src/oldgpu` and `src/models/<model>`. The commands
below name the toolkits as `$HOME/opt/cuda-12.9` and `$HOME/opt/cuda-13.0`; put your own paths in.

## Profiles and arch lists

| `TEGEL_PROFILE` | resolved from | `CMAKE_CUDA_ARCHITECTURES` | per-arch backend libs | notes |
| --- | --- | --- | --- | --- |
| `auto` (default) | CUDA < 13 -> `legacy`; CUDA >= 13 -> `modern` | profile default | profile default | see below |
| `legacy` | explicit | `60-real;61-real;70-real;72-real;75-real;80-real;86-real` | `pascal` (`60/61`), `volta` (`70/72`), `turing` (`75`), `ampere` (`80/86`) | CUDA 12.9 only; cuBLAS 12 has sm_60/61/70/75/80/86. Volta: the 13 kernel test programs pass on a Tesla V100 (sm_70) and three models ran there on 103acc477 ([speed](SPEED.md)); sm_72 has not run |
| `modern` | explicit | `75-real;80-real;86-real` | `turing` (`75`), `ampere` (`80/86`) | CUDA 13 or newer; no Pascal/Volta |
| `upstream` | explicit | upstream default `120`/`121` | none (host backend core only) | upstream Basalt single-CC donor/reference build; accepts CUDA >= 13.0.2 as upstream requires |

`-DCMAKE_CUDA_ARCHITECTURES=<subset>` may narrow a profile (e.g. `-DCMAKE_CUDA_ARCHITECTURES=86-real`
for a quick sm_86 dev configure); only sm_60/61/70/72/75/80/86 are accepted, with the profile's
subset applied to the per-arch backend libraries. sm_89/90/100/103/110/120/121 are rejected in
old-GPU profiles (use `-DTEGEL_PROFILE=upstream` for upstream Blackwell donor builds).

A list with `75` holds the integer prompt kernels of sm_75 twice: with the tensor core instructions for RTX 20, and with byte dot
products for GTX 16, which reports sm_75 too but has no tensor cores. The second form is the library `mmq_dots`, whose modules only
such a card loads. It takes 42 MB of a program of 283 MB with code for sm_75 and sm_86 and six models (b1aa53c65 on ebe81a749). Lists
without `75` have no `mmq_dots`; the GTX 10 kernels cannot serve a GTX 16, since sm_61 machine code does not run on sm_75.

`cmake/oldgpu.cmake` validates every arch against `nvcc --list-gpu-arch` and `--list-gpu-code`,
sets `BASALT_CUDA_ARCHS` (numeric list), `BASALT_CUDA_ARCH_IMAGES` (`sm_XX` list),
`BASALT_CUDA_ARCH_A` (profile arch list for upstream targets that request it), and defines
`BASALT_TEGEL_OLDGPU=1`, `BASALT_TEGEL_PROFILE_LEGACY=1` or
`BASALT_TEGEL_PROFILE_MODERN=1`. It also fails early on CUDA 12.x + GCC > 14 and on the
CUDA 12.x + glibc C23 math header conflict.

## Configure commands

From the checkout, with the path of your own toolkit: NVIDIA's packages put them into `/usr/local/cuda-12.9` and `/usr/local/cuda-13.0`.
These commands need CMake 3.24, so Ubuntu 24.04's own will do; the README's presets need 3.30. Legacy (CUDA 12.9, g++-13):

```sh
cmake -S . -B build-legacy -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=$HOME/opt/cuda-12.9/bin/nvcc \
  -DCMAKE_C_COMPILER=gcc-13 \
  -DCMAKE_CXX_COMPILER=g++-13 \
  -DCMAKE_CUDA_HOST_COMPILER=g++-13 \
  -DTEGEL_PROFILE=legacy \
  -DBASALT_PYTHON_ENV=OFF \
  -DBUILD_TESTING=ON
```

Modern (CUDA 13.0, g++ 13 to 15):

```sh
cmake -S . -B build-modern -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=$HOME/opt/cuda-13.0/bin/nvcc \
  -DTEGEL_PROFILE=modern \
  -DBASALT_PYTHON_ENV=OFF \
  -DBUILD_TESTING=ON
```

`-DBASALT_PYTHON_ENV=OFF` is for scoped/source builds without running `uv sync`; omit it for a
normal server build. `-DBASALT_MODELS=qwen4exp` (or another id) scopes the build; the default is
all models.

Expected configure lines:

```
-- tegel: profile legacy, CUDA 12.9.86, CUDA arch 60-real;61-real;70-real;72-real;75-real;80-real;86-real
-- tegel: backend libs basalt_backend_pascal;basalt_backend_volta;basalt_backend_turing;basalt_backend_ampere;basalt_backend_common (profile legacy; builtin: .../generated/builtin_backends.inc)
```

and for modern:

```
-- tegel: profile modern, CUDA 13.0.88, CUDA arch 75-real;80-real;86-real
-- tegel: backend libs basalt_backend_turing;basalt_backend_ampere;basalt_backend_common
```

## CMake scaffold (fork-owned files)

Files added/changed by T1:

- `cmake/oldgpu.cmake` (new): profiles, arch validation, toolchain/header checks.
- `cmake/backend_targets.cmake` (new): per-arch backend static libraries, generated
  `builtin_backends.inc`, link helper, backend host tests, arch probe and coverage targets.
- `cmake/target_arch.cmake` (marked `TEGEL-BEGIN/END` seam): calls
  `basalt_oldgpu_target_arch()` for non-`upstream` profiles; the upstream single-CC block is kept
  intact behind `TEGEL_PROFILE=upstream`.
- `cmake/requirements.cmake` (marked seam): accepts CUDA >= 12.9 for old-GPU profiles and rejects
  CUDA 12.x + GCC > 14 with a one-line message; calls the pre-project toolchain checks.
- `CMakeLists.txt` (marked seams): includes `oldgpu.cmake` before `requirements.cmake` and
  `backend_targets.cmake` after the manifest/ISA helpers and before `model_libs.cmake`.
- CUDA 12.9 runtime API port: `include/basalt/prefill/cpu_rows.hpp`,
  `src/models/deepseek41/prompt_host.cpp` (CUDA 13's 8-argument `cudaMemcpyBatchAsync` vs CUDA
  12.9's 9-argument form with `size_t* failIdx`; 12.9 path passes `failIdx` and mutable source
  pointers; marked `TEGEL-BEGIN/END`). `include/basalt/core/memcpy_batch.hpp` was already
  guarded by `CUDART_VERSION >= 13000` and is unchanged.
- `tools/backend/arch_probe.cu`: tiny EXCLUDE_FROM_ALL CUDA target compiled for the active
  profile arches (proves all profile arches compile and produces a fatbin for coverage checks).
- `tools/backend/check_arch_coverage.py`: cuobjdump based ELF/PTX arch coverage checker.
- `docs/oldgpu/*`: these docs. What Tegel writes to an SSD, and what that costs the drive: [SSD_WEAR.md](SSD_WEAR.md).

### Backend library layout and registration hook

`cmake/backend_targets.cmake` creates:

- `basalt_backend_common` — `src/backend/*.cpp|*.cu`, `src/backend/common/**`,
  `src/backend/cuda/**` if present, else a generated placeholder. Public include dirs:
  `include/` and `${CMAKE_BINARY_DIR}/generated` (for `builtin_backends.inc`), plus
  `warnings`, `platform` and `CUDA::cudart_static`.
- `basalt_backend_<family>` — one STATIC library per enabled family with
  `CUDA_ARCHITECTURES` = that family's arch list (`pascal` `60-real;61-real`, `volta`
  `70-real;72-real`, `turing` `75-real`, `ampere` `80-real;86-real`), compile definition
  `BASALT_BACKEND_ARCH_<FAMILY>=1`, and sources globbed recursively from
  `src/backend/arch/<family>/` (`*.cpp|*.cc|*.cxx|*.cu`, `CONFIGURE_DEPENDS`). An empty family
  gets a generated placeholder static library and no registration line.
- `<build>/generated/builtin_backends.inc` — one `BASALT_BUILT_BACKEND(<family>)` line per
  enabled family that has real sources; an empty file (comment only) until T4/T6/T7 add backends.
- `BASALT_BACKEND_ARCH_LIBS` / `BASALT_BACKEND_LIBS` cache variables.
- `tegel_link_backends(<target>)` — links the backend libraries with a
  `$<LINK_GROUP:RESCAN,...>` on GNU/Clang linkers (registry in common calls per-arch
  `make_backend()`, arch libs call common helpers). The deferred finalize function links
  `basalt`, `basalt-bench`, `basalt-device`, `basalt-vision`, `basalt-load`, `basalt-plan`,
  `engine_session_test`, `load_summary_test`, `flag_dump` and backend host tests when they exist.
  Extra executables can be added through `BASALT_BACKEND_EXTRA_LINK_TARGETS`.
- Tests: any top-level `tests/backend/*_test.cpp` becomes executable `backend_<stem>` and ctest
  `backend_<stem>` with label `cpu`, linked against `basalt_backend_common` + backend libs.
  (Arch GPU tests under `tests/backend/arch/**` are left to their owning task/CMake hook.)
- GPU tests (label `gpu`) cover upstream's kernels too, and many of those need a newer card than the one they run on.
  A test whose very first kernel launch finds no code for the card counts as skipped (77, `tests/common/missing_kernel.cpp`,
  linked into every test program), unless a check before it failed: a test with CPU checks before its first launch notes
  their failures with `failed_checks()` (`tests/common/failed_checks.hpp`). A missing kernel after that, one an old-GPU
  build refuses, and any other nonzero exit is a failure. A test that needs a newer card asks `card_below()`
  (`tests/common/card_below.hpp`) at its start, one that needs it for a part asks before that part; a test on two cards
  asks for each.
- A test that passes on the old cards is registered with `basalt_gpu_test(MUST_RUN NAME ...)`: a missing kernel always fails
  it. The engine's own programs never carry the check, so a test that drives them cannot be skipped for a kernel either.

The T0 drafter capability/arm descriptors and KV ZHA opt-in contract (D0) are documented in
[BACKEND-API.md](BACKEND-API.md).
- `tegel_arch_probe` (EXCLUDE_FROM_ALL) and custom targets `tegel_probe_coverage`,
  `tegel_arch_coverage` (optimistically run the coverage script on the probe or `basalt`).

Notes for T0/T2/T4/T6/T7:
- T0's `src/backend/{registry,device,plan}.cpp`, `src/backend/common/**`,
  `src/backend/cuda/**` are picked up automatically; put host boundary tests in
  `tests/backend/*_test.cpp`.
- Per-arch sources go in `src/backend/arch/<family>/`; a family turns on in
  `builtin_backends.inc` as soon as it has any `.cpp/.cu` file there, so `registry.cpp` can
  expand the include directly (expected entry: one `make_backend()` per enabled family in
  `basalt::backend::arch::<family>`).
- Never put the same non-template source in two family directories; shared helpers stay in
  `basalt_backend_common`.

## Scoped build and toolchain proof (T1 validation)

This section is from before the full program built for sm_60..86, which it does now
([full build](#old-gpu-full-build-wave-3-agent-buildfix)). T1 validated the toolchain/CMake with host
CPU targets, the host-only backend libs, the cublas bridge compile and a real CUDA fatbin probe. Both profiles succeed:

```sh
# legacy (CUDA 12.9 + g++-13)
cmake --build build-legacy -j 4 --target \
  basalt_backend_common basalt_backend_pascal basalt_backend_volta \
  basalt_backend_turing basalt_backend_ampere \
  platform_compiler_test kernels_header_tests spec_tests \
  cublas_library tegel_arch_probe

# modern (CUDA 13 + system g++-15)
cmake --build build-modern -j 4 --target \
  basalt_backend_common platform_compiler_test kernels_header_tests tegel_arch_probe
```

The legacy build produced `sm_60,61,70,72,75,80,86` cubins in `tegel_arch_probe`; the modern
build produced `sm_75,80,86`. Run the coverage tool or CMake targets:

```sh
python3 tools/backend/check_arch_coverage.py --profile legacy \
  --cuobjdump $HOME/opt/cuda-12.9/bin/cuobjdump build-legacy/tegel_arch_probe
python3 tools/backend/check_arch_coverage.py --profile modern \
  --cuobjdump $HOME/opt/cuda-13.0/bin/cuobjdump build-modern/tegel_arch_probe
cmake --build build-legacy --target tegel_probe_coverage
cmake --build build-legacy --target tegel_arch_coverage   # needs full basalt binary
```

`check_arch_coverage.py` options: `--profile legacy|modern`, `--arches 60,61,...`, `--forbid
...` (default Ada/Blackwell `89,90,100,101,103,110,120,121`; `--allow-forbidden` disables),
`--union` (expected set across multiple files instead of every file), `--require-ptx`,
`--cuobjdump PATH`, `--json`. Default mode requires every input file to contain every expected
ELF cubin. Legacy expected: `sm_60,61,70,72,75,80,86`; modern expected: `sm_75,80,86`.

Host/CPU tests built and passed: `platform_compiler_test`, `kernels_header_tests`, `spec_tests`
(cuda 12.9/g++-13); `platform_compiler_test` and `kernels_header_tests` (CUDA 13/g++-15).
`cublas_library` compiled under CUDA 12.9/g++-13 without changes: `src/platform/cublas_library.cpp`
derives the soname from `CUBLAS_VER_MAJOR` (`cublas_v2.h` from 12.9 => 12 =>
`libcublas.so.12`/`libcublasLt.so.12`; from 13.0 => 13 => `libcublas.so.13`).
`docs/building.md`/`docs/platforms.md` upstream text still describes cuBLAS 13; the legacy
artifact needs the CUDA 12 cuBLAS libraries on the loader path (its RUNPATH points at the 12.9
toolkit for source builds; set `-DBASALT_CUDA_RUNPATH=OFF` for release packaging).

Compatibility guards were also syntax-checked with both toolkits:
- `include/basalt/prefill/cpu_rows.hpp` with CUDA 12.9/g++-13 and CUDA 13/g++-15 (`-c` probe).
- `src/models/deepseek41/prompt_host.cpp` with CUDA 12.9/g++-13 and CUDA 13/g++-15
  (`-fsyntax-only`).
- `src/models/qwen4exp/prefill/cpu_experts.cpp` (uses `copy_cpu_inputs`) with CUDA 12.9/g++-13.

## Old-GPU full build (wave 3, agent-buildfix)

The full `basalt` executable links under the old-GPU profiles. The reference upstream/Blackwell
profile (`TEGEL_PROFILE=upstream`) is unchanged: every source substitution and arch override
below is gated on `BASALT_TEGEL_OLDGPU`.

### Blocker fixes

- **`src/core/region_copy.cu`**: `Batch` is a by-value kernel parameter; 256 regions were 6160
  bytes, above the 4096-byte pre-sm_70 parameter limit. `kLaunchRegions` is now 160 (8 + 160×24 =
  3848 bytes; `static_assert` guards both `Batch` and `SpanBatch`). Packing offsets and gather /
  scatter semantics are unchanged; a checkpoint of ~290 regions runs as 2 launches (upstream's
  `kLaunchSpans = 64` already uses the same parameter-space batching style). Verified
  `region_copy.cu` and the whole `core` library compile for sm_60/61/70/72/75/80/86 with CUDA 12.9
  (and sm_60/75/86 directly).
- **`include/basalt/kernels/dp4a.hpp`**: `DP4A` uses `__dp4a` on sm_61+ and a scalar signed
  4×int8 multiply-accumulate on sm_60; `spin_pause()` uses `__nanosleep(100)` on sm_70+ and a
  compiler barrier below. `mxfp4_cpasync.cuh` and `mxfp4_down_sparse.cuh` (included by
  `iq_kernels.cu`) fall back to synchronous shared-memory copies when `cp.async` is unavailable
  (< sm_80). `iq_kernels.cu` compiles for sm_60/61/70/72/75/80/86 with CUDA 12.9.
- **`cp.async.bulk.prefetch` (sm_90+)** falls back to ordinary `prefetch.global.L2` hints below
  sm_90 via `include/basalt/kernels/prefetch.hpp` (`native_bf16.cu`, qwen4exp
  `verify_kernels_gdn.cuh` / `attn_chain_kernel.cuh` / `hc_fused_prims.cuh`, inkling2
  `glue.cu`/`ops.cu`).
- **`src/kernels/cuda/dense_ops_rows.cuh`**: `gdn_gating_proj_kernel` has a cluster-free
  `GP_S = 1` path under `BASALT_TEGEL_OLDGPU` (no `__cluster_dims__` / `cg::this_cluster`);
  same K order and arithmetic, deterministic.
- **Stubbed Blackwell/TMA/cluster prompt and model targets** (`src/oldgpu/stubs/`, a model's own in `src/models/<model>/oldgpu/`,
  selected in CMake only for old-GPU profiles; original sources are kept unchanged for upstream builds):
  - prompt GEMM targets: `prefill_fp8` (`prefill_fp8_stub.cu`), `prefill_q8`
    (`prefill_q8_stub.cu`), `prefill_fp4` (`prefill_fp4_stub.cu`), `prefill_mxfp8`
    (`prefill_mxfp8_stub.cu`), `prefill_i8` (`prefill_i8_stub.cu`), `fp8_tma`
    (`fp8_tma_stub.cu`), `window_gemm` (`window_gemm_stub.cu`). Host size/formula helpers
    (`act_bytes`, `plane_bytes`, `a4_bytes`, `k_chunk`, mxfp8 `*_fits`→false, …) are kept;
    launches log an explicit "unavailable in an old-GPU build" error and exit instead of silently
    launching a missing kernel. `window_gemm::workspace_need` reports 0.
  - `kernels`: `gdn_window_stub.cu` (`dec_gdn_rec_supported` false; `dec_gdn_rec*` refuse),
    `gdn_prompt_stub.cu` (`gdn_prompt_supported` false; `gdn_work_bytes` exact; recurrence
    refuses). `gdn_commit.cu` remains the real implementation.
  - `qwen4exp`: `prompt_attn_stub.cu` (replaces `qsa_prompt_attn.cu`,
    `qsa_dec_attn.cu`, `qsa_prompt_union.cu`; capability queries return false, launches refuse),
    `peer_tiles_stub.cu` (null tile kernels; `dec_moe_peer_tile_ok()` sees null and
    returns false), `hc_fp8_mix_stub.cu` (`hc_fp8_mix_has` false), and the fused
    hyper-connection read (`hc_fused_stub.cu` + `hc_fused_a3b_stub.cu`;
    `hc8_enabled`/`hc8_only`/`hc_fused_supported` false, `hc8_register` nullptr so model loading
    keeps BF16 matrices and callers take the `fused_gr` BF16 fallback). `hc8_gr.cu` and
    `mid_chain.cu` have small guarded old-GPU branches returning false/refusing;
    `qwen4exp/prefill/kernels_body_entry.inc` refuses the sm_89+ FP8 `gr_up_mix_f8` /
    `hc_read_f8` prompt forms so no FP8 MMA is emitted. `qwen4exp_kernel_stack.hpp` generation
    tolerates the host-only stub archives (`cmake/check_kernel_stack.cmake` skips archives with no
    kernels; still requires at least one kernel archive).
  - `kernels`: `moe_tile_stub.cu` (`tile_layout_ok` false; the tile launches refuse).
  - `museglimmer`: `stq_mxfp8_stub.cu` (`prepare_device` no-op, MXFP8 calls throw),
    default prompt mode is `Fp16` under old-GPU (`stq_prompt.cu`) and `attn_prompt.cu` is a
    refusing stub (TMA/mbarrier).
  - `mistral5`: `sdsa.cu` old-GPU branch refuses (Blackwell FP8 block-scaled MMA); `ops.cu`
    builds the mbarrier/TMA `gdp_scan_prompt_kernel` only for upstream profiles and the old-GPU
    entry throws; `streams.cu` excludes the cluster `step_kernel` and uses the cluster-free
    `step_rows_kernel<false>` path. The upstream runtime is not used here: old-GPU builds run the model with
    `src/models/mistral5/oldgpu`.
  - `inkling2`: the cluster `attn_fused_kernel` is excluded under old-GPU; `attention_window`
    uses the existing split decode attention path. The upstream runtime is not used here either: old-GPU builds run
    the model with `src/models/inkling2/oldgpu`.
  - `deepseek41`: `index_key_kernel` has a cluster-free fallback with the same launch geometry and
    reduction order; MXFP4 tensor-core indexer kernels are excluded and the `Fp8` indexer path
    refuses on old-GPU (the Fp16 indexer path remains).
- **CMake arch policy**: `cmake/oldgpu.cmake` derives `TEGEL_UPSTREAM_CUDA_ARCHS` (the profile's
  sm_80/86 subset); `cmake/backend_targets.cmake` applies it through a deferred function to
  upstream CUDA targets (shared kernels, prefill libs, model libs), while per-family backend
  libraries, `core`, and `tegel_arch_probe` keep the full profile arch list
  (`TEGEL_KEEP_PROFILE_ARCHS`). Upstream/Blackwell single-CC builds are untouched.

### Verified builds and host tests

- **Full executable, modern profile (default arches sm_75/80/86)** (`CUDA 13.0.88`, system
  g++ 15.2, `-DTEGEL_PROFILE=modern -DBUILD_TESTING=ON -DBASALT_PYTHON_ENV=OFF`):
  `ninja basalt` builds all 11 model libraries and links `bin/tegel` (v0.10.0, 260 MB).
  `qwen4exp_kernel_stack.hpp` is generated (1248-byte stack limit).
  `bin/tegel --version` and `--list-flags` pass; `check_arch_coverage.py --profile modern`
  reports `ELF: sm_75,sm_80,sm_86; OK (modern)`. The same tree also links with the narrowed
  `-DCMAKE_CUDA_ARCHITECTURES=86-real` configure (147 MB binary, 1248-byte stack limit) and
  passes `--arches 86` coverage.
- **Host tests** (same build): 13/13 pass (`backend_backend_{caps,codec,ext,plan,registry}_test`,
  `backend_host_gating_test`, `doctor_test`, `platform_compiler_test`, `spec_tests`,
  `spec_draft_vocab_test`, `spec_draft_ctx_test`, `program_header_tests`,
  `kernels_header_tests`), plus `version_flag_test`, `list_flags_test`, 10 `qwen4exp_*_test` host
  tests, `tokenizer_test`, `flag_rules_test`, `vision_preprocess_test`; `inkling2_tokenizer_test`
  skips (needs external vocab/pack files).
- **Legacy toolchain check** (`CUDA 12.9.86`, local g++-13, `-DTEGEL_PROFILE=legacy`):
  `core` builds with cubins for sm_60/61/70/72/75/80/86; `region_copy.cu` and `iq_kernels.cu` also
  verified directly for sm_60 (and region_copy for sm_75/sm_86).
- **Legacy profile (`CUDA 12.9.86`, local g++-13, default arches `sm_60;61;70;72;75;80;86`)**:
  configure succeeds; `core` builds with cubins for every legacy arch (verified with
  `cuobjdump --list-elf`); `region_copy.cu` and `iq_kernels.cu` compile directly for sm_60 (and
  region_copy for sm_75/sm_86); legacy stubs (`prefill_i8`, `fp8_tma`) and `kernels_tile` compile
  under the legacy toolchain. `basalt` with all models builds and links for all seven architectures
  (480 MB), and `check_arch_coverage.py --profile legacy` reports them all.

### Versions and tags

Tegel has numbers of its own since 0.16.0, which follows v0.10.0-tegel.5. The version stands in `project()` in `CMakeLists.txt`; the program
(`tegel --version`), the server and the web page take it from there. A release has the tag `tegel-vX.Y.Z`: Basalt's tags (`v0.10.0`) are in
the same history, and Basalt may use the same number one day. Pushing the tag starts `.github/workflows/release.yml`, which refuses a tag
that differs from the version, packs `tegel-vX.Y.Z-linux-x64-gtx10.tar.gz` and the other archives with `tools/package_release.py`, and puts
them into a draft release named "Tegel X.Y.Z". A person tests the archives and publishes it.

The Basalt release that Tegel is based on is named in the [README](../../README.md#tegel-and-basalt) and in the page's About
(`BASALT` in `serve/web/app.js`). [The changelog](../changelog/index.md) has Basalt's versions, not Tegel's.

### Before a release

Build both profiles from a clean checkout with the configure commands above: all models, and without
`-DCMAKE_CUDA_ARCHITECTURES`. A narrowed list proves only itself: while every legacy build was made with `61-real`
alone, a kernel file that did not compile for sm_70 went unseen. `tegel_arch_coverage` builds `basalt` and checks that it
holds code for every card of the profile:

```sh
cmake --build build-legacy --target tegel_arch_coverage && mv bin/tegel basalt-legacy   # both profiles link bin/tegel
cmake --build build-modern --target tegel_arch_coverage && mv bin/tegel basalt-modern
```

Run the Python tests with pytest from the repository root. `python -m unittest` skips three modules that hold plain test
functions (`serve/tests/test_signal_isolation.py`, `tools/test_model_metadata.py`, `tools/test_package_release.py`), and
the server's own environment has no pytest:

```sh
uv sync --group test && .venv/bin/python -m pytest -q
```

### Compromises / known gaps (old-GPU profile)

- Upstream CUDA targets are compiled for the sm_80/86 subset of the profile (`core` carries sm_60..
  86 for the runtime core; per-family backend libs carry their own archs). A model without an old-GPU
  runtime of its own (`ModelAdapter::before_sm80`) is refused at the start when one of the cards is older
  than sm_80, with the models that run on it. A model with such a runtime is refused on a card that a narrowed
  `CMAKE_CUDA_ARCHITECTURES` left out.
- The upstream prompt and decode kernels for Blackwell stay stubbed: prompt GEMMs, `window_gemm`,
  GDN/QSA/hyper-connection kernels and TMA attention paths refuse at runtime with a clear message. The
  models of the README's table do not use them on old cards: they run on the old-GPU runtimes.
- Of the models with a runtime of Tegel's (Qwen4, Mistral 5, Inkling 2, Muse Glimmer) only the files of Basalt's that this runtime
  uses are compiled, and of the shared kernels only those some program part uses (`cmake/oldgpu_kept.cmake`). Programs that
  test nothing but left-out files are not defined, nor are their tests.
- `region_copy.cu` chooses smaller launch batches rather than a device-buffer descriptor: this
  avoids adding stream-ordering / capture lifetime hazards to the checkpoint copy path; ~290
  regions still take only 2 launches.
- Upstream's `fused_gr` uses BF16 MMA (sm_80+), so it does not run on Pascal (`sm_60/61`).
