# Inferrum old-GPU build (CUDA 12.9 legacy + CUDA 13 modern)

Fork-owned build documentation for the two release profiles (DECISIONS.md D8/D9). Toolchain
installation (local g++-13, CUDA 12.9 glibc math header patch) is in
[TOOLCHAIN.md](TOOLCHAIN.md). Use `/usr/bin/cmake`; the PATH wrapper in `~/.local/bin/cmake` is
broken on the kengamine box.

## Profiles and arch lists

| `INFERRUM_PROFILE` | resolved from | `CMAKE_CUDA_ARCHITECTURES` | per-arch backend libs | notes |
| --- | --- | --- | --- | --- |
| `auto` (default) | CUDA < 13 -> `legacy`; CUDA >= 13 -> `modern` | profile default | profile default | see below |
| `legacy` | explicit | `60-real;61-real;70-real;72-real;75-real;80-real;86-real` | `pascal` (`60/61`), `volta` (`70/72`), `turing` (`75`), `ampere` (`80/86`) | CUDA 12.9 only; cuBLAS 12 has sm_60/61/70/75/80/86 |
| `modern` | explicit | `75-real;80-real;86-real` | `turing` (`75`), `ampere` (`80/86`) | CUDA 13 or newer; no Pascal/Volta |
| `upstream` | explicit | upstream default `120`/`121` | none (host backend core only) | upstream Basalt single-CC donor/reference build; accepts CUDA >= 13.0.2 as upstream requires |

`-DCMAKE_CUDA_ARCHITECTURES=<subset>` may narrow a profile (e.g. `-DCMAKE_CUDA_ARCHITECTURES=86-real`
for a quick sm_86 dev configure); only sm_60/61/70/72/75/80/86 are accepted, with the profile's
subset applied to the per-arch backend libraries. sm_89/90/100/103/110/120/121 are rejected in
old-GPU profiles (use `-DINFERRUM_PROFILE=upstream` for upstream Blackwell donor builds).

`cmake/oldgpu.cmake` validates every arch against `nvcc --list-gpu-arch` and `--list-gpu-code`,
sets `BASALT_CUDA_ARCHS` (numeric list), `BASALT_CUDA_ARCH_IMAGES` (`sm_XX` list),
`BASALT_CUDA_ARCH_A` (profile arch list for upstream targets that request it), and defines
`BASALT_INFERRUM_OLDGPU=1`, `BASALT_INFERRUM_PROFILE_LEGACY=1` or
`BASALT_INFERRUM_PROFILE_MODERN=1`. It also fails early on CUDA 12.x + GCC > 14 and on the
CUDA 12.x + glibc C23 math header conflict.

## Configure commands

Legacy (CUDA 12.9, g++-13 local):

```sh
/usr/bin/cmake -S /home/shogo/inferrum-wt/t1-build -B build-legacy -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/home/shogo/opt/cuda-12.9/bin/nvcc \
  -DCMAKE_C_COMPILER=/home/shogo/opt/gcc-13-local/bin/gcc-13 \
  -DCMAKE_CXX_COMPILER=/home/shogo/opt/gcc-13-local/bin/g++-13 \
  -DCMAKE_CUDA_HOST_COMPILER=/home/shogo/opt/gcc-13-local/bin/g++-13 \
  -DINFERRUM_PROFILE=legacy \
  -DBASALT_PYTHON_ENV=OFF \
  -DBUILD_TESTING=ON
```

Modern (CUDA 13.0, system g++-15 or local g++-13):

```sh
/usr/bin/cmake -S /home/shogo/inferrum-wt/t1-build -B build-modern -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/home/shogo/opt/cuda-13.0/bin/nvcc \
  -DINFERRUM_PROFILE=modern \
  -DBASALT_PYTHON_ENV=OFF \
  -DBUILD_TESTING=ON
```

`-DBASALT_PYTHON_ENV=OFF` is for scoped/source builds without running `uv sync`; omit it for a
normal server build. `-DBASALT_MODELS=qwen4exp` (or another id) scopes the build; the default is
all models.

Expected configure lines:

```
-- inferrum: profile legacy, CUDA 12.9.86, CUDA arch 60-real;61-real;70-real;72-real;75-real;80-real;86-real
-- inferrum: backend libs basalt_backend_pascal;basalt_backend_volta;basalt_backend_turing;basalt_backend_ampere;basalt_backend_common (profile legacy; builtin: .../generated/builtin_backends.inc)
```

and for modern:

```
-- inferrum: profile modern, CUDA 13.0.88, CUDA arch 75-real;80-real;86-real
-- inferrum: backend libs basalt_backend_turing;basalt_backend_ampere;basalt_backend_common
```

## CMake scaffold (fork-owned files)

Files added/changed by T1:

- `cmake/oldgpu.cmake` (new): profiles, arch validation, toolchain/header checks.
- `cmake/backend_targets.cmake` (new): per-arch backend static libraries, generated
  `builtin_backends.inc`, link helper, backend host tests, arch probe and coverage targets.
- `cmake/target_arch.cmake` (marked `INFERRUM-BEGIN/END` seam): calls
  `basalt_oldgpu_target_arch()` for non-`upstream` profiles; the upstream single-CC block is kept
  intact behind `INFERRUM_PROFILE=upstream`.
- `cmake/requirements.cmake` (marked seam): accepts CUDA >= 12.9 for old-GPU profiles and rejects
  CUDA 12.x + GCC > 14 with a one-line message; calls the pre-project toolchain checks.
- `CMakeLists.txt` (marked seams): includes `oldgpu.cmake` before `requirements.cmake` and
  `backend_targets.cmake` after the manifest/ISA helpers and before `model_libs.cmake`.
- CUDA 12.9 runtime API port: `include/basalt/prefill/cpu_rows.hpp`,
  `src/models/deepseek41/prompt_host.cpp` (CUDA 13's 8-argument `cudaMemcpyBatchAsync` vs CUDA
  12.9's 9-argument form with `size_t* failIdx`; 12.9 path passes `failIdx` and mutable source
  pointers; marked `INFERRUM-BEGIN/END`). `include/basalt/core/memcpy_batch.hpp` was already
  guarded by `CUDART_VERSION >= 13000` and is unchanged.
- `tools/backend/arch_probe.cu`: tiny EXCLUDE_FROM_ALL CUDA target compiled for the active
  profile arches (proves all profile arches compile and produces a fatbin for coverage checks).
- `tools/backend/check_arch_coverage.py`: cuobjdump based ELF/PTX arch coverage checker.
- `docs/oldgpu/*`: these docs.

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
- `inferrum_link_backends(<target>)` — links the backend libraries with a
  `$<LINK_GROUP:RESCAN,...>` on GNU/Clang linkers (registry in common calls per-arch
  `make_backend()`, arch libs call common helpers). The deferred finalize function links
  `basalt`, `basalt-bench`, `basalt-device`, `basalt-vision`, `basalt-load`, `basalt-plan`,
  `engine_session_test`, `load_summary_test`, `flag_dump` and backend host tests when they exist.
  Extra executables can be added through `BASALT_BACKEND_EXTRA_LINK_TARGETS`.
- Tests: any top-level `tests/backend/*_test.cpp` becomes executable `backend_<stem>` and ctest
  `backend_<stem>` with label `cpu`, linked against `basalt_backend_common` + backend libs.
  (Arch GPU tests under `tests/backend/arch/**` are left to their owning task/CMake hook.)

The T0 drafter capability/arm descriptors and KV ZHA opt-in contract (D0) are documented in
[BACKEND-API.md](BACKEND-API.md).
- `inferrum_arch_probe` (EXCLUDE_FROM_ALL) and custom targets `inferrum_probe_coverage`,
  `inferrum_arch_coverage` (optimistically run the coverage script on the probe or `basalt`).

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

Full upstream Basalt kernels are not expected to compile for sm_60..86 yet; T1 validated the
toolchain/CMake with host CPU targets, the host-only backend libs, the cublas bridge compile and
a real CUDA fatbin probe. Both profiles succeed on this box:

```sh
# legacy (CUDA 12.9 + g++-13)
/usr/bin/cmake --build build-legacy -j 4 --target \
  basalt_backend_common basalt_backend_pascal basalt_backend_volta \
  basalt_backend_turing basalt_backend_ampere \
  platform_compiler_test kernels_header_tests spec_tests \
  cublas_library inferrum_arch_probe

# modern (CUDA 13 + system g++-15)
/usr/bin/cmake --build build-modern -j 4 --target \
  basalt_backend_common platform_compiler_test kernels_header_tests inferrum_arch_probe
```

The legacy build produced `sm_60,61,70,72,75,80,86` cubins in `inferrum_arch_probe`; the modern
build produced `sm_75,80,86`. Run the coverage tool or CMake targets:

```sh
python3 tools/backend/check_arch_coverage.py --profile legacy \
  --cuobjdump /home/shogo/opt/cuda-12.9/bin/cuobjdump build-legacy/inferrum_arch_probe
python3 tools/backend/check_arch_coverage.py --profile modern \
  --cuobjdump /home/shogo/opt/cuda-13.0/bin/cuobjdump build-modern/inferrum_arch_probe
/usr/bin/cmake --build build-legacy --target inferrum_probe_coverage
/usr/bin/cmake --build build-legacy --target inferrum_arch_coverage   # needs full basalt binary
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

## Remaining full-build blockers (not T1; captured for later tasks)

Building `core`/`kernels`/`basalt` with the legacy multi-arch list currently stops on upstream
sm_120/kernel assumptions, as expected before the old-GPU backend work:

1. `src/core/region_copy.cu`: `region_copy_kernel(Batch, unsigned char*, bool)` passes a 6160-byte
   `Batch` by value; nvcc reports `Formal parameter space overflowed (6160 bytes required, max
   4096 bytes allowed)` for the pre-sm_75 arches (kernel parameter limit 4096 bytes). Shared
   host/core device code needs the batch descriptor moved off parameter space (or authored
   per-arch). Owner: T2/T4/T5 pattern; affects everything linking `core`.
2. `src/kernels/cuda/iq_kernels.cu`: fails on sm_60/61 (and will need guards on sm_75/86):
   `include/basalt/kernels/dp4a.hpp` uses `__nanosleep` (sm_70+) unguarded and
   `iq_kernels_vecdot.cuh` uses `__dp4a` (sm_61, not sm_60) unguarded. Per-arch backend kernels
   must use arch traits/guards.
3. Blackwell/TMA prompt targets (`cmake/cpu_prefill_libs.cmake` currently assigns
   `CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A}`, now the old-GPU list): `prefill_fp8`
   (`src/prefill/fp8_gemm.cu`) and `prefill_q8` (`src/prefill/q8_gemm.cu`) fail in ptxas with
   `mbarrier.init requires sm_80+`, `cluster scope requires sm_90+`, `.op_restrict`/TMA etc.
   These files and `kernels_tile`/`window_gemm`/`prefill_fp4`/`prefill_mxfp8`/`prefill_i8` are
   donor/Blackwell implementations; T4/T6/T7 must replace/stub them behind the backend boundary
   and exclude sm120-only code from old-GPU builds (the `BASALT_CUDA_ARCH_A` assignment still
   makes them configure, so a full `basalt` build must not compile them as-is).
4. `prefill_fp8`/`prefill_q8`/`window_gemm`/`prefill_fp4`/`prefill_mxfp8`/`prefill_i8` and
   model targets currently compile for all profile arches; only the host/CPU and backend scaffold
   paths are green in T1. `kernels_tile`'s `moe_tile.cu` itself compiled for the legacy list.
5. Full upstream `basalt`/models still carry compile-time single-CC checks (`cuda_cc.hpp`,
   `gpu_select.cpp`, `device.cu`, model gates); T2 owns migrating those to backend capability
   checks. In old-GPU profiles `BASALT_CUDA_CC` is intentionally not defined to a single value.
