# CPU expert workstream (`oldgpu/cpu-experts`, base `oldgpu/main` `5dab71639`)

## 2026-12-22 — shared host CPU expert engine + AVX2 kernels (Nemotron host-backed path)

### Audit: why Nemotron's host-backed 3-token smoke was ~5.8 s

- All four old-GPU codecs (`codec_{ampere,volta,turing,pascal}.cpp`) already skip expert upload for
  `kExpertLayerFlagHostBacked` / plan `tier->run_missed`; Nemotron's `fill_experts_view` sets the host-backed flag
  and `[up | down]` Q4_0 ungated ReLU2 blobs, so `prepare_moe` never uploads the 16.5 GB expert section.
- `moe_run` (identical in all four `arch/*/stage_ops.cpp`) computes router + shared expert on device, then calls
  `moe_cpu_fallback`: it copies x/out/ids/weights device->host, calls `CpuBridge` -> `OpTable::cpu`, adds the routed
  delta, and copies out host->device (5 tiny `cudaMemcpyAsync` + 2 `cudaStreamSynchronize` per MoE layer per call;
  pageable `std::vector` staging allocated per call). No expert blob is copied through device.
- The bottleneck was `src/backend/arch/*/cpu_expert.cpp`: four copies of a scalar host bridge that decodes every
  quantized block element-by-element (`host_dot_row` -> `amp_decode_elem`) per expert per token. Decode (`rows=1`)
  also set `nthreads = min(rows, hardware_concurrency) = 1` and ran **one thread**; prompt calls spawned fresh
  `std::thread`s per call. For Cascade 3 (23 MoE layers x 6 top experts x up/down 1856x2688 Q4_0), one token is
  ~1.38B weight decodes and the 2-token prompt + 1-token smoke is ~4.1B scalar weight decodes.
- Measured old scalar path on one real layer call (6 experts, rows=1): **216.0 ms** (`tests/backend/cpu_expert_bench.cpp`).
  Remaining per-call device copies/syncs and allocations are small relative to that (~ms-scale), not the cause.

### Implementation

New fork-owned shared engine in `src/backend/common/` (included automatically in `basalt_backend_common`):

- `cpu_expert_quant.hpp`: shared scalar format geometry/decoders (all `quant_math.hpp` formats, verified equal for
  every supported format) and activation helpers.
- `cpu_expert_kernels.hpp` + `cpu_expert_avx2.cpp`: AVX2/FMA/F16C kernels for Q4_0, Q8_0, Q4_K and IQ4_XS rows.
  Weights are decoded straight to FP32 vectors and dotted against FP32 activations (no activation quantization, so
  parity vs the scalar oracle is near-exact, only FP32 accumulation order differs). One weight row is reused across
  token pairs; outputs are independent of token count and thread count. Compiled with the old-GPU AVX2 flags in
  `cmake/backend_targets.cmake`; runtime-probed with `__builtin_cpu_supports` (MSVC `__cpuid`/`_xgetbv`), scalar
  fallback for every other format and for non-AVX2 hosts / non-multiple-of-block widths.
- `cpu_expert_engine.cpp`: validates `CpuExpertArgs`/`CpuExpertPlan` exactly like the old scalar bridge (gated
  fused/split, ungated ReLU2/GELU/GELUApprox/SiLU/Identity, expert range filter, null/zero weights, invalid flags and
  format refusals); groups `(row, top-k slot)` assignments by expert; runs up/gate + activation, down, and fixed-order
  weighted reduction in three parallel phases over a persistent worker pool (`hardware_concurrency`, capped at 64;
  serialized batch gate); uses direct host weight pointers from `CpuExpertPlan` (no per-call expert-data copies) and
  reusable per-thread scratch/pointer buffers; chunks rows if scratch would exceed 64 MiB.
- All four `src/backend/arch/{ampere,volta,turing,pascal}/cpu_expert.cpp` are now thin wrappers calling
  `common::run_cpu_expert(args, "<arch>")`, preserving `OpTable::cpu`/`CpuExpertOps` and arch error prefixes.
  Nemotron needed no model/session edit: its host-backed `moe_run` fallback automatically reaches the fast engine
  (`CpuExpertArgs.n_threads = 0` -> default pool).
- Added host test `tests/backend/backend_cpu_expert_test.cpp` (included in `tests/backend/run_host_tests.sh` and
  CMake glob) and isolated microbenchmark `tests/backend/cpu_expert_bench.cpp` (CMake target `cpu_expert_bench`,
  `EXCLUDE_FROM_ALL`).

### Tests / builds (host CPU only; no GPU jobs run)

- `tests/backend/run_host_tests.sh` — PASS (registry/caps/plan/ext/drafter + new `backend_cpu_expert_test`).
  Parity max_rel vs independent `artifact/dequant.hpp` scalar oracle: Q4_0 ungated ReLU2 1.7e-5, Q8_0 gated fused
  SwiGLU 1.4e-5, Q4_K gated split ReLU2 1.0e-6, IQ4_XS ungated 7.1e-5, IQ4_XS/Q4_K fused 7.3e-5, F32 exact,
  Q5_0 scalar fallback exact; bitwise identical output for `n_threads=1,2,3,4,6`; single-blob `[up|down]` stride
  view, expert range filter, null/zero weights, duplicate/out-of-range ids, activation variants and refusals covered.
- `tests/backend/arch/ampere/run_host_tests.sh modern` — PASS (modern build `/tmp/opencode/cpu-experts-modern-build`).
- `tests/backend/arch/ampere/run_host_tests.sh legacy` — PASS (legacy build `/tmp/opencode/cpu-experts-legacy-build`,
  all four arch libs compiled); `turing` modern PASS; `pascal` legacy PASS; `volta` legacy PASS.
- CMake-built `backend_backend_cpu_expert_test` PASS and `cpu_expert_bench` target builds; full test compiled and
  passed under `-fsanitize=address,undefined`.
- Confirmed AVX2 source compile flags include `-mavx2 -mfma -mf16c -mno-avx512f` in `build.ninja`.

### Isolated CPU microbenchmark (NOT a model benchmark — no router/shared/Mamba/attention/GPU copies/tokens)

Command:
`/tmp/opencode/cpu_expert_bench --model /mnt/models/inferrum-models/nemotron-cascade-3/cascade-3-Q4_0-experts-Q8_0.basalt --layer 1 --load-experts 64 --reps 8`
(real pack, layer 1, 64 experts loaded into ordinary host RAM = 342.6 MiB; H=2688, FF=1856, Q4_0, blob 5,612,544 B;
host AMD Ryzen 5 3600XT, 6 cores/12 threads, AVX2/FMA/F16C, no AVX-512; default `n_threads=0` = 12).

- Parity on real blob (rows=1, top_k=6): `max_abs=1.2666e-6`, `max_rel=1.2666e-6` vs old scalar path.
- Old scalar one call: **216.0 ms**.
- New engine rows=1, rotating 6 distinct experts (33.7 MB expert weights/call):
  - `n_threads=1`: median **5.61 ms/call**, **6.0 GB/s** (~38x vs old scalar).
  - `n_threads=6`: median **2.34 ms/call**, **14.4 GB/s**.
  - `n_threads=0` (12): median **1.30 ms/call**, **25.9 GB/s** (~166x vs old scalar).
- New engine rows=2: shared top-6 ids median **1.48 ms/call** (22.8 GB/s, 6 expert blobs read once across both rows);
  distinct experts median **2.48 ms/call** (27.2 GB/s across 12 expert blobs).
- Direct single-thread kernel microbench on real Q4_0 matrices: up rows=1856 cols=2688 **249.9 ns/row, 6.0 GB/s**;
  down rows=2688 cols=1856 **173.1 ns/row, 6.0 GB/s**; scalar Q4_0 up+down **2567 ns/row, 0.48 GB/s** (~10x/thread).
- Clearly a microbenchmark of isolated CPU expert layer calls, not model throughput; end-to-end 3-token runtime was
  not re-measured because GPU jobs were off-limits in this workstream.

### Remaining gaps

- AVX2 only (runtime-probed, scalar fallback on older hosts); no AVX-512 kernel variant yet.
- Q4_0/Q8_0/Q4_K/IQ4_XS have SIMD kernels; Q5_0/Q5_1/Q4_1/Q2_0/Q2_K/Q3_K/Q5_K/Q6_K/IQ4_NL/IQ1/IQ2/IQ3/
  NVFP4/MXFP4/MXFP8/I8/F8_E4M3 remain on the scalar decoder fallback. Upstream `src/kernels/cpu/**` was inspected:
  its extracted ggml dot table has no Q4_0 dot, and its native-expert path assumes contiguous `[gate|up|down]` blobs
  plus quantized activations (`Q8_0`/`Q8_K`), so it was not wired into `CpuExpertPlan` here.
- Host-backed `moe_cpu_fallback` in the four arch `stage_ops.cpp` still stages x/out/ids/weights device<->host and
  syncs twice per MoE layer per call with pageable per-call `std::vector`s; expert blobs themselves stay host-direct.
  Pinned reusable staging or a host-side Nemotron session path could remove that overhead later.
- Thread pool uses `hardware_concurrency` (cap 64) with no CPU affinity/L3 grouping/adaptive worker tuning; row tasks
  are fixed 64-row chunks and scratch is chunked at 64 MiB.
- No partial VRAM+host expert tier (all-host placement only), no clamp/softcap or external per-expert scale support in
  `CpuExpertPlan` (same as before), and no GPU parity/end-to-end model test was run under this workstream's rules.
