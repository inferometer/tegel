# Dense multicard workstream (`oldgpu/dense-multicard`)

Base `oldgpu/main` f63ed26a88c63e10789919c35d8ef3f455a3def8; branch `oldgpu/dense-multicard` (not pushed).
Worktree: `/home/shogo/inferrum-wt/dense-multicard`.

## 2026-12-22 — T1/T2/T3: qwen35 low-bit dense quants + dual-card layer split + legacy/modern builds

### Commits
- `7cd6b3370` — `qwen35 dense: low-bit dense quants and dual-card layer split backend path`
  (all code/tests/docs; this STATUS.md commit is the follow-up commit).

### Changed files
- Converter/verify: `tools/convert/arch/qwen35.py` (`--preserve-dense-quants` for old-GPU-decodable dense
  row-block types, `PRESERVE_DENSE_TYPES`, preserved-copy records, meta `conversions.preserve_dense_quants`,
  verify replay), `tools/convert/convert.py`, `tools/gguf_writer.py`, `tools/convert/test_convert_qwen35.py`.
- Low-bit decode + codec policy: new `src/backend/common/lowbit_decode.hpp` (host/device scalar decoders for
  element/Q4/Q5/Q8/Q2_0/K-quant/IQ4/IQ2/IQ3), all four `src/backend/arch/{ampere,turing,volta,pascal}/quant_math.hpp`
  include it and support IQ2/IQ3 decode; `src/backend/common/codec/{codec.hpp,profile.cpp}` moves IQ2/IQ3 from
  Repack to Decode (IQ1_S/IQ1_M remain Repack-only); arch READMEs updated; new host test
  `tests/backend/backend_lowbit_decode_test.cpp`; codec + arch host tests updated.
- qwen35 low-bit/multi-card loader + extension: `src/models/qwen35/meta.hpp`, `loaded.cpp`, `memory_plan.cpp`,
  `backend_ext.cpp`, `backend_ext_internal.hpp`, `backend_ext_kernels.cu`, `include/basalt/dense/backend_ext.hpp`
  (low-bit GDN GEMM decode via `backend::lowbit::decode_elem`; appended hand-off callbacks `load_mapped`,
  `store_mapped`, `wait_flag`, `signal_flag`; portable sm_60+ kernels; FP32 hand-off).
- Dense dual-card split: `src/dense/backend_plan.hpp`, `backend_run.hpp`, `forward_chunk.cpp`, `internal.hpp`,
  `model.cpp`, `stage.cpp`, `stage_chain.cpp`, `stage_internal.hpp`, `stage_prompt_split.cpp`,
  `include/basalt/dense/model.hpp`; `tests/dense/backend_plan_test.cpp` (new
  `test_layer_split_card_plans`, hand-off checks), `tests/models/qwen35/linear_types_test.cpp`.
  Added `Options::prompt_chunk` / `kSplitChunk=512`, per-card plans over `[layer_begin, layer_end)`,
  split-card hand-off validation, FP32 stage hand-off, and split prompt chunk sizing in planning/stages.
- Docs: `docs/oldgpu/BACKEND-API.md` (T1/T2 section + gaps), `docs/oldgpu/TINY_QWEN35.md` (dual-card command),
  arch READMEs.

### Builds (devcontainer `inferrum-devcontainer-dense-multicard`, no CDI GPU)
- Legacy configure/build dir `/mnt/models/inferrum-build/dense-multicard` (CUDA 12.9 clean, g++-13,
  `-DINFERRUM_PROFILE=legacy -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=ON -DBASALT_MODELS=qwen35`, `ninja -j4`):
  `basalt` built OK; preserved host binary `/mnt/models/inferrum-build/dense-multicard/basalt-legacy`
  (sha256 `b6b1d2acd162bd509c312d85db5169874158b0c03f759f65951fd46aef918236`).
  Logs: `/mnt/models/inferrum-build/logs/dm-configure.log`, `dm-build-basalt7.log`.
- Modern configure/build dir `/mnt/models/inferrum-build/dense-multicard-modern` (CUDA 13.0 clean, g++-13,
  `-DINFERRUM_PROFILE=modern ... -DBASALT_MODELS=qwen35`, `-j4`): `basalt` built OK; preserved host binary
  `/mnt/models/inferrum-build/dense-multicard-modern/basalt-modern`
  (sha256 `cc564aee630fd7abaa2799ad9996d0f73c1171d7c7fa4c919bcc8bf60b99e008`).
  Logs: `dm-configure-modern.log`, `dm-build-basalt-modern.log`, `dm-build-basalt-modern2.log`.

### Tests (host; all passed)
- Python converter/verify/tiny fixture tests (27 tests): `python3 -m unittest tools/convert/test_convert_qwen35.py
  tools/convert/test_verify_pack.py tools/convert/test_make_tiny_qwen35_pack.py` -> OK.
- Legacy + modern builds: `dense_backend_plan_test`, `qwen35_linear_types_test`, `qwen35_split_plan_test`,
  `backend_backend_lowbit_decode_test`, `backend_backend_codec_test`, `backend_backend_ext_test`,
  `backend_backend_caps_test`, `backend_backend_plan_test`, `backend_backend_registry_test`,
  `backend_host_gating_test` all rc=0. Logs `/mnt/models/inferrum-build/logs/<test>.log` and
  `modern-<test>.log`.
- Arch host tests (manually compiled against legacy build libs): ampere/turing/volta/pascal all PASS
  (`/tmp/<arch>_host.log`). Modern arch host tests ampere/turing PASS
  (`/mnt/models/inferrum-build/logs/modern-<arch>_host_test.log`).

### GPU runs (host: RTX 3070 GPU0 sm_86 + RTX 2070 SUPER GPU1 sm_75; legacy binary, CUDA 12.9 runtime)
Run binary: `/mnt/models/inferrum-build/dense-multicard/basalt-legacy`, `LD_LIBRARY_PATH=/home/shogo/opt/cuda-12.9/lib64`,
`INFERRUM_DENSE_BACKEND=force`.

- Tiny fixture single-card: `--model /mnt/models/inferrum-models/tiny-qwen35/tiny-qwen35.basalt --tokens
  "104,101,108,108,111" --gpu 0 --max-context 1024 --max-new 8` -> outputs
  `246,252,120,79,120,166,166,174` (expected exact); backend active cuda-ampere. Log `/tmp/opencode/tiny-single.log`.
- Tiny fixture dual-card layer split: same args plus `--gpu 0,1 --gpu-mode split --diag-gpu-cut 1` -> identical
  `246,252,120,79,120,166,166,174`; logs show layers 0-0 on CUDA0 / 1-1 on CUDA1 and two backend lines
  (cuda-ampere + cuda-turing). `--diag-gpu-cut 1` is needed for the 2-layer fixture because fixed scratch
  dominates the memory-share cut. Log `/tmp/opencode/tiny-split2.log`.
- Synthetic low-bit fixture `/tmp/opencode/tiny-lowbit/{lowbit,q8}.basalt` (all 11 preserved test types:
  Q4_K/Q5_K/Q6_K/Q2_K/IQ4_XS/IQ4_NL/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S, exact Q8_0 decoded twin):
  lowbit single-card, q8 single-card, and lowbit dual-card split all produced
  `210,79,74,214,7,223,60,214`. Logs `/tmp/opencode/tiny-lowbit/*.log`.
- Real Q3 pack: `/mnt/models/inferrum-models/qwen3.8-27b/Qwen3.8-27B-UD-Q3_K_XL.preserve.basalt`
  (15,183,153,270 bytes = 14.140 GiB; source GGUF 13,146,393,504 bytes). Converted with
  `--compat-bf16 --preserve-dense-quants` in 32.4 s; `--verify` OK in 41 s. Meta preserves low-bit types
  (`IQ4_XS`, `IQ3_S`, `Q4_K/Q5_K/Q6_K/Q2_K`, etc.), BF16 embedding/norms; 64 main layers.
- Real Q3 solo RTX 3070 refused as expected: `out of device memory for 12026 MiB of weights on CUDA0`.
- Real Q3 dual-card split: `--gpu 0,1 --gpu-mode split --spec 0 --max-context 1024 --max-new 8` -> layers 0-31
  (7.10 GiB) CUDA0 / 32-63 (6.87 GiB) CUDA1; both backend lines active (cuda-ampere + cuda-turing); outputs
  deterministic `198,2,220,17,15,17,18,318` in two runs (prompt/token timings smoke-only, not a benchmark).
  `--max-context 4096 --max-new 1` also ran (T 198). `--spec 0` is required because the pack embeds MTP and the
  migrated backend refuses drafting. Logs `/tmp/opencode/q3-split-run1.log`, `q3-split-run2.log`, `q3-ctx4096.log`.

### Pack sizes
- `Qwen3.8-27B-UD-Q3_K_XL.preserve.basalt`: 15,183,153,270 bytes (14.140 GiB).
- `tiny-qwen35.basalt`: 12,601,461 bytes; `tiny-lowbit/lowbit.basalt`: 12,603,411 bytes; `tiny-lowbit/q8.basalt`: 12,601,653 bytes.

### Gaps / notes
- Backend path still refuses drafters (MTP/DFlash2), vision/M-RoPE rows, quantized KV (`--kv int8/nvfp4/k8v5`),
  and-peer/tensor multi-card modes; verified one session/slot, two cards (3+ card chain implemented, not GPU-tested).
- Low-bit dense kernels are scalar decode correctness paths (no performance claim). Q3 smoke tokens are tiny
  smoke runs, not benchmarks.
- Two-card Q3 uses `kSplitChunk=512` prompt chunks, 128 MiB split plan margin (the shared scratch counts 512 MiB
  unallocated headroom per card) and a split-only deduction of the duplicate startup margin; fits dual 8 GiB at
  contexts 1024 and 4096 (higher contexts/quantized KV/perf not tested).
- Tiny fixture default memory-share cut refuses two layers (fixed scratch dominates); documented `--diag-gpu-cut 1`.
