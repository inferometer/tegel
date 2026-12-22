# GPU verification workstream (`oldgpu/gpu-verify`)

## 2026-12-22 — old-GPU CUDA parity test on RTX 3070 (Ampere) + RTX 2070 SUPER (Turing)

- Added `inferrum_gpu_parity_test` (`tests/backend/gpu_parity_test.cu`, `gpu_parity_stages.cpp`,
  `gpu_parity_common.hpp`; CMake target under old-GPU profiles, linked with `BASALT_BACKEND_LIBS` via
  `inferrum_link_backends`, registered as ctest label `gpu`, not `cpu`).
- Test opens real devices with `backend::cuda::open_cuda_device(ordinal)` (optional argv ordinal), runs
  `CUDA_VISIBLE_DEVICES=0` (RTX 3070, `cuda-ampere`, cc 8.6) and `CUDA_VISIBLE_DEVICES=1` (RTX 2070 SUPER,
  `cuda-turing`, cc 7.5); absent device skips cleanly (exit 0).
- Coverage (explicit `cudaStreamSynchronize` after every stage, host-side max-abs checks): device open/caps;
  codec format/KV queries, resolve/upload for F32/BF16/Q8_0, Q8_0 quantize_act/dequantize_rows, F16 KV roundtrip;
  FFN gated SwiGLU F32 (norm + residual) and BF16 fused, ungated ReLU2 Q8_0 decode rows=1 + prompt rows=8; router
  Sigmoid/Softmax with and without `kRouteBiasSelectionOnly`, bias/logit NaN degenerate status (`status=1`,
  ids=`-1`, weights=`0`); MoE gated SwiGLU + shared expert, ungated ReLU2 + ungated shared expert, router ids/weights;
  attention F32 projections + fp16 KV cache prompt rows=2 + single-row decode (KV cell bits exact);
  Mamba-2 small geometry (conv/history + selective scan/gated norm + out projection) against Python-f64 fixture,
  chunk and step+chunk split; captured-vs-eager graph checks for FFN, router, MoE, attention decode, Mamba chunk
  (all max_abs = 0).
- Fixed an obvious launch-breaking bug found by the Q8_0 prompt rows=8 case: both Ampere and Turing
  `gemm_mma_q8_i8_kernel` loaded the int8 payload with a 16-byte `int4` load at `blk + 2`; Q8_0 blocks have a
  2-byte fp16 scale header and a 34-byte stride, so the address is only 2-byte aligned
  (`misaligned address`, code 716). Replaced with byte-safe `rd32` assembly of the four words in both kernels.
- Results (same test, final binary):
  - GPU0 `NVIDIA GeForce RTX 3070`, `cuda-ampere`, cc 8.6: `RESULT: PASS ... 363 checks`, 33 parity PASS lines,
    0 FAIL. Key max_abs: FFN F32 1.9e-6, BF16 fused 9.5e-7, Q8_0 decode 0, Q8_0 prompt 4.2e-9; router <=1.2e-7;
    MoE <=9.5e-7; attention <=4.8e-7 (KV bits 0 mismatch); Mamba fixture out 1.2e-7 / hist 3.0e-8 / state 7.5e-9.
  - GPU1 `NVIDIA GeForce RTX 2070 SUPER`, `cuda-turing`, cc 7.5: `RESULT: PASS ... 363 checks`, 33 parity PASS lines,
    0 FAIL. Key max_abs: FFN F32 1.9e-6, BF16 fused 9.5e-7, Q8_0 decode 3.7e-9, Q8_0 prompt 4.2e-9; router <=1.2e-7;
    MoE <=9.5e-7; attention <=4.8e-7 (KV bits 0 mismatch); Mamba fixture out 1.2e-7 / hist 3.0e-8 / state 7.5e-9.
- Build/run (canonical devcontainer, CUDA 12.9 legacy profile, build dir
  `/mnt/models/inferrum-build/gpu-verify`):
  - Configure: `/usr/bin/cmake -S /workspaces/inferrum -B /mnt/models/inferrum-build/gpu-verify -G Ninja
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=/usr/bin/gcc-13 -DCMAKE_CXX_COMPILER=/usr/bin/g++-13
    -DCMAKE_CUDA_COMPILER=/opt/inferrum/toolkits/cuda-12.9-clean/bin/nvcc
    -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DINFERRUM_PROFILE=legacy -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=ON`
  - Build: `/usr/bin/cmake --build /mnt/models/inferrum-build/gpu-verify -j 6 --target inferrum_gpu_parity_test`
  - Run host: `CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/home/shogo/opt/cuda-12.9/lib64
    /mnt/models/inferrum-build/gpu-verify/inferrum_gpu_parity_test` (same with `CUDA_VISIBLE_DEVICES=1`).
- Remaining gaps/risks: small-shape correctness only (no throughput claims); not yet parity-tested: head logits,
  sampler, GDN generic mixer, host-backed/CPU MoE tier, INT8/F32 KV, attention RoPE/sliding-window/gated output and
  batch window, MoE split gate/up + Q8/I8 experts + clamp/softcap, router SqrtSoftplus, multi-row decode. Test built
  in legacy profile only (modern configure not re-run here); graph capture tested on one call shape per stage.

## 2026-12-22 follow-up — GTX 1080 (sm_61, Pascal) verification

- Merged `oldgpu/main` (`5fc9cca7a`) into `oldgpu/gpu-verify` before the follow-up changes.
- Device capability check now uses `cuda::profile_supports_cc(caps.cc_major, caps.cc_minor)` so every compiled
  old-GPU profile arch is accepted (legacy 60/61/70/72/75/80/86, modern 75/80/86) while unsupported CCs are still
  rejected; the test also maps the selected backend name (`cuda-pascal` / `cuda-volta` / `cuda-turing` /
  `cuda-ampere`).
- Root cause of the 1080 `ffn ungated ReLU2 Q8_0 decode rows=1` failure was the test oracle, not a kernel bug:
  Pascal/Volta/Turing take the int8 warp GEMM path (`in_dim % 32 == 0`) for all row counts and quantize activations
  per 32-value block; the earlier oracle applied `q8_act_quant_ref` only for Turing or `rows >= 8`. Independent host
  recomputation of the fixture gives exactly `0.041885376` (unquantized ref reported by the test) and
  `0.042271162` (quantized-activation ref matching the kernel output `0.042271163`), with the prompt rows=8 case
  already passing at 1.49e-8 on the 1080 because it used the quantized reference. The test now mirrors quantized
  activations for `cuda-pascal`, `cuda-volta` and `cuda-turing` on all rows (Ampere rows>=8 only).
- After the `oldgpu/main` merge, eager router degenerate rows return `Status::Error` (with device status/poison still
  written); the test now expects that Error for degenerate cases while still checking status=1, ids=-1, weights=0.
- Rebuilt legacy-profile test binary in the devcontainer (sha256 `6c5d6890b919a731174088cbeb2cc87c5981896ef2bdbafb85e7060fb69c1a33`),
  copied to `shogo@192.168.11.124:/tmp/inferrum_gpu_parity_test`, ran with `timeout 120`: `RESULT: PASS (cuda-pascal,
  cc 6.1, 363 checks)` — FFN decode rows=1 max_abs `3.73e-9`, prompt rows=8 `1.49e-8`, all 33 parity lines PASS,
  0 FAIL. Local RTX 3070 (`cuda-ampere`) and RTX 2070 SUPER (`cuda-turing`) both re-verified PASS 363 checks.
