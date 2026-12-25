# Old-GPU greedy parity check vs llama.cpp

`run.py` runs deterministic greedy generation on identical explicit token ids in two independent
processes (never a server), sequentially:

- reference: `ref_llama_tokens.cpp`, built against llama.cpp headers/libs, pure **CPU**
  (`--ngl 0`, `op_offload=0`, `--threads 6`, KV f16, flash-attn off), greedy argmax over logits;
- our engine: `basalt --tokens ... --max-new ... --max-context 1024` with greedy defaults.

It parses the generated token ids from both logs and compares f32 logit rows up to and including
the first diverging token's row (rows after a token divergence are different histories and are
intentionally not compared). All three models write `--diag-logits` now: Qwen3.8 dense, the
Nemotron adapter, and the old-GPU Qwen4 runtime (`src/models/qwen4exp/oldgpu_runtime.cpp`).

Reference used for the 2026-12-22 evidence: llama.cpp build 1.2.0-dev, commit
`14e7c7adc73efa66de842a1f89802fa03d6c34a6`.  Build/run:

```sh
python3 tools/oldgpu/accuracy_parity/run.py --models models --llama-src ../llama.cpp --build-ref
# or a subset:
python3 tools/oldgpu/accuracy_parity/run.py --models models --llama-src ../llama.cpp --build-ref --cases qwen38_real16,nemotron_real16
```

Outputs (`*.ref.log`, `*.basalt.log`, `*.logits`, `summary.json`) go to
`tegel-parity` under the temporary folder (`--out-dir` to change). `--models` is the folder with the packs and GGUFs. Cases cover:
Qwen3.8-27B UD-Q3_K_XL dual-card split (`--gpu 0,1 --gpu-mode split --spec 0`), Nemotron Cascade 3
Q4_0-experts-Q8_0 single-card (RTX 3070 = Ampere and RTX 2070 SUPER = Turing, including the
14-token context diagnostic), and Qwen4-35B-A3B UD-IQ4_XS old-GPU runtime (fp16 and int8 KV,
RTX 3070 and RTX 2070 SUPER; note this correctness-first runtime is slow, ~25 s per 2+8 run,
so it is not a benchmark).
