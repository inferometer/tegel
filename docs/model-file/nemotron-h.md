# Nemotron-H / Nemotron Cascade 3 pack

`tools/convert/arch/nemotronh.py` is the rule for GGUFs with `general.architecture` `nemotron_h_moe` (Nemotron Cascade 3
30B-A3B, Nemotron 3 Super/Nano) and `nemotron_h` (the dense hybrid; `nemotronh` is also accepted as an alias). The
converter keeps every tensor in the type the GGUF stores it in; it adds no quantization or rounding.

```sh
python3 tools/convert/convert.py \
  --gguf /mnt/models/inferrum-models/nemotron-cascade-3/cascade-3-Q4_0-experts-Q8_0.gguf \
  --out /mnt/models/inferrum-models/nemotron-cascade-3/cascade-3-Q4_0-experts-Q8_0.basalt \
  --name "Nemotron-Labs Cascade-3 30B-A3B Q4_0-experts-Q8_0"
python3 tools/convert/convert.py --verify PACK.basalt --gguf SOURCE.gguf
```

Cascade 3 has 52 blocks: 23 Mamba-2 (`M`), 23 MoE (`E`) and 6 NoPE attention (`*`), pattern
`MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME`, hidden 2688, 128 routed experts top-6 plus one shared expert,
Mamba `inner_size` 4096 / `state_size` 128 / `group_count` 8 / `conv_kernel` 4 / `time_step_rank` 64, attention
`head_count` 32 / `head_count_kv` 2 / `head_dim` 128. (`nemotron_h` dense models use `-` dense MLP layers instead of
some `E` layers and have no expert tensors.)

## What the file holds

- `experts`, `experts.layout`: routed experts of the MoE layers only, listed by layer id. The experts are **gateless**
  (`relu(up(x))^2`, no gate matrix): each expert blob is `[up | down]` in `experts.layout` v5, whose first type column
  (`gu_type`) is the up-matrix type and the second (`d_type`) the down-matrix type. A GGUF that carries a
  `ffn_gate_exps.weight`, or a `ffn_gate_shexp.weight`, is refused rather than silently dropping it.
- `gguf`: every non-expert tensor as stored (embeddings, output head, attention projections, `ssm_in`/`ssm_out`/
  `ssm_conv1d`/`ssm_norm`, router `ffn_gate_inp.weight`, shared-expert `ffn_up_shexp`/`ffn_down_shexp`, and any
  quantized projection). Tensor types are preserved, including the mixed per-layer quant types of community quants
  (e.g. Q8_0/Q4_0, BF16/IQ4_NL/Q5_0, IQ4_NL/Q2_0, MXFP4). The GGUF's trailing-singleton tensor shapes (some
  quantizers write `[2688, 131072, 1, 1]`) are accepted and kept in `meta.tensors`.
- `dense`, `dense.index`: the float tensors (F32 norms, router `ffn_gate_inp.weight`, `exp_probs_b.bias`, `ssm_a`,
  `ssm_d`, `ssm_dt.bias`, `ssm_conv1d.weight/bias`, `ssm_norm.weight`, and any BF16/F16 projection stored as such),
  copied as stored; quantized tensors stay in `gguf` (rows of `dense.index` with kind 0).
- `tokenizer/*`: `vocab.json`, `merges.txt`, `token_type.json`, `tokenizer.json`, `chat_template.jinja`. Nemotron
  GGUFs label the pre-tokenizer `tokenizer.ggml.pre = tekken` even though their `tokenizer.json` uses llama.cpp's
  `pixtral` split (o200k cased words without contractions, **one digit per piece**, `ignore_merges = true`). The
  converter normalizes that label to `pixtral` for `nemotron_h_moe`/`nemotron_h` metadata and writes
  `pre_patterns = PIXTRAL_PATTERNS` with source `PIXTRAL`; `gguf_kv` keeps the source's `tekken` label unchanged.
  The chat template (Cascade 3: ChatML `<|im_start|>`/`<|im_end|>`, `enable_thinking`, `truncate_history_thinking`,
  `<tool_call><function=...>` form) is carried as `tokenizer/chat_template.jinja`.
- `meta`: `arch = "nemotronh"`; `geometry` is every prefixed GGUF key plus `layer_kinds`; `mamba`, `attention`,
  `router`, `experts` and `activation` record the derived shapes and semantics below; `gguf_kv` gets sampling
  defaults (`general.sampling.temp = 1.0`, `top_p = 0.95`, `top_k = 0`) when the GGUF lacks them.
- No `hc8`, `mtp/*`, `vision/*`, `dflash2` or state-table sections: Cascade 3's release has no MTP block and no vision
  tower, and its GGUFs have none. `--mmproj`, `--mtp-source`, `--draft-vocab` and `--dspark` are refused. A GGUF that
  declares `nextn_predict_layers > 0` is refused.

## `meta` semantics the loader/backend must honour

| Key | Meaning |
| --- | --- |
| `geometry.layer_kinds` | Per-layer string (`M` Mamba-2, `E` MoE, `*` attention, `-` dense MLP) derived from `attention.head_count_kv` and `feed_forward_length` plus router presence; Cascade 3's dimensions require the exact pattern above. |
| `mamba` | Derived Mamba-2 geometry: `heads = time_step_rank = 64`, `head_dim = inner_size/time_step_rank = 64`, `groups = 8`, `group_size = inner_size/groups = 512`, `conv_dim = inner_size + 2*groups*state_size = 6144`, `in_proj_width = 2*inner_size + 2*groups*state_size + time_step_rank = 10304`, `in_proj_split = [z, xBC, dt]` with widths `[4096, 6144, 64]`, `xbc_split = [x, B, C]` with widths `[4096, 1024, 1024]`. `dt_softplus = true`; **`dt_clamp = null` (do not clamp the time step at `time_step_min`: clamping broke >12k prompts in the donor report)**. |
| `attention` | `nope = true`, `rope = null`, `qk_norm = false`: GQA 32 q / 2 kv heads, head width 128, causal attention with scale `1/sqrt(128)` and **no positional encoding**. The GGUF's `rope.dimension_count = 84` is a llama.cpp converter default and is ignored. There are no `attn_q_norm`/`attn_k_norm` tensors. |
| `router` | `score = sigmoid`; `selection_bias = exp_probs_b.bias`; **`bias_after_score = true`**: select top-k using `sigmoid(logits) + exp_probs_b.bias`, then take the weights from the *unbiased* `sigmoid(logits)` of the chosen experts, normalize (`normalize_topk = expert_weights_norm`, true) and multiply by `routed_scaling_factor = expert_weights_scale` (2.5). Bias is never part of the normalized weights. |
| `experts` | `gated = false`, `activation = relu2`, `roles = [up, down]`, blobs `[up | down]`, shared expert `shared_count = 1`, `shared_intermediate = 3712`, also ungated `relu2`. |
| `activation` | `mamba_gate = silu`, `mamba_conv = silu`, `moe = relu2`, `shared_expert = relu2`. |

Loader/backend gaps in this tree at conversion time (model/backend files are out of scope for this rule):
`src/models/nemotronh/` does not exist; `serve/models/__init__.py` has no `nemotronh` dialect/tokenizer registration
(it must register `pixtral` with `ignore_merges`), and `src/program/tokenizer/pretok_cased.{hpp,cpp}` has only
`contractions` and `right_digits` (three-digit runs), so it needs the `single_digit` option (`\p{N}` per piece) that
pixtral requires; T0 `MoeOps`/`SharedExpertPlan` require a gate matrix (ungated ReLU² absent);
`RouterPlan`/T4 router adds bias before the score transform (selection-only bias absent); there is no Mamba-2 mixer
(`MixerKind::Mamba` is refused by `prepare_mixer`); attention needs `RopeDesc.rot_dim = 0` (NoPE); and `verify_pack`'s
3-role expert assumption was generalized to `arch.expert_roles` for the 2-role blobs. `ExpertTier` host/RAM/CPU expert
placement is needed for the 15–18 GB expert sections on 8 GB cards. No model C++ or cmake was changed by this task.

## License and notices

Cascade 3 is released under the **OpenMDW License Agreement, version 1.1 (OpenMDW-1.1)**; `meta.license` carries
`name`, `id = "OpenMDW-1.1"`, `url`, the full agreement text (`tools/convert/openmdw-1.1.txt`) and `notices` with the
model's base model and license (from `general.base_model.*` when the GGUF carries them, otherwise Cascade 3's known
base model `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16`, NVIDIA Nemotron Open Model License). `quantized_by` is
kept when declared. A GGUF without a license key defaults to OpenMDW 1.1 only when its geometry/layer pattern is
Cascade 3's; otherwise the declared name or `"see the model card"` is used. Redistributing a pack must retain the
license text and notices.

## Validation and tests

`tools/convert/arch/nemotronh.py` validates metadata (layer-array lengths, Mamba geometry divisibility, head dimensions,
expert routing counts, no MTP) and the complete tensor table: exact per-layer tensor names for each kind, shapes,
F32 norms/vectors/router bias (router F32 or BF16), absence of gate-expert/gate-shared/qk-norm tensors, whole-block
type geometry along dim 0 and per-expert slices, and metadata/tensor width agreement. `tools/convert/test_convert_nemotronh.py`
converts synthetic `nemotron_h_moe` and dense `nemotron_h` GGUFs end to end, verifies packs with `verify_pack.py`, and
covers the pixtral tokenizer and refusals; `tools/test_tokenizer.py` covers the pixtral split and `tekken` normalization.
