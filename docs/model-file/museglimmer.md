# Muse Glimmer 1.5 pack

The pack (`Muse-Glimmer-1.5-30B-NVFP4.basalt`) is built from Meta's NVFP4 release alone
([meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4), Apache-2.0):
NVIDIA Model Optimizer's `MIXED_PRECISION` export of the quantization-aware trained weights.
[checkpoint_museglimmer.py](../../tools/convert/checkpoint_museglimmer.py) is what `convert.py --checkpoint` runs on a
directory whose `config.json` has `model_type` `muse_glimmer`; `--head` and `--dflash2` do not apply. The vision tower is
converted with it, by [checkpoint_museglimmer_vision.py](../../tools/convert/checkpoint_museglimmer_vision.py). `--drafter` adds
Meta's DFlash 2 drafter
([meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant),
Apache-2.0) as `dflash.*` tensors ([checkpoint_museglimmer_drafter.py](../../tools/convert/checkpoint_museglimmer_drafter.py)).

```sh
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local-dir Muse-Glimmer-1.5-30B-NVFP4
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local-dir Muse-Glimmer-1.5-30B-NVFP4-assistant
python3 tools/convert/convert.py --checkpoint Muse-Glimmer-1.5-30B-NVFP4 --drafter Muse-Glimmer-1.5-30B-NVFP4-assistant \
    --out Muse-Glimmer-1.5-30B-NVFP4.basalt
```

`--name` sets the name the API reports. The conversion reads the release once and takes about a minute.

## Meta's bits, unchanged

Every value in the pack is the release's bytes. Nothing is rounded, requantized or converted to another format. The pack
moves bytes in three lossless ways, and the verify step undoes each one:

- The NVFP4 block scales (one UE4M3 byte per 16 values) are laid out in the 128-row x 4-group tiles of `NVFP4_PLANES`.
  The bytes are the same; only their order changes.
- A layer's `q_proj`, `gate_proj`, `k_proj` and `v_proj` are stacked by rows into one matrix, `attn_qgkv`. Their E2M1
  codes and block scales are copied unchanged. The stack is possible only because the four share one tensor scale
  (`weight_scale_2`), which the converter checks and the release's quantization spec states.
- The token embedding and the output head have 202,048 rows, which is not a multiple of 128. They are padded with zero rows
  to 202,112.
- The vision tower's MXFP8 matrices (E4M3 codes, one UE8M0 scale per 32 values) are laid out as MXFP8 blocks (type 46): per
  128 values the four scale bytes of its 32-value groups, then the 128 codes. A layer's `q_proj`, `k_proj` and `v_proj`
  are stacked by rows into one matrix, `v.blk.N.attn_qkv`, and their biases one after the other.

## What the file holds

The model has 52 layers: 39 sliding-window layers (window 2,048, rotary positions) and 13 global layers (every fourth,
no rotary positions), hidden 6,656, 32 query heads and 2 key/value heads of 128, gated attention, and a SwiGLU MLP of width
19,968.

| Part | Format |
| --- | --- |
| Attention projections (`attn_qgkv`: q, gate, k, v; `attn_output`), MLP (`ffn_gate`, `ffn_up`, `ffn_down`), token embedding, output head | NVFP4 (type 45, `NVFP4_PLANES`): E2M1 codes as stored, then the UE4M3 block scales in tiles; the FP32 `weight_scale_2` as `<name>.scale` |
| The MLP's static activation scales (`input_scale`) | F32 `<name>.input_scale`, as stored (the engine scales the MLP's prompt activations per token, as the model was trained) |
| Norms (a layer's four centered norms, the final norm) | BF16, as stored (the engine applies `1 + w` for the centered norms) |
| Vision attention (`v.blk.N.attn_qkv`, `v.blk.N.attn_out`) and the MLP's second product (`v.blk.N.ffn_down`) | MXFP8 (type 46), codes and scales as stored |
| Vision MLP's first product (`v.blk.N.ffn_up`) | NVFP4 (type 45), as the text model's |
| Vision patch embedding, position table, layer norms, biases, adapter (`v.adapter_fc1`, `v.adapter_fc2`), projection (`v.projection`) | BF16, as stored |

The drafter (`dflash.*`): five non-causal sliding-window layers whose attention and MLP sit inside two-tap dynamic
convolutions, a projection of the outputs of five of the model's layers, and a low-rank candidate selector. It has no
embedding or head of its own; it reads the model's.

When the pack holds the drafter the engine runs it (`--spec`, default 16 with a drafter, 0 without; 0 or 1 turns it
off): each tapped layer's output goes through its block of the projection as the layer ends, in prompt chunks and decode
windows alike, and a draft is one block of 16 rows (the last token, then 15 mask tokens) scored by the model's head before
its multiplier and softcap, as the release scores candidates. The model checks every draft, so greedy output is the same
with or without it.

| Part | Format |
| --- | --- |
| Feature projection (`dflash.fc.0` .. `dflash.fc.4`: the release's matrix over the five layers' outputs side by side, cut into its five column blocks, one per layer, codes and scales unchanged), attention (`attn_q`, `attn_k`, `attn_v`, `attn_output`) and MLP (`ffn_gate`, `ffn_up`, `ffn_down`) projections | NVFP4 (type 45, `NVFP4_PLANES`) as the model's, each with its FP32 `weight_scale_2` as `<name>.scale` |
| Convolutions (`attn_conv` / `ffn_conv`: `.weight` the kernel projection, `.base` the base kernel), norms, selector (`selector.hidden.weight`, `selector.pred`, `selector.succ`) | BF16, as stored |

## Sections

- `gguf`: every text tensor under Basalt's `museglimmer` names; `meta.tensors` gives each one's type, shape, size and move
  (`nvfp4_as_stored`, `weight_scale_2`, `as_stored`).
- `tokenizer/*`: the vocabulary, merges, token types and a tokenizer file, from `tokenizer.json` (byte-level BPE, 200,000
  tokens and 2,048 specials) and the chat template.
- `meta`: the model's settings from `config.json` (`gguf_kv`), the tensor table, the sources (file names, sizes and a
  fingerprint of each shard), the hash of `config.json`, and the license; with the drafter, its settings under
  `museglimmer.dflash.*` and its file and `config.json` in `meta.drafter`.

## Verify

```sh
python3 tools/convert/convert.py --verify Muse-Glimmer-1.5-30B-NVFP4.basalt --checkpoint Muse-Glimmer-1.5-30B-NVFP4
```

reads the pack back against the release it was built from and writes nothing. It checks every section's SHA-256, the sources
and `config.json` against `meta`, the tensor table against the converter's plan, and the tokenizer sections. It then checks
the release's bits independently of the converter: for every pack tensor it undoes the moves above (splits the stack, checks
that the padding rows are zero and drops them, takes the block scales back out of their tiles, splits the MXFP8 blocks back
into codes and scales) and compares the result byte for byte with the release's tensor. It also checks that every text and
vision tensor of the release is in the pack. A pack with the drafter takes `--drafter DIR` as well: the drafter's file and
`config.json` are checked against `meta.drafter`, and every drafter tensor byte for byte the same way. It exits 0 when
everything agrees. `tools/convert/test_checkpoint_museglimmer.py` converts and verifies a small synthetic release and shows
that a flipped byte is refused.

## From a GGUF

`tools/convert/arch/museglimmer.py` converts llama.cpp's GGUFs with `general.architecture` `muse-glimmer` (also
`muse_glimmer` and `museglimmer`):

```sh
python3 tools/convert/convert.py \
  --gguf /mnt/models/inferrum-models/muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
  --out /mnt/models/inferrum-models/muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.basalt \
  --name "Muse Glimmer 1.5 30B GSQ-RCO IQ3_S"
python3 tools/convert/convert.py --verify PACK.basalt --gguf SOURCE.gguf
```

Every tensor keeps the GGUF's bytes and type: nothing is dequantized, requantized or rounded.

- `gguf`, `meta.tensors`: all 731 text tensors as stored (`token_embd.weight` BF16, `output.weight`,
  `output_norm.weight`; per layer the four centered norms and `attn_q_norm`/`attn_k_norm` F32, and the attention
  `attn_q`, `attn_gate`, `attn_k`, `attn_v`, `attn_output` and FFN `ffn_gate`, `ffn_up`, `ffn_down` matrices). The
  mixed per-layer quant types of GSQ-RCO quants survive exactly (IQ3_S, IQ3_XXS, Q3_K, IQ4_XS, Q2_K, IQ2_S, IQ2_XS,
  Q8_0, IQ2_XXS, Q4_K, IQ1_M, IQ1_S and the single `Q2_0` `attn_gate` in layer 12). There are no routed experts, no MTP
  block and no side sections (`experts`, `experts.layout`, `hc8`, `mtp/*`, `vision/*` are absent).
- `dense`, `dense.index`: the 314 float tensors copied byte for byte (313 F32 norms and the BF16 token embedding), as
  the shared dense pool; quantized tensors are rows of `dense.index` with kind 0 and are served from `gguf`.
- `gguf_kv`: `general.architecture` normalized to `museglimmer` and every `muse-glimmer.*` key renamed to
  `museglimmer.*` (llama.cpp's `muse-glimmer.logit_scale` becomes `museglimmer.output_multiplier`). The fields
  llama.cpp does not write are derived from the GGUF: `attention.q_scale` from the constant `attn_q_norm.weight`
  (llama.cpp synthesizes it as a broadcast of `qk_scale_factor`, 3.87 in the local file) with `attn_k_norm.weight`
  checked to be all ones; `attention.post_norm_epsilon` 1e-8 (llama.cpp's `post_norm_eps` for this model);
  `vocab_size` from the tokenizer; `image_token_id` / `video_token_id` from `<|image|>` / `<|video|>` (200090/200091).
  Sampling defaults are `temp = 1.0`, `top_p = 0.95`, `top_k = 64` when the GGUF lacks them.
- `tokenizer/*`: the 200,048-token byte-level BPE vocabulary, merges, token types, `tokenizer.json` and
  `chat_template.jinja` (17 KB). The GGUF's `tokenizer.ggml.pre = llama4` is normalized to `museglimmer`: llama.cpp
  maps `llama4` to the GPT4O split (o200k cased words, digits in threes, `ignore_merges`), which is the split
  `src/models/museglimmer/adapter.cpp` runs. `meta.gguf_kv` carries `tokenizer.ggml.pre = museglimmer` too.
- `meta`: `arch` `museglimmer`, `geometry` (the normalized prefixed keys), `gguf_source` (source architecture,
  derivations), the tensor table, source fingerprint and the Apache License 2.0 text.

Refused: routed-expert tensors (`*_exps.weight`, router; Muse Glimmer 1.5 30B is dense), vision or drafter tensors
(`v.*`, `dflash.*`, `mtp.*`), metadata for a vision tower or drafter, malformed geometry (head width other than 128,
widths not multiples of 256, head counts not fitting the engine's 32 heads / power-of-two groups, wrong per-layer
pattern, missing tokenizer template/tokens/`<|image|>`), quantized norm weights, non-constant or non-positive q norm
weights, non-unit k norm weights, missing/extra/wrong-shape tensors, and the options `--drafter`, `--dflash2`, `--dfly`,
`--dspark`, `--mmproj`, `--sections-from`, `--mtp-source`, `--mtp-dense`, `--draft-vocab`. `--compat-bf16` is accepted
but changes nothing (no conversion records). `--dry-run` prints the section plan and `--verify` checks every section
SHA-256 and tensor byte against the GGUF.

### DFlash and vision

The local optional `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` is architecture `dflash` (5 layers, Q4_K/Q6_K projections
and F32 norms/convolutions/selector, llama.cpp tensor names `fc.weight`, `selector_*`, `blk.L.*_conv_base/_proj`,
`dflash.target_layers = [2, 14, 26, 38, 50]`). The engine's drafter (`src/models/museglimmer/drafter_load.cpp`) reads
`dflash.*` projections as NVFP4_PLANES with F32 `.scale`, norms/convolutions/selector as BF16, and target layers
`[1, 13, 25, 37, 49]`, so the Q4_K/Q6_K/F32 GGUF is not converted: a standalone `dflash` GGUF, `--drafter`,
`--dflash2`, `--dfly` and `--dspark` are refused with a clear message. Attach Meta's DFlash 2 NVFP4 assistant release with
`convert.py --checkpoint Muse-Glimmer-1.5-30B-NVFP4 --drafter Muse-Glimmer-1.5-30B-NVFP4-assistant` (or keep the GGUF
pack text-only). The local model GGUF carries no vision tower (`--mmproj` is refused); the tower is converted from the
NVFP4 release with `--checkpoint` as `v.*` MXFP8/NVFP4_PLANES/BF16 tensors.

### Loader gaps for GGUF packs

The pack is truthful about the GGUF's native types, but the current engine `src/models/museglimmer/` path is still the
NVFP4 release loader: `model.cpp` `mat()` requires NVFP4_PLANES (type 45) + F32 `.scale`, `norm()` requires BF16
centered norms (it applies `1 + w`), the prompt path requires the release's static MLP `input_scale` tensors, and the
attention q, gate, k and v projections are stacked as `attn_qgkv`; `attn_q_norm`/`attn_k_norm` weights are not read (the
geometry's `q_scale` is used). The old-GPU build only stubs `stq_prompt_mxfp8` and has no migrated `museglimmer` model
path, so this pack does not load there yet: a load of it reaches `MuseGlimmerModel::plan` and is refused on the first
projection (e.g. `token_embd.weight is not NVFP4_PLANES`). A future old-GPU `museglimmer` path must read the `gguf`/`dense`
tensors through the backend codec and honour GGUF conventions: the F32 layer norms already hold `1 + w` (llama.cpp's
converter folded the shift in), `attn_q_norm`/`attn_k_norm` carry the q scale/identity rather than being absent, the MLP
has no static `input_scale` tensors, and llama.cpp unpermuted q/k into its NORM rope layout.

Old-GPU codec policy (`src/backend/common/codec/codec.hpp`, `8ea393e60`): Q8_0/I8 are Native on dp4a profiles
(sm_61/70/72/75/80/86); Q2_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL and IQ4_XS are software Decode; the scalar-only
IQ1_S/IQ1_M, IQ2_XXS/IQ2_XS/IQ2_S and IQ3_XXS/IQ3_S families are Repack to Q8_0 on every old-card family through the
exact scalar decoders (explicit allow-repack required, never Native/Decode); Norm accepts only F32/F16/BF16; Vision is
None on the old-GPU backends; NVFP4_PLANES is None on Turing/Ampere (Repack on Volta/Pascal), so even the NVFP4 release
path is not runnable on the local RTX 3070/2070 SUPER old-GPU path without a migrated model path.

## STQ packs

A dense STQ-Trellis (`PAIR1`) pack replaces any or all of the 52 layers' five dense projections (`attn_qgkv`,
`attn_output`, `ffn_gate`, `ffn_up`, `ffn_down`) with `STQ_PAIR1` blobs while keeping the token embedding, output head,
norms, vision tower, and DFlash 2 drafter unchanged:

- **Section & types:** STQ projection tensors live in the `stq` section under the same tensor names (`<name>.weight`)
  with type IDs `192..212` corresponding to `rate_n = 24..64` (step 2, 1.50 to 4.00 bpw) and shape `[K, rows]`.
- **Metadata:** `meta.stq` records the STQ format metadata and per-projection layout (`stq.layout`); `attn_qgkv` keeps the
  same stacked `[q, gate, k, v]` row layout as the NVFP4 pack.
- **Verification:** `tools/convert/verify_museglimmer_stq.py` checks section hashes, tensor shapes, `STQ_PAIR1` byte
  lengths, and optional dequantization against a BF16 checkpoint (`tools/convert/test_verify_museglimmer_stq.py`).
- **Rate maps:** The published 4-tier lineup on
  [Hugging Face](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt) replaces all 260 projections
  (`52` layers × `attn_qgkv`, `attn_output`, `ffn_gate`, `ffn_up`, `ffn_down`) with adaptive mixed-bitrate allocation
  (attention allocated `0.50 bpw` higher than MLP on average): `3.50bpw-Attn4.00` (`4.00` attn / `3.00–4.00` MLP,
  weighted avg `3.59 bpw`), `3.00bpw-Attn3.50` (`3.25–3.75` / `2.50–3.625`, avg `3.09 bpw`), `2.50bpw-Attn3.00`
  (`2.75–3.25` / `2.00–3.125`, avg `2.59 bpw`), and `2.00bpw-Attn2.50` (`2.25–2.75` / `1.625–2.625`, avg `2.09 bpw`).
