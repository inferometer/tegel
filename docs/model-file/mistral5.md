# Mistral 5 Nano pack

The pack (`Mistral-5-Nano-Preview-MXFP4.basalt`) is built from Mistral's consolidated release alone
([mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), revision
`9cd610c3f4de49ebdaed5ca745acee74757713d6`, Mistral 5 Ecosystem Open-Weight License): `consolidated-*.safetensors`,
`params.json` and `tekken.json`. The MTP drafter's block is in the release. [checkpoint_mistral5.py](../../tools/convert/checkpoint_mistral5.py)
is what `convert.py --checkpoint` runs on a directory that holds `params.json` and `tekken.json`; `--drafter` and `--head`
do not apply there.

The built pack is on Hugging Face:

```sh
hf download jesdga/Mistral-5-Nano-Basalt Mistral-5-Nano-Preview-MXFP4.basalt --local-dir models
```

To convert it yourself:

```sh
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --revision 9cd610c3f4de49ebdaed5ca745acee74757713d6 \
  --local-dir Mistral-5-Nano-Preview
python3 tools/convert/convert.py --checkpoint Mistral-5-Nano-Preview \
  --out Mistral-5-Nano-Preview-MXFP4.basalt --workers 16
```

`--no-vision` leaves the image encoder out; `--name` sets the name the API reports. The conversion reads the release once,
holds no tensor whole, and takes a few minutes on a machine with enough cores and a fast disk.

## What the file holds

The model has 72 blocks (32 DeltaProduct mixers, 8 sparse attention, 28 MoE and 4 dense MLP) and the MTP block.

| Part | Format |
| --- | --- |
| Routed experts of the 28 MoE layers and the MTP block (512 a layer, top 10, hidden 3,072, expert width 4,096, latent 768) | MXFP4, the release's bits, packed unchanged |
| Sparse attention projections, indexer queries | MXFP8 under the release's own block-32 scales |
| Shared experts, dense MLPs, MTP input projection | MXFP8 under the release's own block-32 scales |
| DeltaProduct mixer projections | MXFP8, the smallest power-of-two scale per 32 values |
| Output head | MXFP8, the smallest power-of-two scale per 32 values (the drafter screens with a 2-bit copy of it made at load; the main model verifies) |
| Token embedding, routers, latent projections, decay and beta projections, indexer keys and head weights | BF16, as stored |
| Norms, short convolutions, decay terms, residual streams' read, write and retain logits, router biases | F32 |
| Vision tower, merger and adapter | BF16, as stored |

## Sections

- `experts`, `experts.layout`: the routed experts of the 28 MoE layers and of the MTP block (last), 512 to a layer, one MXFP4
  (ggml type 39, 17 bytes per 32 values) blob per expert in `[up | down]` order (there is no gate matrix), packed bit for bit
  from the release's E2M1 nibbles and UE8M0 block scales. `experts.layout` has one `layer gu_type d_type offset blob_bytes`
  line per layer after a header line.
- `gguf`: every other tensor under Basalt's `mistral5` names, each in one form (`meta.tensors` gives type, shape, size and how
  it was made):
  - MXFP8 (type 46, four UE8M0 scales then 128 E4M3 codes per 128 values), rounded once from BF16: under the release's
    own block-32 scales for the sparse attention's projections, the indexer's queries, the shared experts, the dense MLPs and
    the MTP input projection (`mxfp8_release`); under the smallest power-of-two scale per 32 values that brings the largest
    magnitude within 448 for the DeltaProduct projections and the output head (`mxfp8_own`).
  - BF16 as stored: the token embedding, the routers, the latent projections, the decay and beta projections, the indexer's
    keys and head weights, and the vision tower, merger and adapter.
  - F32: norms, the short convolutions, decay terms, the residual streams' read, write and retain logits, router biases.
- `tokenizer/*`: the vocabulary, merges, token types and a tokenizer file, from `tekken.json` (the byte-level ranks as
  merges; the 1,000 control tokens first).
- `meta`: the model's settings from `params.json` (`gguf_kv`), the tensor table, the sources (file names, sizes and a
  fingerprint of each shard), the hashes of `params.json` and `tekken.json`, and the license.

There is no `vision/mmproj` section: the image encoder's tensors (`v.*`) are in `gguf`, and the engine stages them from there.
A pack made from a GGUF for older cards has no `v.*` tensors: there `convert.py --mmproj FILE --into PACK` adds llama.cpp's
projector file (`clip.projector_type` pixtral) as `vision/mmproj`, byte for byte.
How each tensor rounds and what it costs in quality: [precision](../precision/mistral5.md).

## Verify

```sh
python3 tools/convert/convert.py --verify Mistral-5-Nano-Preview-MXFP4.basalt --checkpoint Mistral-5-Nano-Preview --workers 16
```

reads the pack back against the release it was built from and writes nothing: every section's SHA-256, the sources and the
two JSON files against `meta`, the tensor table against the converter's plan of the release, every expert and every tensor
repeated from the release (the roundings are deterministic) and compared byte for byte, the experts layout, and the
tokenizer sections. It exits 0 when everything agrees. `tools/convert/test_checkpoint_mistral5.py` converts and verifies a
small synthetic release and shows that a flipped byte in any section kind is refused.

## GGUF conversion (`nemochonk`)

Unsloth's llama.cpp-converted `NemoChonk-Nano-95B-A7B-Preview-*.gguf` files (`general.architecture = nemochonk`)
convert with the same tool through [`arch/mistral5.py`](../../tools/convert/arch/mistral5.py):

```sh
python3 tools/convert/convert.py \
  --gguf NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --out NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-mistral5.basalt --compat-bf16
```

That is the pack for the main backend. For an old-GPU build leave `--compat-bf16` out, which keeps the GGUF's own Q8_0
values for the dense matrices (why: below); both backends' packs hold the same experts:

```sh
uv tool run --from huggingface-hub hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF --include "UD-Q4_K_XL/*" --local-dir models
.venv/bin/python tools/convert/convert.py \
  --gguf models/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --out models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-q8dense-mistral5.basalt
```

The download is 53 GB in two files and the pack as large again, so 107 GB of disk while both are there. `.venv/bin/python` is the
Python that the build makes. It has numpy, which the converter needs.

`--gguf` shard 1 finds its `-00002-of-00002` neighbour by name; `--dry-run` prints the section plan without writing;
`--name` overrides `general.name` plus the quant tag from the file name. The arch rule is registered for
`nemochonk` and the `mistral5` alias.

The GGUF folds each block's FFN into the same `blk.N` (40 blocks in the release's quant), while the pack keeps the
release's sublayer pattern (72 characters: 32 `M` DeltaProduct, 8 `*` sparse attention, 28 `E` after their mixer, 4
`-` dense MLPs). The converter rebuilds that pattern from `attention.head_count_kv`, `feed_forward_length` and
`expert_feed_forward_length`, maps each GGUF block's tensors to the mixer and/or MLP sublayer's `blk.<sublayer>` names,
and records the map in `meta.geometry`. `meta.gguf_kv` carries the pack's `mistral5.*` keys plus the source metadata,
license id/link/quantizer, sampling defaults, normalized `tokenizer.ggml.pre = mistral5` (from `tekken-num3`), the
tokenizer arrays, and `tokenizer.chat_template` when present; `tokenizer/*` is extracted from that metadata.

llama.cpp's NemoChonk converter bakes release transforms into the GGUF; this converter reverses them:

- `hc_*_read` / `hc_*_write` / `hc_moe_read` / `hc_head_read` hold `sigmoid(x)` or `2*sigmoid(x)`: inverted to the
  pack's logits. `hc_*_mix` holds the diagonal `1 - max_forget*sigmoid(-retention_logit)`: off-diagonal entries must
  be zero and the diagonal is inverted to the pack's three retention logits (the stored `residual.max_forget` is 0.1
  where possible, widened slightly when an F16 source rounded a diagonal to/below 0.9; the runtime effective value
  matches the source diagonal).
- `ssm_a` is `-exp(A_log)`: inverted with `log(-ssm_a)` to `gdp_a_log`; non-negative values are refused.
- GDP `attn_k`, `attn_v`, `ssm_beta` and the k/v `ssm_conv1d` channels are in house-holder-major row order: restored
  to head-major order; `ssm_conv1d`'s q/k/v channel concatenation is split and rebuilt as F32.
- Combined pack tensors are built from their GGUF parts: `gdp_in` (`attn_q | unreordered attn_k | unreordered
  attn_v | attn_gate`), `gdp_ab` (`ssm_alpha | unreordered ssm_beta`), `attn_qkv`, `idx_kw` (indexer keys + weights,
  padded to 16 rows), and the pack's `shexp_*`, `ffn_*`, `gdp_out`, `attn_out`, `idx_q`, `token_embd` and `output`.
- Pack forms with `--compat-bf16`: projections are MXFP8 (type 46, own smallest power-of-two scale per 32 values);
  routers, latent projections, decay/beta, indexer keys/weights and token embedding are BF16; norms, convolutions,
  residual ports, router biases and decay terms are F32.
- Routed experts: MXFP4 (ggml type 39) GGUF slices are copied bit-exact into `[up | down]` blobs in `experts`, with
  `experts.layout` v6 (one line per MoE layer with the types of up and down). Other types (IQ2_S, IQ3_S, Q3_K, ...) keep
  their bytes too, each layer with its own blob size; with `--compat-bf16` those layers are dequantized and re-encoded to
  MXFP4 (recorded in `meta.conversions.experts` and `meta.experts.source_types`). The old-GPU backend refuses a kept type it
  has no kernel for ([its types](../oldgpu/TENSOR_TYPES.md)); up and down may differ, also with MXFP4 on one side only.
- Without `--compat-bf16` a dense matrix whose sources are all quantized or BF16 keeps their bytes, with its rows reordered and
  joined as above: the pack then has the GGUF's own values. Sources of different types stay apart, as `gdp_in.0`,
  `gdp_in.1`, ... from the first row on, neighbours of one type together; the indexer's keys and weights are two tensors
  (`idx_k`, `idx_w`). The old-GPU backend reads these; the main backend needs the MXFP8 and BF16 forms, so its packs need
  the flag. The reason to keep them: the release's dense matrices are BF16, and over all rows of its output head and one
  layer's shared expert the GGUF's Q8_0 values are 0.55 % (rms) from them, the pack made with the flag 2.7 %, because it
  rounds a second time to three mantissa bits.
- Any GGUF type change that rounds or dequantizes (float -> MXFP8, F32 -> BF16 where low bits are set) requires
  `--compat-bf16`. Exact forms (F32 copy/transform, F16/BF16 -> F32 widening, BF16 copy, or
  F32 -> BF16 when all low 16 bits are zero) do not. Unsupported tensors, `nextn_predict_layers`/MTP blocks, vision
  tensors and a separate `--mmproj` are refused explicitly.

Dry runs with `--compat-bf16`: three of Unsloth's NemoChonk Nano GGUFs (UD-Q4_K_XL shard 1 expands to
shard 2, UD-IQ3_XXS, IQ2_M) all plan 9 sections / 50.370 GiB: `experts` 47,915,728,896 B (28 layers x 512 experts x
3,342,336 B), `gguf` 6,127,206,400 B (840 tensors), `meta` 13.9 MB, and five tokenizer sections. The local GGUFs are
text-only and trunk-only: no `nextn_predict_layers`, no MTP block and no vision (`v.*`) tensors, so the converted pack
has no MTP drafter and no image encoder (a `--vision` request is refused by the mistral5 adapter; no `--mtp-source`
path exists for this GGUF rule). A full UD-Q4_K_XL conversion to
`NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-mistral5.basalt` produced 50.370 GiB in 167.2 s (native MXFP4 experts
copied, dense forms converted with `--compat-bf16`); a full `--verify` of it against shard 1 (which found shard 2)
returned `OK` (exit 0).

Verify a GGUF-built pack against its source with:

```sh
.venv/bin/python tools/convert/convert.py --verify PACK.basalt \
  --gguf NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
```

It re-runs the plan (using the `compat_bf16` mode recorded in `meta.conversions`), checks every section's SHA-256 and
alignment, compares `meta` and every tensor/expert byte with the regenerated conversion, and checks the tokenizer
sections. `tools/convert/test_convert_mistral5.py` covers a synthetic four-block GGUF end to end.

### Runtime

The pack layout matches the `mistral5` adapter and loader (`src/models/mistral5/pack.cpp` and `model.cpp`). An upstream build
runs it as the Mistral 5 pack above. An old-GPU build runs it with the backend in `src/models/mistral5/oldgpu`, on one card
or two; [GPUs](../configuration/gpus.md) says which two-card mode to choose.

What an old-GPU build needs, measured with the Q8_0 pack (49.66 GiB on disk) on two 8 GB cards and 60 GB of RAM:

- **RAM:** the experts are 44.6 GiB, and those not in VRAM are held in page-locked RAM: 37 to 38 GiB there. 64 GB of RAM
  is the size to have. With less free, the rest of the experts are read from the pack while it runs, which is slower, and
  the start warns how many. One 11 GB card held all 44.6 GiB in RAM, and with the server loaded 48 of 62 GiB were in use.
- **VRAM:** `peer` ran contexts up to 196,608 on 8 GB cards, with shorter prompt chunks the longer the context; 262,144 needs `split` there.

### A drafter for the GGUF pack

An old-GPU build drafts for this pack with a file beside it ([what it does](../models/mistral5.md#on-rtx-20-and-rtx-30-cards)). You make it
from the public drafter; Tegel ships neither. Both are under the Mistral 5 Ecosystem Open-Weight License, a modified MIT: read its terms first and
keep its notice with a copy you pass on.

```sh
uv tool run --from huggingface-hub hf download tlwu/NemoChonk-Nano-95B-A7B-DFlash2 --local-dir NemoChonk-DFlash2
.venv/bin/python tools/convert/convert.py --drafter NemoChonk-DFlash2 --out models/NemoChonk-DFlash2.basalt
```

`--mtp models/NemoChonk-DFlash2.basalt` then loads it. The file has 0.55 GB: the projections as NVFP4 planes, the convolutions and the
selector in BF16 as stored, and the tokens it may propose from `data/draft-vocab/mistral5-mtp.txt` (`--draft-vocab FILE` gives another list:
the ids as raw int32 values, not as text). Its
`tap_mode` is `readout`: a target layer names the mixer whose normed input the drafter reads, and 72, the number of sublayers, what
the output head reads. A drafter that reads layers' outputs is refused, as this one is by a model that gives those.
