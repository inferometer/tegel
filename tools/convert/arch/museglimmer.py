"""Muse Glimmer 1.5 30B from llama.cpp's GGUF (`general.architecture` `muse-glimmer`).

The text model is a dense decoder of 52 layers (13 global layers without rotary positions, 39 sliding-window layers of
window 2048), hidden 6,656, SwiGLU FFN 19,968, 32 query heads and 2 key/value heads of 128 with `sigmoid(gate)` around
the attention output, centered norms (`1 + w`), a final RMS norm and a logit multiplier + soft cap. There are no routed
experts, no MTP block and no vision tower or drafter tensors in the model GGUF.

Every tensor keeps the GGUF's bytes and type: the quantized projections (mixed per-layer IQ/K/Q types as community
quants such as GSQ-RCO use, including `Q2_0`) and the quantized output head stay in `gguf` as stored, while the float
tensors (the token embedding BF16, the 313 F32 norms and q/k norm weights) are copied byte for byte into `dense` /
`dense.index` and also remain in `gguf` and `meta.tensors` (the layout of the other GGUF arch rules). Nothing is
dequantized, re-quantized or rounded.

The GGUF's metadata is normalized to the engine's `museglimmer` architecture: `general.architecture` becomes
`museglimmer`, every `muse-glimmer.*` key becomes `museglimmer.*`, and the fields llama.cpp does not store are derived
from the GGUF so the engine's `museglimmer` adapter and `pack.cpp` accept the geometry:

  museglimmer.output_multiplier         <- muse-glimmer.logit_scale (llama.cpp's name for the model's output multiplier)
  museglimmer.attention.q_scale         <- attn_q_norm.weight, which llama.cpp synthesizes as a constant broadcast of
                                           qk_scale_factor (attn_k_norm.weight is checked to be all ones)
  museglimmer.attention.post_norm_epsilon <- 1e-8 (llama.cpp's `post_norm_eps` for this model; not in the GGUF)
  museglimmer.vocab_size                <- the tokenizer's token count (checked against token_embd's rows)
  museglimmer.image_token_id / video_token_id <- the ids of `<|image|>` and `<|video|>` in the tokenizer

The tokenizer pre-tokenizer label `llama4` (llama.cpp maps it to GPT4O, the o200k split with ignore_merges that this
model's tokenizer.json uses) is normalized to `museglimmer` (tools/tokenizer.py), and the chat template is carried into
`tokenizer/chat_template.jinja` and `meta.gguf_kv`.

The engine's current `museglimmer` model path (src/models/museglimmer/model.cpp) reads Meta's NVFP4 release layout only:
NVFP4_PLANES projections stacked as attn_qgkv, BF16 centered norms, F32 `.scale` / `.input_scale` tensors and STQ_PAIR1
overrides. It does not decode K/IQ quantized dense tensors or read attn_q_norm/attn_k_norm; old-GPU backends currently
have no migrated museglimmer model path. The pack therefore records the source truthfully and leaves the runtime loader
work to that model path (see docs/model-file/museglimmer.md#from-a-gguf for the gap and old-GPU codec policy).

A DFlash GGUF (architecture `dflash`, Q4_K/Q6_K/F32) is not converted: the engine's `dflash.*` drafter reads the NVFP4
assistant release's NVFP4_PLANES and BF16 tensors, and `--drafter` expects Meta's assistant directory with
`--checkpoint`. `--drafter`, `--dflash2`, `--dfly`, `--dspark`, `--mmproj` and `--sections-from` are refused here.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import Arch, gguf_stem, register

ARCH = "museglimmer"
SOURCE_ARCHS = ("muse-glimmer", "muse_glimmer", "museglimmer")
P = ARCH + "."
SOURCE_PREFIXES = ("muse-glimmer.", "muse_glimmer.", "museglimmer.")
FLOAT_TYPES = frozenset({"F32", "F16", "BF16"})
DEFAULT_POST_NORM_EPS = 1e-8
APACHE_TEXT = (Path(__file__).resolve().parent.parent / "apache-2.0.txt").read_text(encoding="utf-8")
# the 14 tensors of a layer (the model is dense; there are no expert tensors)
LAYER_MATRICES = ("attn_q.weight", "attn_gate.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                  "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")
LAYER_NORMS = ("attn_norm.weight", "post_attention_norm.weight", "ffn_norm.weight", "post_ffw_norm.weight")
LAYER_QK_NORMS = ("attn_q_norm.weight", "attn_k_norm.weight")


def _err(msg):
    from model_sections import ConvertError
    return ConvertError(msg)


def _uint(kv, key):
    v = kv.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or int(v) != v or int(v) <= 0:
        raise _err(f"the GGUF lacks a positive {key} ({v!r})")
    return int(v)


def _pos_float(kv, key):
    v = kv.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) <= 0:
        raise _err(f"the GGUF lacks a positive {key} ({v!r})")
    return float(v)


def _shape_is(t, want):
    got = [int(d) for d in t.shape]
    while len(got) > len(want) and got[-1] == 1:
        got.pop()
    return got == list(want)


def _values(model, name):
    """The float values of a F32/F16/BF16 tensor as float32 (no quantization)."""
    _, t, _ = model.where[name]
    raw = np.asarray(model.bytes(name), dtype=np.uint8)
    if t.type_name == "F32":
        return raw.view("<f4").astype(np.float32)
    if t.type_name == "F16":
        return raw.view("<f2").astype(np.float32)
    if t.type_name == "BF16":
        return ((raw.view("<u2").astype(np.uint32)) << 16).view(np.float32)
    raise _err(f"{name}: is {t.type_name}, expected F32, F16 or BF16")


class MuseGlimmer(Arch):
    name = ARCH
    # every tensor stays as stored: quantized tensors are native in `gguf`, floats stay F32/F16/BF16 in `dense`
    form_table = {}
    side_sections = False          # no hc8, no MTP sections, no vision projector side section
    mmproj_only = False            # --mmproj is refused (check_args)
    sampling_kv = {"general.sampling.temp": 1.0, "general.sampling.top_p": 0.95, "general.sampling.top_k": 64}

    def __init__(self):
        self._source_arch = SOURCE_ARCHS[0]
        self._info = None

    # ------------------------------------------------------------------ metadata
    def split_source(self, model, kv):
        """Normalize `muse-glimmer.*` metadata to `museglimmer.*`, derive the fields llama.cpp's GGUF omits, and derive
        q_scale from the synthesized attn_q_norm weights. Refuses routed-expert/drafter/vision tensors."""
        names = list(model.where)
        bad = [n for n in names if n.startswith(("v.", "dflash.", "mtp."))]
        if bad:
            raise _err("museglimmer GGUF conversion does not convert vision or drafter tensors: " + ", ".join(bad[:8]))
        exps = [n for n in names if "_exps.weight" in n or "ffn_gate_inp" in n or "exp_probs_b" in n]
        if exps:
            raise _err("museglimmer is a dense model (no routed experts); the GGUF carries expert tensors: " +
                       ", ".join(exps[:8]))
        arch = None
        for g in model.files:
            if "general.architecture" in g.metadata:
                arch = g.metadata.get("general.architecture")
                break
        if arch is None:
            arch = kv.get("general.architecture")
        if arch not in SOURCE_ARCHS:
            raise _err(f"not a Muse Glimmer GGUF (general.architecture={arch!r}; expected muse-glimmer)")
        self._source_arch = arch

        for g in model.files:
            md = g.metadata
            new = {}
            for key, value in md.items():
                if key == "general.architecture":
                    k2, v2 = key, ARCH
                elif key == "tokenizer.ggml.pre":
                    if value not in ("llama4", "gpt-4o", "museglimmer"):
                        raise _err(f"tokenizer.ggml.pre={value!r}: the Muse Glimmer tokenizer runs the GPT4O split "
                                   "(llama.cpp labels it llama4)")
                    k2, v2 = key, ARCH
                elif key.startswith(SOURCE_PREFIXES):
                    suffix = key.partition(".")[2]
                    if suffix == "logit_scale":       # llama.cpp's key for the model's output_multiplier
                        k2 = P + "output_multiplier"
                    else:
                        k2 = P + suffix
                    v2 = value
                else:
                    k2, v2 = key, value
                if k2 in new and new[k2] != v2:
                    raise _err(f"the GGUF has two conflicting values for {k2}")
                new[k2] = v2
            md.clear()
            md.update(new)

        target = next((g.metadata for g in model.files if "general.architecture" in g.metadata), None)
        if target is None:
            target = model.files[0].metadata if model.files else {}
        tokens = target.get("tokenizer.ggml.tokens")
        if not isinstance(tokens, (list, tuple)) or not tokens:
            raise _err("the GGUF lacks tokenizer.ggml.tokens")
        token_id = {str(t): i for i, t in enumerate(tokens)}
        for key, token in (("image_token_id", "<|image|>"), ("video_token_id", "<|video|>")):
            k = P + key
            if k not in target:
                if token not in token_id:
                    raise _err(f"tokenizer.ggml.tokens lacks {token!r} (needed for {k})")
                target[k] = int(token_id[token])
        if P + "vocab_size" in target and int(target[P + "vocab_size"]) != len(tokens):
            raise _err(f"{P}vocab_size={target[P + 'vocab_size']} disagrees with the tokenizer's {len(tokens)} tokens")
        target.setdefault(P + "vocab_size", len(tokens))
        target.setdefault(P + "attention.post_norm_epsilon", float(np.float32(DEFAULT_POST_NORM_EPS)))

        n = _uint(target, P + "block_count")
        hd = _uint(target, P + "attention.key_length")
        if hd != 128:
            raise _err(f"attention key length {hd}; the engine runs head_dim 128")
        q_scale = None
        for l in range(n):
            b = f"blk.{l}."
            for suffix in ("attn_q_norm.weight", "attn_k_norm.weight"):
                name = b + suffix
                if name not in model.where:
                    raise _err(f"the GGUF lacks {name} (needed to derive {P}attention.q_scale)")
                t = model.where[name][1]
                if not _shape_is(t, [hd]) or t.type_name not in FLOAT_TYPES:
                    raise _err(f"{name} is {t.type_name} {list(t.shape)}; expected a float [{hd}] q/k norm weight")
                vals = _values(model, name)
                if vals.size != hd:
                    raise _err(f"{name}: {vals.size} values, expected {hd}")
                if suffix == "attn_q_norm.weight":
                    v0 = float(vals[0])
                    if not math.isfinite(v0) or v0 <= 0 or not np.allclose(vals, v0, rtol=1e-6, atol=1e-7):
                        raise _err(f"{name} is not a constant positive q_scale broadcast "
                                   "(llama.cpp's synthesized qk_scale_factor)")
                    if q_scale is None:
                        q_scale = float(np.float32(v0))
                    elif not math.isclose(q_scale, float(np.float32(v0)), rel_tol=1e-6):
                        raise _err(f"{name}: q_scale {v0} differs from layer 0's {q_scale}")
                else:
                    if not np.allclose(vals, 1.0, rtol=1e-6, atol=1e-7):
                        raise _err(f"{name} is not all ones (llama.cpp's synthesized identity k norm)")
        target[P + "attention.q_scale"] = q_scale
        # record the normalized geometry for check_tensors, which does not receive the metadata
        self._info = None

    def check(self, kv, own):
        if kv.get("general.architecture") != ARCH:
            raise _err(f"not a museglimmer GGUF (general.architecture={kv.get('general.architecture')!r})")
        for k in kv:
            if k.startswith(P + "vision.") or k.startswith(P + "dflash."):
                raise _err(f"the GGUF carries {k}: vision towers and DFlash drafters are not converted from GGUF")
        n = _uint(kv, P + "block_count")
        h = _uint(kv, P + "embedding_length")
        ff = _uint(kv, P + "feed_forward_length")
        n_head = _uint(kv, P + "attention.head_count")
        n_kv = _uint(kv, P + "attention.head_count_kv")
        hd = _uint(kv, P + "attention.key_length")
        value_len = _uint(kv, P + "attention.value_length") if P + "attention.value_length" in kv else hd
        context = _uint(kv, P + "context_length")
        window = _uint(kv, P + "attention.sliding_window")
        eps = _pos_float(kv, P + "attention.layer_norm_rms_epsilon")
        post_eps = _pos_float(kv, P + "attention.post_norm_epsilon")
        q_scale = _pos_float(kv, P + "attention.q_scale")
        theta = _pos_float(kv, P + "rope.freq_base")
        out_mult = _pos_float(kv, P + "output_multiplier")
        softcap = _pos_float(kv, P + "final_logit_softcapping")
        if hd != 128 or value_len != hd:
            raise _err(f"attention key/value length {hd}/{value_len}; the engine runs head_dim 128")
        if h % 256 or ff % 256 or (n_head * hd) % 256:
            raise _err("embedding_length, feed_forward_length and head_count * key_length must be multiples of 256")
        if n_kv < 1 or n_head % n_kv:
            raise _err(f"attention.head_count {n_head} is not a multiple of head_count_kv {n_kv}")
        group = n_head // n_kv
        if n_head > 32 or group > 16 or (group & (group - 1)):
            raise _err(f"attention heads {n_head}/{n_kv}: the engine runs at most 32 query heads and a power-of-two "
                       "group up to 16 per KV head")
        pattern = kv.get(P + "attention.sliding_window_pattern")
        if not isinstance(pattern, (list, tuple)) or len(pattern) != n:
            raise _err(f"{P}attention.sliding_window_pattern must list {n} booleans, one per layer")
        swa = []
        for i, v in enumerate(pattern):
            if not isinstance(v, (bool, int)) or int(v) not in (0, 1):
                raise _err(f"{P}attention.sliding_window_pattern[{i}]={v!r} is not a boolean")
            swa.append(bool(v))
        tokens = kv.get("tokenizer.ggml.tokens")
        if not isinstance(tokens, (list, tuple)) or not tokens:
            raise _err("the GGUF lacks tokenizer.ggml.tokens")
        if kv.get("tokenizer.ggml.model") != "gpt2":
            raise _err(f"tokenizer.ggml.model={kv.get('tokenizer.ggml.model')!r}; expected gpt2 byte-level BPE")
        if not isinstance(kv.get("tokenizer.ggml.merges"), (list, tuple)):
            raise _err("the GGUF lacks tokenizer.ggml.merges")
        types = kv.get("tokenizer.ggml.token_type")
        if types is not None and (not isinstance(types, (list, tuple)) or len(types) != len(tokens)):
            raise _err(f"tokenizer.ggml.token_type has {len(types) if isinstance(types, (list, tuple)) else '?'} entries, "
                       f"the tokenizer has {len(tokens)} tokens")
        if not isinstance(kv.get("tokenizer.chat_template"), str) or not kv["tokenizer.chat_template"]:
            raise _err("the GGUF lacks tokenizer.chat_template (the Muse Glimmer chat template)")
        if kv.get("tokenizer.ggml.pre") != ARCH:
            raise _err(f"tokenizer.ggml.pre={kv.get('tokenizer.ggml.pre')!r}; expected {ARCH!r} after normalization")
        vocab = len(tokens)
        if P + "vocab_size" in kv and int(kv[P + "vocab_size"]) != vocab:
            raise _err(f"{P}vocab_size={kv[P + 'vocab_size']} disagrees with the tokenizer's {vocab} tokens")
        for key in ("image_token_id", "video_token_id"):
            v = kv.get(P + key)
            if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < vocab:
                raise _err(f"{P}{key}={v!r} is not a token id in 0..{vocab - 1}")
        self._info = {"n": n, "h": h, "ff": ff, "n_head": n_head, "n_kv": n_kv, "hd": hd,
                      "context": context, "window": window, "eps": eps, "post_eps": post_eps,
                      "q_scale": q_scale, "theta": theta, "out_mult": out_mult, "softcap": softcap,
                      "swa": swa, "vocab": vocab, "source_arch": self._source_arch}

    def check_tensors(self, tensors):
        info = self._info
        if info is None:
            raise _err("museglimmer: check() must validate the geometry before check_tensors()")
        from gguf_reader import BLOCK_GEOMETRY
        n, h, ff, n_head, n_kv, hd, vocab = (info["n"], info["h"], info["ff"], info["n_head"], info["n_kv"],
                                             info["hd"], info["vocab"])
        qd, kd = n_head * hd, n_kv * hd
        expected = {"token_embd.weight", "output.weight", "output_norm.weight"}
        for l in range(n):
            b = f"blk.{l}."
            expected.update(b + s for s in LAYER_MATRICES)
            expected.update(b + s for s in LAYER_NORMS)
            expected.update(b + s for s in LAYER_QK_NORMS)
        names = set(tensors)
        missing = sorted(expected - names)
        extra = sorted(names - expected)
        if missing:
            raise _err(f"the GGUF lacks tensors: {', '.join(missing[:8])}"
                       + (f" (and {len(missing) - 8} more)" if len(missing) > 8 else ""))
        if extra:
            raise _err(f"the GGUF carries tensors museglimmer does not support: {', '.join(extra[:8])}"
                       + (f" (and {len(extra) - 8} more)" if len(extra) > 8 else ""))

        def need_shape(name, want):
            t = tensors[name]
            if not _shape_is(t, want):
                raise _err(f"{name} is {t.type_name} {list(t.shape)}; expected [{want[0]}, {want[1]}]"
                           if len(want) == 2 else f"{name} is {t.type_name} {list(t.shape)}; expected {list(want)}")
            if t.expected_bytes() is None:
                raise _err(f"{name} is {t.type_name} {list(t.shape)}, not whole blocks of its type")
            return t

        def need_float(name, want):
            t = need_shape(name, want)
            if t.type_name not in FLOAT_TYPES:
                raise _err(f"{name} is {t.type_name} (type {t.type_id}); expected F32, F16 or BF16")
            return t

        def need_matrix(name, want):
            t = need_shape(name, want)
            if t.type_name in FLOAT_TYPES:
                return t
            geom = BLOCK_GEOMETRY.get(t.type_name)
            if geom is None:
                raise _err(f"{name}: tensor type {t.type_name} (type {t.type_id}) is not a GGUF block type")
            be, _bb = geom
            if want[0] % be:
                raise _err(f"{name}: row width {want[0]} is not whole blocks of {t.type_name} ({be} values)")
            return t

        need_matrix("token_embd.weight", [h, vocab])
        need_matrix("output.weight", [h, vocab])
        need_float("output_norm.weight", [h])
        for l in range(n):
            b = f"blk.{l}."
            need_float(b + "attn_norm.weight", [h])
            need_float(b + "post_attention_norm.weight", [h])
            need_float(b + "ffn_norm.weight", [h])
            need_float(b + "post_ffw_norm.weight", [h])
            need_float(b + "attn_q_norm.weight", [hd])
            need_float(b + "attn_k_norm.weight", [hd])
            need_matrix(b + "attn_q.weight", [h, qd])
            need_matrix(b + "attn_gate.weight", [h, qd])
            need_matrix(b + "attn_k.weight", [h, kd])
            need_matrix(b + "attn_v.weight", [h, kd])
            need_matrix(b + "attn_output.weight", [qd, h])
            need_matrix(b + "ffn_gate.weight", [h, ff])
            need_matrix(b + "ffn_up.weight", [h, ff])
            need_matrix(b + "ffn_down.weight", [ff, h])

    # ------------------------------------------------------------------ metadata, license, name
    def meta_extra(self, kv, tensors, own):
        geometry = {k[len(P):]: v for k, v in kv.items() if k.startswith(P)}
        return {
            "arch": ARCH,
            "geometry": geometry,
            "gguf_source": {
                "architecture": self._source_arch,
                "normalized_architecture": ARCH,
                "file_type": kv.get("general.file_type"),
                "derived": {
                    "output_multiplier": "muse-glimmer.logit_scale",
                    "q_scale": "attn_q_norm.weight (constant broadcast of qk_scale_factor; attn_k_norm.weight checked all ones)",
                    "post_norm_epsilon": "1e-8 (llama.cpp muse-glimmer default; not stored in the GGUF)",
                    "vocab_size": "tokenizer.ggml.tokens count",
                    "image_token_id": "<|image|>",
                    "video_token_id": "<|video|>",
                },
                "loader_gap": "src/models/museglimmer's NVFP4_PLANES/STQ path does not read K/IQ quantized GGUF tensors "
                              "or attn_q/k_norm weights; an old-GPU museglimmer loader path is still required",
            },
        }

    def license(self, kv):
        declared = str(kv.get("general.license", "")).strip()
        lowered = declared.lower()
        n_layers = kv.get(P + "block_count")
        width = kv.get(P + "embedding_length")
        if lowered in ("apache-2.0", "apache 2.0", "apache2", "apache") or \
                (not declared and n_layers == 52 and width == 6656):
            lic = {"name": "Apache License 2.0", "text": APACHE_TEXT}
        elif declared:
            lic = {"name": declared}
            if kv.get("general.license.link"):
                lic["url"] = str(kv["general.license.link"])
        else:
            lic = {"name": "see the model card"}
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = kv["general.quantized_by"]
        return lic

    def default_name(self, first_gguf, kv, sections_from=False):
        return gguf_stem(first_gguf)

    def check_args(self, a):
        from convert_job import die
        for attr, msg in (
            ("drafter", "museglimmer GGUF conversion does not take --drafter: a DFlash GGUF (architecture dflash, "
                        "Q4_K/Q6_K/F32) is not converted; the engine's dflash.* loader reads Meta's NVFP4 assistant "
                        "release (NVFP4_PLANES/BF16) from --checkpoint DIR --drafter DIR. Convert the text GGUF alone, "
                        "or use --checkpoint"),
            ("dflash2", "museglimmer GGUF conversion does not take --dflash2: the DFlash drafter is the NVFP4 assistant "
                        "release attached with --checkpoint DIR --drafter DIR"),
            ("dfly", "museglimmer GGUF conversion does not take --dfly"),
            ("dspark", "museglimmer GGUF conversion does not take --dspark"),
            ("mmproj", "museglimmer GGUF conversion does not take --mmproj: the local model GGUF is text-only and the "
                       "vision tower is converted from Meta's NVFP4 release with --checkpoint"),
            ("sections_from", "museglimmer GGUF conversion does not take --sections-from: the NVFP4 release pack keeps "
                              "its vision and drafter tensors in gguf/meta.tensors, not in side sections; use "
                              "--checkpoint DIR [--drafter DIR]"),
            ("mtp_source", "museglimmer GGUF conversion does not take --mtp-source (no MTP block in the GGUF)"),
            ("mtp_dense", "museglimmer GGUF conversion does not take --mtp-dense"),
            ("draft_vocab", "museglimmer GGUF conversion does not take --draft-vocab"),
        ):
            if getattr(a, attr, None):
                die(msg)


register(MuseGlimmer(), "muse-glimmer", "muse_glimmer", "museglimmer")
