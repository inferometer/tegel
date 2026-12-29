"""Qwen3.5-family dense hybrid (GGUF architecture `qwen35`), Qwen3.8-27B, from llama.cpp's GGUF.

The engine's qwen35 loader reads a pack through its virtual GGUF view: every tensor must be in the `gguf` section and
listed in `meta.tensors` with the final type it reads (`gguf_kv` carries the model metadata and tokenizer). The forms it
reads (src/models/qwen35/meta.hpp::linear_type_error and loaded.cpp):

  Q8_0, NVFP4_PLANES or F8_E4M3  dense projections (attention q/k/v/o, GDN qkv/z/out, FFN gate/up/down, output head)
  BF16                           token embedding, GDN alpha and beta projections (ssm_alpha / ssm_beta)
  F32                            norms, GDN ssm_a, ssm_dt.bias, ssm_conv1d and ssm_norm (already folded in the GGUF)

A llama.cpp Qwen3.8-27B GGUF stores most projections as K-quants / IQ4_XS and the embedding as Q4_K/Q3_K, which the
qwen35 engine refuses instead of decoding (`linear_type_error`). This converter re-encodes them for the engine:
  - projections that are already Q8_0 are copied byte for byte;
  - other dense projections are dequantized and quantized once to Q8_0 (ggml reference rounding), the form old-GPU
    codecs read natively; `--compat-bf16` is required for this rounding (like the other GGUF arch rules use it for
    form conversions);
  - token_embd becomes BF16 (rounded once; `--compat-bf16` when the source is quantized), and GDN ssm_alpha / ssm_beta
    become BF16 (from Q8_0 with `--compat-bf16`; exact F16/BF16 widening needs no flag);
  - norms and the small GDN tensors stay F32 (F16/BF16 widen exactly; a quantized norm needs `--compat-bf16`).

`--preserve-dense-quants` keeps every dense projection whose source type is one the old-GPU dense backend decodes on
the fly (K-quants Q2_K..Q6_K, the IQ1 to IQ4 families, Q4_0/Q4_1/Q5_0/Q5_1/Q2_0, Q8_0) in its original
GGUF type and bytes (a copy) instead of expanding it to Q8_0; other projections still follow the Q8_0 rules above.
The old-GPU library refuses the non-Q8_0 types on an upstream Blackwell build; the conversion is recorded in
`meta.conversions.preserve_dense_quants` and `--verify` repeats it.

The GGUF's last `nextn_predict_layers` blocks are the MTP drafter. Their tensors are moved to the engine's `mtp.*` names
(blk.E.attn_q -> mtp.attn_q, blk.E.nextn.eh_proj -> mtp.fc, blk.E.nextn.enorm -> mtp.pre_fc_norm_embedding, ...),
`qwen35.block_count` is trimmed to the main layers, and `qwen35.attention.recurrent_layers` is written as the explicit
per-layer kind list. The separate `mtp-Qwen3.8-27B-Q4_0.gguf` can be given as `--mtp-source FILE` (its duplicated
token_embd/output/output_norm are ignored, and it replaces an embedded MTP block when both are present).
`--mmproj` adds llama.cpp's `qwen3vl_merger` projector as `vision/mmproj` plus `vision/text_vocab`.
`--drafter FILE` adds a DFlash 2 block drafter's GGUF as `dflash.*` tensors, every byte as stored, and its settings as
`qwen35.dflash.*` (tools/convert/dflash_gguf.py).
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from . import Arch, gguf_stem, register


def _error(msg):
    from model_sections import ConvertError
    return ConvertError(msg)


LICENSE_TEXT = (Path(__file__).resolve().parent.parent / "qwen-community-license-1.0.txt").read_text(encoding="utf-8")
APACHE_TEXT = (Path(__file__).resolve().parent.parent / "qwen4-apache-2.0.txt").read_text(encoding="utf-8")
QWEN35_27B_WIDTH = 5120

P = "qwen35."
FINAL_ID = {"F32": 0, "F16": 1, "Q4_0": 2, "Q4_1": 3, "Q5_0": 6, "Q5_1": 7, "Q8_0": 8,
            "Q2_K": 10, "Q3_K": 11, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14,
            "IQ2_XXS": 16, "IQ2_XS": 17, "IQ3_XXS": 18, "IQ1_S": 19, "IQ4_NL": 20, "IQ3_S": 21, "IQ2_S": 22, "IQ4_XS": 23,
            "IQ1_M": 29, "BF16": 30, "MXFP4": 39, "NVFP4": 40, "Q2_0": 42, "MXFP8": 46}
# source types whose values can be decoded with tools/ggufq.py (or read directly)
PLAIN_TYPES = {"F32", "F16", "BF16"}
QUANT_TYPES = {"Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K",
               "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS"}
READABLE = PLAIN_TYPES | QUANT_TYPES
BLOCK = {  # values per block, bytes per block (gguf_reader.BLOCK_GEOMETRY's numbers for the types above)
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2),
    "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24), "Q8_0": (32, 34),
    "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210),
    "IQ1_S": (256, 50), "IQ1_M": (256, 56), "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ2_S": (256, 82),
    "IQ3_XXS": (256, 98), "IQ3_S": (256, 110), "IQ4_NL": (32, 18), "IQ4_XS": (256, 136),
    "Q2_0": (64, 18),
}
# Quantized row-block types the old-GPU dense backend decodes on the fly (`--preserve-dense-quants` keeps their GGUF
# bytes and types instead of expanding them to Q8_0).
PRESERVE_DENSE_TYPES = {"Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K",
                        "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS", "Q2_0"}

GDN_LINEARS = ("attn_qkv.weight", "attn_gate.weight", "ssm_out.weight")
ATTN_LINEARS = ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight")
FFN_LINEARS = ("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")
LINEAR_SUFFIXES = GDN_LINEARS + ATTN_LINEARS + FFN_LINEARS
F32_SUFFIXES = ("attn_norm.weight", "post_attention_norm.weight", "ssm_a", "ssm_dt.bias", "ssm_conv1d.weight",
                "ssm_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight")
BF16_SUFFIXES = ("ssm_alpha.weight", "ssm_beta.weight")
# GGUF block-local name -> engine pack name
MTP_MAP = {
    "nextn.eh_proj.weight": "mtp.fc.weight",
    "nextn.enorm.weight": "mtp.pre_fc_norm_embedding.weight",
    "nextn.hnorm.weight": "mtp.pre_fc_norm_hidden.weight",
    "nextn.shared_head_norm.weight": "mtp.norm.weight",
    "attn_norm.weight": "mtp.attn_norm.weight",
    "post_attention_norm.weight": "mtp.post_attention_norm.weight",
    "attn_q.weight": "mtp.attn_q.weight",
    "attn_k.weight": "mtp.attn_k.weight",
    "attn_v.weight": "mtp.attn_v.weight",
    "attn_output.weight": "mtp.attn_output.weight",
    "attn_q_norm.weight": "mtp.attn_q_norm.weight",
    "attn_k_norm.weight": "mtp.attn_k_norm.weight",
    "ffn_gate.weight": "mtp.ffn_gate.weight",
    "ffn_up.weight": "mtp.ffn_up.weight",
    "ffn_down.weight": "mtp.ffn_down.weight",
}
MTP_F32 = frozenset({"mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight", "mtp.norm.weight",
                     "mtp.attn_norm.weight", "mtp.post_attention_norm.weight",
                     "mtp.attn_q_norm.weight", "mtp.attn_k_norm.weight"})
# the duplicate language-model globals in the standalone MTP GGUF are the main model's
MTP_IGNORED_GLOBALS = frozenset({"token_embd.weight", "output.weight", "output_norm.weight"})


def _form_table() -> dict:
    # keys are tensor names without `blk.N.` (Arch.form_of strips the block); MTP target names are explicit
    f = {"token_embd.weight": "BF16", "output.weight": "Q8_0", "output_norm.weight": "F32"}
    for s in LINEAR_SUFFIXES:
        f[s] = "Q8_0"
    for s in F32_SUFFIXES:
        f[s] = "F32"
    for s in BF16_SUFFIXES:
        f[s] = "BF16"
    for src, dst in MTP_MAP.items():
        f[src] = _target_type(dst)
        f[dst] = _target_type(dst)
    return f


def _target_type(name: str) -> str:
    if name == "token_embd.weight" or name.endswith(("ssm_alpha.weight", "ssm_beta.weight")):
        return "BF16"
    if name in MTP_F32 or name == "output_norm.weight":
        return "F32"
    suf = name.split(".", 2)[2] if name.startswith("blk.") and len(name.split(".", 2)) == 3 else name
    if suf in F32_SUFFIXES:
        return "F32"
    if suf in BF16_SUFFIXES:
        return "BF16"
    return "Q8_0"       # every projection, the output head and the MTP projections


FORM = _form_table()


class Qwen35(Arch):
    name = "qwen35"
    form_table = FORM
    # qwen35 packs carry every tensor in `gguf` / meta.tensors (the shared dense stack reads the virtual GGUF);
    # there is no dense pool, experts section or hc8 section.
    side_sections = False
    mmproj_only = True
    projector_type = "qwen3vl_merger"
    needs_hf_dir = False
    sampling_kv = {"general.sampling.temp": 1.0, "general.sampling.top_p": 0.95, "general.sampling.top_k": 20}

    def license(self, kv):
        declared = str(kv.get("general.license", "")).strip().lower()
        if declared in ("apache-2.0", "apache 2.0", "apache2", "apache") or \
                (not declared and int(kv.get(P + "embedding_length", 0) or 0) == QWEN35_27B_WIDTH):
            lic = {"name": "Apache License 2.0", "text": APACHE_TEXT}
        elif declared:
            lic = {"name": str(kv.get("general.license"))}
        else:
            lic = {"name": "Qwen Community License 1.0", "text": LICENSE_TEXT}
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = kv["general.quantized_by"]
        return lic

    def default_name(self, first_gguf, kv, sections_from=False):
        stem = gguf_stem(first_gguf)
        base = str(kv.get("general.name") or "Qwen3.8-27B")
        if stem.startswith(base):
            tail = stem[len(base):].strip("-_ ")
            return f"{base} {tail}" if tail else base
        return base if base else stem

    def mtp_layers(self, kv):
        n = int(kv.get(P + "block_count", 0) or 0)
        k = int(kv.get(P + "nextn_predict_layers", 0) or 0)
        return list(range(n - k, n)) if k else []

    def check(self, kv, own):
        validate_geometry(kv)

    def check_tensors(self, tensors):
        """Validate a source's tensor table (names/types/shapes) at the conversion form level."""
        for name, t in tensors.items():
            target = _target_name_for_source(name)
            if target is None:
                raise _error(f"{name}: not a qwen35 tensor")
            shape = [int(d) for d in t.shape]
            _validate_shape_for_target(name, target, shape)
            dst = _target_type(target)
            if t.type_name not in READABLE:
                raise _error(f"{name}: source type {t.type_name} cannot be converted to {dst}")

    def meta_extra(self, kv, tensors, own):
        return {"arch": self.name, "geometry": geometry_dict(kv)}


ARCH = Qwen35()


def _target_name_for_source(name: str):
    if name in ("token_embd.weight", "output.weight", "output_norm.weight") or name in MTP_MAP.values():
        return name
    m = re.fullmatch(r"blk\.(\d+)\.(.+)", name)
    if not m:
        return None
    s = m.group(2)
    if s in MTP_MAP:
        return MTP_MAP[s]
    if s in LINEAR_SUFFIXES or s in F32_SUFFIXES or s in BF16_SUFFIXES:
        return name
    return None


def geometry_dict(kv: dict) -> dict:
    return {k[len(P):]: v for k, v in kv.items() if k.startswith(P)}


def _need_2d(name, shape, rows, cols):
    if len(shape) != 2 or int(shape[0]) != cols or int(shape[1]) != rows:
        raise _error(f"{name}: shape {list(shape)} is not [{cols}, {rows}] (GGUF order: [in, out])")


def _need_1d(name, shape, n):
    if len(shape) != 1 or int(shape[0]) != n:
        raise _error(f"{name}: shape {list(shape)} is not [{n}]")


def _validate_shape_for_target(src_name, target, shape, geo=None):
    """Check a tensor's GGUF shape against the geometry; skipped when geo is None (checks only syntax of name)."""
    if geo is None:
        return
    H, FF = geo["H"], geo["FF"]
    AQ, KV, HD = geo["AQ"], geo["KV"], geo["HD"]
    C, VD, HV, S, CONV = geo["C"], geo["VD"], geo["HV"], geo["S"], geo["CONV"]
    if target == "token_embd.weight":
        _need_2d(src_name, shape, geo["vocab"], H)
    elif target == "output.weight":
        _need_2d(src_name, shape, geo["vocab"], H)
    elif target == "output_norm.weight":
        _need_1d(src_name, shape, H)
    elif target == "mtp.fc.weight":
        _need_2d(src_name, shape, H, 2 * H)
    elif target in ("mtp.attn_q.weight",):
        _need_2d(src_name, shape, 2 * AQ, H)
    elif target in ("mtp.attn_k.weight", "mtp.attn_v.weight"):
        _need_2d(src_name, shape, KV, H)
    elif target == "mtp.attn_output.weight":
        _need_2d(src_name, shape, H, AQ)
    elif target in ("mtp.ffn_gate.weight", "mtp.ffn_up.weight"):
        _need_2d(src_name, shape, FF, H)
    elif target == "mtp.ffn_down.weight":
        _need_2d(src_name, shape, H, FF)
    elif target in ("mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight", "mtp.norm.weight",
                    "mtp.attn_norm.weight", "mtp.post_attention_norm.weight"):
        _need_1d(src_name, shape, H)
    elif target in ("mtp.attn_q_norm.weight", "mtp.attn_k_norm.weight"):
        _need_1d(src_name, shape, HD)
    else:
        suf = target.split(".", 2)[2]
        if suf == "attn_norm.weight" or suf == "post_attention_norm.weight":
            _need_1d(src_name, shape, H)
        elif suf == "attn_q_norm.weight" or suf == "attn_k_norm.weight":
            _need_1d(src_name, shape, HD)
        elif suf == "attn_qkv.weight":
            _need_2d(src_name, shape, C, H)
        elif suf == "attn_gate.weight":
            _need_2d(src_name, shape, VD, H)
        elif suf == "ssm_out.weight":
            _need_2d(src_name, shape, H, VD)
        elif suf == "ssm_alpha.weight" or suf == "ssm_beta.weight":
            _need_2d(src_name, shape, HV, H)
        elif suf == "ssm_a" or suf == "ssm_dt.bias":
            _need_1d(src_name, shape, HV)
        elif suf == "ssm_conv1d.weight":
            if len(shape) != 2 or int(shape[0]) != CONV or int(shape[1]) != C:
                raise _error(f"{src_name}: shape {list(shape)} is not [{CONV}, {C}]")
        elif suf == "ssm_norm.weight":
            _need_1d(src_name, shape, S)
        elif suf == "attn_q.weight":
            _need_2d(src_name, shape, 2 * AQ, H)
        elif suf == "attn_k.weight" or suf == "attn_v.weight":
            _need_2d(src_name, shape, KV, H)
        elif suf == "attn_output.weight":
            _need_2d(src_name, shape, H, AQ)
        elif suf in ("ffn_gate.weight", "ffn_up.weight"):
            _need_2d(src_name, shape, FF, H)
        elif suf == "ffn_down.weight":
            _need_2d(src_name, shape, H, FF)
        else:
            raise _error(f"{src_name}: no shape rule for {target}")


def _u(kv, key):
    v = kv.get(P + key)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v or int(v) <= 0:
        raise _error(f"the qwen35 GGUF lacks a positive qwen35.{key}")
    return int(v)


def validate_geometry(kv: dict) -> dict:
    if kv.get("general.architecture") != "qwen35":
        raise _error(f"architecture is {kv.get('general.architecture')!r}, not qwen35")
    n_blocks = _u(kv, "block_count")
    H = _u(kv, "embedding_length")
    FF = _u(kv, "feed_forward_length")
    _u(kv, "context_length")
    n_head = _u(kv, "attention.head_count")
    n_kv = _u(kv, "attention.head_count_kv")
    HD = _u(kv, "attention.key_length")
    rot = _u(kv, "rope.dimension_count")
    freq = kv.get(P + "rope.freq_base")
    if not isinstance(freq, (int, float)) or isinstance(freq, bool) or not math.isfinite(float(freq)) or float(freq) <= 0:
        raise _error(f"the qwen35 GGUF lacks a positive qwen35.rope.freq_base")
    secs = kv.get(P + "rope.dimension_sections")
    if not isinstance(secs, (list, tuple)) or len(secs) < 3 or any(not isinstance(x, int) or isinstance(x, bool) or x < 0 for x in secs):
        raise _error("the qwen35 GGUF lacks qwen35.rope.dimension_sections [t, h, w, ...]")
    if sum(int(x) for x in secs[:3]) != rot // 2:
        raise _error(f"qwen35.rope.dimension_sections {list(secs)[:3]} do not cover half the rotary width {rot}")
    eps = kv.get(P + "attention.layer_norm_rms_epsilon")
    if eps is not None and (not isinstance(eps, (int, float)) or isinstance(eps, bool) or not float(eps) > 0):
        raise _error("qwen35.attention.layer_norm_rms_epsilon must be positive")
    S = _u(kv, "ssm.state_size")
    KH = _u(kv, "ssm.group_count")
    VH = _u(kv, "ssm.time_step_rank")
    CONV = _u(kv, "ssm.conv_kernel")
    interval = _u(kv, "full_attention_interval")
    inner = kv.get(P + "ssm.inner_size")
    if inner is not None and int(inner) != VH * S:
        raise _error(f"qwen35.ssm.inner_size is {inner}, expected time_step_rank * state_size = {VH * S}")
    tokens = kv.get("tokenizer.ggml.tokens")
    if not isinstance(tokens, (list, tuple)) or not tokens:
        raise _error("the qwen35 GGUF lacks tokenizer.ggml.tokens")
    vocab = len(tokens)
    AQ = n_head * HD
    KV = n_kv * HD
    C = 2 * KH * S + VH * S
    VD = VH * S
    k = int(kv.get(P + "nextn_predict_layers", 0) or 0)
    return {
        "block_count": n_blocks, "H": H, "FF": FF, "n_head": n_head, "n_kv": n_kv, "HD": HD,
        "rot": rot, "AQ": AQ, "KV": KV, "S": S, "KH": KH, "HV": VH, "CONV": CONV, "C": C, "VD": VD,
        "vocab": vocab, "interval": interval, "nextn": k,
    }


def _collect_kv(model):
    kv = {}
    for g in model.files:
        for k, v in g.metadata.items():
            kv.setdefault(k, v)
    import convert
    return {k: convert.json_safe(v) for k, v in kv.items()}


def _final_size(dst_type, elements, name):
    if dst_type == "F32":
        return elements * 4
    if dst_type == "BF16":
        return elements * 2
    if dst_type == "Q8_0":
        if elements % 32:
            raise _error(f"{name}: {elements} values are not whole Q8_0 blocks")
        return elements // 32 * 34
    if dst_type in BLOCK:
        be, bb = BLOCK[dst_type]
        if elements % be:
            raise _error(f"{name}: {elements} values are not whole {dst_type} blocks")
        return elements // be * bb
    raise _error(f"{name}: unsupported target type {dst_type}")


def _method_desc(method, src, dst):
    return {
        "copy": "copied as stored",
        "widen_f32": f"{src}->F32 widening (exact)",
        "dequant_f32": f"{src} dequantized -> F32 (--compat-bf16)",
        "f32_bf16": "F32->BF16 (exact when the values are BF16, else round-to-nearest-even with --compat-bf16)",
        "dequant_bf16": f"{src} dequantized -> BF16 round-to-nearest-even (--compat-bf16)",
        "quant_q8_0": f"{src} dequantized -> Q8_0 ggml reference rounding (--compat-bf16)",
        "dequant_q8_0": f"{src} dequantized -> Q8_0 ggml reference rounding (--compat-bf16)",
    }.get(method, method)


@dataclass
class FinalTensor:
    name: str
    source_name: str
    shape: list
    src_type: str
    src_shard: pathlib.Path
    abs_off: int
    src_bytes: int
    dst_type: str
    method: str
    size: int
    record: dict | None

    @property
    def elements(self):
        return math.prod(int(d) for d in self.shape)


class PackPlan:
    pass


def _plan_one(model, src_name, target_name, dst_type, geo, compat, problems, used, preserve=False):
    g, t, p = model.where[src_name]
    used.add(src_name)
    shape = [int(d) for d in t.shape]
    _validate_shape_for_target(src_name, target_name, shape, geo)
    src_type = t.type_name
    if src_type not in READABLE:
        raise _error(f"{src_name}: source type {src_type} is not one this converter can decode "
                           f"(readable: {', '.join(sorted(READABLE))})")
    preserve_applied = False
    if dst_type == "Q8_0" and preserve and src_type in PRESERVE_DENSE_TYPES:
        dst_type = src_type          # keep the GGUF dense type and bytes as a copy (old-GPU backend decodes it)
        preserve_applied = True
    if src_type == dst_type:
        method = "copy"
    elif dst_type == "F32":
        if src_type in ("F16", "BF16"):
            method = "widen_f32"
        elif src_type in QUANT_TYPES:
            method = "dequant_f32"
            if not compat:
                problems.append(f"{src_name} is {src_type}, the engine reads F32; use --compat-bf16")
                return None
        else:
            raise _error(f"{src_name}: cannot convert {src_type} to F32")
    elif dst_type == "BF16":
        if src_type == "F32":
            method = "f32_bf16"
        elif src_type == "F16" or src_type in QUANT_TYPES:
            method = "dequant_bf16"
            if not compat:
                problems.append(f"{src_name} is {src_type}, the engine reads BF16; use --compat-bf16")
                return None
        else:
            raise _error(f"{src_name}: cannot convert {src_type} to BF16")
    elif dst_type == "Q8_0":
        if src_type in ("F32", "F16", "BF16"):
            method = "quant_q8_0"
        else:
            method = "dequant_q8_0"
        if not compat:
            problems.append(f"{src_name} is {src_type}, the engine reads Q8_0 (the pack would re-encode it); "
                            f"use --compat-bf16")
            return None
    else:
        raise _error(f"{src_name}: unsupported target type {dst_type}")
    elements = t.elements
    size = _final_size(dst_type, elements, src_name)
    exp = t.expected_bytes()
    if exp is None:
        raise _error(f"{src_name}: {src_type} has no whole-block layout for shape {shape}")
    if method == "copy" and size != exp:
        raise _error(f"{src_name}: {src_type} copy size {exp} differs from the {dst_type} block size {size}")
    rec = None
    if src_name != target_name or src_type != dst_type or preserve_applied:
        rec = {"name": target_name, "shard": p.name, "src_type": src_type, "dst_type": dst_type,
               "method": _method_desc(method, src_type, dst_type), "exact": method in ("copy", "widen_f32")}
        if src_name != target_name:
            rec["source_name"] = src_name
    return FinalTensor(target_name, src_name, shape, src_type, p, g.data_start + t.offset, exp,
                       dst_type, method, size, rec)


def _mtp_specs(geo):
    H, FF, AQ, KV, HD = geo["H"], geo["FF"], geo["AQ"], geo["KV"], geo["HD"]
    return {
        "nextn.eh_proj.weight": ("mtp.fc.weight", "Q8_0"),
        "nextn.enorm.weight": ("mtp.pre_fc_norm_embedding.weight", "F32"),
        "nextn.hnorm.weight": ("mtp.pre_fc_norm_hidden.weight", "F32"),
        "nextn.shared_head_norm.weight": ("mtp.norm.weight", "F32"),
        "attn_norm.weight": ("mtp.attn_norm.weight", "F32"),
        "post_attention_norm.weight": ("mtp.post_attention_norm.weight", "F32"),
        "attn_q.weight": ("mtp.attn_q.weight", "Q8_0"),
        "attn_k.weight": ("mtp.attn_k.weight", "Q8_0"),
        "attn_v.weight": ("mtp.attn_v.weight", "Q8_0"),
        "attn_output.weight": ("mtp.attn_output.weight", "Q8_0"),
        "attn_q_norm.weight": ("mtp.attn_q_norm.weight", "F32"),
        "attn_k_norm.weight": ("mtp.attn_k_norm.weight", "F32"),
        "ffn_gate.weight": ("mtp.ffn_gate.weight", "Q8_0"),
        "ffn_up.weight": ("mtp.ffn_up.weight", "Q8_0"),
        "ffn_down.weight": ("mtp.ffn_down.weight", "Q8_0"),
    }


def _find_markers(model):
    out = set()
    for name in model.where:
        m = re.match(r"blk\.(\d+)\.nextn\.", name)
        if m:
            out.add(int(m.group(1)))
    return sorted(out)


def _check_mtp_block(model, block, geo, label):
    specs = _mtp_specs(geo)
    pfx = f"blk.{block}."
    present = {n[len(pfx):] for n in model.where if n.startswith(pfx)}
    missing = sorted(s for s in specs if s not in present)
    extra = sorted(s for s in present if s not in specs)
    if missing:
        raise _error(f"{label}: the next-n block blk.{block} lacks {', '.join(pfx + s for s in missing)}")
    if extra:
        raise _error(f"{label}: the next-n block blk.{block} has tensors that are not part of the MTP layer: "
                           f"{', '.join(pfx + s for s in extra)}")


def make_plan(main_paths, mtp_path=None, compat=False, no_mtp=False, preserve=False, drafter=None):
    import model_sections as S
    main = S.SourceModel(main_paths)
    kv = _collect_kv(main)
    geo = validate_geometry(kv)
    n_blocks, k = geo["block_count"], geo["nextn"]
    markers = _find_markers(main)
    if k > 1:
        raise _error(f"qwen35.nextn_predict_layers is {k}; this converter supports one MTP layer (mtp.*)")
    if markers and k == 0:
        raise _error(f"blk.{markers} carry next-n tensors but qwen35.nextn_predict_layers is 0")
    if k > 0 and markers:
        if markers != list(range(n_blocks - k, n_blocks)):
            raise _error(f"next-n tensors are in blk.{markers}, expected the last {k} block(s) of {n_blocks}")
        embedded_block = n_blocks - 1
        main_n = n_blocks - k
    elif k > 0:
        # metadata says an MTP layer exists but no block carries it (e.g. a base GGUF with MTP only in --mtp-source)
        embedded_block = None
        main_n = n_blocks
    else:
        embedded_block = None
        main_n = n_blocks

    # layer kinds
    rec_key = P + "attention.recurrent_layers"
    if rec_key in kv:
        arr = kv[rec_key]
        if not isinstance(arr, (list, tuple)):
            raise _error("qwen35.attention.recurrent_layers is not a list")
        if len(arr) == n_blocks and n_blocks != main_n:
            arr = list(arr[:main_n])
        elif len(arr) != main_n:
            raise _error(f"qwen35.attention.recurrent_layers has {len(arr)} entries, the model has {main_n} main layers")
        for x in arr:
            if not isinstance(x, (bool, int)) or int(x) not in (0, 1):
                raise _error("qwen35.attention.recurrent_layers holds a value that is not 0/1")
        recurrent = [bool(x) for x in arr]
    else:
        interval = geo["interval"]
        recurrent = [(l + 1) % interval != 0 for l in range(main_n)]

    external = mtp_path is not None
    if embedded_block is not None:
        _check_mtp_block(main, embedded_block, geo, f"{main.paths[0].name}")

    plans = []
    records = []
    problems = []
    used_main = set()
    target_names = set()

    def add(model, src_name, target_name, dst_type, used, problems_list):
        if target_name in target_names:
            raise _error(f"two tensors map to {target_name}")
        if src_name not in model.where:
            raise _error(f"{model.paths[0].name}: missing {src_name} (the qwen35 {target_name})")
        ft = _plan_one(model, src_name, target_name, dst_type, geo, compat, problems_list, used, preserve)
        if ft is None:
            return
        target_names.add(target_name)
        plans.append(ft)
        if ft.record is not None:
            records.append(ft.record)

    def add_main(src_name, target_name, dst_type):
        add(main, src_name, target_name, dst_type, used_main, problems)

    # globals
    add_main("token_embd.weight", "token_embd.weight", "BF16")
    add_main("output_norm.weight", "output_norm.weight", "F32")
    # a small model's head is its token embedding
    add_main("output.weight" if "output.weight" in main.where else "token_embd.weight", "output.weight", "Q8_0")

    H, FF = geo["H"], geo["FF"]
    for l in range(main_n):
        pfx = f"blk.{l}."
        gdn = recurrent[l]
        have_qkv = pfx + "attn_qkv.weight" in main.where
        have_attn = pfx + "attn_q.weight" in main.where
        if gdn and not have_qkv:
            raise _error(f"layer {l} is recurrent (GDN) by the metadata but has no {pfx}attn_qkv.weight"
                               + (" (it has attn_q.weight)" if have_attn else ""))
        if not gdn and not have_attn:
            raise _error(f"layer {l} is attention by the metadata but has no {pfx}attn_q.weight"
                               + (" (it has attn_qkv.weight)" if have_qkv else ""))
        add_main(pfx + "attn_norm.weight", pfx + "attn_norm.weight", "F32")
        add_main(pfx + "post_attention_norm.weight", pfx + "post_attention_norm.weight", "F32")
        if gdn:
            for s in GDN_LINEARS:
                add_main(pfx + s, pfx + s, "Q8_0")
            for s in ("ssm_alpha.weight", "ssm_beta.weight"):
                add_main(pfx + s, pfx + s, "BF16")
            for s in ("ssm_a", "ssm_dt.bias", "ssm_conv1d.weight", "ssm_norm.weight"):
                add_main(pfx + s, pfx + s, "F32")
        else:
            for s in ATTN_LINEARS:
                add_main(pfx + s, pfx + s, "Q8_0")
            for s in ("attn_q_norm.weight", "attn_k_norm.weight"):
                add_main(pfx + s, pfx + s, "F32")
        for s in FFN_LINEARS:
            add_main(pfx + s, pfx + s, "Q8_0")

    # main-model unexpected / missing tensors
    if embedded_block is not None:
        block_names = {n for n in main.where if n.startswith(f"blk.{embedded_block}.")}
        extra = sorted(n for n in main.where if n not in used_main and n not in block_names)
    else:
        block_names = set()
        extra = sorted(n for n in main.where if n not in used_main)
    if extra:
        raise _error(f"{main.paths[0].name}: unexpected tensors in the qwen35 GGUF: {', '.join(extra[:8])}"
                           + (f" (and {len(extra) - 8} more)" if len(extra) > 8 else ""))

    mtp_mapping = {}
    mtp_source_kind = None
    ignored_main_mtp = []
    if external:
        mtp_file = pathlib.Path(mtp_path)
        if not mtp_file.is_file():
            raise _error(f"missing input: {mtp_path}")
        mtp_model = S.SourceModel([mtp_file])
        mkv = _collect_kv(mtp_model)
        if mkv.get("general.architecture") != "qwen35":
            raise _error(f"{mtp_file.name} is architecture {mkv.get('general.architecture')!r}, not qwen35")
        mgeo = validate_geometry(mkv)
        for key in ("embedding_length", "feed_forward_length", "attention.head_count", "attention.head_count_kv",
                    "attention.key_length", "rope.dimension_count", "rope.dimension_sections", "rope.freq_base",
                    "attention.layer_norm_rms_epsilon", "ssm.state_size", "ssm.group_count", "ssm.time_step_rank",
                    "ssm.conv_kernel", "ssm.inner_size", "full_attention_interval"):
            if kv.get(P + key) != mkv.get(P + key):
                raise _error(f"{mtp_file.name}: qwen35.{key} differs from the main GGUF")
        if len(mkv.get("tokenizer.ggml.tokens") or []) != geo["vocab"]:
            raise _error(f"{mtp_file.name}: vocabulary size differs from the main GGUF")
        m_markers = _find_markers(mtp_model)
        if len(m_markers) != 1 or m_markers[0] != mgeo["block_count"] - 1:
            raise _error(f"{mtp_file.name}: expected one next-n block as the last block, found blk.{m_markers}")
        mblock = m_markers[0]
        _check_mtp_block(mtp_model, mblock, geo, mtp_file.name)
        specs = _mtp_specs(geo)
        used_mtp = set()
        for src_suffix, (target, dst_type) in specs.items():
            src_name = f"blk.{mblock}.{src_suffix}"
            add(mtp_model, src_name, target, dst_type, used_mtp, problems)
            mtp_mapping[src_name] = target
        extra_mtp = sorted(n for n in mtp_model.where if n not in used_mtp and n not in MTP_IGNORED_GLOBALS)
        if extra_mtp:
            raise _error(f"{mtp_file.name}: unexpected tensors in the MTP GGUF: {', '.join(extra_mtp[:8])}")
        if embedded_block is not None:
            ignored_main_mtp = sorted(block_names)
        mtp_source_kind = "gguf --mtp-source"
    elif embedded_block is not None and not no_mtp:
        specs = _mtp_specs(geo)
        for src_suffix, (target, dst_type) in specs.items():
            src_name = f"blk.{embedded_block}.{src_suffix}"
            add(main, src_name, target, dst_type, used_main, problems)
            mtp_mapping[src_name] = target
        mtp_source_kind = "gguf next-n block"
    else:
        if no_mtp:
            block_names = {n for n in main.where if embedded_block is not None and n.startswith(f"blk.{embedded_block}.")}
            used_main |= block_names

    if problems:
        more = f"\n... and {len(problems) - 8} more" if len(problems) > 8 else ""
        raise _error("qwen35: the engine reads only the converted forms; --compat-bf16 is needed:\n"
                     + "\n".join(problems[:8]) + more)

    # the block drafter's tensors, as its GGUF stores them
    drafter_path, drafter_kv = None, {}
    if drafter is not None:
        import dflash_gguf
        drafter_path = pathlib.Path(drafter)
        g, settings, held = dflash_gguf.read_drafter(drafter_path, H, kv["tokenizer.ggml.tokens"])
        if max(settings["target_layers"]) >= main_n:
            raise _error(f"--drafter {drafter_path.name}: a target layer past the model's {main_n} layers")
        for target, t in held.items():
            size = t.expected_bytes()
            rec = {"name": target, "shard": drafter_path.name, "src_type": t.type_name, "dst_type": t.type_name,
                   "method": _method_desc("copy", t.type_name, t.type_name), "exact": True, "source_name": t.name}
            plans.append(FinalTensor(target, t.name, [int(d) for d in t.shape], t.type_name, drafter_path,
                                     g.data_start + t.offset, size, t.type_name, "copy", size, rec))
            records.append(rec)
        drafter_kv = {P + "dflash." + key: v for key, v in settings.items()}

    # order the tensors for sequential source reads
    order_paths = list(main.paths)
    if external:
        order_paths.append(pathlib.Path(mtp_path))
    if drafter_path is not None:
        order_paths.append(drafter_path)
    order = {}
    for i, p in enumerate(order_paths):
        order.setdefault(p, i)
    plans.sort(key=lambda x: (order.get(x.src_shard, 1 << 20), x.abs_off))

    # pack metadata
    pkv = dict(kv)
    pkv[P + "block_count"] = main_n
    pkv[P + "nextn_predict_layers"] = 1 if (mtp_mapping or external) else 0
    pkv[P + "attention.recurrent_layers"] = recurrent
    pkv.update(drafter_kv)
    for k, v in ARCH.sampling_kv.items():
        pkv.setdefault(k, v)

    plan = PackPlan()
    plan.main = main
    plan.kv = pkv
    plan.geo = geo
    plan.main_n = main_n
    plan.tensors = plans
    plan.records = records
    plan.compat = bool(compat)
    plan.preserve = bool(preserve)
    plan.mtp_mapping = mtp_mapping
    plan.mtp_external = external
    plan.mtp_source_kind = mtp_source_kind
    plan.embedded_block = embedded_block
    plan.ignored_main_mtp = ignored_main_mtp
    plan.mtp_path = pathlib.Path(mtp_path) if external else None
    plan.drafter_path = drafter_path
    plan.main_paths = list(main.paths)
    plan.recurrent = recurrent
    return plan


def _converted_chunks(ft: FinalTensor, compat: bool):
    """Yield the bytes of a converted tensor in source-row chunks."""
    import numpy as np
    import ggufq
    import model_sections as S
    from gguf_reader import BLOCK_GEOMETRY
    name = ft.source_name
    src = ft.src_type
    dst = ft.dst_type
    method = ft.method
    be, bb = BLOCK.get(src) or BLOCK_GEOMETRY[src]
    shape = [int(d) for d in ft.shape]
    ne0 = shape[0]
    rows = ft.elements // ne0 if ne0 else 0
    if rows * ne0 != ft.elements:
        raise S.ConvertError(f"{name}: invalid shape {shape}")
    per_row_ok = ne0 % be == 0
    if not per_row_ok:
        if ft.elements % be:
            raise S.ConvertError(f"{name}: {ft.elements} values are not whole {src} blocks")
        chunk_spec = [(0, ft.elements, ft.src_bytes)]
        row_split = False
    else:
        target_vals = 8 << 20
        step = max(1, target_vals // ne0)
        chunk_spec = [(r, min(step, rows - r) * ne0, min(step, rows - r) * (ne0 // be) * bb)
                      for r in range(0, rows, step)]
        row_split = True
    qtype = None
    if src in ("F32", "F16", "BF16"):
        pass
    else:
        qtype = ggufq.GGMLQuantizationType[src]
    with open(ft.src_shard, "rb") as f:
        rec = ft.record
        exact_all = True
        for r0, elems, nbytes in chunk_spec:
            f.seek(ft.abs_off + (r0 * ne0 // be * bb if row_split else 0))
            raw = np.frombuffer(f.read(nbytes), dtype=np.uint8)
            if raw.size != nbytes:
                raise S.ConvertError(f"{name}: short read from {ft.src_shard}")
            if src == "F32":
                vals = raw.view("<f4").astype(np.float32, copy=False)
            elif src == "F16":
                vals = raw.view("<f2").astype(np.float32)
            elif src == "BF16":
                vals = S._bf16_to_f32(raw.view("<u2"))
            else:
                vals = ggufq.dequantize(raw, qtype).astype(np.float32, copy=False)
            if dst == "F32":
                if src == "F32" and method == "widen_f32":
                    raise S.ConvertError(f"{name}: internal conversion mismatch")
                out = np.ascontiguousarray(vals, dtype="<f4").tobytes()
            elif dst == "BF16":
                if method == "f32_bf16":
                    u = vals.view(np.uint32)
                    exact = not bool(np.count_nonzero(u & 0xFFFF))
                    if not exact and not compat:
                        raise S.ConvertError(f"{name} is F32 with values that are not BF16; "
                                             "use --compat-bf16 (rounds to nearest-even)")
                    if exact:
                        out = (u >> 16).astype("<u2").tobytes()
                    else:
                        out = ggufq.quantize(vals.astype(np.float32), ggufq.GGMLQuantizationType.BF16).tobytes()
                    exact_all = exact_all and exact
                elif method == "dequant_bf16":
                    if not compat:
                        raise S.ConvertError(f"{name}: converting {src} to BF16 needs --compat-bf16")
                    if not np.isfinite(vals).all():
                        raise S.ConvertError(f"{name}: a non-finite value")
                    out = ggufq.quantize(vals.astype(np.float32), ggufq.GGMLQuantizationType.BF16).tobytes()
                    exact_all = False
                else:
                    raise S.ConvertError(f"{name}: unhandled BF16 conversion {method}")
            elif dst == "Q8_0":
                if not compat:
                    raise S.ConvertError(f"{name}: converting {src} to Q8_0 needs --compat-bf16")
                if not np.isfinite(vals).all():
                    raise S.ConvertError(f"{name}: a non-finite value")
                out = S.q8_0(vals.astype(np.float32))
                exact_all = False
            else:
                raise S.ConvertError(f"{name}: unhandled target type {dst}")
            yield out
        if rec is not None and method == "f32_bf16":
            rec["exact"] = bool(exact_all)


def _check_args(a):
    for opt, why in (("sections_from", "--sections-from"), ("dspark", "--dspark"), ("dfly", "--dfly"),
                     ("hf_dir", "--hf-dir"), ("dmtp", "--dmtp"), ("mtp_dense", "--mtp-dense"),
                     ("draft_vocab", "--draft-vocab")):
        if getattr(a, opt, None):
            raise SystemExit(f"convert: qwen35 GGUF conversion does not take {why}")
    mtp = getattr(a, "mtp_source", None)
    if mtp:
        p = Path(mtp)
        if not p.is_file():
            raise SystemExit(f"convert: qwen35 --mtp-source takes the MTP GGUF file (missing: {mtp})")


def build(a, paths, out, dry):
    import convert
    from convert_job import SMALL_SECTIONS_BYTES, DryWriter, Job, check_room, die, fingerprint, source_record
    from model_file import Stream, TENSOR_ALIGN
    import model_sections as S

    _check_args(a)
    if out.exists() and not getattr(a, "force", False):
        die(f"{out} exists (use --force to overwrite)")
    compat = bool(getattr(a, "compat_bf16", False))
    preserve = bool(getattr(a, "preserve_dense_quants", False))
    mtp_path = getattr(a, "mtp_source", None)
    try:
        print("reading the source GGUFs ...", flush=True)
        plan = make_plan(paths, mtp_path, compat, preserve=preserve, drafter=getattr(a, "drafter", None))
    except S.ConvertError as e:
        die(str(e))
    arch = ARCH
    name = getattr(a, "name", None) or arch.default_name(paths[0], plan.kv)
    kv = plan.kv

    mmproj = getattr(a, "mmproj", None)
    no_vision = bool(getattr(a, "no_vision", False))
    vision_sections = []
    if mmproj and not no_vision:
        mp = Path(mmproj)
        if not mp.is_file():
            die(f"missing input: {mp}")
        with open(mp, "rb") as f:
            head = f.read(1 << 20)
        if head[:4] != b"GGUF" or arch.projector_type.encode() not in head:
            die(f"{mp} is not a {arch.projector_type} projector GGUF")
        try:
            import pack_vision
            vision_sections = pack_vision.vision_sections(str(mp), [str(p) for p in plan.main_paths], fix_types=True)
        except (ValueError, OSError) as e:
            die(str(e))
    elif no_vision:
        mmproj = None

    if not dry:
        vision = sum(len(data) if data is not None else size for _, data, _, _, size in vision_sections)
        check_room(out, sum(ft.size for ft in plan.tensors) + vision + SMALL_SECTIONS_BYTES)
    partial, w = (None, DryWriter()) if dry else S.stage_pack(out)
    job = Job(w)
    err = None
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            print("planning sections:" if dry else "writing sections:", flush=True)
            for p in convert.export_tokenizer(plan.main_paths[0], Path(tmp)):
                job.file(f"tokenizer/{p.name}", p)
            parts = []
            for ft in plan.tensors:
                if ft.method == "copy":
                    parts.append((ft.src_shard, ft.abs_off, ft.src_bytes))
                elif dry:
                    parts.append(Stream(ft.size, iter(())))
                else:
                    parts.append(Stream(ft.size, _converted_chunks(ft, compat)))
            t0 = time.time()
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t0)
            tensors = {}
            for ft, off in zip(plan.tensors, offs):
                tensors[ft.name] = {"type": ft.dst_type, "type_id": FINAL_ID[ft.dst_type],
                                    "shape": list(ft.shape), "bytes": ft.size, "offset": off}
            for sec_name, data, src, off, size in vision_sections:
                if data is not None:
                    job.bytes(sec_name, data)
                else:
                    job.file(sec_name, src, off, size)
            vision = None
            if vision_sections:
                mm_bytes = next((len(d) if d is not None else size
                                 for sec_name, d, src, off, size in vision_sections if sec_name == "vision/mmproj"), 0)
                extra = [sec_name for sec_name, _, _, _, _ in vision_sections if sec_name != "vision/mmproj"]
                vision = {"mmproj": "vision/mmproj", "mmproj_bytes": mm_bytes, "extra": extra}
            mtp = None
            if plan.mtp_mapping:
                mtp = {"layers": 1, "source": plan.mtp_source_kind, "external": bool(plan.mtp_external),
                       "mapping": dict(plan.mtp_mapping)}
                if plan.mtp_external:
                    mtp["file"] = plan.mtp_path.name
                if plan.ignored_main_mtp:
                    mtp["embedded_replaced"] = plan.embedded_block
            sources = [source_record(p) for p in plan.main_paths]
            if plan.mtp_external:
                sources.append(source_record(plan.mtp_path))
            if plan.drafter_path is not None:
                sources.append(source_record(plan.drafter_path))
            if vision_sections and mmproj:
                sources.append(source_record(Path(mmproj)))
            meta = {
                "format": "basalt", "version": 2, "name": name,
                "arch": arch.name,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": sources,
                "gguf_kv": kv,
                "tensors": tensors,
                "conversions": {"compat_bf16": compat, "preserve_dense_quants": preserve,
                                "tensors": plan.records},
                "geometry": geometry_dict(kv),
                "license": arch.license(kv),
                "mtp": mtp,
                "vision": vision,
            }
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        err = str(e)
    finally:
        if not ok and not dry:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    if err is not None:
        die(err)
    if dry:
        w.report(out)
        return
    S.publish_pack(partial, out, getattr(a, "force", False))
    total = out.stat().st_size
    print(f"done: {len(job.rows)} sections, {total / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


# ------------------------------------------------------------------ verification
def _verify_inputs(first_gguf):
    import model_sections as S
    if isinstance(first_gguf, (str, Path)):
        given = [Path(first_gguf)]
    else:
        given = [Path(p) for p in first_gguf]
    if len(given) == 1:
        return S.expand_shards(given[0]), None
    if re.search(r"-\d{5}-of-\d{5}\.gguf$", given[0].name, re.I):
        return given, None
    return S.expand_shards(given[0]), given[1]


def _bytes_equal(a: bytes, b) -> bool:
    import numpy as np
    if len(a) != len(b):
        return False
    return bool(np.array_equal(np.frombuffer(a, dtype=np.uint8), np.asarray(b, dtype=np.uint8)))


def verify(pack: str, first_gguf, workers: int = 16, drafter=None) -> bool:
    """Every section's SHA-256, then every tensor's bytes against a repeat of the deterministic conversion.
    `drafter`: the drafter's GGUF the pack was made with (--drafter)."""
    import time
    import numpy as np
    import model_sections as S
    from model_file import ModelFile, SECTION_ALIGN, TENSOR_ALIGN
    t0 = time.time()
    problems = []

    def bad(msg):
        problems.append(msg)
        print(f"  FAIL {msg}", flush=True)

    m = ModelFile(pack)
    meta = json.loads(m.read("meta"))
    if meta.get("arch") != "qwen35":
        bad(f"meta.arch is {meta.get('arch')!r}, not 'qwen35'")
    for sec_name in m.names():
        off, size = m.section(sec_name)
        good = m.verify(sec_name)
        print(f"  {sec_name:<24} {off:>16} {size:>16}  {'sha256 ok' if good else 'sha256 MISMATCH'}")
        if not good or off % SECTION_ALIGN:
            bad(f"section {sec_name}: " + ("checksum differs" if not good else "not 2 MiB aligned"))
    allowed = {"gguf", "meta", "vision/mmproj", "vision/text_vocab"}
    for sec_name in m.names():
        if sec_name not in allowed and not sec_name.startswith("tokenizer/"):
            bad(f"unexpected section {sec_name} in a qwen35 pack")
    if "gguf" not in m.sections:
        bad("no gguf section")
        print(f"verify: {len(problems)} problems in {time.time() - t0:.0f} s")
        return False
    paths, mtp_path = _verify_inputs(first_gguf)
    conv = meta.get("conversions") or {}
    compat = bool(conv.get("compat_bf16", False))
    preserve = bool(conv.get("preserve_dense_quants", False))
    mtp_meta = meta.get("mtp")
    external = bool(mtp_meta and mtp_meta.get("external"))
    missing_mtp = external and mtp_path is None
    held = any(n.startswith("dflash.") for n in meta.get("tensors") or {})
    if held != bool(drafter):
        bad("the pack carries a drafter: give --drafter FILE" if held else "the pack carries no drafter")
        print(f"verify: {len(problems)} problems in {time.time() - t0:.0f} s")
        return False
    try:
        plan = make_plan(paths, mtp_path if external else None, compat, no_mtp=missing_mtp, preserve=preserve,
                         drafter=drafter)
    except S.ConvertError as e:
        bad(f"source does not plan: {e}")
        print(f"verify: {len(problems)} problems in {time.time() - t0:.0f} s")
        return False
    if missing_mtp:
        print(f"  note: the pack's MTP came from {mtp_meta.get('file')} (--mtp-source); pass --gguf {paths[0]} --gguf FILE "
              "to compare it too", flush=True)
    # metadata
    if not missing_mtp:
        if meta.get("gguf_kv") != plan.kv:
            bad("meta.gguf_kv differs from the metadata the source converts to")
    else:
        mk, pk = meta.get("gguf_kv") or {}, plan.kv
        for key in set(mk) | set(pk):
            if key == P + "nextn_predict_layers":
                continue
            if mk.get(key) != pk.get(key):
                bad(f"meta.gguf_kv[{key!r}] differs from the source")
    lic = meta.get("license") or {}
    if not lic.get("text"):
        bad("meta.license has no text")
    if meta.get("arch") != "qwen35" or (meta.get("gguf_kv") or {}).get("general.architecture") != "qwen35":
        bad("the pack does not say qwen35 in meta.arch and general.architecture")
    # tensor table and offsets
    tens = meta.get("tensors") or {}
    want_names = {ft.name for ft in plan.tensors}
    if not missing_mtp:
        if set(tens) != want_names:
            bad(f"meta.tensors lacks {sorted(want_names - set(tens))[:4]} / has extra {sorted(set(tens) - want_names)[:4]}")
    else:
        allowed_extra = {n for n in tens if n.startswith("mtp.")}
        if want_names - set(tens):
            bad(f"meta.tensors lacks {sorted(want_names - set(tens))[:4]}")
        if set(tens) - want_names - allowed_extra:
            bad(f"meta.tensors has extra {sorted(set(tens) - want_names - allowed_extra)[:4]}")
    pos = 0
    for ft in plan.tensors:
        e = tens.get(ft.name)
        pos += (-pos) % TENSOR_ALIGN
        if e is None:
            continue
        if e.get("type") != ft.dst_type or e.get("type_id") != FINAL_ID[ft.dst_type] or \
                [int(x) for x in e.get("shape", [])] != [int(x) for x in ft.shape] or \
                e.get("bytes") != ft.size or e.get("offset") != pos:
            bad(f"{ft.name}: meta.tensors says {e.get('type')} {e.get('shape')} {e.get('bytes')} B at "
                f"{e.get('offset')}, expected {ft.dst_type} {ft.shape} {ft.size} B at {pos}")
        pos += ft.size
    gg_off, gg_size = m.section("gguf")
    if not missing_mtp and gg_size != pos:
        bad(f"gguf section is {gg_size} bytes, the tensors need {pos}")
    for n, e in tens.items():
        o, nb = int(e.get("offset", -1)), int(e.get("bytes", 0))
        if o < 0 or nb < 0 or o + nb > gg_size or o % TENSOR_ALIGN:
            bad(f"{n}: offset {o} + {nb} outside gguf ({gg_size}) or misaligned")
    # bytes
    part_path, sec_off, _ = m.at("gguf")
    mm = np.memmap(part_path, dtype=np.uint8, mode="r")
    try:
        for ft in plan.tensors:
            e = tens.get(ft.name)
            if e is None:
                continue
            at = sec_off + int(e["offset"])
            if ft.method == "copy":
                ok = True
                left = ft.size
                with open(ft.src_shard, "rb") as f:
                    f.seek(ft.abs_off)
                    offp = at
                    while left > 0:
                        n = min(16 << 20, left)
                        a = f.read(n)
                        if len(a) != n or not _bytes_equal(a, mm[offp:offp + n]):
                            ok = False
                            break
                        offp += n
                        left -= n
                if not ok:
                    bad(f"{ft.name}: bytes differ from the source")
            else:
                ok = True
                put = at
                got_total = 0
                try:
                    for chunk in _converted_chunks(ft, compat):
                        if put + len(chunk) > sec_off + gg_size or \
                                not _bytes_equal(chunk, mm[put:put + len(chunk)]):
                            ok = False
                            break
                        put += len(chunk)
                        got_total += len(chunk)
                except S.ConvertError as ex:
                    bad(f"{ft.name}: {ex}")
                    ok = False
                if ok and got_total != ft.size:
                    bad(f"{ft.name}: converted {got_total} bytes, expected {ft.size}")
                if not ok:
                    bad(f"{ft.name}: bytes differ from a repeat of its conversion")
        # metadata records of conversions agree with the plan
        rec_names = {rec.get("name") for rec in conv.get("tensors", []) if isinstance(rec, dict)}
        plan_rec_names = {ft.name for ft in plan.tensors if ft.record is not None}
        if not missing_mtp and rec_names != plan_rec_names:
            bad("meta.conversions.tensors differs from the conversions the source plans")
    finally:
        mm._mmap.close()
    # tokenizer / vision / mtp metadata
    if not any(n.startswith("tokenizer/") for n in m.names()):
        bad("no tokenizer/* sections")
    kv = meta.get("gguf_kv") or {}
    if "tokenizer/tokenizer.json" not in m.sections:
        bad("no tokenizer/tokenizer.json section")
    if kv.get("tokenizer.chat_template") is not None and "tokenizer/chat_template.jinja" in m.sections:
        if m.read("tokenizer/chat_template.jinja").decode("utf-8") != kv.get("tokenizer.chat_template"):
            bad("tokenizer/chat_template.jinja differs from the metadata's template")
    vis = meta.get("vision")
    if bool(vis) != ("vision/mmproj" in m.sections):
        bad("meta.vision and the vision/mmproj section disagree")
    if vis and m.section("vision/mmproj")[1] != int(vis.get("mmproj_bytes", -1)):
        bad("meta.vision.mmproj_bytes differs from the vision/mmproj section")
    if bool(mtp_meta) != bool(plan.mtp_mapping) and not missing_mtp:
        bad("meta.mtp and the pack's MTP tensors disagree")
    if mtp_meta:
        if not any(n.startswith("mtp.") for n in tens):
            bad("meta.mtp is set but the pack has no mtp.* tensors")
        elif "mtp.fc.weight" not in tens:
            bad("the pack has no mtp.fc.weight")
    print(f"verify: {'OK' if not problems else str(len(problems)) + ' problems'} in {time.time() - t0:.0f} s")
    return not problems


register(ARCH)
