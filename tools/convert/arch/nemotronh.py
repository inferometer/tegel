"""Nemotron-H / Nemotron Cascade 3 (GGUF architectures `nemotron_h_moe` and `nemotron_h`).

The model is a hybrid stack: `M` Mamba-2 layers, `E` MoE layers (gateless ReLU2 routed experts plus a gateless ReLU2
shared expert), `*` NoPE GQA attention layers and `-` dense MLP layers (dense `nemotron_h` models only). The GGUF
declares the geometry for each layer in per-layer arrays: `attention.head_count_kv` is non-zero on `*`, and
`feed_forward_length` is non-zero on `E` (when the layer has a `ffn_gate_inp.weight` router) or `-` (when it does not);
a layer where both are zero is `M`. `meta.geometry.layer_kinds` records the resulting string (`MEMEM*...` for Cascade 3)
and `check` requires Cascade 3's exact 52-layer pattern when the GGUF has its dimensions.

Every tensor keeps the GGUF's type: the F32 norms, routers, Mamba vectors/conv, router bias and (when stored as float)
weights go to `dense`, the quantized projections stay in `gguf`, and the routed experts of the MoE layers go to
`experts`, listed by layer id. A routed expert is **not** gated: its blob is `[up | down]` (two matrices, so
`experts.layout` v5's `gu_type` column is the up type and there is no gate slice). There is no MTP block in the
GGUF (Cascade 3's release has no MTP head) and no vision tower: no side sections.

The Mamba-2 layer stores `ssm_in.weight` as one matrix with rows `z | xBC | dt`
(`2*inner + 2*groups*state + time_step_rank` wide), `xBC` as `x | B | C`, a depthwise `ssm_conv1d.weight/bias` of
width `ssm.conv_kernel`, the per-head `ssm_a`/`ssm_d`/`ssm_dt.bias`, and the gated RMSNorm `ssm_norm.weight`
(`inner/groups` x `groups`); `ssm_out.weight` is the output projection. The attention layers are NoPE: there is no
RoPE (the GGUF's `rope.*` keys are llama.cpp converter defaults and unused) and no q/k norm tensors. The router has a
selection-only bias (`exp_probs_b.bias`): weights are sigmoid(logits), top-k is chosen by
sigmoid(logits) + bias, the chosen weights are the unbiased sigmoid scores normalized and scaled by
`expert_weights_scale` (2.5 for Cascade 3).

GGUFs of `nemotron_h*` label the byte-level BPE pre-tokenizer `tekken` although the split is llama.cpp's `pixtral`
(o200k cased words without contractions, one digit a piece, `ignore_merges`); `tools/tokenizer.py` normalizes that
name when the metadata's `general.architecture` is one of these architectures.

The model is released under OpenMDW 1.1; `meta.license` carries the full text, the license link and the notices of
origin (the model and its base model, read from `general.base_model.*` when the GGUF has them, with Cascade 3's known
base model as the fallback). `meta.mamba`, `meta.attention`, `meta.router` and `meta.experts` record the derived
geometry and the semantics the loader/backend must implement.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

from . import Arch, gguf_stem, register

P_MOE, P_DENSE, P_ALIAS = "nemotron_h_moe.", "nemotron_h.", "nemotronh."
CASCADE3_PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
OPENMDW_NAME = "OpenMDW License Agreement, version 1.1"
OPENMDW_ID = "OpenMDW-1.1"
OPENMDW_URL = "https://openmdw.ai/license/1-1/"
OPENMDW_TEXT = (Path(__file__).resolve().parent.parent / "openmdw-1.1.txt").read_text(encoding="utf-8")
CASCADE3_MODEL = "Nemotron-Labs-Cascade-3-30B-A3B"
CASCADE3_MODEL_URL = "https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B"
CASCADE3_BASE_MODEL = "NVIDIA Nemotron 3 Nano 30B A3B Base BF16"
CASCADE3_BASE_ORGANIZATION = "Nvidia"
CASCADE3_BASE_URL = "https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16"

# every tensor a layer of one kind carries beyond `attn_norm.weight`
MAMBA_TENSORS = ("ssm_in.weight", "ssm_out.weight", "ssm_conv1d.weight", "ssm_conv1d.bias",
                 "ssm_a", "ssm_d", "ssm_dt.bias", "ssm_norm.weight")
ATTN_TENSORS = ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight")
MOE_TENSORS = ("ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_up_exps.weight", "ffn_down_exps.weight")
SHEXP_TENSORS = ("ffn_up_shexp.weight", "ffn_down_shexp.weight")
LATENT_TENSORS = ("ffn_latent_down.weight", "ffn_latent_up.weight")
MLP_TENSORS = ("ffn_up.weight", "ffn_down.weight")
NORM_TENSOR = "attn_norm.weight"

# tensors the engine reads as F32: published quants keep all of these F32 (router excepted: F32 or BF16)
F32_SUFFIXES = frozenset({NORM_TENSOR, "exp_probs_b.bias", "ssm_conv1d.weight", "ssm_conv1d.bias",
                          "ssm_a", "ssm_d", "ssm_dt.bias", "ssm_norm.weight"})
# suffixes the architecture never has: gateless experts/shared expert, NoPE attention without q/k norm
FORBIDDEN_SUFFIXES = frozenset({"ffn_gate_exps.weight", "ffn_gate_shexp.weight", "ffn_gate.weight",
                                "attn_q_norm.weight", "attn_k_norm.weight"})


def _pos(kv, key, what, ConvertError):
    v = kv.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 or int(v) != v:
        raise ConvertError(f"the GGUF lacks a positive {what} ({key}={v!r})")
    return int(v)


def _nonneg(kv, key, default=0):
    v = kv.get(key, default)
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or int(v) != v or v < 0:
        from model_sections import ConvertError
        raise ConvertError(f"{key}={v!r} is not a non-negative integer")
    return int(v)


def _per_layer(kv, key, n, ConvertError):
    """A scalar or per-layer array as n non-negative integers."""
    v = kv.get(key)
    if v is None:
        raise ConvertError(f"the GGUF lacks {key}")
    if isinstance(v, list):
        if len(v) != n:
            raise ConvertError(f"{key} lists {len(v)} layers, the model has {n}")
        out = []
        for i, x in enumerate(v):
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or int(x) != x or x < 0:
                raise ConvertError(f"{key}[{i}]={x!r} is not a non-negative integer")
            out.append(int(x))
        return out
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or int(v) != v or v < 0:
        raise ConvertError(f"{key}={v!r} is not a non-negative integer")
    return [int(v)] * n


class NemotronH(Arch):
    name = "nemotronh"
    side_sections = False          # no hc8, no --mtp-source, no vision projector
    sampling_kv = {"general.sampling.temp": 1.0, "general.sampling.top_p": 0.95, "general.sampling.top_k": 0}
    expert_roles = ("up", "down")

    # ------------------------------------------------------------------ metadata
    @staticmethod
    def _prefix(kv) -> str:
        arch = kv.get("general.architecture")
        if arch == "nemotron_h":
            return P_DENSE
        if arch == "nemotronh":
            return P_ALIAS if any(k.startswith(P_ALIAS) for k in kv) else P_MOE
        if arch == "nemotron_h_moe":
            return P_MOE
        # no architecture in the dict (a direct check): the prefixed keys decide
        return P_DENSE if any(k.startswith(P_DENSE) for k in kv) else P_MOE

    def _metadata(self, kv) -> dict:
        """Validate the GGUF's geometry metadata and return the normalized values every hook uses."""
        from model_sections import ConvertError
        arch = kv.get("general.architecture")
        if arch not in (None, "nemotron_h_moe", "nemotron_h", "nemotronh"):
            raise ConvertError(f"not a nemotron_h GGUF (general.architecture={arch!r})")
        p = self._prefix(kv)
        n = _pos(kv, p + "block_count", "block_count", ConvertError)
        hidden = _pos(kv, p + "embedding_length", "embedding_length", ConvertError)
        nextn = kv.get(p + "nextn_predict_layers")
        if nextn is not None and int(nextn) > 0:
            raise ConvertError(f"{p}nextn_predict_layers={nextn}: nemotronh has no MTP drafter section "
                               f"(the GGUF's next-n blocks are not converted)")
        heads_kv = _per_layer(kv, p + "attention.head_count_kv", n, ConvertError)
        ff = _per_layer(kv, p + "feed_forward_length", n, ConvertError)
        for l in range(n):
            if heads_kv[l] > 0 and ff[l] > 0:
                raise ConvertError(f"layer {l} has both attention.head_count_kv={heads_kv[l]} and "
                                   f"feed_forward_length={ff[l]}; a layer is one of Mamba, attention, MoE or dense MLP")
        eps = kv.get(p + "attention.layer_norm_rms_epsilon", kv.get(p + "attention.layer_norm_epsilon"))
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
            raise ConvertError(f"the GGUF lacks a positive attention.layer_norm_rms_epsilon "
                               f"(attention.layer_norm_epsilon={eps!r})")

        attn_layers = [l for l in range(n) if heads_kv[l] > 0]
        head_count = [0] * n
        head_dim = 0
        if attn_layers:
            head_count = _per_layer(kv, p + "attention.head_count", n, ConvertError)
            for l in attn_layers:
                if head_count[l] <= 0:
                    raise ConvertError(f"layer {l} is attention (head_count_kv={heads_kv[l]}) but attention.head_count"
                                       f" is {head_count[l]}")
                if heads_kv[l] > head_count[l]:
                    raise ConvertError(f"layer {l} has {heads_kv[l]} kv heads for {head_count[l]} query heads")
            key_len = _pos(kv, p + "attention.key_length", "attention.key_length", ConvertError)
            val_len = _pos(kv, p + "attention.value_length", "attention.value_length", ConvertError)
            if key_len != val_len:
                raise ConvertError(f"attention.key_length {key_len} and attention.value_length {val_len} differ; "
                                   f"the nemotronh attention outputs use one head width")
            head_dim = key_len

        has_mamba = any(h == 0 and f == 0 for h, f in zip(heads_kv, ff))
        ssm = None
        if has_mamba:
            conv = _pos(kv, p + "ssm.conv_kernel", "ssm.conv_kernel", ConvertError)
            state = _pos(kv, p + "ssm.state_size", "ssm.state_size", ConvertError)
            groups = _pos(kv, p + "ssm.group_count", "ssm.group_count", ConvertError)
            inner = _pos(kv, p + "ssm.inner_size", "ssm.inner_size", ConvertError)
            dt_rank = _pos(kv, p + "ssm.time_step_rank", "ssm.time_step_rank", ConvertError)
            if inner % groups:
                raise ConvertError(f"ssm.inner_size {inner} is not a multiple of ssm.group_count {groups}")
            if inner % dt_rank:
                raise ConvertError(f"ssm.inner_size {inner} is not a multiple of ssm.time_step_rank {dt_rank}")
            if dt_rank % groups:
                raise ConvertError(f"ssm.time_step_rank {dt_rank} is not a multiple of ssm.group_count {groups}")
            conv_dim = inner + 2 * groups * state
            ssm = {
                "conv_kernel": conv, "state_size": state, "groups": groups, "inner_size": inner,
                "time_step_rank": dt_rank, "heads": dt_rank, "head_dim": inner // dt_rank,
                "group_size": inner // groups, "conv_dim": conv_dim,
                "xbc_width": inner + 2 * groups * state,
                "in_proj_width": 2 * inner + 2 * groups * state + dt_rank,
            }

        expert_count = _nonneg(kv, p + "expert_count", 0)
        expert_used = _nonneg(kv, p + "expert_used_count", 0)
        experts = None
        if expert_count > 0:
            if not 1 <= expert_used <= expert_count:
                raise ConvertError(f"the router keeps {expert_used} of {expert_count} experts")
            expert_ff = _pos(kv, p + "expert_feed_forward_length", "expert_feed_forward_length", ConvertError)
            shared_count = _nonneg(kv, p + "expert_shared_count", 0)
            shared_ff = _nonneg(kv, p + "expert_shared_feed_forward_length", 0)
            if shared_count > 0 and shared_ff <= 0:
                raise ConvertError(f"expert_shared_count={shared_count} without an "
                                   f"expert_shared_feed_forward_length")
            group_count = _nonneg(kv, p + "expert_group_count", 0)
            group_used = _nonneg(kv, p + "expert_group_used_count", 0)
            if group_count and (group_used < 1 or group_used > group_count):
                raise ConvertError(f"expert_group_used_count={group_used} is not in 1..expert_group_count={group_count}")
            if group_used and group_used > group_count:
                raise ConvertError(f"expert_group_used_count={group_used} exceeds expert_group_count={group_count}")
            if not group_count:
                group_count, group_used = 1, 1
            wn = kv.get(p + "expert_weights_norm", True)
            weights_norm = bool(wn)
            scale = kv.get(p + "expert_weights_scale", 1.0)
            if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
                raise ConvertError(f"expert_weights_scale={scale!r} is not a positive number")
            latent = _nonneg(kv, p + "moe_latent_size", 0)
            experts = {
                "count": expert_count, "used": expert_used, "ff": expert_ff,
                "shared_count": shared_count, "shared_ff": shared_ff,
                "group_count": group_count, "group_used": group_used,
                "weights_norm": weights_norm, "weights_scale": float(scale), "latent": latent,
            }
        elif expert_used > 0:
            raise ConvertError(f"expert_used_count={expert_used} but expert_count is 0")

        return {
            "arch": arch, "prefix": p, "n": n, "hidden": hidden, "eps": float(eps),
            "heads_kv": heads_kv, "ff": ff, "head_count": head_count, "head_dim": head_dim,
            "ssm": ssm, "experts": experts,
        }

    def _kinds(self, kv, info, names) -> str:
        from model_sections import ConvertError
        n = info["n"]
        out = []
        for l in range(n):
            if info["heads_kv"][l] > 0:
                out.append("*")
            elif info["ff"][l] > 0:
                has_router = f"blk.{l}.ffn_gate_inp.weight" in names
                out.append("E" if has_router else "-")
            else:
                out.append("M")
        kinds = "".join(out)
        if "E" in kinds and info["experts"] is None:
            raise ConvertError("the model has MoE layers (ffn_gate_inp.weight) but no expert_count / "
                               "expert_used_count metadata")
        if info["arch"] == "nemotron_h" and "E" in kinds:
            raise ConvertError("nemotron_h is the dense architecture; a GGUF with routed experts uses "
                               "nemotron_h_moe")
        if info["arch"] == "nemotron_h_moe" and info["experts"] and "E" not in kinds:
            raise ConvertError(f"expert_count={info['experts']['count']} but no layer has both "
                               f"feed_forward_length and a router (ffn_gate_inp.weight)")
        if "M" not in kinds or "*" not in kinds:
            raise ConvertError(f"layer kinds {kinds!r}: nemotronh is a hybrid of Mamba-2 (M) and attention (*) layers")
        if self._cascade3_dims(kv, info) and kinds != CASCADE3_PATTERN:
            raise ConvertError(f"layer kinds {kinds}; Nemotron-Labs Cascade 3 is {CASCADE3_PATTERN}")
        return kinds

    @staticmethod
    def _cascade3_dims(kv, info) -> bool:
        if info["prefix"] != P_MOE or "nemotron_h_moe" not in (info["arch"],):
            return False
        if (info["n"], info["hidden"]) != (52, 2688) or info["head_dim"] != 128:
            return False
        ssm, e = info["ssm"], info["experts"]
        if not ssm or not e or e["count"] != 128 or e["used"] != 6 or e["shared_count"] != 1:
            return False
        return (ssm["conv_kernel"], ssm["state_size"], ssm["groups"], ssm["inner_size"], ssm["time_step_rank"]) \
            == (4, 128, 8, 4096, 64)

    def _is_cascade3(self, kv) -> bool:
        try:
            info = self._metadata(kv)
            if not self._cascade3_dims(kv, info):
                return False
            kinds = "".join("*" if h > 0 else "E" if f > 0 else "M" for h, f in zip(info["heads_kv"], info["ff"]))
            return kinds == CASCADE3_PATTERN
        except Exception:
            return False

    # ------------------------------------------------------------------ validation hooks
    def check(self, kv, own):
        """Metadata invariants (the tensor table is validated by `validate` through `split_source`)."""
        info = self._metadata(kv)
        n = info["n"]
        kinds = "".join("*" if info["heads_kv"][l] > 0 else "E" if info["ff"][l] > 0 else "M" for l in range(n))
        if info["arch"] == "nemotron_h_moe" and info["experts"] and "E" not in kinds:
            from model_sections import ConvertError
            raise ConvertError(f"expert_count={info['experts']['count']} but no layer has feed_forward_length")

    def check_tensors(self, tensors):
        """Type invariants of the non-expert tensors (shapes are checked with the metadata in `validate`)."""
        from model_sections import ConvertError
        for name, t in tensors.items():
            suf = re.sub(r"^blk\.\d+\.", "", name)
            if suf in FORBIDDEN_SUFFIXES or name in FORBIDDEN_SUFFIXES:
                why = ("experts are gateless (up/down, ReLU2)" if "gate" in suf and "inp" not in suf
                       else "attention is NoPE without q/k norm")
                raise ConvertError(f"{name}: nemotronh does not support this tensor ({why})")
            if name == "output_norm.weight" or suf in F32_SUFFIXES:
                if t.type_id != 0:
                    raise ConvertError(f"{name} is {t.type_name} (type {t.type_id}); expected F32 (type 0)")
            elif suf == "ffn_gate_inp.weight":
                if t.type_id not in (0, 30):
                    raise ConvertError(f"{name} is {t.type_name} (type {t.type_id}); expected F32 (type 0) or BF16 (type 30)")

    def validate(self, kv, tensors):
        """Full source validation: metadata, exact per-layer tensor names, shapes, types and block alignment."""
        from model_sections import ConvertError
        from gguf_reader import BLOCK_GEOMETRY
        info = self._metadata(kv)
        names = set(tensors)
        kinds = self._kinds(kv, info, names)
        n, hidden = info["n"], info["hidden"]
        ssm, experts = info["ssm"], info["experts"]
        shared = experts["shared_count"] if experts else 0
        latent = experts["latent"] if experts else 0

        expected = {"token_embd.weight", "output.weight", "output_norm.weight"}
        for l, k in enumerate(kinds):
            b = f"blk.{l}."
            expected.add(b + NORM_TENSOR)
            if k == "M":
                expected.update(b + s for s in MAMBA_TENSORS)
            elif k == "*":
                expected.update(b + s for s in ATTN_TENSORS)
            elif k == "-":
                expected.update(b + s for s in MLP_TENSORS)
            else:
                expected.update(b + s for s in MOE_TENSORS)
                if shared:
                    expected.update(b + s for s in SHEXP_TENSORS)
                if latent:
                    expected.update(b + s for s in LATENT_TENSORS)
        missing, extra = sorted(expected - names), sorted(names - expected)
        if missing:
            raise ConvertError(f"the {info['arch']} GGUF lacks tensors: {', '.join(missing[:8])}"
                               + (f" (and {len(missing) - 8} more)" if len(missing) > 8 else ""))
        if extra:
            raise ConvertError(f"the {info['arch']} GGUF carries tensors nemotronh does not support: "
                               f"{', '.join(extra[:8])}" + (f" (and {len(extra) - 8} more)" if len(extra) > 8 else ""))

        def need(name, shape, f32=False, types=None):
            t = tensors[name]
            got = [int(d) for d in t.shape]
            want = [int(d) for d in shape]
            while len(got) > len(want) and got[-1] == 1:   # some converters write trailing singleton dims
                got.pop()
            if got != want:
                raise ConvertError(f"{name} is {t.type_name} {list(t.shape)}; expected {want}")
            if t.expected_bytes() is None:
                raise ConvertError(f"{name} is {t.type_name} {got}, not whole blocks of its type")
            if f32 and t.type_id != 0:
                raise ConvertError(f"{name} is {t.type_name} (type {t.type_id}); expected F32 (type 0)")
            if types is not None and t.type_id not in types:
                raise ConvertError(f"{name} is {t.type_name} (type {t.type_id}); expected one of types {types}")
            geom = BLOCK_GEOMETRY.get(t.type_name)
            if geom is not None and t.type_name not in ("F32", "F16", "BF16") and len(got) >= 2 and got[0] % geom[0]:
                raise ConvertError(f"{name}: dim 0 is {got[0]}, not whole blocks of {t.type_name} ({geom[0]} values)")
            return t

        p = info["prefix"]
        emb = tensors["token_embd.weight"]
        emb_shape = [int(d) for d in emb.shape]
        while len(emb_shape) > 2 and emb_shape[-1] == 1:
            emb_shape.pop()
        if len(emb_shape) != 2 or emb_shape[0] != hidden or emb_shape[1] <= 0:
            raise ConvertError(f"token_embd.weight is {emb.type_name} {list(emb.shape)}; expected [{hidden}, vocab]")
        vocab = emb_shape[1]
        if p + "vocab_size" in kv and int(kv[p + "vocab_size"]) != vocab:
            raise ConvertError(f"{p}vocab_size={kv[p + 'vocab_size']} disagrees with token_embd.weight's {vocab} rows")
        toks = kv.get("tokenizer.ggml.tokens")
        if isinstance(toks, list) and toks and len(toks) != vocab:
            raise ConvertError(f"tokenizer.ggml.tokens has {len(toks)} entries, token_embd.weight has {vocab}")
        need("output.weight", [hidden, vocab])
        need("output_norm.weight", [hidden], f32=True)

        for l, k in enumerate(kinds):
            b = f"blk.{l}."
            need(b + NORM_TENSOR, [hidden], f32=True)
            if k == "M":
                need(b + "ssm_in.weight", [hidden, ssm["in_proj_width"]])
                need(b + "ssm_out.weight", [ssm["inner_size"], hidden])
                need(b + "ssm_conv1d.weight", [ssm["conv_kernel"], ssm["conv_dim"]], f32=True)
                need(b + "ssm_conv1d.bias", [ssm["conv_dim"]], f32=True)
                need(b + "ssm_a", [1, ssm["time_step_rank"]], f32=True)
                need(b + "ssm_d", [1, ssm["time_step_rank"]], f32=True)
                need(b + "ssm_dt.bias", [ssm["time_step_rank"]], f32=True)
                need(b + "ssm_norm.weight", [ssm["group_size"], ssm["groups"]], f32=True)
            elif k == "*":
                nh, nkv, hd = info["head_count"][l], info["heads_kv"][l], info["head_dim"]
                need(b + "attn_q.weight", [hidden, nh * hd])
                need(b + "attn_k.weight", [hidden, nkv * hd])
                need(b + "attn_v.weight", [hidden, nkv * hd])
                need(b + "attn_output.weight", [nh * hd, hidden])
            elif k == "-":
                ff = info["ff"][l]
                need(b + "ffn_up.weight", [hidden, ff])
                need(b + "ffn_down.weight", [ff, hidden])
            else:
                ne, eff = experts["count"], experts["ff"]
                need(b + "ffn_gate_inp.weight", [hidden, ne], types=(0, 30))
                need(b + "exp_probs_b.bias", [ne], f32=True)
                for role, rows, cols in (("up", hidden, eff), ("down", eff, hidden)):
                    name = b + f"ffn_{role}_exps.weight"
                    t = need(name, [rows, cols, ne])
                    geom = BLOCK_GEOMETRY.get(t.type_name)
                    if geom is not None and (rows * cols) % geom[0]:
                        raise ConvertError(f"{name}: each of {ne} experts holds {rows * cols} values, not whole "
                                           f"blocks of {t.type_name} ({geom[0]} values)")
                if shared:
                    sff = experts["shared_ff"]
                    need(b + "ffn_up_shexp.weight", [hidden, sff])
                    need(b + "ffn_down_shexp.weight", [sff, hidden])
                if latent:
                    need(b + "ffn_latent_down.weight", [hidden, latent])
                    need(b + "ffn_latent_up.weight", [latent, hidden])
        return kinds

    def split_source(self, model, kv):
        tensors = {name: w[1] for name, w in model.where.items()}
        self.validate(kv, tensors)

    def expert_layers(self, model):
        kv = {}
        for g in getattr(model, "files", ()) or ():
            kv.update(g.metadata)
        names = set(model.where)
        if kv:
            info = self._metadata(kv)
            kinds = self._kinds(kv, info, names)
            return [l for l, k in enumerate(kinds) if k == "E"]
        return sorted(int(n.split(".")[1]) for n in names if re.fullmatch(r"blk\.\d+\.ffn_up_exps\.weight", n))

    # ------------------------------------------------------------------ metadata, license, name
    def meta_extra(self, kv, tensors, own):
        from model_sections import ConvertError
        info = self._metadata(kv)
        names = set(tensors)
        kinds = self._kinds(kv, info, names)
        # every non-expert layer tensor must be in the pool/gguf side (routed expert tensors are validated in Experts)
        for l, k in enumerate(kinds):
            b = f"blk.{l}."
            need = [NORM_TENSOR]
            if k == "M":
                need += list(MAMBA_TENSORS)
            elif k == "*":
                need += list(ATTN_TENSORS)
            elif k == "-":
                need += list(MLP_TENSORS)
            else:
                need += [s for s in MOE_TENSORS if not s.endswith("_exps.weight")]
                if info["experts"]["shared_count"]:
                    need += list(SHEXP_TENSORS)
                if info["experts"]["latent"]:
                    need += list(LATENT_TENSORS)
            for s in need:
                if b + s not in names:
                    raise ConvertError(f"layer {l} ({k}) has no {b + s}")
        p = info["prefix"]
        geometry = {k[len(p):]: v for k, v in kv.items() if k.startswith(p)}
        geometry["layer_kinds"] = kinds
        ssm, e = info["ssm"], info["experts"]
        mamba = None
        if ssm:
            mamba = {
                "layers": kinds.count("M"),
                "inner_size": ssm["inner_size"], "state_size": ssm["state_size"],
                "conv_kernel": ssm["conv_kernel"], "time_step_rank": ssm["time_step_rank"],
                "heads": ssm["heads"], "head_dim": ssm["head_dim"], "groups": ssm["groups"],
                "group_size": ssm["group_size"], "conv_dim": ssm["conv_dim"],
                "in_proj_width": ssm["in_proj_width"],
                "in_proj_split": ["z", "xBC", "dt"],
                "in_proj_widths": [ssm["inner_size"], ssm["xbc_width"], ssm["time_step_rank"]],
                "xbc_split": ["x", "B", "C"],
                "xbc_widths": [ssm["inner_size"], ssm["groups"] * ssm["state_size"], ssm["groups"] * ssm["state_size"]],
                "dt_softplus": True, "dt_clamp": None,
            }
        router = experts = None
        if e:
            router = {
                "score": "sigmoid",
                "selection_bias": "exp_probs_b.bias",
                "bias_after_score": True,
                "normalize_topk": e["weights_norm"],
                "routed_scaling_factor": e["weights_scale"],
                "top_k": e["used"], "expert_count": e["count"],
                "group_count": e["group_count"], "group_used_count": e["group_used"],
            }
            experts = {
                "gated": False, "activation": "relu2", "roles": list(self.expert_roles),
                "blob_order": ["up", "down"],
                "layers": kinds.count("E"), "expert_count": e["count"], "expert_intermediate": e["ff"],
                "shared_count": e["shared_count"], "shared_intermediate": e["shared_ff"],
                "shared_gated": False, "shared_activation": "relu2",
            }
            if e["latent"]:
                experts["latent_size"] = e["latent"]
        return {
            "arch": self.name,
            "geometry": geometry,
            "mamba": mamba,
            "attention": {"nope": True, "rope": None, "qk_norm": False,
                          "head_dim": info["head_dim"] or None},
            "router": router,
            "experts": experts,
            "activation": {"mamba_gate": "silu", "mamba_conv": "silu", "moe": "relu2", "shared_expert": "relu2"},
        }

    def _notices(self, kv, cascade3):
        """The notices of origin the OpenMDW agreement asks to retain; metadata entries first, Cascade 3 fallback."""
        notices = []
        count = kv.get("general.base_model.count")
        try:
            count = int(count or 0)
        except (TypeError, ValueError):
            count = 0
        for i in range(count):
            b = {}
            for key, field in (("name", "name"), ("organization", "organization"), ("repo_url", "repo_url")):
                v = kv.get(f"general.base_model.{i}.{key}")
                if v:
                    b[field] = str(v)
            if b:
                b["license"] = str(kv.get("general.base_model.license") or
                                   ("NVIDIA Nemotron Open Model License" if cascade3 else ""))
                notices.append({k: v for k, v in b.items() if v})
        if not notices and cascade3:
            notices.append({"name": CASCADE3_BASE_MODEL, "organization": CASCADE3_BASE_ORGANIZATION,
                            "repo_url": CASCADE3_BASE_URL, "license": "NVIDIA Nemotron Open Model License"})
        return notices

    def license(self, kv):
        declared_name = str(kv.get("general.license.name") or "")
        declared = str(kv.get("general.license") or "")
        link = str(kv.get("general.license.link") or "")
        rid = (declared_name or declared).lower().replace("_", "-")
        cascade3 = self._is_cascade3(kv)
        openmdw = (rid in ("openmdw-1.1", "openmdw 1.1", "openmdw")
                   or (rid in ("", "other") and ("openmdw" in link.lower() or cascade3)))
        if openmdw:
            lic = {"name": OPENMDW_NAME, "id": OPENMDW_ID, "url": link or OPENMDW_URL, "text": OPENMDW_TEXT}
        elif rid == "nvidia-nemotron-open-model-license":
            lic = {"name": "NVIDIA Nemotron Open Model License"}
            if link:
                lic["url"] = link
        elif declared_name or declared:
            lic = {"name": declared_name or declared}
            if link:
                lic["url"] = link
        else:
            lic = {"name": "see the model card"}
            if link:
                lic["url"] = link
        if cascade3:
            lic.setdefault("model", CASCADE3_MODEL)
            lic.setdefault("model_url", CASCADE3_MODEL_URL)
            lic.setdefault("base_model_license", "NVIDIA Nemotron Open Model License")
        notices = self._notices(kv, cascade3)
        if notices:
            lic["notices"] = notices
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = kv["general.quantized_by"]
        return lic

    def default_name(self, first_gguf, kv, sections_from=False):
        return gguf_stem(first_gguf)


register(NemotronH(), "nemotron_h_moe", "nemotron_h", "nemotronh")
