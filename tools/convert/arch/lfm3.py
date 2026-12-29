"""LiquidAI's LFM3 from llama.cpp's GGUF (`general.architecture` `lfm3`), with its DFlash 2 drafter's GGUF (`--drafter FILE`)
when given: dense layers that mix their rows by a short
convolution or by attention over all of the text or a sliding window of it.

Every tensor keeps the GGUF's bytes and type in `gguf`. The metadata keeps llama.cpp's names, with one key derived:

  lfm3.rope.full_pairs   <- rope_freqs.weight: the leading rotary pairs a layer with full attention turns. llama.cpp
                            divides the others' frequencies by 1e30, which leaves them as they are.

The drafter's tensors become `dflash.*`, its metadata `lfm3.dflash.*`, under the names tools/convert/arch/museglimmer.py gives them.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import Arch, gguf_stem, register
from .museglimmer import DRAFTER_LAYER, DRAFTER_TENSORS, DRAFTER_TYPES

ARCH = "lfm3"
P = ARCH + "."
TAPS = 7
DRAFTER_KV = {"block_count": "block_count", "block_size": "block_size", "conv_group_size": "conv_group", "selector_rank": "selector_rank",
              "selector_top_k": "selector_top_k", "feed_forward_length": "feed_forward_length", "attention.head_count": "attention.head_count",
              "attention.head_count_kv": "attention.head_count_kv", "attention.key_length": "attention.key_length"}
LICENSE = (Path(__file__).resolve().parent.parent / "lfm-1.0.txt").read_text(encoding="utf-8")
STILL = 1e20            # a frequency divided by this or more turns nothing


def _err(msg):
    from model_sections import ConvertError
    return ConvertError(msg)


def _uint(kv, key):
    v = kv.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or int(v) != v or int(v) <= 0:
        raise _err(f"the GGUF lacks a positive {key} ({v!r})")
    return int(v)


def full_pairs(factors) -> int:
    """How many leading pairs the frequency factors leave turning; they are 1 for those and huge for the rest."""
    f = np.asarray(factors, dtype=np.float64)
    n = int(np.count_nonzero(f == 1.0))
    if n < 1 or not (np.all(f[:n] == 1.0) and np.all(f[n:] >= STILL)):
        raise _err("rope_freqs.weight scales the rotary frequencies in a way the engine does not run")
    return n


class Lfm3(Arch):
    name = ARCH
    form_table = {}
    dense_section = False
    side_sections = False

    def __init__(self):
        self._want = None

    def split_source(self, model, kv):
        target = next((g.metadata for g in model.files if "general.architecture" in g.metadata), None)
        if target is None or target["general.architecture"] != ARCH:
            raise _err("not an LFM3 GGUF")
        pairs = _uint(target, P + "attention.key_length") // 2
        if "rope_freqs.weight" in model.where:
            t = model.where["rope_freqs.weight"][1]
            if t.type_name != "F32" or [int(d) for d in t.shape] != [pairs]:
                raise _err(f"rope_freqs.weight is {t.type_name} {list(t.shape)}, expected F32 [{pairs}]")
            if not model.headers_only:
                pairs = full_pairs(np.asarray(model.bytes("rope_freqs.weight"), dtype=np.uint8).view("<f4"))
        target[P + "rope.full_pairs"] = pairs

    def add_drafter(self, model, path):
        from gguf_reader import GGUFFile
        try:
            g = GGUFFile(path)
        except (OSError, ValueError) as e:
            raise _err(f"--drafter {path}: {e}")
        kv, target = g.metadata, next(f.metadata for f in model.files if "general.architecture" in f.metadata)
        fail = lambda why: _err(f"--drafter {path.name}: {why}")
        if kv.get("general.architecture") != "dflash" or kv.get("dflash.attention.causal", False):
            raise fail("not a DFlash 2 block drafter's GGUF")
        out = {name: _uint(kv, "dflash." + key) for key, name in DRAFTER_KV.items()}
        out["mask_token_id"] = _uint(kv, "tokenizer.ggml.mask_token_id")
        out["rope.freq_base"] = float(kv["dflash.rope.freq_base"])
        out["attention.layer_norm_rms_epsilon"] = float(kv["dflash.attention.layer_norm_rms_epsilon"])
        taps = [int(t) - 1 for t in kv.get("dflash.target_layers") or ()]     # llama.cpp names the layer that reads, the pack the one that writes
        if not taps or min(taps) < 0:
            raise fail(f"dflash.target_layers is {kv.get('dflash.target_layers')!r}")
        out["target_layers"] = taps
        h, tokens = _uint(target, P + "embedding_length"), list(target["tokenizer.ggml.tokens"])
        if _uint(kv, "dflash.embedding_length") != h or list(kv.get("tokenizer.ggml.tokens") or ()) != tokens:
            raise fail("its width or vocabulary differs from the model's")
        if _uint(kv, "dflash.conv_kernel_size") != 2 or h % out["conv_group"]:
            raise fail("the engine runs two-tap convolutions over whole groups")
        size = {"h": h, "vocab": len(tokens), "hd": out["attention.key_length"], "ff": out["feed_forward_length"], "two": 2, "rank": out["selector_rank"],
                "q": out["attention.head_count"] * out["attention.key_length"], "kv": out["attention.head_count_kv"] * out["attention.key_length"],
                "taps*h": len(taps) * h, "conv": 4 * (h // out["conv_group"])}
        want = {k: ("dflash." + v[0], v[1:]) for k, v in DRAFTER_TENSORS.items()}
        for l in range(out["block_count"]):
            want.update({f"blk.{l}.{k}": (f"dflash.blk.{l}.{v[0]}", v[1:]) for k, v in DRAFTER_LAYER.items()})
        have = {t.name: t for t in g.tensors}
        if set(have) != set(want):
            raise fail("missing or unknown tensors: " + ", ".join(sorted(set(have) ^ set(want))[:8]))
        held = path.stat().st_size
        for name, (to, dims) in want.items():
            t, shape = have[name], [size[d] for d in dims]
            got = [int(d) for d in t.shape]
            if got[:len(shape)] != shape or any(d != 1 for d in got[len(shape):]) or (t.type_name not in DRAFTER_TYPES if len(dims) == 2 else t.type_name != "F32"):
                raise fail(f"{name} is {t.type_name} {got}, expected {shape}")
            if t.expected_bytes() is None or g.data_start + t.offset + t.expected_bytes() > held:
                raise fail(f"{name} is truncated or of an unknown type")
            model.where[to] = (g, t, path)
        target.update({P + "dflash." + k: v for k, v in out.items()})
        kv.clear()                 # the pack's metadata is the model's
        model.paths.append(path)
        model.files.append(g)
        model.sizes.append(held)

    def check(self, kv, own):
        n, h, ff = (_uint(kv, P + k) for k in ("block_count", "embedding_length", "feed_forward_length"))
        heads, hd = _uint(kv, P + "attention.head_count"), _uint(kv, P + "attention.key_length")
        if hd != 128 or _uint(kv, P + "attention.value_length") != hd or _uint(kv, P + "rope.dimension_count") != hd:
            raise _err("the engine runs attention heads of 128 values")
        if _uint(kv, P + "shortconv.l_cache") != TAPS:
            raise _err(f"the engine runs convolutions of {TAPS} rows")
        if h % 256 or ff % 256:
            raise _err("embedding_length and feed_forward_length must be multiples of 256")
        kv_heads, sliding = kv.get(P + "attention.head_count_kv"), kv.get(P + "attention.sliding_window_pattern")
        for key, v in (("attention.head_count_kv", kv_heads), ("attention.sliding_window_pattern", sliding)):
            if not isinstance(v, (list, tuple)) or len(v) != n:
                raise _err(f"{P}{key} must name every one of the {n} layers")
        groups = {heads // int(k) if heads % int(k) == 0 else 0 for k in kv_heads if k}
        if len(groups) != 1 or not groups <= {4, 8, 16}:
            raise _err("the engine runs 4, 8 or 16 query heads per key head, the same on every attention layer")
        tokens = kv.get("tokenizer.ggml.tokens")
        if kv.get("tokenizer.ggml.pre") != "lfm2" or not isinstance(tokens, (list, tuple)):
            raise _err(f"tokenizer.ggml.pre={kv.get('tokenizer.ggml.pre')!r}: expected LFM's split, lfm2")
        if not kv.get("tokenizer.chat_template"):
            raise _err("the GGUF lacks tokenizer.chat_template")
        want = {"token_embd.weight": (h, len(tokens)), "output_norm.weight": (h,)}
        for l in range(n):
            b, q, k = f"blk.{l}.", heads * hd, int(kv_heads[l]) * hd
            layer = {"attn_norm": (h,), "post_attention_norm": (h,), "ffn_norm": (h,), "post_ffw_norm": (h,),
                     "ffn_gate": (h, ff), "ffn_up": (h, ff), "ffn_down": (ff, h)}
            if k:
                layer |= {"attn_q": (h, q), "attn_k": (h, k), "attn_v": (h, k), "attn_gate": (h, heads), "attn_output": (q, h),
                          "attn_q_norm": (hd,), "attn_k_norm": (hd,)}
            else:
                layer |= {"shortconv.in_proj": (h, 3 * h), "shortconv.out_proj": (h, h), "shortconv.conv": (TAPS, h)}
            want.update({f"{b}{name}.weight": dims for name, dims in layer.items()})
        self._want = want

    def check_tensors(self, tensors):
        optional = {"rope_freqs.weight", "output.weight"}
        odd = sorted(({n for n in tensors if not n.startswith("dflash.")} - optional) ^ set(self._want))   # add_drafter checked those
        if odd:
            raise _err("missing or unknown tensors: " + ", ".join(odd[:8]))
        for name, dims in self._want.items():
            t = tensors[name]
            got = [int(d) for d in t.shape]
            while len(got) > len(dims) and got[-1] == 1:
                got.pop()
            if got != list(dims) or t.expected_bytes() is None:
                raise _err(f"{name} is {t.type_name} {got}, expected {list(dims)}")
            if (len(dims) == 1 or name.endswith("shortconv.conv.weight")) and t.type_name != "F32":
                raise _err(f"{name} is {t.type_name}, expected F32")

    def meta_extra(self, kv, tensors, own):
        return {"arch": ARCH}

    def license(self, kv):
        name = str(kv.get("general.license.name") or kv.get("general.license") or "see the model card")
        lic = {"name": "LFM Open License v1.0", "text": LICENSE} if name.lower() == "lfm1.0" else {"name": name}
        if str(kv.get("general.license.link", "")).startswith("http"):
            lic["url"] = str(kv["general.license.link"])
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = str(kv["general.quantized_by"])
        return lic

    def default_name(self, first_gguf, kv, sections_from=False):
        return gguf_stem(first_gguf)

    def check_args(self, a):
        from convert_job import die
        for attr in ("dflash2", "dfly", "dspark", "mmproj", "sections_from", "mtp_source", "mtp_dense", "draft_vocab"):
            if getattr(a, attr, None):
                die(f"LFM3 conversion does not take --{attr.replace('_', '-')}")


register(Lfm3(), ARCH)
