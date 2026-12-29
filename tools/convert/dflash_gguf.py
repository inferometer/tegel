"""A DFlash 2 block drafter's GGUF (`general.architecture` `dflash`) read for a model's pack (`--drafter FILE`).

The drafter's tensors become `dflash.*` with the names of the NVFP4 release's packs (DRAFTER_TENSORS, DRAFTER_LAYER), every
byte as stored, and its settings `<arch>.dflash.*` metadata; llama.cpp counts a target layer by the layer that reads it,
the pack by the one that writes it. Its feature projection stays one matrix, `dflash.fc.weight`.
"""
from __future__ import annotations

import math

# the drafter's GGUF: its name -> the pack's under dflash. (and dflash.blk.L.), with the shape in the drafter's sizes
DRAFTER_TENSORS = {
    "fc.weight": ("fc.weight", "taps*h", "h"),
    "enc.output_norm.weight": ("hidden_norm.weight", "h"),
    "output_norm.weight": ("norm.weight", "h"),
    "selector_hidden.weight": ("selector.hidden.weight", "h", "rank"),
    "selector_predecessor.weight": ("selector.pred", "rank", "vocab"),
    "selector_successor.weight": ("selector.succ", "rank", "vocab"),
}
DRAFTER_LAYER = {
    "attn_q.weight": ("attn_q.weight", "h", "q"),
    "attn_k.weight": ("attn_k.weight", "h", "kv"),
    "attn_v.weight": ("attn_v.weight", "h", "kv"),
    "attn_output.weight": ("attn_output.weight", "q", "h"),
    "ffn_gate.weight": ("ffn_gate.weight", "h", "ff"),
    "ffn_up.weight": ("ffn_up.weight", "h", "ff"),
    "ffn_down.weight": ("ffn_down.weight", "ff", "h"),
    "attn_norm.weight": ("attn_norm.weight", "h"),
    "ffn_norm.weight": ("post_attention_norm.weight", "h"),
    "attn_q_norm.weight": ("attn_q_norm.weight", "hd"),
    "attn_k_norm.weight": ("attn_k_norm.weight", "hd"),
    "attn_conv_base": ("attn_conv.base", "h", "two", "two"),
    "ffn_conv_base": ("ffn_conv.base", "h", "two", "two"),
    "attn_conv_proj.weight": ("attn_conv.weight", "h", "conv"),
    "ffn_conv_proj.weight": ("ffn_conv.weight", "h", "conv"),
}
# what the engine multiplies a drafter's matrices in and reads its selector's codebooks in
DRAFTER_TYPES = frozenset({"BF16", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q4_0", "Q4_1", "Q5_0", "Q5_1",
                           "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS", "Q2_0",
                           "MXFP4", "NVFP4", "MXFP8"})
# the drafter's metadata: dflash.<key> -> <arch>.dflash.<name>
DRAFTER_KV = {
    "block_count": "block_count", "block_size": "block_size", "conv_kernel_size": "conv_kernel",
    "conv_group_size": "conv_group", "selector_rank": "selector_rank", "selector_top_k": "selector_top_k",
    "feed_forward_length": "feed_forward_length", "attention.sliding_window": "sliding_window",
    "attention.head_count": "attention.head_count", "attention.head_count_kv": "attention.head_count_kv",
    "attention.key_length": "attention.key_length",
}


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


def read_drafter(path, width, tokens):
    """The drafter GGUF at `path`, checked against the model's `width` and its vocabulary `tokens`: the open file, its
    settings by their name under <arch>.dflash. (target_layers as the layers that write the features, from 0) and the
    pack's name of each tensor -> the file's tensor."""
    from gguf_reader import GGUFFile
    if not path.is_file():
        raise _err(f"--drafter {path}: no such file")
    try:
        g = GGUFFile(path)
    except ValueError as e:
        raise _err(f"--drafter {path.name}: {e}")
    kv = g.metadata
    if kv.get("general.architecture") != "dflash":
        raise _err(f"--drafter {path.name}: general.architecture is {kv.get('general.architecture')!r}, not dflash")
    if kv.get("dflash.attention.causal", False) or not all(kv.get("dflash.attention.sliding_window_pattern", [True])):
        raise _err(f"--drafter {path.name}: only non-causal sliding-window drafters are converted")
    out = {name: _uint(kv, "dflash." + key) for key, name in DRAFTER_KV.items()}
    out["mask_token_id"] = _uint(kv, "tokenizer.ggml.mask_token_id")
    out["rope.freq_base"] = _pos_float(kv, "dflash.rope.freq_base")
    out["attention.layer_norm_rms_epsilon"] = _pos_float(kv, "dflash.attention.layer_norm_rms_epsilon")
    taps = kv.get("dflash.target_layers")
    if not isinstance(taps, (list, tuple)) or not taps or min(taps) < 1:
        raise _err(f"--drafter {path.name}: dflash.target_layers is {taps!r}")
    out["target_layers"] = [int(t) - 1 for t in taps]
    h, vocab = width, len(tokens)
    if _uint(kv, "dflash.embedding_length") != h or list(kv.get("tokenizer.ggml.tokens") or ()) != list(tokens):
        raise _err(f"--drafter {path.name}: its width or vocabulary differs from the model's")
    if out["conv_kernel"] != 2 or h % out["conv_group"]:
        raise _err(f"--drafter {path.name}: the engine runs two-tap convolutions over whole groups")
    size = {"h": h, "vocab": vocab, "hd": out["attention.key_length"], "ff": out["feed_forward_length"], "two": 2,
            "q": out["attention.head_count"] * out["attention.key_length"], "rank": out["selector_rank"],
            "kv": out["attention.head_count_kv"] * out["attention.key_length"], "taps*h": len(taps) * h,
            "conv": 4 * (h // out["conv_group"])}
    want = {k: ("dflash." + v[0], v[1:]) for k, v in DRAFTER_TENSORS.items()}
    for l in range(out["block_count"]):
        want.update({f"blk.{l}.{k}": (f"dflash.blk.{l}.{v[0]}", v[1:]) for k, v in DRAFTER_LAYER.items()})
    have = {t.name: t for t in g.tensors}
    if set(have) != set(want):
        raise _err(f"--drafter {path.name}: missing or unknown tensors: {', '.join(sorted(set(have) ^ set(want))[:8])}")
    bytes_held = path.stat().st_size
    tensors = {}
    for name, (to, dims) in want.items():
        t = have[name]
        if not _shape_is(t, [size[d] for d in dims]) or (len(dims) != 2 and t.type_name != "F32"):
            raise _err(f"--drafter {path.name}: {name} is {t.type_name} {list(t.shape)}, expected {[size[d] for d in dims]}")
        if len(dims) == 2 and t.type_name not in DRAFTER_TYPES:
            raise _err(f"--drafter {path.name}: {name} is {t.type_name}, a type the engine has no drafter products for")
        if t.expected_bytes() is None or g.data_start + t.offset + t.expected_bytes() > bytes_held:
            raise _err(f"--drafter {path.name}: {name} is truncated or of an unknown type")
        tensors[to] = t
    return g, out, tensors
