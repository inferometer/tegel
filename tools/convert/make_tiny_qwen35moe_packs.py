#!/usr/bin/env python3
"""Three tiny synthetic packs for tests/models/qwen35/oldgpu_moe_test.cpp, which runs the old cards' runtime of the
routed-expert variant (qwen35moe) on them. make_tiny_qwen35_pack.py's sizes: a GDN layer and an attention layer of width
256, random weights from a fixed seed; context 8192, so that the K/V has to grow.

  dense.basalt   the dense model (qwen35): each layer's FFN one SwiGLU MLP in Q8_0
  same.basalt    the routed variant with the same tensors, where every one of a layer's 8 experts is that MLP and the shared
                 expert's down rows are next to nothing: its output is the dense model's, up to the rounding of two weights
                 that add up to 1
  moe.basalt     the routed variant with 64 different experts a layer (2 used), a shared expert, and the next-token layer
                 with experts of its own

Usage: python3 tools/convert/make_tiny_qwen35moe_packs.py DIR
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import convert  # noqa: E402
import ggufq  # noqa: E402
import make_tiny_qwen35_pack as T  # noqa: E402
import model_sections as S  # noqa: E402
import verify_pack  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402

H, FF = T.N_EMBD, T.N_FF
USED = 2
N_EXPERTS = {"dense": 0, "same": 8, "moe": 64}   # 64: enough bytes that a card kept nearly full cannot hold them all
CONTEXT = 8192
SEED = 20261229


def _meta(g, arch, blocks, nextn, n_expert):
    p = arch + "."
    g.add("general.architecture", arch, "string")
    g.add("general.name", "Tiny-" + arch, "string")
    g.add("general.license", "apache-2.0", "string")
    for key, v in (("block_count", blocks), ("context_length", CONTEXT), ("embedding_length", H),
                   ("attention.head_count", T.N_HEAD), ("attention.head_count_kv", T.N_KV),
                   ("attention.key_length", T.HEAD_DIM), ("attention.value_length", T.HEAD_DIM),
                   ("rope.dimension_count", T.ROPE_DIM), ("ssm.conv_kernel", T.GDN_CONV), ("ssm.state_size", T.GDN_STATE),
                   ("ssm.group_count", T.GDN_K_HEADS), ("ssm.time_step_rank", T.GDN_V_HEADS),
                   ("ssm.inner_size", T.GDN_INNER), ("full_attention_interval", T.FULL_ATTENTION_INTERVAL),
                   ("nextn_predict_layers", nextn)):
        g.add(p + key, v, "u32")
    if arch == "qwen35":
        g.add(p + "feed_forward_length", FF, "u32")
    else:
        for key, v in (("expert_count", n_expert), ("expert_used_count", USED), ("expert_feed_forward_length", FF),
                       ("expert_shared_feed_forward_length", FF)):
            g.add(p + key, v, "u32")
    g.add(p + "attention.layer_norm_rms_epsilon", T.RMS_EPS, "f32")
    g.add(p + "rope.dimension_sections", list(T.ROPE_SECTIONS), "array:u32")
    g.add(p + "rope.freq_base", T.ROPE_THETA, "f32")
    g.add("tokenizer.ggml.model", "gpt2", "string")
    g.add("tokenizer.ggml.pre", "qwen35", "string")
    g.add("tokenizer.ggml.tokens", list(T.TOKENS), "array:string")
    g.add("tokenizer.ggml.token_type", [1] * 256 + [3] * len(T.SPECIAL_TOKENS), "array:i32")
    g.add("tokenizer.ggml.merges", [], "array:string")
    g.add("tokenizer.ggml.bos_token_id", 256, "u32")
    g.add("tokenizer.ggml.eos_token_id", 258, "u32")
    g.add("tokenizer.chat_template", T.CHAT_TEMPLATE, "string")


def _q8_bytes(rng, cols, rows, scale=1.0):
    return S.q8_0((rng.standard_normal(rows * cols) * (scale / np.sqrt(cols))).astype(np.float32))


def _bf16_as_f32(rng, n, scale):
    """FP32 values that BF16 holds, as the GGUFs of a BF16 checkpoint have their routers."""
    u = ggufq.quantize((rng.standard_normal(n) * scale).astype(np.float32), ggufq.GGMLQuantizationType.BF16)
    return (np.asarray(u).view("<u2").astype(np.uint32) << 16).view("<f4").tobytes()


def build_gguf(path: Path, kind: str) -> Path:
    """`kind`: dense, same or moe. The tensors all three share come from the same draws, in the same order."""
    moe = kind != "dense"
    n_expert = N_EXPERTS[kind]
    rng = np.random.default_rng(SEED)
    own = np.random.default_rng(SEED + 1)        # what only the routed variants have
    g = GGUFWriter()
    _meta(g, "qwen35moe" if moe else "qwen35", T.N_LAYERS + (1 if kind == "moe" else 0), 1 if kind == "moe" else 0, n_expert)
    T._bf16("token_embd.weight", g, rng, [H, T.N_VOCAB], 0.08)
    T._f32("output_norm.weight", g, rng, [H], near=1.0)
    T._q8("output.weight", g, rng, [H, T.N_VOCAB])

    def ffn(p, r):
        mlp = [_q8_bytes(r, H, FF), _q8_bytes(r, H, FF), _q8_bytes(r, FF, H)]      # gate, up, down
        shapes = ([H, FF], [H, FF], [FF, H])
        if not moe:
            for role, shape, data in zip(("gate", "up", "down"), shapes, mlp):
                g.add_raw(f"{p}ffn_{role}.weight", shape, "Q8_0", data)
            return
        for i, (role, shape) in enumerate(zip(("gate", "up", "down"), shapes)):
            cols, rows = shape
            experts = mlp[i] * n_expert if kind == "same" else b"".join(_q8_bytes(own, cols, rows) for _ in range(n_expert))
            g.add_raw(f"{p}ffn_{role}_exps.weight", shape + [n_expert], "Q8_0", experts)
            scale = 1e-12 if kind == "same" and role == "down" else 1.0
            g.add_raw(f"{p}ffn_{role}_shexp.weight", shape, "Q8_0", _q8_bytes(own, cols, rows, scale))
        g.add_raw(p + "ffn_gate_inp.weight", [H, n_expert], "F32", _bf16_as_f32(own, H * n_expert, 1.0 / np.sqrt(H)))
        g.add_raw(p + "ffn_gate_inp_shexp.weight", [H], "F32", _bf16_as_f32(own, H, 1.0 / np.sqrt(H)))

    def attention(p, r):
        T._q8(p + "attn_q.weight", g, r, [H, 2 * T.AQ])
        T._q8(p + "attn_k.weight", g, r, [H, T.KV])
        T._q8(p + "attn_v.weight", g, r, [H, T.KV])
        T._q8(p + "attn_output.weight", g, r, [T.AQ, H])
        T._f32(p + "attn_q_norm.weight", g, r, [T.HEAD_DIM], near=1.0)
        T._f32(p + "attn_k_norm.weight", g, r, [T.HEAD_DIM], near=1.0)

    p = "blk.0."
    T._f32(p + "attn_norm.weight", g, rng, [H], near=1.0)
    T._f32(p + "post_attention_norm.weight", g, rng, [H], near=1.0)
    T._q8(p + "attn_qkv.weight", g, rng, [H, T.GDN_C])
    T._q8(p + "attn_gate.weight", g, rng, [H, T.GDN_VD])
    T._q8(p + "ssm_out.weight", g, rng, [T.GDN_VD, H])
    T._bf16(p + "ssm_alpha.weight", g, rng, [H, T.GDN_V_HEADS], 0.5 / np.sqrt(H))
    T._bf16(p + "ssm_beta.weight", g, rng, [H, T.GDN_V_HEADS], 0.5 / np.sqrt(H))
    T._f32(p + "ssm_a", g, rng, [T.GDN_V_HEADS], raw=-(0.05 + 0.10 * rng.random(T.GDN_V_HEADS)))
    T._f32(p + "ssm_dt.bias", g, rng, [T.GDN_V_HEADS], scale=0.1)
    T._f32(p + "ssm_conv1d.weight", g, rng, [T.GDN_CONV, T.GDN_C], scale=0.1)
    T._f32(p + "ssm_norm.weight", g, rng, [T.GDN_STATE], near=1.0)
    ffn(p, rng)
    p = "blk.1."
    T._f32(p + "attn_norm.weight", g, rng, [H], near=1.0)
    T._f32(p + "post_attention_norm.weight", g, rng, [H], near=1.0)
    attention(p, rng)
    ffn(p, rng)
    if kind == "moe":                           # the next-token layer
        p = f"blk.{T.N_LAYERS}."
        T._q8(p + "nextn.eh_proj.weight", g, own, [2 * H, H])
        for s in ("nextn.enorm.weight", "nextn.hnorm.weight", "nextn.shared_head_norm.weight", "attn_norm.weight",
                  "post_attention_norm.weight"):
            T._f32(p + s, g, own, [H], near=1.0)
        attention(p, own)
        ffn(p, own)
    return g.write(path)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__)
        return 2
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    for kind in ("dense", "same", "moe"):
        gguf, pack = out / f"{kind}.gguf", out / f"{kind}.basalt"
        build_gguf(gguf, kind)
        convert.convert(SimpleNamespace(
            gguf=[str(gguf)], mmproj=None, out=str(pack), mtp_source=None, mtp_dense=None, draft_vocab=None,
            name="Tiny " + kind, compat_bf16=False, preserve_dense_quants=True, no_vision=True, force=True,
            sections_from=None, dry_run=False, workers=2, hf_dir=None, dspark=None, dfly=None, dmtp=None, drafter=None))
        if not verify_pack.verify(str(pack), str(gguf), workers=2):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
