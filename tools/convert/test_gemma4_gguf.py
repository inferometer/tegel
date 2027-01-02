"""Unit tests for tools/convert/gemma4_gguf.py (a llama.cpp Gemma 4 GGUF -> a gemma4 pack with the weights as stored)."""
from __future__ import annotations

import json
import math
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "convert"))

from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile  # noqa: E402
import gemma4_gguf as GG  # noqa: E402
import inkling2_gguf as IG  # noqa: E402
import model_sections as S  # noqa: E402
from test_checkpoint import needs_regex  # noqa: E402

H, INTER, FF, N_EXPERT, N_LAYERS = 256, 64, 64, 4, 2
EXPERTS = [("IQ2_XXS", "IQ4_NL"), ("Q8_0", "Q8_0")]   # (gate_up, down) a layer, as unsloth's UD files mix them


def _blocks(rng, type_name: str, n_values: int) -> bytes:
    elems, size = IG.BLOCK_GEOMETRY[type_name]
    assert n_values % elems == 0
    return rng.randint(0, 256, size=(n_values // elems, size)).astype(np.uint8).tobytes()


def write_gguf(path: pathlib.Path, moe: bool = True, freqs=None, router_scale: bool = True, more_kv=None,
               fused_qkv: bool = False) -> dict:
    """A tiny Gemma-4-shaped GGUF: a window layer, then a full layer whose keys are its values. Returns what the test
    compares against."""
    rng = np.random.RandomState(7)
    gw = GGUFWriter()
    A = "gemma4."
    gw.add("general.architecture", "gemma4")
    gw.add("general.name", "Gemma-4-Tiny")
    gw.add("general.file_type", 19, "u32")
    for k, v in (("block_count", N_LAYERS), ("context_length", 4096), ("embedding_length", H), ("feed_forward_length", FF),
                 ("attention.head_count", 2), ("attention.key_length", 512), ("attention.key_length_swa", 256),
                 ("attention.sliding_window", 1024)):
        gw.add(A + k, v, "u32")
    gw.add(A + "attention.head_count_kv", [2, 1], "array:u32")
    gw.add(A + "attention.sliding_window_pattern", [True, False], "array:bool")
    for k, v in (("rope.freq_base", 1e6), ("rope.freq_base_swa", 1e4), ("attention.layer_norm_rms_epsilon", 1e-6),
                 ("final_logit_softcapping", 30.0)):
        gw.add(A + k, v, "f32")
    # llama.cpp writes both keys into every Gemma 4 file; the 26B and the 31B have 0
    for k, v in {"embedding_length_per_layer_input": 0, "attention.shared_kv_layers": 0, **(more_kv or {})}.items():
        gw.add(A + k, v, "u32")
    if moe:
        for k, v in (("expert_count", N_EXPERT), ("expert_used_count", 2), ("expert_feed_forward_length", INTER)):
            gw.add(A + k, v, "u32")
    # SentencePiece spelling: U+2581 for a space, a byte-fallback token for every byte, two control tokens, two merges
    toks = ["<pad>"] + [f"<0x{b:02X}>" for b in range(256)] + ["a", "b", "ab", "\u2581", "\u2581a", "<|image|>"]
    gw.add("tokenizer.ggml.model", "gemma4")
    gw.add("tokenizer.ggml.tokens", toks, "array:string")
    gw.add("tokenizer.ggml.token_type", [3] + [6] * 256 + [1, 1, 1, 1, 1, 3], "array:i32")
    gw.add("tokenizer.ggml.merges", ["a b", "\u2581 a"], "array:string")
    gw.add("tokenizer.ggml.eos_token_id", 0, "u32")
    gw.add("tokenizer.chat_template", "{{ messages }}")
    made = {}

    def f32(name, shape):
        x = (rng.rand(*reversed(shape)).astype(np.float32) + 0.5)
        gw.add_raw(name, shape, "F32", x.tobytes())
        made[name] = x

    def q(name, shape, type_name="Q8_0"):
        made[name] = _blocks(rng, type_name, math.prod(shape))
        gw.add_raw(name, shape, type_name, made[name])

    q("token_embd.weight", [H, len(toks)])
    f32("output_norm.weight", [H])
    gw.add_raw("rope_freqs.weight", [256], "F32",
               np.asarray([1.0] * 64 + [1e30] * 192 if freqs is None else freqs, dtype="<f4").tobytes())
    for l in range(N_LAYERS):
        b = f"blk.{l}."
        hd, kv = (256, 2) if l == 0 else (512, 1)
        if fused_qkv and l == 0:
            q(b + "attn_qkv.weight", [H, 2 * hd + 2 * kv * hd])
        q(b + "attn_q.weight", [H, 2 * hd])
        q(b + "attn_k.weight", [H, kv * hd])
        if l == 0:
            q(b + "attn_v.weight", [H, kv * hd])
        q(b + "attn_output.weight", [2 * hd, H])
        q(b + "ffn_gate.weight", [H, FF])
        q(b + "ffn_up.weight", [H, FF])
        q(b + "ffn_down.weight", [FF, H])
        for n in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
            f32(b + n + ".weight", [H])
        f32(b + "attn_q_norm.weight", [hd])
        f32(b + "attn_k_norm.weight", [hd])
        f32(b + "layer_output_scale.weight", [1])
        if not moe:
            continue
        for n in ("post_ffw_norm_1", "post_ffw_norm_2", "pre_ffw_norm_2"):
            f32(b + n + ".weight", [H])
        gt, dt = EXPERTS[l]
        q(b + "ffn_gate_up_exps.weight", [H, 2 * INTER, N_EXPERT], gt)
        q(b + "ffn_down_exps.weight", [INTER, H, N_EXPERT], dt)
        f32(b + "ffn_down_exps.scale", [N_EXPERT])
        f32(b + "ffn_gate_inp.weight", [H, N_EXPERT])
        if router_scale:
            f32(b + "ffn_gate_inp.scale", [H])
    gw.write(path)
    return made


@needs_regex
class Gemma4Gguf(unittest.TestCase):
    def convert(self, src, out, *more):
        return subprocess.run([sys.executable, str(ROOT / "tools" / "convert" / "convert.py"), "--gguf", str(src), "--out", str(out),
                               "--workers", "1", *more], capture_output=True, text=True)

    def test_q1_0_is_refused_before_anything_is_written(self):
        """This path copies the experts as stored, and the engine has no products for Q1_0."""
        with tempfile.TemporaryDirectory() as tmp:
            src, out = pathlib.Path(tmp) / "g.gguf", pathlib.Path(tmp) / "g.basalt"
            with mock.patch.dict(globals(), EXPERTS=[("IQ2_XXS", "IQ4_NL"), ("Q1_0", "Q8_0")]):
                write_gguf(src)
            r = self.convert(src, out)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("blk.1.ffn_gate_up_exps.weight is Q1_0", r.stdout + r.stderr)
            self.assertFalse(out.exists())

    def test_moe_pack_keeps_the_stored_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, out = pathlib.Path(tmp) / "g.gguf", pathlib.Path(tmp) / "g.basalt"
            made = write_gguf(src)
            r = self.convert(src, out)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            m = ModelFile(str(out))
            meta = json.loads(m.read("meta"))
            kv = meta["gguf_kv"]
            self.assertEqual(meta["arch"], "gemma4")
            # llama.cpp's key_length is the full layers'; the pack's is the window layers'
            self.assertEqual((kv["gemma4.attention.key_length"], kv["gemma4.attention.key_length_full"]), (256, 512))
            self.assertEqual((kv["gemma4.attention.head_count_kv"], kv["gemma4.attention.head_count_kv_full"]), (2, 1))
            self.assertTrue(kv["gemma4.attention.k_eq_v"])
            self.assertEqual(kv["gemma4.rope.partial_rotary_factor"], 0.25)
            self.assertEqual(kv["gemma4.embedding_scale"], 16.0)
            self.assertEqual(kv["gemma4.image_token_id"], 262)
            self.assertEqual(kv["tokenizer.ggml.tokens"][259:262], ["ab", "\u0120", "\u0120a"])
            self.assertEqual(kv["tokenizer.ggml.merges"], ["a b", "\u0120 a"])
            # the experts: a layer after another, an expert [gate_up | down] as stored
            lines = [l.split() for l in m.read("experts.layout").decode().splitlines() if not l.startswith("#")]
            self.assertEqual([l[:3] for l in lines], [["0", "16", "20"], ["1", "8", "8"]])
            blob = m.read("experts")
            at = 0
            for l in range(N_LAYERS):
                gu, dn = made[f"blk.{l}.ffn_gate_up_exps.weight"], made[f"blk.{l}.ffn_down_exps.weight"]
                gu_eb, dn_eb = len(gu) // N_EXPERT, len(dn) // N_EXPERT
                self.assertEqual((int(lines[l][3]), int(lines[l][4])), (at, gu_eb + dn_eb))
                for e in range(N_EXPERT):
                    self.assertEqual(blob[at:at + gu_eb], gu[e * gu_eb:(e + 1) * gu_eb])
                    self.assertEqual(blob[at + gu_eb:at + gu_eb + dn_eb], dn[e * dn_eb:(e + 1) * dn_eb])
                    at += gu_eb + dn_eb
            self.assertEqual(at, len(blob))
            # the other tensors as stored; the router folded once, in float64
            t = meta["tensors"]
            base = m.sections["gguf"][0]
            with open(out, "rb") as f:
                def data(name):
                    f.seek(base + t[name]["offset"])
                    return f.read(t[name]["bytes"])
                self.assertEqual(data("blk.1.attn_q.weight"), made["blk.1.attn_q.weight"])
                self.assertEqual(data("token_embd.weight"), made["token_embd.weight"])
                self.assertEqual(t["token_embd.weight"]["type"], "Q8_0")
                self.assertEqual(data("blk.0.ffn_down_exps.scale"), made["blk.0.ffn_down_exps.scale"].tobytes())
                w = made["blk.1.ffn_gate_inp.weight"].astype(np.float64)
                s = made["blk.1.ffn_gate_inp.scale"].astype(np.float64)
                self.assertEqual(data("blk.1.ffn_gate_inp.weight"), (w * s[None, :] / 16.0).astype("<f4").tobytes())
            self.assertNotIn("blk.1.ffn_gate_inp.scale", t)
            self.assertNotIn("rope_freqs.weight", t)
            self.assertNotIn("blk.1.attn_v.weight", t)

    def test_dense_pack_has_no_experts(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, out = pathlib.Path(tmp) / "g.gguf", pathlib.Path(tmp) / "g.basalt"
            write_gguf(src, moe=False)
            r = self.convert(src, out)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            m = ModelFile(str(out))
            self.assertNotIn("experts", m.sections)
            self.assertNotIn("gemma4.expert_count", json.loads(m.read("meta"))["gguf_kv"])

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, out = pathlib.Path(tmp) / "g.gguf", pathlib.Path(tmp) / "g.basalt"
            write_gguf(src, freqs=[0.5] * 256)
            r = self.convert(src, out)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("rope_freqs.weight is not 1 for the pairs that rotate", r.stdout + r.stderr)
            write_gguf(src, router_scale=False)
            r = self.convert(src, out)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("ffn_gate_inp.scale", r.stdout + r.stderr)
            self.assertFalse(out.exists())

    def test_what_the_runtime_does_not_compute_is_refused(self):
        """A file with per-layer token inputs, with layers that share another layer's K/V, or with q, k and v in one
        matrix would convert and load (the stage reads only the tensors it names) and answer wrongly."""
        with tempfile.TemporaryDirectory() as tmp:
            src, out = pathlib.Path(tmp) / "g.gguf", pathlib.Path(tmp) / "g.basalt"
            for more, word in (({"embedding_length_per_layer_input": 256}, "embedding_length_per_layer_input = 256"),
                               ({"attention.shared_kv_layers": 1}, "attention.shared_kv_layers = 1")):
                write_gguf(src, more_kv=more)
                r = self.convert(src, out)
                self.assertNotEqual(r.returncode, 0, more)
                self.assertIn(word, r.stdout + r.stderr)
                self.assertIn("does not compute", r.stdout + r.stderr)
                self.assertFalse(out.exists())
            write_gguf(src, fused_qkv=True)
            r = self.convert(src, out)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("blk.0.attn_qkv.weight", r.stdout + r.stderr)
            self.assertFalse(out.exists())

    def test_rotating_share(self):
        self.assertEqual(GG.rotating_share(np.asarray([1.0] * 4, np.float32)), 1.0)
        self.assertEqual(GG.rotating_share(np.asarray([1.0, 1e30, 1e30, 1e30], np.float32)), 0.25)   # as llama.cpp's files have them
        for bad in ([1.0, 1e30, 1.0, 1e30], [1.0, 0.0, 0.0, 0.0], [1e30] * 4):
            with self.assertRaises(S.ConvertError):
                GG.rotating_share(np.asarray(bad, np.float32))


if __name__ == "__main__":
    unittest.main()
