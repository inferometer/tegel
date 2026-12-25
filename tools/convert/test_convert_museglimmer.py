"""Muse Glimmer 1.5 30B GGUF conversion tests (`muse-glimmer`) on a tiny synthetic dense model.

    python3 -m unittest discover -s tools/convert -p 'test_convert_museglimmer.py'

The synthetic GGUF has the real architecture's tensor names/kinds at small dims: two dense layers (sliding and global),
gated attention with projected q/k norms computed by llama.cpp into attn_q_norm (constant q_scale) and attn_k_norm
(ones), a SwiGLU FFN, a BF16 token embedding, F32 norms and mixed per-layer K/IQ/Q quant types (including Q2_0). Tested:
registration for muse-glimmer and aliases; exact preservation of every tensor's type, shape and bytes, each stored once;
the DFlash 2 drafter's GGUF beside it (--drafter); metadata normalization (muse-glimmer.* -> museglimmer.*, derived q_scale, output_multiplier,
post_norm_epsilon, vocab_size, image/video ids), sampling defaults, tokenizer pre normalization (llama4 -> museglimmer)
and template, Apache license; dry run; --verify; refusals (expert/vision/drafter tensors, bad geometry, q/k norm weights,
missing/extra/wrong-shape tensors, unsupported CLI options, a standalone DFlash GGUF)."""
from __future__ import annotations

import contextlib
import io
import json
import math
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import arch as A  # noqa: E402
import convert  # noqa: E402
import tokenizer as T  # noqa: E402
import verify_pack  # noqa: E402
from arch import museglimmer as MG  # noqa: E402
from gguf_reader import BLOCK_GEOMETRY, GGUFFile  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile  # noqa: E402

H, FF, NH, NKV, HD, L = 256, 512, 2, 1, 128, 2
Q_SCALE = 3.87
OUT_MULT = 0.1961161345243454
WINDOW, CONTEXT = 2048, 4096
TEMPLATE = "{% for m in messages %}{{ m.content }}{% endfor %}"
SOURCE_P = "muse-glimmer."
_specials = ["<|begin_of_text|>", "<|end_of_text|>", "<|eot|>", "<|image|>", "<|video|>", "<|patch|>",
             "<|image_start|>", "<|image_end|>"]
TOKENS = [T.BYTE_TO_UNICODE[b] for b in range(256)] + _specials
TOKEN_TYPES = [1] * 256 + [3] * len(_specials)
VOCAB = len(TOKENS)

# mixed quant types per layer and tensor (the real GSQ-RCO IQ3_S GGUF mixes these per layer too)
QUANT = {
    0: {"attn_q": "Q3_K", "attn_gate": "IQ3_S", "attn_k": "Q8_0", "attn_v": "Q8_0",
        "attn_output": "IQ4_XS", "ffn_gate": "Q2_K", "ffn_up": "IQ2_XS", "ffn_down": "IQ3_S"},
    1: {"attn_q": "Q4_K", "attn_gate": "Q2_0", "attn_k": "Q8_0", "attn_v": "Q8_0",
        "attn_output": "IQ2_S", "ffn_gate": "IQ1_M", "ffn_up": "Q3_K", "ffn_down": "Q4_K"},
}


def block_bytes(shape, ty):
    elems = math.prod(shape)
    be, bb = BLOCK_GEOMETRY[ty]
    assert elems % be == 0, (shape, ty)
    return elems // be * bb


class MuseGlimmerGGUFTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self._orig_export = convert.export_tokenizer

    def tearDown(self):
        convert.export_tokenizer = self._orig_export
        self.tmp.cleanup()

    # ------------------------------------------------------------------ synthetic source
    def gguf(self, path, *, arch="muse-glimmer", drop=(), extra=(), override=(), meta_patch=None, drop_meta=(),
             seed=5, license="apache-2.0", name="Tiny Muse Glimmer", sampling=True):
        src_p = "museglimmer." if arch == "museglimmer" else ("muse_glimmer." if arch == "muse_glimmer" else SOURCE_P)
        g = GGUFWriter()
        self.raw = {}
        self.meta = {}

        def meta(key, value, ty=None):
            if key in drop_meta:
                return
            if ty is None:
                ty = {bool: "bool", int: "u32", float: "f32", str: "string"}.get(type(value))
                if ty is None and isinstance(value, list) and value and isinstance(value[0], bool):
                    ty = "array:bool"
                if ty is None and isinstance(value, list) and value and isinstance(value[0], int):
                    ty = "array:i32"
                if ty is None and isinstance(value, list):
                    ty = "array:string"
            self.meta[key] = (value, ty)

        meta("general.architecture", arch)
        meta("general.name", name)
        if license is not None:
            meta("general.license", license)
        meta("general.quantized_by", "Test Quant")
        meta("general.file_type", 26)
        if sampling:
            meta("general.sampling.top_k", 64)
            meta("general.sampling.top_p", 0.95)
            meta("general.sampling.temp", 1.0)
        meta(src_p + "block_count", L)
        meta(src_p + "context_length", CONTEXT)
        meta(src_p + "embedding_length", H)
        meta(src_p + "feed_forward_length", FF)
        meta(src_p + "attention.head_count", NH)
        meta(src_p + "attention.head_count_kv", NKV)
        meta(src_p + "attention.key_length", HD)
        meta(src_p + "attention.value_length", HD)
        meta(src_p + "attention.sliding_window", WINDOW)
        meta(src_p + "attention.sliding_window_pattern", [True, False])
        meta(src_p + "attention.layer_norm_rms_epsilon", 1e-5)
        meta(src_p + "rope.freq_base", 500000.0)
        meta(src_p + "final_logit_softcapping", 20.0)
        meta(src_p + "logit_scale", OUT_MULT)
        meta("tokenizer.ggml.model", "gpt2")
        meta("tokenizer.ggml.pre", "llama4")
        meta("tokenizer.ggml.tokens", list(TOKENS), "array:string")
        meta("tokenizer.ggml.token_type", list(TOKEN_TYPES), "array:i32")
        meta("tokenizer.ggml.merges", [], "array:string")
        meta("tokenizer.ggml.bos_token_id", 256)
        meta("tokenizer.ggml.eos_token_id", 257)
        meta("tokenizer.ggml.eot_token_id", 258)
        meta("tokenizer.ggml.padding_token_id", 256)
        meta("tokenizer.ggml.add_bos_token", True)
        meta("tokenizer.chat_template", TEMPLATE)
        for k, (v, ty) in (meta_patch or {}).items():
            self.meta[k] = (v, ty)
        for k, (v, ty) in self.meta.items():
            g.add(k, v, ty)

        rng = np.random.default_rng(seed)
        overrides = {n: (shape, ty, data) for n, shape, ty, data in override}
        drops = set(drop)
        expected = {}

        def add(name, shape, ty, data):
            if name in drops:
                return
            if name in overrides:
                shape, ty, data = overrides[name]
            g.add_raw(name, shape, ty, data)
            self.raw[name] = data
            expected[name] = (shape, ty, data)

        def f32(name, shape, values=None):
            if name in drops:
                return
            if values is None:
                values = rng.standard_normal(shape).astype(np.float32) * 0.1
            else:
                values = np.asarray(values, dtype="<f4")
            add(name, list(shape), "F32", values.tobytes())

        def quant(name, shape, ty):
            if name in drops:
                return
            add(name, list(shape), ty, rng.bytes(block_bytes(shape, ty)))

        # globals
        if "token_embd.weight" not in drops:
            x = (rng.standard_normal((H, VOCAB)).astype(np.float32) * 0.1)
            add("token_embd.weight", [H, VOCAB], "BF16", (x.view(np.uint32) >> 16).astype("<u2").tobytes())
        quant("output.weight", [H, VOCAB], "IQ4_XS")
        f32("output_norm.weight", [H])
        for l in range(L):
            b = f"blk.{l}."
            f32(b + "attn_norm.weight", [H])
            f32(b + "post_attention_norm.weight", [H])
            f32(b + "ffn_norm.weight", [H])
            f32(b + "post_ffw_norm.weight", [H])
            f32(b + "attn_q_norm.weight", [HD], [Q_SCALE] * HD)
            f32(b + "attn_k_norm.weight", [HD], [1.0] * HD)
            types = QUANT[l]
            quant(b + "attn_q.weight", [H, NH * HD], types["attn_q"])
            quant(b + "attn_gate.weight", [H, NH * HD], types["attn_gate"])
            quant(b + "attn_k.weight", [H, NKV * HD], types["attn_k"])
            quant(b + "attn_v.weight", [H, NKV * HD], types["attn_v"])
            quant(b + "attn_output.weight", [NH * HD, H], types["attn_output"])
            quant(b + "ffn_gate.weight", [H, FF], types["ffn_gate"])
            quant(b + "ffn_up.weight", [H, FF], types["ffn_up"])
            quant(b + "ffn_down.weight", [FF, H], types["ffn_down"])
        for n, shape, ty, data in extra:
            add(n, shape, ty, data)
        g.write(path)
        return path, expected

    def args(self, gguf, out=None, **kw):
        d = dict(gguf=[str(gguf)], mmproj=None, out=str(out or self.t / "out.basalt"), mtp_source=None, mtp_dense=None,
                 draft_vocab=None, profile=None, profile_from=None, hc8=None, name="Tiny Muse",
                 compat_bf16=False, no_vision=False, force=False, sections_from=None, hf_dir=None, dspark=None,
                 drafter=None, dflash2=None, dfly=None, dry_run=False)
        d.update(kw)
        return type("A", (), d)()

    def build(self, **kw):
        gguf, expected = self.gguf(self.t / "tiny.gguf", **kw)
        out = self.t / "out.basalt"
        convert.convert(self.args(gguf, out))
        m = ModelFile(str(out))
        return gguf, expected, m, json.loads(m.read("meta"))

    def refused(self, needle, **kw):
        gguf, _ = self.gguf(self.t / "bad.gguf", **kw)
        out = self.t / "bad.basalt"
        out.unlink(missing_ok=True)
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf, out))
        self.assertIn(needle, str(cm.exception))
        self.assertFalse(out.exists())
        self.assertFalse(any(p.name.startswith(".bad.basalt") for p in self.t.iterdir()))

    # ------------------------------------------------------------------ successful conversion
    def test_registration_aliases(self):
        for name in ("muse-glimmer", "muse_glimmer", "museglimmer"):
            self.assertIs(A.for_architecture(name), A.for_architecture("museglimmer"))
        self.assertEqual(A.for_architecture("muse-glimmer").name, "museglimmer")

    def test_sections_metadata_and_license(self):
        gguf, expected, m, meta = self.build()
        self.assertEqual(set(m.names()), {
            "tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/token_type.json", "tokenizer/tokenizer.json",
            "tokenizer/chat_template.jinja", "gguf", "meta"})
        self.assertNotIn("experts", m.names())
        self.assertNotIn("experts.layout", m.names())
        self.assertEqual(meta["arch"], "museglimmer")
        self.assertEqual(meta["conversions"]["tensors"], [])
        self.assertIsNone(meta["mtp"])
        self.assertIsNone(meta["vision"])
        kv = meta["gguf_kv"]
        self.assertEqual(kv["general.architecture"], "museglimmer")
        self.assertFalse(any(k.startswith("muse-glimmer.") for k in kv))
        src_p = "museglimmer."
        self.assertEqual(kv[src_p + "block_count"], L)
        self.assertEqual(kv[src_p + "embedding_length"], H)
        self.assertEqual(kv[src_p + "feed_forward_length"], FF)
        self.assertEqual(kv[src_p + "attention.head_count"], NH)
        self.assertEqual(kv[src_p + "attention.head_count_kv"], NKV)
        self.assertEqual(kv[src_p + "attention.key_length"], HD)
        self.assertEqual(kv[src_p + "attention.sliding_window"], WINDOW)
        self.assertEqual(kv[src_p + "attention.sliding_window_pattern"], [True, False])
        self.assertEqual(kv[src_p + "context_length"], CONTEXT)
        self.assertAlmostEqual(kv[src_p + "attention.layer_norm_rms_epsilon"], 1e-5, places=9)
        self.assertAlmostEqual(kv[src_p + "attention.post_norm_epsilon"], 1e-8, places=15)
        self.assertAlmostEqual(kv[src_p + "attention.q_scale"], Q_SCALE, places=6)
        self.assertAlmostEqual(kv[src_p + "rope.freq_base"], 500000.0)
        self.assertAlmostEqual(kv[src_p + "output_multiplier"], OUT_MULT, places=6)
        self.assertAlmostEqual(kv[src_p + "final_logit_softcapping"], 20.0)
        self.assertEqual(kv[src_p + "vocab_size"], VOCAB)
        self.assertEqual(kv[src_p + "image_token_id"], TOKENS.index("<|image|>"))
        self.assertEqual(kv[src_p + "video_token_id"], TOKENS.index("<|video|>"))
        self.assertNotIn(src_p + "logit_scale", kv)
        self.assertEqual(kv["tokenizer.ggml.pre"], "museglimmer")
        self.assertEqual(kv["tokenizer.ggml.tokens"], TOKENS)
        self.assertEqual(kv["tokenizer.chat_template"], TEMPLATE)
        # the geometry mirrors the prefixed metadata
        self.assertEqual(meta["geometry"]["block_count"], L)
        self.assertEqual(meta["geometry"]["attention.sliding_window_pattern"], [True, False])
        self.assertEqual(meta["geometry"]["vocab_size"], VOCAB)
        self.assertEqual(meta["gguf_source"]["architecture"], "muse-glimmer")
        self.assertEqual(meta["gguf_source"]["normalized_architecture"], "museglimmer")
        # license
        self.assertEqual(meta["license"]["name"], "Apache License 2.0")
        self.assertIn("Apache License", meta["license"]["text"])
        self.assertEqual(meta["license"]["quantized_by"], "Test Quant")

    def test_mixed_types_and_bytes_preserved(self):
        gguf, expected, m, meta = self.build()
        tens = meta["tensors"]
        self.assertEqual(set(tens), set(expected))
        gg_path, gg_off, gg_size = m.at("gguf")
        with open(gg_path, "rb") as f:
            f.seek(gg_off)
            gg = f.read(gg_size)
        seen_types = set()
        for name, (shape, ty, data) in expected.items():
            t = tens[name]
            self.assertEqual(t["type"], ty, name)
            self.assertEqual(t["shape"], shape, name)
            self.assertEqual(t["bytes"], len(data), name)
            self.assertEqual(t["offset"] % 4096, 0, name)
            self.assertEqual(gg[t["offset"]:t["offset"] + len(data)], data, name)
            seen_types.add(ty)
        self.assertEqual(seen_types, {"F32", "BF16", "Q8_0", "Q2_0", "Q2_K", "Q3_K", "Q4_K", "IQ1_M", "IQ2_S",
                                      "IQ2_XS", "IQ3_S", "IQ4_XS"})
        # the per-layer type mix survives: layer 0's ffn_gate is Q2_K, layer 1's attn_gate is Q2_0
        self.assertEqual(tens["blk.0.ffn_gate.weight"]["type"], "Q2_K")
        self.assertEqual(tens["blk.1.attn_gate.weight"]["type"], "Q2_0")
        self.assertEqual(tens["blk.0.attn_q.weight"]["type"], "Q3_K")
        self.assertEqual(tens["blk.1.ffn_down.weight"]["type"], "Q4_K")

    # ------------------------------------------------------------------ the drafter
    def drafter(self, path, *, patch=None, drop=(), shapes=None, types=None):
        """A DFlash 2 GGUF of one layer for the tiny model: 2 heads, 1 KV head, two target layers. Matrices are Q4_K but for `types`."""
        rng = np.random.default_rng(11)
        kv = {"general.architecture": ("dflash", "string"), "tokenizer.ggml.tokens": (list(TOKENS), "array:string"),
              "tokenizer.ggml.mask_token_id": (261, "u32"), "dflash.target_layers": ([1, 2], "array:i32"),
              "dflash.attention.causal": (False, "bool"), "dflash.rope.freq_base": (500000.0, "f32"),
              "dflash.attention.layer_norm_rms_epsilon": (1e-5, "f32"),
              "dflash.attention.sliding_window_pattern": ([True], "array:bool")}
        for k, v in {"block_count": 1, "embedding_length": H, "feed_forward_length": FF, "attention.head_count": 2,
                     "attention.head_count_kv": 1, "attention.key_length": HD, "block_size": 16, "conv_kernel_size": 2,
                     "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16,
                     "attention.sliding_window": WINDOW}.items():
            kv["dflash." + k] = (v, "u32")
        kv.update(patch or {})
        tensors = {"fc.weight": [2 * H, H], "enc.output_norm.weight": [H], "output_norm.weight": [H],
                   "selector_hidden.weight": [H, 256], "selector_predecessor.weight": [256, VOCAB],
                   "selector_successor.weight": [256, VOCAB], "blk.0.attn_q.weight": [H, 256],
                   "blk.0.attn_k.weight": [H, 128], "blk.0.attn_v.weight": [H, 128], "blk.0.attn_output.weight": [256, H],
                   "blk.0.ffn_gate.weight": [H, FF], "blk.0.ffn_up.weight": [H, FF], "blk.0.ffn_down.weight": [FF, H],
                   "blk.0.attn_norm.weight": [H], "blk.0.ffn_norm.weight": [H], "blk.0.attn_q_norm.weight": [HD],
                   "blk.0.attn_k_norm.weight": [HD], "blk.0.attn_conv_base": [H, 2, 2], "blk.0.ffn_conv_base": [H, 2, 2],
                   "blk.0.attn_conv_proj.weight": [H, 64], "blk.0.ffn_conv_proj.weight": [H, 64]}
        tensors.update(shapes or {})
        g, held = GGUFWriter(), {}
        for k, (v, ty) in kv.items():
            if v is not None:
                g.add(k, v, ty)
        for name, shape in tensors.items():
            if name in drop:
                continue
            ty = (types or {}).get(name, "Q4_K") if len(shape) == 2 else "F32"
            data = rng.bytes(block_bytes(shape, ty) if len(shape) == 2 else 4 * math.prod(shape))
            g.add_raw(name, shape, ty, data)
            held[name] = (shape, ty, data)
        g.write(path)
        return path, held

    def test_drafter_beside_the_model(self):
        gguf, expected = self.gguf(self.t / "tiny.gguf")
        drafter, held = self.drafter(self.t / "dflash.gguf")
        out = self.t / "out.basalt"
        convert.convert(self.args(gguf, out, drafter=str(drafter)))
        m = ModelFile(str(out))
        meta = json.loads(m.read("meta"))
        gg, tens = m.read("gguf"), meta["tensors"]
        names = {k: "dflash." + v[0] for k, v in MG.DRAFTER_TENSORS.items()}
        names.update({"blk.0." + k: "dflash.blk.0." + v[0] for k, v in MG.DRAFTER_LAYER.items()})
        self.assertEqual(set(tens), set(expected) | set(names.values()))
        for name, (shape, ty, data) in held.items():
            t = tens[names[name]]
            self.assertEqual((t["type"], t["shape"]), (ty, shape), name)
            self.assertEqual(gg[t["offset"]:t["offset"] + t["bytes"]], data, name)
        kv = meta["gguf_kv"]
        self.assertFalse([k for k in kv if k.startswith("dflash.")])
        self.assertEqual(kv["general.architecture"], "museglimmer")
        self.assertEqual(kv["museglimmer.dflash.target_layers"], [0, 1])
        self.assertEqual(kv["museglimmer.dflash.mask_token_id"], 261)
        self.assertEqual(kv["museglimmer.dflash.conv_group"], 16)
        self.assertEqual(kv["museglimmer.dflash.attention.head_count_kv"], 1)
        self.assertEqual(kv["museglimmer.dflash.sliding_window"], WINDOW)
        self.assertEqual([s["path"] for s in meta["sources"]], ["tiny.gguf", "dflash.gguf"])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(verify_pack.verify(str(out), str(gguf), workers=2, drafter=str(drafter)))
            self.assertFalse(verify_pack.verify(str(out), str(gguf), workers=2))

    def test_drafter_with_bf16_selector_and_convolutions(self):
        gguf, _ = self.gguf(self.t / "tiny.gguf")
        wide = [k for k in MG.DRAFTER_TENSORS if k.startswith("selector")] + ["blk.0.attn_conv_proj.weight", "blk.0.ffn_conv_proj.weight"]
        for ty in ("BF16", "Q8_0"):
            drafter, held = self.drafter(self.t / f"dflash-{ty}.gguf", types=dict.fromkeys(wide, ty))
            out = self.t / f"out-{ty}.basalt"
            convert.convert(self.args(gguf, out, drafter=str(drafter)))
            m = ModelFile(str(out))
            tens, gg = json.loads(m.read("meta"))["tensors"], m.read("gguf")
            for name, to in (("selector_predecessor.weight", "dflash.selector.pred"), ("blk.0.ffn_conv_proj.weight", "dflash.blk.0.ffn_conv.weight")):
                t = tens[to]
                self.assertEqual(t["type"], ty)
                self.assertEqual(gg[t["offset"]:t["offset"] + t["bytes"]], held[name][2])

    def test_refuses_a_drafter_that_does_not_fit(self):
        gguf, _ = self.gguf(self.t / "tiny.gguf")
        for needle, kw in (
            ("not dflash", dict(patch={"general.architecture": ("qwen3", "string")})),
            ("width or vocabulary", dict(patch={"dflash.embedding_length": (512, "u32")})),
            ("width or vocabulary", dict(patch={"tokenizer.ggml.tokens": (TOKENS[:-1], "array:string")})),
            ("target_layers", dict(patch={"dflash.target_layers": ([0, 1], "array:i32")})),
            ("two-tap", dict(patch={"dflash.conv_kernel_size": (3, "u32")})),
            ("non-causal", dict(patch={"dflash.attention.causal": (True, "bool")})),
            ("mask_token_id", dict(patch={"tokenizer.ggml.mask_token_id": (None, "u32")})),
            ("blk.0.attn_k.weight", dict(drop=("blk.0.attn_k.weight",))),
            ("fc.weight", dict(shapes={"fc.weight": [H, H]})),
            ("selector_successor.weight is F8_E4M3_RAW", dict(types={"selector_successor.weight": "F8_E4M3_RAW"})),
        ):
            drafter, _ = self.drafter(self.t / "bad-dflash.gguf", **kw)
            with self.assertRaises(SystemExit) as cm:
                convert.convert(self.args(gguf, self.t / "bad.basalt", drafter=str(drafter)))
            self.assertIn(needle, str(cm.exception))
            self.assertFalse((self.t / "bad.basalt").exists())

    def test_metadata_aliases_normalized(self):
        # source spelled muse_glimmer and museglimmer both normalize to museglimmer
        for arch in ("muse_glimmer", "museglimmer"):
            gguf, _ = self.gguf(self.t / f"src-{arch}.gguf", arch=arch)
            out = self.t / f"out-{arch}.basalt"
            convert.convert(self.args(gguf, out))
            meta = json.loads(ModelFile(str(out)).read("meta"))
            self.assertEqual(meta["arch"], "museglimmer")
            self.assertEqual(meta["gguf_kv"]["general.architecture"], "museglimmer")
            self.assertEqual(meta["gguf_kv"]["museglimmer.block_count"], L)
            self.assertTrue(verify_pack.verify(str(out), str(gguf), workers=2))

    def test_sampling_defaults_when_absent(self):
        gguf, _ = self.gguf(self.t / "nosamp.gguf", sampling=False)
        out = self.t / "nosamp.basalt"
        convert.convert(self.args(gguf, out))
        kv = json.loads(ModelFile(str(out)).read("meta"))["gguf_kv"]
        self.assertEqual(kv["general.sampling.temp"], 1.0)
        self.assertEqual(kv["general.sampling.top_p"], 0.95)
        self.assertEqual(kv["general.sampling.top_k"], 64)

    def test_tokenizer_sections_and_pretokenizer_alias(self):
        gguf, _ = self.gguf(self.t / "tok.gguf")
        self.assertEqual(T.pre_name({"general.architecture": "muse-glimmer", "tokenizer.ggml.pre": "llama4"}),
                         "museglimmer")
        self.assertEqual(T.pre_name({"general.architecture": "museglimmer", "tokenizer.ggml.pre": "gpt-4o"}),
                         "museglimmer")
        tk = T.Tokenizer.from_gguf(gguf)
        self.assertEqual(tk.pre, "museglimmer")
        self.assertTrue(tk.ignore_merges)
        text = "Hello, world! 123"
        self.assertEqual(tk.decode(tk.encode(text)), text)
        out = self.t / "tok.basalt"
        convert.convert(self.args(gguf, out))
        m = ModelFile(str(out))
        cfg = json.loads(m.read("tokenizer/tokenizer.json"))
        self.assertEqual(cfg["pre"], "museglimmer")
        self.assertEqual(cfg["vocab_size"], VOCAB)
        self.assertEqual(cfg["pre_patterns"], T.INKLING2_PATTERNS)
        self.assertEqual(json.loads(m.read("tokenizer/vocab.json"))["<|image|>"], TOKENS.index("<|image|>"))
        self.assertEqual(m.read("tokenizer/chat_template.jinja").decode(), TEMPLATE)
        self.assertEqual(json.loads(m.read("tokenizer/token_type.json")), TOKEN_TYPES)

    def test_license_variants(self):
        arch = A.for_architecture("muse-glimmer")
        lic = arch.license({"general.license": "apache-2.0", "museglimmer.block_count": 52,
                            "museglimmer.embedding_length": 6656})
        self.assertEqual(lic["name"], "Apache License 2.0")
        self.assertIn("Apache License", lic["text"])
        lic = arch.license({"museglimmer.block_count": 52, "museglimmer.embedding_length": 6656})
        self.assertEqual(lic["name"], "Apache License 2.0")
        lic = arch.license({"general.license": "custom-license", "museglimmer.block_count": 2,
                            "museglimmer.embedding_length": 256})
        self.assertEqual(lic["name"], "custom-license")
        self.assertNotIn("text", lic)

    def test_dry_run(self):
        gguf, _ = self.gguf(self.t / "dry.gguf")
        out = self.t / "dry.basalt"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            convert.convert(self.args(gguf, out, dry_run=True))
        self.assertFalse(out.exists())
        self.assertFalse(any(p.name.startswith(".dry.basalt") for p in self.t.iterdir()))
        planned = {m.group(1): int(m.group(3)) for m in re.finditer(r"^ {9}(\S+) +(\d+) +(\d+)$", buf.getvalue(), re.M)}
        self.assertNotIn("dense", planned)
        self.assertIn("gguf", planned)
        self.assertNotIn("experts", planned)
        convert.convert(self.args(gguf, out))
        m = ModelFile(str(out))
        for name, size in planned.items():
            self.assertEqual(m.section(name)[1], size, name)

    def test_verify_and_flipped_byte(self):
        gguf, _, m, meta = self.build()
        out = self.t / "out.basalt"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertTrue(verify_pack.verify(str(out), str(gguf), workers=2))
        bad = self.t / "bad-verify.basalt"
        bad.write_bytes(out.read_bytes())
        t = meta["tensors"]["blk.1.attn_gate.weight"]
        _, off, _ = ModelFile(str(bad)).at("gguf")
        with open(bad, "r+b") as f:
            f.seek(off + t["offset"] + t["bytes"] // 2)
            v = f.read(1)[0]
            f.seek(-1, 1)
            f.write(bytes([v ^ 1]))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(verify_pack.verify(str(bad), str(gguf), workers=2))

    def test_cli_verify(self):
        gguf, _, m, meta = self.build()
        out = self.t / "out.basalt"
        import subprocess
        r = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"),
                            "--verify", str(out), "--gguf", str(gguf)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("verify: OK", r.stdout)

    # ------------------------------------------------------------------ refusals
    def test_refuses_missing_extra_and_bad_shape_tensors(self):
        self.refused("blk.0.ffn_up.weight", drop=("blk.0.ffn_up.weight",))
        self.refused("blk.0.weird.weight", extra=(
            ("blk.0.weird.weight", [H, 32], "Q8_0", b"\0" * block_bytes([H, 32], "Q8_0")),))
        self.refused("blk.0.ffn_gate.weight", override=(
            ("blk.0.ffn_gate.weight", [H, FF + 1], "Q8_0", b"\0" * block_bytes([H, FF + 1], "Q8_0")),))
        # a quantized norm weight is refused (norms must be float)
        self.refused("attn_norm.weight", override=(
            ("blk.0.attn_norm.weight", [H], "Q8_0", b"\0" * block_bytes([H], "Q8_0")),))
        # a tokenizer model other than gpt2 is refused
        self.refused("tokenizer.ggml.model", meta_patch={"tokenizer.ggml.model": ("llama", "string")})
        # a token_type array of the wrong length is refused
        self.refused("token_type", meta_patch={"tokenizer.ggml.token_type": ([1] * (VOCAB - 1), "array:i32")})

    def test_refuses_experts_and_vision_drafter_tensors(self):
        exps = ("blk.0.ffn_gate_exps.weight", [H, FF, 2], "Q8_0", b"\0" * block_bytes([H, FF, 2], "Q8_0"))
        gguf, _ = self.gguf(self.t / "exps.gguf", extra=(exps,))
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf, self.t / "exps.basalt"))
        self.assertIn("dense model", str(cm.exception))
        self.assertFalse((self.t / "exps.basalt").exists())
        vis = ("v.patch_embd", [16, 16], "BF16", b"\0" * 512)
        self.refused("vision or drafter", extra=(vis,))
        df = ("dflash.fc.0.weight", [16, 16], "Q8_0", b"\0" * block_bytes([16, 16], "Q8_0"))
        self.refused("vision or drafter", extra=(df,))

    def test_refuses_bad_metadata_and_norms(self):
        self.refused("positive museglimmer.block_count", drop_meta=("muse-glimmer.block_count",))
        self.refused("head_dim 128", meta_patch={"muse-glimmer.attention.key_length": (64, "u32")})
        self.refused("multiples of 256", meta_patch={"muse-glimmer.embedding_length": (200, "u32")})
        self.refused("sliding_window_pattern", meta_patch={"muse-glimmer.attention.sliding_window_pattern": ([True], "array:bool")})
        self.refused("sliding_window_pattern", meta_patch={"muse-glimmer.attention.sliding_window_pattern": ([True, 2], "array:i32")})
        self.refused("tokenizer.ggml.tokens", drop_meta=("tokenizer.ggml.tokens",))
        self.refused("tokenizer.ggml.pre", meta_patch={"tokenizer.ggml.pre": ("weird", "string")})
        self.refused("chat_template", drop_meta=("tokenizer.chat_template",))
        # q_scale must be a positive constant across layer q_norm weights
        self.refused("constant positive q_scale", override=(
            ("blk.0.attn_q_norm.weight", [HD], "F32", np.arange(HD, dtype="<f4").tobytes()),))
        self.refused("differs from layer 0", override=(
            ("blk.1.attn_q_norm.weight", [HD], "F32", np.array([4.0] * HD, dtype="<f4").tobytes()),))
        self.refused("all ones", override=(
            ("blk.0.attn_k_norm.weight", [HD], "F32", np.array([2.0] * HD, dtype="<f4").tobytes()),))
        # missing q/k norm tensor
        self.refused("attn_q_norm.weight", drop=("blk.1.attn_q_norm.weight",))
        # tokenizer without <|image|>
        toks = [t for t in TOKENS if t != "<|image|>"]
        types = TOKEN_TYPES[:TOKENS.index("<|image|>")] + TOKEN_TYPES[TOKENS.index("<|image|>") + 1:]
        self.refused("<|image|>", meta_patch={
            "tokenizer.ggml.tokens": (toks, "array:string"),
            "tokenizer.ggml.token_type": (types, "array:i32"),
        })

    def test_refuses_unsupported_cli_options(self):
        gguf, _ = self.gguf(self.t / "opts.gguf")
        out = self.t / "opts.basalt"
        for kw, needle in (
            (dict(drafter=str(self.t / "none.gguf")), "--drafter"),
            (dict(dflash2=str(self.t / "dflash.gguf")), "--dflash2"),
            (dict(dfly=str(self.t / "dfly.bin")), "--dfly"),
            (dict(dspark=str(self.t / "dspark.gguf")), "--dspark"),
            (dict(mmproj=str(self.t / "mmproj.gguf")), "--mmproj"),
            (dict(sections_from=str(self.t / "base.basalt")), "--sections-from"),
            (dict(mtp_source=str(self.t / "mtp")), "--mtp-source"),
            (dict(mtp_dense=str(self.t / "mtp.bin")), "--mtp-dense"),
            (dict(draft_vocab=str(self.t / "dv.bin")), "--draft-vocab"),
        ):
            with self.assertRaises(SystemExit) as cm:
                convert.convert(self.args(gguf, out, **kw))
            self.assertIn(needle, str(cm.exception))
            self.assertFalse(out.exists())

    def test_refuses_standalone_dflash_gguf_cli(self):
        df = self.t / "dflash.gguf"
        g = GGUFWriter()
        g.add("general.architecture", "dflash", "string")
        g.write(df)
        out = self.t / "df.basalt"
        argv = ["convert.py", "--gguf", str(df), "--out", str(out), "--name", "x"]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit) as cm:
                convert.main()
        self.assertNotEqual(cm.exception.code, 0)
        self.assertIn("dflash", err.getvalue().lower())
        self.assertFalse(out.exists())

    def test_compat_bf16_is_a_noop_preserving_bytes(self):
        gguf, _ = self.gguf(self.t / "compat.gguf")
        out = self.t / "compat.basalt"
        convert.convert(self.args(gguf, out, compat_bf16=True))
        meta = json.loads(ModelFile(str(out)).read("meta"))
        self.assertTrue(meta["conversions"]["compat_bf16"])
        self.assertEqual(meta["conversions"]["tensors"], [])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(verify_pack.verify(str(out), str(gguf), workers=2))


if __name__ == "__main__":
    unittest.main()
