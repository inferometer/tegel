"""A tiny synthetic lfm3 GGUF converted end to end: every tensor keeps its type and bytes, the leading rotary pairs come from
rope_freqs.weight, the DFlash 2 drafter lies beside the model (--drafter), and what the converter refuses."""
import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import convert  # noqa: E402
import tokenizer as T  # noqa: E402
import verify_pack  # noqa: E402
from arch import museglimmer as MG  # noqa: E402
from arch.lfm3 import full_pairs  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile  # noqa: E402
from model_sections import ConvertError  # noqa: E402

P = "lfm3."
H, FF, HD, HEADS, KV, TAPS = 256, 256, 128, 4, 1, 7
KV_HEADS, SLIDING = [0, KV, KV], [False, False, True]     # a convolution, full attention, a sliding window
SPECIAL = ["<|startoftext|>", "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|mask|>"]
TOKENS = [T.BYTE_TO_UNICODE[b] for b in range(256)] + SPECIAL
MASK = len(TOKENS) - 1
TEMPLATE = "{{ bos_token }}{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"
ROW_BYTES = {"Q4_0": (32, 18), "Q8_0": (32, 34), "Q6_K": (256, 210), "F32": (1, 4)}


def nbytes(shape, ty):
    n, (values, size) = math.prod(shape), ROW_BYTES[ty]
    assert shape[0] % values == 0
    return n // values * size


class Lfm3GGUFTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, path, kv, tensors, seed, data=None):
        rng, g, held = np.random.default_rng(seed), GGUFWriter(), {}
        for k, (v, ty) in kv.items():
            if v is not None:
                g.add(k, v, ty)
        for name, (shape, ty) in tensors.items():
            raw = (data or {}).get(name) or rng.bytes(nbytes(shape, ty))
            g.add_raw(name, shape, ty, raw)
            held[name] = (shape, ty, raw)
        g.write(path)
        return path, held

    def gguf(self, path, *, patch=None, shapes=None, drop=(), turning=32):
        kv = {"general.architecture": ("lfm3", "string"), "general.name": ("Tiny LFM3", "string"), "general.license": ("other", "string"),
              "general.license.name": ("lfm1.0", "string"), "tokenizer.ggml.model": ("gpt2", "string"), "tokenizer.ggml.pre": ("lfm2", "string"),
              "tokenizer.ggml.tokens": (list(TOKENS), "array:string"), "tokenizer.ggml.merges": ([], "array:string"),
              "tokenizer.ggml.token_type": ([1] * 256 + [3] * len(SPECIAL), "array:i32"), "tokenizer.ggml.bos_token_id": (256, "u32"),
              "tokenizer.ggml.eos_token_id": (258, "u32"), "tokenizer.chat_template": (TEMPLATE, "string"),
              P + "attention.head_count_kv": (KV_HEADS, "array:i32"), P + "attention.sliding_window_pattern": (SLIDING, "array:bool"),
              P + "attention.layer_norm_rms_epsilon": (1e-5, "f32"), P + "rope.freq_base": (1e6, "f32"), P + "rope.freq_base_swa": (1e4, "f32")}
        for k, v in {"block_count": len(KV_HEADS), "context_length": 4096, "embedding_length": H, "feed_forward_length": FF, "attention.head_count": HEADS,
                     "attention.key_length": HD, "attention.value_length": HD, "rope.dimension_count": HD, "attention.sliding_window": 16,
                     "shortconv.l_cache": TAPS}.items():
            kv[P + k] = (v, "u32")
        kv.update(patch or {})
        tensors = {"token_embd.weight": ([H, len(TOKENS)], "Q6_K"), "output_norm.weight": ([H], "F32"), "rope_freqs.weight": ([HD // 2], "F32")}
        for l, heads in enumerate(KV_HEADS):
            b = f"blk.{l}."
            for n in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
                tensors[b + n + ".weight"] = ([H], "F32")
            for n, shape in (("ffn_gate", [H, FF]), ("ffn_up", [H, FF]), ("ffn_down", [FF, H])):
                tensors[b + n + ".weight"] = (shape, "Q4_0")
            if heads == 0:
                tensors.update({b + "shortconv.in_proj.weight": ([H, 3 * H], "Q4_0"), b + "shortconv.out_proj.weight": ([H, H], "Q4_0"),
                                b + "shortconv.conv.weight": ([TAPS, H], "F32")})
            else:
                tensors.update({b + "attn_q.weight": ([H, HEADS * HD], "Q4_0"), b + "attn_k.weight": ([H, heads * HD], "Q4_0"),
                                b + "attn_v.weight": ([H, heads * HD], "Q4_0"), b + "attn_gate.weight": ([H, HEADS], "Q4_0"),
                                b + "attn_output.weight": ([HEADS * HD, H], "Q4_0"), b + "attn_q_norm.weight": ([HD], "F32"),
                                b + "attn_k_norm.weight": ([HD], "F32")})
        tensors.update(shapes or {})
        freqs = np.array([1.0] * turning + [1e30] * (HD // 2 - turning), "<f4").tobytes()
        return self.write(path, kv, {n: t for n, t in tensors.items() if n not in drop}, 5, {"rope_freqs.weight": freqs})

    def drafter(self, path, *, patch=None, drop=()):
        kv = {"general.architecture": ("dflash", "string"), "tokenizer.ggml.tokens": (list(TOKENS), "array:string"),
              "tokenizer.ggml.mask_token_id": (MASK, "u32"), "dflash.target_layers": ([1, 3], "array:i32"), "dflash.attention.causal": (False, "bool"),
              "dflash.rope.freq_base": (1e6, "f32"), "dflash.attention.layer_norm_rms_epsilon": (1e-5, "f32")}
        for k, v in {"block_count": 1, "embedding_length": H, "feed_forward_length": FF, "attention.head_count": 4, "attention.head_count_kv": 1,
                     "attention.key_length": HD, "block_size": 16, "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256,
                     "selector_top_k": 16}.items():
            kv["dflash." + k] = (v, "u32")
        kv.update(patch or {})
        q, wide = "Q4_0", "Q8_0"
        tensors = {"fc.weight": ([2 * H, H], q), "enc.output_norm.weight": ([H], "F32"), "output_norm.weight": ([H], "F32"),
                   "selector_hidden.weight": ([H, 256], q), "selector_predecessor.weight": ([256, len(TOKENS)], wide),
                   "selector_successor.weight": ([256, len(TOKENS)], wide), "blk.0.attn_q.weight": ([H, 4 * HD], q), "blk.0.attn_k.weight": ([H, HD], q),
                   "blk.0.attn_v.weight": ([H, HD], q), "blk.0.attn_output.weight": ([4 * HD, H], q), "blk.0.ffn_gate.weight": ([H, FF], q),
                   "blk.0.ffn_up.weight": ([H, FF], q), "blk.0.ffn_down.weight": ([FF, H], q), "blk.0.attn_norm.weight": ([H], "F32"),
                   "blk.0.ffn_norm.weight": ([H], "F32"), "blk.0.attn_q_norm.weight": ([HD], "F32"), "blk.0.attn_k_norm.weight": ([HD], "F32"),
                   "blk.0.attn_conv_base": ([H, 2, 2], "F32"), "blk.0.ffn_conv_base": ([H, 2, 2], "F32"),
                   "blk.0.attn_conv_proj.weight": ([H, 4 * (H // 16)], q), "blk.0.ffn_conv_proj.weight": ([H, 4 * (H // 16)], q)}
        return self.write(path, kv, {n: t for n, t in tensors.items() if n not in drop}, 11)

    def args(self, gguf, out, **kw):
        d = dict(gguf=[str(gguf)], mmproj=None, out=str(out), mtp_source=None, mtp_dense=None, draft_vocab=None, profile=None, profile_from=None,
                 hc8=None, name="Tiny", compat_bf16=False, no_vision=False, force=False, sections_from=None, hf_dir=None, dspark=None,
                 drafter=None, dflash2=None, dfly=None, dry_run=False)
        d.update(kw)
        return type("A", (), d)()

    def refused(self, needle, drafter=None, **kw):
        gguf, _ = self.gguf(self.t / "bad.gguf", **kw)
        out = self.t / "bad.basalt"
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf, out, drafter=drafter and str(drafter)))
        self.assertIn(needle, str(cm.exception))
        self.assertFalse(out.exists())

    def test_every_tensor_keeps_its_bytes(self):
        gguf, held = self.gguf(self.t / "tiny.gguf")
        out = self.t / "out.basalt"
        convert.convert(self.args(gguf, out))
        m = ModelFile(str(out))
        meta, raw = json.loads(m.read("meta")), m.read("gguf")
        self.assertEqual(meta["arch"], "lfm3")
        self.assertEqual(set(meta["tensors"]), set(held))
        for name, (shape, ty, data) in held.items():
            t = meta["tensors"][name]
            self.assertEqual((t["type"], t["shape"]), (ty, shape), name)
            self.assertEqual(raw[t["offset"]:t["offset"] + t["bytes"]], data, name)
        self.assertEqual(meta["gguf_kv"]["lfm3.rope.full_pairs"], 32)
        self.assertTrue(meta["license"]["text"].startswith("LFM Open License v1.0"))
        self.assertTrue(T.Tokenizer(TOKENS, [], None, "lfm2").ignore_merges)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(verify_pack.verify(str(out), str(gguf), workers=2))

    def test_the_drafter_lies_beside_the_model(self):
        gguf, held = self.gguf(self.t / "tiny.gguf")
        drafter, draft = self.drafter(self.t / "dflash.gguf")
        out = self.t / "out.basalt"
        convert.convert(self.args(gguf, out, drafter=str(drafter)))
        m = ModelFile(str(out))
        meta, raw = json.loads(m.read("meta")), m.read("gguf")
        names = {k: "dflash." + v[0] for k, v in MG.DRAFTER_TENSORS.items()} | {"blk.0." + k: "dflash.blk.0." + v[0] for k, v in MG.DRAFTER_LAYER.items()}
        self.assertEqual(set(meta["tensors"]), set(held) | set(names.values()))
        for name, (shape, ty, data) in draft.items():
            t = meta["tensors"][names[name]]
            self.assertEqual((t["type"], raw[t["offset"]:t["offset"] + t["bytes"]]), (ty, data), name)
        kv = meta["gguf_kv"]
        self.assertEqual(kv["general.architecture"], "lfm3")
        self.assertEqual((kv["lfm3.dflash.target_layers"], kv["lfm3.dflash.mask_token_id"], kv["lfm3.dflash.block_size"]), ([0, 2], MASK, 16))

    def test_full_pairs(self):
        self.assertEqual(full_pairs([1.0] * 32 + [1e30] * 32), 32)
        self.assertEqual(full_pairs([1.0] * 64), 64)
        for factors in ([1e30] * 64, [1.0] * 8 + [2.0] * 56, [1e30] + [1.0] * 63):
            with self.assertRaises(ConvertError):
                full_pairs(factors)

    def test_refusals(self):
        self.refused("tokenizer.ggml.pre", patch={"tokenizer.ggml.pre": ("qwen2", "string")})
        self.refused("convolutions of 7 rows", patch={P + "shortconv.l_cache": (3, "u32")})
        self.refused("query heads per key head", patch={P + "attention.head_count": (6, "u32")})
        self.refused("every one of the 3 layers", patch={P + "attention.head_count_kv": ([0, 1], "array:i32")})
        self.refused("missing or unknown tensors", drop=("blk.0.shortconv.out_proj.weight",))
        self.refused("expected F32", shapes={"output_norm.weight": ([H], "Q8_0")})

    def test_drafter_refusals(self):
        n = 0
        for needle, kw in (("vocabulary differs", dict(patch={"tokenizer.ggml.tokens": (TOKENS[:-1], "array:string")})),
                           ("not a DFlash 2", dict(patch={"dflash.attention.causal": (True, "bool")})),
                           ("missing or unknown tensors", dict(drop=("fc.weight",)))):
            n += 1
            self.refused(needle, drafter=self.drafter(self.t / f"d{n}.gguf", **kw)[0])


if __name__ == "__main__":
    unittest.main()
