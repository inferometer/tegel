"""Tests for tools/convert/make_tiny_qwen35_pack.py and the generated tiny qwen35 fixture pack.

    python3 -m unittest discover -s tools/convert -p 'test_make_tiny_qwen35_pack.py'

The fixture is converted once into a temporary directory; the tests check the pack's geometry and metadata against
the engine's qwen35/dense-backend constraints, the engine tensor table/types/shapes, the deterministic tokenizer and
prompt ids, weights finiteness, dry-run behavior, determinism and --verify (including a flipped byte). No GPU work."""
import contextlib
import hashlib
import io
import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import convert  # noqa: E402
import ggufq  # noqa: E402
import make_tiny_qwen35_pack as M  # noqa: E402
import verify_pack  # noqa: E402
from model_file import ModelFile  # noqa: E402


class TinyQwen35PackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls._tmp.name)
        cls.gguf = cls.dir / "tiny-qwen35.gguf"
        cls.pack = cls.dir / "tiny-qwen35.basalt"
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            M.make_tiny_pack(cls.pack, gguf=cls.gguf, verify=True)
        cls.mf = ModelFile(str(cls.pack))
        cls.meta = json.loads(cls.mf.read("meta"))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_geometry_and_engine_constraints(self):
        kv = self.meta["gguf_kv"]
        P = "qwen35."
        self.assertEqual(self.meta["arch"], "qwen35")
        self.assertEqual(kv["general.architecture"], "qwen35")
        self.assertEqual(self.meta["name"], "Tiny-Qwen35-Fixture")
        self.assertIsNone(self.meta["mtp"])
        self.assertIsNone(self.meta["vision"])
        # fixed tiny geometry
        self.assertEqual(kv[P + "block_count"], 2)
        self.assertEqual(kv[P + "embedding_length"], 256)
        self.assertEqual(kv[P + "feed_forward_length"], 256)
        self.assertEqual(kv[P + "context_length"], 1024)
        self.assertEqual(kv[P + "attention.head_count"], 2)
        self.assertEqual(kv[P + "attention.head_count_kv"], 1)
        self.assertEqual(kv[P + "attention.key_length"], 256)
        self.assertEqual(kv[P + "attention.value_length"], 256)
        self.assertEqual(kv[P + "rope.dimension_count"], 64)
        self.assertEqual(kv[P + "rope.dimension_sections"], [11, 11, 10, 0])
        self.assertAlmostEqual(kv[P + "rope.freq_base"], 1e7, places=0)
        self.assertEqual(kv[P + "ssm.state_size"], 128)
        self.assertEqual(kv[P + "ssm.group_count"], 2)
        self.assertEqual(kv[P + "ssm.time_step_rank"], 4)
        self.assertEqual(kv[P + "ssm.conv_kernel"], 4)
        self.assertEqual(kv[P + "ssm.inner_size"], 4 * 128)
        self.assertEqual(kv[P + "full_attention_interval"], 2)
        self.assertEqual(kv[P + "nextn_predict_layers"], 0)
        self.assertEqual(kv[P + "attention.recurrent_layers"], [True, False])
        tokens = kv["tokenizer.ggml.tokens"]
        self.assertEqual(len(tokens), 261)
        self.assertGreaterEqual(len(tokens), kv[P + "embedding_length"])
        self.assertEqual(kv["tokenizer.ggml.pre"], "qwen35")
        # dense::Geometry::check() constraints
        H, FF = kv[P + "embedding_length"], kv[P + "feed_forward_length"]
        self.assertEqual(H % 256, 0)
        self.assertEqual(FF % 256, 0)
        self.assertEqual(kv[P + "attention.key_length"], 256)
        n_head, n_kv = kv[P + "attention.head_count"], kv[P + "attention.head_count_kv"]
        self.assertEqual(n_head % n_kv, 0)
        self.assertLessEqual(n_head // n_kv, 16)
        rot = kv[P + "rope.dimension_count"]
        self.assertTrue(0 < rot <= 256 and rot % 2 == 0 and rot // 2 <= 64)
        self.assertEqual(sum(kv[P + "rope.dimension_sections"][:3]), rot // 2)
        # dense::backend_detail::check_backend_compatibility() constraints
        self.assertGreaterEqual(len(tokens), H)                     # n_vocab >= n_embd
        self.assertEqual(np.float32(kv[P + "attention.layer_norm_rms_epsilon"]), np.float32(1e-6))
        self.assertEqual(kv[P + "ssm.conv_kernel"], 4)
        # T5b extension GDN geometry (host parity uses hk=2, hv=4, S=128)
        S, hk, hv = kv[P + "ssm.state_size"], kv[P + "ssm.group_count"], kv[P + "ssm.time_step_rank"]
        self.assertEqual(kv[P + "ssm.inner_size"], hv * S)
        C = (2 * hk + hv) * S
        self.assertEqual(C, 1024)                                # engine conv_channels = qkv width
        self.assertEqual((C // S - hv) // 2, hk)                 # extension recovers h_k from inner_size/h_v/S
        self.assertEqual(kv["general.license"], "apache-2.0")
        self.assertEqual(self.meta["license"]["name"], "Apache License 2.0")
        self.assertIn("Apache License", self.meta["license"]["text"])
        self.assertEqual(self.meta["conversions"]["compat_bf16"], False)
        self.assertEqual(self.meta["conversions"]["tensors"], [])

    def test_engine_tensor_table_types_and_shapes(self):
        tens = self.meta["tensors"]
        H, FF, V = 256, 256, 261
        AQ, KV = 512, 256
        C, VD, S, HV = 1024, 512, 128, 4
        want = {
            "token_embd.weight": ("BF16", [H, V]),
            "output_norm.weight": ("F32", [H]),
            "output.weight": ("Q8_0", [H, V]),
            "blk.0.attn_norm.weight": ("F32", [H]),
            "blk.0.post_attention_norm.weight": ("F32", [H]),
            "blk.0.attn_qkv.weight": ("Q8_0", [H, C]),
            "blk.0.attn_gate.weight": ("Q8_0", [H, VD]),
            "blk.0.ssm_out.weight": ("Q8_0", [VD, H]),
            "blk.0.ssm_alpha.weight": ("BF16", [H, HV]),
            "blk.0.ssm_beta.weight": ("BF16", [H, HV]),
            "blk.0.ssm_a": ("F32", [HV]),
            "blk.0.ssm_dt.bias": ("F32", [HV]),
            "blk.0.ssm_conv1d.weight": ("F32", [4, C]),
            "blk.0.ssm_norm.weight": ("F32", [S]),
            "blk.0.ffn_gate.weight": ("Q8_0", [H, FF]),
            "blk.0.ffn_up.weight": ("Q8_0", [H, FF]),
            "blk.0.ffn_down.weight": ("Q8_0", [FF, H]),
            "blk.1.attn_norm.weight": ("F32", [H]),
            "blk.1.post_attention_norm.weight": ("F32", [H]),
            "blk.1.attn_q.weight": ("Q8_0", [H, 2 * AQ]),
            "blk.1.attn_k.weight": ("Q8_0", [H, KV]),
            "blk.1.attn_v.weight": ("Q8_0", [H, KV]),
            "blk.1.attn_output.weight": ("Q8_0", [AQ, H]),
            "blk.1.attn_q_norm.weight": ("F32", [256]),
            "blk.1.attn_k_norm.weight": ("F32", [256]),
            "blk.1.ffn_gate.weight": ("Q8_0", [H, FF]),
            "blk.1.ffn_up.weight": ("Q8_0", [H, FF]),
            "blk.1.ffn_down.weight": ("Q8_0", [FF, H]),
        }
        self.assertEqual(set(tens), set(want))
        self.assertEqual(len(tens), 28)
        type_id = {"F32": 0, "Q8_0": 8, "BF16": 30}
        elem_bytes = {"F32": 4, "BF16": 2}
        for name, (ty, shape) in want.items():
            e = tens[name]
            self.assertEqual((e["type"], e["shape"], e["type_id"]), (ty, shape, type_id[ty]), name)
            n = int(np.prod(shape))
            if ty == "Q8_0":
                self.assertEqual(e["bytes"], n // 32 * 34, name)
                self.assertEqual(n % 32, 0, name)
            else:
                self.assertEqual(e["bytes"], n * elem_bytes[ty], name)
            self.assertEqual(e["offset"] % 4096, 0, name)
            # loader shape rules: linear weights have GGUF shape[0] == cols (input width)
            self.assertGreaterEqual(len(shape), 1, name)
        # the qwen35 loader reads `linear(base, rows, cols)` weights as shape [cols, rows]
        linear_expect = {
            "output.weight": (V, H), "blk.0.attn_qkv.weight": (C, H), "blk.0.attn_gate.weight": (VD, H),
            "blk.0.ssm_out.weight": (H, VD), "blk.0.ffn_gate.weight": (FF, H), "blk.0.ffn_up.weight": (FF, H),
            "blk.0.ffn_down.weight": (H, FF), "blk.1.attn_q.weight": (2 * AQ, H), "blk.1.attn_k.weight": (KV, H),
            "blk.1.attn_v.weight": (KV, H), "blk.1.attn_output.weight": (H, AQ),
            "blk.1.ffn_gate.weight": (FF, H), "blk.1.ffn_up.weight": (FF, H), "blk.1.ffn_down.weight": (H, FF),
        }
        for name, (rows, cols) in linear_expect.items():
            e = tens[name]
            self.assertEqual(e["type"], "Q8_0", name)
            self.assertEqual((e["shape"][0], int(np.prod(e["shape"])) // cols), (cols, rows), name)
        # no MTP/drafter/vision/experts/dense sections
        self.assertEqual(set(self.mf.names()), {
            "tokenizer/chat_template.jinja", "tokenizer/merges.txt", "tokenizer/token_type.json",
            "tokenizer/tokenizer.json", "tokenizer/vocab.json", "gguf", "meta"})
        self.assertFalse(any(n.startswith(("mtp.", "dflash.")) for n in tens))

    def test_tokenizer_prompt_file_and_run_script(self):
        tokens_file = self.dir / "tiny-qwen35-tokens.txt"
        self.assertEqual(tokens_file.read_text().strip(), "104,101,108,108,111")
        self.assertEqual(M.PROMPT_IDS, [104, 101, 108, 108, 111])
        self.assertTrue(all(0 <= i < M.N_VOCAB for i in M.PROMPT_IDS))
        vocab = json.loads(self.mf.read("tokenizer/vocab.json"))
        self.assertEqual(len(vocab), 261)
        self.assertIn("<|endoftext|>", vocab)
        self.assertIn("<|im_start|>", vocab)
        self.assertIn("<|im_end|>", vocab)
        self.assertEqual(self.mf.read("tokenizer/chat_template.jinja").decode(), M.CHAT_TEMPLATE)
        try:
            import tokenizer as tkmod
            tk = tkmod.Tokenizer.from_gguf(str(self.gguf))
            self.assertEqual(tk.decode(M.PROMPT_IDS), "hello")
            self.assertEqual(tk.ids["<|endoftext|>"], 256)
        except ImportError:
            pass
        run = self.dir / "tiny-qwen35-run.sh"
        self.assertTrue(run.is_file())
        self.assertTrue(run.stat().st_mode & 0o111)
        text = run.read_text()
        for needle in ("LD_LIBRARY_PATH=\"/home/shogo/opt/cuda-12.9/lib64", "--model", str(self.pack),
                       "--tokens \"104,101,108,108,111\"", "--gpu 0", "--max-context 1024", "--max-new 8"):
            self.assertIn(needle, text)

    def test_weights_are_finite_and_nonzero(self):
        gg = self.mf.read("gguf")
        for name, e in self.meta["tensors"].items():
            raw = gg[e["offset"]:e["offset"] + e["bytes"]]
            if e["type"] == "F32":
                arr = np.frombuffer(raw, "<f4")
                self.assertTrue(np.isfinite(arr).all(), name)
                self.assertTrue(np.any(arr != 0), name)
            elif e["type"] == "BF16":
                arr = (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)
                self.assertTrue(np.isfinite(arr).all(), name)
                self.assertTrue(np.any(arr != 0), name)
            elif e["type"] == "Q8_0":
                b = np.frombuffer(raw, np.uint8).reshape(-1, 34)
                d = b[:, :2].copy().view("<f2").astype(np.float32).reshape(-1)
                self.assertTrue((np.isfinite(d) & (d > 0)).all(), name)

    def test_dry_run_verify_and_determinism(self):
        self.assertTrue(verify_pack.verify(str(self.pack), str(self.gguf), workers=2))
        # dry run writes no pack
        dry_out = self.dir / "dry.basalt"
        with contextlib.redirect_stdout(io.StringIO()) as out:
            convert.convert(M.convert_args(self.gguf, dry_out, dry_run=True))
        self.assertFalse(dry_out.exists())
        self.assertIn("dry run:", out.getvalue())
        # deterministic GGUF and pack bytes for the same seed
        g1 = M.build_gguf(self.dir / "det1.gguf", seed=M.DEFAULT_SEED)
        g2 = M.build_gguf(self.dir / "det2.gguf", seed=M.DEFAULT_SEED)
        self.assertEqual(Path(g1).read_bytes(), Path(g2).read_bytes())
        g3 = M.build_gguf(self.dir / "det3.gguf", seed=M.DEFAULT_SEED + 1)
        self.assertNotEqual(Path(g1).read_bytes(), Path(g3).read_bytes())
        # --verify catches a flipped byte in the pack
        bad = self.dir / "bad.basalt"
        shutil.copyfile(self.pack, bad)
        e = self.meta["tensors"]["blk.0.ffn_gate.weight"]
        off, _ = self.mf.section("gguf")
        at = off + e["offset"] + 5
        with open(bad, "r+b") as f:
            f.seek(at)
            b = f.read(1)
            f.seek(at)
            f.write(bytes([b[0] ^ 1]))
        self.assertFalse(verify_pack.verify(str(bad), str(self.gguf), workers=2))


if __name__ == "__main__":
    unittest.main()
