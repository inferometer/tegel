"""The routed-expert variant of the Qwen3.5 family (GGUF `qwen35moe`) from its GGUF, on a tiny synthetic model.

    python3 -m unittest discover -s tools/convert -p 'test_convert_qwen35moe.py'

The synthetic model has Qwen3.6-35B-A3B's tensor names and kinds at small sizes: a GDN layer and an attention layer, each
with a router, a gated shared expert and routed experts, and the next-token block in the main GGUF or in a file of its
own. Tested: every tensor's bytes kept; the `experts` section a blob [gate | up | down] an expert, layer by layer, the
drafter's layer behind the model's; experts.layout; block_count and mtp.* names; --verify, also of a changed byte; refusals
(a missing expert tensor, a wrong shape, gate and up rows of two types, an unquantized projection without --compat-bf16,
--mmproj)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import arch as A  # noqa: E402
import convert  # noqa: E402
import model_sections as S  # noqa: E402
import test_convert_qwen35 as T  # noqa: E402
import verify_pack  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import SECTION_ALIGN, ModelFile  # noqa: E402

P = "qwen35moe."
H, N_MAIN = T.H, T.N_MAIN
N_EXPERT, USED, EFF, SFF = 4, 2, 32, 64
Q4_0, Q8_0 = 2, 8
MOE = {"ffn_gate_inp.weight": [H, N_EXPERT], "ffn_gate_inp_shexp.weight": [H],
       "ffn_gate_shexp.weight": [H, SFF], "ffn_up_shexp.weight": [H, SFF], "ffn_down_shexp.weight": [SFF, H],
       "ffn_gate_exps.weight": [H, EFF, N_EXPERT], "ffn_up_exps.weight": [H, EFF, N_EXPERT],
       "ffn_down_exps.weight": [EFF, H, N_EXPERT]}
DENSE_FFN = ("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")
F32 = ("norm.weight", ".ssm_a", ".ssm_dt.bias", ".ssm_conv1d.weight", "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight")


def block_bytes(ty, n):
    return n // 32 * {"Q4_0": 18, "Q8_0": 34}[ty]


def write_gguf(embedded_mtp=True, only_mtp=False, drop=(), bad_shape=None, up_type="Q4_0", linear="Q4_0", seed=3):
    rng = np.random.default_rng(seed)
    g = GGUFWriter()
    blocks = N_MAIN + (1 if embedded_mtp else 0)
    g.add("general.architecture", "qwen35moe", "string")
    g.add("general.name", "Qwen3.6-35B-A3B-Test", "string")
    g.add("general.license", "apache-2.0", "string")
    for key, v in (("block_count", blocks), ("context_length", 4096), ("embedding_length", H),
                   ("expert_count", N_EXPERT), ("expert_used_count", USED), ("expert_feed_forward_length", EFF),
                   ("expert_shared_feed_forward_length", SFF), ("attention.head_count", T.N_HEAD),
                   ("attention.head_count_kv", T.N_KV), ("attention.key_length", T.HD), ("rope.dimension_count", T.ROT),
                   ("ssm.conv_kernel", T.CONV), ("ssm.state_size", T.STATE), ("ssm.group_count", T.KH),
                   ("ssm.time_step_rank", T.HV), ("full_attention_interval", T.INTERVAL),
                   ("nextn_predict_layers", 1 if embedded_mtp else 0)):
        g.add(P + key, v, "u32")
    g.add(P + "rope.dimension_sections", list(T.SECTIONS), "array:u32")
    g.add(P + "rope.freq_base", 1e7, "f32")
    g.add("tokenizer.ggml.model", "gpt2", "string")
    g.add("tokenizer.ggml.tokens", list(T.TOKENS), "array:string")
    g.add("tokenizer.chat_template", T.TEMPLATE, "string")
    raw = {}

    def make(name):
        suf = name.split(".", 2)[2] if name.startswith("blk.") else name
        shape = list(bad_shape[1]) if bad_shape and bad_shape[0] == name else list(MOE[suf] if suf in MOE else T.shape_of(name))
        n = int(np.prod(shape))
        if name == "output_norm.weight" or suf.endswith(F32) or suf in ("ssm_a", "ssm_dt.bias", "ssm_conv1d.weight"):
            ty, data = "F32", rng.standard_normal(n).astype("<f4").tobytes()
        elif suf.endswith(("ssm_alpha.weight", "ssm_beta.weight")):
            ty, data = "BF16", T.bf16_round(rng.standard_normal(n)).tobytes()
        else:
            ty = up_type if suf == "ffn_up_exps.weight" else "Q8_0" if name == "token_embd.weight" else linear
            if ty == "BF16":
                data = T.bf16_round(rng.standard_normal(n)).tobytes()
            else:
                data = rng.integers(0, 256, block_bytes(ty, n), dtype=np.uint8).tobytes()
        raw[name] = data
        g.add_raw(name, shape, ty, data)

    def block(b, mtp):
        names = T.mtp_names(b) if mtp else T.tensor_names(N_MAIN, b)
        for name in [n for n in names if not n.endswith(DENSE_FFN)] + [f"blk.{b}.{s}" for s in MOE]:
            if name not in drop:
                make(name)

    for name in ("token_embd.weight", "output_norm.weight", "output.weight"):
        make(name)
    if not only_mtp:
        for b in range(N_MAIN):
            block(b, False)
    if embedded_mtp:
        block(N_MAIN, True)
    return g, raw


class Qwen35MoeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self._orig = convert.export_tokenizer

        def tokenizer_files(first, out_dir):
            d = Path(out_dir) / "tokenizer"
            d.mkdir(parents=True, exist_ok=True)
            (d / "tokenizer.json").write_text("{}")
            return sorted(d.iterdir())

        convert.export_tokenizer = tokenizer_files

    def tearDown(self):
        convert.export_tokenizer = self._orig
        self.tmp.cleanup()

    def gguf(self, name="model.gguf", **kw):
        g, raw = write_gguf(**kw)
        g.write(self.t / name)
        return self.t / name, raw

    def args(self, gguf, **kw):
        d = dict(gguf=[str(gguf)], mmproj=None, out=str(self.t / "out.basalt"), mtp_source=None, mtp_dense=None,
                 draft_vocab=None, name=None, compat_bf16=False, no_vision=False, force=False, sections_from=None,
                 dry_run=False, workers=2, hf_dir=None, dspark=None, dfly=None, dmtp=None, drafter=None)
        d.update(kw)
        return type("A", (), d)()

    def expert_bytes(self, raw, block):
        """The layer's blobs as the section has them: expert by expert, its gate, up and down rows."""
        parts = [np.frombuffer(raw[f"blk.{block}.ffn_{r}_exps.weight"], np.uint8).reshape(N_EXPERT, -1)
                 for r in ("gate", "up", "down")]
        return np.concatenate(parts, axis=1).tobytes()

    def check_pack(self, raw, mtp_raw, mtp_block):
        m = ModelFile(str(self.t / "out.basalt"))
        meta = json.loads(m.read("meta"))
        for n in m.names():
            self.assertTrue(m.verify(n), n)
            self.assertEqual(m.section(n)[0] % SECTION_ALIGN, 0, n)
        self.assertEqual(set(m.names()), {"tokenizer/tokenizer.json", "gguf", "meta", "experts", "experts.layout"})
        self.assertEqual(meta["arch"], "qwen35moe")
        kv = meta["gguf_kv"]
        self.assertEqual(kv["general.architecture"], "qwen35moe")
        self.assertEqual(kv[P + "block_count"], N_MAIN)
        self.assertEqual(kv[P + "nextn_predict_layers"], 1)
        self.assertEqual(kv[P + "attention.recurrent_layers"], [True, False])
        self.assertEqual(meta["license"]["name"], "Apache License 2.0")
        self.assertEqual(meta["experts"], {"count": N_EXPERT, "used": USED, "ff": EFF, "layers": N_MAIN + 1,
                                           "drafter_layer": N_MAIN, "source": meta["experts"]["source"]})
        # the experts: the model's layers in order, then the drafter's
        blob = 2 * block_bytes("Q4_0", H * EFF) + block_bytes("Q4_0", EFF * H)
        want = b"".join(self.expert_bytes(raw, b) for b in range(N_MAIN)) + self.expert_bytes(mtp_raw, mtp_block)
        self.assertEqual(m.read("experts"), want)
        lines = [l for l in m.read("experts.layout").decode().splitlines() if not l.startswith("#")]
        self.assertEqual(lines, ["%d %d %d %d %d" % (l, Q4_0, Q4_0, l * N_EXPERT * blob, blob) for l in range(N_MAIN + 1)])
        # every other tensor: the source's bytes, under the pack's names
        gg, tens = m.read("gguf"), meta["tensors"]
        got = {n: gg[e["offset"]:e["offset"] + e["bytes"]] for n, e in tens.items()}
        for b in range(N_MAIN):
            for s in MOE:
                if s.endswith("_exps.weight"):
                    self.assertNotIn(f"blk.{b}.{s}", tens)
                else:
                    self.assertEqual(got[f"blk.{b}.{s}"], raw[f"blk.{b}.{s}"], s)
            self.assertEqual(tens[f"blk.{b}.ffn_gate_inp.weight"]["type"], "F32")
            self.assertEqual(tens[f"blk.{b}.ffn_up_shexp.weight"]["type"], "Q4_0")
        self.assertEqual(got["token_embd.weight"], raw["token_embd.weight"])
        self.assertEqual(tens["token_embd.weight"]["type"], "Q8_0")
        p = f"blk.{mtp_block}."
        for s in ("ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                  "ffn_down_shexp.weight", "attn_q.weight", "attn_norm.weight"):
            self.assertEqual(got["mtp." + s], mtp_raw[p + s], s)
        self.assertEqual(got["mtp.fc.weight"], mtp_raw[p + "nextn.eh_proj.weight"])
        self.assertFalse(any(n.startswith(f"blk.{N_MAIN}.") for n in tens))
        self.assertFalse(any("ffn_gate.weight" in n for n in tens))
        return meta

    def test_registered(self):
        a = A.for_architecture("qwen35moe")
        self.assertEqual(a.name, "qwen35moe")
        self.assertIsNot(a, A.for_architecture("qwen35"))
        self.assertEqual(A.engine_name("qwen35moe"), "qwen35moe")
        self.assertEqual(a.mtp_layers({P + "block_count": 41, P + "nextn_predict_layers": 1}), [40])
        self.assertEqual(a.default_name("Qwen3.6-35B-A3B-UD-IQ2_M.gguf", {"general.name": "Qwen3.6-35B-A3B"}),
                         "Qwen3.6-35B-A3B UD-IQ2_M")

    def test_bytes_kept_experts_layout_and_verify(self):
        gguf, raw = self.gguf()
        convert.convert(self.args(gguf))
        meta = self.check_pack(raw, raw, N_MAIN)
        self.assertEqual(meta["mtp"]["source"], "gguf next-n block")
        self.assertEqual(meta["conversions"]["tensors"][0]["exact"], True)
        self.assertTrue(all(r["exact"] for r in meta["conversions"]["tensors"]))
        self.assertTrue(verify_pack.verify(str(self.t / "out.basalt"), str(gguf), workers=2))
        # a changed byte of an expert, with the section's hash left as it was: the comparison with the source finds it
        m = ModelFile(str(self.t / "out.basalt"))
        off, _ = m.section("experts")
        with open(self.t / "out.basalt", "r+b") as f:
            f.seek(off + 5)
            b = f.read(1)
            f.seek(off + 5)
            f.write(bytes([b[0] ^ 1]))
        self.assertFalse(verify_pack.verify(str(self.t / "out.basalt"), str(gguf), workers=2))

    def test_separate_mtp_file(self):
        gguf, raw = self.gguf(embedded_mtp=False)
        mtp, mtp_raw = self.gguf("mtp.gguf", only_mtp=True, seed=9)
        with self.assertRaises(SystemExit):
            convert.convert(self.args(gguf, mtp_source=str(self.t / "nothing.gguf")))
        convert.convert(self.args(gguf, mtp_source=str(mtp)))
        meta = self.check_pack(raw, mtp_raw, N_MAIN)
        self.assertEqual(meta["mtp"]["source"], "gguf --mtp-source")
        self.assertEqual(meta["mtp"]["file"], "mtp.gguf")
        self.assertTrue(verify_pack.verify(str(self.t / "out.basalt"), [str(gguf), str(mtp)], workers=2))

    def test_without_a_drafter(self):
        gguf, raw = self.gguf(embedded_mtp=False)
        convert.convert(self.args(gguf))
        m = ModelFile(str(self.t / "out.basalt"))
        meta = json.loads(m.read("meta"))
        self.assertIsNone(meta["mtp"])
        self.assertEqual(meta["experts"]["layers"], N_MAIN)
        self.assertIsNone(meta["experts"]["drafter_layer"])
        self.assertEqual(meta["gguf_kv"][P + "nextn_predict_layers"], 0)
        self.assertFalse(any(n.startswith("mtp.") for n in meta["tensors"]))
        self.assertTrue(verify_pack.verify(str(self.t / "out.basalt"), str(gguf), workers=2))

    def refused(self, needle, args=None, **kw):
        gguf, _ = self.gguf(**kw)
        with self.assertRaises(SystemExit) as e:
            convert.convert(self.args(gguf, **(args or {})))
        self.assertIn(needle, str(e.exception))
        self.assertFalse((self.t / "out.basalt").exists())

    def test_refusals(self):
        self.refused("missing blk.1.ffn_down_exps.weight", drop=("blk.1.ffn_down_exps.weight",))
        self.refused("blk.0.ffn_gate_inp_shexp.weight", drop=("blk.0.ffn_gate_inp_shexp.weight",))
        self.refused("is not [128, 64]", bad_shape=("blk.0.ffn_up_shexp.weight", [H, 32]))
        self.refused("two types", up_type="Q8_0")
        self.refused("--compat-bf16", linear="BF16", up_type="BF16")
        self.refused("reads no images", args={"mmproj": "x.gguf"})

    def test_unquantized_projections_round_with_compat(self):
        gguf, raw = self.gguf(linear="BF16", up_type="BF16")
        convert.convert(self.args(gguf, compat_bf16=True))
        m = ModelFile(str(self.t / "out.basalt"))
        meta = json.loads(m.read("meta"))
        self.assertEqual(meta["tensors"]["blk.0.ffn_up_shexp.weight"]["type"], "Q8_0")
        self.assertEqual(meta["tensors"]["blk.0.ffn_gate_inp.weight"]["type"], "F32")
        self.assertTrue(any(not r["exact"] for r in meta["conversions"]["tensors"]))
        self.assertEqual(m.read("experts")[:len(raw["blk.0.ffn_gate_exps.weight"]) // N_EXPERT],
                         raw["blk.0.ffn_gate_exps.weight"][:len(raw["blk.0.ffn_gate_exps.weight"]) // N_EXPERT])
        self.assertTrue(verify_pack.verify(str(self.t / "out.basalt"), str(gguf), workers=2))

    def test_dry_run_writes_nothing(self):
        gguf, _ = self.gguf()
        convert.convert(self.args(gguf, dry_run=True))
        self.assertFalse((self.t / "out.basalt").exists())


if __name__ == "__main__":
    unittest.main()
