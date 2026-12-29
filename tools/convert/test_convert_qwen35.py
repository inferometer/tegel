"""Qwen3.5-family dense hybrid (GGUF `qwen35`) conversion tests, on a tiny synthetic Qwen3.8-27B-shaped GGUF.

    python3 -m unittest discover -s tools/convert -p 'test_convert_qwen35.py'

The synthetic model has the real architecture's tensor names and kinds at small dims: one GDN layer, one attention
layer, dense SwiGLU FFNs, and optionally the next-n (MTP) block either embedded in the main GGUF or in a separate
`--mtp-source` GGUF. Tested: registration under `qwen35`; engine-form GGUF conversion (copy Q8_0/BF16/F32, block_count
trim and mtp.* renaming, meta/tensors/license/sampling); `--compat-bf16` rounding paths (BF16/F32 source -> Q8_0,
Q8_0 -> BF16, Q8_0 embedding -> BF16); missing-compat refusal; separate MTP GGUF with ignored duplicate globals;
refusals (missing/extra tensor, wrong shape, bad metadata); dry run; vision projector; --verify (including a
flipped byte); and a DFlash 2 drafter's GGUF beside the model (--drafter)."""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import arch as A  # noqa: E402
import convert  # noqa: E402
import dflash_gguf  # noqa: E402
import ggufq  # noqa: E402
import model_sections as S  # noqa: E402
import verify_pack  # noqa: E402
from gguf_reader import BLOCK_GEOMETRY  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import SECTION_ALIGN, ModelFile  # noqa: E402

H = 128
FF = 64
VOCAB = 4
TOKENS = ["a", "b", "c", "d"]
TEMPLATE = "{{ messages }}"
N_HEAD, N_KV, HD = 2, 1, 16
ROT = 8
SECTIONS = [2, 2, 0, 0]
STATE, KH, HV, CONV = 32, 2, 4, 4
INTERVAL = 2
AQ = N_HEAD * HD
KV = N_KV * HD
C = 2 * KH * STATE + HV * STATE
VD = HV * STATE
N_MAIN = 2
P = "qwen35."
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float64)


def bf16_round(x):
    return ggufq.quantize(np.asarray(x, np.float32), ggufq.GGMLQuantizationType.BF16)


def q8_round(x):
    return S.q8_0(np.asarray(x, np.float32))


def shape_of(src_name, mtp=False):
    """GGUF shape [ne0, ne1] of a synthetic tensor, from its role."""
    if src_name == "token_embd.weight":
        return [H, VOCAB]
    if src_name == "output_norm.weight":
        return [H]
    if src_name == "output.weight":
        return [H, VOCAB]
    if src_name.startswith("blk."):
        suf = src_name.split(".", 2)[2]
        if suf == "attn_norm.weight" or suf == "post_attention_norm.weight":
            return [H]
        if suf == "attn_qkv.weight":
            return [H, C]
        if suf == "attn_gate.weight":
            return [H, VD]
        if suf == "ssm_out.weight":
            return [VD, H]
        if suf == "ssm_alpha.weight" or suf == "ssm_beta.weight":
            return [H, HV]
        if suf == "ssm_a" or suf == "ssm_dt.bias":
            return [HV]
        if suf == "ssm_conv1d.weight":
            return [CONV, C]
        if suf == "ssm_norm.weight":
            return [STATE]
        if suf == "attn_q_norm.weight" or suf == "attn_k_norm.weight":
            return [HD]
        if suf == "attn_q.weight":
            return [H, 2 * AQ]
        if suf == "attn_k.weight" or suf == "attn_v.weight":
            return [H, KV]
        if suf == "attn_output.weight":
            return [AQ, H]
        if suf == "ffn_gate.weight" or suf == "ffn_up.weight":
            return [H, FF]
        if suf == "ffn_down.weight":
            return [FF, H]
        if suf == "nextn.eh_proj.weight":
            return [2 * H, H]
        if suf in ("nextn.enorm.weight", "nextn.hnorm.weight", "nextn.shared_head_norm.weight"):
            return [H]
    raise KeyError(src_name)


def tensor_names(n_layers, block):
    """Source tensors of a block: GDN for even layers, attention for odd layers (synthetic layer 0 GDN, 1 attention)."""
    p = f"blk.{block}."
    attn_layer = block % 2 == 1
    names = [p + "attn_norm.weight", p + "post_attention_norm.weight",
             p + "ffn_gate.weight", p + "ffn_up.weight", p + "ffn_down.weight"]
    if attn_layer:
        names += [p + s for s in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                  "attn_q_norm.weight", "attn_k_norm.weight")]
    else:
        names += [p + s for s in ("attn_qkv.weight", "attn_gate.weight", "ssm_out.weight",
                                  "ssm_alpha.weight", "ssm_beta.weight", "ssm_a", "ssm_dt.bias",
                                  "ssm_conv1d.weight", "ssm_norm.weight")]
    return names


def mtp_names(block):
    return [f"blk.{block}.{s}" for s in (
        "nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight", "nextn.shared_head_norm.weight",
        "attn_norm.weight", "post_attention_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
        "attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight", "ffn_gate.weight", "ffn_up.weight",
        "ffn_down.weight")]


def add_meta(g, block_count, nextn, extra=None, license="apache-2.0", name="Qwen3.8-27B-Test"):
    g.add("general.architecture", "qwen35", "string")
    if name is not None:
        g.add("general.name", name, "string")
    if license is not None:
        g.add("general.license", license, "string")
    g.add("general.quantized_by", "Someone", "string")
    g.add(P + "block_count", block_count, "u32")
    g.add(P + "context_length", 4096, "u32")
    g.add(P + "embedding_length", H, "u32")
    g.add(P + "feed_forward_length", FF, "u32")
    g.add(P + "attention.head_count", N_HEAD, "u32")
    g.add(P + "attention.head_count_kv", N_KV, "u32")
    g.add(P + "attention.key_length", HD, "u32")
    g.add(P + "attention.value_length", HD, "u32")
    g.add(P + "attention.layer_norm_rms_epsilon", 1e-6, "f32")
    g.add(P + "rope.dimension_count", ROT, "u32")
    g.add(P + "rope.dimension_sections", list(SECTIONS), "array:u32")
    g.add(P + "rope.freq_base", 1e7, "f32")
    g.add(P + "ssm.conv_kernel", CONV, "u32")
    g.add(P + "ssm.state_size", STATE, "u32")
    g.add(P + "ssm.group_count", KH, "u32")
    g.add(P + "ssm.time_step_rank", HV, "u32")
    g.add(P + "ssm.inner_size", HV * STATE, "u32")
    g.add(P + "full_attention_interval", INTERVAL, "u32")
    g.add(P + "nextn_predict_layers", nextn, "u32")
    for k, (ty, v) in (extra or {}).items():
        g.add(k, v, ty)
    g.add("tokenizer.ggml.model", "gpt2", "string")
    g.add("tokenizer.ggml.pre", "qwen35", "string")
    g.add("tokenizer.ggml.tokens", list(TOKENS), "array:string")
    g.add("tokenizer.ggml.merges", [], "array:string")
    g.add("tokenizer.chat_template", TEMPLATE, "string")


def write_gguf(path, kind="q8", embedded_mtp=True, drop=(), extra_tensor=None, bad_shape=None,
               recurrent=None, seed=7, only_mtp=False, gdn_ab=None):
    """A tiny qwen35 GGUF. `kind`: q8 (engine forms copied) or lossy (BF16/F32 linears, Q8_0 a/b and embedding). `gdn_ab`: F16
    for the type of ssm_alpha and ssm_beta in Unsloth's UD files."""
    rng = np.random.default_rng(seed)
    g = GGUFWriter()
    blocks = N_MAIN + (1 if embedded_mtp else 0)
    extra = {}
    if recurrent is not None:
        extra[P + "attention.recurrent_layers"] = ("array:bool", list(recurrent))
    add_meta(g, blocks, 1 if embedded_mtp else 0, extra=extra)
    raw = {}

    def add(name, shape, ty, data):
        raw[name] = data
        g.add_raw(name, list(shape), ty, data)

    def make(name, role=None):
        shape = list(bad_shape[1] if bad_shape and bad_shape[0] == name else shape_of(name))
        n = int(np.prod(shape))
        x = rng.standard_normal(n).astype(np.float32)
        is_f32 = (name == "output_norm.weight" or
                  name.endswith((".ssm_a", ".ssm_dt.bias", ".ssm_conv1d.weight", ".ssm_norm.weight",
                                 ".attn_norm.weight", ".post_attention_norm.weight",
                                 ".attn_q_norm.weight", ".attn_k_norm.weight",
                                 "nextn.enorm.weight", "nextn.hnorm.weight", "nextn.shared_head_norm.weight")))
        is_bf16_small = name == "token_embd.weight" or name.endswith(("ssm_alpha.weight", "ssm_beta.weight"))
        if gdn_ab == "F16" and name.endswith(("ssm_alpha.weight", "ssm_beta.weight")):
            add(name, shape, "F16", x.astype("<f2").tobytes())
        elif kind == "q8":
            if is_bf16_small:
                add(name, shape, "BF16", bf16_round(x).tobytes())
            elif is_f32:
                add(name, shape, "F32", x.astype("<f4").tobytes())
            else:
                add(name, shape, "Q8_0", q8_round(x))
        elif kind == "preserve":
            # block-32 quant types: projections keep their source type/bytes under --preserve-dense-quants;
            # token embedding / GDN a,b are Q8_0 (widened to BF16 with --compat-bf16)
            if is_f32:
                add(name, shape, "F32", x.astype("<f4").tobytes())
            elif is_bf16_small:
                add(name, shape, "Q8_0", q8_round(x))
            else:
                ty = ("Q4_0", "Q5_0", "IQ4_NL", "Q8_0")[(len(raw) + sum(name.encode())) % 4]
                geom = {"Q4_0": 18, "Q5_0": 22, "IQ4_NL": 18, "Q8_0": 34}[ty]
                if ty == "Q8_0":
                    raw_bytes = q8_round(x)
                else:
                    raw_bytes = rng.integers(0, 256, shape[0] * shape[1] // 32 * geom, dtype=np.uint8).tobytes()
                add(name, shape, ty, raw_bytes)
        else:
            # lossy forms: projections BF16, token embedding Q8_0, GDN a/b Q8_0, norms F32
            if is_bf16_small:
                add(name, shape, "Q8_0", q8_round(x))
            elif is_f32:
                add(name, shape, "F32", x.astype("<f4").tobytes())
            else:
                add(name, shape, "BF16", bf16_round(x).tobytes())

    for name in ("token_embd.weight", "output_norm.weight", "output.weight"):
        if name not in drop:
            make(name)
    if not only_mtp:
        for l in range(N_MAIN):
            for name in tensor_names(N_MAIN, l):
                if name not in drop:
                    make(name)
    if embedded_mtp:
        for name in mtp_names(N_MAIN):
            make(name)
    if extra_tensor:
        n, shape, ty, data = extra_tensor
        add(n, shape, ty, data)
    return g, raw


class Qwen35Test(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self._orig = convert.export_tokenizer

        def tokenizer_files(first, out_dir):
            d = Path(out_dir) / "tokenizer"
            d.mkdir(parents=True, exist_ok=True)
            (d / "tokenizer.json").write_text("{}")
            (d / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(TOKENS)}))
            (d / "merges.txt").write_text("")
            (d / "token_type.json").write_text("[1,1,1,1]")
            (d / "chat_template.jinja").write_text(TEMPLATE)
            return sorted(d.iterdir())

        # write the tokenizer files from the test's patched export; the GGUF itself carries the template/tokens
        self._tok_files = tokenizer_files
        convert.export_tokenizer = tokenizer_files

    def tearDown(self):
        convert.export_tokenizer = self._orig
        self.tmp.cleanup()

    def gguf(self, name="model.gguf", **kw):
        g, raw = write_gguf(name, **kw)
        path = self.t / name
        g.write(path)
        return path, raw

    def args(self, gguf, **kw):
        d = dict(gguf=[str(gguf)], mmproj=None, out=str(self.t / "out.basalt"), mtp_source=None, mtp_dense=None,
                 draft_vocab=None, name=None, compat_bf16=False, no_vision=False, force=False, sections_from=None,
                 dry_run=False, workers=2, hf_dir=None, dspark=None, dfly=None, dmtp=None)
        d.update(kw)
        return type("A", (), d)()

    def raw_tensors(self, m, meta):
        gg = m.read("gguf")
        return {n: gg[e["offset"]:e["offset"] + e["bytes"]] for n, e in meta["tensors"].items()}

    def test_arch_is_registered_and_metadata_rules(self):
        a = A.for_architecture("qwen35")
        self.assertIsInstance(a, A.REGISTRY["qwen35"].__class__)
        self.assertEqual(a.name, "qwen35")
        self.assertIsNot(a, A.for_architecture("qwen4exp"))
        self.assertEqual(a.form_of("blk.0.ffn_gate.weight"), "Q8_0")
        self.assertEqual(a.form_of("blk.0.ssm_alpha.weight"), "BF16")
        self.assertEqual(a.form_of("blk.0.ssm_a"), "F32")
        self.assertEqual(a.form_of("token_embd.weight"), "BF16")
        self.assertEqual(a.form_of("blk.0.nextn.eh_proj.weight"), "Q8_0")
        self.assertEqual(a.form_of("mtp.attn_q.weight"), "Q8_0")
        self.assertEqual(a.default_name("Qwen3.8-27B-UD-Q4_K_XL.gguf", {}), "Qwen3.8-27B UD-Q4_K_XL")
        self.assertEqual(a.default_name("foo.gguf", {"general.name": "Qwen3.8-27B"}), "Qwen3.8-27B")
        self.assertEqual(a.mtp_layers({P + "block_count": 65, P + "nextn_predict_layers": 1}), [64])
        lic = a.license({"general.license": "apache-2.0", "general.quantized_by": "Someone"})
        self.assertEqual(lic["name"], "Apache License 2.0")
        self.assertIn("Apache License", lic["text"])
        self.assertEqual(lic["quantized_by"], "Someone")
        self.assertEqual(a.sampling_kv, {"general.sampling.temp": 1.0, "general.sampling.top_p": 0.95,
                                         "general.sampling.top_k": 20})

    def test_engine_forms_copy_mtp_rename_meta_and_verify(self):
        gguf, raw = self.gguf("qwen35-q8.gguf")
        a = self.args(gguf, name="Tiny Qwen35")
        convert.convert(a)
        m = ModelFile(str(self.t / "out.basalt"))
        meta = json.loads(m.read("meta"))
        self.assertEqual(set(m.names()), {"tokenizer/tokenizer.json", "tokenizer/vocab.json", "tokenizer/merges.txt",
                                          "tokenizer/token_type.json", "tokenizer/chat_template.jinja", "gguf", "meta"})
        for n in m.names():
            self.assertTrue(m.verify(n), n)
            self.assertEqual(m.section(n)[0] % SECTION_ALIGN, 0, n)
        self.assertEqual(meta["arch"], "qwen35")
        self.assertEqual(meta["name"], "Tiny Qwen35")
        self.assertEqual(meta["license"]["name"], "Apache License 2.0")
        self.assertTrue(meta["license"]["text"])
        kv = meta["gguf_kv"]
        self.assertEqual(kv["general.architecture"], "qwen35")
        self.assertEqual(kv[P + "block_count"], N_MAIN)
        self.assertEqual(kv[P + "nextn_predict_layers"], 1)
        self.assertEqual(kv[P + "attention.recurrent_layers"], [True, False])
        self.assertEqual(kv["general.sampling.temp"], 1.0)
        self.assertEqual(kv["general.sampling.top_p"], 0.95)
        self.assertEqual(kv["general.sampling.top_k"], 20)
        self.assertEqual(meta["geometry"]["block_count"], N_MAIN)
        self.assertEqual(meta["mtp"]["layers"], 1)
        self.assertEqual(meta["mtp"]["source"], "gguf next-n block")
        self.assertIsNone(meta["vision"])
        # every tensor is in meta.tensors, in a form the qwen35 loader reads
        tens = meta["tensors"]
        names = set(tens)
        out = self.raw_tensors(m, meta)
        self.assertNotIn("blk.2.attn_q.weight", names)
        for src, dst, ty in (
                ("blk.2.attn_q.weight", "mtp.attn_q.weight", "Q8_0"),
                ("blk.2.attn_k.weight", "mtp.attn_k.weight", "Q8_0"),
                ("blk.2.attn_v.weight", "mtp.attn_v.weight", "Q8_0"),
                ("blk.2.attn_output.weight", "mtp.attn_output.weight", "Q8_0"),
                ("blk.2.ffn_gate.weight", "mtp.ffn_gate.weight", "Q8_0"),
                ("blk.2.ffn_up.weight", "mtp.ffn_up.weight", "Q8_0"),
                ("blk.2.ffn_down.weight", "mtp.ffn_down.weight", "Q8_0"),
                ("blk.2.nextn.eh_proj.weight", "mtp.fc.weight", "Q8_0"),
                ("blk.2.attn_norm.weight", "mtp.attn_norm.weight", "F32"),
                ("blk.2.post_attention_norm.weight", "mtp.post_attention_norm.weight", "F32"),
                ("blk.2.attn_q_norm.weight", "mtp.attn_q_norm.weight", "F32"),
                ("blk.2.attn_k_norm.weight", "mtp.attn_k_norm.weight", "F32"),
                ("blk.2.nextn.enorm.weight", "mtp.pre_fc_norm_embedding.weight", "F32"),
                ("blk.2.nextn.hnorm.weight", "mtp.pre_fc_norm_hidden.weight", "F32"),
                ("blk.2.nextn.shared_head_norm.weight", "mtp.norm.weight", "F32")):
            self.assertIn(dst, names)
            self.assertEqual(tens[dst]["type"], ty, dst)
            self.assertEqual(out[dst], raw[src], dst)
        for n, e in tens.items():
            self.assertIn(e["type"], ("Q8_0", "BF16", "F32"))
            if n == "token_embd.weight" or n.endswith(("ssm_alpha.weight", "ssm_beta.weight")):
                self.assertEqual(e["type"], "BF16", n)
            if n == "output_norm.weight" or n.endswith(("attn_norm.weight", "post_attention_norm.weight",
                                                        "attn_q_norm.weight", "attn_k_norm.weight",
                                                        "ssm_a", "ssm_dt.bias", "ssm_conv1d.weight", "ssm_norm.weight")):
                self.assertEqual(e["type"], "F32", n)
            self.assertEqual(e["offset"] % 4096, 0, n)
        # copy-only source: no missing-compat conversion records except the MTP renames
        recs = meta["conversions"]["tensors"]
        self.assertFalse(meta["conversions"]["compat_bf16"])
        self.assertTrue(all(r.get("source_name", r["name"]).startswith("blk.") for r in recs))
        self.assertTrue(all(r["method"] == "copied as stored" and r["exact"] for r in recs))
        self.assertTrue(verify_pack.verify(str(self.t / "out.basalt"), str(gguf), 2))
        # a flipped gguf byte is caught
        pack = self.t / "out.basalt"
        off, _ = m.section("gguf")
        at = off + meta["tensors"]["blk.0.ffn_gate.weight"]["offset"] + 3
        with open(pack, "r+b") as f:
            f.seek(at)
            b = f.read(1)
            f.seek(at)
            f.write(bytes([b[0] ^ 1]))
        self.assertFalse(verify_pack.verify(str(pack), str(gguf), 2))
        with open(pack, "r+b") as f:
            f.seek(at)
            f.write(b)

    def test_compat_bf16_rounds_projections_to_q8_0_and_embedding_to_bf16(self):
        gguf, raw = self.gguf("qwen35-lossy.gguf", kind="lossy")
        # without --compat-bf16 the lossy source is refused, naming the flag
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf))
        self.assertIn("--compat-bf16", str(cm.exception))
        self.assertFalse((self.t / "out.basalt").exists())
        convert.convert(self.args(gguf, compat_bf16=True))
        m = ModelFile(str(self.t / "out.basalt"))
        meta = json.loads(m.read("meta"))
        self.assertTrue(meta["conversions"]["compat_bf16"])
        tens = meta["tensors"]
        out = self.raw_tensors(m, meta)
        self.assertEqual(tens["token_embd.weight"]["type"], "BF16")
        self.assertEqual(tens["blk.0.ssm_alpha.weight"]["type"], "BF16")
        self.assertEqual(tens["blk.0.ssm_beta.weight"]["type"], "BF16")
        # token_embd and a/b were Q8_0 in the GGUF: dequantized then rounded to BF16
        for n in ("token_embd.weight", "blk.0.ssm_alpha.weight", "blk.0.ssm_beta.weight"):
            src_vals = ggufq.dequantize(np.frombuffer(raw[n], np.uint8), ggufq.GGMLQuantizationType.Q8_0)
            self.assertEqual(out[n], bf16_round(src_vals).tobytes(), n)
        # BF16 projections were rounded once to Q8_0: decoded values stay within one Q8_0 step of the source
        for n, src_name in (("output.weight", "output.weight"), ("blk.0.attn_qkv.weight", "blk.0.attn_qkv.weight"),
                            ("blk.0.ffn_gate.weight", "blk.0.ffn_gate.weight"), ("blk.1.attn_q.weight", "blk.1.attn_q.weight"),
                            ("blk.1.ffn_down.weight", "blk.1.ffn_down.weight"),
                            ("mtp.fc.weight", "blk.2.nextn.eh_proj.weight"), ("mtp.ffn_up.weight", "blk.2.ffn_up.weight")):
            self.assertEqual(tens[n]["type"], "Q8_0", n)
            src_vals = ggufq.dequantize(np.frombuffer(raw[src_name], np.uint8), ggufq.GGMLQuantizationType.BF16)
            b = np.frombuffer(out[n], np.uint8).reshape(-1, 34)
            d = b[:, :2].copy().view("<f2").astype(np.float32).reshape(-1)
            got = (b[:, 2:].view(np.int8).astype(np.float32) * d[:, None]).reshape(-1)
            step = d[:, None] * np.ones((1, 32), np.float32)
            self.assertTrue((np.abs(got - src_vals.reshape(-1)) <= step.reshape(-1) + 1e-7).all(), n)
        kinds = {r["name"]: r for r in meta["conversions"]["tensors"]}
        self.assertEqual(kinds["blk.0.ffn_gate.weight"]["src_type"], "BF16")
        self.assertEqual(kinds["blk.0.ffn_gate.weight"]["dst_type"], "Q8_0")
        self.assertIn("Q8_0", kinds["blk.0.ffn_gate.weight"]["method"])
        self.assertEqual(kinds["blk.0.ssm_alpha.weight"]["dst_type"], "BF16")
        self.assertIn("BF16", kinds["blk.0.ssm_alpha.weight"]["method"])
        self.assertTrue(verify_pack.verify(str(self.t / "out.basalt"), str(gguf), 2))

    def test_preserve_dense_quants_copies_oldgpu_types(self):
        gguf, raw = self.gguf("qwen35-preserve.gguf", kind="preserve")
        # without --compat-bf16 the Q8_0 embedding/a,b still need the flag
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf, preserve_dense_quants=True))
        self.assertIn("--compat-bf16", str(cm.exception))
        convert.convert(self.args(gguf, preserve_dense_quants=True, compat_bf16=True))
        m = ModelFile(str(self.t / "out.basalt"))
        meta = json.loads(m.read("meta"))
        self.assertTrue(meta["conversions"]["preserve_dense_quants"])
        tens = meta["tensors"]
        out = self.raw_tensors(m, meta)
        self.assertIn("Q4_0", {e["type"] for e in tens.values()})
        self.assertIn("Q5_0", {e["type"] for e in tens.values()})
        self.assertIn("IQ4_NL", {e["type"] for e in tens.values()})
        from arch import qwen35 as Q35
        # every renamed MTP projection kept its source bytes/type; token_embd / a / b still became BF16
        self.assertIn(tens["mtp.attn_q.weight"]["type"], Q35.PRESERVE_DENSE_TYPES)
        self.assertEqual(out["mtp.attn_q.weight"], raw["blk.2.attn_q.weight"])
        self.assertEqual(tens["token_embd.weight"]["type"], "BF16")
        self.assertEqual(tens["blk.0.ssm_alpha.weight"]["type"], "BF16")
        # projections keep their source type AND exact bytes (copy, no re-encode)
        recs = {r["name"]: r for r in meta["conversions"]["tensors"]}
        for n in ("blk.0.ffn_gate.weight", "blk.1.attn_q.weight", "blk.0.attn_qkv.weight",
                  "blk.1.ffn_down.weight"):
            self.assertEqual(out[n], raw[n], n)
            rec = recs[n]
            self.assertEqual(rec["method"], "copied as stored")
            self.assertEqual(rec["src_type"], rec["dst_type"])
            self.assertIn(rec["dst_type"], Q35.PRESERVE_DENSE_TYPES)
        # a Q8_0 projection source still copies (same-type path)
        self.assertIn("Q4_K", Q35.PRESERVE_DENSE_TYPES)
        self.assertEqual(Q35._final_size("Q4_K", 256 * 3, "x"), 3 * 144)
        # the small matrices here are too narrow for 256-value blocks
        self.assertLessEqual({"IQ1_S", "IQ1_M"}, Q35.PRESERVE_DENSE_TYPES)
        self.assertLessEqual(Q35.PRESERVE_DENSE_TYPES, Q35.FINAL_ID.keys())
        self.assertEqual(Q35._final_size("IQ1_S", 256 * 3, "x"), 3 * 50)
        self.assertTrue(verify_pack.verify(str(self.t / "out.basalt"), str(gguf), 2))

    def test_head_is_the_embedding_and_f16_ab(self):
        # Qwen3.5-4B as Unsloth's UD files hold it: no output.weight, a and b in F16
        gguf, raw = self.gguf("small.gguf", kind="preserve", embedded_mtp=False, drop=("output.weight",), gdn_ab="F16")
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf, preserve_dense_quants=True))
        self.assertIn("--compat-bf16", str(cm.exception))
        convert.convert(self.args(gguf, preserve_dense_quants=True, compat_bf16=True))
        m = ModelFile(str(self.t / "out.basalt"))
        meta = json.loads(m.read("meta"))
        out = self.raw_tensors(m, meta)
        self.assertEqual(meta["tensors"]["output.weight"]["type"], "Q8_0")
        self.assertEqual(out["output.weight"], raw["token_embd.weight"])
        self.assertEqual(meta["tensors"]["token_embd.weight"]["type"], "BF16")
        for n in ("blk.0.ssm_alpha.weight", "blk.0.ssm_beta.weight"):
            self.assertEqual(out[n], bf16_round(np.frombuffer(raw[n], "<f2").astype(np.float32)).tobytes(), n)
        self.assertTrue(verify_pack.verify(str(self.t / "out.basalt"), str(gguf), 2))

    def test_separate_mtp_gguf_and_ignored_duplicates(self):
        main, raw_main = self.gguf("base.gguf", embedded_mtp=False)
        mtp, raw_mtp = self.gguf("mtp.gguf", embedded_mtp=True, seed=11, only_mtp=True)
        a = self.args(main, mtp_source=str(mtp))
        convert.convert(a)
        m = ModelFile(str(self.t / "out.basalt"))
        meta = json.loads(m.read("meta"))
        self.assertEqual(meta["mtp"]["source"], "gguf --mtp-source")
        self.assertTrue(meta["mtp"]["external"])
        self.assertEqual(meta["mtp"]["file"], "mtp.gguf")
        self.assertEqual(meta["gguf_kv"][P + "block_count"], N_MAIN)
        self.assertEqual(len(meta["sources"]), 2)
        tens = meta["tensors"]
        self.assertNotIn("blk.2.attn_q.weight", tens)
        out = self.raw_tensors(m, meta)
        self.assertEqual(out["mtp.attn_q.weight"], raw_mtp["blk.2.attn_q.weight"])
        self.assertEqual(out["mtp.fc.weight"], raw_mtp["blk.2.nextn.eh_proj.weight"])
        self.assertEqual(out["token_embd.weight"], raw_main["token_embd.weight"])   # main's, not the MTP copy
        self.assertEqual(out["output.weight"], raw_main["output.weight"])
        self.assertTrue(verify_pack.verify(str(self.t / "out.basalt"), [str(main), str(mtp)], 2))

    def test_embedded_mtp_is_replaced_when_mtp_source_given(self):
        main, raw_main = self.gguf("base-embed.gguf", embedded_mtp=True)
        mtp, raw_mtp = self.gguf("mtp2.gguf", embedded_mtp=True, seed=12, only_mtp=True)
        convert.convert(self.args(main, mtp_source=str(mtp)))
        m = ModelFile(str(self.t / "out.basalt"))
        meta = json.loads(m.read("meta"))
        self.assertTrue(meta["mtp"]["external"])
        self.assertEqual(meta["mtp"]["embedded_replaced"], N_MAIN)
        out = self.raw_tensors(m, meta)
        self.assertEqual(out["mtp.fc.weight"], raw_mtp["blk.2.nextn.eh_proj.weight"])
        self.assertNotEqual(out["mtp.fc.weight"], raw_main["blk.2.nextn.eh_proj.weight"])
        self.assertEqual(out["blk.0.ffn_gate.weight"], raw_main["blk.0.ffn_gate.weight"])

    def test_refusals(self):
        # missing tensor
        gguf, _ = self.gguf("missing.gguf", drop=("blk.0.ffn_up.weight",))
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf))
        self.assertIn("blk.0.ffn_up.weight", str(cm.exception))
        # unexpected tensor
        extra = ("blk.0.weird.weight", [H, 32], "Q8_0", q8_round(np.ones(32 * H, np.float32)))
        gguf, _ = self.gguf("extra.gguf", extra_tensor=extra)
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf))
        self.assertIn("blk.0.weird.weight", str(cm.exception))
        # wrong shape
        gguf, _ = self.gguf("badshape.gguf", bad_shape=("blk.0.ffn_gate.weight", [H, FF + 1]))
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf))
        self.assertIn("blk.0.ffn_gate.weight", str(cm.exception))
        # missing MTP GGUF file
        gguf, _ = self.gguf("ok.gguf", embedded_mtp=False)
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf, mtp_source=str(self.t / "nope.gguf")))
        self.assertIn("--mtp-source", str(cm.exception))

    def test_metadata_validation(self):
        a = A.for_architecture("qwen35")
        g, _ = write_gguf("x.gguf")
        base = {k: v for k, (ty, v) in g.metadata.items()}
        a.check(base, {})
        for key, patch in ((P + "feed_forward_length", 0), (P + "rope.dimension_sections", [1, 1, 0]),
                           (P + "ssm.inner_size", 999), (P + "full_attention_interval", 0),
                           (P + "attention.head_count_kv", 0)):
            kv = dict(base)
            kv[key] = patch
            with self.assertRaises(S.ConvertError) as cm:
                a.check(kv, {})
            self.assertTrue(str(cm.exception))
        # wrong recurrent kind vs tensors
        gguf, _ = self.gguf("recur.gguf", embedded_mtp=False, recurrent=[False, True])
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf))
        self.assertIn("layer 0", str(cm.exception))
        # next-n marker with nextn_predict_layers 0
        src = write_gguf("src.gguf", embedded_mtp=True)
        g2 = GGUFWriter()
        for k, (ty, v) in src[0].metadata.items():
            if k == P + "nextn_predict_layers":
                v = 0
            g2.add(k, v, ty)
        for t in src[0].tensors:
            g2.add_raw(t.name, t.shape, t.type_name, t.data)
        p2 = self.t / "badnextn2.gguf"
        g2.write(p2)
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(p2))
        self.assertIn("nextn_predict_layers", str(cm.exception))

    def test_dry_run_writes_nothing(self):
        gguf, _ = self.gguf("dry.gguf")
        convert.convert(self.args(gguf, dry_run=True))
        self.assertFalse((self.t / "out.basalt").exists())
        self.assertFalse(any(p.name.startswith(".out.basalt") for p in self.t.iterdir()))

    def test_vision_mmproj_sections(self):
        gguf, _ = self.gguf("vis.gguf", embedded_mtp=False)
        mm = self.t / "mmproj.gguf"
        mm.write_bytes(b"GGUF" + b"\0" * 20 + b"qwen3vl_merger" + b"\0" * 64)
        convert.convert(self.args(gguf, mmproj=str(mm)))
        m = ModelFile(str(self.t / "out.basalt"))
        meta = json.loads(m.read("meta"))
        self.assertIn("vision/mmproj", m.names())
        self.assertIn("vision/text_vocab", m.names())
        self.assertEqual(m.read("vision/mmproj"), mm.read_bytes())
        self.assertEqual(meta["vision"]["mmproj"], "vision/mmproj")
        self.assertEqual(meta["vision"]["mmproj_bytes"], mm.stat().st_size)
        self.assertEqual(meta["vision"]["extra"], ["vision/text_vocab"])
        self.assertTrue(verify_pack.verify(str(self.t / "out.basalt"), str(gguf), 2))
        # a non-projector file is refused
        bad = self.t / "bad.gguf"
        bad.write_bytes(b"not a gguf")
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf, mmproj=str(bad), force=True))
        self.assertIn("qwen3vl_merger", str(cm.exception))

    # ------------------------------------------------------------------ the drafter
    def drafter(self, name="dflash.gguf", *, patch=None, types=None):
        """A DFlash 2 GGUF of one layer for the tiny model: 2 heads, 1 KV head, two target layers. Matrices are Q4_K but for `types`."""
        rng = np.random.default_rng(11)
        kv = {"general.architecture": ("dflash", "string"), "tokenizer.ggml.tokens": (list(TOKENS), "array:string"),
              "tokenizer.ggml.mask_token_id": (3, "u32"), "dflash.target_layers": ([1, 2], "array:i32"),
              "dflash.attention.causal": (False, "bool"), "dflash.rope.freq_base": (500000.0, "f32"),
              "dflash.attention.layer_norm_rms_epsilon": (0.5, "f32"),
              "dflash.attention.sliding_window_pattern": ([True], "array:bool")}
        for k, v in {"block_count": 1, "embedding_length": H, "feed_forward_length": FF, "attention.head_count": 2,
                     "attention.head_count_kv": 1, "attention.key_length": HD, "block_size": 8, "conv_kernel_size": 2,
                     "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16,
                     "attention.sliding_window": 2048}.items():
            kv["dflash." + k] = (v, "u32")
        kv.update(patch or {})
        tensors = {"fc.weight": [2 * H, H], "enc.output_norm.weight": [H], "output_norm.weight": [H],
                   "selector_hidden.weight": [H, 256], "selector_predecessor.weight": [256, VOCAB],
                   "selector_successor.weight": [256, VOCAB], "blk.0.attn_q.weight": [H, 2 * HD],
                   "blk.0.attn_k.weight": [H, HD], "blk.0.attn_v.weight": [H, HD], "blk.0.attn_output.weight": [2 * HD, H],
                   "blk.0.ffn_gate.weight": [H, FF], "blk.0.ffn_up.weight": [H, FF], "blk.0.ffn_down.weight": [FF, H],
                   "blk.0.attn_norm.weight": [H], "blk.0.ffn_norm.weight": [H], "blk.0.attn_q_norm.weight": [HD],
                   "blk.0.attn_k_norm.weight": [HD], "blk.0.attn_conv_base": [H, 2, 2], "blk.0.ffn_conv_base": [H, 2, 2],
                   "blk.0.attn_conv_proj.weight": [H, 32], "blk.0.ffn_conv_proj.weight": [H, 32]}
        g, held = GGUFWriter(), {}
        for k, (v, ty) in kv.items():
            g.add(k, v, ty)
        for tname, shape in tensors.items():
            ty = (types or {}).get(tname, "Q4_K") if len(shape) == 2 else "F32"
            values, size = BLOCK_GEOMETRY[ty]
            data = rng.bytes(math.prod(shape) // values * size)
            g.add_raw(tname, shape, ty, data)
            held[tname] = (shape, ty, data)
        path = self.t / name
        g.write(path)
        return path, held

    def test_drafter_beside_the_model(self):
        gguf, raw = self.gguf("qwen35-q8.gguf")
        convert.convert(self.args(gguf))
        plain = json.loads(ModelFile(str(self.t / "out.basalt")).read("meta"))
        types = {"selector_predecessor.weight": "BF16", "blk.0.ffn_down.weight": "Q6_K", "blk.0.attn_v.weight": "MXFP8"}
        drafter, held = self.drafter(types=types)
        out = self.t / "with.basalt"
        convert.convert(self.args(gguf, out=str(out), drafter=str(drafter)))
        m = ModelFile(str(out))
        meta = json.loads(m.read("meta"))
        gg, tens = m.read("gguf"), meta["tensors"]
        names = {k: "dflash." + v[0] for k, v in dflash_gguf.DRAFTER_TENSORS.items()}
        names.update({"blk.0." + k: "dflash.blk.0." + v[0] for k, v in dflash_gguf.DRAFTER_LAYER.items()})
        self.assertEqual(names["fc.weight"], "dflash.fc.weight")
        self.assertEqual(names["blk.0.attn_conv_base"], "dflash.blk.0.attn_conv.base")
        self.assertEqual(set(tens), set(plain["tensors"]) | set(names.values()))
        for tname, (shape, ty, data) in held.items():
            t = tens[names[tname]]
            self.assertEqual((t["type"], t["shape"]), (ty, shape), tname)
            self.assertEqual(gg[t["offset"]:t["offset"] + t["bytes"]], data, tname)
        self.assertEqual(tens["dflash.blk.0.attn_v.weight"]["type_id"], 46)
        # the model's own tensors are the ones of a pack without the drafter, in front of the drafter's
        for tname, t in plain["tensors"].items():
            self.assertEqual(tens[tname], t, tname)
        kv = meta["gguf_kv"]
        self.assertEqual({k: v for k, v in kv.items() if ".dflash." not in k}, plain["gguf_kv"])
        self.assertEqual({k[len(P + "dflash."):]: v for k, v in kv.items() if k.startswith(P + "dflash.")}, {
            "block_count": 1, "block_size": 8, "conv_kernel": 2, "conv_group": 16, "selector_rank": 256,
            "selector_top_k": 16, "feed_forward_length": FF, "sliding_window": 2048, "attention.head_count": 2,
            "attention.head_count_kv": 1, "attention.key_length": HD, "mask_token_id": 3, "rope.freq_base": 500000.0,
            "attention.layer_norm_rms_epsilon": 0.5, "target_layers": [0, 1]})
        self.assertFalse([k for k in kv if k.startswith("dflash.")])
        self.assertEqual([s["path"] for s in meta["sources"]], ["qwen35-q8.gguf", "dflash.gguf"])
        recs = {r["name"]: r for r in meta["conversions"]["tensors"] if r["name"].startswith("dflash.")}
        self.assertEqual(set(recs), set(names.values()))
        self.assertEqual(recs["dflash.selector.pred"], {
            "name": "dflash.selector.pred", "shard": "dflash.gguf", "src_type": "BF16", "dst_type": "BF16",
            "method": "copied as stored", "exact": True, "source_name": "selector_predecessor.weight"})
        self.assertTrue(verify_pack.verify(str(out), str(gguf), 2, drafter=str(drafter)))
        self.assertFalse(verify_pack.verify(str(out), str(gguf), 2))
        self.assertFalse(verify_pack.verify(str(self.t / "out.basalt"), str(gguf), 2, drafter=str(drafter)))
        other, _ = self.drafter("other.gguf", types={"fc.weight": "Q8_0"})
        self.assertFalse(verify_pack.verify(str(out), str(gguf), 2, drafter=str(other)))

    def test_refuses_a_drafter_that_does_not_fit(self):
        gguf, _ = self.gguf("qwen35-q8.gguf")
        out = self.t / "bad.basalt"
        for needle, patch in (
            ("width or vocabulary", {"dflash.embedding_length": (2 * H, "u32")}),
            ("width or vocabulary", {"tokenizer.ggml.tokens": (TOKENS[:-1] + ["e"], "array:string")}),
            ("width or vocabulary", {"tokenizer.ggml.tokens": (TOKENS[:-1], "array:string")}),
            ("a target layer past the model's 2 layers", {"dflash.target_layers": ([1, 3], "array:i32")}),
            ("not dflash", {"general.architecture": ("qwen35", "string")}),
        ):
            drafter, _ = self.drafter("bad-dflash.gguf", patch=patch)
            with self.assertRaises(SystemExit) as cm:
                convert.convert(self.args(gguf, out=str(out), drafter=str(drafter)))
            self.assertIn(needle, str(cm.exception))
            self.assertFalse(out.exists())
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf, out=str(out), drafter=str(self.t / "none.gguf")))
        self.assertIn("no such file", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
