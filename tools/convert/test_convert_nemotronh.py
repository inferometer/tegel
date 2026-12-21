"""A tiny synthetic nemotron_h_moe (and dense nemotron_h) GGUF converted end to end: the ungated [up | down] experts,
the layer-kind pattern, Mamba/NoPE/router metadata, the pixtral tokenizer label override, OpenMDW license/notices, and
what the converter refuses."""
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
import tokenizer as T  # noqa: E402
import verify_pack  # noqa: E402
from arch import nemotronh  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile  # noqa: E402

P = "nemotron_h_moe."
PATTERN = "MEM*EM"
N_EXPERT, FF, SH_FF, H, VOCAB = 4, 32, 32, 64, 261
CONV, STATE, GROUPS, INNER, DT_RANK = 4, 4, 2, 32, 2
HEAD_DIM, N_HEAD, N_KV = 16, 2, 1
CONV_DIM = INNER + 2 * GROUPS * STATE
IN_WIDTH = 2 * INNER + 2 * GROUPS * STATE + DT_RANK
TEMPLATE = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"
# a byte-level vocabulary: the 256 byte characters, one whole word, and special/thinking literals
_special = [("<|im_start|>", 3), ("<|im_end|>", 3), (" thinking", 4), ("</think>", 4)]
TOKENS = [T.BYTE_TO_UNICODE[b] for b in range(256)] + ["hello"] + [s for s, _ in _special]
TOKEN_TYPES = [1] * 257 + [ty for _, ty in _special]
CASCADE3_PATTERN = nemotronh.CASCADE3_PATTERN


def cascade3_kv():
    """The metadata a Cascade 3 GGUF carries (no tensors): enough for license fallback and signature checks."""
    return {
        "general.architecture": "nemotron_h_moe",
        P + "block_count": 52, P + "embedding_length": 2688,
        P + "attention.head_count_kv": [1 if c == "*" else 0 for c in CASCADE3_PATTERN],
        P + "feed_forward_length": [1856 if c == "E" else 0 for c in CASCADE3_PATTERN],
        P + "attention.head_count": 32, P + "attention.key_length": 128, P + "attention.value_length": 128,
        P + "attention.layer_norm_rms_epsilon": 1e-5,
        P + "ssm.conv_kernel": 4, P + "ssm.state_size": 128, P + "ssm.group_count": 8,
        P + "ssm.inner_size": 4096, P + "ssm.time_step_rank": 64,
        P + "expert_count": 128, P + "expert_used_count": 6, P + "expert_feed_forward_length": 1856,
        P + "expert_shared_count": 1, P + "expert_shared_feed_forward_length": 3712,
        P + "expert_group_count": 1, P + "expert_group_used_count": 1,
        P + "expert_weights_norm": True, P + "expert_weights_scale": 2.5,
    }


def blocks(shape, ty):
    """Bytes for a tensor of `shape` and ggml type `ty` (Q8_0: 32 values/34 B; IQ4_NL: 32/18)."""
    n = math.prod(shape)
    per = 34 if ty == "Q8_0" else 18
    assert ty in ("Q8_0", "IQ4_NL") and n % 32 == 0
    return n // 32 * per


class NemotronHGGUFTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self._orig = convert.export_tokenizer

    def tearDown(self):
        convert.export_tokenizer = self._orig
        self.tmp.cleanup()

    # ------------------------------------------------------------------ synthetic model writer
    def gguf(self, path, *, arch="nemotron_h_moe", pattern=PATTERN, drop=(), override=(), extra=(),
             meta_patch=None, drop_meta=(), with_license=True):
        p = nemotronh.P_MOE if arch == "nemotron_h_moe" else nemotronh.P_DENSE
        n = len(pattern)
        g = GGUFWriter()
        self.raw = {}
        overrides = {name: (shape, ty, data) for name, shape, ty, data in override}
        self.meta = {}

        def meta(key, value, ty=None):
            if key in drop_meta:
                return
            if key in self.meta:
                raise AssertionError(f"duplicate metadata key {key}")
            if ty is None:
                ty = {bool: "bool", int: "u32", float: "f32", str: "string"}.get(type(value))
                if ty is None and isinstance(value, list) and value and isinstance(value[0], int):
                    ty = "array:u32"
                if ty is None and isinstance(value, list):
                    ty = "array:string"
            self.meta[key] = (value, ty)

        rng = np.random.default_rng(5)
        meta("general.architecture", arch)
        meta("general.name", "Tiny Nemotron")
        if with_license:
            meta("general.license", "other")
            meta("general.license.name", "openmdw-1.1")
            meta("general.license.link", nemotronh.OPENMDW_URL)
            meta("general.quantized_by", "Test Quant")
            meta("general.base_model.count", 1)
            meta("general.base_model.0.name", "NVIDIA Nemotron 3 Nano 30B A3B Base BF16")
            meta("general.base_model.0.organization", "Nvidia")
            meta("general.base_model.0.repo_url", "https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16")
        meta(p + "block_count", n)
        meta(p + "embedding_length", H)
        meta(p + "context_length", 4096)
        meta(p + "vocab_size", VOCAB)
        meta(p + "attention.head_count", N_HEAD)
        meta(p + "attention.head_count_kv", [N_KV if k == "*" else 0 for k in pattern])
        meta(p + "attention.key_length", HEAD_DIM)
        meta(p + "attention.value_length", HEAD_DIM)
        meta(p + "attention.layer_norm_rms_epsilon", 1e-5)
        meta(p + "attention.layer_norm_epsilon", 1e-5)
        meta(p + "rope.dimension_count", 84)       # present but unused (NoPE), as Cascade 3's GGUF has it
        meta(p + "rope.freq_base", 10000.0)
        meta(p + "ssm.conv_kernel", CONV)
        meta(p + "ssm.state_size", STATE)
        meta(p + "ssm.group_count", GROUPS)
        meta(p + "ssm.inner_size", INNER)
        meta(p + "ssm.time_step_rank", DT_RANK)
        meta(p + "feed_forward_length", [FF if k in "E-" else 0 for k in pattern])
        if arch == "nemotron_h_moe":
            meta(p + "expert_count", N_EXPERT)
            meta(p + "expert_used_count", 2)
            meta(p + "expert_feed_forward_length", FF)
            meta(p + "expert_shared_count", 1)
            meta(p + "expert_shared_feed_forward_length", SH_FF)
            meta(p + "expert_group_count", 1)
            meta(p + "expert_group_used_count", 1)
            meta(p + "expert_weights_norm", True)
            meta(p + "expert_weights_scale", 2.5)
        meta("tokenizer.ggml.model", "gpt2")
        meta("tokenizer.ggml.pre", "tekken")       # the label real nemotron_h GGUFs carry; normalized to pixtral
        meta("tokenizer.ggml.tokens", TOKENS, "array:string")
        meta("tokenizer.ggml.merges", [], "array:string")
        meta("tokenizer.ggml.token_type", TOKEN_TYPES, "array:i32")
        meta("tokenizer.ggml.bos_token_id", 257)
        meta("tokenizer.ggml.eos_token_id", 258)
        meta("tokenizer.chat_template", TEMPLATE)
        for k, (v, ty) in (meta_patch or {}).items():
            self.meta[k] = (v, ty)
        for k, (v, ty) in self.meta.items():
            g.add(k, v, ty)

        def f32(name, shape):
            if name in drop:
                return
            if name in overrides:
                sh, ty, data = overrides[name]
                g.add_raw(name, sh, ty, data)
                self.raw[name] = data
                return
            a = rng.standard_normal(shape).astype("<f4")
            g.add_f32(name, a)
            self.raw[name] = a.tobytes()

        def raw(name, shape, ty):
            if name in drop:
                return
            if name in overrides:
                sh, ty2, data = overrides[name]
                g.add_raw(name, sh, ty2, data)
                self.raw[name] = data
                return
            data = rng.bytes(blocks(shape, ty))
            g.add_raw(name, shape, ty, data)
            self.raw[name] = data

        f32("output_norm.weight", [H])
        raw("token_embd.weight", [H, VOCAB], "Q8_0")
        raw("output.weight", [H, VOCAB], "Q8_0")
        for l, k in enumerate(pattern):
            b = f"blk.{l}."
            f32(b + "attn_norm.weight", [H])
            if k == "M":
                raw(b + "ssm_in.weight", [H, IN_WIDTH], "Q8_0")
                raw(b + "ssm_out.weight", [INNER, H], "Q8_0")
                f32(b + "ssm_conv1d.weight", [CONV, CONV_DIM])
                f32(b + "ssm_conv1d.bias", [CONV_DIM])
                f32(b + "ssm_a", [1, DT_RANK])
                f32(b + "ssm_d", [1, DT_RANK])
                f32(b + "ssm_dt.bias", [DT_RANK])
                f32(b + "ssm_norm.weight", [INNER // GROUPS, GROUPS])
            elif k == "*":
                raw(b + "attn_q.weight", [H, N_HEAD * HEAD_DIM], "Q8_0")
                raw(b + "attn_k.weight", [H, N_KV * HEAD_DIM], "Q8_0")
                raw(b + "attn_v.weight", [H, N_KV * HEAD_DIM], "Q8_0")
                raw(b + "attn_output.weight", [N_HEAD * HEAD_DIM, H], "Q8_0")
            elif k == "E":
                f32(b + "ffn_gate_inp.weight", [H, N_EXPERT])
                f32(b + "exp_probs_b.bias", [N_EXPERT])
                raw(b + "ffn_up_exps.weight", [H, FF, N_EXPERT], "Q8_0")
                raw(b + "ffn_down_exps.weight", [FF, H, N_EXPERT], "IQ4_NL")
                raw(b + "ffn_up_shexp.weight", [H, SH_FF], "Q8_0")
                raw(b + "ffn_down_shexp.weight", [SH_FF, H], "Q8_0")
            else:
                raw(b + "ffn_up.weight", [H, FF], "Q8_0")
                raw(b + "ffn_down.weight", [FF, H], "Q8_0")
        for name, shape, ty, data in extra:
            g.add_raw(name, shape, ty, data)
            self.raw[name] = data
        return g.write(path)

    def args(self, gguf, out=None, **kw):
        d = dict(gguf=[str(gguf)], mmproj=None, out=str(out or self.t / "out.basalt"), mtp_source=None, mtp_dense=None,
                 draft_vocab=None, profile=None, profile_from=None, hc8=None, name="Tiny", compat_bf16=False,
                 no_vision=False, force=False, sections_from=None, hf_dir=None, dspark=None)
        d.update(kw)
        return type("A", (), d)()

    def build(self, **kw):
        gguf = self.gguf(self.t / "tiny.gguf", **kw)
        out = self.t / "out.basalt"
        convert.convert(self.args(gguf, out))
        return gguf, ModelFile(str(out)), json.loads(ModelFile(str(out)).read("meta"))

    def refused(self, needle, **kw):
        gguf = self.gguf(self.t / "bad.gguf", **kw)
        out = self.t / "bad.basalt"
        out.unlink(missing_ok=True)
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf, out))
        self.assertIn(needle, str(cm.exception))
        self.assertFalse(out.exists())

    # ------------------------------------------------------------------ successful conversion
    def test_sections_meta_and_experts(self):
        gguf, m, meta = self.build()
        self.assertEqual(set(m.names()), {
            "tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/token_type.json", "tokenizer/tokenizer.json",
            "tokenizer/chat_template.jinja", "dense", "dense.index", "experts", "experts.layout", "gguf", "meta"})
        self.assertEqual(meta["arch"], "nemotronh")
        self.assertEqual(meta["geometry"]["layer_kinds"], PATTERN)
        self.assertEqual(meta["geometry"]["ssm.inner_size"], INNER)
        self.assertEqual(meta["geometry"]["rope.dimension_count"], 84)   # ignored, kept as source metadata
        self.assertEqual(meta["mamba"]["layers"], 3)
        self.assertEqual(meta["mamba"]["in_proj_width"], IN_WIDTH)
        self.assertEqual(meta["mamba"]["in_proj_split"], ["z", "xBC", "dt"])
        self.assertEqual(meta["mamba"]["xbc_split"], ["x", "B", "C"])
        self.assertEqual((meta["mamba"]["heads"], meta["mamba"]["head_dim"], meta["mamba"]["groups"],
                          meta["mamba"]["group_size"]), (DT_RANK, INNER // DT_RANK, GROUPS, INNER // GROUPS))
        self.assertEqual(meta["mamba"]["dt_clamp"], None)
        self.assertTrue(meta["attention"]["nope"])
        self.assertIsNone(meta["attention"]["rope"])
        self.assertFalse(meta["attention"]["qk_norm"])
        self.assertEqual(meta["router"]["score"], "sigmoid")
        self.assertTrue(meta["router"]["bias_after_score"])
        self.assertEqual(meta["router"]["selection_bias"], "exp_probs_b.bias")
        self.assertTrue(meta["router"]["normalize_topk"])
        self.assertEqual(meta["router"]["routed_scaling_factor"], 2.5)
        self.assertEqual((meta["router"]["top_k"], meta["router"]["expert_count"]), (2, N_EXPERT))
        self.assertFalse(meta["experts"]["gated"])
        self.assertEqual(meta["experts"]["activation"], "relu2")
        self.assertEqual(meta["experts"]["roles"], ["up", "down"])
        self.assertEqual(meta["experts"]["shared_count"], 1)
        self.assertEqual(meta["experts"]["blob_order"], ["up", "down"])
        self.assertEqual(meta["activation"]["moe"], "relu2")
        self.assertIsNone(meta["vision"])
        self.assertIsNone(meta["mtp"])
        # license text + notices of origin retained, quantizer recorded
        lic = meta["license"]
        self.assertEqual(lic["name"], "OpenMDW License Agreement, version 1.1")
        self.assertEqual(lic["id"], "OpenMDW-1.1")
        self.assertEqual(lic["url"], nemotronh.OPENMDW_URL)
        self.assertIn("If you distribute any portion of the Model Materials", lic["text"])
        self.assertEqual(lic["quantized_by"], "Test Quant")
        self.assertEqual(lic["notices"][0]["repo_url"],
                         "https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16")
        # sampling defaults filled in when the GGUF carries none
        self.assertEqual(meta["gguf_kv"]["general.sampling.temp"], 1.0)
        self.assertEqual(meta["gguf_kv"]["general.sampling.top_p"], 0.95)
        self.assertEqual(meta["gguf_kv"]["general.sampling.top_k"], 0)
        # tokenizer: tekken label normalized to pixtral, template carried
        cfg = json.loads(m.read("tokenizer/tokenizer.json"))
        self.assertEqual(cfg["pre"], "pixtral")
        self.assertEqual(cfg["pre_patterns"], T.PIXTRAL_PATTERNS)
        self.assertIn("PIXTRAL", cfg["pre_pattern_source"])
        self.assertEqual(m.read("tokenizer/chat_template.jinja").decode(), TEMPLATE)
        self.assertEqual(meta["gguf_kv"]["tokenizer.ggml.pre"], "tekken")   # source metadata preserved
        # experts: two ungated matrices per expert, blob [up | down], only MoE layers listed (1 and 4)
        up_per = blocks([H, FF, N_EXPERT], "Q8_0") // N_EXPERT
        dn_per = blocks([FF, H, N_EXPERT], "IQ4_NL") // N_EXPERT
        blob = up_per + dn_per
        lines = [l for l in m.read("experts.layout").decode().splitlines() if not l.startswith("#")]
        self.assertEqual(lines, [f"1 8 20 0 {blob}", f"4 8 20 {N_EXPERT * blob} {blob}"])
        data = m.read("experts")
        for li, l in enumerate((1, 4)):
            up, dn = self.raw[f"blk.{l}.ffn_up_exps.weight"], self.raw[f"blk.{l}.ffn_down_exps.weight"]
            for e in range(N_EXPERT):
                got = data[(li * N_EXPERT + e) * blob:(li * N_EXPERT + e + 1) * blob]
                self.assertEqual(got, up[e * up_per:(e + 1) * up_per] + dn[e * dn_per:(e + 1) * dn_per])
        self.assertTrue(verify_pack.verify(str(self.t / "out.basalt"), str(gguf)))

    def test_dense_nemotron_h_alias(self):
        gguf, m, meta = self.build(arch="nemotron_h", pattern="M-*")
        self.assertEqual(meta["arch"], "nemotronh")
        self.assertEqual(meta["geometry"]["layer_kinds"], "M-*")
        self.assertIsNone(meta["experts"])
        self.assertIsNone(meta["router"])
        self.assertNotIn("experts", m.names())
        self.assertEqual(meta["mamba"]["layers"], 1)
        cfg = json.loads(m.read("tokenizer/tokenizer.json"))
        self.assertEqual(cfg["pre"], "pixtral")
        self.assertTrue(verify_pack.verify(str(self.t / "out.basalt"), str(gguf)))

    def test_arch_aliases_are_one_rule(self):
        a = A.for_architecture("nemotron_h_moe")
        self.assertEqual(a.name, "nemotronh")
        self.assertIs(A.for_architecture("nemotron_h"), a)
        self.assertIs(A.for_architecture("nemotronh"), a)
        self.assertEqual(a.expert_roles, ("up", "down"))

    def test_license_declared_and_cascade3_default(self):
        arch = nemotronh.NemotronH()
        lic = arch.license({"general.license.name": "openmdw-1.1", "general.license.link": nemotronh.OPENMDW_URL})
        self.assertEqual((lic["name"], lic["id"], lic["url"]), (nemotronh.OPENMDW_NAME, "OpenMDW-1.1",
                                                               nemotronh.OPENMDW_URL))
        self.assertEqual(lic["text"], nemotronh.OPENMDW_TEXT)
        self.assertNotIn("notices", lic)
        self.assertNotIn("base_model_license", lic)
        # Cascade 3 without a license key: defaults to OpenMDW 1.1 with the base-model notice retained
        lic = arch.license(cascade3_kv())
        self.assertEqual(lic["name"], nemotronh.OPENMDW_NAME)
        self.assertEqual(lic["text"], nemotronh.OPENMDW_TEXT)
        self.assertEqual(lic["model"], "Nemotron-Labs-Cascade-3-30B-A3B")
        self.assertEqual(lic["base_model_license"], "NVIDIA Nemotron Open Model License")
        self.assertEqual(lic["notices"][0], {
            "name": "NVIDIA Nemotron 3 Nano 30B A3B Base BF16", "organization": "Nvidia",
            "repo_url": "https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16",
            "license": "NVIDIA Nemotron Open Model License"})
        # a different nemotron metadata without a license does not pretend to be OpenMDW
        other = arch.license({"general.architecture": "nemotron_h_moe", P + "block_count": 8})
        self.assertEqual(other["name"], "see the model card")

    def test_sampling_defaults_do_not_override_source(self):
        gguf, m, meta = self.build(meta_patch={
            "general.sampling.temp": (0.7, "f32"), "general.sampling.top_p": (0.8, "f32"),
            "general.sampling.top_k": (40, "i32")})
        self.assertAlmostEqual(meta["gguf_kv"]["general.sampling.temp"], 0.7, places=6)
        self.assertAlmostEqual(meta["gguf_kv"]["general.sampling.top_p"], 0.8, places=6)
        self.assertEqual(meta["gguf_kv"]["general.sampling.top_k"], 40)

    # ------------------------------------------------------------------ refusals
    def test_missing_layer_tensor_refused(self):
        self.refused("blk.0.ssm_d", drop=("blk.0.ssm_d",))

    def test_gate_expert_tensor_refused(self):
        data = b"\0" * blocks([H, FF, N_EXPERT], "Q8_0")
        self.refused("blk.1.ffn_gate_exps.weight",
                     extra=[("blk.1.ffn_gate_exps.weight", [H, FF, N_EXPERT], "Q8_0", data)])

    def test_attention_qk_norm_refused(self):
        data = np.ones(HEAD_DIM, dtype="<f4").tobytes()
        self.refused("blk.3.attn_q_norm.weight",
                     extra=[("blk.3.attn_q_norm.weight", [HEAD_DIM], "F32", data)])

    def test_wrong_tensor_shape_refused(self):
        data = b"\0" * blocks([H, IN_WIDTH - 1], "Q8_0")
        self.refused("blk.0.ssm_in.weight",
                     override=[("blk.0.ssm_in.weight", [H, IN_WIDTH - 1], "Q8_0", data)])

    def test_non_f32_norm_refused(self):
        data = b"\0" * (H * 2)
        self.refused("blk.0.attn_norm.weight",
                     override=[("blk.0.attn_norm.weight", [H], "BF16", data)])

    def test_router_metadata_refused(self):
        self.refused("router keeps 5 of 4 experts",
                     meta_patch={(P + "expert_used_count"): (5, "u32")})
        self.refused("lists 5 layers",
                     meta_patch={(P + "attention.head_count_kv"): ([0, 1, 0, 0, 1], "array:u32")})
        self.refused("nextn_predict_layers",
                     meta_patch={(P + "nextn_predict_layers"): (1, "u32")})

    def test_missing_mamba_metadata_refused(self):
        self.refused("ssm.state_size", drop_meta=(P + "ssm.state_size",))


class PixtralTokenizerTest(unittest.TestCase):
    """The pixtral split: single digits, no contractions, ignore_merges, and the nemotron tekken->pixtral label."""

    def test_pixtral_split_and_ignore_merges(self):
        tokens = [T.BYTE_TO_UNICODE[b] for b in range(256)] + ["hello"]
        tk = T.Tokenizer(tokens, [], [1] * len(tokens), pre="pixtral")
        self.assertTrue(tk.ignore_merges)
        self.assertEqual(tk._split("1234567890"), list("1234567890"))
        self.assertEqual(tk._split("2026-12-22"), list("2026-12-22"))
        self.assertEqual(tk._split("Hello, world!"), ["Hello", ",", " world", "!"])
        self.assertEqual(tk._split("it's"), ["it", "'s"])
        # ignore_merges: a piece that is a vocabulary entry is one token
        self.assertEqual(tk.encode("hello"), [tokens.index("hello")])
        # the 3-digit tekken/mistral5 pattern splits the same text differently
        m5 = T.Tokenizer(tokens, [], [1] * len(tokens), pre="mistral5")
        self.assertEqual(m5._split("1234567890"), ["1", "234", "567", "890"])
        self.assertEqual(tk._split("1234567890"), ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"])

    def test_extract_normalizes_nemotron_tekken_label(self):
        tokens = [T.BYTE_TO_UNICODE[b] for b in range(256)] + ["hello"]
        md = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.merges": [],
              "tokenizer.ggml.token_type": [1] * len(tokens), "tokenizer.ggml.pre": "tekken",
              "general.architecture": "nemotron_h_moe"}
        with tempfile.TemporaryDirectory() as d:
            cfg = T.extract_metadata(md, d)
        self.assertEqual(cfg["pre"], "pixtral")
        self.assertEqual(cfg["pre_patterns"], T.PIXTRAL_PATTERNS)
        self.assertIn("PIXTRAL", cfg["pre_pattern_source"])
        # without the nemotron architecture `tekken` remains the 3-digit Mistral 5 split
        md2 = dict(md, **{"general.architecture": "other"})
        with tempfile.TemporaryDirectory() as d:
            cfg2 = T.extract_metadata(md2, d)
        self.assertEqual(cfg2["pre"], "tekken")
        self.assertEqual(cfg2["pre_patterns"], T.MISTRAL5_PATTERNS)

    def test_from_metadata_normalizes_and_ignores_merges(self):
        tokens = [T.BYTE_TO_UNICODE[b] for b in range(256)] + ["hello"]
        md = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.merges": [],
              "tokenizer.ggml.token_type": [1] * len(tokens), "tokenizer.ggml.pre": "tekken",
              "general.architecture": "nemotron_h_moe"}
        tk = T.Tokenizer.from_metadata(md)
        self.assertEqual(tk.pre, "pixtral")
        self.assertTrue(tk.ignore_merges)
        self.assertEqual(tk.encode("hello"), [tokens.index("hello")])
        self.assertEqual(tk._split("12"), ["1", "2"])


if __name__ == "__main__":
    unittest.main()
