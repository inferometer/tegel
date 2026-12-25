"""Synthetic GGUF -> mistral5 pack tests for tools/convert/arch/mistral5.py.

    python3 -m unittest discover -s tools/convert -p 'test_convert_mistral5.py'

The synthetic nemochonk GGUF has four blocks covering the four shapes the real 40-block model has: a GDP mixer with a
dense MLP, a sparse-attention mixer with a shortcut MoE, a GDP mixer with a shortcut MoE, and a GDP mixer alone.
It exercises the 72-character-style pattern rebuild, inverse converted forms (hc read/write/mix, ssm_a, the
Householder row order, conv1d split), MXFP8/BF16/F32 pack forms, MXFP4 expert preservation and compat re-encoding,
tokenizer/license/meta, dry-run, verify and the refusals."""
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
import checkpoint_mistral5 as CM5  # noqa: E402
import ggufq  # noqa: E402
import mistral5_gguf as GM  # noqa: E402
import mistral5_plan as GP  # noqa: E402
import model_sections as S  # noqa: E402
import tokenizer as T  # noqa: E402
import verify_pack  # noqa: E402
from arch import mistral5 as M5  # noqa: E402
from checkpoint_experts import mxfp4_rows  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile  # noqa: E402

H = 128
HEADS = 2
HEAD_DIM = 128
IDX_HEADS = 2
IDX_DIM = 128
GDP_HEADS = 2
GDP_K = 64
GDP_V = 64
GDP_N = 2
CONV = 4
LATENT = 64
FF = 128
DENSE_FF = 128
N_EXPERT = 4
EXPERT_USED = 2
VOCAB = 8
STREAMS = 3
CONV_Q, CONV_K, CONV_V = GDP_HEADS * GDP_K, GDP_HEADS * GDP_N * GDP_K, GDP_HEADS * GDP_N * GDP_V
GDP_OUT = GDP_HEADS * GDP_V
Q_ROWS = HEADS * HEAD_DIM
TOKENS = ["<unk>", "<s>", "</s>", "<pad>", "a", "b", "c", "d"]
TEMPLATE = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"
PATTERN = "M-*EMEM"


def reorder_fwd(arr, heads, n):
    rows, cols = arr.shape
    return arr.reshape(heads, n, rows // (heads * n), cols).transpose(1, 0, 2, 3).reshape(rows, cols)


def bf16_round(x):
    return ggufq.quantize(np.asarray(x, dtype=np.float32), ggufq.GGMLQuantizationType.BF16)


def bf16_f32(x):
    return _decode_bf16(bf16_round(x))


def _decode_bf16(raw):
    return (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)


def add_meta(g, *, nextn=0, vision=False):
    g.add("general.architecture", "nemochonk")
    g.add("general.name", "NemoChonk-Tiny")
    g.add("general.license", "other")
    g.add("general.license.name", "mistral-5-ecosystem-open-weight-license")
    g.add("general.license.link", "https://example.invalid/LICENSE.md")
    g.add("general.quantized_by", "Test Quant")
    g.add("nemochonk.block_count", 4)
    g.add("nemochonk.context_length", 4096)
    g.add("nemochonk.embedding_length", H)
    g.add("nemochonk.feed_forward_length", [DENSE_FF, 0, 0, 0])
    g.add("nemochonk.expert_feed_forward_length", [0, FF, FF, 0])
    g.add("nemochonk.attention.head_count", HEADS)
    g.add("nemochonk.attention.head_count_kv", [0, 1, 0, 0])
    g.add("nemochonk.attention.key_length", HEAD_DIM)
    g.add("nemochonk.attention.value_length", HEAD_DIM)
    g.add("nemochonk.attention.layer_norm_rms_epsilon", 1e-5)
    g.add("nemochonk.attention.layer_norm_epsilon", 1e-6)
    g.add("nemochonk.attention.indexer.head_count", IDX_HEADS)
    g.add("nemochonk.attention.indexer.key_length", IDX_DIM)
    g.add("nemochonk.attention.indexer.top_k", 256)
    g.add("nemochonk.expert_count", N_EXPERT)
    g.add("nemochonk.expert_used_count", EXPERT_USED)
    g.add("nemochonk.expert_shared_count", 1)
    g.add("nemochonk.expert_weights_scale", 3.16)
    g.add("nemochonk.moe_latent_size", LATENT)
    g.add("nemochonk.hyper_connection.count", STREAMS)
    g.add("nemochonk.ssm.conv_kernel", CONV)
    g.add("nemochonk.ssm.group_count", GDP_HEADS)
    g.add("nemochonk.ssm.state_size", GDP_K)
    g.add("nemochonk.ssm.time_step_rank", GDP_HEADS)
    g.add("nemochonk.ssm.inner_size", GDP_HEADS * GDP_V)
    g.add("nemochonk.router_bias_space", "score")
    g.add("nemochonk.vocab_size", VOCAB)
    if nextn:
        g.add("nemochonk.nextn_predict_layers", nextn)
    if vision:
        g.add("nemochonk.vision.block_count", 1)
    g.add("tokenizer.ggml.model", "gpt2")
    g.add("tokenizer.ggml.pre", "tekken-num3")
    g.add("tokenizer.ggml.tokens", TOKENS)
    g.add("tokenizer.ggml.merges", [], "array:string")
    g.add("tokenizer.ggml.token_type", [3, 3, 3, 3, 1, 1, 1, 1])
    g.add("tokenizer.ggml.bos_token_id", 1)
    g.add("tokenizer.ggml.eos_token_id", 2)
    g.add("tokenizer.ggml.padding_token_id", 3)
    g.add("tokenizer.ggml.unknown_token_id", 0)
    g.add("tokenizer.ggml.add_bos_token", True)
    g.add("tokenizer.chat_template", TEMPLATE)
    g.add("general.sampling.temp", 1.0)
    g.add("general.sampling.top_p", 1.0)
    g.add("general.sampling.min_p", 0.005)


class Synth:
    """Holds the source values and writes the tiny nemochonk GGUF."""

    def __init__(self, seed=7, experts_mode=("mxfp4", "mxfp4"), router_exact=True):
        self.rng = np.random.default_rng(seed)
        self.raw = {}
        self.expected = {}
        self.experts_mode = list(experts_mode)
        self.router_exact = router_exact
        self.g = GGUFWriter()
        self.kinds = {}   # types other than Q8_0, by tensor
        add_meta(self.g)
        self.add_meta_defaults()

    def add_meta_defaults(self):
        pass

    def add_raw(self, name, shape, ty, data):
        self.raw[name] = bytes(data)
        self.g.add_raw(name, list(shape), ty, data)

    def add_f32_mat(self, name, arr, shape):
        self.add_raw(name, shape, "F32", np.ascontiguousarray(arr, dtype="<f4").tobytes())

    def add_q8_mat(self, name, arr, shape):
        ty = self.kinds.get(name, "Q8_0")
        # any bytes will do for another type: they are only copied
        data = S.q8_0(np.asarray(arr, dtype=np.float32).reshape(-1)) if ty == "Q8_0" else self.rng.bytes(GP.type_bytes(ty, shape[::-1]))
        self.add_raw(name, shape, ty, data)
        return data

    def add_bf16_mat(self, name, arr, shape):
        data = bf16_round(np.asarray(arr, dtype=np.float32).reshape(-1))
        self.add_raw(name, shape, "BF16", data)

    def add_f16_mat(self, name, arr, shape):
        self.add_raw(name, shape, "F16", np.asarray(arr, dtype="<f2").tobytes())

    def make(self):
        rng = self.rng
        # globals
        tok = rng.standard_normal((VOCAB, H)).astype(np.float32) * 0.02
        self.add_q8_mat("token_embd.weight", tok, [H, VOCAB])
        out = rng.standard_normal((VOCAB, H)).astype(np.float32) * 0.02
        self.add_q8_mat("output.weight", out, [H, VOCAB])
        onorm = rng.standard_normal(H).astype(np.float32)
        self.add_f32_mat("output_norm.weight", onorm, [H])
        head_logit = rng.standard_normal(STREAMS).astype(np.float32)
        self.expected["read_logit"] = head_logit
        head_sig = 1.0 / (1.0 + np.exp(-head_logit.astype(np.float64)))
        self.add_f32_mat("hc_head_read.weight", head_sig.astype(np.float32), [STREAMS])
        # blocks: 0 GDP+MLP, 1 SDSA+MoE, 2 GDP+MoE, 3 GDP none
        for bid, kind, ffn in ((0, "gdp", "mlp"), (1, "sdsa", "moe"), (2, "gdp", "moe"), (3, "gdp", "none")):
            b = f"blk.{bid}."
            if kind == "gdp":
                self.gdp_block(b, bid, with_moe=(ffn == "moe"))
            else:
                self.sdsa_block(b, bid)
            if ffn in ("moe", "mlp"):
                self.ffn_block(b, bid, ffn in ("moe", "mlp"), moe=(ffn == "moe"), moe_ord=(0 if ffn == "moe" and kind == "sdsa" else 1))
        return self

    def conn_port(self, b, tag, kind):
        rng = self.rng
        read_logit = rng.standard_normal(STREAMS).astype(np.float32)
        write_logit = rng.standard_normal(STREAMS).astype(np.float32)
        ret_logit = rng.standard_normal(STREAMS).astype(np.float32) * 0.5
        self.expected[b + tag + "_logits"] = (read_logit, write_logit, ret_logit)
        read_sig = 1.0 / (1.0 + np.exp(-read_logit.astype(np.float64)))
        write_sig = 2.0 / (1.0 + np.exp(-write_logit.astype(np.float64)))
        mf0 = 0.1
        diag = 1.0 - mf0 / (1.0 + np.exp(ret_logit.astype(np.float64)))
        self.add_f32_mat(b + f"hc_{tag}_read.weight", read_sig.astype(np.float32), [STREAMS])
        self.add_f32_mat(b + f"hc_{tag}_write.weight", write_sig.astype(np.float32), [STREAMS])
        self.add_f32_mat(b + f"hc_{tag}_mix.weight", np.diag(diag).astype(np.float32), [STREAMS, STREAMS])

    def gdp_block(self, b, bid, with_moe=False):
        rng = self.rng
        self.conn_port(b, "attn", "gdp")
        an = rng.standard_normal(H).astype(np.float32)
        self.add_f32_mat(b + "attn_norm.weight", an, [H])
        wq = rng.standard_normal((CONV_Q, H)).astype(np.float32) * 0.02
        wk_rel = rng.standard_normal((CONV_K, H)).astype(np.float32) * 0.02
        wv_rel = rng.standard_normal((CONV_V, H)).astype(np.float32) * 0.02
        wg = rng.standard_normal((GDP_OUT, H)).astype(np.float32) * 0.02
        wo = rng.standard_normal((H, GDP_OUT)).astype(np.float32) * 0.02
        wk = reorder_fwd(wk_rel, GDP_HEADS, GDP_N)
        wv = reorder_fwd(wv_rel, GDP_HEADS, GDP_N)
        self.expected[b + "gdp_in_release"] = np.concatenate([wq, wk_rel, wv_rel, wg], axis=0)
        self.expected[b + "gdp_out_release"] = wo
        q8 = self.add_q8_mat
        q8(b + "attn_q.weight", wq, [H, CONV_Q])
        q8(b + "attn_k.weight", wk, [H, CONV_K])
        q8(b + "attn_v.weight", wv, [H, CONV_V])
        q8(b + "attn_gate.weight", wg, [H, GDP_OUT])
        q8(b + "attn_output.weight", wo, [GDP_OUT, H])
        # conv1d: release q/k/v [rows, CONV] concatenated after reorder of k/v
        qc = rng.standard_normal((CONV_Q, CONV)).astype(np.float32) * 0.02
        kc_rel = rng.standard_normal((CONV_K, CONV)).astype(np.float32) * 0.02
        vc_rel = rng.standard_normal((CONV_V, CONV)).astype(np.float32) * 0.02
        kc = reorder_fwd(kc_rel, GDP_HEADS, GDP_N)
        vc = reorder_fwd(vc_rel, GDP_HEADS, GDP_N)
        cgg = np.concatenate([qc, kc, vc], axis=0)
        self.expected[b + "conv_release"] = np.concatenate([qc, kc_rel, vc_rel], axis=0)
        self.add_f32_mat(b + "ssm_conv1d.weight", cgg, [CONV, CONV_Q + CONV_K + CONV_V])
        # alpha/beta decay+householder weights (beta reordered)
        alpha = rng.standard_normal((GDP_HEADS, H)).astype(np.float32) * 0.02
        beta_rel = rng.standard_normal((GDP_HEADS * GDP_N, H)).astype(np.float32) * 0.02
        beta = reorder_fwd(beta_rel, GDP_HEADS, GDP_N)
        self.expected[b + "gdp_ab_release"] = np.concatenate([alpha, beta_rel], axis=0)
        q8(b + "ssm_alpha.weight", alpha, [H, GDP_HEADS])
        q8(b + "ssm_beta.weight", beta, [H, GDP_HEADS * GDP_N])
        a_log = rng.uniform(-0.5, 1.5, size=GDP_HEADS).astype(np.float32)
        self.expected[b + "a_log_release"] = a_log
        self.add_f32_mat(b + "ssm_a.weight", (-np.exp(a_log)).astype(np.float32), [GDP_HEADS])
        dt_bias = rng.standard_normal(GDP_HEADS).astype(np.float32) * 0.5
        self.add_f32_mat(b + "ssm_dt.bias", dt_bias, [GDP_HEADS])
        norm = rng.standard_normal(GDP_OUT).astype(np.float32)
        self.add_f32_mat(b + "ssm_norm.weight", norm, [GDP_OUT])

    def sdsa_block(self, b, bid):
        rng = self.rng
        self.conn_port(b, "attn", "sdsa")
        self.add_f32_mat(b + "attn_norm.weight", rng.standard_normal(H).astype(np.float32), [H])
        wq = rng.standard_normal((Q_ROWS, H)).astype(np.float32) * 0.02
        wk = rng.standard_normal((HEAD_DIM, H)).astype(np.float32) * 0.02
        wv = rng.standard_normal((HEAD_DIM, H)).astype(np.float32) * 0.02
        wo = rng.standard_normal((H, Q_ROWS)).astype(np.float32) * 0.02
        self.expected[b + "attn_qkv_release"] = np.concatenate([wq, wk, wv], axis=0)
        q8 = self.add_q8_mat
        q8(b + "attn_q.weight", wq, [H, Q_ROWS])
        q8(b + "attn_k.weight", wk, [H, HEAD_DIM])
        q8(b + "attn_v.weight", wv, [H, HEAD_DIM])
        q8(b + "attn_output.weight", wo, [Q_ROWS, H])
        iq = rng.standard_normal((IDX_HEADS * IDX_DIM, H)).astype(np.float32) * 0.02
        ik = rng.standard_normal((IDX_DIM, H)).astype(np.float32) * 0.02
        ip = rng.standard_normal((IDX_HEADS, H)).astype(np.float32) * 0.02
        self.expected[b + "idx_q_release"] = iq
        self.expected[b + "idx_kw_release"] = np.concatenate([ik, ip], axis=0)
        q8(b + "indexer.attn_q_b.weight", iq, [H, IDX_HEADS * IDX_DIM])
        q8(b + "indexer.attn_k.weight", ik, [H, IDX_DIM])
        self.add_f32_mat(b + "indexer.proj.weight", ip, [H, IDX_HEADS])
        self.add_f32_mat(b + "indexer.q_norm.weight", rng.standard_normal(H).astype(np.float32), [H])
        self.add_f32_mat(b + "indexer.q_norm.bias", rng.standard_normal(H).astype(np.float32), [H])
        self.add_f32_mat(b + "indexer.k_norm.weight", rng.standard_normal(IDX_DIM).astype(np.float32), [IDX_DIM])
        self.add_f32_mat(b + "indexer.k_norm.bias", rng.standard_normal(IDX_DIM).astype(np.float32), [IDX_DIM])

    def ffn_block(self, b, bid, has_ffn, moe=False, moe_ord=0):
        rng = self.rng
        self.add_f32_mat(b + "ffn_norm.weight", rng.standard_normal(H).astype(np.float32), [H])
        self.conn_port(b, "ffn", "mlp" if not moe else "moe")
        if moe:
            ml = rng.standard_normal(STREAMS).astype(np.float32)
            self.expected[b + "moe_logit"] = ml
            self.add_f32_mat(b + "hc_moe_read.weight", (1.0 / (1.0 + np.exp(-ml.astype(np.float64)))).astype(np.float32), [STREAMS])
            self.add_f32_mat(b + "ffn_pre_exp_norm.weight", rng.standard_normal(H).astype(np.float32), [H])
            wgt = rng.standard_normal((N_EXPERT, H)).astype(np.float32) * 0.1
            if self.router_exact:
                wgt = _decode_bf16(bf16_round(wgt.reshape(-1))).reshape(wgt.shape)
            self.expected[b + "router_release"] = wgt
            self.add_f32_mat(b + "ffn_gate_inp.weight", wgt, [H, N_EXPERT])
            self.add_f32_mat(b + "exp_probs_b.bias", rng.standard_normal(N_EXPERT).astype(np.float32), [N_EXPERT])
            ld = rng.standard_normal((LATENT, H)).astype(np.float32) * 0.02
            lu = rng.standard_normal((H, LATENT)).astype(np.float32) * 0.02
            self.add_q8_mat(b + "ffn_latent_down.weight", ld, [H, LATENT])
            self.add_q8_mat(b + "ffn_latent_up.weight", lu, [H, LATENT][::-1])
            self.add_f32_mat(b + "ffn_routed_norm.weight", rng.standard_normal(LATENT).astype(np.float32), [LATENT])
            su = rng.standard_normal((FF, H)).astype(np.float32) * 0.02
            sd = rng.standard_normal((H, FF)).astype(np.float32) * 0.02
            self.add_q8_mat(b + "ffn_up_shexp.weight", su, [H, FF])
            self.add_q8_mat(b + "ffn_down_shexp.weight", sd, [FF, H])
            mode = self.experts_mode[moe_ord] if moe_ord < len(self.experts_mode) else "mxfp4"
            for role, rows, cols in (("up", FF, LATENT), ("down", LATENT, FF)):
                n = f"ffn_{role}_exps.weight"
                if mode == "mxfp4":
                    chunks = []
                    for e in range(N_EXPERT):
                        codes = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
                        scales = rng.integers(1, 255, size=(rows, cols // 32), dtype=np.uint8)
                        chunks.append(mxfp4_rows(codes, scales).tobytes())
                    shape = [cols, rows, N_EXPERT]
                    self.add_raw(b + n, shape, "MXFP4", b"".join(chunks))
                    self.expected[b + n + "_per"] = cols * rows // 32 * 17
                else:
                    vals = rng.standard_normal((N_EXPERT, rows, cols)).astype(np.float32) * 0.02
                    # q8_0 needs the flat layout expert-major; shape is [cols, rows, N_EXPERT]
                    data = S.q8_0(vals.reshape(-1))
                    self.add_raw(b + n, [cols, rows, N_EXPERT], "Q8_0", data)
                    self.expected[b + n + "_vals"] = vals
        else:
            fu = rng.standard_normal((DENSE_FF, H)).astype(np.float32) * 0.02
            fd = rng.standard_normal((H, DENSE_FF)).astype(np.float32) * 0.02
            self.add_q8_mat(b + "ffn_up.weight", fu, [H, DENSE_FF])
            self.add_q8_mat(b + "ffn_down.weight", fd, [DENSE_FF, H])

    def write(self, path):
        self.g.write(path)
        return path


class ExactProj(Synth):
    """The indexer's F32 weights hold BF16 values, as in Unsloth's files: without --compat-bf16 the dense tensors convert."""

    def add_f32_mat(self, name, arr, shape):
        if name.endswith("indexer.proj.weight"):
            arr = _decode_bf16(bf16_round(arr.reshape(-1))).reshape(arr.shape)
        super().add_f32_mat(name, arr, shape)


def make_gguf(path, **kw):
    s = Synth(**kw).make()
    s.write(path)
    return s


class Mistral5GGUFTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def args(self, gguf, **kw):
        d = dict(gguf=[str(gguf)], out=str(self.t / "out.basalt"), name=None, compat_bf16=False, no_vision=False,
                 force=False, dry_run=False, workers=2, sections_from=None, mtp_source=None, mtp_dense=None,
                 draft_vocab=None, mmproj=None, hf_dir=None, dspark=None, dfly=None, dmtp=None, drafter=None)
        d.update(kw)
        return type("A", (), d)()

    def convert(self, s=None, gguf=None, synth_kw=None, **kw):
        if gguf is None:
            gguf = self.t / "tiny.gguf"
            if s is None:
                s = make_gguf(gguf, **(synth_kw or {}))
            elif not gguf.exists():
                s.write(gguf)
        convert.convert(self.args(gguf, **kw))
        return s, gguf

    # ------------------------------------------------------------------ registration / metadata
    def test_registration_and_metadata(self):
        a = A.for_architecture("nemochonk")
        self.assertEqual(a.name, "mistral5")
        self.assertIs(A.for_architecture("mistral5"), a)
        self.assertEqual(a.form_of("blk.0.attn_norm.weight"), "F32")
        self.assertEqual(a.form_of("blk.0.attn_q.weight"), "MXFP8")
        self.assertEqual(a.form_of("blk.0.ssm_alpha.weight"), "BF16")
        self.assertEqual(a.form_of("blk.0.ffn_up_exps.weight"), "MXFP4")
        self.assertEqual(a.sampling_kv["general.sampling.min_p"], 0.005)
        self.assertEqual(a.license({"general.license.link": "x", "general.quantized_by": "Q"})["name"],
                         "Mistral 5 Ecosystem Open-Weight License")
        gguf = self.t / "named.gguf"
        make_gguf(gguf).write(gguf)
        from gguf_reader import GGUFFile
        md = GGUFFile(gguf).metadata
        self.assertEqual(a.default_name(gguf, md), "NemoChonk-Tiny")
        self.assertEqual(a.default_name("NemoChonk-Tiny-UD-Q4_K_XL-00001-of-00002.gguf", md),
                         "NemoChonk-Tiny UD-Q4_K_XL")

    def test_geometry_and_pattern(self):
        s, gguf = self.convert(compat_bf16=True)
        m = ModelFile(str(self.t / "out.basalt"))
        meta = json.loads(m.read("meta"))
        self.assertEqual(meta["arch"], "mistral5")
        kv = meta["gguf_kv"]
        self.assertEqual(kv["general.architecture"], "mistral5")
        self.assertEqual(kv["general.name"], "NemoChonk-Tiny")
        self.assertEqual(kv["mistral5.block_count"], 7)
        self.assertEqual(kv["mistral5.layer_pattern"], PATTERN)
        self.assertEqual(kv["mistral5.expert_layer_count"], 2)
        self.assertEqual(kv["mistral5.feed_forward_length"], DENSE_FF)
        self.assertEqual(kv["mistral5.expert_feed_forward_length"], FF)
        self.assertEqual(kv["mistral5.expert_latent_length"], LATENT)
        self.assertEqual(kv["mistral5.gdp.head_count"], GDP_HEADS)
        self.assertEqual(kv["mistral5.gdp.key_length"], GDP_K)
        self.assertEqual(kv["mistral5.gdp.value_length"], GDP_V)
        self.assertEqual(kv["mistral5.gdp.householder_count"], GDP_N)
        self.assertEqual(kv["mistral5.residual.stream_count"], STREAMS)
        self.assertAlmostEqual(kv["mistral5.residual.max_forget"], 0.1, places=7)
        self.assertEqual(kv["mistral5.activation_clamp"], 16.0)
        self.assertEqual(kv["tokenizer.ggml.pre"], "mistral5")
        self.assertEqual(kv["general.sampling.temp"], 1.0)
        self.assertEqual(kv["general.sampling.top_p"], 1.0)
        self.assertEqual(kv["general.sampling.min_p"], 0.005)
        self.assertEqual(meta["geometry"]["layer_pattern"], PATTERN)
        self.assertEqual([s["block"] for s in meta["geometry"]["sublayers"]], [0, 1, 2, 4, 6])
        self.assertEqual(meta["geometry"]["sublayers"][1]["kind"], "mlp")
        self.assertEqual(meta["geometry"]["sublayers"][2]["moe"], 0)
        self.assertEqual(meta["license"]["name"], "Mistral 5 Ecosystem Open-Weight License")
        self.assertEqual(meta["license"]["quantized_by"], "Test Quant")
        self.assertIsNone(meta["mtp"])
        self.assertIsNone(meta["vision"])
        # tokenizer files and chat template
        for sec in ("tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/token_type.json",
                    "tokenizer/tokenizer.json", "tokenizer/chat_template.jinja"):
            self.assertIn(sec, m.names())
        cfg = json.loads(m.read("tokenizer/tokenizer.json"))
        self.assertEqual(cfg["pre"], "mistral5")
        self.assertEqual(cfg["pre_patterns"], T.MISTRAL5_PATTERNS)
        self.assertEqual(m.read("tokenizer/chat_template.jinja").decode(), TEMPLATE)
        # every tensor is MXFP8/BF16/F32 and aligned
        for n, e in meta["tensors"].items():
            self.assertIn(e["type"], ("MXFP8", "BF16", "F32"), n)
            self.assertEqual(e["offset"] % 4096, 0, n)

    # ------------------------------------------------------------------ tensor mapping / values
    def test_transformed_tensors(self):
        s, gguf = self.convert(compat_bf16=True)
        m = ModelFile(str(self.t / "out.basalt"))
        meta = json.loads(m.read("meta"))
        off = meta["tensors"]
        goff = m.at("gguf")[1]
        blob = m.read("gguf")

        def vals(name, ty, shape):
            e = off[name]
            raw = blob[e["offset"]:e["offset"] + e["bytes"]]
            return GM._decode_flat(raw, ty, name).reshape(shape)

        # source gguf block 0 has pack block 0 (GDP) and pack block 1 (MLP); block 1 has pack block 2 (SDSA) etc
        Hd = H
        rd, wr, ret = s.expected["blk.0.attn_logits"]
        got_r = vals("blk.0.attn_read", "F32", [STREAMS])
        np.testing.assert_allclose(got_r, rd, rtol=0, atol=2e-5)
        got_w = vals("blk.0.attn_write", "F32", [STREAMS])
        np.testing.assert_allclose(got_w, wr, rtol=0, atol=2e-5)
        got_ret = vals("blk.0.attn_retain", "F32", [STREAMS])
        np.testing.assert_allclose(got_ret, ret, rtol=0, atol=2e-4)
        # inverse retention matches the source diag via runtime formula
        mf = meta["gguf_kv"]["mistral5.residual.max_forget"]
        eff = 1.0 - mf * (1.0 / (1.0 + np.exp(got_ret.astype(np.float64))))
        src_mix = s.raw["blk.0.hc_attn_mix.weight"]
        src_diag = np.diag(np.frombuffer(src_mix, "<f4").reshape(STREAMS, STREAMS))
        np.testing.assert_allclose(eff, src_diag, atol=2e-7)
        # gdp_a_log -> -exp recovers ssm_a exact
        al = vals("blk.0.gdp_a_log", "F32", [GDP_HEADS])
        np.testing.assert_allclose(-np.exp(al), -np.exp(s.expected["blk.0.a_log_release"]), atol=1e-6)
        # conv1d restored release order
        conv = vals("blk.0.gdp_conv", "F32", [CONV_Q + CONV_K + CONV_V, CONV])
        np.testing.assert_allclose(conv, s.expected["blk.0.conv_release"], atol=1e-6)
        # gdp_ab concat and unreorder
        ab = vals("blk.0.gdp_ab", "BF16", [GDP_HEADS + GDP_HEADS * GDP_N, Hd])
        src_alpha = GM._decode_flat(s.raw["blk.0.ssm_alpha.weight"], "Q8_0", "a").reshape(GDP_HEADS, H)
        np.testing.assert_allclose(ab[:GDP_HEADS], src_alpha, rtol=0.02, atol=2e-3)
        # beta -> release order compared to decoded source (source is q8 of reordered release)
        src_beta = GM._decode_flat(s.raw["blk.0.ssm_beta.weight"], "Q8_0", "b").reshape(GDP_HEADS * GDP_N, H)
        beta_rel = GM._unreorder_rows(src_beta, GDP_HEADS, GDP_N)
        np.testing.assert_allclose(ab[GDP_HEADS:], beta_rel, rtol=0.02, atol=2e-3)
        # gdp_in release concat (source q8 values; compare within quant error)
        gd = vals("blk.0.gdp_in", "MXFP8", [CONV_Q + CONV_K + CONV_V + GDP_OUT, Hd])
        want_in = np.concatenate([s.expected["blk.0.gdp_in_release"]], 0)
        # gdp_in source was q8-quantized; compare with source decoded values reconstructed in release order
        wq = GM._decode_flat(s.raw["blk.0.attn_q.weight"], "Q8_0", "q").reshape(CONV_Q, H)
        wk = GM._unreorder_rows(GM._decode_flat(s.raw["blk.0.attn_k.weight"], "Q8_0", "k").reshape(CONV_K, H), GDP_HEADS, GDP_N)
        wv = GM._unreorder_rows(GM._decode_flat(s.raw["blk.0.attn_v.weight"], "Q8_0", "v").reshape(CONV_V, H), GDP_HEADS, GDP_N)
        wg = GM._decode_flat(s.raw["blk.0.attn_gate.weight"], "Q8_0", "g").reshape(GDP_OUT, H)
        src_in = np.concatenate([wq, wk, wv, wg], 0)
        np.testing.assert_allclose(gd, src_in, rtol=0.08, atol=4e-3)
        # sdsa block: pack block 2, gguf block 1
        qkv = vals("blk.2.attn_qkv", "MXFP8", [Q_ROWS + 2 * HEAD_DIM, Hd])
        src_q = GM._decode_flat(s.raw["blk.1.attn_q.weight"], "Q8_0", "q").reshape(Q_ROWS, H)
        src_k = GM._decode_flat(s.raw["blk.1.attn_k.weight"], "Q8_0", "k").reshape(HEAD_DIM, H)
        src_v = GM._decode_flat(s.raw["blk.1.attn_v.weight"], "Q8_0", "v").reshape(HEAD_DIM, H)
        np.testing.assert_allclose(qkv, np.concatenate([src_q, src_k, src_v], 0), rtol=0.08, atol=4e-3)
        iq = vals("blk.2.idx_q", "MXFP8", [IDX_HEADS * IDX_DIM, Hd])
        np.testing.assert_allclose(iq, GM._decode_flat(s.raw["blk.1.indexer.attn_q_b.weight"], "Q8_0", "iq").reshape(IDX_HEADS * IDX_DIM, H),
                                   rtol=0.08, atol=4e-3)
        # idx_kw padded BF16 (144 rows)
        pad = (-(IDX_DIM + IDX_HEADS)) % 16
        kw = vals("blk.2.idx_kw", "BF16", [IDX_DIM + IDX_HEADS + pad, Hd])
        np.testing.assert_allclose(kw[:IDX_DIM], GM._decode_flat(s.raw["blk.1.indexer.attn_k.weight"], "Q8_0", "ik").reshape(IDX_DIM, H),
                                   rtol=0.02, atol=2e-3)
        want_proj = _decode_bf16(bf16_round(s.expected["blk.1.idx_kw_release"][IDX_DIM:].reshape(-1))).reshape(IDX_HEADS, H)
        np.testing.assert_array_equal(kw[IDX_DIM:IDX_DIM + IDX_HEADS], want_proj)
        self.assertEqual(int(np.count_nonzero(kw[IDX_DIM + IDX_HEADS:])), 0)
        # MoE block 2: router exact BF16, latent, shexp
        rtr = vals("blk.4.moe_router", "BF16", [N_EXPERT, Hd])
        np.testing.assert_array_equal(rtr, s.expected["blk.2.router_release"])
        # MLP block 1 dense ffn_up/down MXFP8
        fu = vals("blk.1.ffn_up", "MXFP8", [DENSE_FF, Hd])
        src_fu = GM._decode_flat(s.raw["blk.0.ffn_up.weight"], "Q8_0", "fu").reshape(DENSE_FF, H)
        np.testing.assert_allclose(fu, src_fu, rtol=0.08, atol=4e-3)
        # tokenizer style names / output
        te = vals("token_embd", "BF16", [VOCAB, Hd])
        src_te = GM._decode_flat(s.raw["token_embd.weight"], "Q8_0", "te").reshape(VOCAB, H)
        np.testing.assert_allclose(te, src_te, rtol=0.02, atol=2e-3)
        ou = vals("output", "MXFP8", [VOCAB, Hd])
        src_ou = GM._decode_flat(s.raw["output.weight"], "Q8_0", "ou").reshape(VOCAB, H)
        np.testing.assert_allclose(ou, src_ou, rtol=0.08, atol=4e-3)

    # ------------------------------------------------------------------ experts
    def test_experts_native_and_reencoded(self):
        # MoE ordinal 0 (GGUF block 1) native MXFP4; ordinal 1 (GGUF block 2) Q8_0 re-encoded under --compat-bf16
        s, gguf = self.convert(compat_bf16=True, synth_kw={"experts_mode": ("mxfp4", "q8")})
        m = ModelFile(str(self.t / "out.basalt"))
        meta = json.loads(m.read("meta"))
        exp = m.read("experts")
        up_per = FF * (LATENT // 32 * 17)
        down_per = LATENT * (FF // 32 * 17)
        blob = up_per + down_per
        lines = [l for l in m.read("experts.layout").decode().splitlines() if not l.startswith("#")]
        self.assertEqual(lines, [f"0 39 39 0 {blob}", f"1 39 39 {N_EXPERT * blob} {blob}"])
        self.assertEqual(len(exp), 2 * N_EXPERT * blob)
        # layer 0: native copied bit-exact per expert [up | down]
        for e in range(N_EXPERT):
            got = exp[e * blob:(e + 1) * blob]
            want_up = s.raw["blk.1.ffn_up_exps.weight"][e * up_per:(e + 1) * up_per]
            want_dn = s.raw["blk.1.ffn_down_exps.weight"][e * down_per:(e + 1) * down_per]
            self.assertEqual(got, want_up + want_dn)
        # layer 1: re-encoded Q8_0 -> MXFP4, check dequantized close and format valid
        def mxfp4_dequant(raw, rows, cols):
            b = np.frombuffer(raw, np.uint8).reshape(rows, cols // 32, 17)
            e = b[:, :, 0].astype(np.int32) - 127
            scale = np.ldexp(1.0, e).astype(np.float32)
            nib = b[:, :, 1:]
            q = np.empty((rows, cols // 32, 32), np.float32)
            # ggml block: low nibble = value j (0..15), high nibble = value j+16
            lut = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
            for j in range(16):
                q[:, :, j] = lut[nib[:, :, j] & 15]
                q[:, :, j + 16] = lut[nib[:, :, j] >> 4]
            return (q * scale[:, :, None]).reshape(rows, cols)
        for e in range(N_EXPERT):
            off = (N_EXPERT + e) * blob
            got = exp[off:off + blob]
            up = mxfp4_dequant(got[:up_per], FF, LATENT)
            dn = mxfp4_dequant(got[up_per:], LATENT, FF)
            src_up = s.expected["blk.2.ffn_up_exps.weight_vals"][e]
            src_dn = s.expected["blk.2.ffn_down_exps.weight_vals"][e]
            np.testing.assert_allclose(up, src_up, rtol=0.35, atol=0.02)
            np.testing.assert_allclose(dn, src_dn, rtol=0.35, atol=0.02)
        self.assertTrue(meta["experts"]["source_types"][0]["up"] == "MXFP4")
        self.assertEqual(meta["experts"]["source_types"][1]["up"], "Q8_0")
        self.assertTrue(any("--compat-bf16" in e["method"] for e in meta["conversions"]["experts"]))
        # verify accepts
        self.assertTrue(verify_pack.verify(str(self.t / "out.basalt"), str(gguf), 2))

    def test_experts_keep_their_types_without_compat(self):
        s, gguf = self.convert(s=ExactProj(experts_mode=("mxfp4", "q8")).make(), compat_bf16=False)
        m = ModelFile(str(self.t / "out.basalt"))
        exp = m.read("experts")
        blobs = [2 * (FF * LATENT // 32 * n) for n in (17, 34)]
        lines = [l for l in m.read("experts.layout").decode().splitlines() if not l.startswith("#")]
        self.assertEqual(lines, [f"0 39 39 0 {blobs[0]}", f"1 8 8 {N_EXPERT * blobs[0]} {blobs[1]}"])
        at = 0
        for block, blob in ((1, blobs[0]), (2, blobs[1])):
            up, down = (s.raw[f"blk.{block}.ffn_{r}_exps.weight"] for r in ("up", "down"))
            for e in range(N_EXPERT):
                h = blob // 2
                self.assertEqual(exp[at:at + blob], up[e * h:(e + 1) * h] + down[e * h:(e + 1) * h])
                at += blob
        self.assertEqual(at, len(exp))
        self.assertTrue(verify_pack.verify(str(self.t / "out.basalt"), str(gguf), 2))

    def test_joined_matrix_of_several_types_stays_in_parts(self):
        s = ExactProj()
        s.kinds = {"blk.0.attn_k.weight": "Q4_0", "blk.0.attn_v.weight": "Q4_0", "blk.1.attn_q.weight": "Q4_0"}
        s, gguf = self.convert(s=s.make(), compat_bf16=False)
        m = ModelFile(str(self.t / "out.basalt"))
        meta = json.loads(m.read("meta"))
        blob = m.read("gguf")

        def src(name, n, householder=False):
            a = np.frombuffer(s.raw[name], np.uint8).reshape(n, -1)
            return GM._unreorder_rows(a, GDP_HEADS, GDP_N) if householder else a

        b, q = "blk.0.", "blk.1."
        want = {"blk.0.gdp_in.0": ("Q8_0", [src(b + "attn_q.weight", CONV_Q)]),
                "blk.0.gdp_in.1": ("Q4_0", [src(b + "attn_k.weight", CONV_K, True), src(b + "attn_v.weight", CONV_V, True)]),
                "blk.0.gdp_in.2": ("Q8_0", [src(b + "attn_gate.weight", GDP_OUT)]),
                "blk.2.attn_qkv.0": ("Q4_0", [src(q + "attn_q.weight", Q_ROWS)]),
                "blk.2.attn_qkv.1": ("Q8_0", [src(q + "attn_k.weight", HEAD_DIM), src(q + "attn_v.weight", HEAD_DIM)])}
        for name, (ty, parts) in want.items():
            e = meta["tensors"][name]
            rows = np.concatenate(parts)
            self.assertEqual((e["type"], e["shape"]), (ty, [H, len(rows)]), name)
            np.testing.assert_array_equal(np.frombuffer(blob, np.uint8, e["bytes"], e["offset"]).reshape(len(rows), -1), rows, name)
        for name in ("blk.0.gdp_in", "blk.2.attn_qkv"):
            self.assertNotIn(name, meta["tensors"])
        self.assertTrue(verify_pack.verify(str(self.t / "out.basalt"), str(gguf), 2))

    def test_no_compat_refuses_lossy_conversion(self):
        gguf = self.t / "nocompat.gguf"
        make_gguf(gguf)
        with self.assertRaises(SystemExit) as cm:
            self.convert(gguf=gguf, compat_bf16=False)
        msg = str(cm.exception)
        self.assertIn("--compat-bf16", msg)
        self.assertFalse((self.t / "out.basalt").exists())

    def test_q8_0_matrices_stay_as_stored_without_compat(self):
        s = ExactProj().make()
        _, gguf = self.convert(s=s, compat_bf16=False)
        pack = self.t / "out.basalt"
        m = ModelFile(str(pack))
        meta = json.loads(m.read("meta"))
        blob = m.read("gguf")

        def rows(name, n):
            e = meta["tensors"][name]
            self.assertEqual((e["type"], e["type_id"]), ("Q8_0", 8), name)
            return np.frombuffer(blob, np.uint8, e["bytes"], e["offset"]).reshape(n, -1)

        def src(name, n, householder=False):
            a = np.frombuffer(s.raw[name], np.uint8).reshape(n, -1)
            return GM._unreorder_rows(a, GDP_HEADS, GDP_N) if householder else a

        b = "blk.0."
        want = [src(b + "attn_q.weight", CONV_Q), src(b + "attn_k.weight", CONV_K, True),
                src(b + "attn_v.weight", CONV_V, True), src(b + "attn_gate.weight", GDP_OUT)]
        np.testing.assert_array_equal(rows("blk.0.gdp_in", CONV_Q + CONV_K + CONV_V + GDP_OUT), np.concatenate(want))
        want = [src(b + "ssm_alpha.weight", GDP_HEADS), src(b + "ssm_beta.weight", GDP_HEADS * GDP_N, True)]
        np.testing.assert_array_equal(rows("blk.0.gdp_ab", GDP_HEADS * (1 + GDP_N)), np.concatenate(want))
        for name, source, n in (("token_embd", "token_embd.weight", VOCAB), ("output", "output.weight", VOCAB),
                                ("blk.0.gdp_out", "blk.0.attn_output.weight", H),
                                ("blk.2.idx_k", "blk.1.indexer.attn_k.weight", IDX_DIM), ("blk.1.ffn_up", "blk.0.ffn_up.weight", DENSE_FF)):
            np.testing.assert_array_equal(rows(name, n), src(source, n), name)
        for name in ("blk.4.moe_router", "blk.2.idx_w"):   # F32 in the GGUF, of BF16 values
            self.assertEqual(meta["tensors"][name]["type"], "BF16", name)
        self.assertNotIn("blk.2.idx_kw", meta["tensors"])
        self.assertTrue(verify_pack.verify(str(pack), str(gguf), 2))

    def test_f16_retention_diagonal_edge(self):
        gguf = self.t / "f16mix.gguf"
        s = Synth(seed=3)
        # make hc_attn_mix F16 and one diagonal value below 0.9 (as IQ2_M's F16 source does)
        s.make()
        # replace the raw F16 matrix after make? easier: rebuild writer is already populated; overwrite the tensor bytes
        m0 = np.diag(np.frombuffer(s.raw["blk.0.hc_attn_mix.weight"], "<f4").reshape(STREAMS, STREAMS)).astype(np.float32)
        m0[0] = np.float16(0.8999)
        mat = np.diag(m0).astype("<f2")
        m0 = mat.astype(np.float32)[np.arange(STREAMS), np.arange(STREAMS)]
        s.raw["blk.0.hc_attn_mix.weight"] = mat.tobytes()
        # replace tensor in writer list
        for t in s.g.tensors:
            if t.name == "blk.0.hc_attn_mix.weight":
                t.type_name = "F16"
                t.data = mat.tobytes()
        s.write(gguf)
        s, _ = self.convert(gguf=gguf, compat_bf16=True)
        m = ModelFile(str(self.t / "out.basalt"))
        meta = json.loads(m.read("meta"))
        mf = meta["gguf_kv"]["mistral5.residual.max_forget"]
        self.assertGreater(mf, 0.1009)
        blob = m.read("gguf")
        e = meta["tensors"]["blk.0.attn_retain"]
        ret = np.frombuffer(blob[e["offset"]:e["offset"] + e["bytes"]], "<f4")
        eff = 1.0 - mf * (1.0 / (1.0 + np.exp(ret.astype(np.float64))))
        np.testing.assert_allclose(eff, m0, atol=1e-6)

    # ------------------------------------------------------------------ dry run / verify / refusals
    def test_dry_run_writes_nothing_and_plans_sections(self):
        gguf = self.t / "dry.gguf"
        make_gguf(gguf)
        out = self.t / "dry.basalt"
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            convert.convert(self.args(gguf, out=str(out), compat_bf16=True, dry_run=True))
        self.assertFalse(out.exists())
        self.assertFalse(any(p.name.endswith(".partial") for p in self.t.iterdir()))
        text = buf.getvalue()
        for sec in ("experts", "experts.layout", "gguf", "meta", "tokenizer/vocab.json"):
            self.assertIn(sec, text)
        self.assertIn("dry run:", text)

    def test_verify_and_flipped_byte(self):
        s, gguf = self.convert(compat_bf16=True)
        pack = self.t / "out.basalt"
        self.assertTrue(verify_pack.verify(str(pack), str(gguf), 2))
        m = ModelFile(str(pack))
        meta = json.loads(m.read("meta"))
        # flip a byte in experts and check verify catches it
        off, size = m.section("experts")
        bad = self.t / "bad.basalt"
        data = bytearray(pack.read_bytes())
        data[off + 10] ^= 1
        bad.write_bytes(data)
        self.assertFalse(verify_pack.verify(str(bad), str(gguf), 2))
        # corrupt the meta section too (JSON may no longer parse): clean False, no crash
        offm, sizem = m.section("meta")
        datam = bytearray(pack.read_bytes())
        datam[offm + sizem // 2] ^= 0x7F
        bad2 = self.t / "badmeta.basalt"
        bad2.write_bytes(datam)
        self.assertFalse(verify_pack.verify(str(bad2), str(gguf), 2))

    def test_refusals(self):
        def run_bad(mutate, **kw):
            gguf = self.t / f"bad-{len(list(self.t.iterdir()))}.gguf"
            s = Synth(**kw).make()
            if mutate:
                mutate(s)
            s.write(gguf)
            return gguf

        def refused(needle, mutate=None, **kw):
            gguf = run_bad(mutate, **kw)
            out = self.t / "bad.basalt"
            out.unlink(missing_ok=True)
            with self.assertRaises(SystemExit) as cm:
                convert.convert(self.args(gguf, out=str(out), compat_bf16=True))
            self.assertIn(needle, str(cm.exception))
            self.assertFalse(out.exists())

        def drop(s, name):
            s.g.tensors = [t for t in s.g.tensors if t.name != name]

        def bad_shape(s):
            for t in s.g.tensors:
                if t.name == "blk.0.attn_norm.weight":
                    t.shape = [H + 1]
                    t.data = bytes((H + 1) * 4)
        refused("blk.0.attn_q.weight", mutate=lambda s: drop(s, "blk.0.attn_q.weight"))
        refused("blk.0.weird.weight", mutate=lambda s: s.add_f32_mat("blk.0.weird.weight", np.zeros(H, np.float32), [H]))
        refused("blk.0.attn_norm.weight", mutate=bad_shape)
        refused("nextn_predict_layers",
                mutate=lambda s: s.g.metadata.__setitem__("nemochonk.nextn_predict_layers", ("u32", 1)))
        refused("vision", mutate=lambda s: s.add_f32_mat("v.patch_embd", np.zeros(4, np.float32), [4]))
        def replace_data(s, name, data, ty=None, shape=None):
            for t in s.g.tensors:
                if t.name == name:
                    t.data = data
                    if ty is not None:
                        t.type_name = ty
                    if shape is not None:
                        t.shape = shape
                    return
            raise KeyError(name)

        refused("non-diagonal",
                mutate=lambda s: replace_data(s, "blk.0.hc_attn_mix.weight",
                                              np.ones((STREAMS, STREAMS), np.float32).astype("<f4").tobytes()))
        refused("negative", mutate=lambda s: replace_data(s, "blk.0.ssm_a.weight",
                                                          np.ones(GDP_HEADS, np.float32).astype("<f4").tobytes()))

    def test_mmproj_refused(self):
        gguf = self.t / "mm.gguf"
        make_gguf(gguf)
        mm = self.t / "mmproj.gguf"; mm.write_bytes(b"GGUF")
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf, compat_bf16=True, mmproj=str(mm)))
        self.assertIn("mmproj", str(cm.exception).lower())

    def test_mistral5_arch_alias_source(self):
        gguf = self.t / "alias.gguf"
        s = Synth(seed=11).make()
        md = {}
        for k, (ty, v) in s.g.metadata.items():
            if k.startswith("nemochonk."):
                k = "mistral5." + k[len("nemochonk."):]
            if k == "general.architecture":
                v = "mistral5"
            md[k] = (ty, v)
        s.g.metadata = md
        s.write(gguf)
        convert.convert(self.args(gguf, compat_bf16=True))
        meta = json.loads(ModelFile(str(self.t / "out.basalt")).read("meta"))
        self.assertEqual(meta["gguf_kv"]["general.architecture"], "mistral5")
        self.assertEqual(meta["gguf_kv"]["mistral5.layer_pattern"], PATTERN)
        self.assertEqual(meta["geometry"]["layer_pattern"], PATTERN)

    def test_cli_convert_dry_run_and_verify(self):
        import subprocess
        gguf = self.t / "cli.gguf"
        make_gguf(gguf, seed=13)
        out = self.t / "cli.basalt"
        tool = str(Path(__file__).resolve().parent / "convert.py")
        py = sys.executable
        r = subprocess.run([py, tool, "--gguf", str(gguf), "--out", str(out), "--dry-run", "--compat-bf16"],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("dry run:", r.stdout)
        self.assertFalse(out.exists())
        r = subprocess.run([py, tool, "--gguf", str(gguf), "--out", str(out), "--compat-bf16", "--name", "CLI Mistral"],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("done:", r.stdout)
        meta = json.loads(ModelFile(str(out)).read("meta"))
        self.assertEqual((meta["name"], meta["arch"]), ("CLI Mistral", "mistral5"))
        self.assertTrue(any(r.get("name") == "blk.2.moe_router" or (r.get("name") == "blk.4.moe_router" and r.get("exact"))
                            for r in meta["conversions"]["tensors"]))
        r = subprocess.run([py, tool, "--verify", str(out), "--gguf", str(gguf), "--workers", "2"],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("OK", r.stdout)

    def test_router_nonbf16_f32_needs_compat_when_flag_false(self):
        # exact BF16 F32 routers convert without compat if they are the only loss? projections still need compat,
        # so test the helper's exact scan via a tiny direct plan check
        gguf = self.t / "r.gguf"
        s = Synth(router_exact=False).make()
        s.write(gguf)
        model = S.SourceModel([gguf])
        kv = model.files[0].metadata
        geo = GM.Geometry(kv)
        with self.assertRaises(S.ConvertError) as cm:
            GP.Plan(model, geo, False, kv)
        self.assertIn("--compat-bf16", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
