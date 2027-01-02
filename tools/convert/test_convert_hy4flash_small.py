"""The small hy_v4_flash GGUFs (the GSQ-RCO and 64.5G builds) converted: no next-n block, an IQ4_NL or BF16 Engram table kept
as it is, and Q1_0 expert rows re-coded as Q2_0 rows of the same values, with tools/convert/verify_pack.py on the result."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import convert  # noqa: E402
import model_sections as S  # noqa: E402
import verify_pack  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile  # noqa: E402

N_EXPERT, N_BLOCKS, ROWS, WIDTH = 4, 3, 8, 96     # block 0 dense, 1 and 2 MoE, no next-n block
BLOCK = {"Q1_0": 18, "Q2_0": 18, "Q8_0": 34, "IQ4_NL": 18, "IQ1_S": 50}
P = "hy_v4_flash."


def q1_0_values(raw: bytes) -> np.ndarray:
    """Q1_0 as llama.cpp's dequantize_row_q1_0 reads it: an FP16 step, then bit j of byte j / 8 (set: +d, clear: -d)."""
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
    d = b[:, :2].copy().view(np.float16).astype(np.float64)
    bits = np.unpackbits(b[:, 2:], axis=1, bitorder="little").astype(np.float64)
    return ((2 * bits - 1) * d).reshape(-1)


def q2_0_values(raw: bytes) -> np.ndarray:
    """Q2_0 as the engine's lowbit_decode.hpp reads it: (code - 1) * d, code idx in bits 2 * (idx & 3) of byte idx / 4."""
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
    d = b[:, :2].copy().view(np.float16).astype(np.float64)
    codes = np.stack([(b[:, 2:] >> s) & 3 for s in (0, 2, 4, 6)], axis=2).reshape(-1, 64).astype(np.float64)
    return ((codes - 1) * d).reshape(-1)


class Q1ToQ2Test(unittest.TestCase):
    def test_the_values_are_the_same(self):
        rng = np.random.default_rng(11)
        raw = bytearray(rng.bytes(18 * 37))
        for i in range(37):     # a finite FP16 step
            raw[18 * i:18 * i + 2] = np.float16(rng.uniform(-2, 2)).tobytes()
        out = S.q1_0_to_q2_0(np.frombuffer(bytes(raw), dtype=np.uint8)).tobytes()
        self.assertEqual(len(out), 2 * len(raw))
        self.assertTrue(np.array_equal(q1_0_values(bytes(raw)), q2_0_values(out)))


class Hy4FlashSmallTest(unittest.TestCase):
    engram = "IQ4_NL"
    beside = False
    apart = False       # the Engram table in a GGUF of its own, a shard of another build (--ple)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        rng = np.random.default_rng(5)
        g = GGUFWriter()
        g.add("general.architecture", "hy_v4_flash")
        g.add("general.name", "Huggingface")
        g.add(P + "block_count", N_BLOCKS, "u32")
        g.add(P + "embedding_length", 256, "u32")
        g.add(P + "vocab_size", 4, "u32")
        g.add(P + "expert_count", N_EXPERT, "u32")
        g.add(P + "leading_dense_block_count", 1, "u32")
        g.add(P + "attention.head_count", [2, 2, 4], "array:u32")
        g.add(P + "embedding_length_per_layer_input", WIDTH, "u32")
        g.add(P + "ple.layers", [1, 11, 21, 31], "array:u32")
        g.add(P + "ple.ngram_size", 2, "u32")
        g.add(P + "ple.heads_per_ngram", 2, "u32")
        g.add(P + "ple.layer_multipliers", [7, 11, 13, 17], "array:u64")
        g.add(P + "ple.head_offsets", list(range(8)), "array:u64")
        g.add(P + "ple.head_vocab_sizes", [1] * 8, "array:u64")
        g.add(P + "engram.pad_token_id", 2, "u32")
        g.add(P + "engram.token_map", [0, 1, 2, 3], "array:u32")
        g.add("tokenizer.ggml.tokens", ["a", "b", "c", "d"])
        g.add("tokenizer.chat_template", "{{ messages }}")
        self.raw = {}

        def raw(name, shape, ty, n_blocks):
            data = rng.bytes((2 if ty == "BF16" else BLOCK[ty]) * n_blocks)
            self.raw[name] = data
            g.add_raw(name, shape, ty, data)

        g.add_f32("output_norm.weight", rng.standard_normal(8))
        raw("token_embd.weight", [256, 3], "Q8_0", 24)
        raw("output.weight", [8, 4], "BF16", 32)
        main = g
        if self.apart:
            g = GGUFWriter()
            g.add("split.no", 1, "u16"), g.add("split.count", 2, "u16"), g.add("split.tensors.count", 99, "i32")
        if self.engram == "IQ4_NL":
            raw("per_layer_token_embd.weight", [WIDTH, ROWS], "IQ4_NL", WIDTH // 32 * ROWS)
        else:
            raw("per_layer_token_embd.weight", [WIDTH, ROWS], "BF16", WIDTH * ROWS)
        self.table = g.write(self.t / "other-00002-of-00002.gguf") if self.apart else None
        g = main
        for l in range(N_BLOCKS):
            g.add_f32(f"blk.{l}.attn_norm.weight", rng.standard_normal(8))
            if l == 0:
                raw("blk.0.ffn_gate.weight", [256, 2], "Q8_0", 16)
                continue
            g.add_f32(f"blk.{l}.ffn_gate_inp.weight", rng.standard_normal((8, N_EXPERT)))
            # layer 1: Q1_0 gate and up, a Q2_0 down; layer 2: IQ1_S gate and up, a Q1_0 down
            types = {"gate": "Q1_0", "up": "Q1_0", "down": "Q2_0"} if l == 1 else {"gate": "IQ1_S", "up": "IQ1_S", "down": "Q1_0"}
            for role, ty in types.items():
                per = {"Q1_0": 4, "Q2_0": 8, "IQ1_S": 2}[ty]      # blocks of an expert's [256, 2] matrix
                raw(f"blk.{l}.ffn_{role}_exps.weight", [256, 2, N_EXPERT], ty, per * N_EXPERT)
        self.types = {1: ("Q1_0", "Q1_0", "Q2_0"), 2: ("IQ1_S", "IQ1_S", "Q1_0")}
        self.gguf = g.write(self.t / "hy-00001-of-00001.gguf")
        self.hf = self.t / "hf"
        self.hf.mkdir()
        (self.hf / "LICENSE").write_text("Tencent Hy License, Version 1.0\n")
        rp = {"mrope_interleaved": True, "mrope_section": [12, 10, 10], "rope_type": "default"}
        (self.hf / "config.json").write_text(json.dumps({"model_type": "hy_v4_flash", "text_config": {
            "rope_parameters": {"sliding_attention": rp, "deepseek_sparse_attention": rp}}}))
        self._orig = convert.export_tokenizer

        def tokenizer_files(first, out_dir):
            d = Path(out_dir) / "tokenizer"
            d.mkdir(parents=True, exist_ok=True)
            (d / "vocab.json").write_text(json.dumps({"a": 0, "b": 1, "c": 2, "d": 3}))
            (d / "merges.txt").write_text("")
            (d / "token_type.json").write_text("[1,1,1,1]")
            (d / "tokenizer.json").write_text("{}")
            (d / "chat_template.jinja").write_text("{{ messages }}")
            return sorted(d.iterdir())
        convert.export_tokenizer = tokenizer_files

    def tearDown(self):
        convert.export_tokenizer = self._orig
        self.tmp.cleanup()

    def build(self):
        a = type("A", (), dict(gguf=[str(self.gguf)], mmproj=None, out=str(self.t / "out.basalt"), mtp_source=None, mtp_dense=None,
                               draft_vocab=None, name="Tiny", compat_bf16=False, no_vision=False, force=False, sections_from=None,
                               hf_dir=str(self.hf), table_beside=self.beside, ple=[str(self.table)] if self.apart else None))()
        convert.convert(a)
        return ModelFile(str(self.t / "out.basalt"))

    def test_no_next_n_block_and_the_engram_table_as_it_is(self):
        m = self.build()
        self.assertFalse(any(n.startswith("mtp/") for n in m.names()))
        meta = json.loads(m.read("meta"))
        e = meta["engram"]
        row = WIDTH // 32 * 18 if self.engram == "IQ4_NL" else 2 * WIDTH
        self.assertEqual((e["type"], e["type_id"], e["rows"], e["row_values"], e["row_bytes"], e["bytes"]),
                         (self.engram, 20 if self.engram == "IQ4_NL" else 30, ROWS, WIDTH, row, ROWS * row))
        self.assertEqual(m.read("engram"), self.raw["per_layer_token_embd.weight"])

    def test_q1_0_experts_are_q2_0_rows_of_the_same_values(self):
        m = self.build()
        lines = m.read("experts.layout").decode().splitlines()
        self.assertTrue(lines[0].startswith("# experts v5"))        # gate and up share a type in both layers
        out, off = m.read("experts"), 0
        stored = {"Q1_0": (42, 2), "Q2_0": (42, 1), "IQ1_S": (19, 1)}       # the type id in the pack, bytes against the source's
        for line, l in zip(lines[1:], (1, 2)):
            ty = self.types[l]
            src_per = [len(self.raw[f"blk.{l}.ffn_{r}_exps.weight"]) // N_EXPERT for r in ("gate", "up", "down")]
            per = [p * stored[t][1] for p, t in zip(src_per, ty)]
            blob = sum(per)
            self.assertEqual(line, f"{l} {stored[ty[0]][0]} {stored[ty[2]][0]} {off} {blob}")
            for e in range(N_EXPERT):
                at = off + e * blob
                for r, t, sp, p in zip(("gate", "up", "down"), ty, src_per, per):
                    src = self.raw[f"blk.{l}.ffn_{r}_exps.weight"][e * sp:(e + 1) * sp]
                    got = out[at:at + p]
                    if t == "Q1_0":
                        # compare the bits of the values: a random FP16 step may be a NaN or an infinity
                        self.assertEqual(q2_0_codes_and_steps(got), q1_0_codes_and_steps(src), (l, e, r))
                    else:
                        self.assertEqual(got, src, (l, e, r))
                    at += p
            off += blob * N_EXPERT
        self.assertEqual(off, len(out))

    def test_verify_agrees_and_catches_a_flipped_code(self):
        m = self.build()
        pack = self.t / "out.basalt"
        self.assertTrue(verify_pack.verify(str(pack), str(self.gguf)))
        off, _ = m.section("experts")
        with open(pack, "r+b") as f:        # a code byte of layer 1's first gate block
            f.seek(off + 5)
            b = f.read(1)
            f.seek(off + 5)
            f.write(bytes([b[0] ^ 2]))
        self.assertFalse(verify_pack.verify(str(pack), str(self.gguf)))


def q1_0_codes_and_steps(raw: bytes):
    """Per value: (the step's FP16 bits, +1 or -1)."""
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
    d = np.repeat(b[:, :2].copy().view(np.uint16).reshape(-1), 128)
    sign = 2 * np.unpackbits(b[:, 2:], axis=1, bitorder="little").astype(np.int32).reshape(-1) - 1
    return d.tolist(), sign.tolist()


def q2_0_codes_and_steps(raw: bytes):
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
    d = np.repeat(b[:, :2].copy().view(np.uint16).reshape(-1), 64)
    codes = np.stack([(b[:, 2:] >> s) & 3 for s in (0, 2, 4, 6)], axis=2).astype(np.int32).reshape(-1) - 1
    return d.tolist(), codes.tolist()


class Hy4FlashSmallBf16EngramTest(Hy4FlashSmallTest):
    engram = "BF16"


class Hy4FlashTableBesideTest(Hy4FlashSmallTest):
    """--table-beside: the pack has no engram section and names the GGUF and the table's place in it."""
    beside = True

    def test_no_next_n_block_and_the_engram_table_as_it_is(self):
        m = self.build()
        meta = json.loads(m.read("meta"))
        b = meta["engram_beside"]
        self.assertNotIn("engram", m.names())
        self.assertNotIn("per_layer_token_embd.weight", meta["tensors"])
        self.assertEqual((b["file"], b["file_bytes"], b["bytes"]), (self.gguf.name, self.gguf.stat().st_size, meta["engram"]["bytes"]))
        with open(self.gguf, "rb") as f:
            f.seek(b["file_offset"])
            self.assertEqual(f.read(b["bytes"]), self.raw["per_layer_token_embd.weight"])

    def test_the_room_asked_for_is_without_the_table(self):
        asked = []
        with mock.patch.object(convert, "check_room", lambda out, n: asked.append(n)):
            m = self.build()
        size, table = (self.t / "out.basalt").stat().st_size, json.loads(m.read("meta"))["engram"]["bytes"]
        self.beside = False
        (self.t / "out.basalt").unlink()
        with mock.patch.object(convert, "check_room", lambda out, n: asked.append(n)):
            self.build()
        self.assertEqual(asked[1] - asked[0], table)     # a pack that holds the table needs room for it
        self.assertGreaterEqual(asked[0], size)

    def test_verify_misses_the_file_when_it_is_gone(self):
        self.build()
        pack = self.t / "out.basalt"
        self.assertTrue(verify_pack.verify(str(pack), str(self.gguf)))
        moved = self.t / "elsewhere"
        moved.mkdir()
        self.gguf = self.gguf.rename(moved / self.gguf.name)
        self.assertFalse(verify_pack.verify(str(pack), str(self.gguf)))


class Hy4FlashTableApartTest(Hy4FlashSmallTest):
    """--ple: the model's GGUF has no Engram table, and a shard of another build holds it; with --table-beside it stays there."""
    apart = True
    beside = True

    def test_no_next_n_block_and_the_engram_table_as_it_is(self):
        m = self.build()
        meta = json.loads(m.read("meta"))
        b = meta["engram_beside"]
        self.assertEqual((b["file"], b["file_bytes"]), (self.table.name, self.table.stat().st_size))
        with open(self.table, "rb") as f:
            f.seek(b["file_offset"])
            self.assertEqual(f.read(b["bytes"]), self.raw["per_layer_token_embd.weight"])

    def test_verify_agrees_and_catches_a_flipped_code(self):
        self.build()
        pack = self.t / "out.basalt"
        self.assertTrue(verify_pack.verify(str(pack), str(self.gguf), tables=[str(self.table)]))
        with self.assertRaises(S.ConvertError):     # the table's file given as a shard of the model
            verify_pack.verify(str(pack), [str(self.gguf), str(self.table)])


if __name__ == "__main__":
    unittest.main()
