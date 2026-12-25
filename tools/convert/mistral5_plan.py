"""Tensor plan and expert plan for a nemochonk GGUF (used by tools/convert/arch/mistral5.py)."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

import ggufq
import model_sections as S

from mistral5_gguf import (ARCH, PACK_TYPE_ID, FLOAT_TYPES, MXFP4_ID, MXFP8_ID, BF16_ID, F32_ID, GGUF_BLOCK,
                           QUANT_DEQUANT, READABLE_TYPES, Geo, Geometry, Sublayer, Reader, _err, _esc_shape, _kv_nonneg, _derive_gdp_n,
                           _row_width_ok, _decode_flat, _bf16_to_f32, _inverse_sigmoid_f32, _inverse_retention,
                           _f32_bytes, _bf16_bytes, _unreorder_rows, _mxfp8_encode, mxfp4_quantize_rows,
                           _exact_f32_bf16)

@dataclass
class OutItem:
    name: str
    type_name: str
    shape: list[int]
    how: str
    size: int
    chunks: object = None          # callable -> iterable[bytes]
    raw: tuple | None = None       # (src_path, abs_offset, size)


class Plan:
    """The mistral5 output tensor plan and the expert plan for one source GGUF."""

    def __init__(self, model: S.SourceModel, geo: Geometry, compat: bool, source_kv: dict):
        self.model, self.geo, self.compat, self.kv = model, geo, compat, source_kv
        self.reader = Reader(model)
        self.items: list[OutItem] = []
        self.records: list[dict] = []
        self.expert_records: list[dict] = []
        self.expert_layers: list[dict] = []
        self.max_forget = 0.1
        self.retention_diags = {}
        try:
            self._validate()
            self._scan_retention()
            self._build_items()
            self._build_experts()
        except Exception:
            self.reader.close()
            raise

    def close(self):
        self.reader.close()

    # ------------------------------------------------------------------ validation
    def _validate(self):
        model, geo = self.model, self.geo
        kv = self.kv
        p = geo.prefix
        names = set(model.where)
        nextn = _kv_nonneg(kv, p + "nextn_predict_layers", 0)
        depth = _kv_nonneg(kv, p + "nextn_depth", 0)
        if nextn or depth:
            raise _err(f"the GGUF declares MTP/next-n draft layers (nextn_predict_layers={nextn}, nextn_depth={depth}); "
                       f"this converter reads a trunk-only nemochonk GGUF (the local Unsloth GGUFs carry no MTP)")
        if any(k.startswith(p + "vision.") for k in kv):
            raise _err("the GGUF carries nemochonk.vision.* metadata; this converter supports text-only GGUFs "
                       "(vision v.* tensors in a pack are not produced from a llama.cpp nemochonk GGUF)")
        geo.gdp_n = _derive_gdp_n(model, geo)
        # expected source names and shapes (GGUF shape = [columns, rows(, experts)])
        expected: dict[str, list[int]] = {}
        S_, H, V = geo.streams, geo.H, geo.V
        conv_q = geo.gdp_heads * geo.gdp_k
        conv_k = geo.gdp_heads * geo.gdp_n * geo.gdp_k
        conv_v = geo.gdp_heads * geo.gdp_n * geo.gdp_v
        gdp_out = geo.gdp_heads * geo.gdp_v
        q_rows = geo.n_head * geo.head_dim
        expected["token_embd.weight"] = [H, V]
        expected["output.weight"] = [H, V]
        expected["output_norm.weight"] = [H]
        expected["hc_head_read.weight"] = [S_]
        for s in geo.sublayers:
            b = f"blk.{s.gguf}."
            if s.kind == "mlp":
                expected[b + "ffn_norm.weight"] = [H]
                expected[b + "hc_ffn_read.weight"] = [S_]
                expected[b + "hc_ffn_write.weight"] = [S_]
                expected[b + "hc_ffn_mix.weight"] = [S_, S_]
                expected[b + "ffn_up.weight"] = [H, geo.dense_ff]
                expected[b + "ffn_down.weight"] = [geo.dense_ff, H]
                continue
            expected[b + "attn_norm.weight"] = [H]
            expected[b + "hc_attn_read.weight"] = [S_]
            expected[b + "hc_attn_write.weight"] = [S_]
            expected[b + "hc_attn_mix.weight"] = [S_, S_]
            if s.kind == "gdp":
                expected[b + "attn_q.weight"] = [H, conv_q]
                expected[b + "attn_k.weight"] = [H, conv_k]
                expected[b + "attn_v.weight"] = [H, conv_v]
                expected[b + "attn_output.weight"] = [gdp_out, H]
                expected[b + "attn_gate.weight"] = [H, gdp_out]
                expected[b + "ssm_conv1d.weight"] = [geo.gdp_conv, conv_q + conv_k + conv_v]
                expected[b + "ssm_alpha.weight"] = [H, geo.gdp_heads]
                expected[b + "ssm_beta.weight"] = [H, geo.gdp_heads * geo.gdp_n]
                expected[b + "ssm_a.weight"] = [geo.gdp_heads]
                expected[b + "ssm_dt.bias"] = [geo.gdp_heads]
                expected[b + "ssm_norm.weight"] = [gdp_out]
            else:
                expected[b + "attn_q.weight"] = [H, q_rows]
                expected[b + "attn_k.weight"] = [H, geo.head_dim]
                expected[b + "attn_v.weight"] = [H, geo.head_dim]
                expected[b + "attn_output.weight"] = [q_rows, H]
                expected[b + "indexer.attn_q_b.weight"] = [H, geo.idx_heads * geo.idx_dim]
                expected[b + "indexer.attn_k.weight"] = [H, geo.idx_dim]
                expected[b + "indexer.proj.weight"] = [H, geo.idx_heads]
                expected[b + "indexer.q_norm.weight"] = [H]
                expected[b + "indexer.q_norm.bias"] = [H]
                expected[b + "indexer.k_norm.weight"] = [geo.idx_dim]
                expected[b + "indexer.k_norm.bias"] = [geo.idx_dim]
            # FFN additions are keyed by the block's own metadata; a mixer gets at most one of MoE / MLP
            if geo.effl[s.gguf] > 0:
                expected[b + "ffn_norm.weight"] = [H]
                expected[b + "hc_ffn_read.weight"] = [S_]
                expected[b + "hc_ffn_write.weight"] = [S_]
                expected[b + "hc_ffn_mix.weight"] = [S_, S_]
                expected[b + "hc_moe_read.weight"] = [S_]
                expected[b + "ffn_pre_exp_norm.weight"] = [H]
                expected[b + "ffn_gate_inp.weight"] = [H, geo.n_expert]
                expected[b + "exp_probs_b.bias"] = [geo.n_expert]
                expected[b + "ffn_latent_down.weight"] = [H, geo.latent]
                expected[b + "ffn_latent_up.weight"] = [geo.latent, H]
                expected[b + "ffn_down_shexp.weight"] = [geo.expert_ff, H]
                expected[b + "ffn_up_shexp.weight"] = [H, geo.expert_ff]
                expected[b + "ffn_routed_norm.weight"] = [geo.latent]
                expected[b + "ffn_up_exps.weight"] = [geo.latent, geo.expert_ff, geo.n_expert]
                expected[b + "ffn_down_exps.weight"] = [geo.expert_ff, geo.latent, geo.n_expert]
        missing = sorted(set(expected) - names)
        extra = sorted(names - set(expected))
        if missing:
            raise _err("the GGUF lacks tensors this mistral5 converter needs: " + ", ".join(missing[:8])
                       + (f" (and {len(missing) - 8} more)" if len(missing) > 8 else ""))
        if extra:
            raise _err("the GGUF carries unsupported tensors (MTP, vision or unknown roles): " + ", ".join(extra[:8])
                       + (f" (and {len(extra) - 8} more)" if len(extra) > 8 else ""))
        for name, want in expected.items():
            t = model.where[name][1]
            got = _esc_shape(t.shape)
            if got != want:
                raise _err(f"{name}: shape {list(t.shape)} (effective {got}), expected {want}")
            if t.expected_bytes() is None:
                raise _err(f"{name}: {t.type_name} shape {list(t.shape)} is not whole blocks of its type")
            if t.type_name not in READABLE_TYPES and not (t.type_name == "MXFP4" and name.endswith(("ffn_up_exps.weight", "ffn_down_exps.weight"))):
                raise _err(f"{name}: unsupported GGUF tensor type {t.type_name} (type {t.type_id})")
            if len(want) == 2 and not _row_width_ok(want[0], t.type_name):
                raise _err(f"{name}: row width {want[0]} is not whole {t.type_name} blocks ({GGUF_BLOCK.get(t.type_name)})")
            if t.type_name in QUANT_DEQUANT and len(want) == 1 and want[0] % GGUF_BLOCK[t.type_name][0]:
                raise _err(f"{name}: {want[0]} values are not whole {t.type_name} blocks")
        # tokenizer presence (the converter writes tokenizer/ files from it)
        if "tokenizer.ggml.tokens" not in kv or "tokenizer.ggml.merges" not in kv:
            raise _err("the GGUF carries no tokenizer.ggml.tokens / tokenizer.ggml.merges")
        if kv.get("tokenizer.ggml.model") != "gpt2":
            raise _err(f"tokenizer.ggml.model is {kv.get('tokenizer.ggml.model')!r}, expected 'gpt2'")
        pre = kv.get("tokenizer.ggml.pre")
        if pre not in ("tekken-num3", "tekken", "mistral5", None):
            raise _err(f"tokenizer.ggml.pre={pre!r} is not a Mistral 5 / Tekken pre-tokenizer")
        # check MXFP8 output widths once geometry is known
        self._check_mxfp8_widths()

    def _check_mxfp8_widths(self):
        geo = self.geo
        H = geo.H
        widths = {"gdp_in": H, "gdp_out": geo.gdp_heads * geo.gdp_v, "attn_qkv": H,
                  "attn_out": geo.n_head * geo.head_dim, "idx_q": H, "ffn_up": H,
                  "shexp_up": H, "shexp_down": geo.expert_ff, "output": H}
        if geo.dense_ff > 0:
            widths["ffn_down"] = geo.dense_ff
        for name, k in widths.items():
            if k % 128:
                raise _err(f"{name}: MXFP8 matrix has {k} columns, not a multiple of 128")

    # ------------------------------------------------------------------ retention scan
    def _scan_retention(self):
        geo = self.geo
        seen = {}
        max_1m = 0.0
        for bid in range(geo.n_blocks):
            for mix, tag in ((f"blk.{bid}.hc_attn_mix.weight", "attn"), (f"blk.{bid}.hc_ffn_mix.weight", "ffn")):
                if mix not in self.model.where:
                    continue
                t = self.model.where[mix][1]
                if t.type_name not in READABLE_TYPES:
                    raise _err(f"{mix}: unsupported type {t.type_name}")
                if t.type_name not in FLOAT_TYPES and t.type_name != "MXFP8" and not self.compat:
                    raise _err(f"{mix} is {t.type_name}; converting it to F32 requires --compat-bf16")
                v = _decode_flat(self.reader.raw(mix), t.type_name, mix)
                S_ = geo.streams
                if v.size != S_ * S_:
                    raise _err(f"{mix}: expected a {S_} x {S_} matrix, got {v.size} values")
                m = v.astype(np.float64).reshape(S_, S_)
                if not np.isfinite(m).all():
                    raise _err(f"{mix}: non-finite retention matrix")
                off = np.abs(m - np.diag(np.diag(m))).max()
                if off > 1e-6:
                    raise _err(f"{mix}: a non-diagonal hc_*_mix matrix (off-diagonal max {off:.3g}) cannot be represented; "
                               f"the mistral5 pack keeps only three retention logits")
                d = np.diag(m)
                if np.any(d <= 0) or np.any(d > 1.0 + 1e-5):
                    raise _err(f"{mix}: retention diagonal {d.tolist()} is outside (0, 1]")
                d = np.minimum(d, 1.0)
                max_1m = max(max_1m, float(np.max(1.0 - d)))
                seen[mix] = d
        if not seen:
            raise _err("no hc_attn_mix / hc_ffn_mix retention matrices in the GGUF")
        if max_1m < 0.1 - 1e-12:
            mf = 0.1
        else:
            mf = max(0.1, max_1m * 1.01 + 1e-7)
        mf = float(np.float32(mf))
        if mf >= 1.0:
            raise _err(f"cannot fit the retention diagonals with a max_forget below 1 (needed {mf:.6g})")
        self.max_forget = mf
        self.raw_diags = seen
        self.retention_diags = {k: _inverse_retention(v, mf, k) for k, v in seen.items()}

    # ------------------------------------------------------------------ compatibility checks / item helpers
    def _check(self, name: str, src_type: str, dst_type: str, allow_exact_f32_bf16=False) -> tuple[str, bool]:
        """Return (method suffix, exact) or raise when the conversion needs --compat-bf16."""
        if src_type == dst_type:
            return f"copied as stored ({src_type})", True
        if dst_type == "F32" and src_type in ("F16", "BF16"):
            return f"{src_type} -> F32 widening", True
        if dst_type == "F32" and src_type in FLOAT_TYPES:
            return "F32 transform", True
        if dst_type == "BF16" and src_type == "BF16":
            return "BF16 transform", True
        if dst_type == "BF16" and src_type == "F32" and allow_exact_f32_bf16:
            return "F32 -> BF16 (values are BF16: low 16 bits zero)", True
        if dst_type == "MXFP8" and src_type == "MXFP8":
            return "MXFP8 rows", True
        if not self.compat:
            raise _err(f"{name}: conversion {src_type} -> {dst_type} requires --compat-bf16 "
                       f"(rounds/dequantizes to the engine's required form)")
        if dst_type == "MXFP8":
            return f"{src_type} -> MXFP8 (dequantize/round once, own 32-value scales, --compat-bf16)", False
        if dst_type == "BF16":
            return f"{src_type} -> BF16 round-to-nearest-even (--compat-bf16)", False
        if dst_type == "F32":
            return f"{src_type} -> F32 dequantize (--compat-bf16)", False
        raise _err(f"{name}: unhandled conversion {src_type} -> {dst_type}")

    def _record(self, name: str, source, src_types, dst_type: str, method: str, exact: bool):
        self.records.append({"name": name, "source": source, "src_type": src_types, "dst_type": dst_type,
                             "method": method, "exact": bool(exact)})

    def _add_raw(self, name: str, target_type: str, shape: list[int], src: str, method: str):
        t = self.model.where[src][1]
        p, off, size = self.model.abs_range(src)
        nbytes = type_bytes(target_type, shape)
        if size != nbytes:
            raise _err(f"{name}: raw copy from {src} is {size} bytes, target {nbytes}")
        self.items.append(OutItem(name, target_type, shape, method, nbytes, raw=(p, off, size)))
        self._record(name, src, t.type_name, target_type, method, True)

    def _add_stream(self, name: str, target_type: str, shape: list[int], src, src_types, fn, method: str, exact: bool):
        nbytes = type_bytes(target_type, shape)
        self.items.append(OutItem(name, target_type, shape, method, nbytes, chunks=fn))
        self._record(name, src, src_types, target_type, method, exact)

    def _matrix_like(self, src: str, dst: str = "F32", transform=None, method_note: str = ""):
        """Producer for a single source matrix -> dst bytes (transform takes float32 [rows, cols])."""
        t = self.model.where[src][1]
        st = t.type_name
        if transform is None and st == dst:
            return ("raw", src, dst, f"copied as stored ({st})", True, None)
        meth, exact = self._check(src, st, dst)
        if transform is not None:
            meth = (method_note + " " if method_note else "") + meth
            exact = False
        def make(st=st, dst=dst, src=src, transform=transform):
            def gen():
                arr = self.reader.matrix(src)
                if transform is not None:
                    arr = transform(arr)
                if dst == "F32":
                    yield _f32_bytes(arr)
                elif dst == "BF16":
                    yield _bf16_bytes(arr)
                elif dst == "MXFP8":
                    yield _mxfp8_encode(arr, src)
                else:
                    raise _err(f"{src}: unknown target {dst}")
            return gen()
        return ("stream", src, dst, meth, exact, make)

    def _emit(self, name: str, target: str, shape: list[int], src: str):
        if self._keep_q8(name, shape, [(src, False)]):
            return
        kind, src, dst, meth, exact, make = self._matrix_like(src, target)
        st = self.model.where[src][1].type_name if isinstance(src, str) and src in self.model.where else src
        if kind == "raw":
            self._add_raw(name, target, shape, src, meth)
        else:
            self._add_stream(name, target, shape, src, st if isinstance(src, str) else src, make, meth, exact)

    def _keep_q8(self, name: str, shape: list[int], parts) -> bool:
        """Without --compat-bf16, a matrix whose every source is Q8_0 keeps those bytes: `parts` are its (source,
        rows are in Householder order) from the first row on."""
        srcs = [src for src, _ in parts]
        if self.compat or any(self.model.where[x][1].type_name != "Q8_0" for x in srcs):
            return False
        if len(parts) == 1 and not parts[0][1] and self.model.abs_range(srcs[0])[2] == type_bytes("Q8_0", shape):
            self._add_raw(name, "Q8_0", shape, srcs[0], "copied as stored (Q8_0)")
            return True
        rows, cols = shape
        row_bytes = type_bytes("Q8_0", [cols])
        given = 0
        for src in srcs:
            sh = _esc_shape(self.model.where[src][1].shape)
            if len(sh) != 2 or sh[0] != cols:
                raise _err(f"{src}: shape {sh}, expected rows of {cols} values")
            given += sh[1]
        if given != rows:
            raise _err(f"{name}: its sources have {given} rows, expected {rows}")
        def gen():
            for src, householder in parts:
                a = np.frombuffer(self.reader.raw(src), dtype=np.uint8).reshape(-1, row_bytes)
                yield (_unreorder_rows(a, self.geo.gdp_heads, self.geo.gdp_n) if householder else a).tobytes()
        how = " | ".join(("unreordered " if h else "") + src.split(".", 2)[-1] for src, h in parts)
        self._add_stream(name, "Q8_0", shape, srcs, ["Q8_0"] * len(srcs), gen, f"rows of {how} as stored (Q8_0)", True)
        return True

    # ------------------------------------------------------------------ item builders
    def _build_items(self):
        geo = self.geo
        H, S_ = geo.H, geo.streams
        for s in geo.sublayers:
            b = f"blk.{s.block}."
            g = f"blk.{s.gguf}."
            if s.kind == "gdp":
                self._gdp_items(b, g)
            elif s.kind == "sdsa":
                self._sdsa_items(b, g)
            else:
                self._mlp_items(b, g)
        for s in geo.sublayers:
            if s.moe >= 0:
                self._moe_items(f"blk.{s.block}.", f"blk.{s.gguf}.")
        self._global_items()

    def _vector(self, src: str, dst: str, shape: list[int], transform=None, method_note=""):
        t = self.model.where[src][1]
        st = t.type_name
        if transform is None and st == dst:
            p, off, size = self.model.abs_range(src)
            nbytes = type_bytes(dst, shape)
            if size != nbytes:
                raise _err(f"{src}: raw vector {size} bytes, expected {nbytes}")
            return ("rawvec", src, dst, f"copied as stored ({st})", True, (p, off, size), st)
        meth, exact = self._check(src, st, dst)
        if transform is not None:
            meth = (method_note + " " if method_note else "") + meth
        def make(st=st, dst=dst, src=src, transform=transform):
            def gen():
                v = self.reader.values(src)
                if transform is not None:
                    v = transform(v)
                if dst == "F32":
                    yield _f32_bytes(v)
                elif dst == "BF16":
                    yield _bf16_bytes(v)
                elif dst == "MXFP8":
                    yield _mxfp8_encode(v.reshape(1, -1), src)
                else:
                    raise _err(f"{src}: unknown target {dst}")
            return gen()
        return ("stream", src, dst, meth, exact, make)

    def _emit_vec(self, name: str, target: str, shape: list[int], spec):
        if spec[0] == "rawvec":
            _, src, dst, meth, exact, (p, off, size), st = spec
            self.items.append(OutItem(name, target, shape, meth, size, raw=(p, off, size)))
            self._record(name, src, st, target, meth, True)
        else:
            _, src, dst, meth, exact, make = spec
            st = self.model.where[src][1].type_name
            self._add_stream(name, target, shape, src, st, make, meth, exact)

    def _gdp_items(self, b: str, g: str):
        geo = self.geo
        H, S_ = geo.H, geo.streams
        heads, n = geo.gdp_heads, geo.gdp_n
        conv_q, conv_k, conv_v = heads * geo.gdp_k, heads * n * geo.gdp_k, heads * n * geo.gdp_v
        gdp_out = heads * geo.gdp_v
        self._emit_vec(b + "attn_norm", "F32", [H], self._vector(g + "attn_norm.weight", "F32", [H]))
        self._emit_vec(b + "attn_read", "F32", [S_],
                       self._vector(g + "hc_attn_read.weight", "F32", [S_],
                                    transform=lambda v: _inverse_sigmoid_f32(v, g + "hc_attn_read.weight"),
                                    method_note="inverse sigmoid of GGUF sigmoid(read_logit)"))
        self._emit_vec(b + "attn_write", "F32", [S_],
                       self._vector(g + "hc_attn_write.weight", "F32", [S_],
                                    transform=lambda v: _inverse_sigmoid_f32(np.asarray(v, dtype=np.float64) / 2.0,
                                                                             g + "hc_attn_write.weight"),
                                    method_note="inverse sigmoid of GGUF 2*sigmoid(write_logit)/2"))
        ret = self.retention_diags[g + "hc_attn_mix.weight"]
        self._add_stream(b + "attn_retain", "F32", [S_], g + "hc_attn_mix.weight",
                         self.model.where[g + "hc_attn_mix.weight"][1].type_name,
                         lambda r=ret: iter([_f32_bytes(r)]),
                         f"diagonal retention matrix inverted to logits (max_forget {self.max_forget:.9g})", False)
        # gdp_in: concat q, unreordered k, unreordered v, gate
        srcs = [g + "attn_q.weight", g + "attn_k.weight", g + "attn_v.weight", g + "attn_gate.weight"]
        if not self._keep_q8(b + "gdp_in", [conv_q + conv_k + conv_v + gdp_out, H],
                             list(zip(srcs, (False, True, True, False)))):
            for x in srcs:
                self._check(x, self.model.where[x][1].type_name, "MXFP8")
            st = [self.model.where[x][1].type_name for x in srcs]
            def gdp_in_gen(g=g, srcs=srcs):
                q = self.reader.matrix(srcs[0]); k = _unreorder_rows(self.reader.matrix(srcs[1]), heads, n)
                v = _unreorder_rows(self.reader.matrix(srcs[2]), heads, n); gate = self.reader.matrix(srcs[3])
                for part in (q, k, v, gate):
                    yield _mxfp8_encode(part, g + "gdp_in")
            self._add_stream(b + "gdp_in", "MXFP8", [conv_q + conv_k + conv_v + gdp_out, H], srcs, st,
                             lambda make=gdp_in_gen: make(),
                             "concat attn_q | unreordered attn_k | unreordered attn_v | attn_gate -> MXFP8 (own scales)", False)
        # gdp_ab: ssm_alpha | unreordered ssm_beta -> BF16
        ab_srcs = [g + "ssm_alpha.weight", g + "ssm_beta.weight"]
        if not self._keep_q8(b + "gdp_ab", [heads + heads * n, H], list(zip(ab_srcs, (False, True)))):
            for x in ab_srcs:
                self._check(x, self.model.where[x][1].type_name, "BF16")
            st_ab = [self.model.where[x][1].type_name for x in ab_srcs]
            def gdp_ab_gen(g=g):
                a = self.reader.matrix(g + "ssm_alpha.weight")
                bt = _unreorder_rows(self.reader.matrix(g + "ssm_beta.weight"), heads, n)
                yield _bf16_bytes(a)
                yield _bf16_bytes(bt)
            self._add_stream(b + "gdp_ab", "BF16", [heads + heads * n, H], ab_srcs, st_ab,
                             lambda make=gdp_ab_gen: make(),
                             "ssm_alpha | unreordered ssm_beta -> BF16", False)
        # gdp_conv: F32 [channels, k], split q/k/v, unreorder k/v
        conv_src = g + "ssm_conv1d.weight"
        self._check(conv_src, self.model.where[conv_src][1].type_name, "F32")
        def gdp_conv_gen(g=g):
            c = self.reader.matrix(conv_src)
            if c.shape[0] != conv_q + conv_k + conv_v:
                raise _err(f"{conv_src}: {c.shape[0]} channels, expected {conv_q + conv_k + conv_v}")
            q = c[:conv_q]
            k = _unreorder_rows(c[conv_q:conv_q + conv_k], heads, n)
            v = _unreorder_rows(c[conv_q + conv_k:], heads, n)
            yield _f32_bytes(np.concatenate([q, k, v], axis=0))
        self._add_stream(b + "gdp_conv", "F32", [conv_q + conv_k + conv_v, geo.gdp_conv],
                         conv_src, self.model.where[conv_src][1].type_name,
                         lambda make=gdp_conv_gen: make(),
                         "split conv1d channels, unreorder k/v -> F32 [channels, taps]", False)
        # gdp_a_log: log(-ssm_a)
        al_src = g + "ssm_a.weight"
        self._check(al_src, self.model.where[al_src][1].type_name, "F32")
        def alog_transform(v, src=al_src):
            v = np.asarray(v, dtype=np.float64)
            if not np.isfinite(v).all() or np.any(v >= 0):
                raise _err(f"{src}: values are not all negative (llama.cpp stores ssm_a = -exp(A_log))")
            return np.log(-v).astype(np.float32)
        self._emit_vec(b + "gdp_a_log", "F32", [heads],
                       self._vector(al_src, "F32", [heads], transform=alog_transform,
                                    method_note="inverse of -exp(A_log): log(-ssm_a)"))
        self._emit_vec(b + "gdp_dt_bias", "F32", [heads], self._vector(g + "ssm_dt.bias", "F32", [heads]))
        self._emit_vec(b + "gdp_norm", "F32", [gdp_out], self._vector(g + "ssm_norm.weight", "F32", [gdp_out]))
        # gdp_out is the down projection [H, gdp_out]
        self._emit(b + "gdp_out", "MXFP8", [H, gdp_out], g + "attn_output.weight")

    def _sdsa_items(self, b: str, g: str):
        geo = self.geo
        H, S_ = geo.H, geo.streams
        q_rows = geo.n_head * geo.head_dim
        self._emit_vec(b + "attn_norm", "F32", [H], self._vector(g + "attn_norm.weight", "F32", [H]))
        self._emit_vec(b + "attn_read", "F32", [S_],
                       self._vector(g + "hc_attn_read.weight", "F32", [S_],
                                    transform=lambda v: _inverse_sigmoid_f32(v, g + "hc_attn_read.weight"),
                                    method_note="inverse sigmoid of GGUF sigmoid(read_logit)"))
        self._emit_vec(b + "attn_write", "F32", [S_],
                       self._vector(g + "hc_attn_write.weight", "F32", [S_],
                                    transform=lambda v: _inverse_sigmoid_f32(np.asarray(v, dtype=np.float64) / 2.0,
                                                                             g + "hc_attn_write.weight"),
                                    method_note="inverse sigmoid of GGUF 2*sigmoid(write_logit)/2"))
        ret = self.retention_diags[g + "hc_attn_mix.weight"]
        self._add_stream(b + "attn_retain", "F32", [S_], g + "hc_attn_mix.weight",
                         self.model.where[g + "hc_attn_mix.weight"][1].type_name,
                         lambda r=ret: iter([_f32_bytes(r)]),
                         f"diagonal retention matrix inverted to logits (max_forget {self.max_forget:.9g})", False)
        # attn_qkv
        srcs = [g + "attn_q.weight", g + "attn_k.weight", g + "attn_v.weight"]
        if not self._keep_q8(b + "attn_qkv", [q_rows + 2 * geo.head_dim, H], [(x, False) for x in srcs]):
            for x in srcs:
                self._check(x, self.model.where[x][1].type_name, "MXFP8")
            st = [self.model.where[x][1].type_name for x in srcs]
            def qkv_gen(srcs=srcs):
                for x in srcs:
                    yield _mxfp8_encode(self.reader.matrix(x), x)
            self._add_stream(b + "attn_qkv", "MXFP8", [q_rows + 2 * geo.head_dim, H], srcs, st,
                             lambda make=qkv_gen: make(), "concat attn_q | attn_k | attn_v -> MXFP8 (own scales)", False)
        self._emit(b + "attn_out", "MXFP8", [H, q_rows], g + "attn_output.weight")
        self._emit(b + "idx_q", "MXFP8", [geo.idx_heads * geo.idx_dim, H], g + "indexer.attn_q_b.weight")
        # idx_kw: BF16 of indexer.attn_k | indexer.proj padded to a multiple of 16 rows
        kw_srcs = [g + "indexer.attn_k.weight", g + "indexer.proj.weight"]
        pad_rows = (-(geo.idx_dim + geo.idx_heads)) % 16
        if self._keep_q8(b + "idx_k", [geo.idx_dim, H], [(kw_srcs[0], False)]):
            self._emit_bf16_matrix(b + "idx_w", [geo.idx_heads, H], kw_srcs[1])
        else:
            meta = []
            for x in kw_srcs:
                t = self.model.where[x][1]
                if t.type_name == "F32":
                    # an exact BF16 F32 segment is allowed without --compat-bf16 if every low 16 bit is zero
                    raw = self.reader.raw(x)
                    exact = not bool(np.count_nonzero(np.frombuffer(raw, dtype="<u4") & np.uint32(0xFFFF)))
                    if exact:
                        meta.append((f"F32 -> BF16 exact (low 16 bits zero)", True))
                    else:
                        self._check(x, "F32", "BF16")
                        meta.append((f"F32 -> BF16 round-to-nearest-even (--compat-bf16)", False))
                else:
                    meth, exact = self._check(x, t.type_name, "BF16")
                    meta.append((meth, exact))
            st_kw = [self.model.where[x][1].type_name for x in kw_srcs]
            def idx_kw_gen(g=g):
                parts = []
                for x in kw_srcs:
                    parts.append(self.reader.matrix(x))
                cat = np.concatenate(parts, axis=0)
                out = _bf16_bytes(cat)
                if pad_rows:
                    out += bytes(pad_rows * H * 2)
                yield out
            self._add_stream(b + "idx_kw", "BF16", [geo.idx_dim + geo.idx_heads + pad_rows, H], kw_srcs, st_kw,
                             lambda make=idx_kw_gen: make(),
                             "concat indexer.attn_k | indexer.proj padded to 16 rows -> BF16", False)
        self._emit_vec(b + "idx_q_norm", "F32", [H], self._vector(g + "indexer.q_norm.weight", "F32", [H]))
        self._emit_vec(b + "idx_q_norm_b", "F32", [H], self._vector(g + "indexer.q_norm.bias", "F32", [H]))
        self._emit_vec(b + "idx_k_norm", "F32", [geo.idx_dim], self._vector(g + "indexer.k_norm.weight", "F32", [geo.idx_dim]))
        self._emit_vec(b + "idx_k_norm_b", "F32", [geo.idx_dim], self._vector(g + "indexer.k_norm.bias", "F32", [geo.idx_dim]))

    def _mlp_items(self, b: str, g: str):
        geo = self.geo
        H, S_ = geo.H, geo.streams
        self._emit_vec(b + "ffn_norm", "F32", [H], self._vector(g + "ffn_norm.weight", "F32", [H]))
        self._emit_vec(b + "ffn_read", "F32", [S_],
                       self._vector(g + "hc_ffn_read.weight", "F32", [S_],
                                    transform=lambda v: _inverse_sigmoid_f32(v, g + "hc_ffn_read.weight"),
                                    method_note="inverse sigmoid of GGUF sigmoid(read_logit)"))
        self._emit_vec(b + "ffn_write", "F32", [S_],
                       self._vector(g + "hc_ffn_write.weight", "F32", [S_],
                                    transform=lambda v: _inverse_sigmoid_f32(np.asarray(v, dtype=np.float64) / 2.0,
                                                                             g + "hc_ffn_write.weight"),
                                    method_note="inverse sigmoid of GGUF 2*sigmoid(write_logit)/2"))
        ret = self.retention_diags[g + "hc_ffn_mix.weight"]
        self._add_stream(b + "ffn_retain", "F32", [S_], g + "hc_ffn_mix.weight",
                         self.model.where[g + "hc_ffn_mix.weight"][1].type_name,
                         lambda r=ret: iter([_f32_bytes(r)]),
                         f"diagonal retention matrix inverted to logits (max_forget {self.max_forget:.9g})", False)
        self._emit(b + "ffn_up", "MXFP8", [geo.dense_ff, H], g + "ffn_up.weight")
        self._emit(b + "ffn_down", "MXFP8", [H, geo.dense_ff], g + "ffn_down.weight")

    def _moe_items(self, b: str, g: str):
        geo = self.geo
        H, S_ = geo.H, geo.streams
        self._emit_vec(b + "ffn_norm", "F32", [H], self._vector(g + "ffn_norm.weight", "F32", [H]))
        self._emit_vec(b + "ffn_read", "F32", [S_],
                       self._vector(g + "hc_ffn_read.weight", "F32", [S_],
                                    transform=lambda v: _inverse_sigmoid_f32(v, g + "hc_ffn_read.weight"),
                                    method_note="inverse sigmoid of GGUF sigmoid(read_logit)"))
        self._emit_vec(b + "ffn_write", "F32", [S_],
                       self._vector(g + "hc_ffn_write.weight", "F32", [S_],
                                    transform=lambda v: _inverse_sigmoid_f32(np.asarray(v, dtype=np.float64) / 2.0,
                                                                             g + "hc_ffn_write.weight"),
                                    method_note="inverse sigmoid of GGUF 2*sigmoid(write_logit)/2"))
        ret = self.retention_diags[g + "hc_ffn_mix.weight"]
        self._add_stream(b + "ffn_retain", "F32", [S_], g + "hc_ffn_mix.weight",
                         self.model.where[g + "hc_ffn_mix.weight"][1].type_name,
                         lambda r=ret: iter([_f32_bytes(r)]),
                         f"diagonal retention matrix inverted to logits (max_forget {self.max_forget:.9g})", False)
        self._emit_vec(b + "moe_read", "F32", [S_],
                       self._vector(g + "hc_moe_read.weight", "F32", [S_],
                                    transform=lambda v: _inverse_sigmoid_f32(v, g + "hc_moe_read.weight"),
                                    method_note="inverse sigmoid of GGUF sigmoid(shortcut_moe_reader.read_logit)"))
        self._emit_vec(b + "moe_norm", "F32", [H], self._vector(g + "ffn_pre_exp_norm.weight", "F32", [H]))
        # router: F32/quant -> BF16 (exact F32 values allowed without the flag, like other converters)
        self._emit_bf16_matrix(b + "moe_router", [geo.n_expert, H], g + "ffn_gate_inp.weight")
        self._emit_vec(b + "moe_router_bias", "F32", [geo.n_expert], self._vector(g + "exp_probs_b.bias", "F32", [geo.n_expert]))
        self._emit_bf16_matrix(b + "moe_lat_down", [geo.latent, H], g + "ffn_latent_down.weight")
        self._emit_vec(b + "moe_lat_norm", "F32", [geo.latent], self._vector(g + "ffn_routed_norm.weight", "F32", [geo.latent]))
        self._emit_bf16_matrix(b + "moe_lat_up", [H, geo.latent], g + "ffn_latent_up.weight")
        self._emit(b + "shexp_up", "MXFP8", [geo.expert_ff, H], g + "ffn_up_shexp.weight")
        self._emit(b + "shexp_down", "MXFP8", [H, geo.expert_ff], g + "ffn_down_shexp.weight")

    def _emit_bf16_matrix(self, name: str, shape: list[int], src: str):
        if self._keep_q8(name, shape, [(src, False)]):
            return
        t = self.model.where[src][1]
        st = t.type_name
        if st == "BF16":
            p, off, size = self.model.abs_range(src)
            nbytes = type_bytes("BF16", shape)
            if size == nbytes:
                self.items.append(OutItem(name, "BF16", shape, "copied as stored (BF16)", nbytes, raw=(p, off, size)))
                self._record(name, src, st, "BF16", "copied as stored (BF16)", True)
                return
        if st == "F32":
            raw = self.reader.raw(src)
            exact = not bool(np.count_nonzero(np.frombuffer(raw, dtype="<u4") & np.uint32(0xFFFF)))
            if exact:
                meth, exact_flag = "F32 -> BF16 exact (low 16 bits zero)", True
            else:
                self._check(src, "F32", "BF16")
                meth, exact_flag = "F32 -> BF16 round-to-nearest-even (--compat-bf16)", False
        else:
            meth, exact_flag = self._check(src, st, "BF16")
        def gen(src=src):
            arr = self.reader.matrix(src)
            yield _bf16_bytes(arr)
        self._add_stream(name, "BF16", shape, src, st, lambda make=gen: make(), meth, exact_flag)
        # if F32 exact this is a rounding-free shift; still streamed above for clarity

    def _global_items(self):
        geo = self.geo
        H, S_, V = geo.H, geo.streams, geo.V
        self._emit_vec("output_norm", "F32", [H], self._vector("output_norm.weight", "F32", [H]))
        self._emit_vec("readout", "F32", [S_],
                       self._vector("hc_head_read.weight", "F32", [S_],
                                    transform=lambda v: _inverse_sigmoid_f32(v, "hc_head_read.weight"),
                                    method_note="inverse sigmoid of GGUF sigmoid(wide_residual_readout.read_logit)"))
        # token_embd: BF16 [V, H], streamed rows
        t = self.model.where["token_embd.weight"][1]
        st = t.type_name
        if st == "BF16":
            p, off, size = self.model.abs_range("token_embd.weight")
            nbytes = type_bytes("BF16", [V, H])
            if size != nbytes:
                raise _err("token_embd.weight: BF16 byte size mismatch")
            self.items.append(OutItem("token_embd", "BF16", [V, H], "copied as stored (BF16)", nbytes, raw=(p, off, size)))
            self._record("token_embd", "token_embd.weight", st, "BF16", "copied as stored (BF16)", True)
        elif not self._keep_q8("token_embd", [V, H], [("token_embd.weight", False)]):
            meth, exact = self._check("token_embd", st, "BF16")
            def tok_gen():
                for r0, r1, arr in self.reader_rows("token_embd.weight", 256):
                    yield _bf16_bytes(arr)
            self._add_stream("token_embd", "BF16", [V, H], "token_embd.weight", st,
                             lambda make=tok_gen: make(), meth, exact)
        # output: MXFP8 [V, H], streamed rows
        t = self.model.where["output.weight"][1]
        st = t.type_name
        if st == "MXFP8":
            p, off, size = self.model.abs_range("output.weight")
            nbytes = type_bytes("MXFP8", [V, H])
            if size != nbytes:
                raise _err("output.weight: MXFP8 byte size mismatch")
            self.items.append(OutItem("output", "MXFP8", [V, H], "copied as stored (MXFP8)", nbytes, raw=(p, off, size)))
            self._record("output", "output.weight", st, "MXFP8", "copied as stored (MXFP8)", True)
        elif not self._keep_q8("output", [V, H], [("output.weight", False)]):
            meth, exact = self._check("output", st, "MXFP8")
            def out_gen():
                for r0, r1, arr in self.reader_rows("output.weight", 256):
                    yield _mxfp8_encode(arr, "output")
            self._add_stream("output", "MXFP8", [V, H], "output.weight", st,
                             lambda make=out_gen: make(), meth, exact)

    def reader_rows(self, name: str, chunk_rows: int):
        t = self.model.where[name][1]
        sh = _esc_shape(t.shape)
        cols, rows = sh[0], sh[1]
        be, bb = GGUF_BLOCK.get(t.type_name, (1, {"F32": 4, "F16": 2, "BF16": 2}.get(t.type_name, 1)))
        if t.type_name not in GGUF_BLOCK:
            if t.type_name in ("F32", "F16", "BF16"):
                be, bb = 1, {"F32": 4, "F16": 2, "BF16": 2}[t.type_name]
            else:
                raise _err(f"{name}: unsupported type {t.type_name}")
        if cols % be:
            raise _err(f"{name}: row width {cols} is not whole {t.type_name} blocks")
        row_bytes = cols // be * bb
        p, abs_off, size = self.model.abs_range(name)
        if size != rows * row_bytes:
            raise _err(f"{name}: size {size} != {rows} x {row_bytes}")
        for r0 in range(0, rows, chunk_rows):
            r1 = min(rows, r0 + chunk_rows)
            raw = self.reader.raw_range(p, abs_off + r0 * row_bytes, (r1 - r0) * row_bytes)
            vals = _decode_flat(raw, t.type_name, name).reshape(r1 - r0, cols)
            yield r0, r1, vals

    # ------------------------------------------------------------------ experts
    def _build_experts(self):
        geo = self.geo
        n_e, latent, ff_exp, top = geo.n_expert, geo.latent, geo.expert_ff, geo.expert_used
        if latent % 32 or ff_exp % 32:
            raise _err(f"MXFP4 experts need latent {latent} and expert FF {ff_exp} multiples of 32")
        up_per = ff_exp * (latent // 32 * 17)
        down_per = latent * (ff_exp // 32 * 17)
        blob = up_per + down_per
        self.expert_up_per, self.expert_down_per, self.expert_blob = up_per, down_per, blob
        moe_subs = sorted((s for s in geo.sublayers if s.moe >= 0), key=lambda s: s.moe)
        if len(moe_subs) != geo.n_moe:
            raise _err(f"internal: {len(moe_subs)} MoE sublayers, metadata says {geo.n_moe}")
        self.expert_total = geo.n_moe * n_e * blob
        for s in moe_subs:
            b = f"blk.{s.gguf}."
            up_name, down_name = b + "ffn_up_exps.weight", b + "ffn_down_exps.weight"
            tu, td = self.model.where[up_name][1], self.model.where[down_name][1]
            for nm, t in ((up_name, tu), (down_name, td)):
                if t.type_name == "MXFP4":
                    continue
                if t.type_name not in READABLE_TYPES:
                    raise _err(f"{nm}: unsupported expert type {t.type_name}")
                if not self.compat:
                    raise _err(f"{nm} is {t.type_name}, but the mistral5 loader reads MXFP4 (type 39) experts; "
                               f"use --compat-bf16 to dequantize and re-encode this layer to MXFP4")
            # native slices are expected to be up_per / down_per bytes each
            src_up_per = (tu.expected_bytes() or 0) // n_e
            src_dn_per = (td.expected_bytes() or 0) // n_e
            if tu.type_name == "MXFP4" and src_up_per != up_per:
                raise _err(f"{up_name}: MXFP4 slice is {src_up_per} bytes, expected {up_per}")
            if td.type_name == "MXFP4" and src_dn_per != down_per:
                raise _err(f"{down_name}: MXFP4 slice is {src_dn_per} bytes, expected {down_per}")
            layer = {"layer": s.moe, "block": s.block, "gguf_block": s.gguf,
                     "up": tu.type_name, "down": td.type_name, "offset": s.moe * n_e * blob, "blob_bytes": blob}
            self.expert_layers.append(layer)
            methods = []
            for role, t, nm in (("up", tu, up_name), ("down", td, down_name)):
                if t.type_name == "MXFP4":
                    methods.append(f"{role}: MXFP4 copied bit-exact")
                else:
                    methods.append(f"{role}: {t.type_name} dequantized -> MXFP4 (--compat-bf16)")
            self.expert_records.append({"layer": s.moe, "block": s.block, "up": tu.type_name,
                                        "down": td.type_name, "dst": "MXFP4", "method": "; ".join(methods)})

    def experts_layout(self) -> bytes:
        head = (f"# experts v6: layer gu_type d_type offset blob_bytes (n_expert {self.geo.n_expert}, "
                f"total {self.expert_total}; blob [up | down], no gate)\n")
        return (head + "".join(f"{e['layer']} {MXFP4_ID} {MXFP4_ID} {e['offset']} {e['blob_bytes']}\n"
                               for e in self.expert_layers)).encode("utf-8")

    def expert_chunks(self, group: int = 16):
        geo = self.geo
        n_e = geo.n_expert
        for s in sorted((s for s in geo.sublayers if s.moe >= 0), key=lambda x: x.moe):
            b = f"blk.{s.gguf}."
            up_name, down_name = b + "ffn_up_exps.weight", b + "ffn_down_exps.weight"
            tu, td = self.model.where[up_name][1], self.model.where[down_name][1]
            up_p, up_o, _ = self.model.abs_range(up_name)
            dn_p, dn_o, _ = self.model.abs_range(down_name)
            up_total = tu.expected_bytes()
            dn_total = td.expected_bytes()
            up_slice, dn_slice = up_total // n_e, dn_total // n_e
            native = tu.type_name == "MXFP4" and td.type_name == "MXFP4"
            if native:
                for e0 in range(0, n_e, group):
                    k = min(group, n_e - e0)
                    ub = self.reader.raw_range(up_p, up_o + e0 * up_slice, k * up_slice)
                    db = self.reader.raw_range(dn_p, dn_o + e0 * dn_slice, k * dn_slice)
                    for i in range(k):
                        yield ub[i * up_slice:(i + 1) * up_slice] + db[i * dn_slice:(i + 1) * dn_slice]
                continue
            # re-encode each matrix per expert to MXFP4
            rows_u, cols_u = geo.expert_ff, geo.latent
            rows_d, cols_d = geo.latent, geo.expert_ff
            for e in range(n_e):
                ub = self.reader.raw_range(up_p, up_o + e * up_slice, up_slice)
                db = self.reader.raw_range(dn_p, dn_o + e * dn_slice, dn_slice)
                if tu.type_name == "MXFP4":
                    up_bytes = ub
                else:
                    vals = _decode_flat(ub, tu.type_name, f"{up_name}[{e}]").reshape(rows_u, cols_u)
                    up_bytes = mxfp4_quantize_rows(vals, f"{up_name}[{e}]")
                if td.type_name == "MXFP4":
                    dn_bytes = db
                else:
                    vals = _decode_flat(db, td.type_name, f"{down_name}[{e}]").reshape(rows_d, cols_d)
                    dn_bytes = mxfp4_quantize_rows(vals, f"{down_name}[{e}]")
                if len(up_bytes) != self.expert_up_per or len(dn_bytes) != self.expert_down_per:
                    raise _err(f"layer {s.moe} expert {e}: re-encoded sizes differ")
                yield up_bytes + dn_bytes

    def close_resources(self):
        self.reader.close()


def type_bytes(type_name: str, shape: list[int]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    if type_name == "F32":
        return 4 * n
    if type_name == "BF16":
        return 2 * n
    if type_name == "Q8_0":
        if n % 32:
            raise _err(f"Q8_0 tensor {shape} has {n} values, not whole 32-value blocks")
        return n // 32 * 34
    if type_name == "MXFP8":
        if n % 128:
            raise _err(f"MXFP8 tensor {shape} has {n} values, not whole 128-value blocks")
        return n // 128 * 132
    raise _err(f"unknown pack tensor type {type_name}")
