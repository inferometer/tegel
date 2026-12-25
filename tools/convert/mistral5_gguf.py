"""Mistral 5 Nano (GGUF architecture `nemochonk`) -> Basalt mistral5 pack.

The source is the llama.cpp-converted NemoChonk GGUF (Unsloth's UD quants, for example):
40 mixer blocks that fold each block's dense MLP or MoE into the same `blk.N`, while Basalt's mistral5 pack has a
72-character sublayer pattern (`M` DeltaProduct at GDP blocks, `*` sparse attention at SDSA blocks, `E` after a mixer
whose FFN is the shortcut MoE, `-` as the separate dense-MLP sublayer).  The converter rebuilds that pattern from
`attention.head_count_kv` (non-zero on SDSA) and `feed_forward_length` / `expert_feed_forward_length`, writes
the pack's `blk.<sublayer>.*` names, and records `meta.geometry` with the block map.

llama.cpp's NemoChonk converter baked several release transformations into the GGUF; this converter reverses them:
  * `hc_*_read` / `hc_*_write` / `hc_head_read`: stored as sigmoid (or 2*sigmoid) of the release logits -> inverted.
  * `hc_*_mix`: stored as the diagonal of `diag(1 - max_forget * sigmoid(-retention_logit))` -> diagonal validated,
    inverted to the three retention logits for a pack `max_forget` (0.1 where the values allow, slightly wider when
    an F16 source rounded a diagonal to/below 0.9).
  * `ssm_a`: stored as `-exp(A_log)` -> inverted with `log(-ssm_a)` to the pack's `gdp_a_log`.
  * GDP `attn_k` / `attn_v` / `ssm_beta` rows and the k/v `ssm_conv1d` channels: stored in house-holder-major order
    -> restored to the release head-major row order.
  * `ssm_conv1d`: the concatenation of q, k and v convolutions -> split, restored and concatenated as F32.
  * separate dense projections and shared/latent/router matrices are re-packed into the pack's combined tensors
    (`gdp_in`, `gdp_ab`, `attn_qkv`, `idx_kw`, ...); projections become MXFP8 (type 46, own smallest power-of-two
    scale per 32 values), routers/latents/decay/beta/idx keys/embedding become BF16, norms and transforms F32.
  * routed experts: MXFP4 (ggml type 39) bytes are copied bit-exact into `[up | down]` blobs in `experts` with an
    `experts.layout` v6 line per MoE layer.  Other expert types keep their bytes too, under their own type ids; with
    `--compat-bf16` they are re-encoded from their dequantized rows to MXFP4.

Without `--compat-bf16` a quantized matrix keeps its bytes (the old-GPU backend multiplies every type).  With it the
pack takes the main backend's forms, and every conversion that rounds is recorded in `meta.conversions`.  Exact copies/widenings (F32->F32, BF16->F32, F16->F32,
BF16->BF16, or F32->BF16 when every low 16 bits are zero) need no flag.  Unsupported tensors, MTP/next-n blocks,
vision tensors and a separate `--mmproj` are refused explicitly; the local Unsloth GGUFs carry no MTP or vision.

`--verify` re-runs the conversion plan from the source GGUF and checks every section's hash, alignment, metadata and
every tensor byte (add `--compat-bf16` through the pack's recorded conversion mode).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import ggufq
import model_sections as S
import quant_codecs as QC


ARCH = "mistral5"
SOURCE_ARCHES = ("nemochonk", "mistral5")
PREFIXES = ("nemochonk.", "mistral5.")
FLOAT_TYPES = frozenset({"F32", "F16", "BF16"})
MXFP4_ID, MXFP8_ID, BF16_ID, F32_ID = 39, 46, 30, 0
STREAMS = 3
# ggufq dequantizers available for dense tensors and re-encoded experts
QUANT_DEQUANT = frozenset({"Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K",
                           "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS"})
PACK_TYPE_ID = {"F32": F32_ID, "BF16": BF16_ID, "MXFP8": MXFP8_ID, "MXFP4": MXFP4_ID,
                **{t: ggufq.GGMLQuantizationType[t].value for t in QUANT_DEQUANT}}
READABLE_TYPES = FLOAT_TYPES | QUANT_DEQUANT | frozenset({"MXFP8"})
GGUF_BLOCK = {"F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22),
              "Q5_1": (32, 24), "Q8_0": (32, 34), "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144),
              "Q5_K": (256, 176), "Q6_K": (256, 210), "IQ1_S": (256, 50), "IQ1_M": (256, 56),
              "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ2_S": (256, 82), "IQ3_XXS": (256, 98),
              "IQ3_S": (256, 110), "IQ4_NL": (32, 18), "IQ4_XS": (256, 136), "MXFP8": (128, 132),
              "MXFP4": (32, 17)}
# suffixes whose pack form is production-free BF16 after the GGUF conversion
BF16_OUTPUT_SUFFIXES = frozenset({"gdp_ab", "idx_kw", "moe_router", "moe_lat_down", "moe_lat_up"})
# suffixes whose pack form is F32 (norms, ports, biases, decays, convolutions)
F32_OUTPUT_SUFFIXES = frozenset({"attn_norm", "ffn_norm", "output_norm", "attn_read", "attn_write", "attn_retain",
                                 "ffn_read", "ffn_write", "ffn_retain", "moe_read", "readout", "moe_norm", "moe_router_bias",
                                 "moe_lat_norm", "gdp_conv", "gdp_a_log", "gdp_dt_bias", "gdp_norm", "idx_q_norm",
                                 "idx_q_norm_b", "idx_k_norm", "idx_k_norm_b"})
# suffixes whose pack form is MXFP8
MXFP8_OUTPUT_SUFFIXES = frozenset({"gdp_in", "gdp_out", "attn_qkv", "attn_out", "idx_q", "ffn_up", "ffn_down",
                                   "shexp_up", "shexp_down", "output"})
SOURCE_TENSOR_ROLES = {
    "attn_norm.weight", "hc_attn_read.weight", "hc_attn_write.weight", "hc_attn_mix.weight",
    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_gate.weight",
    "ssm_conv1d.weight", "ssm_alpha.weight", "ssm_beta.weight", "ssm_a.weight", "ssm_dt.bias", "ssm_norm.weight",
    "indexer.attn_q_b.weight", "indexer.attn_k.weight", "indexer.proj.weight", "indexer.q_norm.weight",
    "indexer.q_norm.bias", "indexer.k_norm.weight", "indexer.k_norm.bias",
    "ffn_norm.weight", "hc_ffn_read.weight", "hc_ffn_write.weight", "hc_ffn_mix.weight", "hc_moe_read.weight",
    "ffn_pre_exp_norm.weight", "ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_latent_down.weight",
    "ffn_latent_up.weight", "ffn_down_shexp.weight", "ffn_up_shexp.weight", "ffn_routed_norm.weight",
    "ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_up.weight", "ffn_down.weight",
}
GLOBAL_TENSOR_ROLES = {"token_embd.weight", "output.weight", "output_norm.weight", "hc_head_read.weight"}


def _err(msg: str):
    return S.ConvertError(msg)


def _bf16_to_f32(u: np.ndarray) -> np.ndarray:
    return ((np.asarray(u, dtype=np.uint16).astype(np.uint32)) << np.uint32(16)).view(np.float32)


def _esc_shape(shape) -> list[int]:
    out = [int(d) for d in shape]
    while len(out) > 1 and out[-1] == 1:
        out.pop()
    return out


def _row_width_ok(cols: int, type_name: str) -> bool:
    be = GGUF_BLOCK.get(type_name)
    return be is None or cols % be[0] == 0


# ------------------------------------------------------------------ metadata geometry
@dataclass
class Sublayer:
    block: int           # pack sublayer index (blk.N)
    gguf: int            # GGUF block index (blk.M)
    kind: str            # "gdp" | "sdsa" | "mlp"
    moe: int = -1        # MoE layer ordinal (0..n_moe-1) or -1


@dataclass
class Geo:
    prefix: str
    n_blocks: int
    H: int
    V: int
    context: int
    rms_eps: float
    idx_eps: float
    n_head: int
    head_dim: int
    kv_heads: int
    idx_heads: int
    idx_dim: int
    top_k: int
    gdp_heads: int
    gdp_k: int
    gdp_v: int
    gdp_n: int
    gdp_conv: int
    streams: int
    dense_ff: int
    n_expert: int
    expert_used: int
    expert_ff: int
    latent: int
    routed_scale: float
    pattern: str
    sublayers: list[Sublayer]
    n_moe: int
    heads_kv: list[int]
    ffl: list[int]
    effl: list[int]


def _kv_pos(kv, key, what, integer=True):
    v = kv.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
        raise _err(f"the GGUF lacks a positive {what} ({key}={v!r})")
    if integer and int(v) != v:
        raise _err(f"{key}={v!r} is not an integer")
    return int(v) if integer else float(v)


def _kv_nonneg(kv, key, default=None, required=False):
    if key not in kv or kv.get(key) is None:
        if required:
            raise _err(f"the GGUF lacks {key}")
        return default
    v = kv[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or int(v) != v or v < 0:
        raise _err(f"{key}={v!r} is not a non-negative integer")
    return int(v)


def _per_layer(kv, key, n, default=None, required=True):
    v = kv.get(key, default)
    if v is None:
        if required:
            raise _err(f"the GGUF lacks {key}")
        return [0] * n
    if isinstance(v, list):
        if len(v) != n:
            raise _err(f"{key} lists {len(v)} entries, the model has {n} blocks")
        vals = v
    else:
        vals = [v] * n
    out = []
    for i, x in enumerate(vals):
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or int(x) != x or x < 0:
            raise _err(f"{key}[{i}]={x!r} is not a non-negative integer")
        out.append(int(x))
    return out


def _source_prefix(kv) -> str:
    arch = kv.get("general.architecture")
    if arch not in SOURCE_ARCHES:
        raise _err(f"not a nemochonk / mistral5 GGUF (general.architecture={arch!r})")
    p = arch + "."
    if not any(k.startswith(p) for k in kv):
        other = "mistral5." if p == "nemochonk." else "nemochonk."
        if any(k.startswith(other) for k in kv):
            return other
    return p


def render_pattern(kv, geo_kv=None) -> tuple[str, list[Sublayer], int]:
    """Rebuild the 72-character (for the 40-block release) pack pattern and sublayer -> block map."""
    geo = geo_kv
    p = geo["prefix"]
    n = geo["n"]
    hk = geo["heads_kv"]
    ff = geo["ffl"]
    eff = geo["effl"]
    chars = []
    sub = []
    moe = 0
    for i in range(n):
        if hk[i] > 0:
            kind, letter = "sdsa", "*"
        else:
            kind, letter = "gdp", "M"
        idx = len(chars)
        chars.append(letter)
        if eff[i] > 0 and ff[i] > 0:
            raise _err(f"{p}block {i} has both feed_forward_length={ff[i]} and expert_feed_forward_length={eff[i]}")
        if eff[i] > 0:
            sub.append(Sublayer(idx, i, kind, moe))
            moe += 1
            chars.append("E")
        else:
            sub.append(Sublayer(idx, i, kind, -1))
        if ff[i] > 0:
            idx2 = len(chars)
            chars.append("-")
            sub.append(Sublayer(idx2, i, "mlp", -1))
    return "".join(chars), sub, moe


class Geometry:
    """The engine-facing geometry derived from a `nemochonk` GGUF's metadata."""

    def __init__(self, kv: dict):
        self.kv = kv
        p = self.prefix = _source_prefix(kv)
        self.n_blocks = n = _kv_pos(kv, p + "block_count", "block_count")
        self.H = _kv_pos(kv, p + "embedding_length", "embedding_length")
        self.context = _kv_pos(kv, p + "context_length", "context_length", integer=False)
        self.context = int(kv.get(p + "context_length"))
        self.V = _kv_nonneg(kv, p + "vocab_size", 0)
        if self.V <= 0:
            raise _err(f"{p}vocab_size is missing or not positive")
        self.rms_eps = _kv_pos(kv, p + "attention.layer_norm_rms_epsilon", "attention.layer_norm_rms_epsilon", integer=False)
        self.idx_eps = _kv_pos(kv, p + "attention.layer_norm_epsilon", "attention.layer_norm_epsilon", integer=False)
        self.n_head = _kv_pos(kv, p + "attention.head_count", "attention.head_count")
        self.head_dim = _kv_pos(kv, p + "attention.key_length", "attention.key_length")
        if p + "attention.value_length" in kv:
            val_dim = _kv_pos(kv, p + "attention.value_length", "attention.value_length")
            if self.head_dim != val_dim:
                raise _err(f"{p}attention.key_length {self.head_dim} and attention.value_length {val_dim} differ")
        for key, want, what in (("router_bias_space", "score", "score-space router bias"),
                                ("expert_gating_func", 2, "sigmoid gating")):
            v = kv.get(p + key)
            if v is not None and v != want:
                raise _err(f"{p}{key}={v!r}; this mistral5 pack path supports only {what}")
        wn = kv.get(p + "expert_weights_norm")
        if wn is False:
            raise _err(f"{p}expert_weights_norm=false; the mistral5 pack normalizes the top-k scores")
        self.idx_heads = _kv_pos(kv, p + "attention.indexer.head_count", "attention.indexer.head_count")
        self.idx_dim = _kv_pos(kv, p + "attention.indexer.key_length", "attention.indexer.key_length")
        self.top_k = _kv_pos(kv, p + "attention.indexer.top_k", "attention.indexer.top_k")
        self.heads_kv = _per_layer(kv, p + "attention.head_count_kv", n)
        if any(v not in (0, 1) for v in self.heads_kv):
            raise _err(f"{p}attention.head_count_kv must be 0 or 1 per block")
        self.kv_heads = 1
        self.ffl = _per_layer(kv, p + "feed_forward_length", n)
        self.effl = _per_layer(kv, p + "expert_feed_forward_length", n)
        dense_vals = {v for v in self.ffl if v > 0}
        if len(dense_vals) > 1:
            raise _err(f"{p}feed_forward_length has several positive widths {sorted(dense_vals)}; the pack carries one")
        self.dense_ff = next(iter(dense_vals), 0)
        moe_vals = {v for v in self.effl if v > 0}
        if len(moe_vals) > 1:
            raise _err(f"{p}expert_feed_forward_length has several positive widths {sorted(moe_vals)}; the pack carries one")
        self.expert_ff = next(iter(moe_vals), 0)
        self.n_expert = _kv_nonneg(kv, p + "expert_count", 0)
        self.expert_used = _kv_nonneg(kv, p + "expert_used_count", 0)
        if self.n_expert <= 0 or self.expert_used <= 0:
            raise _err(f"the GGUF lacks expert_count / expert_used_count")
        shared = _kv_nonneg(kv, p + "expert_shared_count", 1)
        if shared != 1:
            raise _err(f"{p}expert_shared_count={shared}; mistral5 has one shared expert")
        self.latent = _kv_pos(kv, p + "moe_latent_size", "moe_latent_size")
        self.routed_scale = _kv_pos(kv, p + "expert_weights_scale", "expert_weights_scale", integer=False)
        self.streams = _kv_nonneg(kv, p + "hyper_connection.count", None, required=True)
        if self.streams != STREAMS:
            raise _err(f"{p}hyper_connection.count={self.streams}; mistral5 packs have three streams")
        self.gdp_heads = _kv_pos(kv, p + "ssm.time_step_rank", "ssm.time_step_rank")
        group = _kv_pos(kv, p + "ssm.group_count", "ssm.group_count")
        if group != self.gdp_heads:
            raise _err(f"{p}ssm.group_count={group} and ssm.time_step_rank={self.gdp_heads} differ; the pack has one GDP head count")
        self.gdp_k = _kv_pos(kv, p + "ssm.state_size", "ssm.state_size")
        inner = _kv_pos(kv, p + "ssm.inner_size", "ssm.inner_size")
        if inner % self.gdp_heads:
            raise _err(f"{p}ssm.inner_size {inner} is not a multiple of ssm.time_step_rank {self.gdp_heads}")
        self.gdp_v = inner // self.gdp_heads
        self.gdp_conv = _kv_pos(kv, p + "ssm.conv_kernel", "ssm.conv_kernel")
        if not 2 <= self.gdp_conv <= 9:
            raise _err(f"{p}ssm.conv_kernel={self.gdp_conv} is outside 2..9")
        self.gdp_n = 0   # derived from tensor shapes in Plan (or 3 if the model has no GDP block)
        self.pattern, self.sublayers, self.n_moe = render_pattern(kv, self.meta_dict())
        # tokens / vocab metadata sanity
        if "tokenizer.ggml.tokens" in kv:
            toks = kv["tokenizer.ggml.tokens"]
            if isinstance(toks, list) and len(toks) != self.V:
                raise _err(f"tokenizer.ggml.tokens has {len(toks)} entries, vocab_size is {self.V}")
        if self.n_moe == 0 and self.n_expert:
            # a dense-only synthetic GGUF is not a mistral5 model; require at least one E block
            raise _err("the GGUF has no MoE block (expert_feed_forward_length is zero on every block)")

    def meta_dict(self) -> dict:
        return {"prefix": self.prefix, "n": self.n_blocks, "heads_kv": self.heads_kv, "ffl": self.ffl,
                "effl": self.effl}


def _derive_gdp_n(model, geo: Geometry) -> int:
    """Derive the Householder step count from GDP tensor shapes (llama.cpp hardcodes 3; the pack records it)."""
    from_k = set()
    for s in geo.sublayers:
        if s.kind != "gdp":
            continue
        for suf, den in (("attn_k.weight", geo.gdp_heads * geo.gdp_k),
                         ("attn_v.weight", geo.gdp_heads * geo.gdp_v),
                         ("ssm_beta.weight", geo.gdp_heads)):
            n = f"blk.{s.gguf}.{suf}"
            if n not in model.where or den <= 0:
                continue
            sh = _esc_shape(model.where[n][1].shape)
            if len(sh) != 2:
                continue
            rows = sh[1]
            if rows % den:
                raise _err(f"{n}: {rows} rows are not a multiple of {den}")
            from_k.add(rows // den)
    if not from_k:
        return 3
    if len(from_k) > 1:
        raise _err(f"GDP tensor shapes disagree on the Householder count: {sorted(from_k)}")
    n = next(iter(from_k))
    if not 1 <= n <= 4:
        raise _err(f"GDP Householder count {n} is outside the engine's 1..4")
    return n


# ------------------------------------------------------------------ values / decode
def _decode_flat(raw: bytes | np.ndarray, type_name: str, name: str) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8) if not isinstance(raw, np.ndarray) else raw
    if type_name == "F32":
        return arr.view("<f4").astype(np.float32, copy=False)
    if type_name == "F16":
        return arr.view("<f2").astype(np.float32)
    if type_name == "BF16":
        return _bf16_to_f32(arr.view("<u2"))
    if type_name == "MXFP8":
        if arr.size % 132:
            raise _err(f"{name}: MXFP8 bytes are not whole 132-byte blocks")
        b = arr.reshape(-1, 132)
        sc = b[:, :4]
        if (sc == 255).any():
            raise _err(f"{name}: an MXFP8 E8M0 scale is NaN (0xFF)")
        codes = b[:, 4:]
        vals = QC.fp8_e4m3_table()[codes.astype(np.int32)].reshape(-1, 4, 32)
        scales = np.ldexp(np.float32(1.0), sc.astype(np.int32) - 127)
        return (vals * scales[:, :, None]).reshape(-1).astype(np.float32, copy=False)
    if type_name in QUANT_DEQUANT:
        try:
            return ggufq.dequantize(arr, ggufq.GGMLQuantizationType[type_name]).astype(np.float32, copy=False)
        except (KeyError, NotImplementedError, ValueError) as e:
            raise _err(f"{name}: cannot dequantize GGUF type {type_name}: {e}")
    raise _err(f"{name}: unsupported GGUF type {type_name}")


def mxfp4_quantize_rows(values: np.ndarray, name: str = "") -> bytes:
    """Float32 rows [rows, cols] (cols a multiple of 32) -> ggml MXFP4 blocks (type 39), own UE8M0 scales.

    Per 32-value block the scale is the smallest power of two that brings the largest magnitude within 6 (E2M1's
    maximum); codes round to nearest E2M1 with ties to the even code, saturating at +-6.
    """
    from fp8_fp4_codecs import e2m1_round
    from checkpoint_experts import mxfp4_rows
    v = np.asarray(values, dtype=np.float32)
    if v.ndim != 2 or v.shape[1] % 32:
        raise _err(f"{name}: MXFP4 needs a two-dimensional tensor whose columns are a multiple of 32")
    rows, cols = v.shape
    if not np.isfinite(v).all():
        raise _err(f"{name}: non-finite value cannot be rounded to MXFP4")
    b = v.reshape(rows, cols // 32, 32)
    amax = np.abs(b).max(axis=2).astype(np.float64)
    e = np.full(amax.shape, -127, dtype=np.int32)
    nz = amax > 0
    if nz.any():
        s = amax[nz] / 6.0
        m, exp = np.frexp(s)
        ee = exp.astype(np.int32) - 1 + (m > 0.5)
        e[nz] = np.clip(ee, -127, 127)
    inv = np.ldexp(1.0, -(e.astype(np.int32)))
    work = (b.astype(np.float64) * inv[:, :, None]).astype(np.float32)
    codes = e2m1_round(work).astype(np.uint8)            # [rows, blocks, 32], codes 0..15
    pairs = (codes[..., 0::2] | (codes[..., 1::2] << np.uint8(4))).reshape(rows, cols // 2)
    sc = (e + 127).astype(np.uint8).reshape(rows, cols // 32)
    try:
        return mxfp4_rows(pairs, sc).tobytes()
    except S.ConvertError:
        raise


def _mxfp8_encode(values: np.ndarray, name: str) -> bytes:
    import checkpoint_mistral5 as M
    v = np.ascontiguousarray(values, dtype=np.float32)
    if v.ndim != 2:
        raise _err(f"{name}: MXFP8 needs a two-dimensional tensor")
    if v.shape[1] % 128:
        raise _err(f"{name}: MXFP8 needs columns a multiple of 128, not {v.shape[1]}")
    return M.mxfp8_scaled(v, None)


def _inverse_sigmoid_f32(y: np.ndarray, name: str) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    out = np.empty_like(y)
    hi = y >= 1.0
    lo = y <= 0.0
    mid = ~(hi | lo)
    out[hi] = 100.0
    out[lo] = -100.0
    out[mid] = np.log(y[mid] / (1.0 - y[mid]))
    if not np.isfinite(out).all():
        raise _err(f"{name}: inverse sigmoid produced a non-finite value")
    return out.astype(np.float32)


def _inverse_retention(diag: np.ndarray, max_forget: float, name: str) -> np.ndarray:
    d = np.asarray(diag, dtype=np.float64)
    out = np.empty(d.shape, dtype=np.float64)
    full = d >= 1.0
    out[full] = 100.0
    mid = ~full
    if mid.any():
        q = (1.0 - d[mid]) / float(max_forget)
        if np.any(q <= 0.0) or np.any(q >= 1.0):
            raise _err(f"{name}: retention diagonal outside the representable range for max_forget {max_forget}")
        out[mid] = np.log((1.0 - q) / q)
    if not np.isfinite(out).all():
        raise _err(f"{name}: non-finite retention logit")
    return out.astype(np.float32)


def _f32_bytes(values: np.ndarray) -> bytes:
    return np.ascontiguousarray(values, dtype="<f4").tobytes()


def _bf16_bytes(values: np.ndarray) -> bytes:
    v = np.ascontiguousarray(values, dtype=np.float32)
    if v.size and not np.isfinite(v).all():
        raise _err("non-finite value cannot be converted to BF16")
    return ggufq.quantize(v, ggufq.GGMLQuantizationType.BF16).tobytes()


def _exact_f32_bf16(values: np.ndarray) -> bool:
    u = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    return not bool(np.count_nonzero(u & np.uint32(0xFFFF)))


class Reader:
    """Bounded reads of source tensors from the GGUF shard(s)."""

    def __init__(self, model: S.SourceModel):
        self.model = model
        self._fh = {}

    def close(self):
        for f in self._fh.values():
            f.close()
        self._fh.clear()

    def _file(self, path):
        f = self._fh.get(path)
        if f is None:
            f = self._fh[path] = open(path, "rb")
        return f

    def raw(self, name: str) -> bytes:
        p, off, size = self.model.abs_range(name)
        return self.raw_range(p, off, size)

    def raw_range(self, path, off: int, n: int) -> bytes:
        f = self._file(path)
        f.seek(off)
        b = f.read(n)
        if len(b) != n:
            raise _err(f"{path}: short read at {off} (wanted {n}, got {len(b)})")
        return b

    def values(self, name: str) -> np.ndarray:
        t = self.model.where[name][1]
        return _decode_flat(self.raw(name), t.type_name, name)

    def matrix(self, name: str) -> np.ndarray:
        t = self.model.where[name][1]
        sh = _esc_shape(t.shape)
        if len(sh) != 2:
            raise _err(f"{name}: expected a 2D tensor, has shape {list(t.shape)}")
        if not _row_width_ok(sh[0], t.type_name):
            raise _err(f"{name}: row width {sh[0]} is not whole {t.type_name} blocks")
        vals = _decode_flat(self.raw(name), t.type_name, name)
        rows, cols = sh[1], sh[0]
        if vals.size != rows * cols:
            raise _err(f"{name}: decoded {vals.size} values, expected {rows} x {cols}")
        return vals.reshape(rows, cols)


def _unreorder_rows(arr: np.ndarray, heads: int, n: int) -> np.ndarray:
    """Undo llama.cpp's `_reorder_updates`: input rows are (step, head, inner), output (head, step, inner)."""
    rows, cols = arr.shape
    if heads <= 0 or n <= 0 or rows % (heads * n):
        raise _err(f"cannot undo the Householder row order on a {rows} x {cols} matrix ({heads} x {n})")
    inner = rows // (heads * n)
    a = np.ascontiguousarray(arr).reshape(n, heads, inner, cols)
    return a.transpose(1, 0, 2, 3).reshape(rows, cols)


# ------------------------------------------------------------------ tensor table
