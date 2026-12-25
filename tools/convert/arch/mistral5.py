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
    `experts.layout` v6 line per MoE layer.  A non-MXFP4 expert type in a UD quant is re-encoded from its dequantized
    rows to MXFP4 only with `--compat-bf16`; without it the conversion refuses and names the tensor and type, never
    relabels bytes.

Without `--compat-bf16` nothing rounds: a dense matrix whose sources are all Q8_0 keeps their bytes (type 8), its rows
reordered and joined as above, for the engines that take Q8_0 there.
Every GGUF type conversion that rounds (dense quantized -> MXFP8/BF16/F32, float -> MXFP8, non-MXFP4 experts) needs
`--compat-bf16`, recorded in `meta.conversions`.  Exact copies/widenings (F32->F32, BF16->F32, F16->F32,
BF16->BF16, or F32->BF16 when every low 16 bits are zero) need no flag.  Unsupported tensors, MTP/next-n blocks,
vision tensors and a separate `--mmproj` are refused explicitly; the local Unsloth GGUFs carry no MTP or vision.

`--verify` re-runs the conversion plan from the source GGUF and checks every section's hash, alignment, metadata and
every tensor byte (add `--compat-bf16` through the pack's recorded conversion mode).
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import re
import tempfile
import time
from pathlib import Path

import numpy as np

import model_sections as S
from . import Arch, gguf_stem, register

from mistral5_gguf import (ARCH, SOURCE_ARCHES, PACK_TYPE_ID, FLOAT_TYPES, MXFP4_ID, MXFP8_ID, BF16_ID, F32_ID,
                           GGUF_BLOCK, QUANT_DEQUANT, READABLE_TYPES, Geo, Geometry, Sublayer, Reader, _err,
                           _esc_shape, _row_width_ok, _decode_flat, _bf16_to_f32, _inverse_sigmoid_f32,
                           _inverse_retention, _f32_bytes, _bf16_bytes, _unreorder_rows, _mxfp8_encode,
                           mxfp4_quantize_rows, _exact_f32_bf16, GLOBAL_TENSOR_ROLES, SOURCE_TENSOR_ROLES)
from mistral5_plan import Plan, OutItem, type_bytes


def _meta_geometry(geo: Geometry, plan) -> dict:
    return {
        "layer_pattern": geo.pattern,
        "layer_kinds": geo.pattern,
        "block_count": len(geo.pattern),
        "gguf_block_count": geo.n_blocks,
        "sublayers": [dataclasses.asdict(s) for s in geo.sublayers],
        "gdp": {"head_count": geo.gdp_heads, "key_length": geo.gdp_k, "value_length": geo.gdp_v,
                "householder_count": geo.gdp_n, "conv_kernel": geo.gdp_conv},
        "residual": {"stream_count": geo.streams, "max_forget": plan.max_forget},
        "experts": {"count": geo.n_expert, "used_count": geo.expert_used, "shared_count": 1,
                    "feed_forward_length": geo.expert_ff, "latent_length": geo.latent,
                    "layers": geo.n_moe, "source_types": [{"layer": e["layer"], "up": e["up"], "down": e["down"]}
                                                          for e in plan.expert_layers]},
    }


class Mistral5(Arch):
    name = ARCH
    side_sections = False            # no hc8, no separate mmproj/mtp side sections; all weights in gguf + experts
    mmproj_only = False
    sampling_kv = {"general.sampling.temp": 1.0, "general.sampling.top_p": 1.0, "general.sampling.min_p": 0.005}
    expert_roles = ("up", "down")
    form_table = {
        "attn_norm.weight": "F32", "ffn_norm.weight": "F32", "output_norm.weight": "F32",
        "hc_attn_read.weight": "F32", "hc_attn_write.weight": "F32", "hc_attn_mix.weight": "F32",
        "hc_ffn_read.weight": "F32", "hc_ffn_write.weight": "F32", "hc_ffn_mix.weight": "F32",
        "hc_moe_read.weight": "F32", "hc_head_read.weight": "F32", "exp_probs_b.bias": "F32",
        "ssm_a.weight": "F32", "ssm_dt.bias": "F32", "ssm_norm.weight": "F32", "ssm_conv1d.weight": "F32",
        "indexer.q_norm.weight": "F32", "indexer.q_norm.bias": "F32",
        "indexer.k_norm.weight": "F32", "indexer.k_norm.bias": "F32",
        "ffn_pre_exp_norm.weight": "F32", "ffn_routed_norm.weight": "F32",
        "token_embd.weight": "BF16", "output.weight": "MXFP8",
        "ffn_gate_inp.weight": "BF16", "ffn_latent_down.weight": "BF16", "ffn_latent_up.weight": "BF16",
        "ssm_alpha.weight": "BF16", "ssm_beta.weight": "BF16",
        "indexer.attn_k.weight": "BF16", "indexer.proj.weight": "BF16",
        "attn_q.weight": "MXFP8", "attn_k.weight": "MXFP8", "attn_v.weight": "MXFP8",
        "attn_output.weight": "MXFP8", "attn_gate.weight": "MXFP8",
        "ffn_up.weight": "MXFP8", "ffn_down.weight": "MXFP8",
        "ffn_up_shexp.weight": "MXFP8", "ffn_down_shexp.weight": "MXFP8",
        "indexer.attn_q_b.weight": "MXFP8",
        "ffn_up_exps.weight": "MXFP4", "ffn_down_exps.weight": "MXFP4",
    }

    def form_of(self, name: str):
        import re
        return self.form_table.get(re.sub(r"^blk\.\d+\.", "", name))

    def license(self, kv: dict) -> dict:
        lic = {"name": "Mistral 5 Ecosystem Open-Weight License"}
        if kv.get("general.license.link"):
            lic["url"] = str(kv["general.license.link"])
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = str(kv["general.quantized_by"])
        return lic

    def default_name(self, first_gguf, kv, sections_from=False) -> str:
        stem = gguf_stem(first_gguf)
        base = str(kv.get("general.name") or "Mistral-5-Nano")
        if stem.startswith(base):
            tail = stem[len(base):].strip("-_ ")
            return f"{base} {tail}" if tail else base
        return base if base else stem

    def check(self, kv: dict, own: dict):
        # metadata-only validation (mirrors Geometry + Plan._validate's metadata half)
        geo = Geometry(kv)
        # if metadata carries an explicit layer pattern, verify it matches the per-layer arrays we rebuild
        declared = kv.get(geo.prefix + "layer_pattern")
        if isinstance(declared, str) and declared != geo.pattern:
            raise _err(f"{geo.prefix}layer_pattern {declared!r} does not match the block metadata pattern {geo.pattern!r}")
        return None

    def check_tensors(self, tensors: dict) -> None:
        """Names/types must be recognizable GGUF roles (shape/geometry checks run in Plan)."""
        for name, t in tensors.items():
            if name in GLOBAL_TENSOR_ROLES:
                pass
            elif m := re.match(r"^blk\.\d+\.(.+)$", name):
                if m.group(1) not in SOURCE_TENSOR_ROLES:
                    raise _err(f"{name}: unsupported mistral5 GGUF tensor role {m.group(1)!r}")
            else:
                raise _err(f"{name}: unsupported global mistral5 GGUF tensor")
            if t.type_name not in READABLE_TYPES and t.type_name != "MXFP4":
                raise _err(f"{name}: unsupported GGUF type {t.type_name}")

    def split_source(self, model, kv):
        kv2 = {k: v for g in getattr(model, "files", ()) for k, v in g.metadata.items()}
        Geometry(kv2)


def build_pack_kv(geo: Geometry, plan: Plan, name: str, source_kv: dict) -> dict:
    import tokenizer as T
    p = geo.prefix
    src = source_kv
    out = {}
    # general metadata: keep the source's descriptive fields, normalize what the pack owns
    for k, v in src.items():
        if k.startswith("general.") and k not in ("general.architecture", "general.file_type",
                                                  "general.quantization_version", "general.name", "general.license",
                                                  "general.license.name"):
            out[k] = v
    out["general.architecture"] = ARCH
    out["general.type"] = str(src.get("general.type") or "model")
    out["general.name"] = name
    out["general.license"] = "mistral-5-ecosystem-open-weight-license"
    if src.get("general.license.name"):
        out["general.license.name"] = src["general.license.name"]
    if src.get("general.license.link"):
        out["general.license.link"] = src["general.license.link"]
    # tokenizer metadata: preserve arrays/ids, normalize the pre-tokenizer label and drop scores (as checkpoint packs do)
    for k, v in src.items():
        if k.startswith("tokenizer.") and k not in ("tokenizer.ggml.pre", "tokenizer.ggml.scores"):
            out[k] = v
    out["tokenizer.ggml.pre"] = ARCH
    if "tokenizer.ggml.add_bos_token" not in out:
        out["tokenizer.ggml.add_bos_token"] = True
    A = ARCH + "."
    out.update({
        A + "block_count": len(geo.pattern),
        A + "layer_pattern": geo.pattern,
        A + "context_length": geo.context,
        A + "embedding_length": geo.H,
        A + "feed_forward_length": geo.dense_ff,
        A + "vocab_size": geo.V,
        A + "attention.layer_norm_rms_epsilon": geo.rms_eps,
        A + "attention.head_count": geo.n_head,
        A + "attention.head_count_kv": geo.kv_heads,
        A + "attention.key_length": geo.head_dim,
        A + "attention.indexer.head_count": geo.idx_heads,
        A + "attention.indexer.key_length": geo.idx_dim,
        A + "attention.indexer.top_k": geo.top_k,
        A + "attention.indexer.layer_norm_epsilon": geo.idx_eps,
        A + "gdp.head_count": geo.gdp_heads,
        A + "gdp.key_length": geo.gdp_k,
        A + "gdp.value_length": geo.gdp_v,
        A + "gdp.householder_count": geo.gdp_n,
        A + "gdp.conv_kernel": geo.gdp_conv,
        A + "residual.stream_count": geo.streams,
        A + "residual.max_forget": plan.max_forget,
        A + "expert_count": geo.n_expert,
        A + "expert_used_count": geo.expert_used,
        A + "expert_shared_count": 1,
        A + "expert_feed_forward_length": geo.expert_ff,
        A + "expert_latent_length": geo.latent,
        A + "expert_weights_scale": geo.routed_scale,
        A + "expert_layer_count": geo.n_moe,
        A + "activation_clamp": 16.0,
        A + "nextn_predict_layers": 0,
        A + "nextn_depth": 0,
        "general.file_type": MXFP4_ID,
        "general.quantization_version": 2,
    })
    # tokenizer version/pattern: mirror checkpoint packs where the source tells us
    if src.get(p + "tokenizer.pattern") is not None:
        out[A + "tokenizer.pattern"] = src[p + "tokenizer.pattern"]
    if src.get(p + "tokenizer.version") is not None:
        out[A + "tokenizer.version"] = src[p + "tokenizer.version"]
    elif src.get("tokenizer.ggml.pre") in ("tekken-num3", "tekken"):
        out[A + "tokenizer.version"] = "v15"
    if src.get("tokenizer.chat_template"):
        out["tokenizer.chat_template"] = src["tokenizer.chat_template"]
    for k, v in Mistral5().sampling_kv.items():
        out.setdefault(k, v)
    return out


def _expert_format(plan: Plan) -> str:
    own = {t for e in plan.expert_layers for t in (e["up"], e["down"])}
    if own == {"MXFP4"}:
        return "MXFP4"
    return "MXFP4 (re-encoded from source quant types)" if plan.compat else "the source's types, by layer in experts.layout"


def _meta(model: S.SourceModel, geo: Geometry, plan: Plan, kv_pack: dict, name: str, compat: bool,
          sources: list[dict], tensor_entries: dict, arch: Mistral5) -> dict:
    return {
        "format": "basalt",
        "version": 2,
        "name": name,
        "arch": ARCH,
        "converter": {"tool": "tools/convert/convert.py"},
        "sources": sources,
        "gguf_kv": kv_pack,
        "tensors": tensor_entries,
        "conversions": {"compat_bf16": bool(compat), "tensors": list(plan.records),
                        "experts": list(plan.expert_records)},
        "geometry": _meta_geometry(geo, plan),
        "license": arch.license(kv_pack),
        "experts": {"format": _expert_format(plan), "blob_order": ["up", "down"],
                    "n_expert": geo.n_expert, "layers": geo.n_moe,
                    "source_types": list(plan.expert_layers)},
        "mtp": None,
        "vision": None,
    }


def _source_paths(given):
    if isinstance(given, (str, Path)):
        given = [given]
    else:
        given = [Path(p) for p in given]
    if len(given) == 1:
        return S.expand_shards(Path(given[0]))
    return [Path(p) for p in given]


def _prepare(a, paths):
    model = S.SourceModel(paths)
    kv_src = model.files[0].metadata
    geo = Geometry(kv_src)
    compat = bool(getattr(a, "compat_bf16", False))
    plan = Plan(model, geo, compat, kv_src)
    arch = Mistral5()
    name = getattr(a, "name", None) or arch.default_name(paths[0], kv_src)
    kv_pack = build_pack_kv(geo, plan, name, kv_src)
    return model, geo, compat, plan, arch, name, kv_pack


# ------------------------------------------------------------------ build
def build(a, paths, out, dry):
    import convert
    import tokenizer as T
    from convert_job import SMALL_SECTIONS_BYTES, DryWriter, Job, check_room, die, source_record
    from model_file import Stream, TENSOR_ALIGN

    out = Path(out)
    for opt, why in (("sections_from", "--sections-from"), ("mtp_source", "--mtp-source"),
                     ("mtp_dense", "--mtp-dense"), ("draft_vocab", "--draft-vocab"),
                     ("dspark", "--dspark"), ("dfly", "--dfly"), ("dmtp", "--dmtp"),
                     ("drafter", "--drafter"), ("hf_dir", "--hf-dir")):
        if getattr(a, opt, None):
            die(f"nemochonk GGUF conversion does not take {why}")
    if getattr(a, "mmproj", None) and not getattr(a, "no_vision", False):
        die("a nemochonk text GGUF has no separate mmproj; mistral5 vision tensors (v.*) are not converted from GGUF "
            "(use --no-vision for a text-only GGUF)")
    if out.exists() and not getattr(a, "force", False):
        die(f"{out} exists (use --force to overwrite)")
    try:
        model, geo, compat, plan, arch, name, kv_pack = _prepare(a, paths)
    except S.ConvertError as e:
        die(str(e))
    err = None
    if not dry:
        check_room(out, plan.expert_total + sum(item.size for item in plan.items) + SMALL_SECTIONS_BYTES)
    partial, w = (None, DryWriter()) if dry else S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            try:
                T.extract_metadata(kv_pack, Path(tmp))
            except (ValueError, KeyError) as e:
                raise S.ConvertError(f"tokenizer extraction failed: {e}")
            print("writing sections:", flush=True)
            for p in sorted(q for q in (Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            job.chunks("experts", plan.expert_chunks(), plan.expert_total)
            job.bytes("experts.layout", plan.experts_layout())
            t0 = time.time()
            parts = []
            for item in plan.items:
                if item.raw is not None:
                    parts.append(item.raw)
                else:
                    parts.append(Stream(item.size, item.chunks()))
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t0)
            tensors = {}
            for item, off in zip(plan.items, offs):
                tensors[item.name] = {"type": item.type_name, "type_id": PACK_TYPE_ID[item.type_name],
                                      "shape": list(reversed(item.shape)), "bytes": item.size, "offset": off,
                                      "how": item.how}
            sources = [source_record(p) for p in model.paths]
            meta = _meta(model, geo, plan, kv_pack, name, compat, sources, tensors, arch)
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        err = str(e)
    except (OSError, ValueError, KeyError, NotImplementedError) as e:
        err = f"{type(e).__name__}: {e}"
    finally:
        plan.close()
        if not ok and not dry:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    if err is not None:
        die(err)
    if dry:
        end = w.pos
        print(f"dry run: {'section':<28} {'offset':>16} {'bytes':>16}")
        for sec_name, off, size, _ in w.entries:
            print(f"         {sec_name:<28} {off:>16} {size:>16}")
        print(f"dry run: {len(w.entries)} sections, {end} bytes ({end / (1 << 30):.3f} GiB) -> {out}")
        return
    S.publish_pack(partial, out, getattr(a, "force", False))
    total = out.stat().st_size
    print(f"done: {len(job.rows)} sections, {total / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


# ------------------------------------------------------------------ verify
def _compare_chunks(m, section: str, expected, label: str, bad) -> bool:
    """Compare a section's bytes with `expected` (bytes or iterable of bytes chunks)."""
    path, off, size = m.at(section)
    if isinstance(expected, (bytes, bytearray)):
        expected = [bytes(expected)]
    at = 0
    with open(path, "rb") as f:
        f.seek(off)
        for chunk in expected:
            chunk = bytes(chunk)
            got = f.read(len(chunk))
            if got != chunk:
                bad(f"{label}: bytes differ from the source conversion")
                return False
            at += len(chunk)
        if at != size:
            bad(f"{label}: section size {size} != generated {at}")
            return False
    return True


def verify(pack: str, first_gguf, workers: int = 16) -> bool:
    """Read a mistral5 pack built from a nemochonk GGUF back against that GGUF (deterministic re-conversion)."""
    import tokenizer as T
    from convert_job import source_record
    from model_file import ModelFile, TENSOR_ALIGN

    problems = []
    def bad(msg):
        problems.append(msg)
        print("  FAIL", msg, flush=True)

    m = ModelFile(pack)
    try:
        meta = json.loads(m.read("meta"))
    except (ValueError, UnicodeDecodeError, KeyError) as e:
        bad(f"meta: not valid JSON ({e})")
        print(f"FAILED: {len(problems)} problems")
        return False
    if meta.get("arch") != ARCH:
        raise S.ConvertError(f"{pack}: arch {meta.get('arch')!r}, not {ARCH}")
    try:
        paths = _source_paths(first_gguf)
        model = S.SourceModel(paths)
        kv_src = model.files[0].metadata
        geo = Geometry(kv_src)
        compat = bool(meta.get("conversions", {}).get("compat_bf16", False))
        plan = Plan(model, geo, compat, kv_src)
    except S.ConvertError as e:
        raise
    arch = Mistral5()
    name = meta.get("name", "")
    try:
        kv_pack = build_pack_kv(geo, plan, name, kv_src)
        sources = [source_record(p) for p in model.paths]
        # sections and hashes
        print("sections:")
        for n in m.names():
            off, size = m.section(n)
            good = m.verify(n)
            print(f"  {n:<24} {off:>16} {size:>16}  {'sha256 ok' if good else 'sha256 MISMATCH'}", flush=True)
            if off % (2 << 20):
                bad(f"section {n}: offset {off} is not 2 MiB aligned")
            if not good:
                bad(f"section {n}: sha256 differs from its bytes")
        expected_sections = {"tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/token_type.json",
                             "tokenizer/tokenizer.json", "experts", "experts.layout", "gguf", "meta"}
        with tempfile.TemporaryDirectory() as tmp:
            try:
                T.extract_metadata(kv_pack, Path(tmp))
            except (ValueError, KeyError) as e:
                bad(f"tokenizer extraction fails: {e}")
            else:
                for p in sorted(q for q in (Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                    sec = f"tokenizer/{p.name}"
                    expected_sections.add(sec)
                    if sec not in m.sections:
                        bad(f"missing section {sec}")
                    elif m.read(sec) != p.read_bytes():
                        bad(f"{sec}: differs from the source tokenizer")
        for sec in sorted(set(m.names()) - expected_sections):
            bad(f"unexpected section {sec}")
        for sec in sorted(expected_sections - set(m.names())):
            bad(f"missing section {sec}")
        if m.read("experts.layout") != plan.experts_layout():
            bad("experts.layout differs from the source conversion")
        if "experts" in m.sections:
            _compare_chunks(m, "experts", plan.expert_chunks(), "experts", bad)
        expected_offsets = []
        # expected offsets need the same add_parts alignment; compute from item sizes
        pos = 0
        for item in plan.items:
            pad = (-pos) % TENSOR_ALIGN
            pos += pad
            expected_offsets.append(pos)
            if item.size != type_bytes(item.type_name, item.shape):
                bad(f"{item.name}: internal size mismatch")
            pos += item.size
        tensors = {item.name: {"type": item.type_name, "type_id": PACK_TYPE_ID[item.type_name],
                               "shape": list(reversed(item.shape)), "bytes": item.size, "offset": off,
                               "how": item.how}
                   for item, off in zip(plan.items, expected_offsets)}
        expected_meta = _meta(model, geo, plan, kv_pack, name, compat, sources, tensors, arch)
        if meta != expected_meta:
            # show the first differing top-level key for diagnosis
            diff = [k for k in set(meta) | set(expected_meta) if meta.get(k) != expected_meta.get(k)]
            bad(f"meta differs from the freshly computed metadata ({', '.join(sorted(diff)[:8])})")
        if "gguf" in m.sections:
            # compare each tensor's bytes, streaming where needed
            for item in plan.items:
                if item.name not in meta.get("tensors", {}):
                    continue
                off = meta["tensors"][item.name]["offset"]
                path, sec_off, sec_size = m.at("gguf")
                if item.raw is not None:
                    src_path, src_off, size = item.raw
                    if off + size > sec_size:
                        bad(f"{item.name}: lies outside gguf ({off}+{size} > {sec_size})")
                        continue
                    with open(path, "rb") as f, open(src_path, "rb") as sf:
                        f.seek(sec_off + off); sf.seek(src_off)
                        left = size
                        ok = True
                        while left > 0:
                            k = min(8 << 20, left)
                            if f.read(k) != sf.read(k):
                                bad(f"{item.name}: bytes differ from the source")
                                ok = False
                                break
                            left -= k
                    continue
                at = sec_off + off
                if off + item.size > sec_size:
                    bad(f"{item.name}: lies outside gguf")
                    continue
                with open(path, "rb") as f:
                    f.seek(at)
                    total = 0
                    for chunk in item.chunks():
                        if f.read(len(chunk)) != chunk:
                            bad(f"{item.name}: bytes differ from the source conversion")
                            break
                        total += len(chunk)
                    else:
                        if total != item.size:
                            bad(f"{item.name}: generated {total} bytes, expected {item.size}")
    finally:
        plan.close()
    print(f"{'OK' if not problems else 'FAILED: %d problems' % len(problems)}")
    return not problems


ARCH_RULE = Mistral5()
register(ARCH_RULE, "nemochonk", "mistral5")
