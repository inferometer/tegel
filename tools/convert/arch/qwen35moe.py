"""The routed-expert variant of the Qwen3.5 family (GGUF `qwen35moe`, Qwen3.6-35B-A3B) from its GGUF, for the runtime of
cards without FP8 tensor cores (src/models/qwen35/oldgpu).

The pack has the layers, norms, head and embedding in `gguf` / meta.tensors as a qwen35 pack has them (arch/qwen35.py,
whose plan and readers this rule uses), and the routed experts in `experts` with `experts.layout`, as the other
routed-expert packs do (model_sections.Experts): a blob [gate | up | down] an expert, layer by layer. What differs from the
dense model's layer is its FFN:

  blk.N.ffn_gate_inp.weight         the router, [hidden, experts]                     kept in F32 or BF16
  blk.N.ffn_gate_inp_shexp.weight   the shared expert's gate, [hidden]                kept in F32 or BF16
  blk.N.ffn_{gate,up,down}_shexp    the shared expert                                 as a projection
  blk.N.ffn_{gate,up,down}_exps     the routed experts, [.., .., experts]             bytes kept, in `experts`

Every projection keeps the type and the bytes the GGUF has (the dense rule's --preserve-dense-quants, always on here: the
runtime reads those types and nothing reads this pack that needs them re-encoded), so a quantized GGUF converts without a
value changing. Only an unquantized projection (F32, F16, BF16) would have to be rounded to Q8_0, which needs
--compat-bf16.

The next-token (MTP) layer is the last block of the GGUF (`blk.N.nextn.*`) or a file of its own (--mtp-source). Its
tensors become `mtp.*`, and its experts the layer behind the model's in `experts` (layout layer id = the model's layer
count): the runtime's expert tier holds them with the others.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import tempfile
import time
from pathlib import Path

from . import Arch, gguf_stem, register
from . import qwen35 as Q

P = "qwen35moe."
SHARED = ("ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight")
ROUTER = ("ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight")
EXPS = ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")
ROUTER_TYPES = ("F32", "BF16")
KEPT = Q.PRESERVE_DENSE_TYPES | {"BF16"}       # the token embedding's types the runtime decodes row by row
DENSE_FFN = ("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")
SAME_AS_MAIN = ("embedding_length", "expert_count", "expert_used_count", "expert_feed_forward_length",
                "expert_shared_feed_forward_length", "attention.head_count", "attention.head_count_kv",
                "attention.key_length", "rope.dimension_count", "rope.dimension_sections", "rope.freq_base",
                "attention.layer_norm_rms_epsilon")


def _error(msg):
    return Q._error(msg)


class Qwen35Moe(Arch):
    name = "qwen35moe"
    form_table = dict(Q.FORM)
    side_sections = False
    mmproj_only = True
    projector_type = "qwen3vl_merger"
    needs_hf_dir = False
    sampling_kv = dict(Q.ARCH.sampling_kv)

    def license(self, kv):
        declared = str(kv.get("general.license", "")).strip()
        if declared.lower() in ("apache-2.0", "apache 2.0", "apache2", "apache"):
            lic = {"name": "Apache License 2.0", "text": Q.APACHE_TEXT}
        else:
            lic = {"name": declared or "not declared by the GGUF"}
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = kv["general.quantized_by"]
        return lic

    def default_name(self, first_gguf, kv, sections_from=False):
        stem = gguf_stem(first_gguf)
        base = str(kv.get("general.name") or "")
        if base and stem.startswith(base):
            tail = stem[len(base):].strip("-_ ")
            return f"{base} {tail}" if tail else base
        return base or stem

    def mtp_layers(self, kv):
        n = int(kv.get(P + "block_count", 0) or 0)
        k = int(kv.get(P + "nextn_predict_layers", 0) or 0)
        return list(range(n - k, n)) if k else []

    def check(self, kv, own):
        geometry(kv)

    def meta_extra(self, kv, tensors, own):
        return {"arch": self.name, "geometry": geometry_dict(kv)}


ARCH = Qwen35Moe()


def geometry_dict(kv: dict) -> dict:
    return {k[len(P):]: v for k, v in kv.items() if k.startswith(P)}


def _count(kv, key):
    v = kv.get(P + key)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v or int(v) <= 0:
        raise _error(f"the qwen35moe GGUF lacks a positive {P}{key}")
    return int(v)


def geometry(kv: dict) -> dict:
    """The dense rule's geometry (its checks read the same keys under `qwen35.`), with the experts' counts and widths.
    FF is the shared expert's width, which is what the dense rule's FFN shapes then describe."""
    if kv.get("general.architecture") != "qwen35moe":
        raise _error(f"architecture is {kv.get('general.architecture')!r}, not qwen35moe")
    view = {(Q.P + k[len(P):] if k.startswith(P) else k): v for k, v in kv.items()}
    view["general.architecture"] = "qwen35"
    view[Q.P + "feed_forward_length"] = _count(kv, "expert_shared_feed_forward_length")
    try:
        geo = Q.validate_geometry(view)
    except Exception as e:      # the dense rule's sentence, about this architecture's keys
        if e.__class__.__name__ != "ConvertError":
            raise
        raise _error(str(e).replace("qwen35.", P).replace("the qwen35 GGUF", "the qwen35moe GGUF")) from None
    geo["N"] = _count(kv, "expert_count")
    geo["USED"] = _count(kv, "expert_used_count")
    geo["EFF"] = _count(kv, "expert_feed_forward_length")
    if geo["USED"] > geo["N"]:
        raise _error(f"{P}expert_used_count {geo['USED']} is more than {P}expert_count {geo['N']}")
    return geo


def _moe_shape(name, suffix, shape, geo):
    H, FF, EFF, N = geo["H"], geo["FF"], geo["EFF"], geo["N"]
    want = {"ffn_gate_inp.weight": [H, N], "ffn_gate_inp_shexp.weight": [H],
            "ffn_gate_shexp.weight": [H, FF], "ffn_up_shexp.weight": [H, FF], "ffn_down_shexp.weight": [FF, H],
            "ffn_gate_exps.weight": [H, EFF, N], "ffn_up_exps.weight": [H, EFF, N],
            "ffn_down_exps.weight": [EFF, H, N]}[suffix]
    if [int(d) for d in shape] != want:
        raise _error(f"{name}: shape {[int(d) for d in shape]} is not {want} (GGUF order: [in, out, ...])")


def _mtp_specs():
    """The next-token block's tensors: the dense rule's, with this model's FFN in place of the dense one."""
    specs = {s: t for s, (t, _) in Q._mtp_specs({"H": 0, "FF": 0, "AQ": 0, "KV": 0, "HD": 0}).items()
             if s not in DENSE_FFN}
    for s in SHARED + ROUTER:
        specs[s] = "mtp." + s
    return specs


class Plan:
    def expert_chunks(self):
        for ex in self.expert_parts:
            yield from ex.chunks()

    def experts_layout(self) -> bytes:
        head = ("# experts v5: layer gu_type d_type offset blob_bytes (n_expert %d, total %d)\n"
                % (self.geo["N"], self.expert_total))
        return (head + "".join("%d %d %d %d %d\n" % row for row in self.expert_rows)).encode("utf-8")

    def close(self):
        for m in self.models:
            m.close()


def _experts(model, blocks, first_id, at, geo, rows):
    """The experts of `blocks` of `model`, as the layout's layers first_id .. from byte `at` of the section."""
    import model_sections as S
    for b in blocks:
        for s in EXPS:
            name = f"blk.{b}.{s}"
            if name not in model.where:
                raise _error(f"{model.paths[0].name}: missing {name}")
            _moe_shape(name, s, model.where[name][1].shape, geo)
    ex = S.Experts(model, layers=list(blocks))
    if ex.n_expert != geo["N"]:
        raise _error(f"{model.paths[0].name}: the routers have {ex.n_expert} experts, the metadata says {geo['N']}")
    for i, (l, gt, dt, off, blob, names, ut) in enumerate(ex.layout):
        if gt != ut:
            raise _error(f"layer {l}: the experts' gate and up rows have two types ({model.where[names[0]][1].type_name}, "
                         f"{model.where[names[1]][1].type_name}); the runtime's expert tier holds one for both")
        rows.append((first_id + i, gt, dt, at + off, blob))
    return ex, at + ex.total


def make_plan(main_paths, mtp_path=None, compat=False, no_mtp=False):
    import model_sections as S
    main = S.SourceModel(main_paths)
    kv = Q._collect_kv(main)
    geo = geometry(kv)
    n_blocks, k = geo["block_count"], geo["nextn"]
    markers = Q._find_markers(main)
    if k > 1:
        raise _error(f"{P}nextn_predict_layers is {k}; this converter supports one MTP layer (mtp.*)")
    if markers and k == 0:
        raise _error(f"blk.{markers} carry next-n tensors but {P}nextn_predict_layers is 0")
    embedded = None
    main_n = n_blocks
    if k > 0 and markers:
        if markers != list(range(n_blocks - k, n_blocks)):
            raise _error(f"next-n tensors are in blk.{markers}, expected the last {k} block(s) of {n_blocks}")
        embedded, main_n = n_blocks - 1, n_blocks - k

    rec_key = P + "attention.recurrent_layers"
    if rec_key in kv:
        arr = kv[rec_key]
        if not isinstance(arr, (list, tuple)):
            raise _error(f"{rec_key} is not a list")
        if len(arr) == n_blocks and n_blocks != main_n:
            arr = list(arr[:main_n])
        elif len(arr) != main_n:
            raise _error(f"{rec_key} has {len(arr)} entries, the model has {main_n} main layers")
        if any(not isinstance(x, (bool, int)) or int(x) not in (0, 1) for x in arr):
            raise _error(f"{rec_key} holds a value that is not 0/1")
        recurrent = [bool(x) for x in arr]
    else:
        recurrent = [(l + 1) % geo["interval"] != 0 for l in range(main_n)]

    plans, records, problems, targets = [], [], [], set()

    def add(model, src, target, kind, used, suffix=None):
        if target in targets:
            raise _error(f"two tensors map to {target}")
        if src not in model.where:
            raise _error(f"{model.paths[0].name}: missing {src} (the qwen35moe {target})")
        t = model.where[src][1]
        if suffix is not None:      # this model's own tensors: the shapes above, the dense rule has none for them
            _moe_shape(src, suffix, t.shape, geo)
        if kind == "router":
            dst = t.type_name if t.type_name in ROUTER_TYPES else "BF16"
        elif kind == "embedding":
            dst = t.type_name if t.type_name in KEPT else "BF16"
        else:
            dst = kind
        ft = Q._plan_one(model, src, target, dst, geo if suffix is None else None, compat, problems, used, preserve=True)
        if ft is None:
            return
        targets.add(target)
        plans.append(ft)
        if ft.record is not None:
            records.append(ft.record)

    def add_ffn(model, pfx, target_pfx, used):
        for s in SHARED:
            add(model, pfx + s, target_pfx + s, "Q8_0", used, s)
        for s in ROUTER:
            add(model, pfx + s, target_pfx + s, "router", used, s)

    used_main = set()
    add(main, "token_embd.weight", "token_embd.weight", "embedding", used_main)
    add(main, "output_norm.weight", "output_norm.weight", "F32", used_main)
    add(main, "output.weight" if "output.weight" in main.where else "token_embd.weight", "output.weight", "Q8_0", used_main)
    for l in range(main_n):
        pfx = f"blk.{l}."
        gdn = recurrent[l]
        if gdn and pfx + "attn_qkv.weight" not in main.where:
            raise _error(f"layer {l} is recurrent (GDN) by the metadata but has no {pfx}attn_qkv.weight")
        if not gdn and pfx + "attn_q.weight" not in main.where:
            raise _error(f"layer {l} is attention by the metadata but has no {pfx}attn_q.weight")
        for s in ("attn_norm.weight", "post_attention_norm.weight"):
            add(main, pfx + s, pfx + s, "F32", used_main)
        if gdn:
            for s in Q.GDN_LINEARS:
                add(main, pfx + s, pfx + s, "Q8_0", used_main)
            for s in ("ssm_alpha.weight", "ssm_beta.weight"):
                add(main, pfx + s, pfx + s, "BF16", used_main)
            for s in ("ssm_a", "ssm_dt.bias", "ssm_conv1d.weight", "ssm_norm.weight"):
                add(main, pfx + s, pfx + s, "F32", used_main)
        else:
            for s in Q.ATTN_LINEARS:
                add(main, pfx + s, pfx + s, "Q8_0", used_main)
            for s in ("attn_q_norm.weight", "attn_k_norm.weight"):
                add(main, pfx + s, pfx + s, "F32", used_main)
        add_ffn(main, pfx, pfx, used_main)
        used_main.update(pfx + s for s in EXPS)

    block_names = {n for n in main.where if embedded is not None and n.startswith(f"blk.{embedded}.")}
    extra = sorted(n for n in main.where if n not in used_main and n not in block_names)
    if extra:
        raise _error(f"{main.paths[0].name}: unexpected tensors in the qwen35moe GGUF: {', '.join(extra[:8])}"
                     + (f" (and {len(extra) - 8} more)" if len(extra) > 8 else ""))

    def add_mtp(model, block, label, used):
        specs = _mtp_specs()
        pfx = f"blk.{block}."
        present = {n[len(pfx):] for n in model.where if n.startswith(pfx)}
        missing = sorted(s for s in list(specs) + list(EXPS) if s not in present)
        more = sorted(s for s in present if s not in specs and s not in EXPS)
        if missing:
            raise _error(f"{label}: the next-n block blk.{block} lacks {', '.join(pfx + s for s in missing)}")
        if more:
            raise _error(f"{label}: the next-n block blk.{block} has tensors that are not part of the MTP layer: "
                         f"{', '.join(pfx + s for s in more)}")
        mapping = {}
        for s, target in specs.items():
            if s in SHARED:
                add(model, pfx + s, target, "Q8_0", used, s)
            elif s in ROUTER:
                add(model, pfx + s, target, "router", used, s)
            else:
                add(model, pfx + s, target, Q._target_type(target), used)
            mapping[pfx + s] = target
        used.update(pfx + s for s in EXPS)
        return mapping

    rows = []
    parts = []
    ex, total = _experts(main, range(main_n), 0, 0, geo, rows)
    parts.append(ex)
    models = [main]
    mapping, kind, mtp_file, ignored = {}, None, None, []
    if mtp_path is not None:
        mtp_file = pathlib.Path(mtp_path)
        if not mtp_file.is_file():
            raise _error(f"missing input: {mtp_path}")
        mtp = S.SourceModel([mtp_file])
        models.append(mtp)
        mkv = Q._collect_kv(mtp)
        mgeo = geometry(mkv)
        for key in SAME_AS_MAIN:
            if kv.get(P + key) != mkv.get(P + key):
                raise _error(f"{mtp_file.name}: {P}{key} differs from the main GGUF")
        if len(mkv.get("tokenizer.ggml.tokens") or []) != geo["vocab"]:
            raise _error(f"{mtp_file.name}: vocabulary size differs from the main GGUF")
        m_markers = Q._find_markers(mtp)
        if len(m_markers) != 1 or m_markers[0] != mgeo["block_count"] - 1:
            raise _error(f"{mtp_file.name}: expected one next-n block as the last block, found blk.{m_markers}")
        used_mtp = set()
        mapping = add_mtp(mtp, m_markers[0], mtp_file.name, used_mtp)
        more = sorted(n for n in mtp.where if n not in used_mtp and n not in Q.MTP_IGNORED_GLOBALS)
        if more:
            raise _error(f"{mtp_file.name}: unexpected tensors in the MTP GGUF: {', '.join(more[:8])}")
        ex, total = _experts(mtp, [m_markers[0]], main_n, total, geo, rows)
        parts.append(ex)
        ignored = sorted(block_names)
        kind = "gguf --mtp-source"
    elif embedded is not None and not no_mtp:
        mapping = add_mtp(main, embedded, main.paths[0].name, used_main)
        ex, total = _experts(main, [embedded], main_n, total, geo, rows)
        parts.append(ex)
        kind = "gguf next-n block"

    if problems:
        more = f"\n... and {len(problems) - 8} more" if len(problems) > 8 else ""
        raise _error("qwen35moe: these tensors are stored unquantized or in a type the runtime does not read, and would be "
                     "rounded; --compat-bf16 allows it:\n" + "\n".join(problems[:8]) + more)

    order = {}
    for i, p in enumerate(list(main.paths) + ([mtp_file] if mtp_file else [])):
        order.setdefault(p, i)
    plans.sort(key=lambda x: (order.get(x.src_shard, 1 << 20), x.abs_off))

    pkv = dict(kv)
    pkv[P + "block_count"] = main_n
    pkv[P + "nextn_predict_layers"] = 1 if mapping else 0
    pkv[P + "attention.recurrent_layers"] = recurrent
    for key, v in ARCH.sampling_kv.items():
        pkv.setdefault(key, v)

    plan = Plan()
    plan.models = models
    plan.kv, plan.geo, plan.main_n = pkv, geo, main_n
    plan.tensors, plan.records = plans, records
    plan.compat = bool(compat)
    plan.mtp_mapping, plan.mtp_source_kind = mapping, kind
    plan.mtp_external, plan.mtp_path = mtp_file is not None, mtp_file
    plan.embedded_block, plan.ignored_main_mtp = embedded, ignored
    plan.main_paths = list(main.paths)
    plan.expert_parts, plan.expert_rows, plan.expert_total = parts, rows, total
    return plan


def _check_args(a):
    for opt, why in (("sections_from", "--sections-from"), ("dspark", "--dspark"), ("dfly", "--dfly"),
                     ("hf_dir", "--hf-dir"), ("dmtp", "--dmtp"), ("mtp_dense", "--mtp-dense"),
                     ("draft_vocab", "--draft-vocab"), ("drafter", "--drafter")):
        if getattr(a, opt, None):
            raise SystemExit(f"convert: qwen35moe GGUF conversion does not take {why}")
    if getattr(a, "mmproj", None) and not getattr(a, "no_vision", False):
        raise SystemExit("convert: the runtime this pack is for reads no images yet; leave --mmproj out or add --no-vision")
    mtp = getattr(a, "mtp_source", None)
    if mtp and not Path(mtp).is_file():
        raise SystemExit(f"convert: qwen35moe --mtp-source takes the MTP GGUF file (missing: {mtp})")


def _experts_meta(plan):
    geo = plan.geo
    return {"count": geo["N"], "used": geo["USED"], "ff": geo["EFF"], "layers": len(plan.expert_rows),
            "drafter_layer": plan.main_n if len(plan.expert_rows) > plan.main_n else None,
            "source": "the GGUF's blk.N.ffn_{gate,up,down}_exps.weight, bytes kept: a blob [gate | up | down] an expert"}


def build(a, paths, out, dry):
    import convert
    from convert_job import SMALL_SECTIONS_BYTES, DryWriter, Job, check_room, die, source_record
    from model_file import Stream, TENSOR_ALIGN
    import model_sections as S

    _check_args(a)
    out = Path(out)
    if out.exists() and not getattr(a, "force", False):
        die(f"{out} exists (use --force to overwrite)")
    compat = bool(getattr(a, "compat_bf16", False))
    try:
        print("reading the source GGUFs ...", flush=True)
        plan = make_plan(paths, getattr(a, "mtp_source", None), compat)
    except S.ConvertError as e:
        die(str(e))
    name = getattr(a, "name", None) or ARCH.default_name(paths[0], plan.kv)
    if not dry:
        check_room(out, plan.expert_total + sum(ft.size for ft in plan.tensors) + SMALL_SECTIONS_BYTES)
    partial, w = (None, DryWriter()) if dry else S.stage_pack(out)
    job = Job(w)
    err, ok = None, False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            print("planning sections:" if dry else "writing sections:", flush=True)
            for p in convert.export_tokenizer(plan.main_paths[0], Path(tmp)):
                job.file(f"tokenizer/{p.name}", p)
            job.chunks("experts", plan.expert_chunks(), plan.expert_total)
            job.bytes("experts.layout", plan.experts_layout())
            parts = []
            for ft in plan.tensors:
                if ft.method == "copy":
                    parts.append((ft.src_shard, ft.abs_off, ft.src_bytes))
                elif dry:
                    parts.append(Stream(ft.size, iter(())))
                else:
                    parts.append(Stream(ft.size, Q._converted_chunks(ft, compat)))
            t0 = time.time()
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t0)
            tensors = {ft.name: {"type": ft.dst_type, "type_id": Q.FINAL_ID[ft.dst_type], "shape": list(ft.shape),
                                 "bytes": ft.size, "offset": off} for ft, off in zip(plan.tensors, offs)}
            mtp = None
            if plan.mtp_mapping:
                mtp = {"layers": 1, "source": plan.mtp_source_kind, "external": bool(plan.mtp_external),
                       "mapping": dict(plan.mtp_mapping)}
                if plan.mtp_external:
                    mtp["file"] = plan.mtp_path.name
                if plan.ignored_main_mtp:
                    mtp["embedded_replaced"] = plan.embedded_block
            sources = [source_record(p) for p in plan.main_paths]
            if plan.mtp_external:
                sources.append(source_record(plan.mtp_path))
            meta = {
                "format": "basalt", "version": 2, "name": name, "arch": ARCH.name,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": sources,
                "gguf_kv": plan.kv,
                "tensors": tensors,
                "conversions": {"compat_bf16": compat, "preserve_dense_quants": True, "tensors": plan.records},
                "geometry": geometry_dict(plan.kv),
                "experts": _experts_meta(plan),
                "license": ARCH.license(plan.kv),
                "mtp": mtp,
                "vision": None,
            }
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        err = str(e)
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
        w.report(out)
        return
    S.publish_pack(partial, out, getattr(a, "force", False))
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


def verify(pack: str, first_gguf, workers: int = 16) -> bool:
    """Every section's SHA-256, then the tensors, the experts and their layout against a repeat of the conversion."""
    import numpy as np
    import model_sections as S
    from model_file import ModelFile, SECTION_ALIGN, TENSOR_ALIGN
    t0 = time.time()
    problems = []

    def bad(msg):
        problems.append(msg)
        print(f"  FAIL {msg}", flush=True)

    def done():
        print(f"verify: {'ok' if not problems else str(len(problems)) + ' problems'} in {time.time() - t0:.0f} s")
        return not problems

    m = ModelFile(pack)
    meta = json.loads(m.read("meta"))
    for sec in m.names():
        off, size = m.section(sec)
        good = m.verify(sec)
        print(f"  {sec:<24} {off:>16} {size:>16}  {'sha256 ok' if good else 'sha256 MISMATCH'}")
        if not good or off % SECTION_ALIGN:
            bad(f"section {sec}: " + ("checksum differs" if not good else "not 2 MiB aligned"))
        if sec not in ("gguf", "meta", "experts", "experts.layout") and not sec.startswith("tokenizer/"):
            bad(f"unexpected section {sec} in a qwen35moe pack")
    for sec in ("gguf", "experts", "experts.layout"):
        if sec not in m.sections:
            bad(f"no {sec} section")
    if problems:
        return done()
    paths, mtp_path = Q._verify_inputs(first_gguf)
    mtp_meta = meta.get("mtp")
    external = bool(mtp_meta and mtp_meta.get("external"))
    if external and mtp_path is None:
        bad(f"the pack's MTP came from {mtp_meta.get('file')} (--mtp-source); pass --gguf {paths[0]} --gguf FILE")
        return done()
    compat = bool((meta.get("conversions") or {}).get("compat_bf16", False))
    try:
        plan = make_plan(paths, mtp_path if external else None, compat, no_mtp=mtp_meta is None)
    except S.ConvertError as e:
        bad(f"source does not plan: {e}")
        return done()
    try:
        if meta.get("arch") != "qwen35moe" or meta.get("gguf_kv") != plan.kv:
            bad("meta.arch or meta.gguf_kv differs from what the source converts to")
        if m.read("experts.layout") != plan.experts_layout():
            bad("experts.layout differs from the source's")
        off, size = m.section("experts")
        if size != plan.expert_total:
            bad(f"the experts section is {size} bytes, the source's experts take {plan.expert_total}")
        else:
            h = hashlib.sha256()
            for c in plan.expert_chunks():
                h.update(c)
            if h.digest() != m.sections["experts"][2]:
                bad("the experts' bytes differ from the source's")
        tens = meta.get("tensors") or {}
        if set(tens) != {ft.name for ft in plan.tensors}:
            bad("meta.tensors does not list the tensors the source converts to")
            return done()
        gg_off, gg_size = m.section("gguf")
        pos = 0
        with open(pack, "rb") as f:
            for ft in plan.tensors:
                pos += (-pos) % TENSOR_ALIGN
                e = tens[ft.name]
                if e.get("type") != ft.dst_type or [int(x) for x in e.get("shape", [])] != [int(x) for x in ft.shape] or \
                        e.get("bytes") != ft.size or e.get("offset") != pos:
                    bad(f"{ft.name}: meta.tensors says {e.get('type')} {e.get('shape')} {e.get('bytes')} B at "
                        f"{e.get('offset')}, expected {ft.dst_type} {ft.shape} {ft.size} B at {pos}")
                    pos += ft.size
                    continue
                f.seek(gg_off + pos)
                have = f.read(ft.size)
                if ft.method == "copy":
                    with open(ft.src_shard, "rb") as s:
                        s.seek(ft.abs_off)
                        want = s.read(ft.src_bytes)
                else:
                    want = b"".join(Q._converted_chunks(ft, compat))
                if not Q._bytes_equal(have, np.frombuffer(want, dtype=np.uint8)):
                    bad(f"{ft.name}: its bytes differ from the conversion of the source")
                pos += ft.size
        if gg_size != pos:
            bad(f"the gguf section is {gg_size} bytes, the tensors need {pos}")
    finally:
        plan.close()
    return done()


register(ARCH)
