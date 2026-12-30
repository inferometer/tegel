"""A gemma4 pack from a llama.cpp GGUF of Gemma 4 (`general.architecture = gemma4`), for tools/convert/convert.py and
Tegel's old-card runtime (src/models/gemma4/oldgpu). Every weight stays in the type the GGUF stores: nothing is rounded
a second time.

  experts             the 26B A4B's routed experts per layer, [gate | up | down] as stored (llama.cpp's fused gate_up is
                      gate rows, then up rows), each layer in its own gate_up and down types
  experts.layout      one `layer gu_type d_type offset blob_bytes` line per layer
  gguf                all other tensors under their GGUF names and types, but:
                        blk.N.ffn_gate_inp.weight  the router with its input scale folded: W[e][h] * scale[h] / sqrt(h),
                                                   in float64, rounded once to F32 (as tools/convert/checkpoint_gemma4.py)
                        blk.N.ffn_gate_inp.scale   folded above, not stored
                        blk.N.ffn_down_exps.scale  kept: an F32 a expert that the runtime multiplies its weight by
                        rope_freqs.weight          read for the share of a full layer's pairs that rotate, not stored
  tokenizer/*, meta   from the GGUF's tokens, types and merges, re-spelled as checkpoint_gemma4.py spells them

A dense Gemma 4 (31B, 12B) has no experts sections. The assistant drafter's GGUF and the mmproj are not taken: the
old-card runtime has no drafter and reads no images yet. Basalt's own runtime does not load these packs (it takes the
FP8 / NVFP4 products of checkpoint_gemma4.py).

Source of the layout: llama.cpp's GGUF of the model (MIT), read from public headers; llama.cpp's graph was not opened,
so the two folds above follow the checkpoint (per_expert_scale on the expert's output, the router's scale and
1/sqrt(h) on its input) and are owed a greedy-token comparison against llama.cpp.

Needs numpy.
"""
from __future__ import annotations

import json
import math
import multiprocessing
import pathlib
import re
import sys
import tempfile
import time

import numpy as np

import checkpoint as C
import checkpoint_gemma4 as CG
import hy4flash_bf16 as H
import inkling2_gguf as IG
import model_sections as S

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gguf_reader import GGUFFile, TensorInfo  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402

ARCH = "gemma4"
EXPERTS_PER_JOB = 16
EXPERT_RE = re.compile(r"^blk\.(\d+)\.(ffn_gate_up_exps|ffn_down_exps)\.weight$")
ROUTER_RE = re.compile(r"^blk\.(\d+)\.ffn_gate_inp\.(weight|scale)$")
FLOAT_TYPES = ("F32", "BF16", "F16")
# What the old-card expert kernels read in place (src/oldgpu/row_types.hpp); another type is refused at load with its
# reason, so the converter only refuses what no reader could take: floats, which a GGUF of this size does not hold.
IMAGE_TOKEN = "<|image|>"


def tokenizer_kv(src_kv: dict) -> dict:
    """The GGUF's SentencePiece-style tokens as the engine's byte-level BPE (checkpoint_gemma4.tokenizer_kv): a normal
    token's U+2581 is a space and its bytes are spelled as byte-level BPE spells them, a byte-fallback token keeps its
    `<0xNN>` text, every other token (control, user-defined, unused) keeps its text. A merge joins two normal tokens."""
    tokens_in = src_kv.get("tokenizer.ggml.tokens")
    types = src_kv.get("tokenizer.ggml.token_type")
    merges_in = src_kv.get("tokenizer.ggml.merges")
    if not tokens_in or not types or merges_in is None or len(tokens_in) != len(types):
        raise S.ConvertError("the GGUF lacks tokenizer.ggml.tokens, token_type or merges")
    spell = CG._byte_spelling()
    tokens, raw_of, seen = [], {}, {}
    for i, (t, ty) in enumerate(zip(tokens_in, types)):
        if int(ty) == CG.BYTE:
            if not re.fullmatch(r"<0x[0-9A-F]{2}>", t):
                raise S.ConvertError(f"token {i} has the byte type and the text {t!r}")
            raw_of[t] = spell[int(t[3:5], 16)]
            tokens.append(t)
        elif int(ty) == C.NORMAL:
            s = "".join(spell[b] for b in t.replace("\u2581", " ").encode("utf-8"))
            if s in seen:
                raise S.ConvertError(f"tokens {seen[s]} and {i} have the same bytes")
            seen[s] = i
            raw_of[t] = s
            tokens.append(s)
        else:
            tokens.append(t)
    merges = []
    for m in merges_in:
        parts = m.split(" ")
        if len(parts) != 2 or parts[0] not in raw_of or parts[1] not in raw_of or parts[0] + parts[1] not in raw_of:
            raise S.ConvertError(f"merge {m!r} is not two tokens of the vocabulary that make a third")
        merges.append(raw_of[parts[0]] + " " + raw_of[parts[1]])
    kv = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": ARCH, "tokenizer.ggml.tokens": tokens,
          "tokenizer.ggml.token_type": [int(t) for t in types], "tokenizer.ggml.merges": merges}
    for k in ("eos", "padding", "bos"):
        if f"tokenizer.ggml.{k}_token_id" in src_kv:
            kv[f"tokenizer.ggml.{k}_token_id"] = int(src_kv[f"tokenizer.ggml.{k}_token_id"])
    kv["tokenizer.ggml.add_bos_token"] = False   # the chat template writes <bos>
    if src_kv.get("tokenizer.chat_template"):
        kv["tokenizer.chat_template"] = src_kv["tokenizer.chat_template"]
    return kv


def rotating_share(freqs: np.ndarray) -> float:
    """The share of a full layer's pairs that rotate, from llama.cpp's rope_freqs: a pair's frequency is divided by its
    factor, so the pairs that turn have 1 and the others, behind them, 1e30 (an angle that no position makes visible in
    FP32). Anything else is refused: the runtime's tables are computed, not read."""
    turning = int(np.count_nonzero(freqs == 1.0))
    if turning == 0 or np.any(freqs[:turning] != 1.0) or np.any(freqs[turning:] < 1e30):
        raise S.ConvertError("rope_freqs.weight is not 1 for the pairs that rotate, then 1e30 for those that do not")
    return turning / len(freqs)


def model_kv(src_kv: dict, name: str, k_eq_v: bool, rotating: float, file_type: int) -> dict:
    P = A = ARCH + "."

    def req(key):
        if P + key not in src_kv:
            raise S.ConvertError(f"the GGUF lacks {P + key}")
        return src_kv[P + key]

    n_layers, h = int(req("block_count")), int(req("embedding_length"))
    swa = [bool(x) for x in req("attention.sliding_window_pattern")]
    kv_heads = req("attention.head_count_kv")
    kv_heads = [int(x) for x in kv_heads] if isinstance(kv_heads, (list, tuple)) else [int(kv_heads)] * n_layers
    if len(swa) != n_layers or len(kv_heads) != n_layers or all(swa) or not any(swa):
        raise S.ConvertError("the GGUF's sliding_window_pattern or head_count_kv is not one entry a layer of both kinds")
    of_kind = {w: {kv_heads[l] for l in range(n_layers) if swa[l] == w} for w in (True, False)}
    if len(of_kind[True]) != 1 or len(of_kind[False]) != 1:
        raise S.ConvertError("key head counts that differ among the layers of one kind")
    kv = {"general.architecture": ARCH, "general.type": "model", "general.name": name,
          "general.file_type": int(file_type), "general.quantization_version": 2}
    for k in ("general.sampling.top_k", "general.sampling.top_p", "general.sampling.temp", "general.license",
              "general.license.link"):
        if k in src_kv:
            kv[k] = src_kv[k]
    tokens = src_kv.get("tokenizer.ggml.tokens") or []
    kv.update({
        A + "block_count": n_layers,
        A + "context_length": int(req("context_length")),
        A + "embedding_length": h,
        # the checkpoint multiplies in BF16 (transformers' normalizer has the embedding's type); llama.cpp in FP32
        A + "embedding_scale": CG._bf16_value(math.sqrt(h)),
        A + "vocab_size": len(tokens),
        A + "feed_forward_length": int(req("feed_forward_length")),
        A + "attention.head_count": int(req("attention.head_count")),
        A + "attention.head_count_kv": of_kind[True].pop(),
        A + "attention.head_count_kv_full": of_kind[False].pop(),
        # llama.cpp's key_length is the full layers', key_length_swa the window layers'; Basalt's keys are the other way
        A + "attention.key_length": int(req("attention.key_length_swa")),
        A + "attention.key_length_full": int(req("attention.key_length")),
        A + "attention.k_eq_v": bool(k_eq_v),
        A + "attention.layer_norm_rms_epsilon": C.f32(req("attention.layer_norm_rms_epsilon")),
        A + "attention.sliding_window": int(req("attention.sliding_window")),
        A + "attention.sliding_window_pattern": swa,
        A + "rope.freq_base": C.f32(req("rope.freq_base")),
        A + "rope.freq_base_swa": C.f32(req("rope.freq_base_swa")),
        A + "rope.partial_rotary_factor": C.f32(rotating),
        A + "final_logit_softcapping": C.f32(req("final_logit_softcapping")),
        A + "image_token_id": tokens.index(IMAGE_TOKEN) if IMAGE_TOKEN in tokens else 0,
    })
    if int(src_kv.get(P + "expert_count", 0)) > 0:
        kv.update({A + "expert_count": int(req("expert_count")), A + "expert_used_count": int(req("expert_used_count")),
                   A + "expert_feed_forward_length": int(req("expert_feed_forward_length"))})
    kv.update(tokenizer_kv(src_kv))
    return kv


def build(a, Job, source_paths, export_tokenizer, fingerprint, die) -> None:
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    for flag in ("mmproj", "sections_from", "drafter", "mtp_source"):
        if getattr(a, flag, None):
            die(f"a gemma4 GGUF takes no --{flag.replace('_', '-')}: the old-card runtime has no drafter and reads no images yet")
    try:
        paths = source_paths(a.gguf)
    except S.ConvertError as e:
        die(str(e))
    shards = [GGUFFile(p) for p in paths]
    try:
        for sh in shards:
            for t in sh.tensors:
                S.refuse_q1_0(pathlib.Path(sh.path), t.name, t.type_name)     # its experts are copied as stored
    except S.ConvertError as e:
        die(str(e))
    src_kv = shards[0].metadata
    if src_kv.get("general.architecture") != ARCH:
        die(f"{paths[0].name}: expected architecture gemma4, got {src_kv.get('general.architecture')!r}")
    # What llama.cpp's graph of this architecture does and this runtime does not (as checkpoint_gemma4.py refuses
    # hidden_size_per_layer_input and num_kv_shared_layers): a file with either would load and answer wrongly.
    for key, what in (("embedding_length_per_layer_input", "token inputs of its own for every layer"),
                      ("attention.shared_kv_layers", "layers that read an earlier layer's keys and values")):
        if int(src_kv.get(f"{ARCH}.{key}", 0)) != 0:
            die(f"{paths[0].name}: {ARCH}.{key} = {int(src_kv[f'{ARCH}.{key}'])}: the model has {what}, which the "
                f"old-card runtime does not compute")
    name = a.name or src_kv.get("general.name") or paths[0].stem
    n_layers, h = int(src_kv[ARCH + ".block_count"]), int(src_kv[ARCH + ".embedding_length"])
    n_expert = int(src_kv.get(ARCH + ".expert_count", 0))
    inter = int(src_kv.get(ARCH + ".expert_feed_forward_length", 0))

    gate_up: dict[int, tuple[str, TensorInfo, int]] = {}
    down: dict[int, tuple[str, TensorInfo, int]] = {}
    router: dict[int, dict[str, tuple[str, TensorInfo, int]]] = {}
    plain: list[tuple[str, TensorInfo, int]] = []
    freqs = None
    names = set()
    for sh in shards:
        for ti in sh.tensors:
            at = (str(sh.path), ti, sh.data_start + ti.offset)
            names.add(ti.name)
            if m := EXPERT_RE.match(ti.name):
                (gate_up if m.group(2) == "ffn_gate_up_exps" else down)[int(m.group(1))] = at
            elif m := ROUTER_RE.match(ti.name):
                router.setdefault(int(m.group(1)), {})[m.group(2)] = at
            elif ti.name == "rope_freqs.weight":
                freqs = at
            else:
                plain.append(at)
    if fused := sorted(n for n in names if n.endswith(".attn_qkv.weight")):
        die(f"{fused[0]}: query, key and value rows in one matrix; the old-card runtime reads attn_q, attn_k and attn_v")
    swa = [bool(x) for x in src_kv[ARCH + ".attention.sliding_window_pattern"]]
    with_v = {l: f"blk.{l}.attn_v.weight" in names for l in range(n_layers)}
    if any(not with_v[l] for l in range(n_layers) if swa[l]):
        die("a window layer without attn_v")
    full_v = {with_v[l] for l in range(n_layers) if not swa[l]}
    if len(full_v) != 1:
        die("full layers with and without attn_v")
    try:
        rotating = 1.0
        if freqs is not None:
            rotating = rotating_share(IG._read_f32(freqs[0], freqs[2], freqs[1].expected_bytes(), freqs[1].type_name))
    except S.ConvertError as e:
        die(str(e))

    layers = []   # (gu_type_id, d_type_id, gu_eb, dn_eb)
    if n_expert:
        if sorted(gate_up) != list(range(n_layers)) or sorted(down) != list(range(n_layers)) or sorted(router) != list(range(n_layers)):
            die(f"expected {n_layers} layers of experts with a router, found {len(gate_up)} gate_up, {len(down)} down, {len(router)} routers")
        for l in range(n_layers):
            gt, dt = gate_up[l][1], down[l][1]
            if gt.type_name in FLOAT_TYPES or dt.type_name in FLOAT_TYPES:
                die(f"layer {l}: experts in {gt.type_name} / {dt.type_name}; this converter copies quantized experts as stored "
                    f"(a BF16 checkpoint goes through --checkpoint)")
            if list(gt.shape) != [h, 2 * inter, n_expert] or list(dt.shape) != [inter, h, n_expert]:
                die(f"layer {l}: expert shapes {list(gt.shape)} / {list(dt.shape)}, expected {[h, 2 * inter, n_expert]} / {[inter, h, n_expert]}")
            try:
                gu_eb, dn_eb = 2 * inter * IG._row_bytes(gt.type_name, h), h * IG._row_bytes(dt.type_name, inter)
            except S.ConvertError as e:
                die(f"layer {l} experts: {e}")
            if gt.expected_bytes() != n_expert * gu_eb or dt.expected_bytes() != n_expert * dn_eb:
                die(f"layer {l} experts: {gt.expected_bytes()} + {dt.expected_bytes()} bytes, expected {n_expert} x ({gu_eb} + {dn_eb})")
            w, s = router[l].get("weight"), router[l].get("scale")
            if w is None or s is None or list(w[1].shape) != [h, n_expert] or list(s[1].shape) != [h]:
                die(f"layer {l}: the router needs ffn_gate_inp.weight [{h}, {n_expert}] and ffn_gate_inp.scale [{h}]")
            layers.append((gt.type_id, dt.type_id, gu_eb, dn_eb))
    elif gate_up or down or router:
        die("expert tensors in a GGUF without gemma4.expert_count")
    try:
        kv = model_kv(src_kv, name, not full_v.pop(), rotating, int(src_kv.get("general.file_type", 0)))
    except S.ConvertError as e:
        die(str(e))

    t0 = time.monotonic()
    workers = max(1, a.workers)
    with tempfile.TemporaryDirectory(prefix="tegel_gemma4_gguf_") as tmp:
        tmp_dir = pathlib.Path(tmp)
        import tokenizer
        tokenizer.extract_metadata(kv, tmp_dir)
        tok_files = sorted(p for p in (tmp_dir / "tokenizer").iterdir() if p.is_file())

        from convert_job import SMALL_SECTIONS_BYTES, check_room, print_plan
        experts = sum(n_expert * (gu + dn) for _, _, gu, dn in layers)
        tensors = {ti.name: ti.expected_bytes() for _, ti, _ in plain}
        tensors.update({f"blk.{l}.ffn_gate_inp.weight": 4 * h * n_expert for l in router})
        size = experts + sum(tensors.values())
        layout, offset = [], 0
        for l, (gu_t, d_t, gu, dn) in enumerate(layers):
            layout.append((l, gu_t, d_t, offset, gu + dn))
            offset += n_expert * (gu + dn)
        layout_txt = (f"# experts v6: layer gu_type d_type offset blob_bytes (n_expert {n_expert}, total {offset})\n"
                      + "".join(f"{l} {g} {d} {o} {b}\n" for l, g, d, o, b in layout)).encode("utf-8")
        if getattr(a, "dry_run", False):
            size += sum(p.stat().st_size for p in tok_files)
            print(f"dry run: {size} bytes without the small sections -> {out}")
            print_plan(size, layout_txt, experts, tensors)
            return
        check_room(out, size + SMALL_SECTIONS_BYTES)
        partial, mw = S.stage_pack(out)
        try:
            job = Job(mw)
            for p in tok_files:
                job.file(f"tokenizer/{p.name}", p)

            def expert_chunks():
                with multiprocessing.Pool(workers) as pool:
                    for l, (_, _, gu, dn) in enumerate(layers):
                        tasks = [(gate_up[l][0], gate_up[l][2], gu, down[l][0], down[l][2], dn, e0, min(e0 + EXPERTS_PER_JOB, n_expert))
                                 for e0 in range(0, n_expert, EXPERTS_PER_JOB)]
                        yield from pool.imap(IG._expert_stored_job, tasks)

            if layers:
                job.chunks("experts", expert_chunks(), offset)
                job.bytes("experts.layout", layout_txt)

            gw = GGUFWriter()
            for k, v in kv.items():
                gw.add(k, v, "array:string") if isinstance(v, list) and not v else gw.add(k, v)
            for path, ti, off in plain:
                shape, nbytes = list(ti.shape), ti.expected_bytes()
                if len(shape) == 1 and ti.type_name in ("BF16", "F16"):   # a norm or a scale: the runtime reads F32
                    gw.add_raw(ti.name, shape, "F32", IG._read_f32(path, off, nbytes, ti.type_name).astype("<f4").tobytes())
                else:
                    gw.add_raw(ti.name, shape, ti.type_name, bytes(H.pread(path, off, nbytes)))
            for l in sorted(router):
                (wp, wt, wo), (sp, st, so) = router[l]["weight"], router[l]["scale"]
                w = IG._read_f32(wp, wo, wt.expected_bytes(), wt.type_name).astype(np.float64).reshape(n_expert, h)
                s = IG._read_f32(sp, so, st.expected_bytes(), st.type_name).astype(np.float64)
                folded = (w * s[None, :] / math.sqrt(h)).astype("<f4")
                if not np.isfinite(folded).all():
                    die(f"layer {l}: the router has a non-finite value")
                gw.add_raw(f"blk.{l}.ffn_gate_inp.weight", [h, n_expert], "F32", folded.tobytes())
            gguf_tmp = tmp_dir / "model.gguf"
            gw.write(gguf_tmp)
            g_out = GGUFFile(gguf_tmp)
            entries = {ti.name: {"type": ti.type_name, "type_id": ti.type_id, "shape": list(ti.shape),
                                 "bytes": ti.expected_bytes(), "offset": g_out.data_start + ti.offset}
                       for ti in g_out.tensors}
            job.file("gguf", gguf_tmp)
            meta = {
                "format": "basalt", "version": 2, "name": name, "arch": ARCH,
                "converter": {"tool": "tools/convert/convert.py", "from": "gguf",
                              "note": "weights as the GGUF stores them; for Tegel's old-card runtime"},
                "sources": [fingerprint(p) for p in paths],
                "gguf_kv": kv, "tensors": entries,
                "license": {"name": str(kv.get("general.license", "apache-2.0"))},
            }
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            mw.close()
        except BaseException:
            try:
                mw.f.close()
            finally:
                partial.unlink(missing_ok=True)
            raise
        S.publish_pack(partial, out, a.force)
    print(f"done: {out} ({out.stat().st_size / (1 << 30):.2f} GiB) in {time.monotonic() - t0:.1f} s")
