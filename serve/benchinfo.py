"""The document /benchinfo serves: what a benchmark client records of this server, in Inferometer's format (version 1.1).

Facts the server knows, never a path. A field it does not know is left out."""
from __future__ import annotations

import collections
import functools
import json
import os
import re

from serve.api.logprobs import MAX_TOP
from serve.engine.console import norm_bus
from serve.engine.flags import flag_value
from serve.util.telemetry import gpu_reader
from tools.gguf_reader import GGML_TYPES
from tools.model_file import ModelFile

QUANT = re.compile(r"(?:UD-|GSQ-|RCO-)*(?:I?Q\d(?:_[A-Z0-9]+)*|(?:NV|MX)FP[48]|BF16|FP16)(?![A-Za-z0-9])")
API = {"health": "/health", "models": "/v1/models", "chat": "/v1/chat/completions", "completions": "/v1/completions",
       "tokenize": "/tokenize", "props": "/props", "metrics": "/metrics", "benchinfo": "/benchinfo"}

SHARD = re.compile(r"-\d{5}-of-\d{5}")
TABLE = "per_layer_token_embd.weight"          # the n-gram (engram) table
# the values in effect the engine states at its start, by flag name, and the flags whose given value counts. rounding: the
# flags in force that round more than the exact form, defaults too, as in a community row
STATED = {"kv": "kv", "spec": "spec", "mtp-max-t": "mtp_max", "suffix-draft": "lookup", "max-context": "context", "chunk": "chunk",
          "rounding": "rounding"}
GIVEN = ("vram-reserve-mib", "ram-reserve-mib", "pool-workers", "prompt-cache", "max-running", "gpu-mode", "mtp-window")


def quant_class(quant: str) -> str | None:
    """Inferometer's coarse bucket for a quant label."""
    if quant.endswith(("BF16", "FP16")):
        return quant[-4:].lower()
    bits = int(re.search(r"(?:Q|FP)(\d)", quant)[1])
    if bits == 8:
        return "q8" if "Q8" in quant else "fp8"
    return "≤2bit" if bits <= 2 else f"~{bits}bit"


def expert_quant(layout: str) -> str | None:
    """The type most layers' gate and up matrices have."""
    rows = [line.split() for line in layout.splitlines() if line.strip() and not line.startswith("#")]
    types = collections.Counter(int(r[1]) for r in rows)
    return GGML_TYPES.get(types.most_common(1)[0][0]) if types else None


def model_parts(mf: ModelFile, meta: dict) -> dict:
    """The bytes of each part in the pack: no padding, no second copy in another layout."""
    layers = (meta.get("mtp") or {}).get("layers")
    draft = ("mtp.", "dspark.", *(f"blk.{n}." for n in (layers if isinstance(layers, list) else ())))
    sizes = collections.Counter()
    for name, tensor in (meta.get("tensors") or {}).items():
        part = ("engram" if name == TABLE else "draft" if name.startswith(draft) else
                "vision" if name.startswith(("v.", "mm.")) else "trunk")
        sizes[part] += tensor["bytes"]
    for part, section in (("experts", "experts"), ("draft", "mtp/experts"), ("draft", "dflash2"), ("vision", "vision/mmproj")):
        if section in mf.sections:
            sizes[part] += mf.sections[section][1]
    parts = {part: {"bytes": n} for part, n in sizes.items() if n}
    for part, section in (("experts", "experts.layout"), ("draft", "mtp/experts.layout")):
        if part in parts and section in mf.sections and (quant := expert_quant(mf.read(section).decode())):
            parts[part]["quant"] = quant
    return parts


def about_model(mf: ModelFile, meta: dict) -> dict:
    """The model's fields from its pack, only the file's own where a record in it is not as expected: the model loads."""
    try:
        return pack_facts(mf, meta)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return {"file_name": os.path.basename(mf.path), "file_bytes": mf.total_bytes}


def pack_facts(mf: ModelFile, meta: dict) -> dict:
    """The quant is the label in the pack's or the file's name."""
    kv = meta.get("gguf_kv") or {}
    arch = kv.get("general.architecture") or meta.get("arch")
    out = {"name": kv.get("general.name"), "architecture": arch, "quantizer": kv.get("general.quantized_by"),
           "context_length": kv.get(f"{arch}.context_length"), "vocab_size": kv.get(f"{arch}.vocab_size"),
           "experts_total": kv.get(f"{arch}.expert_count"), "experts_active": kv.get(f"{arch}.expert_used_count"),
           "file_name": os.path.basename(mf.path), "file_bytes": mf.total_bytes}
    if base := kv.get("general.base_model.0.name"):
        out["base_model"] = re.sub(r"\s+", "-", str(base).strip()).lower()
    names = (str(kv.get("general.name") or ""), str(meta.get("name") or ""), out["file_name"])
    if found := next((m for m in map(QUANT.search, names) if m), None):
        out.update(quant=found[0], quant_class=quant_class(found[0]))
    if parts := model_parts(mf, meta):
        out["parts"] = parts
        out["weight_bytes"] = sum(parts[p]["bytes"] for p in ("experts", "trunk") if p in parts) or None
    if files := [(os.path.basename(f["path"]), f["size"]) for f in meta.get("sources") or []]:
        # the first file and its other shards; a projector's or a drafter's file has a name of its own
        size = sum(n for name, n in files if SHARD.sub("", name) == SHARD.sub("", files[0][0]))
        out["source"] = {"file_name": files[0][0]}
        if (size := size - parts.get("engram", {}).get("bytes", 0)) > 0:
            out["source"]["weight_bytes"] = size
    return {k: v for k, v in out.items() if v is not None}


@functools.lru_cache(maxsize=8)
def draft_file(path: str) -> tuple[int, dict, str]:
    """A separate drafter pack's size on disk, its draft part, and what it is: a block drafter or a model's draft layer."""
    try:
        mf = ModelFile(path)
        method = "dflash2" if "dflash2" in mf.sections else "mtp"
        return mf.total_bytes, model_parts(mf, json.loads(mf.read("meta"))).get("draft") or {}, method
    except (OSError, ValueError, KeyError):
        return 0, {}, "mtp"


def drafter_method(args: list[str], info: dict) -> str | None:
    """What a running engine's `--mtp` file drafts with; None without one, and where its windows have no room for a draft."""
    path = flag_value(args, "--mtp")
    return draft_file(path)[2] if path and info.get("spec", 0) > 1 else None


def placed(parts: dict, info: dict) -> dict:
    """`parts` with where the engine said it keeps them. Tables of embeddings are read from the file, row by row."""
    parts = {name: dict(part) for name, part in parts.items()}
    if "experts_vram_bytes" not in info:
        return parts
    if "experts" in parts:
        parts["experts"].update({f"{to}_bytes": info[f"experts_{of}_bytes"]
                                 for to, of in (("vram", "vram"), ("ram", "ram"), ("disk", "file"))})
    if "trunk" in parts:
        host = info["trunk_host_bytes"]
        parts["trunk"].update(vram_bytes=parts["trunk"]["bytes"] - host, ram_bytes=0, disk_bytes=host)
    if "engram" in parts:
        parts["engram"].update(vram_bytes=0, ram_bytes=0, disk_bytes=parts["engram"]["bytes"])
    return parts


@functools.lru_cache(maxsize=1)
def cards() -> tuple[tuple[str, dict], ...]:
    """The PCI address and the facts of every NVIDIA card of the machine."""
    out = []
    while (card := gpu_reader(len(out))).ok():
        facts = {"vendor": "nvidia", "name": card.name(), "vram_mb": (card.read().get("mem_total") or 0) >> 20}
        out.append((norm_bus(card.bus_id()), {k: v for k, v in facts.items() if v}))
    return tuple(out)


def devices(infos: list[dict]) -> list[dict]:
    """Every card, and whether one of the running engines uses it."""
    used = {norm_bus(bus) for info in infos for bus in str(info.get("gpus") or "").split(",")} - {""}
    return [{**facts, **({"used": bus in used} if used else {})} for bus, facts in cards()]


def drafting(info: dict, parts: dict, method: str | None) -> dict:
    """What the engine drafts with; nothing while no engine has said so."""
    if "spec" not in info:
        return {}
    if info["spec"] > 1 and (method or "draft" in parts):
        return {"spec_decoding": True, **({"spec_method": method} if method else {})}
    return {"spec_decoding": True, "spec_method": "lookup"} if info.get("lookup") else {"spec_decoding": False}


def settings(args: list[str], info: dict) -> dict:
    out = {flag: info[fact] for flag, fact in STATED.items() if fact in info}
    for flag in GIVEN:
        if (value := flag_value(args, f"--{flag}")) is not None:
            out[flag] = int(value) if value.lstrip("-").isdecimal() else value
    return out


def running(engine) -> dict:
    """The facts an engine stated at its start, while they hold: not asleep, not unloaded, not ended."""
    if getattr(engine, "asleep", False) or (hasattr(engine, "alive") and not engine.alive()):
        return {}
    return dict(getattr(engine, "info", None) or {})


def document(svc, replicas, build: dict, max_request_bytes: int) -> dict:
    args = (getattr(svc.engine, "spawn", None) or (None, []))[1]
    info = running(svc.engine)
    slots = sum(r.slot_stats()["total"] for r in replicas)
    context = svc.engine.max_context or getattr(svc.engine, "known_ctx", 0)
    model = {"served_ids": [svc.model], "format": "other", **svc.about}
    parts = placed(model.get("parts") or {}, info)
    if drafter := flag_value(args, "--mtp"):
        size, part, _ = draft_file(drafter)
        if "file_bytes" in model:
            model["file_bytes"] += size
        if part:
            parts["draft"] = part
    if parts:
        model["parts"] = parts
    engine = {"name": "tegel", "backend": "cuda", "source_url": "https://github.com/inferometer/tegel",
              **{k: build[k] for k in ("version", "commit") if build.get(k)}, **drafting(info, parts, drafter_method(args, info))}
    runtime = {"slots": slots, "settings": settings(args, info)}
    limits = {"max_concurrency": slots, "max_request_bytes": max_request_bytes}
    if context:
        runtime["context_size"] = limits["max_context"] = context
    if found := devices([running(r.engine) for r in replicas]):
        runtime["devices"] = found
    if "kv" in info:
        runtime["kv_cache_type"] = info["kv"]
    return {"schema": "inferometer.benchinfo", "version": "1.1.0", "engine": engine, "model": model, "runtime": runtime,
            "capabilities": {"openai": True, "chat": True, "completions": True, "streaming": True, "tokenize": True,
                             "logprobs": {"prompt": False, "completion": True, "top_k": MAX_TOP, "semantics": "raw"},
                             "native_timings": True, "json_schema": bool(svc.grammar_engine), "tools": True,
                             "max_concurrency": slots},
            # no request can turn the prompt cache off, so a client that wants a cold read starts its prompt with a nonce
            "cache": {"prompt_cache": flag_value(args, "--prompt-cache") != "0", "prefix_cache": "server",
                      "cache_control": "none", "cache_buster": "nonce"},
            "api": API, "limits": limits}
