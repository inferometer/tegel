"""A pack that is in the models folder already, as an entry like those of the model table: what it is and what memory it takes stand in the
pack itself, the settings come from its family in the table."""
from __future__ import annotations

import contextlib
import glob
import json
import re
import struct
from pathlib import Path

from serve import setup_link as linked
from tools import pack_plan
from tools.gguf_reader import GGML_TYPES
from tools.model_file import ModelFile, undo_append

UNCHECKED = ".unchecked"                    # behind the name of a pack that setup made and has not yet compared with its source files


def entry(path: Path, known: list[dict]) -> dict | None:
    """`known`: the table. `made-from` is what the pack says about its source files. None: no pack that Tegel can read, no
    whole model, or of a family that is not in the table."""
    try:
        pack = ModelFile(str(path))
        meta = json.loads(pack.read("meta"))
        facts = _facts(meta, known)
        if facts is None:
            return None
        def read(name):
            return pack.read(name) if name in pack.sections else b""
        experts = pack.section("experts")[1] if "experts" in pack.sections else 0
        tensors = pack_plan.loaded({name: t["bytes"] for name, t in meta["tensors"].items()}, read("dense.index"))
        plan = pack_plan.plan(pack.total_bytes, read("experts.layout"), experts, tensors, GGML_TYPES)
        name = "".join(c for c in str(meta["name"]) if c.isprintable())[:80]
    except (OSError, ValueError, KeyError, TypeError, AttributeError, struct.error):
        return None
    if not plan["memory"]["table"]:                         # a drafter in a pack of its own
        return None
    file = path.name.removesuffix(UNCHECKED)
    owner, _, stem = file.removesuffix(".basalt").rpartition("--")      # a file of a link is OWNER--FILE.basalt (setup_link)
    quant = linked.quant_of(stem)
    name = re.sub(rf"[ _-]{re.escape(quant)}$", "", name) or stem
    model = {"id": f"pack/{file}", "model": f"pack/{file}", "name": name, "quant": quant, "pack": file, "pack-bytes": plan["bytes"],
             "expert-types": plan["expert-types"], "memory": plan["memory"], "made-from": meta.get("sources"),
             "source": {"repo": owner, "files": []}}
    return linked.with_family(model, linked.family(facts, known), facts)


def whole(path: Path) -> bool:
    """Whether every section of the pack has the checksum it was written with."""
    pack = ModelFile(str(path))
    return all(pack.verify(name) for name in pack.sections)


def reads_pictures(path: Path) -> bool:
    """Whether the pack has the part for pictures."""
    try:
        return "vision/mmproj" in ModelFile(str(path)).sections
    except (OSError, ValueError, struct.error):
        return False


def linked_to(path: Path) -> tuple[str, str] | None:
    """The pack's name and the file behind it where it is a symbolic link: what is added to the pack changes that file."""
    return (path.name, str(path.resolve())) if path.is_symlink() else None


def take_back(path: Path, undo: Path) -> None:
    """Undoes an addition to the pack that did not end, from what convert.py kept in `undo`, and deletes that folder. If it is not whole, the
    pack was not touched yet."""
    with contextlib.suppress(FileNotFoundError, ValueError, struct.error):
        undo_append(str(path), str(undo))
    forget(undo)


def forget(undo: Path) -> None:
    for name in ("header.bin", "meta.bin"):
        (undo / name).unlink(missing_ok=True)
    undo.rmdir()


def _facts(meta: dict, known: list[dict]) -> dict | None:
    """The facts of the GGUF header that name the family. Some packs hold the program's name of the architecture, not the GGUF's."""
    kv = meta["gguf_kv"]
    own = kv["general.architecture"]
    arch = next((m["gguf"][0] for m in known if own in (m["gguf"][0], m["arch"])), None)
    layers = (meta.get("geometry") or {}).get("gguf_block_count") or kv.get(f"{own}.block_count")
    return arch and {"general.architecture": arch, f"{arch}.block_count": layers,
                     **{f"{arch}.{k}": kv.get(f"{own}.{k}") for k in ("embedding_length", "context_length")}}


def source_files(model: dict, folder: Path) -> list[dict]:
    """The GGUF files below `folder` that a pack of a link was made from, as the table names files; empty if not all of them are there."""
    try:
        wanted = [(str(s["path"]), int(s["size"])) for s in model["made-from"]]
    except (KeyError, TypeError, ValueError):
        return []
    there = {}
    for path in folder.glob(f"{glob.escape(model['source']['repo'])}--*/**/*.gguf"):
        with contextlib.suppress(OSError):                  # deleted in between
            there[path.name, path.stat().st_size] = path.relative_to(folder).as_posix()
    return [{"path": name, "to": there[name, size], "bytes": size} for name, size in wanted] if all(w in there for w in wanted) else []
