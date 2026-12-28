"""--mmproj FILE --into PACK.basalt: the vision tower joins a pack that was made without it, as the `vision/mmproj` section.

FILE is the model's projector GGUF (llama.cpp's mmproj). Tensors it holds as F16 are rewritten into the types the encoder
reads (pack_vision.rewrite_projector_types); a BF16 / F32 projector goes in byte for byte. meta.vision names the section as
a conversion with --mmproj does. No other section moves, and --roll-back restores the pack bit for bit. The sidecar's
vocabulary section (vision/text_vocab) is not added: the engine's own encoder (--vision dynamic) does not read it.

A pack of Inkling 2 takes the release's inkling2v projector, one of Mistral 5 its pixtral projector (llama.cpp's file, whose
tensors the old-card runtime reads by their names there); a projector of another type, or one whose rows are not the model's
width, is refused before anything is written.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

SECTION = "vision/mmproj"
# The projector type a pack's architecture reads; an architecture not named here takes what its engine accepts.
PROJECTORS = {"inkling2": "inkling2v", "mistral5": "pixtral"}


def check_projector(meta: dict, mmproj: Path, die) -> None:
    """The projector is the one the pack's model reads: its type by PROJECTORS and its rows the model's width. Header only."""
    from gguf_reader import GGUFFile
    arch = str(meta.get("arch") or "")
    kv = GGUFFile(str(mmproj)).metadata
    kind = str(kv.get("clip.projector_type") or kv.get("clip.vision.projector_type") or "")
    if kv.get("general.architecture") != "clip":
        die(f"{mmproj} is not a projector GGUF (architecture {kv.get('general.architecture')!r})")
    if arch in PROJECTORS and kind != PROJECTORS[arch]:
        die(f"{mmproj} is a {kind or 'nameless'} projector; a {arch} pack takes {PROJECTORS[arch]}")
    width, rows = (meta.get("gguf_kv") or {}).get(f"{arch}.embedding_length"), kv.get("clip.vision.projection_dim")
    if arch in PROJECTORS and width and rows and int(width) != int(rows):
        die(f"{mmproj} gives rows of {rows} values, the model's are {width} wide")


def add_vision(a, source_record, die) -> None:
    from model_file import ModelFile, append_section
    from pack_vision import projector_needs_fix, rewrite_projector_types
    pack, mmproj = Path(a.into), Path(a.mmproj)
    for f in (pack, mmproj):
        if not f.is_file():
            die(f"missing input: {f}")
    m = ModelFile(str(pack))
    meta = json.loads(m.read("meta"))
    if SECTION in m.names() or meta.get("vision"):
        die(f"{pack} has a vision tower already")
    check_projector(meta, mmproj, die)
    meta.setdefault("sources", []).append(source_record(mmproj))

    def append(src: Path) -> None:
        meta["vision"] = {"mmproj": SECTION, "mmproj_bytes": src.stat().st_size, "extra": []}
        try:
            append_section(str(pack), SECTION, str(src), json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), a.undo_dir)
        except (ValueError, FileExistsError) as e:
            die(str(e))

    if projector_needs_fix(str(mmproj)):
        with tempfile.TemporaryDirectory(dir=pack.parent, prefix=".vision-") as tmp:
            fixed = Path(tmp) / "mmproj.gguf"
            fixed.write_bytes(rewrite_projector_types(str(mmproj)))
            append(fixed)
    else:
        append(mmproj)
    m = ModelFile(str(pack))
    if not m.verify(SECTION) or not m.verify("meta"):
        die(f"{pack}: the new sections do not read back as written; --roll-back puts the file back")
    print(f"done: {pack} is {pack.stat().st_size} bytes, {len(m.names())} sections")
