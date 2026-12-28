"""vision_attach.check_projector: a pack takes the projector its model reads."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gguf_writer import GGUFWriter  # noqa: E402
from vision_attach import check_projector  # noqa: E402


def projector(tmp_path: Path, kind: str, rows: int, arch: str = "clip", key: str = "clip.projector_type") -> Path:
    w = GGUFWriter()
    w.add("general.architecture", arch)
    w.add(key, kind)
    w.add("clip.vision.projection_dim", rows, "u32")
    f = tmp_path / f"{kind}-{rows}-{arch}.gguf"
    f.write_bytes(w.to_bytes())
    return f


def refused(meta: dict, f: Path) -> str:
    said = []

    def die(text):
        said.append(text)
        raise SystemExit(1)

    try:
        check_projector(meta, f, die)
    except SystemExit:
        return said[0]
    return ""


INKLING = {"arch": "inkling2", "gguf_kv": {"inkling2.embedding_length": 2304}}
MISTRAL = {"arch": "mistral5", "gguf_kv": {"mistral5.embedding_length": 3072}}


def test_the_models_own_projector_is_taken(tmp_path):
    assert refused(INKLING, projector(tmp_path, "inkling2v", 2304, key="clip.vision.projector_type")) == ""
    assert refused(MISTRAL, projector(tmp_path, "pixtral", 3072)) == ""


def test_another_models_projector_is_refused(tmp_path):
    assert "takes inkling2v" in refused(INKLING, projector(tmp_path, "pixtral", 2304))
    assert "takes pixtral" in refused(MISTRAL, projector(tmp_path, "qwen3vl_merger", 3072))


def test_rows_of_another_width_are_refused(tmp_path):
    assert "3072 wide" in refused(MISTRAL, projector(tmp_path, "pixtral", 5120))


def test_a_file_that_is_no_projector_is_refused(tmp_path):
    assert "not a projector" in refused(MISTRAL, projector(tmp_path, "pixtral", 3072, arch="mistral5"))


def test_an_architecture_without_a_rule_takes_any_projector(tmp_path):
    assert refused({"arch": "qwen4exp", "gguf_kv": {"qwen4exp.embedding_length": 2048}}, projector(tmp_path, "qwen3vl_merger", 4096)) == ""
