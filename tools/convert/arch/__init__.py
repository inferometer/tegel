"""Per-architecture conversion rules for tools/convert/convert.py, keyed by the GGUF's `general.architecture`.

An architecture says how its source tensors are stored in the pack (the float form the engine reads, tensors that get
a section of their own), which optional sections it carries, and the license, sampling defaults and extra `meta` keys.
Everything else (tokenizer, dense/gguf, experts, container) is shared.
"""
from __future__ import annotations

import re
from pathlib import Path


def gguf_stem(path) -> str:
    """The file name alone, with a trailing `.gguf` (any case) and a shard suffix `-<digits>-of-<digits>` (any case) stripped."""
    name = re.sub(r"\.gguf$", "", Path(path).name, flags=re.IGNORECASE)
    return re.sub(r"-\d+-of-\d+$", "", name, flags=re.IGNORECASE)


class Arch:
    name = ""
    # float form the engine reads each dense tensor in (name without `blk.N.`); empty = tensors are stored as they are
    form_table: dict[str, str] = {}
    # tensors kept out of the dense pool (they are served from `gguf` or from a section of their own)
    not_in_dense: frozenset = frozenset()
    # tensor name -> section that holds it alone (2 MiB aligned); such tensors are left out of `gguf`
    own_sections: dict[str, str] = {}

    # --table-beside: a tensor of own_sections may stay in its GGUF, named by the pack (meta_beside says how)
    table_beside = False

    def meta_beside(self, beside: dict) -> dict:
        """What the pack's meta says of the tensors that stayed in their GGUF: name -> file, file_offset, file_bytes, bytes."""
        return {}

    def own_section_bytes(self, name, tensor):
        """Bytes of a tensor that gets a section of its own (default: the GGUF block geometry)."""
        return tensor.expected_bytes()

    # drafter, hc8 and vision sections
    side_sections = True
    # only the vision projector section (vision/mmproj), written when --mmproj is given
    mmproj_only = False
    projector_type = ""
    # needs the model's Hugging Face directory (--hf-dir) for its license text and config.json
    needs_hf_dir = False
    # takes a DSpark drafter GGUF (--dspark) as the dspark/gguf section
    dspark_ok = False
    # the float tensors also lie in a `dense` section of their own (else the engine reads them from `gguf`)
    dense_section = True
    # the model's sampling defaults, for a GGUF that does not carry them (llama.cpp's general.sampling.* keys)
    sampling_kv: dict = {}
    # the matrices of a routed expert in blob order (an expert that is not gated is up, down)
    expert_roles = ("gate", "up", "down")

    def expert_layers(self, model):
        """The layer ids that hold routed experts; None: 0 .. the last layer with expert tensors."""
        return None

    def form_of(self, name: str):
        return self.form_table.get(re.sub(r"^blk\.\d+\.", "", name))

    def native(self, name: str, type_name: str) -> bool:
        """A quantized tensor the engine reads from the source bytes as they are."""
        return self.form_of(name) is None

    def split_source(self, model, kv: dict) -> None:
        """Rewrites the source model's tensor table before anything reads it (a weight a converter stored merged is two tensors
        of the pack)."""

    def add_drafter(self, model, path) -> None:
        """Adds the tensors and metadata of a drafter's GGUF (--drafter) to the source model."""
        from model_sections import ConvertError
        raise ConvertError(f"{self.name} GGUFs take no --drafter")

    def mtp_layers(self, kv: dict) -> list[int]:
        """Layers of the source that are the drafter's: written to mtp/* sections instead of the main ones."""
        return []

    def hf_meta(self, hf_dir) -> dict:
        """Meta keys read from the Hugging Face directory (--hf-dir): the license text and the config."""
        return {}

    def license(self, kv: dict) -> dict:
        raise NotImplementedError

    def default_name(self, first_gguf, kv: dict, sections_from: bool = False) -> str:
        raise NotImplementedError

    def meta_extra(self, kv: dict, tensors: dict, own: dict) -> dict:
        """Keys added to `meta`: `tensors` are the `gguf` tensors' entries, `own` the own-section tensors' ones."""
        return {}

    def check(self, kv: dict, own: dict) -> None:
        """Raise ConvertError when the source does not fit this architecture."""

    def check_tensors(self, tensors: dict) -> None:
        """Raise ConvertError when any source tensor's type or layout does not fit this architecture."""

    def check_args(self, a) -> None:
        """Refuse command-line options this architecture's GGUF converter does not support (die() on refusal)."""


REGISTRY: dict[str, Arch] = {}


def register(arch: Arch, *names: str) -> None:
    for n in names or (arch.name,):
        REGISTRY[n] = arch


def for_architecture(name) -> Arch:
    """The rules for `general.architecture`; an architecture without its own entry is converted as Flash-Next."""
    from . import qwen4exp, deepseek41, hy4flash, glm5next, nemotronh, qwen35, qwen35moe, museglimmer, mistral5  # noqa: F401  (register themselves)
    return REGISTRY.get(name) or REGISTRY["qwen4exp"]


def engine_name(name) -> str | None:
    """The program's name for `general.architecture`; None for one the converter has no rules for."""
    for_architecture(name)
    return "inkling2" if name == "inkling2_loop" else REGISTRY[name].name if name in REGISTRY else None
