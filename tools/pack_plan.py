"""What a .basalt pack holds, for `tegel setup`: from the sections of a finished one, or of one that convert.py only plans."""
from __future__ import annotations

import re


def loaded(tensors: dict[str, int], dense_index: bytes) -> dict[str, int]:
    """The bytes of each tensor as it is loaded. `tensors`: name to bytes, of `meta`. Of a tensor that is in `dense` too, that copy is
    loaded; of a hyper-connection's matrices the quantized one."""
    out = dict(tensors)
    for line in dense_index.decode().splitlines():
        if not line.startswith("#") and len(f := line.split()) > 6 and int(f[6]):
            out[f[0]] = min(int(f[6]), out.get(f[0], 1 << 62)) if "hc_" in f[0] else int(f[6])
    return out


def plan(size: int, layout: bytes, experts: int, tensors: dict[str, int], type_names: dict[int, str]) -> dict:
    """The pack's bytes, the types of its experts, each [gate, up, down] once (an expert without a gate has its up rows' type twice), and
    the bytes of what it holds: `experts`; `card`, the tensors that lie on the card; `mlp`, those of them that a dense model can run from
    RAM; `table`, the token table in RAM; `ngram`, the n-gram table, which stays in the file. `layout`: the section experts.layout."""
    types = set()
    for line in layout.decode().splitlines():
        if not line.startswith("#"):
            _, gate, down, _, _, *up = (int(v) for v in line.split())
            types.add(tuple(type_names.get(t, f"type{t}") for t in (gate, up[0] if up else gate, down)))

    def held(names):
        return sum(n for name, n in tensors.items() if re.match(names, name))
    memory = {"card": held(r"(?!token_embd(\.|$)|per_layer_token_embd)"), "table": held(r"token_embd(\.|$)"), "experts": experts,
              "mlp": 0 if experts else held(r"blk\.\d+\.ffn_(up|down|gate)\."), "ngram": held("per_layer_token_embd")}
    return {"bytes": size, "expert-types": sorted(map(list, types)), "memory": memory}
