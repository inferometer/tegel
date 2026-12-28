"""Asks the program whether settings fit, before setup offers them: its dry run (`--gpu-plan`) calculates with the function that its start
uses. A model whose runtime has no dry run gives no answer, and setup's own sum stands."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from serve import setup_models as table

ASKED = ("gpu", "gpu-mode", "max-context", "kv-resident", "vram-reserve-mib", "mtp", "spec")     # the settings that the plan depends on
WAIT_S = 60


def ask(engine_bin: str, model: str, settings: dict, folder: Path, report: dict) -> dict | None:
    """{"fits", "busy", "context", "why"}: whether the model starts with these settings, the bytes of card memory that other programs must give
    back for that, and where it does not, the longest context that does and the program's words. None: no dry run. `folder`: of the settings
    file, which the paths are relative to."""
    now = _plan(engine_bin, model, settings, folder)
    if now is None:
        return None
    if now["verdict"] != "no":
        return {"fits": True, "busy": 0, "context": settings["max-context"], "why": ""}
    known, held = {c["index"]: c for c in report["gpus"]}, {}
    for card in now["cards"]:
        held[card["visible"]] = max(0, table.free_vram(known[card["visible"]]) - card["free"]) if card["visible"] in known else 0
    empty = _plan(engine_bin, model, settings, folder, held) if any(held.values()) else now
    if empty is None:
        return None
    longest = max((k["starts"] for k in [empty["largest_context"].get(empty["kv"])] if k), default=0)
    return {"fits": empty["verdict"] != "no", "busy": sum(held.values()), "context": longest, "why": empty.get("why") or ""}


def _plan(engine_bin: str, model: str, settings: dict, folder: Path, held: dict[int, int] | None = None) -> dict | None:
    words = [w for k in ASKED if k in settings for w in ("--" + k, str(folder / settings[k] if k == "mtp" else settings[k]))]
    if held:
        words += ["--plan-reclaim-mib", ",".join(f"{card}:{n // table.MIB}" for card, n in held.items())]
    try:
        run = subprocess.run([engine_bin, "--serve", "--gpu-plan", "--model", str(folder / model), *words],        # a server's buffers are larger
                             capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL, timeout=WAIT_S)
        return json.loads(run.stdout.strip().splitlines()[-1])["memory"]
    except (OSError, subprocess.TimeoutExpired, ValueError, KeyError, IndexError, TypeError):
        return None
