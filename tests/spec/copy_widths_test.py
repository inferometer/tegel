#!/usr/bin/env python3
"""Which old-GPU models may check a window of copies wider than a drafted one, read from their sources.

Where the two widths are the same, or the wider window is read as a prompt (lookup_held()), the draft policy has nothing to
widen: ModelSession::policy_window() is max_window(), and WideCopy never acts. The other models' copies earn their width."""

import re
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"

GROWS = {
    "models/mistral5/oldgpu/model.hpp",      # NemoChonk
    "models/museglimmer/oldgpu/model.hpp",
    "models/nemotronh/oldgpu/model.hpp",
    "models/qwen35/oldgpu/model.hpp",        # Qwen3.8-27B where the few-row kernel runs
}
AS_A_PROMPT = {"models/qwen4exp/oldgpu_runtime.cpp"}      # Qwen4 and Flash-Next: --copy-window
ONE_WIDTH = {"models/inkling2/oldgpu/model.hpp", "models/gemma4/oldgpu/model.hpp", "oldgpu/staged.hpp"}


def body(text: str, declaration: str) -> str | None:
    found = re.search(re.escape(declaration) + r" const override \{ return (.*?); \}", text)
    return found.group(1) if found else None


def main() -> int:
    failed = []

    def check(ok: bool, what: str) -> None:
        if not ok:
            failed.append(what)

    models = {p.relative_to(SRC).as_posix(): p.read_text(encoding="utf-8")
              for pattern in ("models/*/oldgpu/*.[hc]pp", "models/*/oldgpu*.[hc]pp", "oldgpu/*.[hc]pp") for p in SRC.glob(pattern)}
    wider = {name for name, text in models.items() if "int lookup_rows()" in text}
    check(wider == GROWS | AS_A_PROMPT, f"a model with a width of its own for copies is missing here or gone: {sorted(wider ^ (GROWS | AS_A_PROMPT))}")
    held = {name for name, text in models.items() if "bool lookup_held()" in text}
    check(held == AS_A_PROMPT, f"copies read as a prompt: {sorted(held)}")
    for name in AS_A_PROMPT & models.keys():
        rows, how = body(models[name], "int lookup_rows()"), body(models[name], "bool lookup_held()")
        check(rows == "std::max(window_rows(), copy_rows_)" and how == "copy_rows_ > window_rows()",
              f"{name}: copies wider than a drafted window are always read as a prompt: {rows} / {how}")
    for name in ONE_WIDTH:
        check(name in models and "lookup_rows" not in models[name], f"{name}: copies are as wide as drafted windows")
    for what in failed:
        print("  [FAIL]", what)
    print("FAIL" if failed else "PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
