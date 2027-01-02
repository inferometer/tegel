"""Measure on this PC what the engine cannot decide by itself, and keep what is faster.

    tegel tune [MODEL] [--config FILE] [--for coding|chat|stories|mix] [--full] [--allow-rounding]
    tegel tune --undo

MODEL is a model of the settings file, by its alias or its file's name; with one model it can be left out. It lists what it tries
first. Each choice is measured in turn, in the order A B B A, with text of the use you name. The faster one is written to the settings
file, and the old file stays beside it. A choice that keeps every bit of the arithmetic is taken when it is faster. One that rounds more,
and so changes what the model writes a little, is measured too, but tune asks before it keeps it: Enter alone keeps the exact form.
Without a terminal it only reports such a choice, unless --allow-rounding is given."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import signal
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import NamedTuple

from serve import ROOT, bench, doctor, flag_table, setup_models as table, setup_packs
from serve.config_check import problems
from serve.setup import SetupError, another, doctor_report, write_config
from serve.setup_cli import ask, head, item, number, say, yes
from serve.setup_text import USES, memory
from serve.util import vram
from serve.util.config_json import load_config_json

LIMIT_S = 300                               # no start of the model begins that would end after it
ANSWER_S = 1200                             # a question that takes longer has failed
DIE = 6                                     # cores that share a cache: fewer do not use up the RAM's speed, so one die alone cannot be faster
CUT_STEP = 2                                # layers (of Nemotron and NemoChonk those with experts) that a cut is moved by
OTHER = 30000                               # tokens of other text read before a turn is timed for the n-gram table
HELD, DESKTOP = 512 << 20, 2 << 30          # card memory that another program may hold, and that a desktop with its programs may
LEAST = 0.03                                # a setting changes only for a turn that is shorter by this part
WRITE, WRITE_MIN, WRITE_S = 256, 64, 20     # tokens written after each question: fewer where a start would write for longer than WRITE_S
WRITE_FULL = 480                            # and with --full
CHARS = 4                                   # characters of a token in the texts, about
# Settings that a trial start leaves out, wherever they stand: its chats are nobody's, so they go to no folder of chats on disk, and
# it writes into no file that the person named
NOT_A_TRIALS = ("conversation-cache-disk", "conversation-cache-dir", "draft-log", "trace-dir", "dump-", "diag-", "ppl-out")
COLD = 2000                                 # tokens of a new chat
# Tokens of the kept chat and of a follow-up in it. Coding with agents was seen to read about 25 new tokens for each one written, half of
# its requests bring more than 12,000 new ones, and to chats of 40,000 and more.
FOLLOW_UP, DEEP = (16000, 4000), (60000, 12000)
TALK = (4000, 300)                          # the same for chat and stories: most turns of a chat are the next one in it
FOR = {"coding": "code", "chat": "chat", "stories": "stories", "mix": "mix"}
ASKS = {"code": "Write a new Python class for this module that records every change with a timestamp and can print a report. Answer with code only.",
        "chat": "I am new to this. Which three things should I look at first, and why? Explain in a friendly way.",
        "stories": "Forget the text above. Write a long story about a lighthouse keeper and a storm."}


class TuneError(Exception):
    """Why nothing was measured, in words for the user."""


# ---- what there is to try
# Each setting has a function that says why there is nothing to try, in half a line, or gives Choices. `state` is what the running server
# says of the present entry (state_of); None before the first start.

class Choices(NamedTuple):
    now: str                                # what the present entry has, as words that fit behind "stays" and "with" (result_text)
    others: list[tuple[str, dict]]          # what else to try: (label, entry of the settings file)
    text: str = ""                          # for the list before the start, where the labels are known only after it


def card_list(entry: dict) -> list[str]:
    gpu = entry.get("gpu", 0)
    return [str(g) for g in gpu] if isinstance(gpu, list) else str(gpu).split(",")


def but(entry: dict, *without: str, **more) -> dict:
    """The entry without some settings, and with others; `gpu_mode` stands for gpu-mode."""
    return {k: v for k, v in entry.items() if k not in without} | {k.replace("_", "-"): v for k, v in more.items()}


def fit_of(model: dict, entry: dict, report: dict, some: list[str]) -> dict:
    return table.fit(model, {**report, "usable_gpus": [int(i) for i in some]}, context=entry.get("max-context", 0))


def names_of(report: dict) -> dict[str, str]:
    return {str(c["index"]): table.short_name(c) for c in table.usable_cards(report)}


def split_of(state: dict | None) -> tuple[int, int] | None:
    """(parts on the first card, all parts), where two cards share the layers."""
    m = re.fullmatch(r"split:(\d+)/(\d+)", (state or {}).get("two_cards") or "")
    return m and (int(m[1]), int(m[2]))


def cards(model: dict, entry: dict, report: dict, _folder: Path, _state) -> Choices | str:
    known, now = names_of(report), card_list(entry)
    others = [i for i in known if i not in now]
    if len(now) == 1 and not others:
        return "there is one card"
    if "two-cards" not in model or len(now) > 2 or not all(i in known for i in now):
        return "the settings name cards that tune does not know how to change"
    then = now[:1] if len(now) == 2 else [now[0], others[0]]
    a, b = fit_of(model, entry, report, now), fit_of(model, entry, report, then)
    if b["fit"] == table.NO or b["over"] > a["over"]:
        return "less of the model would lie in memory on one card"

    def label(some):
        return " and ".join(known[i] for i in some) if len(some) == 2 else f"{known[some[0]]} alone"
    mode = {"gpu_mode": model["two-cards"]} if len(then) == 2 else {}
    return Choices(label(now), [(label(then), but(entry, "gpu-mode", "gpu-share", gpu=",".join(then), **mode))])


def two_cards(entry: dict, report: dict) -> str:
    """Why nothing about a pair of cards can be tried; empty: it can."""
    known, now = names_of(report), card_list(entry)
    return "" if len(now) == 2 and all(i in known for i in now) else "one card is used"


def first_card(_model: dict, entry: dict, report: dict, _folder: Path, _state) -> Choices | str:
    if why := two_cards(entry, report):
        return why
    now, known = card_list(entry), names_of(report)
    if known[now[0]] == known[now[1]]:
        return "the cards are of one kind"
    return Choices(known[now[0]], [(known[now[1]], but(entry, "gpu-share", gpu=",".join(now[::-1])))])


def second_card(model: dict, entry: dict, report: dict, _folder: Path, state) -> Choices | str:
    """Whether the cards share the layers, or the second one only holds and computes experts."""
    if why := two_cards(entry, report):
        return why
    if model.get("two-cards") != "auto":
        return "the model knows one way to use two cards"
    ways = {"split": "a part of the layers", "peer": "experts only"}
    now = ((state or {}).get("two_cards") or "").partition(":")[0]
    if state is not None and now not in ways:
        return "the engine uses one card"
    other = "peer" if now == "split" else "split"
    return Choices(ways.get(now, ""), [(ways[other], but(entry, "gpu-share", gpu_mode=other))] if now else [], " or ".join(ways.values()))


def layer_cut(_model: dict, entry: dict, report: dict, _folder: Path, state) -> Choices | str:
    """The cut that the engine chose, and those CUT_STEP layers either side."""
    if why := two_cards(entry, report):
        return why
    if state is None:
        return Choices("", [], f"where the engine puts it, or {CUT_STEP} layers to either side")
    if (cut := split_of(state)) is None:
        return "the cards do not share the layers"
    return Choices(f"{cut[0]} of {cut[1]} on the first card", [c for step in (CUT_STEP, -CUT_STEP) if (c := moved(entry, cut, step))])


def moved(entry: dict, cut: tuple[int, int], step: int) -> tuple[str, dict] | None:
    first, parts = cut[0] + step, cut[1]
    return (f"{first} of {parts}", but(entry, gpu_mode="split", gpu_share=f"{first},{parts - first}")) if 0 < first < parts else None


def drafting(model: dict, entry: dict, _report: dict, folder: Path, state) -> Choices | str:
    """The drafter, lookup in the chat, or both. Which models have lookup, and with which number, is what data/flags.toml says."""
    drafter, lookup = model.get("drafter"), flag_table.load()["engine"]["suffix-draft"]
    looks = model["arch"] in lookup["flag"]["models"]
    if not drafter and entry.get("mtp"):                        # the person's own, which the setup does not offer
        drafter = {"on": {"mtp": entry["mtp"]}, "off": {}}
    on, off = (dict(drafter[k]) for k in ("on", "off")) if drafter else ({}, {})
    if "mtp" in on:                                             # a file of its own, beside the model's
        on["mtp"] = entry.get("mtp") or Path(entry["model"]).with_name(on["mtp"]).as_posix()
        if not (folder / on["mtp"]).is_file():
            drafter = None
    if not drafter and not looks:
        return "the model has no drafter"
    names = {(True, True): "the drafter and repeats from the chat", (True, False): "the drafter alone",
             (False, True): "repeats from the chat alone", (False, False): "no drafting"}
    ways = [(True, looks), *([(False, "spec" not in off), (True, False)] if looks else [(False, False)])] if drafter else [(False, True), (False, False)]
    ways = list(dict.fromkeys(ways))
    if state is None:
        return Choices("", [], ", or ".join(names[w] for w in ways))
    drafts = bool(drafter) and ("mtp" in entry if "mtp" in on else entry.get("spec") != 0)
    now = drafts, bool(state.get("lookup"))

    def entry_of(way):
        copies = {"suffix-draft": lookup["flag"]["default"] if way[1] else 0} if looks else {}
        return but(entry, *on, *off, "suffix-draft") | (on if way[0] else off) | copies
    return Choices(names[now], [(names[w], entry_of(w)) for w in ways if w != now])


def threads(model: dict, entry: dict, report: dict, _folder: Path, _state) -> Choices | str:
    """The engine takes every physical core, which is right where each is as fast as the others and near the same cache. Else: the
    performance cores alone, or the cores of one die."""
    cpu = report.get("cpu") or {}
    own, all_cores = cpu.get("expert_threads"), cpu.get("cores")
    if not own or not all_cores:
        return "the CPU's cores are not known"
    if not fit_of(model, entry, report, card_list(entry))["hosted"]:
        return "the cards hold the whole model"
    dies = cpu.get("l3_cores") or []
    now = entry.get("pool-workers") or own
    some = [own, cpu.get("performance_cores") or own, dies[0] if len(dies) > 1 and dies[0] >= DIE else own]
    some = [n for n in dict.fromkeys(some) if 1 < n <= own and n != now]            # more would only spend a quota sooner
    if not some:
        return f"its {all_cores} cores are alike" if all_cores == own else "it has the threads that its quota allows"
    return Choices(str(now), [(str(n), but(entry, "pool-workers", **({} if n == own else {"pool_workers": n}))) for n in some])


def ngram_table(model: dict, entry: dict, report: dict, _folder: Path, _state) -> Choices | str:
    """The n-gram table on the drive, of which the system keeps in RAM what was read, or whole in RAM."""
    size, f = model.get("memory", {}).get("ngram", 0), fit_of(model, entry, report, card_list(entry))
    if not size:
        return "the model has none"
    if not hasattr(os, "posix_fadvise"):
        return "tune can measure it only on Linux"
    places = [("the table on the drive", but(entry, "ple-io")), (f"the table in RAM ({memory(size)} for as long as the model is loaded)", but(entry, ple_io="ram"))]
    if entry.get("ple-io") == "ram":
        return Choices(places[1][0], places[:1])
    if (short := f["ram"] + size - f["ram_free"]) > 0:
        return f"RAM lacks {memory(short, up=True)} to hold it"
    return Choices(places[0][0], places[1:])


def long_chats(model: dict, entry: dict, report: dict, _folder: Path, _state) -> Choices | str:
    """Whether the conversation lies in VRAM, or in RAM so that the card holds more experts."""
    f, model = fit_of(model, entry, report, card_list(entry)), table.stored(model, report)
    context = f["context"]
    if "history-kib" not in model["takes"]:
        return "the model keeps them in VRAM"
    if context < sum(DEEP) + 2 * table.RESIDENT:
        return "the longest chat is too short for it"
    if entry.get("kv-resident"):
        return Choices("the chat in RAM", [("the chat in VRAM", but(entry, "kv-resident"))])
    if f["history"]:
        return "they are in RAM already, since VRAM is too small"
    if f["ram"] + context * model["takes"]["history-kib"] * 1024 > f["ram_free"]:
        return "RAM has no room for them"
    return Choices("the chat in VRAM", [("the chat in RAM", but(entry, kv_resident=table.RESIDENT))])


# in the order in which they are tried: what is expected to gain most first, and what changes the ground for others before those
SETTINGS = {"Cards": cards, "First card": first_card, "Drafting": drafting, "Second card": second_card, "Layer cut": layer_cut,
            "CPU threads": threads, "N-gram table": ngram_table, "Long chats": long_chats}
ONLY_FULL = {"Long chats"}                  # a start takes minutes there
TOLD = {"Drafting", "Second card", "Layer cut"}     # the server says what it made of these, so a choice without effect shows after one start
# What the cards do decides how fast a long prompt is read, and two cards can lose a short one that they win at length: for these the
# first reading of the kept chat counts in the turn, beside the question in it and the writing
WHOLE = {"Cards", "First card", "Second card", "Layer cut"}


# ---- what rounds more
# The model's table names each such option with the result of its accuracy test (`rounding` in data/setup-models.toml): without a passed
# test there is no row, and so no offer. They are measured after the settings above, and kept only after a yes (Tuning.keeps).

def tensor_type(pack: Path, name: str) -> str:
    """The type that a pack holds a tensor in; empty: it does not say."""
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError, struct.error):
        return str(json.loads(setup_packs.ModelFile(str(pack)).read("meta"))["tensors"][name]["type"])
    return ""


LOW_TYPES = {"IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S"}
ROW_TYPES = LOW_TYPES | {"IQ4_XS", "IQ4_NL", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0"}


def led_by_low_types(pack: Path) -> bool:
    """Whether the matrices that rounded rows read (the layers' and the output matrix) are IQ1 to IQ3 in over half of their bytes: the
    kind of file that --row-inputs auto takes 16-bit inputs for (src/oldgpu/row_inputs.hpp, RowFile). A pack that does not say: no."""
    low = more = 0
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError, struct.error):
        for name, t in json.loads(setup_packs.ModelFile(str(pack)).read("meta"))["tensors"].items():
            if (name.startswith("blk.") or name == "output.weight") and len(t["shape"]) >= 2 and t["type"] in ROW_TYPES:
                low, more = (low + t["bytes"], more) if t["type"] in LOW_TYPES else (low, more + t["bytes"])
    return low > more


def rounding(option: dict, model: dict, entry: dict, shared: dict, report: dict, folder: Path) -> Choices | str:
    """The exact form and the one that rounds more, where this program, these cards and this file can run the second."""
    key, exact, rounded = option["flag"], *option["choices"]
    flag = flag_table.load()["engine"].get(key)
    if flag is None or model["arch"] not in flag["flag"].get("models", [model["arch"]]):
        return "this Tegel does not have it"
    if key in entry or key in shared:
        return f"the settings say {key} already"
    known = {str(c["index"]): c for c in table.usable_cards(report)}
    if not all(i in known and float(known[i]["arch"]) >= option.get("arch-min", 0) for i in card_list(entry)):
        return option["cards"]
    if "own" in option and all(float(known[i]["arch"]) >= option["own-arch-min"] for i in card_list(entry)) and led_by_low_types(folder / entry["model"]):
        return option["own"]            # the model's default rounds here already: no offer of this or a coarser form against "not rounded"
    if (needs := option.get("tensor")) and (has := tensor_type(folder / entry["model"], needs["name"])) != needs["type"]:
        return f"it takes {needs['name']} in {needs['type']}, and this file has it in {has or 'another type'}"
    return Choices(exact, [(rounded, entry | {key: option["value"]})])


def model_of(entry: dict, folder: Path) -> dict | None:
    """What the setup knows of the entry's model; None: nothing."""
    path, known = folder / entry["model"], table.load()
    return next((m for m in known if m["pack"] == path.name), None) or setup_packs.entry(path, known)


# ---- the measurement

def user(text: str) -> dict:
    return {"role": "user", "content": text}


def sources() -> str:
    return "".join(p.read_text(encoding="utf-8") for d in ("serve/engine", "serve") for p in sorted((ROOT / d).glob("*.py")))


def other_text() -> list[dict]:
    """A chat of about OTHER tokens that has nothing of text_of()'s: it leaves the rows of the n-gram table in the page cache that much of
    any text shares, as earlier chats would."""
    return [user("".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "docs/oldgpu").glob("*.md")))[:OTHER * CHARS])]


def text_of(use: str, context: int, full: bool = False) -> list[list[dict]]:
    """The chats of one start: the first is the chat that is kept, each of the others is a turn that is timed. For coding and a mix it is a
    question in the kept chat, for chat and stories the next turn in it and then the beginning of a new chat."""
    doc = (ROOT / "docs/running.md").read_text(encoding="utf-8")
    told = {"role": "assistant", "content": "I have read it. What would you like to know or change?"}
    if use in ("chat", "stories"):
        kept, new = (min(TALK[0], context // 2), TALK[1])
        text = doc[COLD * CHARS:]                           # not the text of the new chat: that one is read cold
        chat = [user(text[:kept * CHARS] + "\n\nThis is what I am reading. I have questions about it.")]
        return [chat, [*chat, told, user(f"{text[kept * CHARS:(kept + new) * CHARS]}\n\n{ASKS[use]}")], [user(doc[:COLD * CHARS] + "\n\n" + ASKS[use])]]
    kept, new = DEEP if full and context >= 2 * DEEP[0] else FOLLOW_UP
    if context < 2 * kept:                                  # a short chat then, of the same shape
        kept, new = context // 2, context // 8
    code = sources()
    chat = [user(code[:kept * CHARS] + "\n\nThis is the project I work on. Read it, I have questions about it.")]
    more = {"code": code[kept * CHARS:(kept + new) * CHARS], "chat": doc[:1100], "stories": doc[1100:2200]}
    return [chat, *([*chat, told, user(f"{more[k]}\n\n{ASKS[k]}")] for k in (("code",) if use == "code" else ASKS))]


def request(base: str, chat: list[dict], count: int) -> dict:
    body = {"model": "tune", "messages": chat, "max_tokens": count, "temperature": 0, "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=ANSWER_S) as r:
            doc = json.load(r)
        used, times = doc["usage"], doc["timings"]
        return {"read": times["prompt_ms"] / 1e3, "write": times["predicted_ms"] / 1e3, "prompt": used["prompt_tokens"],
                "kept": used["prompt_tokens_details"]["cached_tokens"], "written": used["completion_tokens"]}
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise TuneError(f"the server did not answer a question: {e}") from None


class Tune:
    """The starts of one tune: what was measured, and the time that is left."""

    def __init__(self, engine_bin: str, config: Path, use: str, limit: float, shared: dict, context: int, full: bool = False):
        self.engine_bin, self.config, self.use, self.limit, self.shared = engine_bin, config, use, limit, shared
        self.context, self.full = context, full
        self.start, self.count, self.longest = time.monotonic(), 0, 0.0
        self.last: tuple[dict, dict | None] = {}, None      # the newest entry and run of the present choice

    def measure(self, entry: dict, title: str = "") -> dict:
        """Starts the server with this entry and times the turns: seconds of reading and of writing, and what the server says of itself."""
        chats = text_of(self.use, self.context, self.full)
        entry, shared = ({k: v for k, v in some.items() if not k.startswith(NOT_A_TRIALS)} for some in (entry, self.shared))
        with tempfile.TemporaryDirectory(prefix="tegel-tune-") as tmp:
            trial = self.config.with_name(f".{self.config.name}.tune")          # beside the settings, whose paths are relative to them
            try:
                trial.write_text(json.dumps({"version": 2, "engine": shared, "models": [entry]}), encoding="utf-8")
                with bench.OwnServer(self.engine_bin, ["--config", str(trial), "--totals-file", "none"], Path(tmp) / "server.log", quiet) as server:
                    state = {**state_of(server.base), "drafter": (entry.get("mtp"), entry.get("spec"))}
                    if title == "N-gram table":
                        request(server.base, other_text(), 1)
                    if not self.count:                      # the first start of all: the n-gram rows of the texts are read then, as the others find them
                        hello = request(server.base, [user("Say hello.")], 16)
                        each = WRITE_S / (len(chats) - 1) * hello["written"] / hello["write"]
                        self.count = WRITE_FULL if self.full else int(max(WRITE_MIN, min(WRITE, each)))
                        request(server.base, [user("Read this.\n\n" + chats[0][-1]["content"])], 16)
                        for chat in chats[1:]:
                            request(server.base, [user("Read this.\n\n" + chat[-1]["content"])], self.count)
                    first = request(server.base, chats[0], 16)
                    turns = [request(server.base, chat, self.count) for chat in chats[1:]]
            finally:
                trial.unlink(missing_ok=True)
        long = first["read"] if first["prompt"] - first["kept"] >= COLD else 0.0    # the kept chat, read for the first time by this start
        return {"read": sum(t["read"] for t in turns), "write": sum(t["write"] for t in turns), "long": long, "turns": turns, "state": state}

    def timed(self, title: str, label: str, entry: dict) -> dict:
        """measure() with its line on the screen."""
        began = time.monotonic()
        print(f"  {title}: {label}", end="", flush=True)
        if title == "N-gram table":
            forget_table(self.config.parent / entry["model"])
        try:
            run = self.measure(entry, title)
        except (bench.BenchError, TuneError) as e:
            print(f": {failure(e)}", flush=True)
            raise
        self.longest = max(self.longest, time.monotonic() - began)
        chat = f", the chat before it {run['long']:.2f} s" if title in WHOLE and run.get("long") else ""
        print(f": reading {run['read']:.2f} s, writing {run['write']:.2f} s{chat}", flush=True)
        return run

    def present(self, title: str, label: str, entry: dict, starts: int) -> dict | None:
        """The present choice's first run: its newest one, if that was measured the same way. None: there is no time for `starts` more."""
        known = title != "N-gram table" and self.last[0] == entry
        if time.monotonic() - self.start + (starts + (not known)) * self.longest > self.limit:
            return None
        if known:
            return self.last[1]
        run = self.timed(title, label, entry)
        if title != "N-gram table":                         # the page cache was emptied for that one
            self.last = entry, run
        return run

    def compare(self, title: str, now: tuple, other: tuple, option: dict | None = None) -> dict:
        """Two choices of a setting, in the order A B B A: what was measured, with what decide() says. It ends as soon as the other one
        cannot win any more. One that this PC cannot run, or whose server fails in a question, loses. `option`: the other one rounds more
        (a row of the model's table). Its server must say that the option is in force, else nothing was compared. One that speeds
        reading is judged by its reading time alone, and gets all four runs: the writing of one run differs by more than it gains.
        A setting of WHOLE is judged by the turn with the kept chat's first reading."""
        reading, whole = bool(option) and option["speeds"] == "reading", title in WHOLE
        out = {"title": title, "arms": (now, other), "runs": ([], []), "whole": whole}
        a, b = out["runs"]
        try:
            if (first := self.present(title, *now, 3)) is None:
                return {**out, **decide(out["runs"], reading, whole)}
            a.append(first)
            b.append(self.timed(title, *other))
            if title in TOLD and b[0]["state"] == first["state"]:
                return {**out, "pick": 0, "decided": True, "gain": None, "failed": "changes nothing here"}
            if option and option["flag"] not in b[0]["state"].get("rounding", ()):
                return {**out, "pick": 0, "decided": True, "gain": None, "failed": "the server did not turn it on, so its time says nothing"}
            if reading or turn(b[0], whole) < turn(first, whole):
                b.append(self.timed(title, *other))
                a.append(self.timed(title, *now))
        except (bench.BenchError, TuneError) as e:
            other = len(a) == 1 and len(b) < 2              # else it was the present choice, which worked before
            why = failure(e) if other else f"not decided, since the present choice did not work again: {failure(e)}"
            return {**out, "pick": 0, "decided": other, "gain": None, "failed": why}
        out |= decide(out["runs"], reading, whole)
        if title != "N-gram table":
            self.last = out["arms"][out["pick"]][1], out["runs"][out["pick"]][-1]
        return out


def failure(e: Exception) -> str:
    return "its server failed in a question" if isinstance(e, TuneError) else "does not start"


def quiet(_text: str) -> None:
    pass


def state_of(base: str) -> dict:
    """What the server says that it made of its settings."""
    status = bench.get(base, "/v1/status") or {}
    return {"two_cards": status.get("two_cards"), "lookup": (status.get("drafting") or {}).get("lookup"), "rounding": status.get("rounding") or []}


def turn(run: dict, whole: bool = False) -> float:
    """Seconds of reading and writing; `whole`: with the kept chat's first reading, where the start made one."""
    return run["read"] + run["write"] + (run.get("long", 0.0) if whole else 0.0)


def forget_table(pack: Path) -> None:
    """Drops the n-gram table from the system's page cache, so that the starts that are compared find it alike."""
    file = setup_packs.ModelFile(str(pack))
    at, _ = file.section("gguf")
    found = json.loads(file.read("meta"))["tensors"]["per_layer_token_embd.weight"]
    fd = os.open(pack, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, at + found["offset"], found["bytes"], os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def decide(runs: tuple[list[dict], list[dict]], reading: bool = False, whole: bool = False) -> dict:
    """The choice to keep: the other one than the present only if both of its runs are shorter than both of the present one, by more than
    twice what the runs of one choice differ and by LEAST. `gain`: the part of the time that it saves. `reading`: the time of reading is
    compared in place of the turn's, and the turn may not get longer by more than its runs differ. `whole`: as turn() has it."""
    a, b = ([r["read"] if reading else turn(r, whole) for r in arm] for arm in runs)
    if not reading and a and b and b[0] >= a[0] and len(b) == 1:    # it cannot win any more
        gain = 1 - b[0] / a[0]
        return {"pick": 0, "decided": gain <= -LEAST, "gain": gain}
    if len(a) < 2 or len(b) < 2:
        return {"pick": 0, "decided": False, "gain": None}
    apart = max(b) < min(a) or max(a) < min(b)
    gain, spread = 1 - sum(b) / sum(a), max(max(a) - min(a), max(b) - min(b)) / (sum(a) / 2)
    clear = apart and abs(gain) > 2 * spread and abs(gain) >= LEAST
    if reading and clear and gain > 0:
        (ta, tb) = ([turn(r) for r in arm] for arm in runs)
        clear = sum(tb) / 2 - sum(ta) / 2 <= max(max(ta) - min(ta), max(tb) - min(tb))
    return {"pick": int(clear and gain > 0), "decided": clear, "gain": gain}


def seconds(runs: list[dict], whole: bool = False) -> dict:
    """The mean of reading and of writing; `whole`: the reading with the kept chat's first one."""
    return {"read": sum(turn(r, whole) - r["write"] for r in runs) / len(runs), "write": sum(r["write"] for r in runs) / len(runs)}


def instead(now: float, then: float) -> str:
    a, b = f"{now:.2f}", f"{then:.2f}"
    return "the same" if a == b else f"{b} instead of {a}"


def offer_text(r: dict, faster: str, reading: bool) -> str:
    """A choice that rounds more and was faster, before the question: the turn with reading and writing apart, or the reading alone."""
    a, b = seconds(r["runs"][0]), seconds(r["runs"][1])
    count = len(r["runs"][0][0]["turns"])
    turns = "a turn" if count == 1 else f"{count} turns"
    if reading:
        new = sum(t.get("prompt", 0) - t.get("kept", 0) for t in r["runs"][0][0]["turns"])
        return (f"{faster}: reading is {round(100 * (a['read'] / b['read'] - 1))} % faster here ({b['read']:.2f} s instead of {a['read']:.2f}"
                + (f" for {new:,} tokens" if new else "") + f"). With the writing {turns} took {sum(b.values()):.2f} s instead of {sum(a.values()):.2f}.")
    return (f"{faster} is faster here: {turns} took {sum(b.values()):.2f} s instead of {sum(a.values()):.2f} "
            f"(reading {instead(a['read'], b['read'])}, writing {instead(a['write'], b['write'])}).")


def result_text(r: dict) -> str:
    kept, other = r["arms"][r["pick"]][0], r["arms"][1 - r["pick"]][0]
    what = f"{r['title']}: {'now' if r['pick'] else 'stays'} {kept}"
    if "failed" in r:
        return f"{what}. {other[0].upper()}{other[1:]}: {r['failed']}"
    if r["gain"] is None:
        return f"{what}. {other[0].upper()}{other[1:]} was not measured: the time was up; tegel tune --full measures it"
    whole = bool(r.get("whole")) and any(run.get("long") for arm in r["runs"] for run in arm)
    a, b = seconds(r["runs"][r["pick"]], whole), seconds(r["runs"][1 - r["pick"]], whole)
    count = len(r["runs"][0][0]["turns"])
    turns = ("A turn" if count == 1 else f"{count} turns") + (" and the chat's first reading" if whole else "")
    times = (f"{turns} took {sum(a.values()):.2f} s, and {sum(b.values()):.2f} s with {other}. "
             f"Reading {a['read']:.2f} against {b['read']:.2f} s, writing {a['write']:.2f} against {b['write']:.2f} s")
    return f"{what}. {times}" + ("" if r["decided"] else ". That is too close to decide, so nothing was changed")


# ---- the settings file and the note beside it

def note_path(config: Path) -> Path:
    return config.with_name(config.stem + ".tune.json")


def note_of(config: Path) -> dict:
    with contextlib.suppress(OSError, ValueError):
        doc = json.loads(note_path(config).read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else {}
    return {}


def write_note(config: Path, engine_bin: str, model: str, use: str, results: list[dict], before: Path | None) -> None:
    version = ""
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        version = subprocess.run([engine_bin, "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
    doc = {"what": "measured on this PC by tegel tune", "date": time.strftime("%Y-%m-%d %H:%M"), "version": version, "model": model, "for": use,
           "before": before.name if before else note_of(config).get("before"), "settings": digest(config), "results": [
               {"setting": r["title"], "text": result_text(r), "runs": {label: runs for (label, _), runs in zip(r["arms"], r["runs"])},
                **({"accuracy": r["price"], "answer": r["answer"]} if "answer" in r else {})} for r in results]}
    note_path(config).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def digest(config: Path) -> str:
    return hashlib.sha256(config.read_bytes()).hexdigest() if config.is_file() else ""


def undo(config: Path) -> str:
    """Puts the settings from before the last change back. The present file is kept under another name."""
    name = note_of(config).get("before")
    old = config.with_name(name) if isinstance(name, str) and name and name == Path(name).name else None
    if old is None or not old.is_file():
        raise TuneError(f"there is nothing to undo for {config}")
    if config.exists() and note_of(config).get("settings") != digest(config):
        raise TuneError(f"{config.name} was changed after the tune, so nothing is put back. The settings from before the tune are in {old.name}")
    aside = another(config)
    if config.exists():
        config.rename(aside)
    old.rename(config)
    note_path(config).unlink()
    return f"{config.name} is again what it was before the tune. The tuned settings are in {aside.name}."


# ---- the way through it

def pick_model(doc: dict, wanted: str | None) -> int:
    """The number of the entry; `wanted`: its alias or its file's name, or a path that ends in one of them."""
    entries = doc["models"]
    names = [{str(e.get("alias", "")), Path(e["model"]).name, Path(e["model"]).name.removesuffix(".basalt")} for e in entries]
    if wanted is None and len(entries) == 1:
        return 0
    found = [i for i, n in enumerate(names) if wanted and Path(wanted).name in n]
    if len(found) != 1:
        raise TuneError("name one of the models in the settings file: " + ", ".join(str(e.get("alias") or Path(e["model"]).name) for e in entries))
    return found[0]


def in_use(cards: list[dict]) -> str:
    """What other programs hold of these cards; empty: nothing that disturbs a measurement, or the driver does not say. Where it does not
    tell the memory of each program (Windows), that of the whole card counts, beyond what a desktop takes."""
    out = []
    for c in cards:
        found = vram.processes(c["index"])
        large = [(pid, n) for pid, n in found if n is not None and n >= HELD]
        out += [f"{memory(n)} of the {table.short_name(c)} by {vram.command(pid)}" for pid, n in large]
        if any(n is None for _, n in found) and (used := vram.used(c["index"])) >= DESKTOP:
            out.append(f"{memory(used)} of the {table.short_name(c)}")
    return ", ".join(out)


class Tuning:
    """One model of a settings file, and what there is to measure for it."""

    def __init__(self, engine_bin: str, config: Path, wanted: str | None = None, report: dict | None = None, full: bool = False):
        if not config.is_file():
            raise TuneError(f"there is no settings file {config}: tegel setup makes one, or name yours with --config")
        if wrong := problems(str(config), engine_bin):
            raise TuneError(f"{config.name}: " + "; ".join(e["message"] for e in wrong))
        self.engine_bin, self.config, self.doc, self.full = engine_bin, config, load_config_json(str(config)), full
        self.index = pick_model(self.doc, wanted)
        self.entry, self.shared = self.doc["models"][self.index], self.doc.get("engine", {})
        self.name = str(self.entry.get("alias") or Path(self.entry["model"]).name)
        if both := self.shared.keys() & {"gpu", "gpu-mode", "gpu-share", "mtp", "spec", "suffix-draft", "pool-workers", "ple-io", "kv-resident"}:
            raise TuneError(f"{config.name} sets {' and '.join(sorted(both))} for all models under \"engine\": move it to the model first")
        self.report = report or doctor_report(engine_bin)
        self.model = model_of(self.entry, config.absolute().parent)
        self.rounding = {o["title"]: o for o in (self.model or {}).get("rounding", [])}
        self.order = [*SETTINGS, *self.rounding]            # in which they are tried: what rounds more comes last, on the settings that won
        found = {title: self.choices(title) for title in self.order} if self.model else {}
        for title in ONLY_FULL & found.keys():
            if not full and not isinstance(found[title], str):
                found[title] = "only with --full, it takes several minutes"
        self.trials = {title: c for title, c in found.items() if not isinstance(c, str)}
        self.left_out = {title: c for title, c in found.items() if isinstance(c, str)}

    def choices(self, title: str, state: dict | None = None) -> Choices | str:
        folder = self.config.absolute().parent
        if title in self.rounding:
            return rounding(self.rounding[title], self.model, self.entry, self.shared, self.report, folder)
        return SETTINGS[title](self.model, self.entry, self.report, folder, state)

    def nothing(self) -> str:
        why = "; ".join(f"{title}: {text}" for title, text in self.left_out.items()) or "tune does not know this model family"
        return f"{self.name}: nothing is left to tune on this PC ({why})."

    def free_cards(self) -> None:
        """TuneError where another program holds memory of a card that would be measured, or a Tegel of this settings file could load its
        model again: it is left alone, and nothing is loaded."""
        server = self.doc.get("server") or {}
        host, port = server.get("host", "127.0.0.1"), server.get("port", 8080)
        host = "127.0.0.1" if host in ("0.0.0.0", "::", "localhost") else f"[{host}]" if ":" in host else host
        if "loaded" in (bench.get(f"http://{host}:{port}", "/health") or {}):
            raise TuneError(f"Tegel is running on port {port}: stop it, then start tune again")
        entries = [self.entry, *(e for c in self.trials.values() for _, e in c.others)]
        numbers = {i for e in entries for i in card_list(e)}
        if used := in_use([c for c in self.report["gpus"] if str(c["index"]) in numbers]):
            raise TuneError(f"The cards are in use: {used}. The numbers would be wrong, so nothing was measured. End that program, then start tune again")

    def show(self) -> None:
        """What a tune would do, before the question whether to. Why it leaves the other settings out stands there with --full."""
        self.free_cards()

        def listed(text: str, titles: list[str]) -> None:
            if titles:
                say(text)
            for title in titles:
                c = self.trials[title]
                say((title, "label"), ": " + (c.text or " or ".join([c.now, *(label for label, _ in c.others)])), indent=2, hang=4)
        exact, more = ([t for t in self.trials if (t in self.rounding) == which] for which in (False, True))
        listed(f"Tune measures on this PC what is faster for {self.name}:\n", exact)
        if self.full:
            for title, why in self.left_out.items():
                say((f"Not {title}: {why}", "secondary"), indent=2, hang=4)
        elif self.left_out:
            later = [title for title in self.left_out if title in ONLY_FULL and not isinstance(self.choices(title), str)]
            none = [title for title in self.left_out if title not in later]
            say((" ".join([*([f"Nothing to choose here: {', '.join(none)}."] if none else []), *([f"Only with --full: {', '.join(later)}."] if later else [])]),
                 "secondary"), indent=2, hang=4)
        listed(("\nIt also" if exact else f"For {self.name} tune") + " measures what rounds more and so changes the model's output a little. "
               "It asks before it turns any of these on:\n", more)
        say("\nIt starts the model again for each of them, "
            + ("one to four times, half a minute to some minutes each." if self.full else f"for about {LIMIT_S // 60} minutes at most.")
            + " The cards must stay free, so start no game and no other program that uses them. Ctrl+C stops it and changes nothing.")

    def plan(self, run: Tune, state: dict) -> None:
        """Says what the time is enough for, by the start that was just measured, and sets the limit: LIMIT_S, or what the first setting
        takes where that is more."""
        each = run.longest
        needs = [(title, 3 * len(c.others)) for title in self.order if title not in ONLY_FULL and not isinstance(c := self.choices(title, state), str)]
        if not needs:
            return
        run.limit = max(LIMIT_S, 1.1 * each * (1 + needs[0][1]))
        fits, left = [], run.limit / each - 1
        for title, starts in needs:                         # in the order in which they are tried
            if starts > left and fits:
                break
            fits.append(title)
            left -= starts
        rest = [title for title, _ in needs[len(fits):]]
        say(f"\nA start takes {each:.0f} s here, so {math.ceil(run.limit / 60)} minutes at most are enough for: {', '.join(fits)}."
            + (f" These follow only if time is left: {', '.join(rest)}. With --full all of them are measured." if rest else "") + "\n")

    def keeps(self, r: dict, allow: bool) -> bool:
        """Shows a faster choice that rounds more with its price, and asks. Nobody to ask: it is left off, unless `allow` said yes before."""
        option = self.rounding[r["title"]]
        # the table's own entry with that file; a file from a link has the family's rows but an id of its own
        tested = any(m["id"] == self.model["id"] and m["quant"] == option["file"] and option in m.get("rounding", ()) for m in table.load())
        other = "" if tested else f" That was measured with {option['file']}, not with this file."
        r["price"] = option["price"] + other
        say(offer_text(r, option["faster"], option["speeds"] == "reading"), indent=2)
        say(r["price"], indent=2)
        if allow:
            say("Turned on, as --allow-rounding says.\n", indent=2)
        elif not sys.stdin.isatty():
            say("Left off: it changes the output, and nobody is here to be asked. --allow-rounding turns it on.\n", indent=2)
        else:
            while (answer := ask("  Use it? Enter keeps the exact form. [y/N]   (? shows the figures)").lower()) not in ("", "y", "yes", "n", "no"):
                if answer == "?":
                    say(f"{option['file']}. {option['figures']}", indent=2)
            allow = answer[:1] == "y"
            print()
        r["answer"] = "yes" if allow else "no"
        return allow

    def run(self, use: str, allow: bool = False) -> None:
        """Measures, writes the settings if something is faster, and the note beside them. `allow`: what rounds more is kept without a question."""
        context = fit_of(self.model, self.entry, self.report, card_list(self.entry))["context"]
        run, results = Tune(self.engine_bin, self.config, use, math.inf, self.shared, context, self.full), []
        self.free_cards()                                   # it may be a while since show()
        print(flush=True)
        first = run.present("Now", "as it is", self.entry, 0)
        state = first["state"]
        for t in filter(None, first["turns"]):
            say(f"  A turn reads {t['prompt'] - t['kept']:,} new tokens after {t['kept']:,} kept ones and writes {t['written']:,}.")
        if not self.full:
            self.plan(run, state)
        for title in self.order:                            # all: what is kept for one decides what there is to try for the next
            if title in ONLY_FULL and (not self.full or use in ("chat", "stories")):        # nothing is kept there
                continue
            if isinstance(c := self.choices(title, state), str):
                continue
            now, others, further = (c.now, self.entry), list(c.others), False
            while others:
                other = others.pop(0)
                results.append(r := run.compare(title, now, other, self.rounding.get(title)))
                if title in self.rounding:                  # never by itself: the question follows the measuring
                    if r["pick"]:
                        r |= {"pick": 0, "offer": True}
                        run.last = now[1], r["runs"][0][-1]
                elif r["pick"]:
                    now, state = other, r["runs"][1][-1]["state"]
                    if title == "Layer cut":                # one step more this way, and none the other way
                        cut, before = split_of(state), split_of(r["runs"][0][-1]["state"])
                        others = [] if further else [c for c in [moved(now[1], cut, cut[0] - before[0])] if c]
                        further = True
                elif r["runs"][0]:
                    state = r["runs"][0][-1]["state"]
            self.entry = now[1]
        head("Measured on this PC")
        for r in results:
            if r.get("offer") and self.keeps(r, allow):
                r["pick"], option = 1, self.rounding[r["title"]]
                self.entry = self.entry | {option["flag"]: option["value"]}
            elif not r.get("offer"):
                say(result_text(r) + ".\n", indent=2)
        before = None
        if any(r["pick"] for r in results):
            models = [self.entry if i == self.index else e for i, e in enumerate(self.doc["models"])]
            before = write_config(self.config, {**self.doc, "models": models}, self.engine_bin)
        write_note(self.config, self.engine_bin, self.name, use, results, before)
        say(f"The new settings are in {self.config.name}, the old ones in {before.name}: tegel tune --undo puts them back." if before
            else f"{self.config.name} stays as it is.", f" The numbers are in {note_path(self.config).name}.")


def ask_use() -> str:
    print()
    for i, title in enumerate(USES.values(), 1):
        item(i, (title, "label"))
    print()
    return list(USES)[number("What do you use it for?", len(USES), len(USES) - 1)]


def tune(engine_bin: str, config: Path, wanted: str | None, use: str | None, full: bool, allow: bool = False) -> int:
    tuning = Tuning(engine_bin, config, wanted, full=full)
    if not tuning.trials:
        say(tuning.nothing())
        return 0
    if use is None and not sys.stdin.isatty():
        raise TuneError("say what the model is for: --for coding, chat, stories or mix")
    print()
    tuning.show()
    tuning.run(use or ask_use(), allow)
    return 0


def main(argv: list[str]) -> int:
    if problems := doctor.environment_problems():
        print("tegel tune: error: " + "\n".join(problems), file=sys.stderr)
        return 1
    from serve.config import parser_arguments
    ap = argparse.ArgumentParser(prog="tegel tune", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    for key, entry in flag_table.load()["tune"].items():
        ap.add_argument(f"--{key}", **parser_arguments(key, entry))
    a = ap.parse_args(argv)
    config = Path(a.started_in) / a.config if a.config else ROOT / "basalt_config.json"

    def ended(_signum, _frame):
        raise KeyboardInterrupt
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), ended)
    try:
        if a.undo:
            say(undo(config))
            return 0
        return tune(a.engine_bin, config, a.model, FOR.get(getattr(a, "for")), a.full, a.allow_rounding)
    except (TuneError, SetupError, bench.BenchError, ValueError, OSError) as e:
        print(f"\ntegel tune: error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. The settings are as they were.", flush=True)
        return 130


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
