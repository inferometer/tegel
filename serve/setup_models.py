"""The model table of the guided setup (data/setup-models.toml): which models and sizes this program runs, what memory each takes on this
PC, and the settings each choice stands for. Pure functions over the table and the report of `tegel doctor --json`.

An entry is one size of a model with everything it shares with the others; `model` in it is the id of the model."""
from __future__ import annotations

import bisect
import functools
import re
import tomllib
from pathlib import Path

from serve import ROOT

PATH = ROOT / "data" / "setup-models.toml"
GIB, MIB = 1 << 30, 1 << 20
# How a size fits this PC. `slow` runs, with a part of it outside the memory it should lie in; `poor` runs only with shorter chats than
# CONTEXT or very slowly, and is offered with advice against it.
GOOD, SLOW, POOR, NO = "good", "slow", "poor", "no"
SHORT_TITLE = "The longest chat that fits"
TITLES = {"short": SHORT_TITLE, "crawl": "Long chats"}                # of the first choice of settings, where it is not simply recommended
DRIVER = 600 * MIB                          # of each card, taken by the driver and a desktop
PROGRAM = 4 * GIB                           # free RAM beside what a model holds: 2 GiB the program takes, 2 it leaves free (--ram-reserve-mib)
PINNED = 1 + 1 / 36                         # the driver's list of page-locked RAM (pin_tracking_bytes)
MAPPED = 1 / 512                            # the card's table of it (pin_mapping_bytes)
NEAR = 0.05                                 # with less than this part of the memory left, setup's sum is not certain
MOST = 1 / 3                                # of a dense model: with more of it in RAM it writes very slowly
TRIFLE = 0.05 * GIB                         # bytes outside the memory they should lie in that count as none: the texts would call them 0.0 GB
BARE = 0.02                                 # a card that holds less of the experts than this holds none that matter
CONTEXT, LONGER = 128 << 10, 256 << 10      # the tokens a chat can have: what every choice is judged by and offers, and the longer choice
CONTEXT_MIN = 2048                          # what a person can type
# bytes of a stored value: the 8-bit formats have a 16-bit scale for 64 values, and one that is not listed counts as fp16
KV_BYTES = {"fp16": 2.0, "int8": 1 + 2 / 64, "fp8": 1 + 2 / 64}
WHOLE = 36 << 10                            # the shortest longest chat for which a dense model is offered to lie wholly in VRAM
SHORTEST, STEP = 8 << 10, 4 << 10           # the shortest longest chat that is offered at all, and the steps in which it is looked for
RESIDENT = 20480                            # tokens of a history in RAM that stay on the card (KV streaming's smallest window)
CLASS, LEAST = 4, 3                         # bits: no file above or below these classes is recommended


@functools.cache
def load(path: Path = PATH) -> list[dict]:
    with open(path, "rb") as f:
        return [_entry(model, size) for model in tomllib.load(f)["models"] for size in model["sizes"]]


def _entry(model: dict, size: dict) -> dict:
    out = {k: v for k, v in (model | size).items() if k not in ("sizes", "files", "repo", "revision", "licence")}
    source = _source(model | size)
    if "files" in (drafter := out.get("drafter", {})):
        out["drafter"] = {**drafter, "source": _source(drafter), "on": {"mtp": drafter["pack"]}, "off": {}}
    if pictures := out.get("pictures"):
        out["pictures"] = {**pictures, "source": _source(model | pictures)}
    return {"pack": pack_name(source["files"][0]["path"]), **out, "id": f"{model['id']}/{size['quant']}", "model": model["id"], "source": source}


def _source(entry: dict) -> dict:
    return {k: v for k, v in entry.items() if k in ("repo", "revision", "licence", "files")}


def pack_name(path: str) -> str:
    """The pack's name after the first GGUF file it is made from."""
    return re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", path.rsplit("/", 1)[-1]) + ".basalt"


def asks(model: dict) -> bool:
    """Whether there is something to ask about the model before it is downloaded."""
    return "drafter" in model or "pictures" in model


def with_pictures(model: dict) -> dict:
    """The entry with the part for pictures in it, which waits in RAM. The models that have one read pictures with one chat only."""
    held = model["memory"]
    return {**{k: v for k, v in model.items() if k != "chats"}, "memory": {**held, "table": held["table"] + download_bytes(model["pictures"])}}


def bits(quant: str) -> int:
    """The class of a quant by its name: 4 for IQ4_XS, Q4_K_M and MXFP4. A name that tells nothing counts as a large one."""
    m = re.search(r"(?:Q|FP)(\d)", quant, re.I)
    return int(m[1]) if m else 99


def preselected(sizes: list[tuple[dict, dict]]) -> tuple[dict | None, bool]:
    """The size to preselect and whether to recommend it, of (entry, what fit() says) from the smallest to the largest. Recommended is a
    4-bit file, the smallest of them, else a 3-bit one that fits. Larger files write slower and are the person's own choice. Where nothing
    can be recommended: the smallest that runs, with long chats if one does. A file under 3 bits loses too much: it is preselected only
    where no larger one runs."""
    if small := [m for m, f in sizes if f["fit"] == GOOD and LEAST <= bits(m["quant"]) <= CLASS]:
        return max(small, key=lambda m: bits(m["quant"])), True         # the first of the highest class
    order = [(m, f) for tiny in (False, True) for how in (GOOD, SLOW, POOR) for m, f in sizes if f["fit"] == how and (bits(m["quant"]) < LEAST) == tiny]
    return order[0][0] if order else None, False


def runs(model: dict, report: dict) -> bool:
    """Whether this program has the model's architecture and reads its experts, as doctor says."""
    return model["arch"] in report["models"] and not experts_refused(model["expert-types"], report["expert_types"])


def experts_refused(types: list[list[str]], groups: list[list[str]]) -> str:
    """What the program does not read of the experts, by doctor's `expert_types`; empty when it reads all."""
    for gate, up, down in types:
        if not any({gate, up, down} <= set(g) for g in groups):
            return "Tegel does not read experts in " + " with ".join(dict.fromkeys((gate, up, down)))
    return ""


def short_name(card: dict) -> str:
    return re.sub(r"^(NVIDIA )?(GeForce )?", "", card.get("name") or "unknown card")


def usable_cards(report: dict) -> list[dict]:
    """The cards this program runs on, the one with the most memory first (of equal ones the newest): it becomes the main card."""
    usable = report.get("usable_gpus") or []
    cards = [c for c in report.get("gpus") or [] if c.get("index") in usable]
    return sorted(cards, key=lambda c: (-round((c.get("vram_mib") or 0) / 1024), -float(c["arch"]), c["index"]))


def ram_reserve(report: dict, f: dict) -> int:
    """--ram-reserve-mib as setup writes it for the settings with the fit `f`, in MiB: the free RAM that the model and the program do not
    need, a tenth of the machine's RAM at most and the program's own 2 GiB at least. So a desktop keeps a tenth where everything fits with
    room, and where it just fits no expert goes to the SSD for the sake of a reserve."""
    if "ram" not in f:
        return 2048
    left = (f["ram_free"] - f["ram"]) // MIB + 2048         # PROGRAM has counted 2 GiB of it as left free
    return int(max(2048, min(((report.get("ram") or {}).get("total_mib") or 0) // 10, left)))


def free_vram(card: dict) -> int:
    return max(0, (card.get("vram_mib") or 0) * MIB - DRIVER)


def cards_for(model: dict, report: dict) -> list[dict]:
    """The cards this model would use here: the main card, and a second one where the model takes two and that one has room for a part of it."""
    main, *others = usable_cards(report)
    if "two-cards" not in model or not others:
        return [main]
    own = (model["takes"]["card-mib"] + model["takes"]["lent-mib"]) * MIB if "takes" in model else 0
    return [main, others[0]] if free_vram(others[0]) > own else [main]


def download_bytes(model: dict) -> int:
    return sum(f["bytes"] for f in model["source"]["files"])


def context_of(model: dict) -> int:
    return min(CONTEXT, model.get("context", CONTEXT))


def vram(model: dict, cards: list[dict], context: int) -> float:
    """Card memory for all that the model does not have to keep there, of a mixture of experts without any expert."""
    takes, held = model["takes"], model["memory"]
    return held["card"] + context * takes["context-kib"] * 1024 + len(cards) * takes["card-mib"] * MIB + held["experts"] * MAPPED


def stored(model: dict, report: dict) -> dict:
    """The entry with a chat in the format that the program takes for this model by itself, as doctor says; the table has the sizes for fp16."""
    part = KV_BYTES.get((report.get("kv") or {}).get(model.get("arch")), 2.0) / 2
    if part == 1 or "takes" not in model:
        return model
    takes = model["takes"]
    chat = takes.get("history-kib", takes["context-kib"])
    less = {k: takes[k] - chat * (1 - part) for k in ("context-kib", "history-kib") if k in takes}
    return {**model, "takes": {**takes, **less}}


def placed(model: dict, cards: list[dict], context: int, spare: int = 0, move: bool = False) -> tuple[float, float]:
    """Card memory as vram() has it, and the RAM of a history that the program keeps there: by itself where the cards cannot hold it, else
    where `move` asks for it (kv-resident). `spare`: bytes of each card to be left free."""
    need, history = vram(model, cards, context), model["takes"].get("history-kib", 0) * 1024
    if not history or context <= RESIDENT or not move and need <= sum(map(free_vram, cards)) - spare * len(cards):
        return need, 0
    return need - (context - RESIDENT) * history, context * history


def fit(model: dict, report: dict, disk_needed: int = 0, disk_free: int | None = None, context: int = 0, keep: int = 0) -> dict:
    """fits() of the recommended context, or of `context`. Where the recommended one does not fit, but a shorter one does: that of the longest
    that does, as POOR, with the `wanted` context and with what is `slower` at it (a verdict, or None)."""
    def at(tokens):
        return fits(model, report, disk_needed, disk_free, tokens, keep)
    out = at(context or context_of(model))
    if context or out["verdict"] not in ("vram", "ram"):
        return out
    steps = range(SHORTEST, out["context"], STEP)
    if not steps:                                                                   # the model's own longest context is no longer than that
        return out
    fitting = bisect.bisect_left(steps, True, key=lambda n: at(n)["fit"] == NO)
    if not fitting:
        return first if (first := at(steps[0]))["verdict"] == "disk" else out       # a shorter one would fit, but for the disk
    f = at(steps[fitting - 1])
    return shortened(f, out["context"])


def shortened(f: dict, wanted: int) -> dict:
    return {**f, "fit": POOR, "verdict": "short", "near": False, "wanted": wanted, "slower": f["verdict"] if f["fit"] != GOOD else None}


def whole(model: dict, report: dict) -> dict | None:
    """fits() of the longest context with which none of a dense model runs from RAM, where that is long enough to be of use."""
    if "memory" not in model or model["memory"]["experts"]:
        return None
    out = None
    for tokens in range(WHOLE, context_of(model), STEP):
        if (f := fits(model, report, 0, None, tokens, 0))["fit"] != GOOD or f["hosted"]:
            break
        out = f
    return out


def fits(model: dict, report: dict, disk_needed: int, disk_free: int | None, context: int, keep: int) -> dict:
    """What the size takes on this PC with `context` tokens (else the recommended ones), in bytes, and how that fits: {"fit", "verdict",
    "vram", "ram", "over", ...}. `over` is what lies outside the memory it should lie in, `hosted` what the CPU has a part in.
    `near`: close to what the program refuses. `disk_needed`: bytes still to be written, `keep`: bytes of each card to be left free. Too
    little RAM for the experts is never a no: the others are read from the SSD. `resident`: the tokens of a chat that stay on the card when
    the settings have to send the rest to RAM, where a full chat would leave no experts on the card and RAM has room for both."""
    out = _fits(model, report, disk_needed, disk_free, context, keep)
    if out["verdict"] == "bare" and not out["history"] and (moved := _fits(model, report, disk_needed, disk_free, context, keep, True))["fit"] == GOOD:
        return moved | {"resident": RESIDENT}
    return out


def _fits(model: dict, report: dict, disk_needed: int, disk_free: int | None, context: int, keep: int, move: bool = False) -> dict:
    cards, ram_free = cards_for(model, report), ((report.get("ram") or {}).get("available_mib") or 0) * MIB
    room = sum(map(free_vram, cards)) - keep * len(cards)
    model = stored(model, report)
    out = {"disk": disk_needed, "disk_free": disk_free, "ram_free": ram_free, "over": 0, "vram_free": room, "context": context,
           "cards": [round((c.get("vram_mib") or 0) / 1024) for c in cards]}

    def answer(how, verdict, **more):
        if disk_free is not None and disk_needed > disk_free and how != NO:
            how, verdict = NO, "disk"
        return {**out, **more, "fit": how, "verdict": verdict}
    if "memory" not in model:                               # a file behind a link, before its header is read: all it can take
        total = download_bytes(model) + PROGRAM
        return answer(*((SLOW, "together") if total > room + ram_free else (GOOD, "fits")), total=total, free=room + ram_free)
    held = model["memory"]
    need, history = placed(model, cards, context, keep, move)
    if held["experts"]:
        spare = room - need - len(cards) * model["takes"]["lent-mib"] * MIB     # card memory that spares RAM the experts in it
        outside = max(0, held["experts"] - max(0, spare))
    else:
        outside = max(0, need - room)                       # a dense model's MLPs that run from RAM
    hosted = outside
    if outside < TRIFLE:
        need, outside = need if held["experts"] else need - outside, 0
    fixed = history * PINNED + held["table"] + PROGRAM
    out |= {"vram": need, "ram": outside * PINNED + fixed, "history": history, "hosted": hosted,
            "near": need - held["mlp"] > (1 - NEAR) * room or bool(history) and fixed > (1 - NEAR) * ram_free}
    short = out["ram"] - ram_free
    out["near"] |= not outside and short >= GIB             # nothing to read from the SSD, but the program itself needs more than is free
    if need - held["mlp"] > room:
        return answer(NO, "vram", vram=need - held["mlp"])
    if history and fixed > ram_free:                        # the program does not start then
        return answer(NO, "ram", ram=fixed)
    if held["experts"]:
        if outside and short >= GIB:
            return answer(SLOW, "ssd", over=min(short, outside))
        return answer(SLOW, "bare") if spare < BARE * held["experts"] else answer(GOOD, "fits")
    if outside and short > 0:
        return answer(NO, "ram")
    if outside:
        most = outside > MOST * held["card"]
        return answer(POOR if most else SLOW, "crawl" if most else "mlp", over=outside, vram=need - outside, speed=speed(model, cards))
    return answer(GOOD, "fits")


def speed(model: dict, cards: list[dict]) -> dict | None:
    """What the size was measured to write on cards like these: an entry of its `speed`."""
    return next((s for s in model.get("speed", []) if s["cards"] == len(cards) and cards[0]["arch"] in s["arch"]
                 and s["vram-gib"] == round((cards[0].get("vram_mib") or 0) / 1024)), None)


def presets(model: dict, report: dict) -> list[dict]:
    """The choices of the settings step, the recommended first: {"id", "title", "settings"} and the numbers its text needs."""
    cards, first = cards_for(model, report), fit(model, report)
    context = first["context"]
    base = {"gpu": ",".join(str(c["index"]) for c in cards)}
    if len(cards) > 1:
        base["gpu-mode"] = model["two-cards"]
    base["max-context"] = context
    out = [{"id": "recommended", "title": TITLES.get(first["verdict"], "Recommended"), "settings": base, "fit": first}]
    if first["verdict"] != "short" and model.get("context", 0) >= LONGER and ((longer := fit(model, report, context=LONGER))["fit"] in (GOOD, out[0]["fit"]["fit"])
                                                       or longer["verdict"] == "bare"):
        out.append({"id": "longer", "title": "Longer context", "settings": {**base, "max-context": LONGER}, "fit": longer})
    if first["fit"] != GOOD and (faster := whole(model, report)):
        out.insert(1, {"id": "whole", "title": "Faster, shorter chats", "settings": {**base, "max-context": faster["context"]}, "fit": faster})
    roomy = fit(model, report, context=context, keep=GIB)
    spare = roomy["fit"] != NO                              # else only the pause frees memory
    out.append({"id": "roomy", "title": "Leave room for other programs", "spare": spare, "fit": roomy if spare else out[0]["fit"],
                "settings": {**base, **({"vram-reserve-mib": 1024} if spare else {}), "idle-unload": 600}})
    return [{**p, "settings": resident(p["settings"], p["fit"])} for p in out]


def resident(settings: dict, f: dict) -> dict:
    """The settings with the part of a chat that `f`, their fit, leaves on the card, if it sends the rest to RAM."""
    rest = {k: v for k, v in settings.items() if k != "kv-resident"}
    return {**rest, "kv-resident": f["resident"]} if "resident" in f else rest


def confirmed(model: dict, report: dict, offered: list[dict], answers: dict[str, dict]) -> list[dict]:
    """The presets as the program's dry run left them. `answers`: setup_plan.ask() by preset. One that it refuses goes; the recommended one
    gets the longest context that starts, if there is one worth it."""
    out = []
    for p in offered:
        a = answers.get(p["id"])
        if a and a["fits"]:
            p = {**p, "fit": {**p["fit"], "near": False}, "busy": a["busy"]}
        elif a and p["id"] != "recommended":
            continue
        elif a:
            if (context := a["context"] // STEP * STEP) < SHORTEST:
                return []
            f = shortened(fit(model, report, context=context), p["fit"].get("wanted", p["fit"]["context"]))
            p = {**p, "title": SHORT_TITLE, "settings": resident({**p["settings"], "max-context": context}, f), "fit": f, "busy": a["busy"]}
        out.append(p)
    return out


def gains(model: dict, cards: list[dict]) -> dict:
    """What the drafter was measured to change on cards like these, or on others: an entry of `measured`."""
    known = model["drafter"]["measured"]
    alike = [m for m in known if m["cards"] == len(cards) and cards[0]["arch"] in m.get("arch", [cards[0]["arch"]])]
    return (alike or known)[0]


def refused(model: dict, report: dict, settings: dict) -> dict | None:
    """fits() of a person's own settings, where it says no by more than the part that it may be wrong by."""
    some = {**report, "usable_gpus": [int(i) for i in settings["gpu"].split(",")]}
    if (more := settings.get("max-running", 1) - 1) and "chats" in model:
        model = {**model, "takes": {**model["takes"], "card-mib": model["takes"]["card-mib"] + more * model["chats"]["card-mib"]}}
    f = fits(model, some, 0, None, settings["max-context"], 0)
    over = {"vram": (f["vram"], f["vram_free"]), "ram": (f.get("ram", 0), f["ram_free"])}.get(f["verdict"])
    return f if over and over[0] > (1 + NEAR) * over[1] else None


def details(model: dict, cards: list[dict], settings: dict) -> list[dict]:
    """What a person who tunes can change, with its present value: {"key", "label", "value", "choices" or "min" and "max"}."""
    out = [{"key": "max-context", "label": "Longest chat, in tokens", "value": settings["max-context"], "min": CONTEXT_MIN,
            "max": max(model.get("context", 0), settings["max-context"])}]
    if len(cards) > 1:
        choices = [settings["gpu"], *(str(c["index"]) for c in cards)]
        out.append({"key": "gpu", "label": "Cards (" + ", ".join(f"{c['index']}: {short_name(c)}" for c in cards) + ")",
                    "value": settings["gpu"], "choices": list(dict.fromkeys(choices))})
    if chats := model.get("chats"):
        each = f"each further one takes about {chats['card-mib'] / 1024:.1f} GB of card memory" + (f", measured {chats['measured']}" if "measured" in chats else "")
        if "drafter" in chats and "mtp" in settings and len(cards) == 1 and (cards[0].get("vram_mib") or 0) < 10240:
            each += "; " + chats["drafter"]
        out.append({"key": "max-running", "label": f"Chats that write at the same time ({each})", "value": settings.get("max-running", 1),
                    "min": 1, "max": chats["most"]})
    out += [{"key": "vram-reserve-mib", "label": "Card memory left free, in MiB (0: the model's own choice)",
             "value": settings.get("vram-reserve-mib", 0), "min": 0, "max": 8192},
            {"key": "ram-reserve-mib", "label": "RAM left free, in MiB", "value": settings.get("ram-reserve-mib", 2048), "min": 1024, "max": 65536},
            {"key": "idle-unload", "label": "Unload the model after so many seconds without a question (0: never)",
             "value": settings.get("idle-unload", 0), "min": 0, "max": 86400},
            {"key": "port", "label": "Port of the server", "value": settings["port"], "min": 1024, "max": 65535}]
    return out


def changed(settings: dict, fields: list[dict], changes: dict) -> dict:
    """`settings` with a person's changes, each checked against its field. ValueError names the one that is wrong."""
    out, known = dict(settings), {f["key"]: f for f in fields}
    for key, value in changes.items():
        field = known.get(key)
        if field is None:
            raise ValueError(f"{key} cannot be changed here")
        if "choices" in field:
            if value not in field["choices"]:
                raise ValueError(f"{field['label']}: {' or '.join(field['choices'])}")
        elif not isinstance(value, int) or isinstance(value, bool) or not field["min"] <= value <= field["max"]:
            raise ValueError(f"{field['label']}: a whole number from {field['min']:,} to {field['max']:,}")
        out[key] = value
    if "," not in out["gpu"]:
        out.pop("gpu-mode", None)
    return {k: v for k, v in out.items() if v != {"vram-reserve-mib": 0, "idle-unload": 0, "max-running": 1}.get(k)}
