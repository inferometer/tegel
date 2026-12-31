"""The guided setup against a small HTTP server, a stand-in for the program and one for the converter. No card, no network."""
import hashlib
import json
import os
import re
import socket
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from serve import setup as guided, setup_fetch, setup_models as table, setup_text as words
from serve.config_check import problems

ROOT = Path(__file__).resolve().parents[2]
posix = pytest.mark.skipif(os.name != "posix", reason="scripts stand in for programs")
DATA = [bytes(range(256)) * 4096, b"second" * 50000]


def card(index, name, arch, gib=8):
    return {"index": index, "name": name, "arch": arch, "vram_mib": gib * 1024}


def report(*cards, ram=64, free=50, usable=None):
    return {"gpus": list(cards), "usable_gpus": [c["index"] for c in cards] if usable is None else usable,
            "models": ["qwen4exp", "qwen35", "qwen35moe", "inkling2", "mistral5", "museglimmer", "nemotronh"],
            "expert_types": [["Q8_0", "Q4_K", "Q5_K", "Q6_K", "Q4_0", "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS",
                              "IQ4_NL", "Q2_0", "MXFP4"], ["NVFP4"]],
            "ram": {"total_mib": ram * 1024, "available_mib": int(free * 1024)}, "checks": [{"id": "driver", "status": "ok", "message": ""}]}


R3070, R2070, G1080, G1660 = (card(0, "RTX 3070", "8.6"), card(1, "RTX 2070 SUPER", "7.5"), card(0, "GTX 1080", "6.1"),
                              card(0, "GTX 1660 SUPER", "7.5", 6))


table_as_shipped = table.load               # the fixture `pc` puts another one in its place


def by_id_as_shipped(name):
    return next(m for m in table_as_shipped() if m["id"] == name)


def by_id(name):
    return next(m for m in table.load() if m["id"] == name)


# ---- the table

@pytest.mark.parametrize("model", table.load(), ids=lambda m: m["id"])
def test_a_model_of_the_table_is_what_its_page_says(model, tmp_path):
    page = (ROOT / model["doc"]).read_text(encoding="utf-8")
    if model["model"] == "qwen4":                           # its commands are in the README
        page += (ROOT / "README.md").read_text(encoding="utf-8")
    if model["model"] == "nemochonk":
        page = (ROOT / "docs/model-file/mistral5.md").read_text(encoding="utf-8")
    source = model["source"]
    assert source["repo"] in page and model["quant"].split(",")[0].split("-")[-1] in page
    for word in model["convert"]:
        assert word in page or word.lstrip("-").isdigit()
    assert re.fullmatch(r"[0-9a-f]{40}", source["revision"]) and table.runs(model, report(R3070))
    assert all(re.fullmatch(r"[0-9a-f]{64}", f["sha256"]) and f["bytes"] > 0 and not f["path"].startswith("/") for f in source["files"])
    assert model["pack"].endswith(".basalt") and model["pack-bytes"] < 1.25 * table.download_bytes(model)
    held = model["memory"]
    assert held["card"] + held["table"] + held["experts"] <= model["pack-bytes"] and held["mlp"] < held["card"] and bool(held["mlp"]) != bool(held["experts"])
    for cards in ([R3070], [R3070, R2070]):
        for preset in table.presets(model, report(*cards)):
            settings = {**preset["settings"], "port": 8080}
            fields = table.details(model, cards, settings)
            doc = table.changed(settings, fields, {f["key"]: f["value"] for f in fields if f["key"] != "ram-reserve-mib"})
            file = tmp_path / "c.json"
            file.write_text(json.dumps({"version": 2, "models": [{"model": "m.basalt", **{k: v for k, v in doc.items() if k != "port"}}]}))
            assert problems(str(file)) == []


# ---- which model fits

@pytest.mark.parametrize("name, vram, ram, longest", [("qwen4/UD-IQ4_XS", (2.7, 3.2), 21, 142336), ("flash-next/GSQ-RCO-IQ3_XXS", (4.5, 5.1), 45, 48128),
                                                      ("nemochonk/UD-Q4_K_XL", (5.6, 5.8), 50, None)])
def test_the_need_is_that_of_the_memory_page(name, vram, ram, longest):
    """The rows of docs/oldgpu/MEMORY.md, which the program's own start check has calculated."""
    model, gib = by_id(name), table.GIB
    row = f"{vram[0]} / {vram[1]} GiB | {f'{longest:,}' if longest else 'does not fit'} / "
    page = (ROOT / "docs/oldgpu/MEMORY.md").read_text(encoding="utf-8")
    assert row in page and f"| {ram} GiB |" in page
    assert [round(table.vram(model, [R3070], c) / gib, 1) for c in (8192, 32768)] == list(vram)
    if longest:
        assert table.vram(model, [R3070], longest) / gib == pytest.approx(5.5, abs=0.02)
    tight = {**R3070, "vram_mib": int((table.vram(model, [R3070], 8192) + table.DRIVER) / table.MIB) + 1}       # no room for experts beside the need: RAM holds all of them
    assert table.fit(model, report(tight), context=8192)["ram"] / gib == pytest.approx(ram, abs=1)


def test_a_history_the_card_cannot_hold_lies_in_ram():
    """As docs/oldgpu/LONG_CONTEXT.md has it for a card with 8 GB and fp16."""
    def at(name, context):
        return [round(n / table.GIB, 1) for n in table.placed(by_id(name), [R3070], context)]
    qwen4, flash = "qwen4/UD-IQ4_XS", "flash-next/GSQ-RCO-IQ3_XXS"
    assert at(qwen4, 131072) == [5.3, 0] and at(qwen4, 262144) == [3.4, 5.0] and at(flash, 131072)[1] == 3.0 and at(flash, 262144)[1] == 6.0
    assert at("muse/GSQ-RCO-IQ3_S", 262144)[1] == 0                                                 # its program keeps all of it on the card
    big = table.fit(by_id(qwen4), report(R3070, free=9), context=262144)
    assert (big["fit"], big["verdict"]) == (table.NO, "ram") and table.fit(by_id(qwen4), report(R3070, free=9))["fit"] == table.SLOW


def test_what_fits_and_what_does_not():
    def fit(name, rep, needed=0, free=10**12):
        f = table.fit(by_id(name), rep, needed, free)
        return f["fit"], words.takes(f), words.verdict(f)
    chat = "for a chat of 128K tokens"
    assert fit("qwen4/UD-IQ4_XS", report(R3070)) == (table.GOOD, "5.3 GB VRAM, 19 GB RAM", "Fits")
    assert fit("qwen4/UD-IQ4_XS", report(R3070, ram=15.5, free=13)) == (table.SLOW, "5.3 GB VRAM, 19 GB RAM", "Slower: 6.2 GB are read from the SSD")
    close = "This is close to the limit: the start will tell for certain"
    assert fit("muse/GSQ-RCO-IQ3_S", report(R3070)) == (table.POOR, "7.4 GB VRAM, 14 GB RAM", f"Very slow here. {close}")
    assert fit("muse/GSQ-RCO-IQ3_S", report(G1080))[2] == f"Very slow here: about 3 tok/s, measured on a GTX 1080. {close}"
    assert fit("muse/GSQ-RCO-IQ3_S", report(R3070, R2070)) == (table.SLOW, "15 GB VRAM, 7.8 GB RAM", "Slower: 1.3 GB run from RAM")
    assert fit("muse/GSQ-RCO-IQ3_S", report(card(0, "RTX 3090", "8.6", 24)))[0] == table.GOOD
    assert fit("muse/GSQ-RCO-IQ3_S", report(G1660)) == (table.NO, "", f"Does not fit: needs 7.2 GB VRAM {chat}, 5.4 GB of the card's 6 GB are usable")
    assert fit("inkling2/IQ4_NL", report(R3070))[2] == "Slower: a full chat leaves no room for experts on the card, so the CPU computes them"
    assert [fit("inkling2/IQ4_NL", report(*c))[0] for c in ((R3070, R2070), (G1660,))] == [table.GOOD, table.POOR]
    assert fit("muse/GSQ-RCO-IQ3_S", report(R3070, free=6)) == (table.NO, "", f"Does not fit: needs 15 GB RAM {chat}, 6.0 GB are free")
    assert fit("qwen4/UD-IQ4_XS", report(R3070), 70 * 10**9, 40 * 10**9) == (table.NO, "", "Does not fit: needs 70 GB of disk, 40 GB are free")


def test_a_model_that_runs_only_with_short_chats_is_offered_and_not_recommended():
    big, pc = by_id("qwen38-27b/UD-IQ3_XXS"), report(R3070)
    f = table.fit(big, pc)
    assert f["fit"] == table.POOR and table.preselected([(big, f)]) == (big, False)
    assert table.SHORTEST <= f["context"] < f["wanted"] == table.CONTEXT and f["context"] % table.STEP == 0
    assert table.fit(big, pc, context=f["context"])["fit"] != table.NO == table.fit(big, pc, context=f["context"] + table.STEP)["fit"]
    said = words.verdict(f)
    assert said.startswith(f"Not recommended: a chat of 128K tokens does not fit, {f['context'] >> 10}K does. Very slow here")
    presets = table.presets(big, pc)
    assert [p["id"] for p in presets] == ["recommended", "roomy"] and {p["settings"]["max-context"] for p in presets} == {f["context"]}
    assert presets[0]["title"] == "The longest chat that fits" and "vram-reserve-mib" not in presets[1]["settings"]
    advice = words.against("Qwen3.8-27B", f, table.whole(big, pc))
    assert f"only with chats of up to {f['context'] >> 10}K tokens" in advice and "GB of it run from RAM, and it writes very slowly." in advice
    assert table.fit(by_id("qwen38-27b/UD-Q3_K_XL"), report(G1660))["fit"] == table.NO                     # not even a short one


@pytest.mark.parametrize("context", [4096, table.SHORTEST, table.SHORTEST + 1])
def test_a_model_whose_own_longest_context_is_short_and_does_not_fit_is_refused(context):
    """Such a file can only come from a link or from the models folder: every model of the table has a longer one."""
    f = table.fit({**by_id("qwen38-27b/UD-IQ3_XXS"), "context": context}, report(G1660, free=3))
    assert (f["fit"], f["verdict"], f["context"]) == (table.NO, "ram", context)
    assert words.verdict(f).startswith("Does not fit: needs 13 GB RAM for a chat of ")


def test_qwen36_stands_behind_the_other_models_that_run_while_its_long_chats_are_untested(tmp_path):
    def rows(*cards, **more):
        s = guided.Setup("no-engine", tmp_path / "models", tmp_path / "c.json")
        s.report, s.state, s._disk_free = report(*cards, **more), "choose", lambda: 10**12
        return s.view()["models"]
    model = by_id("qwen36/UD-IQ3_XXS")
    assert model["unproven"] and model["pack"] == "Qwen3.6-35B-A3B-UD-IQ3_XXS.basalt" and table.download_bytes(model) == 13211155424
    assert table.runs(model, report(R3070)) and not table.runs(model, {**report(R3070), "models": ["qwen4exp", "qwen35"]})
    for cards, ram, free, fit, hosted in (((6,), 16, 13, table.SLOW, 10.1), ((8,), 16, 13, table.GOOD, 8.1), ((12,), 16, 13, table.GOOD, 4.1),
                                          ((16,), 16, 13, table.GOOD, 0.1), ((8, 8), 16, 13, table.GOOD, 1.9), ((24,), 16, 13, table.GOOD, 0)):
        f = table.fit(model, report(*(card(i, "RTX", "8.6", g) for i, g in enumerate(cards)), ram=ram, free=free))
        assert (f["fit"], f["context"], round(f["hosted"] / table.GIB, 1)) == (fit, table.CONTEXT, hosted), cards
    for cards, fit in (((R3070,), table.GOOD), ((G1080,), table.GOOD), ((R3070, R2070), table.GOOD), ((G1660,), table.SLOW)):
        shown = rows(*cards)
        at = [r["id"] for r in shown].index("qwen36")
        assert shown[at]["fit"] == fit and shown[at]["sizes"][0]["note"].endswith(model["note"]) and not shown[at]["sizes"][0]["recommended"]
        assert all(r["fit"] != table.NO for r in shown[:at]) and all(r["fit"] == table.NO for r in shown[at + 1:])
    assert any(r["fit"] in (table.SLOW, table.POOR) for r in rows(R3070)[:-1])       # it fits, and they stand before it all the same
    assert [r["fit"] for r in rows(G1660, ram=8, free=5)][-2:] == [table.NO, table.NO]                      # one that does not run is last as ever


def test_a_model_that_would_crawl_is_advised_against_with_one_that_fits(tmp_path):
    def rows(*cards):
        s = guided.Setup("no-engine", tmp_path / "models", tmp_path / "c.json")
        s.report, s.state, s._disk_free = report(*cards), "choose", lambda: 10**12
        view = s.view()
        return view["basis"], {m["name"]: m["sizes"][0] for m in view["models"]}
    basis, one = rows(G1080)
    muse = one["Muse Glimmer 1.5"]
    assert "both cards" not in basis and muse["fit"] == table.POOR and one["Qwen4-35B-A3B"]["ask"] == ""
    assert muse["ask"].endswith("writes very slowly, about 3 tok/s, measured on a GTX 1080. Qwen4-35B-A3B fits this PC.")
    basis, two = rows(R3070, R2070)
    assert basis.endswith("VRAM is that of both cards together.") and two["Muse Glimmer 1.5"]["fit"] == table.SLOW
    texts = [words.preset(p) for p in table.presets(by_id("qwen4/UD-IQ4_XS"), report(R3070, R2070))]
    assert [("over both cards" in t) for t in texts] == [True, False, False]


def test_a_dense_model_is_offered_with_the_chats_that_leave_all_of_it_on_the_cards():
    big, pc = by_id("qwen38-27b/UD-IQ3_XXS"), report(R3070, R2070)
    long, faster, _ = table.presets(big, pc)
    n = faster["settings"]["max-context"]
    assert (long["title"], faster["id"], faster["title"]) == ("Long chats", "whole", "Faster, shorter chats") and long["settings"]["max-context"] == table.CONTEXT
    assert table.WHOLE <= n and table.fit(big, pc, context=n)["hosted"] == 0 < table.fit(big, pc, context=n + table.STEP)["hosted"]
    assert words.preset(faster).startswith(f"Up to {n >> 10}K tokens, all of the model on the cards. ")
    assert f"With chats of up to {n >> 10}K tokens all of it is in VRAM" in words.against("Qwen3.8-27B", long["fit"], faster["fit"])
    assert table.whole(big, report(R3070)) is None and table.whole(by_id("qwen4/UD-IQ4_XS"), pc) is None
    assert table.whole(by_id("qwen38-27b/UD-Q3_K_XL"), pc) is None                                      # only with chats too short to be of use


def test_a_chat_counts_in_the_format_that_the_program_takes():
    pc = report(R3070)
    for name in ("qwen4/UD-IQ4_XS", "inkling2/IQ4_NL"):
        a, b = by_id(name), table.stored(by_id(name), {**pc, "kv": {by_id(name)["arch"]: "int8"}})
        chat = a["takes"].get("history-kib", a["takes"]["context-kib"])
        assert a["takes"]["context-kib"] - b["takes"]["context-kib"] == pytest.approx(chat * (1 - 66 / 128))
        assert table.stored(a, pc) is a and table.stored(a, {**pc, "kv": {a["arch"]: "new"}}) is a
    assert table.fit(by_id("inkling2/IQ4_NL"), {**pc, "kv": {"inkling2": "int8"}})["fit"] == table.GOOD


def test_ram_in_use_is_named():
    pc = {"cards": [], "ram_mib": 64 * 1024, "ram_free_mib": 8 * 1024, "disk_free_bytes": None}
    assert "Other programs use 56 GB of RAM" in words.pc(pc, "")[1] and len(words.pc({**pc, "ram_free_mib": 50 * 1024}, "")) == 1


def test_more_card_memory_takes_less_ram():
    def ram(*cards):
        return table.fit(by_id("flash-next/GSQ-RCO-IQ3_XXS"), report(*cards), 0, None)["ram"] / table.GIB
    small, big = card(0, "RTX 3070", "8.6"), card(0, "RTX 3090", "8.6", 24)
    assert ram(big) < ram(small, R2070) < ram(small) and ram(big) >= table.PROGRAM / table.GIB


def test_a_share_of_nothing_is_not_named():
    big = [card(i, "RTX 3090", "8.6", 24) for i in (0, 1)]
    held = table.fit(by_id("qwen4/Q8_0"), report(*big, ram=64, free=0.25))              # all experts on the cards, RAM short for the program itself
    assert held["fit"] == table.GOOD and held["near"] and words.verdict(held).startswith("Fits. This is close")
    for free in range(1, 160):
        for model, cards in (("qwen38-27b/UD-IQ3_XXS", [R3070, R2070]), ("qwen38-27b/UD-Q3_K_XL", [card(0, "RTX 3080", "8.6", 20)]),
                             ("muse/GSQ-RCO-IQ3_S", [R3070, R2070]), ("qwen4/UD-IQ1_S", [card(0, "RTX 3060", "8.6", 12)])):
            for context in (0, 8192, 36864):
                assert "Slower: 0.0 GB" not in words.verdict(table.fit(by_id(model), report(*cards, ram=64, free=free / 4), context=context))


def test_only_cards_this_program_runs_on_are_used():
    ada, tiny = card(2, "RTX 4090", "8.9", 24), card(1, "GTX 1650", "7.5", 1)
    qwen4 = by_id("qwen4/UD-IQ4_XS")
    assert table.usable_cards(report(G1080, card(1, "RTX 3060", "8.6", 12), ada, usable=[0])) == [G1080]
    assert table.cards_for(qwen4, report(R2070, R3070)) == [R3070, R2070]               # equal memory: the newest is the main card
    assert [c["index"] for c in table.cards_for(qwen4, report(R3070, card(3, "RTX 3060", "8.6", 12)))] == [3, 0]
    assert table.cards_for(qwen4, report(R3070, tiny)) == [R3070]
    volta = card(0, "TITAN V", "7.0", 12)                                               # only in a program built from source
    assert table.cards_for(qwen4, report(volta)) == [volta] and table.fit(qwen4, report(volta))["fit"] == table.GOOD


def test_what_the_program_does_not_run_is_not_offered():
    rep = report(R3070)
    assert not table.runs(by_id("muse/GSQ-RCO-IQ3_S"), {**rep, "models": ["qwen4exp"]})
    assert not table.runs(by_id("nemochonk/UD-Q4_K_XL"), {**rep, "expert_types": [["Q8_0"], ["NVFP4"]]})


def test_a_replaced_file_of_a_size_gets_a_pack_and_a_place_of_its_own():
    new, old = by_id("qwen4/UD-Q6_K"), "Qwen4-35B-A3B-UD-Q6_K.basalt"
    assert new["pack"] != old == table.pack_name(new["source"]["files"][0]["path"]) and all(f["to"] != f["path"] for f in new["source"]["files"])
    assert old not in {m["pack"] for m in table.load()}


def test_the_part_for_pictures_goes_with_every_size():
    sizes = [m for m in table.load() if m["model"] == "qwen4"]
    assert {m["pictures"]["source"]["revision"] for m in sizes} == {by_id("qwen4/UD-IQ4_XS")["source"]["revision"]}
    more = table.with_pictures(sizes[0])["memory"]
    assert more["table"] - sizes[0]["memory"]["table"] == 902822144 and more["card"] == sizes[0]["memory"]["card"]


def test_the_size_to_recommend():
    def pick(rep, name="qwen4", disk=10**12):
        sizes = [(m, table.fit(m, rep, 2 * table.download_bytes(m), disk)) for m in table.load() if m["model"] == name]
        entry, recommended = table.preselected(sizes)
        return (entry or {}).get("quant"), recommended
    assert pick(report(R3070)) == pick(report(R3070, ram=128, free=120)) == pick(report(R3070, ram=31, free=28)) == ("UD-IQ4_XS", True)     # never a larger one
    assert pick(report(R3070), disk=50 * 10**9) == ("UD-IQ1_S", False)                         # the only one the disk has room for
    assert pick(report(R3070, ram=7, free=5)) == ("UD-IQ3_XXS", False) and pick(report(R3070), disk=10**9) == (None, False)
    assert [table.bits(q) for q in ("UD-IQ1_S", "Q4_0, experts Q8_0", "GSQ-RCO-IQ3_XXS", "MXFP4", "Q8_0", "BF16", "model")] == [1, 4, 3, 4, 8, 99, 99]
    good, slow = {"fit": table.GOOD}, {"fit": table.SLOW}

    def of(**fits):
        entry, recommended = table.preselected([({"quant": q}, f) for q, f in fits.items()])
        return entry["quant"], recommended
    assert of(IQ2_S=good, IQ4_XS=good, Q4_K_M=good, Q5_K=good) == ("IQ4_XS", True)
    assert of(IQ2_S=good, Q3_K_S=good, Q3_K_M=good, Q4_K_M=slow) == ("Q3_K_S", True)
    assert of(IQ2_S=good, Q3_K_S=slow, Q4_K_M=slow) == ("Q3_K_S", False) and of(IQ1_S=good, IQ3_S={"fit": table.POOR}) == ("IQ3_S", False)
    assert of(IQ1_S=slow, IQ2_S=good, IQ3_S={"fit": table.NO}) == ("IQ2_S", False)
    assert of(Q6_K=good, Q8_0=good) == ("Q6_K", False) and of(Q4_K_M=slow, Q8_0=slow) == ("Q4_K_M", False)


def test_a_1_bit_file_is_not_taken_unasked_where_only_the_disk_is_short(tmp_path):
    def qwen4(disk, *cards, **more):
        s = guided.Setup("no-engine", tmp_path / "models", tmp_path / "c.json")
        s.report, s.state, s._disk_free = report(*cards, **more), "choose", lambda: disk
        rows = {m["name"]: m for m in s.view()["models"]}
        row = rows["Qwen4-35B-A3B"]
        return row["size"], next(s for s in row["sizes"] if s["id"] == row["size"])["ask"]
    size, ask = qwen4(49 * 10**9, R3070)
    assert size == "qwen4/UD-IQ1_S" and ask.startswith("Qwen4-35B-A3B UD-IQ1_S is clearly less accurate than the larger files. This PC can run a larger one, ")
    assert "GB of disk, and 49 GB are free." in ask and "Qwen4-35B-A3B fits this PC" not in ask and ask.endswith(" fits this PC.")
    assert qwen4(10**12, R3070) == ("qwen4/UD-IQ4_XS", "")


CLOSE = "This is close to the limit: the start will tell for certain"


@pytest.mark.parametrize("gib, ram, free, quant, recommended, verdict, resident", [
    ((6,), 16, 13, "UD-IQ3_XXS", False, f"Slower: 5.1 GB are read from the SSD. {CLOSE}", None),
    ((8,), 16, 13, "UD-IQ3_XXS", False, "Slower: 3.3 GB are read from the SSD", None),
    ((10,), 16, 13, "UD-IQ3_XXS", False, "Slower: 1.2 GB are read from the SSD", None),
    ((12,), 16, 13, "UD-IQ3_XXS", True, "Fits", None),
    ((16,), 16, 13, "UD-IQ4_XS", True, "Fits", None),
    ((8, 8), 16, 13, "UD-IQ4_XS", True, "Fits", None),
    ((6,), 24, 20.5, "UD-IQ3_XXS", True, "Fits", 20480),
    *[((gib,), 24, 20.5, "UD-IQ4_XS", True, "Fits", None) for gib in (8, 10, 12, 16)],
    *[((6,), ram, free, "UD-IQ4_XS", True, "Fits", 20480) for ram, free in ((32, 27), (48, 43), (64, 58))],
    *[((gib,), 32, 27, "UD-IQ4_XS", True, "Fits", None) for gib in (8, 10, 12, 16)]])
def test_the_size_of_qwen4_for_each_card_and_ram(gib, ram, free, quant, recommended, verdict, resident):
    rep = report(*(card(i, "RTX", "8.6", g) for i, g in enumerate(gib)), ram=ram, free=free)
    entry, rec = table.preselected([(m, table.fit(m, rep)) for m in table.load() if m["model"] == "qwen4"])
    first = table.presets(entry, rep)[0]
    assert (entry["quant"], rec, words.verdict(first["fit"]), first["settings"].get("kv-resident")) == (quant, recommended, verdict, resident)
    assert ("with the chat in RAM" in words.preset(first)) == bool(resident)


def test_a_chat_goes_to_ram_where_it_would_leave_no_experts_on_the_card():
    name, small = "qwen4/UD-IQ4_XS", report(G1660, ram=32, free=27)
    f = table.fit(by_id(name), small)
    assert (f["fit"], f["resident"]) == (table.GOOD, table.RESIDENT) and f["history"] == 131072 * 20 * 1024 and f["hosted"] < by_id(name)["memory"]["experts"]
    less = table.fit(by_id(name), report(G1660, ram=24, free=20.5))                                        # no RAM for both: the chat stays on the card
    assert (less["verdict"], less["history"]) == ("bare", 0) and "resident" not in less
    assert "resident" not in table.fit(by_id(name), report(R3070))
    inkling = table.fit(by_id("inkling2/IQ4_NL"), report(R3070))                                           # its program keeps all of it on the card
    assert inkling["verdict"] == "bare" and "resident" not in inkling
    offered = table.presets(by_id(name), small)
    assert [p["settings"].get("kv-resident") for p in offered if p["fit"].get("resident")] == [20480] * sum("resident" in p["fit"] for p in offered)
    left = table.confirmed(by_id(name), small, offered, {"recommended": {"fits": False, "context": 24576, "busy": 0}})
    assert "resident" not in left[0]["fit"] and "kv-resident" not in left[0]["settings"]                   # the shorter chat has room beside experts


def test_the_choices_of_the_settings():
    def of(name, *cards, **ram):
        return {p["id"]: {k: v for k, v in p["settings"].items() if k != "gpu"} for p in table.presets(by_id(name), report(*cards, **ram))}
    pause = {"idle-unload": 600}
    assert of("qwen4/UD-IQ4_XS", R3070) == {"recommended": {"max-context": 131072}, "longer": {"max-context": 262144},
                                            "roomy": {"max-context": 131072, "vram-reserve-mib": 1024, **pause}}
    assert of("nemotron/Q4_0, experts Q8_0", R3070)["longer"] == {"max-context": 262144}
    assert "longer" not in of("nemochonk/UD-Q4_K_XL", G1080) and "longer" not in of("qwen4/UD-IQ4_XS", R3070, free=20)       # no room for it
    assert of("nemochonk/UD-Q4_K_XL", R3070)["roomy"] == {"max-context": 131072, **pause}                   # the card has no GB to spare
    roomy = table.presets(by_id("qwen4/UD-IQ1_S"), report(G1660))[-1]
    assert roomy["fit"]["history"] and "with the chat in RAM" in words.preset(roomy)                       # its own fit, not the first one's
    small = {**by_id("qwen4/UD-IQ4_XS"), "context": 32768}                                                 # the model's own limit
    assert [p["settings"]["max-context"] for p in table.presets(small, report(R3070))] == [32768, 32768]
    texts = [words.preset(p) for p in table.presets(by_id("qwen4/UD-IQ4_XS"), report(R3070))]
    assert texts[0] == "A chat can have up to 128K tokens. 5.3 GB VRAM, 19 GB RAM" and "Keeps 1 GB of the card free" in texts[2]
    assert texts[1] == "A chat can have up to 256K tokens. 3.4 GB VRAM, 22 GB RAM, with the chat in RAM"


def test_what_the_drafter_is_recommended_for():
    model = by_id("qwen4/UD-IQ4_XS")
    for cards, on in (([R2070], "an RTX 2070 SUPER"), ([R3070], "an RTX 3070"), ([R3070, R2070], "an RTX 3070 with an RTX 2070 SUPER")):
        uses = words.uses(table.gains(model, cards))
        assert [u["drafts"] for u in uses] == [True] * 4 and uses[0]["text"].endswith("measured on " + on)
    uses = words.uses(table.gains(model, [G1080]))
    assert {u["id"]: u["drafts"] for u in uses} == {"code": True, "chat": True, "stories": False, "mix": True}
    assert next(u for u in uses if u["id"] == "stories")["text"] == "With the drafter 2 % slower, measured on a GTX 1080. So setup leaves it off"
    slower = {"on": "a card", "code": [3, 9], "chat": [-2, 3], "stories": [-5, -5]}
    assert [(u["drafts"], u["text"]) for u in words.uses(slower)[1:3]] == [
        (True, "With the drafter between 2 % slower and 3 % faster, measured on a card"),
        (False, "With the drafter 5 % slower, measured on a card. So setup leaves it off")]
    assert [u["drafts"] for u in words.uses(None)] == [True] * 4 and words.percent(32, 37) == "32 to 37 % faster"


def test_changes_are_checked():
    cards = [R3070, R2070]
    settings = {**table.presets(by_id("qwen4/UD-IQ4_XS"), report(*cards))[0]["settings"], "port": 8080}
    fields = table.details(by_id("qwen4/UD-IQ4_XS"), cards, settings)
    assert table.changed(settings, fields, {"gpu": "1", "vram-reserve-mib": 0}) == {"gpu": "1", "max-context": 131072, "port": 8080}
    for bad in ({"gpu": "7"}, {"max-context": "8k"}, {"max-context": 1}, {"port": 80}, {"model": "/etc/passwd"}, {"idle-unload": True}):
        with pytest.raises(ValueError):
            table.changed(settings, fields, bad)
    with pytest.raises(ValueError, match=r": 0,1 or 0 or 1$"):
        table.changed(settings, fields, {"gpu": "7"})


def test_several_chats_are_offered_where_the_runtime_writes_them_together():
    def fields(name, *cards):
        settings = {**table.presets(by_id(name), report(*cards))[0]["settings"], "port": 8080}
        return settings, table.details(by_id(name), cards, settings)
    assert not any(f["key"] == "max-running" for f in fields("muse/GSQ-RCO-IQ3_S", R3070)[1])
    qwen = next(f for f in fields("qwen4/UD-IQ4_XS", R3070)[1] if f["key"] == "max-running")
    assert (qwen["value"], qwen["max"]) == (1, 4) and "0.2 GB" in qwen["label"] and "measured on one 8 GB card" in qwen["label"]
    def label(*cards, **more):
        return next(f for f in table.details(by_id("qwen4/UD-IQ4_XS"), cards, {**fields("qwen4/UD-IQ4_XS", *cards)[0], **more}) if f["key"] == "max-running")["label"]
    assert "the drafter takes room" in label(R3070, mtp="d.basalt") and "the drafter takes room" not in label(R3070) + label(R3070, R2070, mtp="d.basalt")
    assert "chats" not in table.with_pictures(by_id("qwen4/UD-IQ4_XS"))   # its runtime reads pictures with one chat only
    settings, offered = fields("inkling2/IQ4_NL", R3070)
    field = next(f for f in offered if f["key"] == "max-running")
    assert (field["value"], field["max"]) == (1, 8) and "0.3 GB" in field["label"]
    assert "measured on one 8 GB card with eight chats" in field["label"] and "on two cards no more than four" in field["label"]
    nemo = next(f for f in fields("nemochonk/UD-Q4_K_XL", R3070, R2070)[1] if f["key"] == "max-running")   # a figure of one case says which
    assert nemo["max"] == 4 and "0.1 GB" in nemo["label"] and "measured on two 8 GB cards" in nemo["label"]
    assert "max-running" not in table.changed(settings, offered, {"max-running": 1})
    assert table.changed(settings, offered, {"max-running": 3})["max-running"] == 3
    with pytest.raises(ValueError):
        table.changed(settings, offered, {"max-running": 9})


def test_further_chats_count_as_card_memory():
    model, pc = by_id("inkling2/IQ4_NL"), report(R3070)
    settings = {**table.presets(model, pc)[0]["settings"], "max-context": 65536}
    needs = [table.vram({**model, "takes": {**model["takes"], "card-mib": 1230 + n * 308}}, [R3070], 65536) for n in (0, 3)]
    tight = {**R3070, "vram_mib": round(sum(needs) / 2 / table.MIB / (1 + table.NEAR)) + table.DRIVER // table.MIB}
    assert table.refused(model, report(tight), settings) is None
    assert table.refused(model, report(tight), {**settings, "max-running": 4})["verdict"] == "vram"


# ---- the download

class Hub(BaseHTTPRequestHandler):
    """Serves DATA as /repo/resolve/rev/N; `cut`: bytes after which a connection is dropped, once each."""
    def log_message(self, *_):
        pass

    def do_GET(self):
        s = self.server
        start = int((self.headers.get("Range") or "bytes=0-")[6:-1])
        s.asked.append((self.path, start, self.headers.get("User-Agent")))
        try:
            data = DATA[int(self.path.rsplit("/", 1)[1])]
        except (ValueError, IndexError):
            self.send_error(404)
            return
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(data) - start))
        self.end_headers()
        n = s.cut.pop(0) if s.cut else len(data)
        self.wfile.write(data[start:start + n])
        while s.hold and not s.closing:
            time.sleep(0.02)


@pytest.fixture
def hub(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    server.asked, server.cut, server.hold, server.closing = [], [], False, False
    Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(setup_fetch, "HUB", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(setup_fetch, "PAUSES_S", (0, 0))
    yield server
    server.closing = True
    server.shutdown()
    server.server_close()


def file_of(i, sha=None):
    return {"path": f"sub/{i}", "bytes": len(DATA[i]), "sha256": sha or hashlib.sha256(DATA[i]).hexdigest()}


def fetch(i, path, sha=None, stop=lambda: False, step=lambda n: None):
    f = file_of(i, sha)
    setup_fetch.fetch(setup_fetch.address({"repo": "a/b", "revision": "r"}, f), path, f["bytes"], f["sha256"], lambda on: None, step, stop)


def test_a_lost_connection_goes_on_where_it_stopped(hub, tmp_path):
    hub.cut = [300_000, 200_000]
    fetch(0, tmp_path / "x")
    assert (tmp_path / "x").read_bytes() == DATA[0] and not (tmp_path / "x.part").exists()
    assert [a[1] for a in hub.asked] == [0, 300_000, 500_000] and {a[2] for a in hub.asked} == {"tegel"}


def test_a_stopped_download_goes_on_the_next_time(hub, tmp_path):
    hub.cut, hub.hold = [300_000], True
    got = []
    with pytest.raises(setup_fetch.Stopped):
        fetch(0, tmp_path / "x", stop=lambda: sum(got) > 0, step=got.append)
    have = (tmp_path / "x.part").stat().st_size
    hub.hold = False
    fetch(0, tmp_path / "x")
    assert 0 < have == hub.asked[-1][1] and (tmp_path / "x").read_bytes() == DATA[0]


def test_a_damaged_file_never_gets_its_name(hub, tmp_path):
    with pytest.raises(setup_fetch.FetchError, match="checksum"):
        fetch(0, tmp_path / "x", sha="0" * 64)
    assert list(tmp_path.iterdir()) == []


def test_a_file_that_is_there_is_checked_not_downloaded(hub, tmp_path):
    (tmp_path / "x").write_bytes(DATA[0])
    fetch(0, tmp_path / "x")
    assert hub.asked == []
    (tmp_path / "x").write_bytes(DATA[0][:-1] + b"?")
    with pytest.raises(setup_fetch.FetchError, match="another file"):
        fetch(0, tmp_path / "x")
    assert (tmp_path / "x").exists()


def test_no_answer_and_no_such_file(hub, tmp_path, monkeypatch):
    with pytest.raises(setup_fetch.FetchError, match="404"):
        setup_fetch.fetch(setup_fetch.HUB + "/none", tmp_path / "x", 5, "0", lambda on: None, lambda n: None, lambda: False)
    monkeypatch.setattr(setup_fetch, "HUB", "http://127.0.0.1:9")
    with pytest.raises(setup_fetch.FetchError, match="cannot be reached"):
        fetch(0, tmp_path / "x")


# ---- the whole way

ENGINE = """#!{python}
import json, sys
if "--list-flags" in sys.argv:
    print({flags!r})
elif sys.argv[1] == "doctor":
    print(open({report!r}).read())
elif sys.argv[1:3] == ["--serve", "--gpu-plan"]:
    import plans
    print(json.dumps({{"memory": plans.answer(dict(zip(sys.argv[3::2], sys.argv[4::2])))}}))
elif sys.argv[1] == "serve":
    import http.server
    port = json.load(open(sys.argv[3]))["server"]["port"]
    if port == 9:
        sys.exit("no such card")

    class Health(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b'{{"loaded": true}}')
    http.server.HTTPServer(("127.0.0.1", port), Health).serve_forever()
"""
CONVERTER = """import sys, time, pathlib
a = sys.argv[1:]
with open({log!r}, "a") as f:
    print(a[0], pathlib.Path(a[1]).name, file=f)
if "--verify" in a:
    if pathlib.Path({slow!r}).exists():
        time.sleep(60)
    print("verify: 1 problems" if pathlib.Path({bad!r}).exists() else "verify: OK"); sys.exit(pathlib.Path({bad!r}).exists())
out = pathlib.Path(a[a.index("--out") + 1])
part = out.with_name(f".{{out.name}}.ab.partial")
part.write_bytes(b"p" * 10)
if pathlib.Path({wait!r}).exists():
    time.sleep(60)
if "--gguf" not in a:                           # a drafter as a pack of its own, from its folder
    part.write_bytes((pathlib.Path(a[a.index("--drafter") + 1]) / "0").read_bytes()); part.rename(out); sys.exit()
src = pathlib.Path(a[a.index("--gguf") + 1])
part.write_bytes(src.read_bytes() + pathlib.Path(a[a.index("--drafter") + 1]).read_bytes()); part.rename(out)
"""


@pytest.fixture
def pc(hub, tmp_path, monkeypatch):
    from serve.config import ENGINE_FLAGS
    from serve.util import vram
    monkeypatch.setattr(vram, "processes", lambda index: [])        # not those of the PC that the tests run on
    (tmp_path / "report").write_text(json.dumps(report(R3070, free=25)))
    engine = tmp_path / "tegel"
    engine.write_text(ENGINE.format(python=sys.executable, report=str(tmp_path / "report"), flags="\n".join("--" + k for k in ENGINE_FLAGS)))
    engine.chmod(0o755)
    (tmp_path / "convert.py").write_text(CONVERTER.format(bad=str(tmp_path / "bad"), **{k: str(tmp_path / k) for k in ("wait", "slow", "log")}))
    monkeypatch.setattr(guided, "CONVERTER", tmp_path / "convert.py")
    model = {**by_id("qwen4/UD-IQ4_XS"), "pack": "p.basalt", "pack-bytes": 1000, "convert": [],
             "source": {"repo": "a/b", "revision": "r", "files": [file_of(0), {**file_of(1), "role": "drafter"}]}}
    del model["drafter"], model["disk"], model["pictures"]      # the tests that need them put them back
    monkeypatch.setattr(table, "load", lambda: [model])
    monkeypatch.setattr(guided, "SPARE", 0)
    s = guided.Setup(str(engine), tmp_path / "models", tmp_path / "basalt_config.json")
    yield s
    s.cancel()


@pytest.fixture
def drafts(pc, monkeypatch):
    """The setup with a model that has a drafter in a file of its own."""
    files = [{**file_of(0), "to": "D/0"}, {**file_of(1), "to": "D/1"}]
    measured = [{"on": "a card", "cards": 1, "code": [10, 20], "chat": [5, 5], "stories": [-3, -1]}]
    monkeypatch.setitem(table.load()[0], "drafter", {"pack": "d.basalt", "pack-bytes": 1000, "convert": [], "on": {"mtp": "d.basalt"}, "off": {},
                                                     "source": {"repo": "a/d", "revision": "r", "licence": "mit", "files": files}, "measured": measured})
    monkeypatch.setattr(guided.setup_packs, "whole", lambda path: path.read_bytes() == DATA[0])
    pc.check()
    arrive(pc, "choose")
    pc.begin("qwen4/UD-IQ4_XS")
    return pc


def free():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def arrive(s, state):
    assert s.wait(600)                          # only so that a step that hangs ends some day: a slow or frozen PC is no failure
    view = s.view()
    assert view["state"] == state, view["error"]
    return view


@posix
def test_from_the_check_to_the_settings(pc, tmp_path):
    pc.check()
    view = arrive(pc, "choose")
    assert view["pc"]["cards"] == [{"name": "RTX 3070", "vram_mib": 8192, "usable": True}] and view["models"][0]["size"] == "qwen4/UD-IQ4_XS"
    pc.begin("qwen4/UD-IQ4_XS")
    view = arrive(pc, "settings")
    json.dumps(view)
    assert (tmp_path / "models/p.basalt").read_bytes() == DATA[0] + DATA[1]
    assert [re.search(r"/(\d) \(", line)[1] for line in view["can_delete"]] == ["0", "1"]
    pc.delete_sources()
    assert sorted(p.name for p in (tmp_path / "models").iterdir()) == [".setup.lock", "p.basalt"]
    pc.save("longer", {"max-context": 65536, "port": 9000})
    written = json.loads((tmp_path / "basalt_config.json").read_text())
    assert 2048 < written["models"][0].pop("ram-reserve-mib") <= 64 * 1024 // 10            # 25 of 64 GB free: what the model leaves, a tenth at most
    assert written == {"version": 2, "models": [{"model": "models/p.basalt", "alias": "qwen4-35b-a3b", "gpu": "0", "max-context": 65536}],
                       "server": {"port": 9000}}
    assert pc.view()["state"] == "ready" and pc.launch_command()[1:5] == ["serve", "--config", str(tmp_path / "basalt_config.json"), "--python"]


@posix
def test_a_drafter_is_downloaded_and_set_where_it_is_wanted(drafts, tmp_path):
    pc, folder = drafts, tmp_path / "models"
    view = pc.view()
    json.dumps(view)
    assert view["state"] == "use" and not folder.exists() and [u["drafts"] for u in view["uses"]] == [True, True, False, True]
    assert view["uses"][0]["text"] == "With the drafter 10 to 20 % faster, measured on a card"
    assert view["drafter"]["text"].endswith("a/d on Hugging Face. Licence: mit") and "Hugging Face" not in words.drafter(None)["text"]
    (without, _), (with_it, _) = view["downloads"]
    assert without.startswith("Downloads 1 MB and makes a file of") and with_it.startswith("Downloads 3 MB and makes files of")
    for bad in (("poems", True), ("", False), ("code", True, True)):
        with pytest.raises(guided.SetupError):
            pc.answer(*bad)
    pc.answer("stories", False)
    assert pc.use == "stories"
    arrive(pc, "settings")
    assert not (folder / "d.basalt").exists() and not (folder / "D").exists() and "mtp" not in pc.changed("recommended", {})
    with pytest.raises(guided.SetupError):
        pc.answer("code", True)                                             # the question is answered: only a new choice asks it again
    pc.back()
    pc.begin("qwen4/UD-IQ4_XS")                                              # the model is there now: only its drafter is still to come
    assert pc.view()["downloads"][0][0] == "" and "1 MB" in pc.view()["downloads"][1][0]
    assert "download of its own" in pc.view()["drafter"]["text"]
    pc.answer("code", True)
    assert [line.split(" ")[0] for line in arrive(pc, "settings")["can_delete"]] == ["D/0", "D/1"]
    assert (folder / "d.basalt").read_bytes() == DATA[0]
    pc.delete_sources()
    assert sorted(p.name for p in folder.iterdir()) == [".setup.lock", "d.basalt", "p.basalt", "sub"]
    pc.save("recommended")
    assert json.loads(pc.config.read_text())["models"][0]["mtp"] == "models/d.basalt"
    again = another(pc)
    assert [m["id"] for m in again.view()["models"] if m["installed"]] == ["qwen4/UD-IQ4_XS"]         # the drafter is no model
    again.begin("qwen4/UD-IQ4_XS")
    text = arrive(again, "use")["drafter"]["text"]
    assert text.endswith("The drafter is on this PC already.") and "Hugging Face" not in text


@posix
def test_a_drafter_that_is_damaged_is_made_again(drafts, tmp_path, monkeypatch):
    monkeypatch.setattr(guided.setup_packs, "whole", lambda path: False)
    drafts.answer("mix", True)
    assert "is not what the downloaded files say" in arrive(drafts, "failed")["error"] and not (tmp_path / "models/d.basalt").exists()
    monkeypatch.setattr(guided.setup_packs, "whole", lambda path: True)
    drafts.retry()                                                          # with the same answer, and the model is not made again
    arrive(drafts, "settings")
    assert drafts.changed("recommended", {})["mtp"] == "models/d.basalt" and (tmp_path / "log").read_text().count("p.basalt") == 2


@posix
def test_a_settings_file_is_not_replaced_without_a_yes(pc, tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "models/p.basalt").write_bytes(b"ready")
    (tmp_path / "basalt_config.json").write_text("mine")
    pc.check()
    arrive(pc, "choose")
    pc.begin("qwen4/UD-IQ4_XS")
    assert arrive(pc, "settings")["can_delete"] == []                       # nothing was compared in this run
    with pytest.raises(guided.SetupError):
        pc.delete_sources()
    with pytest.raises(guided.ConfigExists):
        pc.save("recommended")
    assert (tmp_path / "basalt_config.json").read_text() == "mine"
    pc.save("recommended", existing="replace")
    assert (tmp_path / "basalt_config-2.json").read_text() == "mine"
    assert sorted(p.name for p in tmp_path.glob("*.new")) == []


@posix
def test_a_pack_that_is_there_comes_first(pc, tmp_path, monkeypatch):
    flash = {**next(m for m in table_as_shipped() if m["id"] == "flash-next/GSQ-RCO-IQ3_XXS"), "pack": "q.basalt"}
    monkeypatch.setattr(table, "load", lambda known=[*table.load(), flash]: known)
    (tmp_path / "models").mkdir()
    (tmp_path / "models/q.basalt").write_bytes(b"ready")
    pc.check()
    rows = arrive(pc, "choose")["models"]
    assert [(m["id"], m["installed"]) for m in rows] == [("flash-next/GSQ-RCO-IQ3_XXS", True), ("qwen4", False)]    # and not a second time below
    pc.begin(rows[0]["size"])
    arrive(pc, "use")
    pc.answer("mix", False)
    arrive(pc, "settings")
    pc.back()
    (tmp_path / "models/q.basalt").unlink()
    assert not any(m["installed"] for m in pc.view()["models"])


def test_a_size_that_is_there_is_not_listed_among_the_others(pc, tmp_path, monkeypatch):
    sizes = [{**m, "pack": f"{m['quant']}.basalt"} for m in table_as_shipped() if m["model"] == "qwen4"]
    monkeypatch.setattr(table, "load", lambda: sizes)
    (tmp_path / "models").mkdir()
    (tmp_path / "models/UD-IQ4_XS.basalt").write_bytes(b"ready")
    monkeypatch.setattr(pc, "_disk_free", lambda: 10**12)
    pc.check()
    here, others = arrive(pc, "choose")["models"]
    assert here["installed"] and [s["id"] for s in here["sizes"]] == ["qwen4/UD-IQ4_XS"]
    assert others["name"] == "Another size of " + here["name"] and not others["installed"]
    assert "qwen4/UD-IQ4_XS" not in [s["id"] for s in others["sizes"]] and len(others["sizes"]) == len(sizes) - 1
    assert others["size"] in [s["id"] for s in others["sizes"]]                         # one of them is chosen, but the one to recommend is here
    assert not any(s["recommended"] or s["installed"] for s in others["sizes"])
    (tmp_path / "models/UD-IQ4_XS.basalt").rename(tmp_path / "models/UD-IQ3_XXS.basalt")
    here, others = pc.view()["models"]
    assert here["size"] == "qwen4/UD-IQ3_XXS" and [s["id"] for s in others["sizes"] if s["recommended"]] == ["qwen4/UD-IQ4_XS"] == [others["size"]]


def test_packs_that_fit_equally_stand_in_the_order_of_the_table(pc, tmp_path, monkeypatch):
    names = {"qwen4/UD-IQ1_S": "z1", "qwen4/UD-IQ3_XXS": "z2", "qwen4/UD-IQ4_XS": "z3", "nemochonk/UD-Q4_K_XL": "a"}
    entries = [{**m, "pack": names[m["id"]] + ".basalt"} for m in table_as_shipped() if m["id"] in names]
    monkeypatch.setattr(table, "load", lambda: entries)
    (tmp_path / "models").mkdir()
    for name in names.values():
        (tmp_path / f"models/{name}.basalt").write_bytes(b"ready")
    pc.check()
    arrive(pc, "choose")
    here = [m for m in pc.view()["models"] if m["installed"]]
    assert len(here) == 4 and here[0]["id"] == "qwen4/UD-IQ4_XS"                          # what Enter takes, and not the first by file name
    order = [("good", "slow", "poor", "no").index(m["fit"]) * 10 + (m["name"] != here[0]["name"]) for m in here]
    assert order == sorted(order)


def test_the_command_for_later_is_short(tmp_path):
    def command(engine, config):
        return guided.Setup(str(engine), tmp_path, config)._later()
    assert command(ROOT / "bin/tegel", ROOT / "basalt_config.json") == (
        "basalt_config.json", str(ROOT), [os.path.join("bin", "tegel"), "serve", "--config", "basalt_config.json"])
    assert command(ROOT / "bin/tegel", tmp_path / "c.json")[2][3] == str(tmp_path / "c.json")
    if os.name == "posix":
        assert words.later("a b.json", "/x", ["bin/tegel", "--config", "a b.json"])["command"] == "bin/tegel --config 'a b.json'"


@posix
def test_a_chat_that_lies_in_ram_is_in_the_settings_file(pc, tmp_path):
    (tmp_path / "report").write_text(json.dumps(report(G1660, ram=32, free=27)))
    (tmp_path / "models").mkdir()
    (tmp_path / "models/p.basalt").write_bytes(b"ready")
    pc.check()
    arrive(pc, "choose")
    pc.begin("qwen4/UD-IQ4_XS")
    arrive(pc, "settings")
    pc.save("recommended")
    entry = json.loads((tmp_path / "basalt_config.json").read_text())["models"][0]
    assert (entry["max-context"], entry["kv-resident"]) == (131072, 20480)


@posix
def test_a_size_says_what_else_to_know_of_it(pc, monkeypatch):
    monkeypatch.setitem(table.load()[0], "note", by_id_as_shipped("qwen4/UD-IQ1_S")["note"])
    pc.check()
    row = arrive(pc, "choose")["models"][0]
    for m in (row, row["sizes"][0]):
        assert (m["verdict"], m["note"]) == ("Fits", "Clearly less accurate, for PCs where nothing larger starts")
    assert words.warning({"near": True, "fit": "good"}, "x") == "This is close to the limit: the start will tell for certain. x"


@posix
def test_a_full_disk_is_named_and_the_way_to_another_one(pc, monkeypatch):
    small, large = table.load()[0], {**table.load()[0], "id": "nemo/1", "model": "nemo", "pack": "l.basalt", "pack-bytes": 10**9}
    monkeypatch.setattr(table, "load", lambda: [small, large])
    pc.check()
    assert arrive(pc, "choose")["other_disk"] == ""
    monkeypatch.setattr(pc, "_disk_free", lambda: 10**8)                                 # room for one of the two
    view = pc.view()
    assert view["names"]["no_room"] == "Not enough free disk" and str(pc.models_dir) in view["other_disk"] and "--models-dir FOLDER" in view["other_disk"]
    assert [(m["id"], bool(m["size"])) for m in view["models"]] == [("qwen4", True), ("nemo", False)]
    assert view["models"][1]["disk_short"] and view["models"][1]["why"].startswith("needs 1.0 GB of disk, 100 MB are free")
    with pytest.raises(guided.SetupError, match="setup --models-dir"):
        pc._refuse(large)
    pc.web = True                                                                        # the page's command opens the page again
    assert "setup --web --models-dir FOLDER" in pc.view()["other_disk"]
    with pytest.raises(guided.SetupError, match="setup --web --models-dir"):
        pc._refuse(large)
    monkeypatch.setattr(pc, "_disk_free", lambda: 0)
    assert not any(m["size"] for m in pc.view()["models"])
    pc.report["gpus"][0]["vram_mib"] = 1024                                              # the card is too small as well: not the disk's fault
    assert not any(m["disk_short"] for m in pc.view()["models"]) and pc.view()["other_disk"] == ""
    dense = by_id_as_shipped("qwen38-27b/UD-IQ3_XXS")                                     # fits with shorter chats: only the disk is in the way
    assert table.fit(dense, report(R3070), 10**10, 10**12)["verdict"] == "short" and table.fit(dense, report(R3070), 10**10, 10**9)["verdict"] == "disk"


@posix
def test_settings_the_program_refuses_are_not_written(pc, tmp_path, monkeypatch):
    monkeypatch.setitem(table.load()[0], "drafter", {"on": {}, "off": {"no-such-flag": 1}})
    (tmp_path / "models").mkdir()
    (tmp_path / "models/p.basalt").write_bytes(b"ready")
    pc.check()
    arrive(pc, "choose")
    pc.begin("qwen4/UD-IQ4_XS")
    pc.answer("mix", False)
    arrive(pc, "settings")
    with pytest.raises(guided.SetupError, match="no-such-flag"):
        pc.save("recommended")
    assert not (tmp_path / "basalt_config.json").exists()


@posix
def test_a_stopped_conversion_leaves_nothing_unfinished(pc, tmp_path):
    (tmp_path / "wait").touch()
    pc.check()
    arrive(pc, "choose")
    pc.begin("qwen4/UD-IQ4_XS")
    end = time.monotonic() + 20
    while not list((tmp_path / "models").glob(".p.basalt.*")) and time.monotonic() < end:
        time.sleep(0.05)
    other = guided.Setup(pc.engine_bin, pc.models_dir, pc.config)            # a second setup on the same folder
    other.check()
    arrive(other, "choose")
    other.begin("qwen4/UD-IQ4_XS")
    assert "Another setup" in arrive(other, "failed")["error"]
    pc.cancel()
    assert pc.view()["state"] == "choose" and pc.view()["leftovers"] == []
    assert not (tmp_path / "models/p.basalt").exists()


@posix
def test_a_pack_that_differs_is_deleted_and_its_sources_stay(pc, tmp_path):
    (tmp_path / "bad").touch()
    pc.check()
    arrive(pc, "choose")
    pc.begin("qwen4/UD-IQ4_XS")
    assert "try again" in arrive(pc, "failed")["error"]
    assert not list((tmp_path / "models").glob("*.basalt*")) and (tmp_path / "models/sub/0").exists()
    again = another(pc)
    assert not any(m["installed"] for m in again.view()["models"])
    with pytest.raises(guided.SetupError):
        pc.delete_sources()
    (tmp_path / "bad").unlink()
    pc.retry()
    arrive(pc, "settings")


def another(s):
    """The setup, started once more."""
    again = guided.Setup(s.engine_bin, s.models_dir, s.config)
    again.check()
    arrive(again, "choose")
    return again


@pytest.fixture
def stopped(pc, tmp_path):
    """The setup, stopped while it compared the pack."""
    (tmp_path / "slow").touch()
    pc.check()
    arrive(pc, "choose")
    pc.begin("qwen4/UD-IQ4_XS")
    while pc.busy() and "--verify" not in ((tmp_path / "log").read_text() if (tmp_path / "log").exists() else ""):
        time.sleep(0.05)
    pc.cancel()
    assert pc.wait(600) and pc.view()["state"] == "choose"
    (tmp_path / "slow").unlink()
    return pc


@posix
def test_a_pack_is_compared_before_it_gets_its_name(stopped, tmp_path):
    folder = tmp_path / "models"
    assert [p.name for p in folder.glob("*.basalt*")] == ["p.basalt.unchecked"]
    again = another(stopped)
    view = again.view()
    assert view["models"][0]["installed"] and "not yet compared" in view["models"][0]["about"] and view["leftovers"] == []
    again.begin(view["models"][0]["size"])
    assert arrive(again, "settings")["can_delete"] and [p.name for p in folder.glob("*.basalt*")] == ["p.basalt"]
    assert (tmp_path / "log").read_text().split() == ["--out", "p.basalt.unchecked"] + 2 * ["--verify", "p.basalt.unchecked"]    # one conversion
    assert another(again).view()["models"][0]["about"] == "p.basalt"


@posix
def test_a_pack_that_cannot_be_compared_is_not_offered(stopped, hub, tmp_path):
    (tmp_path / "models/sub/0").unlink()
    again = another(stopped)
    view = again.view()
    assert not any(m["installed"] or s["installed"] for m in view["models"] for s in m["sizes"])
    assert "p.basalt.unchecked" in view["leftovers"][0]
    again.begin("qwen4/UD-IQ4_XS")                                          # downloaded once more, it is compared and not made again
    arrive(again, "settings")
    assert (tmp_path / "models/p.basalt").exists() and (tmp_path / "log").read_text().count("--out") == 1


@posix
def test_a_pc_without_a_card_is_told_so(pc, tmp_path):
    (tmp_path / "report").write_text(json.dumps({**report(), "checks": [{"id": "gpu", "status": "fail", "message": "no card"}]}))
    pc.check()
    assert arrive(pc, "failed")["error"] == "No card" and "models" not in pc.view()
    with pytest.raises(guided.SetupError):
        pc.begin("qwen4/UD-IQ4_XS")


@posix
def test_the_server_starts_below_the_setup_and_ends_with_it(pc, tmp_path, monkeypatch):
    (tmp_path / "models").mkdir()
    (tmp_path / "models/p.basalt").write_bytes(b"ready")
    pc.check()
    arrive(pc, "choose")
    pc.begin("qwen4/UD-IQ4_XS")
    arrive(pc, "settings")
    with pytest.raises(guided.SetupError):
        pc.start()                                                          # nothing is saved yet
    pc.save("recommended", {"port": free()})
    pc.start()
    assert arrive(pc, "running")["url"].endswith(str(pc.port)) and pc.server.poll() is None
    pc.close()
    assert pc.server.poll() is not None


@posix
def test_a_server_that_ends_says_why_and_the_settings_come_back(pc, tmp_path, monkeypatch):
    (tmp_path / "models").mkdir()
    (tmp_path / "models/p.basalt").write_bytes(b"ready")
    pc.check()
    arrive(pc, "choose")
    pc.begin("qwen4/UD-IQ4_XS")
    arrive(pc, "settings")
    pc.save("recommended", {"port": free()})
    doc = json.loads(pc.config.read_text())
    pc.config.write_text(json.dumps({**doc, "server": {"port": 9}}))
    pc.start()
    assert "no such card" in arrive(pc, "failed")["error"]
    pc.back()
    assert pc.view()["state"] == "settings"


def test_the_reserve_of_ram_is_what_the_model_leaves_up_to_a_tenth():
    def of(rep, name="qwen4/UD-IQ4_XS"):
        f = table.fit(by_id(name), rep)
        return f, table.ram_reserve(rep, f), words.rest({"fit": f, "ram-left": table.ram_reserve(rep, f)})
    f, leave, text = of(report(R3070))                                    # 64 GB, 50 free, 19 needed: a tenth of the machine
    assert (f["verdict"], leave) == ("fits", 64 * 1024 // 10) and "stay for other programs" not in text
    f, leave, text = of(report(R3070, free=25))                           # 64 GB, 25 free: still a tenth beyond the need
    assert (f["verdict"], leave) == ("fits", 64 * 1024 // 10) and "stay for other programs" not in text
    f, leave, text = of(report(R3070, free=22))                           # 22 free: what the model and the program's 2 GiB leave
    assert f["verdict"] == "fits" and 4096 < leave < 64 * 1024 // 10 and leave == (f["ram_free"] - f["ram"]) // table.MIB + 2048
    f, leave, text = of(report(R3070, ram=32, free=19))                   # 32 GB where it just fits: no expert goes to the SSD for a reserve
    assert (f["verdict"], leave) == ("fits", 2048) and text.endswith("About 2 GB of RAM stay for other programs")
    f, leave, text = of(report(R3070, ram=15.5, free=13))                 # too little RAM: the program's own 2 GiB
    assert (f["verdict"], leave) == ("ssd", 2048)
    assert table.ram_reserve({}, {"ram_free": 0}) == 2048                 # a fit without a sum of RAM
