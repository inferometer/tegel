"""Set Tegel up by questions: check this PC, choose a model, download and convert it, choose the settings, start the server.

    tegel setup [--models-dir DIR] [--config FILE] [--web]

An answer in [brackets] is what Enter alone gives. Ctrl+C stops at any time; an unfinished download goes on the next time."""
from __future__ import annotations

import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from serve import ROOT, doctor, setup_text as words
from serve.util.console import RESET, color_on, palette

FITS = {"good": "ok", "slow": "warn", "poor": "warn", "no": "warn"}     # the colour of a verdict
BAR = 24


def paint(text: str, role: str | None) -> str:
    return palette()[role] + text + RESET if role and color_on() else text


def columns() -> int:
    return min(shutil.get_terminal_size().columns, 110) - 1


def say(*parts: str | tuple[str, str], indent: int = 0, hang: int | None = None) -> None:
    """Prints the parts, each a text or (text, colour), as one text wrapped at words. `hang`: where its further lines begin."""
    out, col, space = " " * indent, indent, ""
    fresh = True                            # nothing stands on this line yet
    for part in parts:
        text, role = (part, None) if isinstance(part, str) else part
        for word in re.findall(r"\n|[^\S\n]+|\S+", text):
            if word == "\n":
                out, col, space, fresh = out + "\n" + " " * indent, indent, "", True
            elif word.isspace():
                space += word
            else:
                if not fresh and col + len(space) + len(word) > columns():
                    col = indent if hang is None else hang
                    out, space = out + "\n" + " " * col, ""
                out, col, space, fresh = out + space + paint(word, role), col + len(space) + len(word), "", False
    print(out.rstrip(" "), flush=True)


def head(text: str, role: str = "accent") -> None:
    say("\n", (text, role), "\n")


def ask(question: str) -> str:
    print(paint(question, "label") + " ", end="", flush=True)
    answer = sys.stdin.readline()
    if not answer:                          # the terminal is gone: nobody answers any more
        raise KeyboardInterrupt
    return answer.strip()


def yes(question: str, default: bool) -> bool:
    while True:
        answer = ask(f"{question} [{'Y/n' if default else 'y/N'}]").lower()
        if answer in ("", "y", "yes", "n", "no"):
            return default if not answer else answer[0] == "y"


def number(question: str, count: int, default: int = 0) -> int:
    while True:
        answer = ask(f"{question} [{default + 1}]") or str(default + 1)
        if answer.isdecimal() and 1 <= int(answer) <= count:
            return int(answer) - 1
        say(f"A number from 1 to {count}, please.")


def bar(p: dict) -> str:
    """The numbers of a running step, with a bar where its end is known."""
    if not p["total"]:
        return "  " + p["numbers"]
    full = BAR * p["done"] // p["total"]
    numbers = p["numbers"][:columns() - BAR - 6]
    return "  " + paint("[", "dim") + paint("=" * full, "accent") + " " * (BAR - full) + paint("] ", "dim") + numbers


def follow(setup) -> dict:
    """Shows the running step until it has ended; what there is to show then."""
    live, said, shown = sys.stdout.isatty(), 0.0, ""

    def ended(well: bool) -> None:              # the line of its numbers goes, and "done" stands behind its name
        print("\r\x1b[K\x1b[A\r\x1b[K" + shown + ("  " + paint("done", "ok") if well else ""), flush=True)
    while not setup.wait(0.2):
        p = setup.view().get("progress")
        if p is None:
            continue
        if live:
            if (text := p["text"][:columns() - 8]) != shown:
                if shown:
                    ended(True)
                shown = text
                print(shown)
            print("\r\x1b[K" + bar(p), end="", flush=True)
        elif p["text"] != shown or time.monotonic() - said >= 10:
            shown, said = p["text"], time.monotonic()
            print(f"{shown}, {p['numbers']}", flush=True)
    view = setup.view()
    if live and shown:
        ended(view["error"] is None)
    return view


def fits(m: dict) -> list[str | tuple[str, str]]:
    """How a model or a size fits, and behind it what else to know of it."""
    return [(m["verdict"], FITS[m["fit"]]), *([". ", (m["note"], "warn")] if m["note"] else [])]


def show_pc(view: dict) -> None:
    for line in view["pc"]["lines"]:
        say(line, indent=2)
    for note in view["notes"]:
        say(("Note: ", "warn"), note, indent=2)


def item(i: int, *parts: str | tuple[str, str]) -> None:
    say((f"{i:>2}", "accent"), "  ", *parts, indent=1, hang=5)


def choose_model(view: dict) -> dict | None:
    """The chosen size of a model; None: it comes from a link."""
    can, poor, cannot = ([m for m in view["models"] if (m["fit"] if m["fit"] in ("poor", "no") else "") == how] for how in ("", "poor", "no"))
    here = sum(m["installed"] for m in can)

    def model(i: int, m: dict) -> None:
        item(i, (m["name"], "label"), ("  " + m["about"], "secondary"))
        say(f"{m['title']}: {m['takes']}. ", *fits(m), "\n" if m not in poor[-1:] else "", indent=5)
    head(view["heading"])
    say((view["basis"], "secondary"), "\n")
    if view["other_disk"]:
        say(("Note: ", "warn"), view["other_disk"], "\n")
    for i, m in enumerate(can, 1):
        if here and i in (1, here + 1):
            say((view["names"]["here"] if i == 1 else "To download", "label"), "\n")
        model(i, m)
    item(len(can) + 1, (view["link"]["title"], "label"))
    if poor:
        head(view["names"]["poor"], "label")
        for i, m in enumerate(poor, len(can) + 2):
            model(i, m)
    for name, short in (("no_room", True), ("not_here", False)):
        for i, m in enumerate(m for m in cannot if m["disk_short"] == short):
            if not i:
                head(view["names"][name], "label")
            say((m["name"], "label"), f"  {m['title']}: ", (m["why"], "warn"), indent=5)
    for left in view["leftovers"]:
        say("\n", ("Note: ", "warn"), left)
    print()
    rows = [*can, None, *poor]                                 # None: the link
    chosen = rows[number("Model", len(rows), next((i for i, m in enumerate(rows) if m and m["id"] == view["found"]), 0))]
    if chosen is None:
        return None
    return chosen["sizes"][0] if chosen["installed"] else choose_size(chosen)


def choose_size(m: dict) -> dict:
    """Shows the sizes as a table; asks where there is a choice."""
    can = [s for s in m["sizes"] if s["fit"] != "no"]
    say("\n", (m["name"], "accent"), "\n", (f"{m['page']}\n{m['licence_text']}", "secondary"), "\n")
    def takes(s: dict) -> str:                          # the numbers of the two memories below each other
        vram, _, ram = s["takes"].partition(", ")
        return f"{vram:>11}, {ram:>10}" if ram else s["takes"]
    rows = [("Size", "Download", "Takes"), *((s["title"], s["size"].removesuffix(" to download"), takes(s)) for s in m["sizes"])]
    wide = [max(len(r[i]) for r in rows) for i in range(3)]
    lines = [f"{a:<{wide[0]}}  {b:>{wide[1]}}  {c:<{wide[2]}}  " for a, b, c in rows]
    hang = min(5 + len(lines[0]), columns() - 30)
    say((lines[0], "secondary"), indent=5)
    for s, line in zip(m["sizes"], lines[1:]):
        mark = f"{can.index(s) + 1:>2}" if s in can else " -"
        say((mark, "accent"), "  " + line, *fits(s), (", recommended" if s["recommended"] else "", "secondary"), indent=1, hang=hang)
    print()
    if len(can) == 1:
        return can[0]
    return can[number("Size", len(can), next(i for i, s in enumerate(can) if s["id"] == m["size"]))]


def taken(text: str) -> bool:
    say("\n" + text)
    return yes("Set it up all the same?", False)


def agreed(text: str) -> bool:
    say("\n" + text)
    return yes("Start the download?", True)


def answer_use(setup, view: dict) -> None:
    """What the model is for, whether it uses its drafter and reads pictures, and the yes to what is still to be downloaded."""
    use, drafts, pictures = "mix", False, False
    head(view["heading"])
    if drafter := view.get("drafter"):
        uses = view["uses"]
        say(drafter["text"] + "\n")
        for i, u in enumerate(uses, 1):
            item(i, (u["title"], "label"), ("  " + u["text"], "secondary"))
        print()
        chosen = uses[number("For", len(uses), len(uses) - 1)]
        use, drafts = chosen["id"], yes(f"{drafter['title']}?", chosen["drafts"])
    if part := view.get("pictures"):
        say(("\n" if drafter else "") + part["text"] + "\n")
        pictures = yes(f"{part['title']}?", False)
    text = view["downloads"][drafts][pictures]
    if text and not agreed(text):
        setup.back()
        return
    print()
    setup.answer(use, drafts, pictures)


def get_model(setup, view: dict) -> dict:
    """From the choice to a pack that is ready."""
    from serve.setup import SetupError
    looked = False                              # a link has just brought a model: its sizes come next
    while view["state"] in ("choose", "confirm", "use", "failed"):
        try:
            if view["state"] == "failed":
                head(view["heading"], "err")
                say(view["error"] + "\n", indent=2)
                if yes("Try again?", view["step"] != "inspect"):
                    setup.retry()
                else:
                    looked = False
                    setup.back()
            elif view["state"] == "confirm":
                m = view["chosen"]
                head(view["heading"])
                say((m["name"], "label"), f"  {m['title']}: {m['takes']}. ", *fits(m))
                if agreed(m["download_text"]):
                    print()
                    setup.begin(m["id"])
                else:
                    setup.back()
            elif view["state"] == "use":
                answer_use(setup, view)
            else:
                linked = next((m for m in view["models"] if looked and m["id"] == view["found"] and m["size"]), None)
                looked = False
                m = choose_size(linked) if linked else choose_model(view)
                if m is None:
                    say(f"\n{view['link']['text']}.\n")
                    if link := ask("Link:"):
                        setup.look(link)
                        looked = True
                elif m["ask"] and not taken(m["ask"]):
                    pass
                elif m["installed"] or m["estimate"] or m["asks"] or agreed(m["download_text"]):     # else the yes is asked for later
                    print()
                    setup.begin(m["id"])
        except SetupError as e:
            say("\n", (str(e), "warn"))
        view = follow(setup)
    return view


def offer_delete(setup, view: dict) -> None:
    if not view["can_delete"]:
        return
    say(f"\n{view['delete_text']}\n")
    for file in view["can_delete"]:
        say(file, indent=2)
    print()
    if yes("Delete them?", False):
        say(f"Deleted, {words.gb(setup.delete_sources())}.")


def own_values(setup, preset: dict) -> dict:
    from serve.setup import SetupError
    changes = {}
    for field in preset["details"]:
        kinds = f" ({' or '.join(field['choices'])})" if "choices" in field else ""
        while answer := ask(f"  {field['label']}{kinds} [{field['value']}]"):
            value = int(answer) if "choices" not in field and answer.isdecimal() else answer
            try:
                setup.changed(preset["id"], {field["key"]: value})
            except SetupError as e:
                say((str(e), "warn"), indent=2)
                continue
            changes[field["key"]] = value
            break
    return changes


def choose_chats(setup, offer: dict | None) -> dict | None:
    """Whether chats are kept on disk: the drive and the size for Setup.save(), or None."""
    from serve.setup import SetupError
    if not offer or not yes(f"\n{offer['title']}?", False):
        return None
    for text in offer["text"]:
        say("\n" + text)
    print()
    while True:
        drives = offer["drives"]
        for i, d in enumerate(drives, 1):
            item(i, (d["title"], "label"), "  " + d["text"])
        item(len(drives) + 1, (offer["folder"], "label"))
        print()
        at = number("Drive", len(drives) + 1)
        if at < len(drives):
            break
        if folder := ask("Folder:"):
            try:
                setup.add_folder(folder)
            except SetupError as e:
                say((str(e), "warn"))
            offer = setup.view()["chats"]
    sizes = drives[at]["sizes"]
    for i, s in enumerate(sizes, 1):
        item(i, (s["title"], "label"), "  " + s["text"])
    print()
    size = sizes[number("Size", len(sizes))]
    return {"drive": drives[at]["id"], "gib": size["id"]} if yes("Keep chats there?", False) else None


def choose_settings(setup, view: dict) -> None:
    from serve.setup import ConfigExists, SetupError
    presets = view["presets"]
    head(view["heading"])
    for i, p in enumerate(presets, 1):
        item(i, (p["title"], "label"))
        if p["text"]:
            say((p["text"], "secondary"), indent=5)
        print()
    preset = presets[number("Settings", len(presets))]
    changes = own_values(setup, preset) if "details" in preset else {}
    existing, chats = None, choose_chats(setup, view["chats"])
    while True:
        try:
            setup.save(preset["id"], changes, existing, chats)
            return
        except ConfigExists as e:
            say(f"\n{e}\n")
            for i, answer in enumerate(("beside", "replace"), 1):
                item(i, view["config_exists"][answer])
            print()
            existing = ("beside", "replace")[number("Answer", 2)]
        except SetupError as e:
            say("\n", (str(e), "warn"))
            if "details" not in preset:
                raise SystemExit(1) from None
            changes = own_values(setup, preset)


def offer_tune(setup) -> None:
    from serve.bench import BenchError
    from serve.setup import SetupError
    from serve.tune import TuneError, ask_use
    tuning, offer = setup.tuning(), setup.view()["tune"]
    if tuning is None or offer is None:
        return

    def later() -> None:
        say(offer["later"] + "\n")
        print("  " + paint(offer["command"], "label") + "\n", flush=True)
    wanted = False
    try:
        tuning.show()
        later()
        if wanted := yes("Tune it now?", False):
            tuning.run(setup.use or ask_use())
    except (TuneError, SetupError, BenchError, OSError) as e:
        say("\n", ("The tune did not work: " if wanted else "Tune cannot be offered now: ", "warn"), str(e))
        if not wanted:
            print()
            later()
    except KeyboardInterrupt:
        say("\nThe tune is stopped. The settings are as they were.")
    print()


def run(setup) -> int:
    say("\n", ("Tegel setup", "accent"))
    setup.check()
    view = follow(setup)
    if view["state"] == "failed":
        head(view["heading"], "err")
        say(view["error"] + "\n", indent=2)
        return 1
    print()
    show_pc(view)
    view = get_model(setup, view)
    offer_delete(setup, view)
    choose_settings(setup, view)
    view, command = setup.view(), [*setup.launch_command(), "--open"]
    head(view["heading"], "ok")
    say(view["later"]["text"] + "\n")
    print("  " + paint(view["later"]["command"], "label") + "\n", flush=True)
    offer_tune(setup)
    if not yes("Start it now?", True):
        return 0
    say(f"\nWhen the model is loaded, the page opens: {view['url']}. Ctrl+C here ends Tegel.\n")
    if os.name == "nt":                     # no exec there: this process waits for the server
        return subprocess.call(command)
    os.execv(command[0], command)


def main(argv: list[str]) -> int:
    if problems := doctor.environment_problems():       # before anything is imported that needs the packages
        print("tegel setup: error: " + "\n".join(problems), file=sys.stderr)
        return 1
    from serve import flag_table
    from serve.config import parser_arguments
    ap = argparse.ArgumentParser(prog="tegel setup", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    for key, entry in flag_table.load()["setup"].items():
        ap.add_argument(f"--{key}", **parser_arguments(key, entry))
    a = ap.parse_args(argv)
    if not a.web and not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("tegel setup: error: it asks questions: start it in a terminal, or with --web in the browser", file=sys.stderr)
        return 2
    from serve.setup import Setup
    here = Path(a.started_in)
    setup = Setup(a.engine_bin, here / a.models_dir if a.models_dir else ROOT / "models",
                  here / a.config if a.config else ROOT / "basalt_config.json")

    def ended(_signum, _frame):
        raise KeyboardInterrupt
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), ended)
    try:
        if a.web:
            import webbrowser
            from serve import setup_page
            return setup_page.run(setup, webbrowser.open)
        return run(setup)
    except KeyboardInterrupt:
        running = setup.state == "running"
        setup.close()
        print("\nStopped." + ("" if running else " What was downloaded stays: start tegel setup again to go on."), flush=True)
        return 130


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
