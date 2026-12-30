"""The words of the guided setup, for the terminal and the page alike: pure functions over what `Setup.view()` holds."""
from __future__ import annotations

import math
import os
import shlex
import subprocess
from pathlib import PurePath

from serve import setup_disk as disk

GB = 1e9
HEADINGS = {"check": "Checking this PC", "choose": "Which model?", "look": "Looking at Hugging Face", "inspect": "Getting the model",
            "confirm": "Ready to download", "use": "What should it do?", "download": "Getting the model", "convert": "Getting the model",
            "verify": "Getting the model", "settings": "How should it run?", "ready": "Tegel is set up", "start": "Starting Tegel",
            "running": "Tegel is running", "failed": "That did not work"}
STAGES = {"This PC": ("check",), "Model": ("choose", "look", "inspect", "confirm", "use", "download", "convert", "verify"), "Settings": ("settings",),
          "Start": ("ready", "start", "running")}
OWN = "Set the values yourself"
LINK = {"title": "Another model from Hugging Face", "text": "A link to a repository with GGUF files or to one of its files, or its name as owner/repository",
        "button": "Look at it"}
HERE, POOR, NOT_HERE, NO = "On this PC", "Not recommended on this PC", "Does not fit this PC", "Does not fit: "     # the headings of the models
DRIVES = {"nvme": "NVMe SSD", "sata": "SATA SSD", "hard": "Hard disk", "usb": "USB drive", "other": "Drive of a kind that Tegel cannot tell"}
USES = {"code": "Coding", "chat": "Chat", "stories": "Writing stories", "mix": "A mix"}
ANOTHER = "Another size of "                # before a model's name, where one of its sizes is on this PC already
NO_ROOM = "Not enough free disk"            # the heading of those that would fit if the disk had room
NEAR = "This is close to the limit: the start will tell for certain"
GOES_ON = "What is downloaded stays: the download goes on where it was, also when Tegel or the PC was closed."


def gb(n: float) -> str:
    return f"{n / 1e3:.0f} KB" if n < 1e6 else f"{n / 1e6:.0f} MB" if n < GB else f"{n / GB:.1f} GB" if n < 10 * GB else f"{n / GB:.0f} GB"


def duration(s: float) -> str:
    return f"{s:.0f} s" if s < 90 else f"{s / 60:.0f} min" if s < 5400 else f"{s / 3600:.1f} h"


def heading(state: str, step: str) -> str:
    return "Tegel cannot run on this PC yet" if state == "failed" and step == "check" else HEADINGS[state]


def stages(state: str, step: str) -> list[dict]:
    """The four parts of the way, and which one is on: "done", "now" or "next"."""
    now = next(i for i, states in enumerate(STAGES.values()) if (step if state == "failed" else state) in states)
    return [{"title": title, "is": "done" if i < now else "now" if i == now else "next"} for i, title in enumerate(STAGES)]


def progress(p: dict) -> str:
    """The numbers beside a progress line's text."""
    if not p["total"]:
        return duration(p["elapsed_s"])
    out = f"{gb(p['done'])} of {gb(p['total'])}, {100 * p['done'] // p['total']} %"
    if p["rate"]:
        out += f", {p['rate'] / 1e6:.{0 if p['rate'] >= 1e7 else 1}f} MB/s"
    return out + (f", {duration(p['left_s'])} left" if p["left_s"] else "")


def pc(pc: dict, models_dir: str) -> list[str]:
    out = []
    for c in pc["cards"]:
        size = f", {round(c['vram_mib'] / 1024)} GB" if c["vram_mib"] else ""
        out.append(f"{c['name']}{size}{'' if c['usable'] else ' (this Tegel cannot use it)'}")
    if pc["ram_mib"]:
        out.append(f"{pc['ram_mib'] / 1024:.0f} GB of RAM, {(pc['ram_free_mib'] or 0) / 1024:.0f} GB free")
        if (used := pc["ram_mib"] - (pc["ram_free_mib"] or 0)) > pc["ram_mib"] / 2:
            out.append(f"Other programs use {used / 1024:.0f} GB of RAM. What fits is judged by the rest: close what you can and start again")
    if pc["disk_free_bytes"] is not None:
        out.append(f"{gb(pc['disk_free_bytes'])} of disk free in {models_dir}")
    return out


def memory(n: float, up: bool = False) -> str:
    """RAM and card memory as they are sold: a card with 8 GB has 8 GiB. `up` rounds up, so that a need never looks like what is there."""
    n /= 1 << 30
    if up:
        n = math.ceil(n * 10) / 10 if n < 9.9 else math.ceil(n)
    return f"{n:.1f} GB" if n < 9.95 else f"{n:.0f} GB"


def takes(f: dict, cards: bool = False) -> str:
    """What a size takes on this PC; `f` is setup_models.fit's answer. Nothing where it cannot run: the verdict has the number.
    `cards`: says that the VRAM is that of both cards."""
    if f["fit"] == "no":
        return ""
    return f"{memory(f['total'])} VRAM and RAM without the chat" if "total" in f else f"{memory(f['vram'])} VRAM{' over both cards' if cards else ''}, {memory(f['ram'])} RAM"


def drafter(source: dict | None, there: bool = False) -> dict:
    """`source`: where a drafter with a file of its own comes from. `there`: that file is made already."""
    text = ("This model has a drafter: a small extra model that proposes the next words. The model checks each of them, so the answers stay the "
            "same and only the speed changes.")
    if there:
        text += " The drafter is on this PC already."
    elif source:
        text += f" It is a download of its own, {source['repo']} on Hugging Face. {licence(source.get('licence'))}"
    return {"title": "Use the drafter", "text": text}


def pictures(size: int, card_mib: list[int], there: bool, linked: tuple[str, str] | None = None) -> dict:
    """`there`: the model's file has the part already. `linked`: the name of that file and what it points to, where it is a symbolic link."""
    part = (f"The part for that is in the model's file already: {gb(size)} that stay in RAM." if there else
            f"That takes one more part of {gb(size)}, which is added to the model's file and stays in RAM.")
    if linked and not there:
        part += f" {linked[0]} is a link, so a yes changes the file it points to: {linked[1]}."
    return {"title": "Read pictures too", "text": f"This model can also read pictures that you send it. {part} While a picture is read, it borrows "
            f"{card_mib[0]} to {card_mib[1]} MB of card memory, depending on the picture's size."}


def tokens(n: int) -> str:
    return f"{n >> 10}K" if n % 1024 == 0 else f"{n:,}"


def percent(lo: int, hi: int) -> str:
    """How much faster, or slower."""
    if lo < 0 < hi:
        return f"between {-lo} % slower and {hi} % faster"
    a, b = sorted((abs(lo), abs(hi)))
    return f"{a if a == b else f'{a} to {b}'} % {'faster' if hi > 0 else 'slower'}"


def uses(gains: dict | None) -> list[dict]:
    """What a model with a drafter can be for: {"id", "title", "text", "drafts"}. `gains`: what was measured (setup_models.gains); the
    drafter is recommended where it wrote faster, and for a mix."""
    out = []
    for key, title in USES.items():
        gain = gains and gains.get(key)
        on, text = not gain or gain[1] > 0, ""
        if gain:
            text = f"With the drafter {percent(*gain)}, measured on {gains['on']}" + ("" if on else ". So setup leaves it off")
        out.append({"id": key, "title": title, "text": text, "drafts": on})
    return out


def preset(p: dict) -> str:
    """What a choice of settings does; `p` is one of setup_models.presets."""
    if p["id"] == "roomy":
        card = "the" if len(p["fit"]["cards"]) == 1 else "each"
        text = (f"Also up to {tokens(p['settings']['max-context'])} tokens" + (", with the chat in RAM" if p["fit"]["history"] else "")
                + (f". Keeps 1 GB of {card} card free and u" if p["spare"] else ". U") + "nloads the model after 10 minutes without a question")
        return text + rest(p)
    if p["id"] == "whole":
        cards = "the cards" if len(p["fit"]["cards"]) > 1 else "the card"
        return f"Up to {tokens(p['settings']['max-context'])} tokens, all of the model on {cards}. {takes(p['fit'])}" + rest(p)
    text = f"A chat can have up to {tokens(p['settings']['max-context'])} tokens. {takes(p['fit'], len(p['fit']['cards']) > 1 and p['id'] == 'recommended')}" + (", with the chat in RAM" if p["fit"]["history"] else "")
    return text + rest(p)


LITTLE_RAM = 4096                           # MiB left to other programs under which a choice says so


def rest(p: dict) -> str:
    """What is not plain good about a choice of settings."""
    cards = "the card" if len(p["fit"]["cards"]) == 1 else "the cards"
    little = p.get("ram-left", LITTLE_RAM) < LITTLE_RAM
    return (f". {verdict(p['fit'])}" if p["fit"]["fit"] != "good" or p["fit"].get("near") else "") + (
        f". About {p['ram-left'] / 1024:.0f} GB of RAM stay for other programs" if little else "") + (
        f". Close other programs before the start: they use {memory(p['busy'])} of {cards}" if p.get("busy") else "")


def refused(answer: dict) -> str:
    """The program's answer to settings that do not fit (setup_plan.ask)."""
    longest = f"The longest chat that fits has {answer['context']:,} tokens" if answer["context"] else "No chat fits with these settings"
    return f"This does not fit: {answer['why']}. {longest}"


def basis(context: int, cards: int) -> str:
    return f"VRAM and RAM are those for a chat of up to {tokens(context)} tokens." + (" VRAM is that of both cards together." if cards > 1 else "")


def against(name: str, f: dict, whole: dict | None) -> str:
    """What to know before a model is taken that runs only with shorter chats or very slowly. `whole`: setup_models.whole()."""
    out, wrote = [], measured(f)
    if f["verdict"] == "short":
        out.append(f"{name} runs on this PC only with chats of up to {tokens(f['context'])} tokens. The instructions and tools of a coding agent alone "
                   "can fill much of that. Setup sets this limit.")
    if "crawl" in (f["verdict"], f.get("slower")):
        out.append(f"{name} does not fit in VRAM: {memory(f['over'])} of it run from RAM, and it writes very slowly{wrote and ', ' + wrote}.")
    if whole:
        out.append(f"With chats of up to {tokens(whole['context'])} tokens all of it is in VRAM, and it writes faster: that is a choice in the settings.")
    return " ".join(out)


def tiny(m: dict, larger: dict) -> str:
    """What to know before a file under 3 bits is taken only because the disk is full. `larger`: fit() of the smallest one above that."""
    return (f"{m['name']} {m['quant']} is clearly less accurate than the larger files. This PC can run a larger one, but it needs "
            f"{gb(larger['disk'])} of disk, and {gb(larger['disk_free'] or 0)} are free.")


def measured(f: dict) -> str:
    s = f.get("speed")
    return f"about {s['write']:.0f} tok/s, measured on {s['on']}" if s else ""


def better(name: str) -> str:
    return f" {name} fits this PC."


def verdict(f: dict) -> str:
    return ". ".join(filter(None, (how_it_fits(f), warning(f))))


def warning(f: dict, note: str = "") -> str:
    """What else to know of a size that runs, apart from how it fits. `note`: the table's."""
    return ". ".join(filter(None, (NEAR if f.get("near") and f["fit"] != "no" else "", note)))


def other_disk(models_dir: str, some: bool = False, web: bool = False) -> str:
    """`some`: other models have room. `web`: it is read on the setup's page, so the command opens that again."""
    program = r"bin\tegel.exe" if os.name == "nt" else "bin/tegel"
    return (f"There is not enough free disk in {models_dir} for {'some of ' if some else ''}the models. Another disk can take them: end this "
            f"setup and start it again with --models-dir and a folder on that disk, as in {program} setup{' --web' if web else ''} --models-dir FOLDER")


def how_it_fits(f: dict) -> str:
    if f["verdict"] == "short":
        return (f"Not recommended: a chat of {tokens(f['wanted'])} tokens does not fit, {tokens(f['context'])} does"
                + (f". {how_it_fits({**f, 'verdict': f['slower']})}" if f["slower"] else ""))
    over, chat = memory(f["over"]), f"for a chat of {tokens(f['context'])} tokens"
    cards = ("the card's" if len(f["cards"]) == 1 else "the cards'") + f" {sum(f['cards'])} GB"
    return {
        "fits": "Should fit" if "total" in f else "Fits",
        "together": f"May not fit: {memory(f.get('free', 0))} are free",
        "ssd": f"Slower: {over} are read from the SSD",
        "bare": f"Slower: a full chat leaves no room for experts on the card{'s' if len(f['cards']) > 1 else ''}, so the CPU computes them",
        "mlp": f"Slower: {over} run from RAM",
        "crawl": f"Very slow here{measured(f) and ': ' + measured(f)}",
        "vram": f"{NO}needs {memory(f.get('vram', 0), up=True)} VRAM {chat}, {memory(f['vram_free'])} of {cards} are usable",
        "ram": f"{NO}needs {memory(f.get('ram', 0), up=True)} RAM {chat}, {memory(f['ram_free'])} are free",
        "disk": f"{NO}needs {gb(f['disk'])} of disk, {gb(f['disk_free'] or 0)} are free"}[f["verdict"]]


def chats(model: str, port: int, writes: dict, drives: list[dict]) -> dict:
    """The offer to keep chats on disk. `writes`: setup_disk.writes(); `drives`: setup_disk.drive() with their `sizes`."""
    many = f"{disk.CHAT:,}"

    def row(i: int, d: dict) -> dict:
        speed = disk.SPEED.get(d["kind"])
        back = f"A chat of {many} tokens comes back in about {math.ceil(writes['chat'] / speed)} s. " if speed else ""
        years = disk.years(d["total"], writes["heavy"])
        wear = "It does not wear from writes as an SSD does." if d["kind"] == disk.HARD else (
            f"Common SSDs of this size are rated for {disk.RATED * d['total'] / 1e12:,.0f} TB of writes: about {years:.{0 if years >= 3 else 1}f} years "
            "with agents all day.")
        others = "" if d["own"] else " Other accounts of this PC may be able to read the files there."
        return {"id": str(i), "title": f"{DRIVES[d['kind']]}, {gb(d['free'])} free", "text": f"{d['folder']}. {back}{wear}{others}",
                "sizes": [{"id": str(n), "title": f"{n} GB", "text": f"about {int((n << 30) // writes['chat'])} chats of {many} tokens"} for n in d["sizes"]]}
    return {"title": "Also keep chats on disk", "folder": "Another folder",
            "page_folder": "For another folder, set conversation-cache-dir in the settings file afterwards.",
            "text": ["Tegel keeps chats in RAM until it ends or RAM runs short. On disk they are still there after a restart, except chats "
                     f"of less than about {round(disk.SHORT, -3):,} tokens: those are not saved, and Tegel reads them again.",
                     f"Writing wears an SSD. {model} writes about {gb(writes['light'])} a day with two chats of {many} tokens, and about {gb(writes['heavy'])} "
                     "with agents all day (from two days of one user's log). A smaller limit keeps fewer chats but writes as much. All of this is calculated.",
                     "If RAM often runs short, more RAM is the better answer: chats in RAM write nothing. Next best is a hard disk you already have, then a "
                     "second SSD.",
                     "The files are not encrypted. " + ("Only your account can read them. " if all(d["own"] for d in drives) else "") + "To delete them, delete the folder while Tegel is not running, or run: "
                     f"curl -X POST http://127.0.0.1:{port}/v1/cache/clear"],
            "drives": [row(i, d) for i, d in enumerate(drives)]}


def link_about(repo: str) -> str:
    return f"From {repo.split('/')[0]} on Hugging Face"


def size_title(quant: str, repo: str) -> str:
    """The size with who made the file: the account on Hugging Face, where it is known."""
    return f"{quant} by {repo.split('/')[0]}" if repo else quant


def size(m: dict) -> str:
    return HERE if m["installed"] else f"{gb(m['download_bytes'])} to download" if m["download_bytes"] else "Downloaded"


def licence(name: str | None) -> str:
    return f"Licence: {name}" if name else "Its page names no licence"


def download(m: dict, models_dir: str) -> str:
    if m["installed"]:
        return f"{m['name']} {m['quant']} is in {models_dir} already."
    if m["estimate"]:
        return f"Downloads {gb(m['download_bytes'])}. Setup first reads the beginning of the files: it tells how large Tegel's own file gets"
    return downloads([(m["download_bytes"], m["pack_bytes"])])


def downloads(parts: list[tuple[int, int]], added: int | None = None) -> str:
    """`parts`: of each file that is still to be made, the bytes to download and those of the file. `added`: the bytes to download of the
    part for pictures, None where it is not to be added."""
    load, made = sum(p[0] for p in parts) + (added or 0), " and ".join(gb(p[1]) for p in parts)
    steps = [f"downloads {gb(load)}"] if load else []
    if parts:
        steps.append(f"makes {'files' if len(parts) > 1 else 'a file'} of {made} from {'it' if load else 'them'}")
    if added is not None:
        steps.append("adds the part for pictures")
    if not steps:
        return ""
    text = " and ".join([", ".join(steps[:-1]), steps[-1]] if len(steps) > 1 else steps)
    return ("" if load else "The files are downloaded. ") + text[0].upper() + text[1:]


def unchecked(pack: str) -> str:
    return f"{pack}, not yet compared with its downloaded files"


def leftover(path: str, size: int) -> str:
    return f"An earlier conversion left an unfinished file of {gb(size)}: {path}. If no conversion is running, you can delete it."


def delete(models_dir: str) -> str:
    return f"Tegel's own files are made and checked. It does not need the downloaded ones in {models_dir} any more:"


def config_exists(config: str, another: str) -> dict:
    return {"text": f"{config} is there already.", "replace": "Replace it. The old one stays beside it under another name",
            "beside": f"Keep it, and write {PurePath(another).name}"}


def tune(command: list[str]) -> dict:
    """`command`: the one that starts the server."""
    return {"text": "Tune measures on this PC which settings are faster, in about 5 minutes. Run it there while Tegel is not running:",
            "later": "To tune later, run this in the same folder while Tegel is not running:", "command": shell([command[0], "tune", *command[2:]])}


def shell(command: list[str]) -> str:
    return subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command)


def later(config: str, folder: str, command: list[str]) -> dict:
    return {"text": f"The settings are in {config}. To start Tegel later, run this in {folder}:",
            "command": shell(command)}
