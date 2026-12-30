"""Chats on disk, as the guided setup offers them: the drives of this PC with their kind, and what the chats write to one.

The program keeps chats in RAM. With a budget on a drive it also writes them there, so that they are there again after a restart
(docs/oldgpu/SSD_WEAR.md). Only models with a `disk` entry in data/setup-models.toml are offered it: their runtime was seen to restore a
chat after a restart."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

from serve import setup_models as table

SIZES = (16, 32, 64, 128)                   # GiB, the choices
SPARE = 8 << 30                             # stays free on the drive beside the budget; the program itself leaves 4 GiB
CHAT = 100_000                              # tokens of the chat that the texts take as their example
SHORT = 8192                                # shorter chats are not saved: ModelSession::disk_min_tokens(), the same for every model here
STATES = 3                                  # running states that are saved with a chat
# New tokens a day that are written: two chats of CHAT tokens, and agents at work all day, calculated from two days of one user's log.
LIGHT, HEAVY = 2 * CHAT, 11_000_000
NVME, SATA, HARD, USB, OTHER = "nvme", "sata", "hard", "usb", "other"
SPEED = {NVME: 3000e6, SATA: 500e6, HARD: 150e6}       # bytes read a second, of common drives
RATED = 600                                 # what makers of common SSDs rate them for: terabytes written for each terabyte of the drive
NO_DRIVES = {"squashfs", "iso9660", "overlay", "tmpfs"}
OPEN = {"vfat", "exfat", "ntfs", "ntfs3", "fuseblk"}        # these know no owner on Linux: the mount says who can read


def mounts(text: str) -> list[tuple[str, str, str]]:
    """(mount point, device, file system) of /proc/self/mounts, of drives only, the deepest first."""
    out = []
    for line in text.splitlines():
        device, point, kind, *_ = line.split(" ")
        if device.startswith("/dev/") and kind not in NO_DRIVES:
            out.append((point.replace("\\040", " "), device, kind))
    return sorted(out, key=lambda m: len(m[0]), reverse=True)


def kind(device: str, sys: Path = Path("/sys")) -> str:
    """What a block device is, by what the kernel says of the drive below it."""
    try:
        number = os.stat(device).st_rdev
        block = (sys / "dev/block" / f"{os.major(number)}:{os.minor(number)}").resolve(strict=True)
        while below := sorted((block / "slaves").glob("*")):                # encrypted or joined drives: the first one below
            block = below[0].resolve()
        if (block / "partition").exists():
            block = block.parent
        rotating = (block / "queue/rotational").read_text().strip() == "1"
    except OSError:
        return OTHER
    rotating = rotating and not wsl()           # its drives are virtual disks that all say so, whatever lies below them
    if "/usb" in str(block):
        return USB
    return HARD if rotating else NVME if block.name.startswith("nvme") else SATA if "/ata" in str(block) else OTHER


def windows() -> bool:
    return os.name == "nt"


def wsl() -> bool:
    try:
        release = Path("/proc/sys/kernel/osrelease").read_text().lower()
    except OSError:
        return False
    return "microsoft" in release or "wsl" in release


def folders(models_dir: Path) -> list[Path]:
    """A folder for the chats on each drive of this PC that the person can write to; the drive of their own cache first."""
    if windows():
        found = [Path.home() / ".cache", *(Path(d) for d in os.listdrives())]
    else:
        found = [Path.home() / ".cache", models_dir, *(Path(p) for p, *_ in _mounted() if not p.startswith("/boot"))]
    out = {}
    for folder in found:
        there = _existing(folder)
        if os.access(there, os.W_OK):
            out.setdefault(there.stat().st_dev, folder / "tegel-chats")
    return list(out.values())


def drive(folder: Path) -> dict:
    """The drive that a folder is on: {"folder", "kind", "free", "total", "writable", "own"}. `own`: only the person's account, and those that
    administer the PC, can read what the program writes there. On Windows a new folder takes the access of the one it is in."""
    there = _existing(folder)
    device, files = next(((d, f) for p, d, f in _mounted() if there.is_relative_to(p)), ("", ""))
    own = there.is_relative_to(Path.home().resolve()) if windows() else files not in OPEN
    usage = shutil.disk_usage(there)
    return {"folder": str(folder), "kind": kind(device) if device else OTHER, "free": usage.free, "total": usage.total,
            "writable": os.access(there, os.W_OK), "own": own}


def _mounted() -> list[tuple[str, str, str]]:
    try:
        return mounts(Path("/proc/self/mounts").read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return []


def _existing(folder: Path) -> Path:
    folder = folder.absolute()
    return next(p.resolve() for p in (folder, *folder.parents) if p.exists())


def writes(model: dict, report: dict) -> dict | None:
    """Bytes that chats of this model write: {"chat": one of CHAT tokens, "light", "heavy": a day}. None: it is not offered them."""
    if "disk" not in model:
        return None
    takes = table.stored(model, report)["takes"]
    token = takes.get("history-kib", takes["context-kib"]) * 1024
    states = STATES * model["disk"]["state-mib"] * table.MIB
    return {"chat": CHAT * token + states, "light": LIGHT * token + 2 * states, "heavy": HEAVY * token}


def sizes(free: int) -> list[int]:
    """The budgets, in GiB, that a drive has room for."""
    return [n for n in SIZES if (n << 30) + SPARE <= free]


def years(total: int, a_day: float) -> float:
    """Until an SSD of this size has taken what makers of common ones rate them for."""
    return RATED * total / (a_day * 365)


def settings(folder: Path, gib: int) -> dict:
    return {"conversation-cache-disk-mib": gib << 10, "conversation-cache-dir": str(folder)}
