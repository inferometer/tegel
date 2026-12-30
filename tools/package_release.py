#!/usr/bin/env python3
"""Packs a built tree into the release archive: <tag>-<platform>-<cards>.tar.gz (linux-*) or .zip (windows-*).

Run from a tree that has been built (bin/tegel is there). The archive holds one top-level directory with the
program, the server and the Python files it imports, the converter that makes a .basalt file from a GGUF, the expert profiles, draft vocabularies and bench fixtures,
pyproject.toml and uv.lock, the licences and the docs. No CUDA libraries are packed. python/ is a Python of its own with the packages
uv.lock pins (tools/package_python.py), so the unpacked folder runs as it is. bin/inferometer-VERSION/ is the benchmark client `tegel bench` runs, with
its helper and licences: the release INFEROMETER pins, downloaded here and checked against the pinned sum.

    python tools/package_release.py --tag tegel-v0.16.0 --platform linux-x64 --cards gtx10 [--root DIR] [--out DIR]
    python tools/package_release.py --client-into bin --platform linux-x64      (the client alone, for the container image)

The tag is tegel-v and the version in CMakeLists.txt. Without a tag the archive is named after the commit. Prints the archive's path.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import bench_client  # noqa: E402
from tools import package_python  # noqa: E402

INFEROMETER = "0.3.1"
INFEROMETER_SHA256 = {                      # of the release's archives; Inferometer has none for Windows on Arm
    "linux-x64": "adeffcf385c9caf5cf6d15c6c600e622efb45f4fea548ae0e31e3cac62514cc3",
    "linux-arm64": "3821ea1da3f2ca7571c4f2ef165e0c16990e8dc1967dc4174ac0a16abfbd8de7",
    "windows-x64": "e7f524446069fe6f1fb2535218daaaa24ceff74bc0873ab93e2e6486f9a98cb9",
}

EXECUTABLES = ("tegel",)                    # without the image encoder: pictures do not run on old cards yet
CARDS = ("gtx16-rtx20-rtx30", "gtx10")      # what a build's kernels are for (release.yml)
TOOLS = ("tools/tokenizer.py", "tools/model_file.py", "tools/gguf_reader.py", "tools/gguf_writer.py", "tools/ggufq.py",
         "tools/pack_plan.py", "tools/migrations/config_v1_to_v2.py")
FILES = ("pyproject.toml", "uv.lock", "LICENSE", "THIRD_PARTY_LICENSES", "README.md", "data/flags.toml", "data/setup-models.toml")
LINUX_FILES = ("data/tegel.desktop",)
TREES = ("serve", "tools/convert", "data/profiles", "data/draft-vocab", "data/zha", "data/bench", "docs")
SKIP_DIRS = {"__pycache__", "tests", "testdata", "img", "community", "assets"}   # docs/img, docs/community, docs/assets are web-only
SKIP_SUFFIXES = (".pyc",)


def tree_files(base: Path) -> list[Path]:
    """The files of a tree that are packed. The skip list applies below the tree's own directory, not to the tree itself."""
    return [p for p in sorted(base.rglob("*")) if p.is_file() and p.suffix not in SKIP_SUFFIXES and not p.name.startswith("test_")
            and not any(part in SKIP_DIRS for part in p.relative_to(base).parts[:-1])]


def members(root: Path, windows: bool) -> list[tuple[Path, str, bool]]:
    """(source, archive path inside the top directory, executable) for every file, in a fixed order."""
    out: list[tuple[Path, str, bool]] = []
    for name in EXECUTABLES:
        rel = f"bin/{name}{'.exe' if windows else ''}"
        if not (root / rel).is_file():
            sys.exit(f"package_release: {root / rel} is missing; build first")
        out.append((root / rel, rel, True))
    for rel in FILES + TOOLS + (() if windows else LINUX_FILES):
        if not (root / rel).is_file():
            sys.exit(f"package_release: {root / rel} is missing")
        out.append((root / rel, rel, False))
    for tree in TREES:
        if not (root / tree).is_dir():
            sys.exit(f"package_release: {root / tree} is missing")
        out += [(p, p.relative_to(root).as_posix(), False) for p in tree_files(root / tree)]
    return out


def client(into: Path, platform: str) -> list[tuple[Path, str, bool]]:
    """Fetches the pinned client into a folder of `into`; its files as members() lists them."""
    if platform not in INFEROMETER_SHA256:
        print(f"package_release: Inferometer has no build for {platform}: packed without it", file=sys.stderr)
        return []
    folder = into / f"inferometer-{INFEROMETER}"
    release = bench_client.Release(INFEROMETER, bench_client.archive_name(INFEROMETER, platform))
    try:
        bench_client.fetch(release, platform, folder, INFEROMETER_SHA256[platform])
    except bench_client.ClientError as e:
        sys.exit(f"package_release: {e}")
    lacking = [n for n in bench_client.PAPERS if not (folder / n).is_file()]
    if lacking:
        sys.exit(f"package_release: the archive of Inferometer {INFEROMETER} has no {', '.join(lacking)}")
    return [(p, f"bin/{folder.name}/{p.name}", p.name not in bench_client.PAPERS) for p in sorted(folder.iterdir())]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", help="the release tag, tegel-v<major>.<minor>.<patch>[-<suffix>]; empty: a test build of this commit")
    ap.add_argument("--platform", required=True,
                    choices=("linux-x64", "linux-arm64", "windows-x64", "windows-arm64"))
    ap.add_argument("--cards", choices=CARDS, help="the cards the program was built for")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="the built tree")
    ap.add_argument("--out", type=Path, default=Path("dist"))
    ap.add_argument("--client-into", type=Path, metavar="DIR", help="only fetch the benchmark client into a folder of DIR")
    a = ap.parse_args()
    if a.client_into:
        client(a.client_into, a.platform)
        return 0
    if not a.cards:
        ap.error("--cards is required")
    cmake_text = (a.root / "CMakeLists.txt").read_text(encoding="utf-8")
    version = re.search(r"project\(basalt VERSION (\S+)", cmake_text)
    if not a.tag and version:
        commit = subprocess.run(["git", "rev-parse", "--short=9", "HEAD"], cwd=a.root, capture_output=True, text=True, check=True)
        a.tag = f"tegel-v{version.group(1)}-dev.{commit.stdout.strip()}"
    tag = re.fullmatch(r"tegel-v(\d+\.\d+\.\d+)(-[0-9A-Za-z.]+)?", a.tag)       # Basalt's tags, in the same history, begin with v
    if not tag:
        sys.exit(f"package_release: tag {a.tag!r} is not of the form tegel-v0.16.0")
    if not version or tag[1] != version.group(1):
        sys.exit(f"package_release: tag {a.tag} does not match the CMakeLists version {version and version.group(1)}")
    windows = a.platform.startswith("windows")
    top = f"{a.tag}-{a.platform}-{a.cards}"
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / (top + (".zip" if windows else ".tar.gz"))
    fetched = tempfile.TemporaryDirectory()             # gone when the packing ends
    root = a.root.resolve()
    files = members(root, windows) + client(Path(fetched.name), a.platform) + package_python.make(root, Path(fetched.name), a.platform)
    if windows:
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for src, rel, _ in files:
                z.write(src, f"{top}/{rel}")
    else:
        with tarfile.open(path, "w:gz") as t:
            for src, rel, exe in files:
                info = t.gettarinfo(str(src), f"{top}/{rel}")
                info.uid = info.gid = 0
                info.uname = info.gname = "root"
                info.mode = 0o755 if exe else 0o644
                with open(src, "rb") as f:
                    t.addfile(info, f)
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
