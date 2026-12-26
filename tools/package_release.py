#!/usr/bin/env python3
"""Packs a built tree into the release archive: basalt-<tag>-<platform>.tar.gz (linux-*) or .zip (windows-*).

Run from a tree that has been built (the executables are in bin/). The archive holds one top-level directory with the
executables, the server and the Python files it imports, the expert profiles, draft vocabularies and bench fixtures,
pyproject.toml and uv.lock (`uv sync` in the unpacked folder makes the server's environment), the licences and the docs.
No CUDA libraries and no Python environment are packed. bin/inferometer-VERSION/ is the benchmark client `tegel bench` runs, with
its helper and licences: the release INFEROMETER pins, downloaded here and checked against the pinned sum.

    python tools/package_release.py --tag v0.3.1 --platform linux-x64 [--root DIR] [--out DIR]
    python tools/package_release.py --client-into bin --platform linux-x64      (the client alone, for the container image)

Prints the archive's path.
"""
from __future__ import annotations

import argparse
import re
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import bench_client  # noqa: E402

INFEROMETER = "0.2.5"
INFEROMETER_SHA256 = {                      # of the release's archives; Inferometer has none for Windows on Arm
    "linux-x64": "a66064d599b7df5fe55920767b3694147a56729c9c5f6ea1d820e6a6c6313f7d",
    "linux-arm64": "010230314fe32011fb8e573370cd870742f6ef8d6035705954b19b0f01a70990",
    "windows-x64": "5e631ee71b9f5418752f8130471041432ea126f9db91e1beca3d168866bc56ec",
}

EXECUTABLES = ("tegel", "basalt", "basalt-bench", "basalt-device", "basalt-vision")
TOOLS = ("tools/tokenizer.py", "tools/model_file.py", "tools/gguf_reader.py", "tools/migrations/config_v1_to_v2.py")
FILES = ("pyproject.toml", "uv.lock", "LICENSE", "THIRD_PARTY_LICENSES", "README.md", "data/flags.toml")
TREES = ("serve", "data/profiles", "data/draft-vocab", "data/bench", "docs")
SKIP_DIRS = {"__pycache__", "tests", "img", "community", "assets"}   # docs/img, docs/community, docs/assets are web-only
SKIP_SUFFIXES = (".pyc",)


def members(root: Path, windows: bool) -> list[tuple[Path, str, bool]]:
    """(source, archive path inside the top directory, executable) for every file, in a fixed order."""
    out: list[tuple[Path, str, bool]] = []
    for name in EXECUTABLES:
        rel = f"bin/{name}{'.exe' if windows else ''}"
        if not (root / rel).is_file():
            sys.exit(f"package_release: {root / rel} is missing; build first")
        out.append((root / rel, rel, True))
    for rel in FILES + TOOLS:
        if not (root / rel).is_file():
            sys.exit(f"package_release: {root / rel} is missing")
        out.append((root / rel, rel, False))
    for tree in TREES:
        base = root / tree
        if not base.is_dir():
            sys.exit(f"package_release: {base} is missing")
        for p in sorted(base.rglob("*")):
            rel_parts = p.relative_to(root).parts
            if not p.is_file() or p.suffix in SKIP_SUFFIXES:
                continue
            # the skip list applies below the tree's own directory, not to the tree itself
            if any(part in SKIP_DIRS for part in p.relative_to(base).parts[:-1]):
                continue
            out.append((p, "/".join(rel_parts), False))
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
    ap.add_argument("--tag", help="the release tag, v<major>.<minor>.<patch>")
    ap.add_argument("--platform", required=True,
                    choices=("linux-x64", "linux-arm64", "windows-x64", "windows-arm64"))
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="the built tree")
    ap.add_argument("--out", type=Path, default=Path("dist"))
    ap.add_argument("--client-into", type=Path, metavar="DIR", help="only fetch the benchmark client into a folder of DIR")
    a = ap.parse_args()
    if a.client_into:
        client(a.client_into, a.platform)
        return 0
    if not a.tag:
        ap.error("--tag is required")
    if not re.fullmatch(r"v\d+\.\d+\.\d+(-[0-9A-Za-z.]+)?", a.tag):
        sys.exit(f"package_release: tag {a.tag!r} is not of the form v0.3.1")
    cmake_text = (a.root / "CMakeLists.txt").read_text(encoding="utf-8")
    version = re.search(r"project\(basalt VERSION (\S+)", cmake_text)
    if not version or a.tag[1:].split("-")[0] != version.group(1):
        sys.exit(f"package_release: tag {a.tag} does not match the CMakeLists version {version and version.group(1)}")
    windows = a.platform.startswith("windows")
    top = f"basalt-{a.tag}-{a.platform}"
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / (top + (".zip" if windows else ".tar.gz"))
    fetched = tempfile.TemporaryDirectory()             # gone when the packing ends
    files = members(a.root.resolve(), windows) + client(Path(fetched.name), a.platform)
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
