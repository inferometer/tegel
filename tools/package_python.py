"""The Python in a release archive: CPython from python-build-standalone, which runs from any folder, and the wheels uv.lock pins,
unpacked into it. Everything is checked against a SHA-256: Python's stands here, the wheels' stand in uv.lock.

Used by tools/package_release.py. What the server and the converter do not need stays out (Tk, pip, the test modules), and with it
the libraries under licences of their own. data/python-licences.txt holds the texts for the libraries that are linked in; the folder
"licenses" of the release's "full" archive has them, for the next version of Python."""
from __future__ import annotations

import hashlib
import re
import sys
import tarfile
import tomllib
import urllib.request
import zipfile
from pathlib import Path

PYTHON, BUILD = "3.13.18", "20261215"
URL = "https://github.com/astral-sh/python-build-standalone/releases/download/{build}/cpython-{python}%2B{build}-{triple}-install_only_stripped.tar.gz"
PINS = {                                    # platform: the build's name, its SHA-256, the wheels' tags for the system
    "linux-x64": ("x86_64-unknown-linux-gnu", "ff74eb4cbfedf13968cb04545b4626bbcd1c05bf976f7dbaa625cb5143ef44b7", r"manylinux_2_(\d+)_x86_64"),
    "windows-x64": ("x86_64-pc-windows-msvc", "8eeb270d51cc9cd544cb6c314719f170b251859b61016ec7915494d016ef5932", r"win_amd64"),
}
GLIBC = 35                                  # 2.35, the oldest the program itself runs on
LICENCES = "data/python-licences.txt"
ABI = "cp" + "".join(PYTHON.split(".")[:2])

DROP = re.compile(r"""(?x) (^|/)__pycache__/ | ^(include|libs|share|tcl|Scripts)/ | \.pdb$ | ^pythonw\.exe$
    | ^lib/(lib|tcl|tk|itcl|thread|pkgconfig)                       # Linux: libpython (the program has it linked in), Tcl, Tk, ncurses
    | ^[Ll]ib/(python[\d.]+/)?(site-packages|ensurepip|idlelib|tkinter|turtledemo|pydoc_data|venv|test|sqlite3|curses|dbm|lib2to3|config-[^/]*)/
    | /(_tkinter|_curses|_curses_panel|_dbm|readline|_sqlite3|_test\w*|_xxtestfuzz|xxsubtype|_ctypes_test)\.[^/]*(so|pyd)$
    | ^DLLs/(tcl|tk|sqlite3|zlib1)[^/]*\.dll$""")

SITECUSTOMIZE = '''"""Tegel's own Python (tools/package_python.py): what belongs to the PC's other Pythons stays out."""
import os
import site
import sys

_user = site.getusersitepackages()          # packages from `pip install --user`, which would come before the ones here
sys.path[:] = [p for p in sys.path if p != _user]
if sys.platform == "linux" and not (os.environ.get("SSL_CERT_FILE") or os.environ.get("SSL_CERT_DIR")):
    for _file in ("/etc/ssl/certs/ca-certificates.crt", "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem", "/etc/pki/tls/certs/ca-bundle.crt",
                  "/etc/ssl/ca-bundle.pem"):      # Debian, Fedora, older Fedora, openSUSE
        if os.path.exists(_file):
            os.environ["SSL_CERT_FILE"] = _file
            break
'''


def download(url: str, sha256: str, to: Path) -> Path:
    with urllib.request.urlopen(url, timeout=60) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        sys.exit(f"package_python: {url} does not match its checksum")
    to.write_bytes(data)
    return to


def wheels(lock: dict, platform: str) -> list[dict]:
    """The wheel of each package the server needs, as uv.lock has it, for this Python and system."""
    packages = {p["name"]: p for p in lock["package"]}
    project = next(p for p in lock["package"] if p.get("source", {}).get("virtual") == ".")
    system = {"linux": "linux", "windows": "win32"}[platform.split("-")[0]]
    names, todo = set(), [project]
    while todo:
        for d in todo.pop().get("dependencies", []):
            marker = d.get("marker", "")
            if marker and not re.fullmatch(r"sys_platform == '\w+'", marker):
                sys.exit(f"package_python: {d['name']} has a marker this script does not read: {marker}")
            if d["name"] not in names and (not marker or f"'{system}'" in marker):
                names.add(d["name"])
                todo.append(packages[d["name"]])
    return [next((w for w in packages[n].get("wheels", []) if fits(w["url"].rsplit("/", 1)[-1], platform)), None)
            or sys.exit(f"package_python: uv.lock has no wheel of {n} for {ABI} on {platform}") for n in sorted(names)]


def fits(name: str, platform: str) -> bool:
    python, abi, systems = name.removesuffix(".whl").split("-")[-3:]
    if not (python == abi == ABI or abi == "abi3" or (abi == "none" and "py3" in python)):
        return False
    for system in systems.split("."):
        m = re.fullmatch(PINS[platform][2], system)
        if system == "any" or m and (not m.groups() or int(m[1]) <= GLIBC):
            return True
    return False


def make(root: Path, into: Path, platform: str) -> list[tuple[Path, str, bool]]:
    """Builds python/ in the folder `into`; its files as package_release.members() lists them. Empty where no Python is pinned."""
    if platform not in PINS:
        print(f"package_python: no Python is pinned for {platform}: packed without one, `uv sync` makes the environment", file=sys.stderr)
        return []
    triple, sha256, _ = PINS[platform]
    windows, home = platform.startswith("windows"), into / "python"
    archive = download(URL.format(build=BUILD, python=PYTHON, triple=triple), sha256, into / "python.tar.gz")
    program = "python.exe" if windows else f"bin/python{PYTHON.rpartition('.')[0]}"
    with tarfile.open(archive) as t:
        for m in t:
            name = m.name.removeprefix("python/")
            if not m.isfile() or DROP.search(name) or name.startswith("bin/") and name != program:
                continue
            m.name = name if name != program or windows else "bin/python3"
            t.extract(m, home, filter="data")
    site = home / ("Lib" if windows else f"lib/python{PYTHON.rpartition('.')[0]}") / "site-packages"
    site.mkdir(parents=True)
    for w in wheels(tomllib.loads((root / "uv.lock").read_text(encoding="utf-8")), platform):
        with zipfile.ZipFile(download(w["url"], w["hash"].removeprefix("sha256:"), into / "wheel")) as z:
            if odd := [n for n in z.namelist() if ".data/" in n or n.startswith(("/", "..")) or "/../" in n]:
                sys.exit(f"package_python: {w['url']} is not only packages: {odd[0]}")
            z.extractall(site, [n for n in z.namelist() if not re.search(r"(^|/)tests/", n)])
    (site / "sitecustomize.py").write_text(SITECUSTOMIZE, encoding="utf-8")
    (home / "LICENCES.txt").write_bytes((root / LICENCES).read_bytes())
    return [(p, f"python/{p.relative_to(home).as_posix()}", not windows and p == home / "bin/python3") for p in sorted(home.rglob("*")) if p.is_file()]
