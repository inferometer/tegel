"""The Python of a release archive: which files and wheels go in, from made-up downloads."""
import hashlib
import io
import re
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import package_python as own  # noqa: E402


@pytest.mark.parametrize("platform", own.PINS)
def test_the_lock_has_a_wheel_of_everything_the_server_needs(platform):
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    names = [w["url"].rsplit("/", 1)[-1] for w in own.wheels(lock, platform)]
    wanted = {re.split(r"[=<>]", d)[0] for d in tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]}
    if platform.startswith("windows"):
        wanted.add("colorama")                                  # tqdm's, there alone
    assert {n.split("-")[0].lower() for n in names} == wanted
    assert all(re.fullmatch(r"sha256:[0-9a-f]{64}", w["hash"]) for w in own.wheels(lock, platform))


def test_a_wheel_fits_this_python_and_an_old_enough_system():
    def fits(tags, platform="linux-x64"):
        return own.fits(f"x-1-{tags}.whl", platform)
    abi = own.ABI
    assert fits(f"{abi}-{abi}-manylinux_2_27_x86_64.manylinux_2_28_x86_64") and fits("py3-none-any") and fits("cp36-abi3-manylinux_2_12_x86_64")
    assert not fits(f"{abi}-{abi}-manylinux_2_39_x86_64") and not fits(f"{abi}-{abi}t-manylinux_2_28_x86_64") and not fits("cp312-cp312-manylinux_2_28_x86_64")
    assert not fits(f"{abi}-{abi}-musllinux_1_2_x86_64") and not fits(f"{abi}-{abi}-win_amd64") and fits(f"{abi}-{abi}-win_amd64", "windows-x64")


def test_what_is_left_out():
    for name in ("lib/libpython3.13.so.1.0", "lib/python3.13/ensurepip/x.py", "lib/python3.13/site-packages/pip/x.py", "DLLs/tk86t.dll", "tcl/x",
                 "lib/python3.13/lib-dynload/_dbm.cpython-313-x86_64-linux-gnu.so", "Lib/__pycache__/x.pyc", "DLLs/_testcapi.pyd", "Lib/idlelib/x.py"):
        assert own.DROP.search(name), name
    for name in ("bin/python3.13", "lib/python3.13/os.py", "lib/python3.13/LICENSE.txt", "lib/python3.13/lib-dynload/_ctypes.cpython-313-x86_64-linux-gnu.so",
                 "DLLs/libssl-3-x64.dll", "DLLs/_ssl.pyd", "vcruntime140.dll", "python313.dll", "Lib/email/x.py", "lib/python3.13/tomllib/x.py"):
        assert not own.DROP.search(name), name


@pytest.mark.parametrize("platform", own.PINS)
def test_the_python_of_an_archive(tmp_path, monkeypatch, platform):
    windows = platform.startswith("windows")
    lib = "Lib" if windows else "lib/python3.13"
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w:gz") as t:
        for name in ("python.exe" if windows else "bin/python3.13", "bin/pip3", f"{lib}/os.py", f"{lib}/tkinter/x.py"):
            t.addfile(tarfile.TarInfo("python/" + name))
    wheel = io.BytesIO()
    with zipfile.ZipFile(wheel, "w") as z:
        for name in ("a/__init__.py", "a/tests/x.py", "a-1.dist-info/METADATA"):
            z.writestr(name, "")
    lock = f"""[[package]]
name = "basalt"
source = {{ virtual = "." }}
dependencies = [{{ name = "a" }}]
[[package]]
name = "a"
wheels = [{{ url = "http://x/a-1-py3-none-any.whl", hash = "sha256:{hashlib.sha256(wheel.getvalue()).hexdigest()}" }}]
"""
    (tmp_path / "root/data").mkdir(parents=True)
    (tmp_path / "root/uv.lock").write_text(lock)
    (tmp_path / "root" / own.LICENCES).write_text("texts")
    triple, _, tags = own.PINS[platform]
    monkeypatch.setitem(own.PINS, platform, (triple, hashlib.sha256(packed.getvalue()).hexdigest(), tags))
    monkeypatch.setattr(own.urllib.request, "urlopen", lambda url, timeout: io.BytesIO((wheel if url.endswith(".whl") else packed).getvalue()))
    files = own.make(tmp_path / "root", tmp_path, platform)
    python = "python/python.exe" if windows else "python/bin/python3"
    assert {rel for _, rel, _ in files} == {python, "python/LICENCES.txt", f"python/{lib}/os.py", *(
        f"python/{lib}/site-packages/{n}" for n in ("sitecustomize.py", "a/__init__.py", "a-1.dist-info/METADATA"))}
    assert [rel for _, rel, exe in files if exe] == ([] if windows else [python])


def test_another_file_than_the_pinned_one_stops_the_packing(tmp_path, monkeypatch):
    monkeypatch.setattr(own.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b"another"))
    with pytest.raises(SystemExit, match="does not match its checksum"):
        own.make(ROOT, tmp_path, "linux-x64")
