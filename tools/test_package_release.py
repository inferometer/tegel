import re
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import package_release as package


@pytest.mark.parametrize("windows", [False, True])
def test_package_holds_the_program_and_no_encoder(tmp_path, windows):
    suffix = ".exe" if windows else ""
    (tmp_path / "bin").mkdir()
    for name in ("tegel", "basalt", "basalt-vision"):
        (tmp_path / "bin" / (name + suffix)).touch()
    for rel in package.FILES + package.TOOLS + package.LINUX_FILES:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    for tree in package.TREES:
        (tmp_path / tree).mkdir(parents=True, exist_ok=True)

    assert [rel for _, rel, exe in package.members(tmp_path, windows) if exe] == [f"bin/tegel{suffix}"]


def test_package_holds_the_tools_the_server_imports():
    root = Path(__file__).resolve().parents[1]
    lines = "\n".join(p.read_text(encoding="utf-8") for p in (root / "serve").rglob("*.py") if "tests" not in p.parts)
    named = set(re.findall(r"^\s*(?:from|import) (?:tools\.)?(\w+)", lines, re.M))
    needed = {f"tools/{p.name}" for p in (root / "tools").glob("*.py") if p.stem in named and p.stem != "__init__"}
    assert needed and needed <= set(package.TOOLS)


def test_package_holds_the_pinned_client(tmp_path, monkeypatch):
    def fetch(release, platform, folder, sha256):
        assert (release.version, sha256) == (package.INFEROMETER, package.INFEROMETER_SHA256[platform])
        folder.mkdir()
        for name in ("inferometer", "ibgpu", *papers):
            (folder / name).touch()
    monkeypatch.setattr(package.bench_client, "fetch", fetch)
    papers = package.bench_client.PAPERS
    top = f"bin/inferometer-{package.INFEROMETER}/"
    assert {(rel, exe) for _, rel, exe in package.client(tmp_path, "linux-x64")} == {
        (top + "inferometer", True), (top + "ibgpu", True), (top + "LICENSE", False), (top + "THIRD_PARTY_NOTICES.md", False)}
    assert package.client(tmp_path, "windows-arm64") == []
    papers = ("LICENSE",)
    (tmp_path / "x").mkdir()
    with pytest.raises(SystemExit, match="THIRD_PARTY_NOTICES"):
        package.client(tmp_path / "x", "linux-arm64")


def test_a_client_that_differs_from_the_pin_stops_the_packing(tmp_path, monkeypatch):
    monkeypatch.setattr(package.bench_client, "read_url", lambda url, out, *_: out.write(b"another archive"))
    with pytest.raises(SystemExit, match="does not match its checksum"):
        package.client(tmp_path, "linux-x64")
    assert list(tmp_path.iterdir()) == []


def test_the_packed_converter_runs_on_its_own(tmp_path):
    root = Path(__file__).resolve().parents[1]
    for src in [root / rel for rel in package.TOOLS] + package.tree_files(root / "tools/convert"):
        to = tmp_path / src.relative_to(root)
        to.parent.mkdir(parents=True, exist_ok=True)
        to.write_bytes(src.read_bytes())
    run = subprocess.run([sys.executable, "-B", str(tmp_path / "tools/convert/convert.py"), "--help"], capture_output=True, text=True)
    assert run.returncode == 0 and "--gguf" in run.stdout, run.stderr
