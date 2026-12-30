import re
import shutil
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


def packed(tmp_path, monkeypatch, *args):
    """What main() prints for a tree of version 1.2.3 with nothing but a program in it."""
    (tmp_path / "bin").mkdir(exist_ok=True)
    (tmp_path / "bin/tegel").touch()
    (tmp_path / "CMakeLists.txt").write_text("project(basalt VERSION 1.2.3 LANGUAGES CXX)\n")
    monkeypatch.setattr(package, "members", lambda root, windows: [(root / "bin/tegel", "bin/tegel", True)])
    monkeypatch.setattr(package, "client", lambda into, platform: [])
    monkeypatch.setattr(package.package_python, "make", lambda root, into, platform: [])
    monkeypatch.setattr(sys, "argv", ["package_release", "--root", str(tmp_path), "--out", str(tmp_path / "dist"), "--cards", "gtx10", *args])
    assert package.main() == 0
    return next(iter((tmp_path / "dist").iterdir()))


@pytest.mark.parametrize("platform, end", [("linux-x64", ".tar.gz"), ("windows-x64", ".zip")])
def test_the_archive_and_its_folder_have_the_name_of_the_tag(tmp_path, monkeypatch, platform, end):
    path = packed(tmp_path, monkeypatch, "--platform", platform, "--tag", "tegel-v1.2.3")
    assert path.name == f"tegel-v1.2.3-{platform}-gtx10{end}"
    shutil.unpack_archive(path, tmp_path / "unpacked", **({"filter": "data"} if end == ".tar.gz" else {}))
    assert (tmp_path / f"unpacked/tegel-v1.2.3-{platform}-gtx10/bin/tegel").is_file()


@pytest.mark.parametrize("tag", ["v1.2.3", "v1.2.3-tegel.4", "tegel-v1.2.4", "tegel-1.2.3", "tegel-v1.2"])
def test_a_tag_that_is_not_this_version_stops_the_packing(tmp_path, monkeypatch, tag):
    with pytest.raises(SystemExit, match=re.escape(tag)):
        packed(tmp_path, monkeypatch, "--platform", "linux-x64", "--tag", tag)


def test_a_build_without_a_tag_is_named_after_the_commit(tmp_path, monkeypatch):
    monkeypatch.setattr(package.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, "abc123456\n"))
    path = packed(tmp_path, monkeypatch, "--platform", "linux-x64", "--tag", "")
    assert path.name == "tegel-v1.2.3-dev.abc123456-linux-x64-gtx10.tar.gz"


def test_the_workflow_and_the_docs_name_the_tag_that_is_packed():
    root = Path(__file__).resolve().parents[1]
    workflow = (root / ".github/workflows/release.yml").read_text(encoding="utf-8")
    assert 'tags: ["tegel-v*"]' in workflow and '"Tegel ${GITHUB_REF_NAME#tegel-v}"' in workflow
    version = re.search(r"project\(basalt VERSION (\S+)", (root / "CMakeLists.txt").read_text(encoding="utf-8"))[1]
    assert f"`tegel-v{version}-linux-x64-{package.CARDS[0]}.tar.gz`" in (root / "docs/install.md").read_text(encoding="utf-8")


def test_the_page_and_the_readme_name_the_same_basalt():
    root = Path(__file__).resolve().parents[1]
    named = re.search(r'^const BASALT = "([\d.]+)";', (root / "serve/web/app.js").read_text(encoding="utf-8"), re.M)[1]
    assert f"[Basalt](https://github.com/jesdga95/basalt) {named} " in (root / "README.md").read_text(encoding="utf-8")
    assert (root / f"docs/changelog/{named}.md").is_file()
