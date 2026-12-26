import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import package_release as package
import release_manifest as rm

SHA = "a" * 40


@pytest.mark.parametrize("windows", [False, True])
def test_package_includes_bench_device_helper(tmp_path, windows):
    suffix = ".exe" if windows else ""
    (tmp_path / "bin").mkdir()
    for name in set(package.EXECUTABLES) | {"basalt-device"}:
        (tmp_path / "bin" / (name + suffix)).touch()
    for rel in package.FILES + package.TOOLS:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    for tree in package.TREES:
        (tmp_path / tree).mkdir(parents=True, exist_ok=True)

    executables = {rel for _, rel, exe in package.members(tmp_path, windows) if exe}
    assert f"bin/basalt-bench{suffix}" in executables
    assert f"bin/basalt-device{suffix}" in executables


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


def folder(tmp_path):
    a, meta = tmp_path / "a", tmp_path / "meta"
    a.mkdir(); meta.mkdir()
    (a / "basalt-v1.2.3-linux-x64.tar.gz").write_bytes(b"abc")
    (a / "basalt-v1.2.3-windows-arm64.zip").write_bytes(b"")
    (meta / "linux-x64.json").write_text('{"cuda_version": "13.0.2"}')
    (meta / "windows-arm64.json").write_text('{"cuda_version": "13.5.0"}')
    return a, meta


def test_manifest_lists_every_asset_with_size_hash_and_toolkit(tmp_path):
    a, meta = folder(tmp_path)
    m = rm.manifest("v1.2.3", SHA, a, meta, 580)
    assert m["version"] == "1.2.3" and m["tag"] == "v1.2.3" and m["commit"] == SHA and m["min_driver"] == 580
    linux, win = m["assets"]
    assert linux["name"] == "basalt-v1.2.3-linux-x64.tar.gz" and linux["size"] == 3
    assert linux["sha256"] == hashlib.sha256(b"abc").hexdigest() and linux["cuda_version"] == "13.0.2"
    assert win["sha256"] == hashlib.sha256(b"").hexdigest() and win["cuda_version"] == "13.5.0"
    json.dumps(m)


@pytest.mark.parametrize("tag,commit", [("0.1.2", SHA), ("v1.2", SHA), ("v1.2.3", "abc")])
def test_bad_tag_or_commit(tmp_path, tag, commit):
    a, meta = folder(tmp_path)
    with pytest.raises(ValueError):
        rm.manifest(tag, commit, a, meta, 580)


def test_stray_file_missing_sidecar_and_empty_folder(tmp_path):
    a, meta = folder(tmp_path)
    (meta / "windows-arm64.json").unlink()
    with pytest.raises(ValueError, match="no.*toolkit"):
        rm.manifest("v1.2.3", SHA, a, meta, 580)
    (meta / "windows-arm64.json").write_text('{"cuda_version": "13.5.0"}')
    (a / "notes.txt").write_text("x")
    with pytest.raises(ValueError, match="not a release archive"):
        rm.manifest("v1.2.3", SHA, a, meta, 580)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no files"):
        rm.manifest("v1.2.3", SHA, empty, meta, 580)
