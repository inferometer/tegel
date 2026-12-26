"""Finding and fetching the inferometer client, against a local release server."""
import hashlib
import io
import json
import os
import tarfile
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import pytest

from serve import bench_client as bc

SYSTEM = "linux-x64"
PLAIN = {"inferometer": b"#!/bin/sh\necho client\n", "ibgpu": b"helper", "LICENSE": b"MIT", "THIRD_PARTY_NOTICES.md": b"notices",
         "README.md": b"not taken"}


def tar_of(files: dict, extra=()) -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as t:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
        for info in extra:
            t.addfile(info)
    return out.getvalue()


class Releases:
    """A release server: `version` is the newest, `files` what each path under the downloads answers."""

    def __init__(self):
        self.seen, self.files, self.cut = [], {}, None
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                outer.seen.append((self.path, {k.lower(): v for k, v in self.headers.items()}))
                body = outer.files.get(self.path)
                self.send_response(200 if body is not None else 404)
                self.send_header("Content-Length", str(len(body or b"")))
                self.end_headers()
                self.wfile.write((body or b"")[:outer.cut if self.path.endswith(".tar.gz") else None])

            def log_message(self, *_a):
                pass
        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        Thread(target=self.httpd.serve_forever, daemon=True).start()

    def publish(self, version, archive=None, sums=None):
        name = bc.archive_name(version, SYSTEM)
        archive = tar_of(PLAIN) if archive is None else archive
        sums = f"{hashlib.sha256(archive).hexdigest()}  {name}\n" if sums is None else sums
        self.files["/latest"] = json.dumps({"tag_name": f"v{version}", "assets": [{"name": name, "size": len(archive)}]}).encode()
        self.files[f"/d/v{version}/{name}"] = archive
        self.files[f"/d/v{version}/checksums.txt"] = sums.encode()


@pytest.fixture
def releases(monkeypatch):
    r = Releases()
    monkeypatch.setattr(bc, "LATEST", r.base + "/latest")
    monkeypatch.setattr(bc, "DOWNLOADS", r.base + "/d")
    monkeypatch.setattr(bc, "SCHEMES", ("http",))
    monkeypatch.setattr(bc, "this_platform", lambda: SYSTEM)
    yield r
    r.httpd.shutdown()
    r.httpd.server_close()


@pytest.fixture
def pc(tmp_path, monkeypatch):
    """A PC with Tegel in bin/, an empty home and an empty PATH; returns the engine's path."""
    (tmp_path / "bin").mkdir()
    (tmp_path / "path").mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "path"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    return tmp_path / "bin" / "tegel"


class Terminal:
    def __init__(self, answer=True):
        self.answer, self.asked, self.said = answer, [], []

    def ask(self, question):
        self.asked.append(question)
        return self.answer

    def find(self, engine, allowed=False, terminal=True):
        return bc.client_for(str(engine), self.ask if terminal else None, allowed, self.said.append)


def put(folder, name="inferometer"):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(b"x")
    (folder / name).chmod(0o755)
    return str(folder / name)


def leftovers():
    root = bc.fetched_root()
    return sorted(p.name for p in root.iterdir()) if root.exists() else []


def test_download_after_one_question(releases, pc):
    releases.publish("0.2.5")
    t = Terminal()
    path = t.find(pc)
    assert len(t.asked) == 1 and "Download Inferometer 0.2.5 (0.0 MB) from github.com/inferometer/inferometer?" == t.asked[0]
    folder = bc.fetched_root() / "0.2.5"
    assert path == str(folder / "inferometer")
    assert sorted(p.name for p in folder.iterdir()) == ["LICENSE", "THIRD_PARTY_NOTICES.md", "ibgpu", "inferometer"]
    if os.name == "posix":
        assert os.access(path, os.X_OK) and os.access(folder / "ibgpu", os.X_OK)
    assert leftovers() == ["0.2.5"]
    for _path, headers in releases.seen:                # nothing about the user, the machine or the versions
        assert set(headers) <= {"host", "user-agent", "accept-encoding", "connection"} and headers["user-agent"] == "tegel"
    assert Terminal().find(pc) == path                  # the second time: no question


@pytest.mark.parametrize("sums,why", [("0" * 64 + "  inferometer_0.2.5_linux_amd64.tar.gz\n", "does not match its checksum"),
                                      ("0" * 64 + "  another.tar.gz\n", "does not name"), ("<html>", "does not name")])
def test_wrong_checksum_leaves_nothing(releases, pc, sums, why):
    releases.publish("0.2.5", sums=sums)
    with pytest.raises(bc.ClientError, match=why):
        Terminal().find(pc)
    assert leftovers() == []


def test_cut_off_download_leaves_nothing(releases, pc):
    releases.publish("0.2.5")
    releases.cut = 100
    with pytest.raises(bc.ClientError):
        Terminal().find(pc)
    assert leftovers() == []


def link(name, target):
    info = tarfile.TarInfo(name)
    info.type, info.linkname = tarfile.SYMTYPE, target
    return info


@pytest.mark.parametrize("archive", [tar_of({**PLAIN, "../../evil": b"x"}), tar_of({**PLAIN, "/tmp/evil": b"x"}),
                                     tar_of({"ibgpu": b"x"}), tar_of({"ibgpu": b"x"}, [link("inferometer", "/bin/sh")]), b"no archive"],
                         ids=["path up", "absolute path", "no client", "client is a link", "no archive"])
def test_bad_archive_is_refused(releases, pc, archive):
    releases.publish("0.2.5", archive=archive)
    with pytest.raises(bc.ClientError, match="nothing was installed"):
        Terminal().find(pc)
    assert leftovers() == [] and not list(pc.parents[1].rglob("evil"))


def test_zip_of_windows(tmp_path):
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        z.writestr("inferometer.exe", b"client")
        z.writestr("docs/more.txt", b"not taken")
    (tmp_path / "out").mkdir()
    bc.unpack(tmp_path / "a.zip", tmp_path / "out", "windows-x64")
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["inferometer.exe"]
    with zipfile.ZipFile(tmp_path / "b.zip", "w") as z:
        z.writestr("..\\evil.exe", b"x")
    with pytest.raises(bc.ClientError, match="outside"):
        bc.unpack(tmp_path / "b.zip", tmp_path / "out", "windows-x64")


def test_offline(releases, pc):
    t = Terminal()
    with pytest.raises(bc.ClientError, match=bc.PAGE):  # nothing published: the look fails as it does without a network
        t.find(pc)
    own = put(bc.fetched_root() / "0.2.4")
    assert t.find(pc) == own and not t.asked and not t.said   # with a copy at hand it is silent


def test_refused(releases, pc):
    releases.publish("0.2.5")
    with pytest.raises(bc.ClientError, match=bc.PAGE):
        Terminal(answer=False).find(pc)
    assert not any("/d/" in path for path, _ in releases.seen)


def test_no_terminal(releases, pc):
    releases.publish("0.2.5")
    with pytest.raises(bc.ClientError, match="--fetch-client"):
        Terminal().find(pc, terminal=False)
    assert releases.seen == []                          # not even a look
    t = Terminal()
    assert t.find(pc, terminal=False, allowed=True).endswith("inferometer") and not t.asked


def test_newer_release_goes_before_the_own_copies(releases, pc):
    bundled = put(pc.parent / "inferometer-0.2.5")
    releases.publish("0.2.5")
    assert Terminal().find(pc) == bundled and Terminal().find(pc, terminal=False) == bundled
    releases.publish("0.10.0")
    t = Terminal(answer=False)
    assert t.find(pc) == bundled and "Inferometer 0.10.0 is out, this is 0.2.5" in t.asked[0]
    fetched = Terminal().find(pc)
    assert fetched == str(bc.fetched_root() / "0.10.0" / "inferometer")
    assert bc.own_copy(str(pc)) == ("0.10.0", fetched)
    releases.publish("0.11.0")
    releases.files.pop(f"/d/v0.11.0/{bc.archive_name('0.11.0', SYSTEM)}")
    t = Terminal()                                      # the newer one cannot be had: on with the old one, and it says so
    assert t.find(pc) == fetched and any("going on with 0.10.0" in line for line in t.said)


def test_the_users_own_client_is_left_alone(releases, pc):
    releases.publish("9.0.0")
    put(bc.fetched_root() / "1.0.0")
    beside = put(pc.parent)
    assert Terminal().find(pc) == beside
    in_path = put(pc.parents[1] / "path")
    assert Terminal().find(pc) == in_path and releases.seen == []


def test_only_https():
    with pytest.raises(bc.ClientError, match="without https"):
        bc.read_url("http://127.0.0.1:9/x", io.BytesIO(), 10, 1)
    with pytest.raises(bc.ClientError, match="without https"):
        bc._Redirects().redirect_request(None, None, 302, "", {}, "http://example.com/x")


def test_a_download_has_an_end(releases):
    releases.files["/big"] = b"x" * 100000
    with pytest.raises(bc.ClientError, match="larger"):
        bc.read_url(releases.base + "/big", io.BytesIO(), 1000, 5)
