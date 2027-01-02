"""A model from a Hugging Face link: hostile links, answers, headers and redirects, on a small stand-in for the site. The converter is the
real one; the GGUF is its tiny test model. No network."""
import hashlib
import json
import struct
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from serve import setup as guided, setup_fetch as fetching, setup_link as linked, setup_models as table, setup_packs, setup_text as words
from serve.tests.test_setup import ENGINE, R3070, arrive, posix, report

ROOT = Path(__file__).resolve().parents[2]
COMMIT = "c" * 40
GROUPS = [["Q8_0", "IQ2_S", "IQ2_XXS", "Q4_K"], ["NVFP4"]]


# ---- the text

@pytest.mark.parametrize("text, revision, path", [
    ("unsloth/Some-Model-GGUF", "main", None), ("  https://huggingface.co/unsloth/Some-Model-GGUF/ ", "main", None),
    ("https://huggingface.co/unsloth/Some-Model-GGUF/tree/v1.0", "v1.0", None),
    ("https://huggingface.co/unsloth/Some-Model-GGUF/tree/main/UD-Q4_K", "main", "UD-Q4_K"),
    ("https://huggingface.co/unsloth/Some-Model-GGUF/blob/main/x/m-Q4_K.gguf?download=true#top", "main", "x/m-Q4_K.gguf")])
def test_what_a_link_names(text, revision, path):
    assert linked.parse(text) == {"repo": "unsloth/Some-Model-GGUF", "revision": revision, "path": path}


@pytest.mark.parametrize("text", [
    "", "model", "http://huggingface.co/a/b", "https://evil.example/a/b", "https://huggingface.co.evil.example/a/b", "https://huggingface.co@evil.example/a/b",
    "https://user:pw@huggingface.co/a/b", "https://huggingface.co:8080/a/b", "HTTPS://HUGGINGFACE.CO/a/b", "//evil.example/a/b", "file:///etc/passwd",
    "a/..", "../b", "https://huggingface.co/a/b/tree/main/../../c", "https://huggingface.co/a/b/resolve/main/%2e%2e/x.gguf", "https://huggingface.co/a%2Fb/c",
    "https://huggingface.co/a/b/blob/main/x\\y.gguf", "a/b\nHost: evil", "a/b/c", "https://huggingface.co/a/b/settings", "https://huggingface.co/datasets/a",
    "a/b/tree/main/" + "x/" * 20 + "y", "a/" + "b" * 2000, "a /b", "-a/b", "\u0430/b"])
def test_other_text_is_refused(text):
    with pytest.raises(ValueError, match="no link to a model"):
        linked.parse(text)


@pytest.mark.parametrize("url, good", [
    ("https://cas-bridge.xethub.hf.co/x?sig=1", True), ("https://cdn-lfs-us-1.hf.co/x", True), ("https://huggingface.co/x", True),
    ("http://cdn-lfs.hf.co/x", False), ("https://hf.co.evil.example/x", False), ("https://evilhf.co/x", False), ("https://a@cdn.hf.co/x", False),
    ("https://cdn.hf.co:8443/x", False), ("https://cdn.hf.co:x/x", False), ("http://127.0.0.1:8080/x", False), ("file:///etc/passwd", False)])
def test_where_a_download_may_be_sent_on_to(url, good):
    assert fetching.allowed(url) is good


# ---- the site

class Site(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        s = self.server
        s.asked.append(self.path)
        path = urllib.parse.unquote(self.path.split("?")[0])
        if s.code:
            return self.send_error(s.code)
        if path.startswith("/api/"):
            body, status = json.dumps(s.api).encode(), 200
        elif s.redirect:
            self.send_response(302)
            self.send_header("Location", s.redirect)
            self.send_header("Content-Length", "0")
            return self.end_headers()
        else:
            data = s.files.get(path.split(f"/resolve/{COMMIT}/")[-1])
            if data is None:
                return self.send_error(404)
            first, last = ((self.headers.get("Range") or "bytes=0-")[6:]).split("-")
            body, status = data[int(first):int(last) + 1 if last else None], 206 if self.headers.get("Range") else 200
            s.sent += len(body)
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def sibling(path, data, sha=None):
    return {"rfilename": path, "size": len(data), "lfs": {"sha256": sha or hashlib.sha256(data).hexdigest(), "size": len(data)}}


@pytest.fixture
def site(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Site)
    server.asked, server.files, server.code, server.redirect, server.sent = [], {}, 0, None, 0

    def hold(files, **more):
        server.files = files
        server.api = {"sha": COMMIT, "gated": False, "private": False, "cardData": {"license": "apache-2.0"},
                      "siblings": [sibling(k, v) for k, v in files.items()], **more}
    server.hold = hold
    hold({})
    Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(fetching, "HUB", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(fetching, "PAUSES_S", (0,))
    yield server
    server.shutdown()
    server.server_close()


def look(text="a/M-GGUF"):
    return linked.look(linked.parse(text), table.load())


def test_what_a_repository_offers(site):
    parts = {f"Q8_0/M-Q8_0-0000{i}-of-00003.gguf": b"8" * (30 + i) for i in (3, 1, 2)}
    site.hold({"README.md": b"x", "M-UD-IQ2_S.gguf": b"2" * 40, "M-BF16.gguf": b"f" * 200, "mmproj-F16.gguf": b"m", "MTP/M-Q8_0.gguf": b"d", "dflash-M-Q4_K.gguf": b"d",
               "M-Q6_K-00001-of-00002.gguf": b"a part is missing", **parts})
    found = {m["quant"]: m for m in look()}
    assert set(found) == {"UD-IQ2_S", "Q8_0"} and [m["quant"] for m in look("https://huggingface.co/a/M-GGUF/blob/main/M-BF16.gguf")] == ["BF16"]
    big = found["Q8_0"]["source"]
    assert [f["path"][-19:] for f in big["files"]] == [f"-0000{i}-of-00003.gguf"[-19:] for i in (1, 2, 3)]
    assert big["revision"] == COMMIT and big["licence"] == "apache-2.0" and big["files"][0]["to"].startswith("a--M-GGUF/Q8_0/")
    assert fetching.address(big, big["files"][0]) == f"{fetching.HUB}/a/M-GGUF/resolve/{COMMIT}/Q8_0/M-Q8_0-00001-of-00003.gguf"
    assert [m["quant"] for m in look("https://huggingface.co/a/M-GGUF/blob/main/M-UD-IQ2_S.gguf")] == ["UD-IQ2_S"]
    assert [m["quant"] for m in look("https://huggingface.co/a/M-GGUF/tree/main/Q8_0")] == ["Q8_0"]
    with pytest.raises(fetching.FetchError, match="no GGUF file"):
        look("https://huggingface.co/a/M-GGUF/blob/main/other.gguf")


def test_a_file_of_the_table_is_offered_as_the_tables(site):
    entry = next(m for m in table.load() if m["id"] == "qwen4/UD-IQ4_XS")
    site.hold({}, siblings=[{"rfilename": f["path"], "size": f["bytes"], "lfs": {"sha256": f["sha256"]}} for f in entry["source"]["files"]])
    assert [m["id"] for m in look()] == ["qwen4/UD-IQ4_XS"] and "estimate" not in look()[0]


@pytest.mark.parametrize("code, more, text", [
    (401, {}, "private"), (403, {}, "By hand"), (404, {}, "404"), (0, {"gated": "manual"}, "asks for a login"), (0, {"sha": "../x"}, "names no commit"),
    (0, {"siblings": None}, "cannot be read"), (0, {"siblings": [{"rfilename": "model.safetensors"}]}, "no GGUF files"),
    (0, {"siblings": [sibling(p, b"x") for p in ("../m.gguf", "/etc/m.gguf", "a/../../m.gguf", "C:\\m.gguf", "a\\m.gguf", ".hidden/m.gguf", "a//m.gguf", "m\n.gguf")]}, "whole model"),
    (0, {"siblings": [sibling("m.gguf", b"x", "0" * 63), {**sibling("n.gguf", b"x"), "size": -1}, {"rfilename": "o.gguf", "size": 5}]}, "whole model")])
def test_answers_that_offer_nothing(site, code, more, text):
    site.hold({}, **more)
    site.code = code
    with pytest.raises(fetching.FetchError, match=text):
        look()


def test_a_licence_is_only_a_name(site):
    site.hold({"m-Q8_0.gguf": b"x"}, cardData={"license": "other", "license_name": "\x1b[31mmy<b>licence\n" + "x" * 500})
    assert look()[0]["source"]["licence"] == ("31mmyblicence" + "x" * 60)[:60]


# ---- the header

def head(kv=b"", tensors=0, pairs=0, magic=b"GGUF", version=3):
    return magic + struct.pack("<IQQ", version, tensors, pairs) + kv


def text(s):
    return struct.pack("<Q", len(s)) + s


BROKEN = {"no GGUF": b"<html>" * 100, "an old version": head(version=1), "too short": head()[:10], "a key of 2^60 bytes": head(struct.pack("<Q", 1 << 60), pairs=1),
          "2^62 pairs": head(pairs=1 << 62), "an unknown type": head(text(b"k") + struct.pack("<I", 99), pairs=1),
          "an array of 2^50": head(text(b"k") + struct.pack("<IIQ", 9, 4, 1 << 50), pairs=1),
          "a tensor of 2^31 dimensions": head(text(b"t") + struct.pack("<I", 1 << 31), tensors=1),
          "data behind the file's end": head(text(b"general.alignment") + struct.pack("<II", 4, 1 << 31)
                                             + text(b"t") + struct.pack("<IQIQ", 1, 4, 0, 0), pairs=1, tensors=1)}


@pytest.mark.parametrize("why", BROKEN)
def test_a_broken_header_is_refused(site, tmp_path, why):
    data = BROKEN[why]
    site.files = {"m.gguf": data}
    with pytest.raises(fetching.FetchError, match="no GGUF file that Tegel can read"):
        linked.header(f"{fetching.HUB}/a/b/resolve/{COMMIT}/m.gguf", len(data), tmp_path / "m.gguf", lambda: False)
    assert not (tmp_path / "m.gguf").exists()


def test_a_header_that_does_not_end_is_not_read_for_ever(site, tmp_path, monkeypatch):
    monkeypatch.setattr(fetching, "HEAD_MAX", 1 << 20)
    monkeypatch.setattr(fetching, "HEAD_STEP", 1 << 18)
    site.files = {"m.gguf": head(text(b"k") + struct.pack("<IIQ", 9, 8, 1 << 40), pairs=1) + bytes(3 << 20)}
    with pytest.raises(fetching.FetchError, match="too long"):
        linked.header(f"{fetching.HUB}/a/b/resolve/{COMMIT}/m.gguf", 3 << 20, tmp_path / "m.gguf", lambda: False)
    assert site.sent <= 1 << 20


@pytest.mark.parametrize("to", ["http://127.0.0.1:9/x", "https://evil.example/x", "file:///etc/passwd"])
def test_a_redirect_elsewhere_is_not_followed(site, tmp_path, to):
    site.redirect = to
    with pytest.raises(fetching.FetchError, match="not its own|not allowed"):
        fetching.fetch(f"{fetching.HUB}/a/b/resolve/{COMMIT}/m.gguf", tmp_path / "m", 5, "0", lambda on: None, lambda n: None, lambda: False)
    with pytest.raises(fetching.FetchError, match="not its own|not allowed"):
        linked.header(f"{fetching.HUB}/a/b/resolve/{COMMIT}/m.gguf", 5, tmp_path / "m", lambda: False)


def test_the_experts_the_program_does_not_read():
    def why(*types):
        return table.experts_refused([["Q8_0"] * 3, list(types)], GROUPS)
    assert why("Q4_K", "Q4_K", "IQ2_S") == "" and "Q2_0" in why("Q2_0", "Q2_0", "Q8_0")
    assert why("IQ2_S", "IQ2_XXS", "Q4_K") == "" and "Q8_0 with Q2_0" in why("Q8_0", "Q2_0", "Q8_0")
    assert "NVFP4 with Q8_0" in why("NVFP4", "NVFP4", "Q8_0") and "NVFP4 with Q8_0" in why("NVFP4", "Q8_0", "Q8_0")


def test_the_arguments_come_from_the_family():
    def of(arch, width, layers, context=262144):
        facts = {"general.architecture": arch, f"{arch}.embedding_length": width, f"{arch}.block_count": layers, f"{arch}.context_length": context}
        return linked.with_family({"name": "M", "two-cards": "split"}, linked.family(facts, table.load()), facts)
    qwen4, small = of("qwen4exp", 2048, 41), of("qwen35", 2560, 13)
    assert qwen4["convert"] == ["--compat-bf16", "--no-vision", "--name", "M"] and qwen4["context"] == 262144
    assert qwen4["takes"] == table.load()[0]["takes"] and "drafter" not in small
    assert small["takes"] == {"context-kib": pytest.approx(6.8), "card-mib": 550, "lent-mib": 0}        # half as wide, a fifth of the layers
    assert qwen4["drafter"] == table.load()[0]["drafter"] and "drafter" not in of("qwen4exp", 1024, 41)     # it is made for one width
    assert [table.context_of(of("qwen35", 2560, 13, n)) for n in (40960, 1 << 20, None, 0, "x", True, -5)] == [40960] + [131072] * 6
    assert "drafter" not in of("muse-glimmer", 6656, 52) and linked.family({"general.architecture": "new"}, table.load()) is None


# ---- the whole way

@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "convert")]
    import make_tiny_qwen35_pack as M
    return M.build_gguf(tmp_path_factory.mktemp("tiny") / "t.gguf").read_bytes()


@pytest.fixture
def link_pc(site, tmp_path, monkeypatch):
    from serve.config import ENGINE_FLAGS
    from serve.util import vram
    monkeypatch.setattr(vram, "processes", lambda index: [])        # not those of the PC that the tests run on
    (tmp_path / "report").write_text(json.dumps({**report(R3070), "models": ["qwen35", "qwen4exp"], "expert_types": GROUPS}))
    engine = tmp_path / "tegel"
    engine.write_text(ENGINE.format(python=sys.executable, report=str(tmp_path / "report"), flags="\n".join("--" + k for k in ENGINE_FLAGS)))
    engine.chmod(0o755)
    monkeypatch.setattr(guided, "SPARE", 0)
    s = guided.Setup(str(engine), tmp_path / "models", tmp_path / "basalt_config.json")
    s.check()
    arrive(s, "choose")
    yield s
    s.cancel()


@posix
def test_from_a_link_to_the_settings(link_pc, site, tiny, tmp_path):
    site.hold({"Tiny-Q8_0.gguf": tiny})
    link_pc.look("a/Tiny-GGUF")
    view = arrive(link_pc, "choose")
    model = view["models"][-1]
    assert view["found"] == model["id"] == "a/Tiny-GGUF" and model["about"] == "From a on Hugging Face"
    size = model["sizes"][0]
    assert size["estimate"] and (size["takes"], size["verdict"]) == ("4.0 GB VRAM and RAM without the chat", "Should fit")
    assert "makes a file" not in size["download_text"]                      # its size is not known yet
    link_pc.begin(size["id"])
    confirmed = arrive(link_pc, "confirm")["chosen"]                        # now it is, and nothing is downloaded before the yes
    assert not (tmp_path / "models/a--Tiny-GGUF").exists() and confirmed["pack_bytes"] > 5 * len(tiny)
    assert confirmed["download_text"] == f"Downloads 2 MB and makes a file of {words.gb(confirmed['pack_bytes'])} from it"
    link_pc.begin(confirmed["id"])
    view = arrive(link_pc, "settings")
    assert (tmp_path / "models/a--Tiny-Q8_0.basalt").stat().st_size == confirmed["pack_bytes"]
    assert "memory" in link_pc.model and "estimate" not in link_pc.model
    assert (tmp_path / "models/a--Tiny-Q8_0.basalt").is_file() and "a--Tiny-GGUF/Tiny-Q8_0.gguf" in view["can_delete"][0]
    link_pc.save("recommended")
    assert json.loads(link_pc.config.read_text())["models"][0] == {"model": "models/a--Tiny-Q8_0.basalt", "alias": "tiny", "gpu": "0", "max-context": 131072,
                                                                    "ram-reserve-mib": 6553}
    link_pc.state = guided.SETTINGS
    link_pc.delete_sources()
    assert sorted(p.name for p in (tmp_path / "models").iterdir()) == [".setup.lock", "a--Tiny-Q8_0.basalt"]


@posix
def test_the_part_for_pictures_is_added_to_the_pack(link_pc, site, tiny, tmp_path, monkeypatch):
    from tools.model_file import ModelFile, append_section
    from tools.gguf_writer import GGUFWriter
    w = GGUFWriter()
    w.add("general.architecture", "clip")
    w.add_raw("v.x", [2500], "F32", bytes(10000))
    w.write(tmp_path / "mm")
    part = (tmp_path / "mm").read_bytes()
    source = {"repo": "a/Tiny-GGUF", "revision": COMMIT, "files": [{"path": "mm.gguf", "bytes": len(part), "sha256": hashlib.sha256(part).hexdigest()}]}
    known = [{**m, "pictures": {"card-mib": [10, 20], "source": source}} if m["arch"] == "qwen35" else m for m in table.load()]
    monkeypatch.setattr(table, "load", lambda: known)
    site.hold({"Tiny-Q8_0.gguf": tiny})
    site.files["mm.gguf"] = part
    link_pc.look("a/Tiny-GGUF")
    link_pc.begin(arrive(link_pc, "choose")["models"][-1]["sizes"][0]["id"])
    view = arrive(link_pc, "use")
    assert "uses" not in view and "one more part of 10 KB" in view["pictures"]["text"] and "borrows 10 to 20 MB" in view["pictures"]["text"]
    without, with_it = view["downloads"][0]
    assert without.endswith("from it") and with_it == without.replace(" and makes", ", makes") + " and adds the part for pictures"
    link_pc.answer("mix", False)
    assert link_pc.use is None                                              # nobody was asked what it is for, so none is recorded
    arrive(link_pc, "settings")
    pack, undo = tmp_path / "models/a--Tiny-Q8_0.basalt", tmp_path / "models/.a--Tiny-Q8_0.basalt.undo"
    before = pack.read_bytes()
    assert "vision" not in link_pc.changed("recommended", {})

    def again(pictures):
        link_pc.back()
        link_pc.begin(link_pc.found[0]["id"])
        view = link_pc.view()
        link_pc.answer("mix", False, pictures)
        return view

    def cut_off(*_):
        append_section(str(pack), "vision/mmproj", str(tmp_path / "models/a--Tiny-GGUF/Tiny-Q8_0.gguf"), b"{}", str(undo))
        raise fetching.Stopped
    with pytest.raises(fetching.Stopped):                                   # as if the PC had gone off then
        cut_off()
    again(False)
    arrive(link_pc, "settings")
    assert pack.read_bytes() == before and not undo.exists()
    with monkeypatch.context() as m:
        m.setattr(link_pc, "_tool", cut_off)
        again(True)
        arrive(link_pc, "choose")
    assert pack.read_bytes() == before and not undo.exists()
    link_pc.back()
    link_pc.begin(link_pc.found[0]["id"])
    plain = link_pc.model
    with monkeypatch.context() as m:                                        # no room for the part in the pack: the answer is refused
        m.setattr(link_pc, "_disk_free", lambda: len(part) // 2)
        for _ in range(2):
            with pytest.raises(guided.SetupError, match="cannot be set up here"):
                link_pc.answer("mix", False, True)
            assert link_pc.model is plain and not link_pc.pictures and link_pc.view()["state"] == "use"
    monkeypatch.setattr(link_pc, "_disk_free", lambda: len(part) + len(part) // 2)     # its file is there already: room for one more copy is enough
    elsewhere = tmp_path / "elsewhere.basalt"                               # the pack lies on another disk, and here is a link to it
    pack.rename(elsewhere)
    pack.symlink_to(elsewhere)
    asked = again(True)
    after = arrive(link_pc, "settings")
    assert f"{pack.name} is a link, so a yes changes the file it points to: {elsewhere}." in asked["pictures"]["text"]
    assert "is a link" not in view["pictures"]["text"] and pack.is_symlink()
    assert asked["downloads"][0] == ["", "The files are downloaded. Adds the part for pictures"] and after["can_delete"] == ["mm.gguf (10 KB)"]
    assert ModelFile(str(pack)).read("vision/mmproj") == part and not undo.exists()
    assert {k: v for k, v in ModelFile(str(pack)).sections.items() if k not in ("meta", "vision/mmproj")}.items() < _sections(before, tmp_path).items()
    link_pc.save("recommended")
    assert json.loads(link_pc.config.read_text())["models"][0]["vision"] == "dynamic"
    asked = again(True)
    assert asked["downloads"][0] == ["", ""] and "already: 10 KB" in asked["pictures"]["text"] and "is a link" not in asked["pictures"]["text"]


def _sections(pack: bytes, folder: Path) -> dict:
    from tools.model_file import ModelFile
    (folder / "before.basalt").write_bytes(pack)
    return ModelFile(str(folder / "before.basalt")).sections


@posix
@pytest.mark.parametrize("change, why", [
    (lambda d: d.replace(b"qwen35", b"qwen99"), "architecture qwen99"),
    (lambda d: d.replace(struct.pack("<I", 2) + struct.pack("<QQ", 256, 256) + struct.pack("<I", 8), struct.pack("<I", 2) + struct.pack("<QQ", 256, 256) + struct.pack("<I", 34), 1),
     "cannot use Tiny")])
def test_a_file_that_cannot_be_used_is_not_downloaded(link_pc, site, tiny, tmp_path, change, why):
    data = change(tiny)
    assert data != tiny
    site.hold({"Tiny-Q8_0.gguf": data + bytes(8 << 20)})
    link_pc.look("a/Tiny-GGUF")
    link_pc.begin(arrive(link_pc, "choose")["models"][-1]["sizes"][0]["id"])
    error = arrive(link_pc, "failed")["error"]
    assert why in error and "Nothing was downloaded" in error
    assert site.sent <= fetching.HEAD_STEP and sorted(p.name for p in (tmp_path / "models").iterdir()) == []
    link_pc.back()
    assert link_pc.view()["found"] == "a/Tiny-GGUF"


@posix
def test_the_disk_is_judged_by_the_size_in_the_header(link_pc, site, tiny, tmp_path, monkeypatch):
    disk = [6 * len(tiny)]                                                  # room for the download and as much again, not for the pack
    monkeypatch.setattr(link_pc, "_disk_free", lambda: disk[0])
    site.hold({"Tiny-Q8_0.gguf": tiny})
    link_pc.look("a/Tiny-GGUF")
    size = arrive(link_pc, "choose")["models"][-1]["sizes"][0]
    assert size["fit"] == table.GOOD
    link_pc.begin(size["id"])
    assert "Does not fit: needs 14 MB of disk, 11 MB are free" in arrive(link_pc, "failed")["error"]
    disk[0] = 100 * len(tiny)                                               # with room made for it, the yes is still asked for
    link_pc.retry()
    assert link_pc.view()["state"] == "confirm"
    disk[0] = 6 * len(tiny)
    link_pc.back()
    assert link_pc.view()["models"][-1]["size"] is None and not (tmp_path / "models/a--Tiny-GGUF").exists()
    here = tmp_path / "models/a--Tiny-GGUF/Tiny-Q8_0.gguf"                  # what is downloaded already needs no more room
    here.parent.mkdir()
    here.with_name(here.name + ".part").write_bytes(tiny[:1000])
    assert link_pc._still_needed(link_pc.found[0]) == len(tiny) - 1000 + link_pc.found[0]["pack-bytes"]
    here.write_bytes(tiny)
    disk[0] = link_pc.found[0]["pack-bytes"]
    size = link_pc.view()["models"][-1]["sizes"][0]
    assert size["fit"] == table.GOOD and size["size"] == "Downloaded" and size["download_text"].startswith("The files are downloaded")


@posix
def test_a_pack_of_a_link_is_there_the_next_time(link_pc, site, tiny, tmp_path, monkeypatch):
    site.hold({"Tiny-Q8_0.gguf": tiny})
    link_pc.look("a/Tiny-GGUF")
    link_pc.begin(arrive(link_pc, "choose")["models"][-1]["sizes"][0]["id"])
    link_pc.begin(arrive(link_pc, "confirm")["chosen"]["id"])
    arrive(link_pc, "settings")
    made, asked = link_pc.model, len(site.asked)
    (tmp_path / "models/broken.basalt").write_bytes(b"BASALTMF" + bytes(100))
    again = guided.Setup(link_pc.engine_bin, link_pc.models_dir, link_pc.config)
    monkeypatch.setattr(again, "_disk_free", lambda: 0)
    again.check()
    rows = arrive(again, "choose")["models"]
    first = rows[0]
    assert [m["id"] for m in rows if m["installed"]] == ["pack/a--Tiny-Q8_0.basalt"] == [first["size"]] and not any(m["size"] for m in rows[1:])
    assert (first["name"], first["title"], first["about"], first["verdict"]) == ("Tiny", "Q8_0 by a", "a--Tiny-Q8_0.basalt", "Fits")
    again.begin(first["size"])
    view = arrive(again, "settings")                                        # nothing to download, to convert or to ask Hugging Face
    assert view["can_delete"] == [] and len(site.asked) == asked
    assert {k: again.model[k] for k in ("memory", "takes", "context", "two-cards", "expert-types")} == {
        k: made[k] for k in ("memory", "takes", "context", "two-cards")} | {"expert-types": []}
    again.save("recommended")
    assert json.loads(again.config.read_text())["models"][0]["model"] == "models/a--Tiny-Q8_0.basalt"
    again.back()
    again.look("a/Tiny-GGUF")                                               # behind its link it is marked, and not downloaded again
    size = arrive(again, "choose")["models"][-1]["sizes"][0]
    assert size["installed"] and not size["estimate"]
    again.begin(size["id"])
    arrive(again, "settings")
    (tmp_path / "models/a--Tiny-Q8_0.basalt").rename(tmp_path / "models/Tiny-Q8_0.basalt")      # a pack whose name the table had once
    row = guided.Setup(link_pc.engine_bin, link_pc.models_dir, link_pc.config)
    row.check()
    first = arrive(row, "choose")["models"][0]
    assert (first["installed"], first["title"], first["about"], first["verdict"]) == (True, "Q8_0", "Tiny-Q8_0.basalt", "Fits")


@posix
def test_a_pack_of_a_link_that_was_not_compared(link_pc, site, tiny, tmp_path):
    site.hold({"Q8/Tiny-Q8_0.gguf": tiny})
    link_pc.look("a/Tiny-GGUF")
    link_pc.begin(arrive(link_pc, "choose")["models"][-1]["sizes"][0]["id"])
    link_pc.begin(arrive(link_pc, "confirm")["chosen"]["id"])
    arrive(link_pc, "settings")
    pack, asked = tmp_path / "models/a--Tiny-Q8_0.basalt", len(site.asked)
    new, good = pack.with_name(pack.name + ".unchecked"), pack.read_bytes()

    def start():
        again = guided.Setup(link_pc.engine_bin, link_pc.models_dir, link_pc.config)
        again.check()
        return again, arrive(again, "choose")["models"][0]
    pack.rename(new)
    again, first = start()                                                  # without the link: the pack names the files it was made from
    assert first["installed"] and "not yet compared" in first["about"]
    again.begin(first["size"])
    assert "a--Tiny-GGUF/Q8/Tiny-Q8_0.gguf" in arrive(again, "settings")["can_delete"][0] and pack.read_bytes() == good and not new.exists()
    pack.unlink()
    at = good.index(tiny[-4096:])
    new.write_bytes(good[:at] + bytes([good[at] ^ 1]) + good[at + 1:])      # a damaged one is deleted, and made again from the same files
    again, first = start()
    again.begin(first["size"])
    assert "it was deleted" in arrive(again, "failed")["error"] and not new.exists() and not pack.exists()
    again.retry()
    arrive(again, "settings")
    assert pack.stat().st_size == len(good) and len(site.asked) == asked
    pack.rename(new)
    (tmp_path / "models/a--Tiny-GGUF/Q8/Tiny-Q8_0.gguf").unlink()
    again, first = start()
    assert not first["installed"] and new.name in again.view()["leftovers"][0]


def test_a_pack_names_its_family_by_either_name(tmp_path):
    kv = {"general.architecture": "mistral5", "mistral5.embedding_length": 3072, "mistral5.block_count": 72, "mistral5.context_length": 1 << 20}
    facts = setup_packs._facts({"gguf_kv": kv, "geometry": {"gguf_block_count": 40}}, table.load())
    assert facts == {"general.architecture": "nemochonk", "nemochonk.embedding_length": 3072, "nemochonk.block_count": 40,
                     "nemochonk.context_length": 1 << 20}
    assert setup_packs._facts({"gguf_kv": {"general.architecture": "new"}}, table.load()) is None


@posix
def test_a_look_that_fails_can_be_repeated(link_pc, site, tiny):
    with pytest.raises(guided.SetupError, match="This is no link"):
        link_pc.look("https://evil.example/a/b")
    assert site.asked == [] and link_pc.view()["state"] == "choose"
    site.code = 401
    link_pc.look("a/Tiny-GGUF")
    assert "private" in arrive(link_pc, "failed")["error"]
    site.code = 0
    site.hold({"Tiny-Q8_0.gguf": tiny})
    link_pc.retry()
    assert arrive(link_pc, "choose")["found"] == "a/Tiny-GGUF"
