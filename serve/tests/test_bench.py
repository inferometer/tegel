"""`tegel bench` with a fake inferometer client and the mock engine behind the real server."""
import json
import os
import signal
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

import pytest

from serve import bench
from serve.tests.support import free_port

ROOT = Path(__file__).resolve().parents[2]
posix = pytest.mark.skipif(os.name != "posix", reason="scripts stand in for programs")

# the client: writes down what it was given, asks the server who it is, and ends as told
CLIENT = """#!{python}
import json, os, signal, sys, time, urllib.request
here = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]
with open(here + "/calls", "a") as f:
    f.write(json.dumps(args) + "\\n")
mode = open(here + "/mode").read()
service = os.environ.get("INFEROMETER_SERVER")          # as the real client: an address alone makes a run ask for a challenge
def post(path):
    urllib.request.urlopen(urllib.request.Request(service + path, data=b"", method="POST")).read()
if args[0] == "detect":
    print(json.dumps({{"gpus": [{{"vendor": "amd", "name": "iGPU"}}, {{"vendor": "nvidia", "name": "A"}}, {{"vendor": "nvidia", "name": "B"}}]}}))
    sys.exit(0)
if args[0] == "upload":
    print("Upload preview")
    if "--dry-run" not in args:
        try:
            os.kill(int(open(here + "/pid").read()), 0); print("SERVER STILL THERE")
        except ProcessLookupError:
            pass
        if "--yes" in args or input("Upload exactly this? [y/N]: ") in ("y", "yes"):
            post("/v1/submissions")
    sys.exit(0)
doc = json.load(urllib.request.urlopen(args[args.index("--endpoint") + 1] + "/health"))
with open(here + "/health", "w") as f:
    json.dump(doc, f)
out = args[args.index("--out") + 1]
def write(whole):
    with open(out, "w") as f:
        json.dump({{"complete": whole}}, f)
def stop(*_):
    write(False); sys.exit(1)
signal.signal(signal.SIGINT, stop)
if mode == "wait":
    open(here + "/ready", "w").close()
    time.sleep(60)
if mode == "fail":
    print("boom", file=sys.stderr); sys.exit(1)
write(mode != "part")
if service:
    post("/v1/challenges")
"""
# bin/tegel: `serve` starts the server of this tree, as the launcher does
TEGEL = """#!{python}
import os, sys
args = sys.argv[1:]
if args[0] == "serve":
    i = args.index("--python"); del args[i:i + 2]
    with open(os.path.dirname(os.path.abspath(__file__)) + "/pid", "w") as f:
        f.write(str(os.getpid()))
    os.chdir({root!r})
    os.execv(sys.executable, [sys.executable, "-m", "serve.server", *args[1:],
                               *([] if "--mock-engine" in args else ["--engine-bin", os.path.abspath(__file__)])])
"""


class Pc:
    def __init__(self, folder: Path):
        self.folder, self.bin = folder, folder / "bin"
        self.bin.mkdir()
        (folder / "home").mkdir()
        for name, text in (("tegel", TEGEL), ("inferometer", CLIENT)):
            (self.bin / name).write_text(text.format(python=sys.executable, root=str(ROOT)))
            (self.bin / name).chmod(0o755)
        self.mode("whole")

    def mode(self, name):
        (self.bin / "mode").write_text(name)

    def start(self, *args, terminal=None, service=""):
        env = {**os.environ, "HOME": str(self.folder / "home"), "PATH": "/usr/bin:/bin", "INFEROMETER_SERVER": service}
        streams = dict.fromkeys(("stdin", "stdout", "stderr"), terminal) if terminal is not None else \
            {"stdin": subprocess.DEVNULL, "stdout": subprocess.PIPE, "stderr": subprocess.STDOUT}
        return subprocess.Popen([sys.executable, "-m", "serve.bench", "--engine-bin", str(self.bin / "tegel"), "--started-in",
                                 str(self.folder), *args], cwd=ROOT, env=env, text=True, **streams,
                                # a script's background job ignores Ctrl+C and hands that on: the program is started as from a terminal
                                preexec_fn=(lambda: signal.signal(signal.SIGINT, signal.SIG_DFL)) if os.name == "posix" else None)

    def run(self, *args):
        p = self.start(*args)
        text = p.communicate(timeout=90)[0]
        return p.returncode, text

    def run_in_terminal(self, typed, *args, service=""):
        ours, theirs = os.openpty()
        p = self.start(*args, terminal=theirs, service=service)
        os.close(theirs)
        os.write(ours, typed.encode())
        text = b""
        while True:
            try:
                block = os.read(ours, 4096)
            except OSError:                             # the last program has closed the terminal
                break
            if not block:
                break
            text += block
        os.close(ours)
        return p.wait(60), text.decode()

    def calls(self):
        f = self.bin / "calls"
        return [json.loads(line) for line in f.read_text().splitlines()] if f.exists() else []

    def server_gone(self):
        pid = int((self.bin / "pid").read_text())
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        return False


@pytest.fixture
def pc(tmp_path):
    return Pc(tmp_path)


@posix
def test_a_run(pc):
    code, text = pc.run("--mock-engine", "--out", "r.json")
    assert code == 0, text
    assert "quick profile, 2 to 5 minutes" in text and "--profile standard also asks questions" in text
    run = next(c for c in pc.calls() if c[0] == "run")
    assert run[run.index("--profile") + 1] == "quick" and run[run.index("--engine-backend") + 1] == "cuda"
    assert run[run.index("--engine-cmd") + 1] == "tegel serve --mock-engine"
    assert run[run.index("--engine-local") + 1] == "yes" and run[run.index("--out") + 1] == str(pc.folder / "r.json")
    assert "--yes" not in run and "--upload" not in run and "--gpus" not in run
    assert json.loads((pc.bin / "health").read_text())["loaded"] is True          # not before the model is loaded
    assert ["upload", str(pc.folder / "r.json"), "--dry-run"] in pc.calls()       # the preview, and nothing sent
    assert "nothing was sent" in text and pc.server_gone()


@pytest.fixture
def service():
    """Inferometer's service on loopback: the paths it was asked for."""
    asked = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            asked.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *_a):
            pass
    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", asked
    httpd.shutdown()
    httpd.server_close()


CHALLENGE, UPLOAD = "/v1/challenges", "/v1/submissions"


@posix
@pytest.mark.parametrize("typed,args,asked,uploads", [
    ("y\n", [], [CHALLENGE, UPLOAD], []),               # a terminal: the question, and a yes sends it
    ("\n", [], [CHALLENGE], []),                        # Enter alone does not
    ("\n", ["--no-upload"], [], ["--dry-run"]),
    ("\n", ["--yes"], [], ["--dry-run"]),               # nobody would be asked, so nothing is sent
    ("\n", ["--yes", "--upload"], [CHALLENGE, UPLOAD], ["--yes"])])
def test_upload_in_a_terminal(pc, service, typed, args, asked, uploads):
    code, text = pc.run_in_terminal(typed, "--mock-engine", *args, service=service[0])
    assert code == 0, text
    assert service[1] == asked
    run, upload = (next(c for c in pc.calls() if c[0] == word) for word in ("run", "upload"))
    assert "--upload" not in run and "--server" not in run and ("--yes" in run) == ("--yes" in args)
    assert upload[2:] == uploads and "SERVER STILL THERE" not in text       # nobody's answer keeps the model in memory
    assert ("for a challenge" in text) == (CHALLENGE in asked) and ("WITHOUT A QUESTION" in text) == (uploads == ["--yes"])
    assert ("nothing was sent" in text) == (uploads == ["--dry-run"])


def test_the_service_is_named_for_a_run_that_may_be_sent(monkeypatch):
    ran = []
    monkeypatch.setattr(bench, "get", lambda *_: {"schema": "inferometer.benchinfo"})
    monkeypatch.setattr(bench, "on_this_pc", lambda _: False)
    monkeypatch.setattr(bench, "run_client", lambda words, _env: ran.append(words) or 0)
    for name in bench.SERVICE:
        monkeypatch.delenv(name, raising=False)
    for args in ([], ["--upload"]):
        bench.measure("client", "http://h", bench.parser().parse_args(["--engine-bin", "b", "--started-in", ".", *args]), Path("r.json"))
    assert "--server" not in ran[0] and ran[1][ran[1].index("--server") + 1] == bench.SERVICE_URL


@posix
@pytest.mark.parametrize("args,asked", [([], []), (["--yes"], []), (["--no-upload"], []), (["--upload", "--yes"], [CHALLENGE, UPLOAD])])
def test_upload_without_a_terminal(pc, service, args, asked):
    p = pc.start("--mock-engine", "--profile", "standard", *args, service=service[0])
    text = p.communicate(timeout=90)[0]
    assert p.returncode == 0, text
    assert service[1] == asked and "standard" in next(c for c in pc.calls() if c[0] == "run")


@posix
def test_missing_client(pc):
    (pc.bin / "inferometer").unlink()
    code, text = pc.run("--mock-engine")
    assert code == 1 and "https://inferometer.fyi/download/" in text and "--fetch-client" in text, text
    assert not (pc.bin / "pid").exists()                # said before a model loads


@posix
def test_client_fails(pc):
    pc.mode("fail")
    code, text = pc.run("--mock-engine")
    assert code == 1 and "boom" in text and "exit code 1" in text and "done" not in text and pc.server_gone(), text


@posix
def test_part_of_a_run_is_no_success(pc):
    pc.mode("part")
    code, text = pc.run("--mock-engine")
    assert code == 1 and "not complete" in text and "done" not in text, text


@posix
def test_server_does_not_start(pc):
    code, text = pc.run("--model", str(pc.folder / "none.basalt"))
    assert code == 1 and "the server did not start" in text and "file not found" in text, text
    assert not any(c[0] == "run" for c in pc.calls())


@posix
@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_stop(pc, sig):
    pc.mode("wait")
    p = pc.start("--mock-engine", "--out", "r.json")
    end = time.monotonic() + 60
    while not (pc.bin / "ready").exists():
        assert time.monotonic() < end and p.poll() is None
        time.sleep(0.05)
    p.send_signal(sig)
    if sig == signal.SIGINT:                            # a terminal sends it to the client too
        subprocess.run(["pkill", "-INT", "-P", str(p.pid), "-f", str(pc.bin / "inferometer")])
    text = p.communicate(timeout=60)[0]
    assert p.returncode == 130 and "stopped" in text and str(pc.folder / "r.json") in text, text
    assert pc.server_gone()


@posix
def test_endpoint(pc):
    key, port = "k-very-secret", free_port()
    (pc.folder / "key").write_text(key + "\n")
    server = subprocess.Popen([sys.executable, "-m", "serve.server", "--mock-engine", "--port", str(port), "--api-key", key], cwd=ROOT,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        url = f"http://127.0.0.1:{port}"
        end = time.monotonic() + 60
        while not (bench.get(url, "/health") or {}).get("loaded"):
            assert time.monotonic() < end
            time.sleep(0.1)
        code, text = pc.run("--endpoint", url + "/v1/")
        assert code == 1 and "--api-key-file" in text, text
        code, text = pc.run("--endpoint", url + "/v1/", "--api-key-file", "key")
        assert code == 0, text
        run = next(c for c in pc.calls() if c[0] == "run")
        assert run[run.index("--endpoint") + 1] == url and "--engine-cmd" not in run
        assert key not in json.dumps(pc.calls()) and key not in text
        assert server.poll() is None and not (pc.bin / "pid").exists()            # it goes on, and no other was started
        code, text = pc.run("--endpoint", url, "--gpu", "0")
        assert code == 2 and "--gpu" in text, text
    finally:
        server.terminate()
        server.wait(30)
    code, text = pc.run("--endpoint", f"http://127.0.0.1:{free_port()}")
    assert code == 1 and "no Tegel server answers" in text, text


@posix
def test_a_result_is_never_replaced(pc, monkeypatch):
    def measure(_client, _base, _a, out, _key):
        out.write_text(json.dumps({"complete": True, "run": len(list(pc.folder.glob("*.json")))}))
        return 0

    def run(*args):
        a = bench.parser().parse_args(["--engine-bin", str(pc.bin / "tegel"), "--started-in", str(pc.folder), "--endpoint", "http://127.0.0.1:1", *args])
        return bench.bench(a, [])
    monkeypatch.setattr(bench, "measure", measure)
    monkeypatch.setattr(bench.time, "strftime", lambda form: form.replace("%Y%m%d-%H%M%S", "20260102-030405"))      # one second for all
    assert [run(), run(), run("--out", "r.json")] == [0, 0, 0]
    with pytest.raises(ValueError, match="r.json: give a new file"):
        run("--out", "r.json")
    assert {f.name: json.loads(f.read_text())["run"] for f in pc.folder.glob("*.json")} == \
        {"tegel-bench-20260102-030405.json": 0, "tegel-bench-20260102-030405-2.json": 1, "r.json": 2}


def test_the_command_a_result_shows_holds_nothing_private():
    words = ["--model", "/home/anna/secret/Qwen4-UD-IQ4_XS.basalt", "--gpu", "0,1", "--gpu-mode", "split", "--max-context", "40960",
             "--kv", "int8", "--mtp", "C:\\Users\\anna\\mtp.basalt", "--alias", "anna", "--api-key", "sk-1", "--api-key-file", "/home/anna/k",
             "--host", "anna-pc", "--allowed-host=anna.lan", "--cors-origin", "https://anna.example", "--image-url-host", "anna.lan:80",
             "--image-dir", "/home/anna/pictures", "--conversation-cache-dir", "/home/anna/chats", "--session-headers", "x-anna",
             "--expert-profile", "anna", "--totals-file", "anna.json", "--no-grammar", "--vision", "dynamic", "--temperature", "0.6",
             "--kv-pool", "300k", "--script", "anna", "--unknown-to-both", "anna"]
    said = bench.public_command(words)
    assert "anna" not in said and "sk-1" not in said and "api-key" not in said and "/" not in said and "\\" not in said
    assert said.startswith("tegel serve --model Qwen4-UD-IQ4_XS.basalt --gpu 0,1 --gpu-mode split --max-context 40960 --kv int8 "
                           "--mtp mtp.basalt --alias ")
    assert "--image-dir DIR" in said and "--no-grammar --vision dynamic --temperature 0.6 --kv-pool 300k" in said


def test_no_text_flag_of_the_table_leaks():
    """Whatever flag is added to the table: a path or a name with a space never reaches the result."""
    for name in {**bench.ENGINE_FLAGS, **bench.SERVER_FLAGS}:
        if name in bench.NAMED_FILES:
            continue
        assert "anna" not in bench.public_command([f"--{name}", "/home/anna/x"]), name
        assert "anna" not in bench.public_command([f"--{name}=/home/anna/x"]), name


def test_words_of_a_config_file(tmp_path):
    (tmp_path / "m.basalt").touch()
    config = tmp_path / "c.json"
    entry = {"model": "m.basalt", "alias": "anna", "gpu": 0, "max-context": 8192, "max-running": 2}
    config.write_text(json.dumps({"version": 2, "server": {"port": 8080, "host": "0.0.0.0", "web-port": 8090, "open": True},
                                  "engine": {"kv": "int8"}, "models": [entry]}))
    words = bench.server_words(["--config", str(config), "--max-context", "4096"], "no-engine")
    groups = [" ".join(g) for g in bench.engine_groups(words)]
    assert f"--model {tmp_path / 'm.basalt'}" in groups and "--gpu 0" in groups and "--kv int8" in groups
    assert groups.count("--max-running 2") == 1 and groups.index("--max-context 4096") > groups.index("--max-context 8192")
    assert not any(g.split()[0][2:] in (*bench.NOT_HERE, "config") for g in groups)
    config.write_text(json.dumps({"version": 2, "models": [entry, {**entry, "alias": "b"}]}))
    with pytest.raises(ValueError, match="2 models"):
        bench.server_words(["--config", str(config)], "no-engine")


@pytest.mark.parametrize("words,why", [(["--port", "9000"], "--port"), (["--api-key=x"], "--api-key"), (["--gpu", "0"], "--model"),
                                       ([], "--endpoint URL")])
def test_words_that_do_not_fit(words, why):
    with pytest.raises(ValueError, match=why):
        bench.server_words(words, "no-engine")


@posix
def test_cards_by_the_clients_numbers(pc):
    client = str(pc.bin / "inferometer")
    a, b = {"name": "A", "used": False}, {"name": "B", "used": True}
    assert bench.used_cards(client, [a, b]) == "2"      # the client counts the CPU's own graphics too
    assert bench.used_cards(client, [{**a, "used": True}, b]) == "1,2"
    assert bench.used_cards(client, [b, a]) is None     # another machine's cards
    assert bench.used_cards(client, [{"name": "A"}, {"name": "B"}]) is None
    assert bench.used_cards(client, []) is None


@pytest.mark.parametrize("model,commit,said,unsaid", [
    ({"base_model": "qwen3.8-27b", "quant": "UD-Q4_K_XL", "quantizer": "Unsloth"}, "abc", ["UD-Q4_K_XL comes from the model's name"], ["does not say", "no commit"]),
    ({"quant": "UD-IQ4_XS", "quantizer": "Unsloth"}, "abc-dirty", ["does not say its base model", "abc-dirty"], ["who quantized"]),
    ({}, "", ["its base model or its quantization or who quantized it"], ["comes from"])])
def test_what_the_pack_does_not_say_is_said(capsys, model, commit, said, unsaid):
    bench.say_unknown({"model": model, "engine": {"commit": commit}}, asked=False)
    text = capsys.readouterr().err
    assert all(s in text for s in said) and not any(s in text for s in unsaid)


def test_help_says_what_yes_does(capsys):
    with pytest.raises(SystemExit):
        bench.main(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "WITHOUT ASKING" in text and "--fetch-client" in text and "--engine-bin" not in text and "--started-in" not in text
