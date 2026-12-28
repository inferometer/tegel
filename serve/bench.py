"""Measure this machine with the Inferometer benchmark (https://inferometer.fyi).

    tegel bench --model FILE.basalt [--gpu 0,1 --gpu-mode split] [--max-context N] ...
    tegel bench --config FILE
    tegel bench --endpoint URL

The first two start a server of their own on a free port of this PC, wait until the model is loaded, run the inferometer client
against it and stop the server again. Every option not listed here is one of tegel serve's or the engine's. --endpoint
measures a Tegel server that runs already and leaves it running.

After the run, with the server stopped, the client shows the result and asks whether to upload it: only a yes sends it. --no-upload keeps it on this PC."""
from __future__ import annotations

import argparse
import http.client
import itertools
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from serve import bench_client, flag_table
from serve.config import ENGINE_FLAGS, SERVER_FLAGS, build_parser, engine_groups, model_settings, parser_arguments, secret_name
from serve.engine import lifeline
from serve.engine.vision import flag_refused
from serve.security import LOOPBACK_NAMES, api_key_from_file, api_key_of, lan_addresses
from serve.util.config_json import load_config_json

# what a server that lives for one benchmark has no use for: refused on the command line, left out of a config file
NOT_HERE = ("host", "port", "web-host", "web-port", "open", "alias", "api-key", "api-key-file", "totals-file", "totals-reset",
            "lazy", "gpu-plan")
NAMED_FILES = ("model", "mtp")              # the files a result may name, without their folder
ABOUT = {"quick": "2 to 5 minutes once the model has loaded", "standard": "15 to 35 minutes on older cards",
         "full": "an hour or more"}
CLIENT_KEY = "INFEROMETER_ENGINE_API_KEY"   # where the client reads the key, which keeps it out of the process list
STOP_S = 60                                 # seconds a server gets to end its engine
CLIENT_STOP_S = 10                          # seconds the client gets to write what it has after Ctrl+C
SERVICE = ("INFEROMETER_SERVER", "INFEROMETER_BASE_URL")    # where the client reads another service's address
SERVICE_URL = "https://api.inferometer.fyi"                 # its own; named, it makes a run ask for a challenge
LOG_TAIL = 15
# A load may take so many seconds, and more for the bytes of the file at the speed of a slow drive; the size of a file that is not known.
LOAD_S, LOAD_RATE, UNKNOWN = 600, 30e6, 150 << 30


class BenchError(Exception):
    """Why there is no measurement, in words for the user."""


class Ended(KeyboardInterrupt):
    """A stop that reached this process alone, not the client beside it."""


def say(text: str) -> None:
    print(f"tegel bench: {text}", file=sys.stderr, flush=True)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="tegel bench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    for key, entry in flag_table.load()["measure"].items():
        ap.add_argument(f"--{key}", **parser_arguments(key, entry))
    return ap


def names(words: list[str]) -> list[str]:
    return [g[0].partition("=")[0].removeprefix("--") for g in engine_groups(words)]


def server_words(given: list[str], engine_bin: str) -> list[str]:
    """The options of the server to start: the command line's, after a config file's one model written out."""
    if stray := [n for n in names(given) if n in NOT_HERE]:
        raise ValueError(f"--{stray[0]}: tegel bench starts a server of its own, for this PC only: leave it out")
    settings = model_settings(build_parser(), given, lambda path, group: flag_refused(engine_bin, path, group))
    if len(settings) != 1:
        raise ValueError(f"--config names {len(settings)} models and tegel bench measures one: give a file with one model")
    a, argv, file_words, _ = settings[0]
    if not a.model and not a.mock_engine:
        raise ValueError("give --model FILE.basalt, or --endpoint URL for a server that runs already")
    if not a.config:
        return given
    groups = engine_groups(argv[:len(argv) - len(given)] + file_words)
    groups += [g for g in engine_groups(given) if g[0].partition("=")[0] != "--config"]
    groups = [g for i, g in enumerate(groups) if g not in groups[i + 1:]]
    return [w for g in groups for w in g if g[0].removeprefix("--") not in NOT_HERE]


def public_value(name: str, value: str) -> str:
    """A setting's value as a result may show it: a number, a choice or a format's name. Any other text (a path, a host, a name)
    is replaced by what the help calls it."""
    if name in NAMED_FILES:
        return re.split(r"[/\\]", value)[-1]
    engine, server = (flag_table.facts(t.get(name, {})) for t in (ENGINE_FLAGS, SERVER_FLAGS))
    if name in ENGINE_FLAGS:
        plain = re.search(r"FILE|PATH|DIR|^P$", engine.get("value", "")) is None
    else:
        plain = "choices" in server or server.get("type", "image-url-host") != "image-url-host"
    if plain and re.fullmatch(r"[\w.,:=+-]{1,64}", value, re.ASCII):
        return value
    called = re.search(r"[A-Z]+", engine.get("value") or server.get("value") or "")
    return called[0] if called else "VALUE"


def public_command(words: list[str]) -> str:
    """The start command as the result records it: no secret, and no private text."""
    out = ["tegel", "serve"]
    for flag, *values in engine_groups(words):
        flag, eq, joined = flag.partition("=")
        name = flag.removeprefix("--")
        if secret_name(name) or not (name in ENGINE_FLAGS or name.removeprefix("no-") in SERVER_FLAGS):
            continue
        out += [flag, *(public_value(name, v) for v in ([joined] if eq else []) + values)]
    return " ".join(out)


def get(base: str, path: str, key: str = "", timeout: float = 5) -> dict | None:
    """The JSON object a server answers with; None for no answer or another one."""
    req = urllib.request.Request(base + path, headers={"Authorization": f"Bearer {key}"} if key else {})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as r:
            doc = json.loads(r.read(4 << 20))
    except (OSError, ValueError, http.client.HTTPException):
        return None
    return doc if isinstance(doc, dict) else None


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def model_bytes(words: list[str]) -> int:
    """The size of the largest model that these words of `tegel serve` name; UNKNOWN where they do not say."""
    named = dict(zip(words, words[1:]))
    try:
        paths = [Path(named["--model"])] if "--model" in named else [
            Path(named["--config"]).absolute().parent / m["model"] for m in load_config_json(named["--config"])["models"]]
        return max(p.stat().st_size for p in paths)
    except (OSError, ValueError, KeyError, TypeError):
        return UNKNOWN


class OwnServer:
    """`tegel serve` on a free port, for as long as the `with` block runs. It is no part of the terminal's process group, so
    Ctrl+C reaches the client first and the server ends after it; it also ends when this process does."""

    def __init__(self, engine_bin: str, words: list[str], log: Path, tell=say):
        self.log, self.tell, port = log, tell, free_port()
        self.base = f"http://127.0.0.1:{port}"
        self.limit = LOAD_S + model_bytes(words) / LOAD_RATE
        self.command = [engine_bin, "serve", *words, "--host", "127.0.0.1", "--port", str(port), "--python", sys.executable]

    def __enter__(self) -> "OwnServer":
        with open(self.log, "wb") as out:
            self.proc = lifeline.popen(self.command, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
        try:
            self.wait_loaded()
        except BaseException:
            self.stop()
            raise
        return self

    def __exit__(self, *_exc) -> None:
        self.stop()

    def wait_loaded(self) -> None:
        start = said = time.monotonic()
        self.tell("starting the server and loading the model")
        while True:
            if self.proc.poll() is not None:
                raise BenchError(f"the server did not start. {self.last_lines()}")
            if time.monotonic() - start > self.limit:
                raise BenchError(f"the model was not loaded after {self.limit / 60:.0f} minutes, so the server was stopped. {self.last_lines()}")
            health = get(self.base, "/health") or {}
            if health.get("loaded") and not health.get("loading"):
                self.tell(f"loaded after {time.monotonic() - start:.0f} s")
                return
            if time.monotonic() - said >= 10:
                said = time.monotonic()
                percent = health.get("percent")
                self.tell(f"loading{f', {percent:.0f} %' if isinstance(percent, (int, float)) else ''}")
            time.sleep(0.3)

    def last_lines(self) -> str:
        return "Its last lines:\n  " + "\n  ".join(self.log.read_text(encoding="utf-8", errors="replace").splitlines()[-LOG_TAIL:])

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(STOP_S)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                self.proc.kill()                    # its engine is tied to it and ends with it
                self.proc.wait()


def used_cards(client: str, devices: list[dict]) -> str | None:
    """The client's numbers of the cards the engine uses. The client counts every maker's cards and the server NVIDIA's, both
    in the driver's order; None when the two lists do not show the same cards."""
    try:
        run = subprocess.run([client, "detect", "--json"], capture_output=True, stdin=subprocess.DEVNULL, timeout=60)
        cards = [(i, g) for i, g in enumerate(json.loads(run.stdout)["gpus"]) if g.get("vendor") == "nvidia"]
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, AttributeError):
        return None
    if not cards or [g.get("name") for _, g in cards] != [d.get("name") for d in devices]:
        return None
    return ",".join(str(i) for (i, _), d in zip(cards, devices) if d.get("used")) or None


def on_this_pc(base: str) -> bool:
    return (urlsplit(base).hostname or "") in (*LOOPBACK_NAMES, *lan_addresses())


def say_unknown(doc: dict, asked: bool) -> None:
    """What the result cannot take from the model file as a fact, before the client asks for it or guesses."""
    model, commit = doc.get("model") or {}, str((doc.get("engine") or {}).get("commit") or "")
    if quant := model.get("quant"):
        say(f"the quantization {quant} comes from the model's name{': check it below' if asked else ''}")
    unknown = [text for field, text in (("base_model", "its base model"), ("quant", "its quantization"), ("quantizer", "who quantized it"))
               if not model.get(field)]
    if unknown:
        say(f"the model file does not say {' or '.join(unknown)}: "
            + ("the client asks below" if asked else "with --yes nobody is asked, so the client leaves it empty or takes the model's name"))
    if commit.endswith("-dirty"):
        say("this build has changes that are in no commit: the result names it " + commit)


def run_client(command: list[str], env: dict) -> int:
    """The client in the terminal. After Ctrl+C, which reaches it too, it may still write what it measured."""
    client = subprocess.Popen(command, env=env)
    try:
        return client.wait()
    except BaseException as e:
        if isinstance(e, Ended):
            client.send_signal(signal.SIGINT)
        try:
            client.wait(CLIENT_STOP_S)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            client.kill()
            client.wait()
        raise


def measure(client: str, base: str, a, out: Path, key: str = "", command: str | None = None) -> int:
    """Runs the client against the server at `base`: its exit code."""
    doc = get(base, "/benchinfo", key)
    if (doc or {}).get("schema") != "inferometer.benchinfo":
        raise BenchError(f"no Tegel server answers at {base}" + ("" if key else " (a server with a key needs --api-key-file FILE)")
                         + f". For another engine, run the client itself: {bench_client.PAGE}")
    words = [client, "run", "--endpoint", base, "--profile", a.profile, "--out", str(out), "--engine-backend", "cuda",
             "--allow-overcommit"]                  # the server holds its memory already: the client's estimate knows no experts in RAM
    if command is not None:
        words += ["--engine-local", "yes", "--engine-cmd", command]
    if on_this_pc(base):
        if cards := used_cards(client, (doc.get("runtime") or {}).get("devices") or []):
            words += ["--gpus", cards]
        else:
            say("which cards the engine uses is not known: the result will name every card of this PC")
    if a.upload and not any(os.environ.get(k, "").strip() for k in SERVICE):
        words += ["--server", SERVICE_URL]
    words += ["--yes"] if a.yes else []
    say_unknown(doc, asked=not a.yes)
    # an address of the service makes the client ask it for a challenge even in a run that stays here
    env = {k: v for k, v in os.environ.items() if a.upload or k not in SERVICE}
    return run_client(words, {**env, CLIENT_KEY: key} if key else env)


def complete(out: Path) -> bool:
    """Whether the client says it measured everything: its exit code is 0 for a part too."""
    try:
        return json.loads(out.read_text(encoding="utf-8")).get("complete") is True
    except (OSError, ValueError, AttributeError):
        return False


def endpoint_of(url: str, rest: list[str], folder: Path) -> tuple[str, str]:
    """(base URL, key) of a server that runs already."""
    if other := [n for n in names(rest) if n not in ("api-key", "api-key-file")]:
        raise ValueError(f"--{other[0]}: the server at --endpoint runs already, with its own options")
    if urlsplit(url).scheme not in ("http", "https") or not urlsplit(url).hostname:
        raise ValueError(f"--endpoint {url}: give an address such as http://127.0.0.1:8080")
    keys = build_parser().parse_known_args(rest)[0]
    key = api_key_from_file(str(folder / keys.api_key_file)) if keys.api_key_file else keys.api_key
    return url.rstrip("/").removesuffix("/v1"), api_key_of(key)


def ask(question: str) -> bool:
    print(f"{question} [Y/n] ", end="", file=sys.stderr, flush=True)
    answer = sys.stdin.readline()
    return bool(answer) and answer.strip().lower() in ("", "y", "yes")


def new_result(folder: Path) -> Path:
    """A name of the date and time that no result in `folder` has: two short runs can start within one second."""
    stem = time.strftime("tegel-bench-%Y%m%d-%H%M%S")
    return next(f for n in itertools.count(1) if not (f := folder / f"{stem}{f'-{n}' if n > 1 else ''}.json").exists())


def bench(a, rest: list[str]) -> int:
    folder = Path(a.started_in)
    out = folder / a.out if a.out else new_result(folder)
    base, key, words = None, "", []
    if a.endpoint:
        base, key = endpoint_of(a.endpoint, rest, folder)
    else:
        words = server_words(rest, a.engine_bin)
    if out.suffix != ".json" or out.exists() or not out.parent.is_dir():
        raise ValueError(f"--out {out}: give a new file that ends with .json, in a folder that exists")
    terminal = sys.stdin.isatty() and sys.stderr.isatty()
    if a.upload is None:                            # --yes alone must not send: the client would not ask
        a.upload = terminal and not a.yes
    client = bench_client.client_for(a.engine_bin, ask if terminal else None, a.fetch_client, say)
    say(f"Inferometer's {a.profile} profile, {ABOUT[a.profile]}"
        + ("; --profile standard also asks questions about the quality of the answers" if a.profile == "quick" else ""))
    if a.upload:
        say("it first asks Inferometer's service for a challenge, a random number that picks some of the questions. After the run "
            + ("the result is uploaded WITHOUT A QUESTION (--upload --yes)" if a.yes else "it shows the result and asks whether to upload it")
            + "; --no-upload keeps everything on this PC")
    else:
        say("the result stays on this PC, and nothing is asked of Inferometer's service")
    try:
        if base:
            code = measure(client, base, a, out, key)
        else:
            with OwnServer(a.engine_bin, words, out.with_suffix(".server.log")) as server:
                code = measure(client, server.base, a, out, command=public_command(words))
    except KeyboardInterrupt:
        if out.exists():
            say(f"what was measured until now is in {out}")
        raise
    if code != 0:
        raise BenchError(f"the client ended with an error (exit code {code})" + (f"; what it measured is in {out}" if out.exists() else ""))
    whole = complete(out)
    if a.upload:                                    # only now, so the model does not wait in memory for an answer
        sent = run_client([client, "upload", str(out), *(["--yes"] if a.yes else [])], dict(os.environ))
        if sent != 0:
            raise BenchError(f"the upload ended with an error (exit code {sent}); the result is in {out}")
    else:
        subprocess.run([client, "upload", str(out), "--dry-run"], stdin=subprocess.DEVNULL)
        say(f"nothing was sent. To upload this run, after a question: {client} upload {out}")
    if not whole:
        raise BenchError(f"the run is not complete: some tests are missing from {out}")
    say(f"done: {out}")
    return 0


def main(argv: list[str]) -> int:
    ap = parser()
    a, rest = ap.parse_known_args(argv)

    def ended(signum, _frame):                      # a closed terminal or a stop by its process id takes Ctrl+C's path
        signal.signal(signum, signal.SIG_IGN)
        raise Ended
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), ended)
    try:
        return bench(a, rest)
    except ValueError as e:
        say(f"error: {e}")
        return 2
    except (BenchError, bench_client.ClientError, OSError) as e:
        say(f"error: {e}")
        return 1
    except KeyboardInterrupt:
        say("stopped")
        return 130


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
