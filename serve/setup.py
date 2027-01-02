"""The guided setup: check the PC, choose a model, download it, convert it, verify it, choose the settings, start.

A model comes from the table (serve/setup_models.py) or from a Hugging Face link (serve/setup_link.py). `Setup` holds the steps and does
all that is done; a face (the terminal in serve/setup_cli.py, the page in serve/setup_page.py) calls its methods and shows what `view()`
says. Long steps run in one thread and can be stopped. There is no state file: an unfinished download is NAME.part, a file with its final
name had the right checksum, and a pack is NAME.basalt.unchecked until the comparison with its source files has passed."""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path

from serve import ROOT, setup_disk as disk, setup_fetch as fetching, setup_link as linked, setup_models as table, setup_packs, setup_plan as plan, setup_text as words
from serve.engine import lifeline

CONVERTER = ROOT / "tools" / "convert" / "convert.py"
CHECK, CHOOSE, LOOK, INSPECT, CONFIRM, USE, DOWNLOAD, CONVERT, VERIFY, SETTINGS, READY, START, RUNNING, FAILED = (
    "check", "choose", "look", "inspect", "confirm", "use", "download", "convert", "verify", "settings", "ready", "start", "running", "failed")
WORKING = (CHECK, LOOK, INSPECT, DOWNLOAD, CONVERT, VERIFY, START)
NEEDED = ("driver", "gpu", "python")        # doctor's checks that end the setup when they fail
DOCTOR_S = 120                              # seconds doctor gets
RATE_S = 5                                  # the download's speed is the mean of so many seconds
PORT, PORTS = 8080, 20                      # the server's port: the first free one from here on
OWN = "own"                                 # the choice of settings that starts from the recommended ones and is changed by hand
SPARE = 1 << 30                             # free disk kept beside what a model needs


class SetupError(Exception):
    """Why a step did not work, in words for the user."""


class ConfigExists(SetupError):
    """The settings were not written, since the file is there already and nobody agreed to replace it."""


@contextlib.contextmanager
def only_one(folder: Path):
    """Two setups must not write the same files: the second one is refused."""
    with open(folder / ".setup.lock", "a+b") as f:
        try:
            if os.name == "nt":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SetupError(f"another setup is already working in {folder}") from None
        yield                                   # closing the file gives the lock back


class Progress:
    """How far the running step is; `total` 0: not known, only the time that passed."""

    def __init__(self, text: str, total: int = 0):
        self.text, self.total, self.done, self.start = text, total, 0, time.monotonic()
        self.marks: deque = deque([(self.start, 0)])

    def step(self, n: int) -> None:
        self.done += n
        now = time.monotonic()
        if now - self.marks[-1][0] >= 0.2:
            self.marks.append((now, self.done))
            while now - self.marks[0][0] > RATE_S and len(self.marks) > 2:
                self.marks.popleft()

    def view(self) -> dict:
        (t0, b0), (t1, b1) = self.marks[0], self.marks[-1]
        rate = (b1 - b0) / (t1 - t0) if t1 - t0 >= 1 else None
        left = (self.total - self.done) / rate if rate and self.total else None
        return {"text": self.text, "done": self.done, "total": self.total, "rate": rate, "left_s": left,
                "elapsed_s": time.monotonic() - self.start}


class Setup:
    def __init__(self, engine_bin: str, models_dir: Path, config: Path):
        self.engine_bin, self.models_dir, self.config = engine_bin, Path(models_dir), Path(config)
        self.state, self.step, self.error = CHECK, CHECK, None
        self.report: dict = {}
        self.model: dict | None = None
        self.link = ""
        self.found: list[dict] = []             # the sizes behind the link
        self.use: str | None = None             # the person's answers: what the model is for,
        self.drafts = False                     # whether it is used with its drafter,
        self.pictures = False                   # and whether it is to read pictures
        self.verified: list[Path] = []          # the source files of the packs that this run compared with them
        self._read: dict[tuple, dict | None] = {}   # what each file in the folder is, by name, size and time
        self.progress: Progress | None = None
        self.port = PORT
        self.web = False                        # the setup's page shows it, not the terminal
        self.tunable = False                    # `tegel tune` has something to measure for the settings
        self._answers: dict[str, dict] = {}     # the program's own, by preset, where the model has a dry run
        self._chat_drives: list[dict] | None = None     # of _chats(), once they were looked for
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.server: subprocess.Popen | None = None

    # ---- the steps, as a face calls them

    def check(self) -> None:
        """Asks doctor about this PC; ends in `choose` or `failed`."""
        self._run(CHECK, self._check)

    def begin(self, model_id: str) -> None:
        """Gets the chosen model ready: ends in `settings`, in `failed`, or in `choose` after cancel(). One behind a link, whose needs are
        only guessed, ends in `confirm` first; chosen again there, it is downloaded. One with something to ask ends in `use`, and answer() goes on.
        A pack that is there already needs no work."""
        if self.busy() or not self.report:
            raise SetupError("the setup is not at this step")
        packs = self._packs()
        model = next((m for m in [*self._models(packs), *packs.values()] if m["id"] == model_id), None)
        if model is None:
            raise SetupError("there is no such model")
        self._get(model)

    def answer(self, use: str, drafts: bool, pictures: bool = False) -> None:
        """What the model is for, whether it is to use its drafter, and whether it is to read pictures."""
        if self.busy() or self.state != USE:
            raise SetupError("the setup is not at this step")
        if use not in words.USES or drafts and "drafter" not in self.model or pictures and "pictures" not in self.model:
            raise SetupError("there is no such answer")
        # a model without a drafter was not asked what it is for: tune asks then
        self.use, self.drafts, self.pictures = use if "drafter" in self.model else None, drafts, pictures
        asked = self.model
        if pictures:
            self.model = table.with_pictures(asked)
        try:
            self._go()
        except SetupError:
            self.model, self.use, self.drafts, self.pictures = asked, None, False, False       # the question is open again
            raise

    def _get(self, model: dict) -> None:
        self.use, self.drafts, self.pictures = None, False, False
        self._refuse(model)
        self.model, self.verified = model, []
        if model.get("estimate") and model["pack"] not in self._packs():
            self._run(INSPECT, self._inspect)
        elif table.asks(model):
            self.state, self.step, self.error = USE, USE, None
        else:
            self._go()

    def _go(self) -> None:
        self._refuse(self.model)
        if self._missing() or self._to_add() or self._undo().exists():
            self._run(DOWNLOAD, self._prepare)
        else:
            self._run(VERIFY, self._settle)

    def look(self, link: str) -> None:
        """Asks Hugging Face what is behind a link; ends in `choose` with one more model, or in `failed`."""
        if self.busy() or not self.report or self.state not in (CHOOSE, FAILED):
            raise SetupError("the setup is not at this step")
        try:
            where = linked.parse(link)
        except ValueError as e:
            raise SetupError(str(e)) from None
        self.link, self.model = link, None
        self._run(LOOK, lambda: self._look(where))

    def retry(self) -> None:
        """The step that failed, once more."""
        if self.state != FAILED:
            raise SetupError("no step has failed")
        if self.step == START:
            self._run(START, self._start)
        elif self.step == LOOK:
            self.look(self.link)
        elif self.step == CHECK:
            self.check()
        elif self.step == INSPECT and not self.model.get("estimate"):       # its needs are known, and were too large
            self._refuse(self.model)
            self.state, self.error = self._agree(), None
        elif self.step == INSPECT:
            self._get(self.model)
        else:
            self._go()

    def cancel(self) -> None:
        """Stops the running step. An unfinished download stays and goes on the next time. Only a server that has gone silent keeps
        the step from ending at once: it is not waited for."""
        self._stop.set()
        self.wait(5)

    def back(self) -> None:
        """To the choice of a model again, or from a start that failed to the settings."""
        if self.busy() or not self.report or self.state == RUNNING:
            raise SetupError("the setup is not at this step")
        if self.state == FAILED and self.step == START:
            self.state, self.error, self.port = SETTINGS, None, free_port()
        else:
            self.state, self.model, self.error = CHOOSE, None, None

    def delete_sources(self) -> int:
        """Deletes the files the packs were made from and returns their bytes. Only after a comparison in this run; the face asks first."""
        files = self._deletable()
        if not files:
            raise SetupError("nothing can be deleted: the pack has not been compared with its source files")
        size = sum(p.stat().st_size for p in files)
        for path in files:
            path.unlink()
            fetching.part_of(path).unlink(missing_ok=True)
            with contextlib.suppress(OSError):  # its folders go when they are empty
                for folder in path.parents:
                    if folder == self.models_dir:
                        break
                    folder.rmdir()
        return size

    def changed(self, preset: str, changes: dict) -> dict:
        """The settings of a preset with a person's changes; SetupError names the value that is wrong."""
        settings = self._settings(preset)
        try:
            return table.changed(settings, table.details(self.model, self._cards(), settings), changes)
        except ValueError as e:
            raise SetupError(str(e)) from None

    def save(self, preset: str, changes: dict | None = None, existing: str | None = None, chats: dict | None = None) -> None:
        """Writes the settings, checked as `tegel config check` does. Where a file is already, `existing` is the person's answer:
        "replace" (the old one stays beside it under another name) or "beside" (that one is left alone); without one, ConfigExists.
        `chats`: {"drive", "gib"} as view()["chats"] names them, to keep chats on disk."""
        if self.state not in (SETTINGS, READY):
            raise SetupError("the setup is not at this step")
        settings = self.changed(preset, changes or {})
        if changes:
            if (answer := self._ask(settings)) and not answer["fits"]:
                raise SetupError(words.refused(answer))
            if answer is None and (no := table.refused(self.model, self.report, settings)):
                raise SetupError(words.verdict(no))
        settings |= self._chats_kept(chats)
        if "ram-reserve-mib" not in settings and (leave := self._chosen(preset)["ram-left"]) != 2048:    # a desktop's share; the program's own default needs no line
            settings["ram-reserve-mib"] = leave
        if self.config.exists():
            if existing not in ("replace", "beside"):
                raise ConfigExists(words.config_exists(str(self.config), "")["text"])
            if existing == "beside":
                self.config = another(self.config)
        write_config(self.config, {"version": 2, "models": [{"model": self._named(self._pack()), "alias": self.model["name"].lower().replace(" ", "-"),
                                               **{k: v for k, v in settings.items() if k != "port"}}],
                     "server": {"port": settings["port"]}}, self.engine_bin)
        self.port, self.tunable = settings["port"], self.tuning() is not None
        self.state = READY

    def add_folder(self, folder: str) -> None:
        """Another folder for chats on disk, from the terminal: a page sends none."""
        found = disk.drive(Path(folder).expanduser().absolute())
        if not found["writable"]:
            raise SetupError(f"{found['folder']}: you cannot write there")
        if not disk.sizes(found["free"]):
            raise SetupError(f"{found['folder']}: there is too little room, {words.gb(found['free'])} free")
        self._chat_drives.append(found)

    def _chats(self) -> dict | None:
        """What to show of chats on disk; None: the model is not offered them, or no drive has room."""
        writes = disk.writes(self.model, self.report)
        if writes is None:
            return None
        if self._chat_drives is None:
            self._chat_drives = [disk.drive(f) for f in disk.folders(self.models_dir)]
        drives = [{**d, "sizes": disk.sizes(d["free"])} for d in self._chat_drives]
        shown = words.chats(self.model["name"], self.port, writes, drives)
        shown["drives"] = [d for d in shown["drives"] if d["sizes"]]
        return shown if shown["drives"] else None

    def _chats_kept(self, chats: dict | None) -> dict:
        if chats is None:
            return {}
        offered = {(d["id"], s["id"]) for d in (self._chats() or {"drives": []})["drives"] for s in d["sizes"]}
        if not all(isinstance(chats.get(k), str) for k in ("drive", "gib")) or (chats["drive"], chats["gib"]) not in offered:
            raise SetupError("there is no such drive or size for the chats")
        return disk.settings(Path(self._chat_drives[int(chats["drive"])]["folder"]), int(chats["gib"]))

    def tuning(self):
        """What `tegel tune` would measure for the settings just written; None: nothing."""
        from serve.tune import TuneError, Tuning
        try:
            tuning = Tuning(self.engine_bin, self.config, None, self.report)
        except (TuneError, OSError, ValueError):
            return None
        return tuning if tuning.trials else None

    def launch_command(self) -> list[str]:
        return [self.engine_bin, "serve", "--config", str(self.config), "--python", sys.executable]

    def start(self) -> None:
        """Starts the server below this process, for a face that stays: ends in `running` when the model is loaded."""
        if self.state != READY:
            raise SetupError("the setup is not at this step")
        self._run(START, self._start)

    def close(self) -> None:
        """Ends what runs, the server too."""
        self.cancel()
        lifeline.reap(15)

    # ---- what a face shows

    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def wait(self, timeout: float | None = None) -> bool:
        """Waits for the running step; whether it has ended."""
        if self._thread is not None:
            self._thread.join(timeout)
        return not self.busy()

    def view(self) -> dict:
        """Everything there is to show, as JSON types."""
        state = self.state
        out = {"state": state, "step": self.step, "error": self.error and self.error[0].upper() + self.error[1:],
               "models_dir": str(self.models_dir), "config": str(self.config),
               "heading": words.heading(state, self.step), "stages": words.stages(state, self.step),
               "notes": [c["message"] for c in self.report.get("checks", []) if c["id"] in (*NEEDED, "wsl") and c["status"] != "ok"]}
        if self.report:
            free = self._disk_free()
            ram = self.report.get("ram") or {}
            out["pc"] = {"cards": [{"name": table.short_name(c), "vram_mib": c.get("vram_mib"), "usable": c in table.usable_cards(self.report)}
                                   for c in self.report.get("gpus") or []],
                         "ram_mib": ram.get("total_mib"), "ram_free_mib": ram.get("available_mib"), "disk_free_bytes": free}
            out["pc"]["lines"] = words.pc(out["pc"], str(self.models_dir))
        if state in (CHOOSE, FAILED) and self.report.get("usable_gpus"):
            out["models"] = rows = self._rows()
            out["link"] = words.LINK
            out["basis"] = words.basis(table.CONTEXT, len(table.usable_cards(self.report)))
            out["found"] = self.found[0]["model"] if self.found else None
            out["names"] = {"here": words.HERE, "poor": words.POOR, "no_room": words.NO_ROOM, "not_here": words.NOT_HERE}
            out["other_disk"] = words.other_disk(str(self.models_dir), any(m["size"] for m in rows), self.web) if any(
                s["disk_short"] for m in rows for s in m["sizes"]) else ""
            out["leftovers"] = [words.leftover(str(p), p.stat().st_size) for p in [*self._partials(), *self._orphans()]]
        if self.model:
            out["model"] = {k: self.model[k] for k in ("id", "name", "quant", "pack")}
        if state == CONFIRM:
            out["chosen"] = self._size(self.model, self._fit(self.model), False)
        if state == USE:
            out["chosen"] = self._size(self.model, self._fit(self.model), self._pack().exists())
            if drafter := self.model.get("drafter"):
                out["uses"] = words.uses(drafter.get("measured") and table.gains(self.model, self._cards()))
                out["drafter"] = words.drafter(drafter.get("source"), "source" in drafter and self._pack(drafter).exists())
            if part := self.model.get("pictures"):
                out["pictures"] = words.pictures(table.download_bytes(part), part["card-mib"], setup_packs.reads_pictures(self._pack()),
                                                setup_packs.linked_to(self._pack()))
            out["downloads"] = [[self._download_text(drafts, pictures) for pictures in (False, True)] for drafts in (False, True)]
        if state in WORKING and self.progress:
            out["progress"] = self.progress.view()
            out["progress"]["numbers"] = words.progress(out["progress"])
        if state == DOWNLOAD:
            out["hint"] = words.GOES_ON
        if state == SETTINGS:
            out["can_delete"] = [f"{p.relative_to(self.models_dir).as_posix()} ({words.gb(p.stat().st_size)})" for p in self._deletable()]
            out["delete_text"] = words.delete(str(self.models_dir))
            out["presets"] = [{"id": p["id"], "title": p["title"], "text": words.preset(p)} for p in self._presets()]
            out["presets"].append({"id": OWN, "title": words.OWN, "text": "",
                                   "details": table.details(self.model, self._cards(), self._settings(OWN))})
            out["chats"] = self._chats()
            out["config_exists"] = words.config_exists(str(self.config), str(another(self.config))) if self.config.exists() else None
        if state in (READY, START, RUNNING):
            out["url"] = f"http://127.0.0.1:{self.port}"
            out["later"] = words.later(*self._later())
            out["tune"] = words.tune(self._later()[2]) if self.tunable else None
        return out

    # ---- inside

    def _run(self, step: str, work) -> None:
        if self.busy():
            raise SetupError("a step is still running")
        self._stop.clear()
        self.state, self.step, self.error, self.progress = step, step, None, None

        def body():
            try:
                work()
            except fetching.Stopped:
                self.state = READY if step == START else CHOOSE if self.report else FAILED
            except (SetupError, fetching.FetchError) as e:
                self.state, self.error = FAILED, str(e)
            except OSError as e:
                self.state, self.error = FAILED, f"{e.filename or self.models_dir}: {e.strerror or e}"
            except Exception as e:                      # a fault of the program: a face must not wait for ever
                self.state, self.error = FAILED, f"{type(e).__name__}: {e}"
        self._thread = threading.Thread(target=body, name="setup", daemon=True)
        self._thread.start()

    def _enter(self, step: str, text: str, total: int = 0) -> None:
        self.progress = Progress(text, total)
        self.state = self.step = step

    def _check(self) -> None:
        self.progress = Progress("Checking this PC")
        self.report = doctor_report(self.engine_bin, "--models-dir", str(self.models_dir))
        self._packs()                                   # a pack's first look takes up to half a second
        self.state = CHOOSE

    def _look(self, where: dict) -> None:
        self.progress = Progress(f"Asking for the files of {where['repo']}")
        self.found = linked.look(where, table.load())
        self.state = CHOOSE

    def _inspect(self) -> None:
        """Lets the converter judge the files of a link by their headers, before anything large is downloaded."""
        self._enter(INSPECT, "Reading what the files hold")
        model, files = self.model, self.model["source"]["files"]
        self.models_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.models_dir, prefix=".headers-") as tmp:
            heads = [Path(tmp) / f["path"].rsplit("/", 1)[-1] for f in files]
            facts = [linked.header(fetching.address(model["source"], f), f["bytes"], path, self._stop.is_set) for f, path in zip(files, heads)]
            family = linked.family(facts[0], table.load())
            if family is None:
                raise SetupError(f"Tegel has no code for models of the architecture {facts[0].get('general.architecture')}. Nothing was downloaded")
            model = linked.with_family(model, family, facts[0])
            code, lines = self._tool(["--out", str(Path(tmp) / "none.basalt"), "--gguf", str(heads[0]), "--headers-only",
                                      ",".join(self.report.get("models") or []), *model["convert"]], lambda: None)
        plan = linked.plan(lines) if code == 0 else None
        why = table.experts_refused(plan["expert-types"], self.report["expert_types"]) if plan else lines[-1].removeprefix("convert: ")
        if why:
            raise SetupError(f"Tegel cannot use {model['name']} {model['quant']}: {why}. Nothing was downloaded")
        self.model = {**{k: v for k, v in model.items() if k != "estimate"}, "pack-bytes": plan["bytes"], "memory": plan["memory"]}
        self.found = [self.model if m["id"] == self.model["id"] else m for m in self.found]
        self._refuse(self.model)
        self.state = self._agree()

    def _agree(self) -> str:
        """The step that asks for the yes to the download of a model behind a link."""
        return USE if table.asks(self.model) else CONFIRM

    def _wanted(self) -> list[dict]:
        """The model, and its drafter where that is a pack of its own and the person wants it."""
        return [self.model, *([self.model["drafter"]] if self.drafts and "source" in self.model["drafter"] else [])]

    def _missing(self) -> list[dict]:
        ready = self._packs()
        return [m for m in self._wanted() if not (self._pack(m).exists() and (m is not self.model or m["pack"] in ready))]

    def _undo(self) -> Path:
        """Where the converter keeps what the pack was before something is added to it, while it does that."""
        return self.models_dir / f".{self.model['pack']}.undo"

    def _to_add(self) -> bool:
        """Whether the pack still needs the part for pictures."""
        return self.pictures and not setup_packs.reads_pictures(self._pack())

    def _add_pictures(self) -> None:
        """Adds the part to the pack, in which nothing moves. A try that did not end is taken back."""
        part, pack, undo = self.model["pictures"], self._pack(), self._undo()
        self._download(part)
        self._enter(CONVERT, f"Adding the part for pictures to {pack.name}")
        try:
            code, lines = self._tool(["--mmproj", str(self._sources(part)[0]), "--into", str(pack), "--undo-dir", str(undo)], lambda: None)
            if code != 0:
                raise SetupError(f"the part for pictures was not added: {lines[-1]}")
        except BaseException:
            if undo.exists():
                setup_packs.take_back(pack, undo)
            raise
        setup_packs.forget(undo)
        self.verified += self._sources(part)

    def _prepare(self) -> None:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        with only_one(self.models_dir):
            if self._undo().exists():
                setup_packs.take_back(self._pack(), self._undo())
            for part in self._missing():
                pack, new = self._pack(part), self._unchecked(part)
                must_not_exist(pack)
                if not new.exists() or self._to_download(part):
                    self._download(part)
                if not new.exists():
                    self._convert(part, new)
                self._verify(part, new)
                must_not_exist(pack)
                new.rename(pack)
                self.verified += self._sources(part)
            if self._to_add():
                self._add_pictures()
        self._settle()

    def _settle(self) -> None:
        """Asks the program whether the presets fit, now that it can read the pack, and goes on to the settings."""
        self._enter(VERIFY, "Checking what fits")
        self._answers = {}
        for name, settings in [(p["id"], self._settings(p["id"])) for p in self._presets()]:
            if (answer := self._ask(settings)) is None:
                break
            self._answers[name] = answer
        if not self._presets():
            raise SetupError(f"{self.model['name']} {self.model['quant']} does not fit this PC: {self._answers['recommended']['why']}")
        self.port, self.state, self.step = free_port(), SETTINGS, SETTINGS

    def _ask(self, settings: dict) -> dict | None:
        return plan.ask(self.engine_bin, self._named(self._pack()), settings, self.config.parent, self.report)

    def _presets(self) -> list[dict]:
        """The choices of settings, each with `ram-left`: the MiB of RAM its start leaves to other programs (--ram-reserve-mib)."""
        offered = table.confirmed(self.model, self.report, table.presets(self.model, self.report), self._answers)
        return [{**p, "ram-left": table.ram_reserve(self.report, p["fit"])} for p in offered]

    def _chosen(self, preset: str) -> dict:
        presets = self._presets()
        found = presets[0] if preset == OWN else next((p for p in presets if p["id"] == preset), None)
        if found is None:
            raise SetupError("there is no such choice of settings")
        return found

    def _download(self, part: dict) -> None:
        source = part["source"]
        files = list(zip(source["files"], self._sources(part)))
        if not all("sha256" in f for f, _ in files):        # known only from the pack made from them
            if self._to_download(part):
                raise SetupError("the downloaded files are gone: choose the model by its link again")
            return
        total = sum(f["bytes"] for f, _ in files)
        base = 0
        for i, (file, path) in enumerate(files):
            name = f"{path.name} ({i + 1} of {len(files)})" if len(files) > 1 else path.name

            def checking(on: bool, name=name, base=base, path=path):
                have = 0 if on or not fetching.part_of(path).is_file() else fetching.part_of(path).stat().st_size
                self._enter(DOWNLOAD, f"{'Checking' if on else 'Downloading'} {name}", total)
                self.progress.done = base + have
                self.progress.marks = deque([(self.progress.start, base + have)])
            fetching.fetch(fetching.address(source, file), path, file["bytes"], file["sha256"], checking,
                           lambda n: self.progress.step(n), self._stop.is_set)
            base += file["bytes"]

    def _words(self, part: dict, pack: Path, what: str) -> list[str]:
        """convert.py's arguments: `--out` makes the pack, `--verify` compares it."""
        given = list(zip(part["source"]["files"], self._sources(part)))
        if part is not self.model:
            return [what, str(pack), "--drafter", str(given[0][1].parent)]
        first = next(p for f, p in given if "role" not in f)        # the other parts of a split model are found beside it
        words = [what, str(pack), "--gguf", str(first)]
        return words + [w for f, p in given if f.get("role") == "drafter" for w in ("--drafter", str(p))]

    def _convert(self, part: dict, pack: Path) -> None:
        self._enter(CONVERT, f"Converting to {part['pack']}", part["pack-bytes"])
        before = set(self._partials())

        def look():
            new = [p for p in self._partials() if p not in before]
            size = max((p.stat().st_size for p in new), default=0)
            self.progress.step(min(size, self.progress.total) - self.progress.done)
        try:
            code, lines = self._tool([*self._words(part, pack, "--out"), *part["convert"]], look)
        finally:                                        # a stopped converter leaves its unfinished file
            for p in self._partials():
                if p not in before:
                    p.unlink(missing_ok=True)
        if code != 0 or not pack.is_file():
            raise SetupError(f"the conversion did not work: {lines[-1]}")

    def _verify(self, part: dict, pack: Path) -> None:
        self._enter(VERIFY, f"Comparing {part['pack']} with the downloaded files")
        if part is self.model:
            code, lines = self._tool(self._words(part, pack, "--verify"), lambda: None)
        else:                                           # the converter compares no drafter: its own checksums must be right
            code, lines = 0 if setup_packs.whole(pack) else 1, ["its checksums are wrong"]
        if code != 0:
            pack.unlink()
            raise SetupError(f"{part['pack']} is not what the downloaded files say ({lines[-1]}): it was deleted, try again")

    def _tool(self, words: list[str], look) -> tuple[int, list[str]]:
        """Runs convert.py to its end and calls `look` meanwhile: its exit code and the last lines it wrote, one at least."""
        child = lifeline.popen([sys.executable, "-u", "-X", "utf8", str(CONVERTER), *words], cwd=str(ROOT), stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        lines: deque = deque(maxlen=20)
        reader = threading.Thread(target=lambda: lines.extend(s for line in child.stdout if (s := line.strip())), daemon=True)
        reader.start()
        while child.poll() is None:
            if self._stop.wait(0.25):
                end(child)
                raise fetching.Stopped
            with contextlib.suppress(FileNotFoundError):        # renamed between the list and the look at its size
                look()
        reader.join(5)
        return child.returncode, list(lines) or [f"exit code {child.returncode}"]

    def _start(self) -> None:
        self.progress = Progress("Loading the model")
        try:
            check_port(self.port)
        except OSError:
            raise SetupError(f"port {self.port} is in use by another program: choose the settings again") from None
        self.server = lifeline.popen(self.launch_command(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, encoding="utf-8", errors="replace")
        lines: deque = deque(maxlen=5)

        def pass_on(server=self.server):                # its log goes on to this program's own output
            for line in server.stdout:
                with contextlib.suppress(OSError):      # nobody reads that output any more: the server must not wait for it
                    print(line, end="", flush=True)
                if line.strip():
                    lines.append(line.strip())
        reader = threading.Thread(target=pass_on, daemon=True)
        reader.start()
        while not answers(self.port):
            if self.server.poll() is not None:
                reader.join(5)
                raise SetupError("\n".join(["the server has ended:", *lines]))
            if self._stop.wait(0.5):
                lifeline.reap(15)
                raise fetching.Stopped
        self.state = RUNNING

    def _settings(self, preset: str) -> dict:
        found = self._chosen(preset)
        drafter = self.model.get("drafter", {}).get("on" if self.drafts else "off", {})
        drafter = {k: self._named(self.models_dir / v) if k == "mtp" else v for k, v in drafter.items()}
        return {**found["settings"], **drafter, **({"vision": "dynamic"} if self.pictures else {}), "port": self.port}

    def _cards(self) -> list[dict]:
        return table.cards_for(self.model, self.report)

    def _pack(self, model: dict | None = None) -> Path:
        return self.models_dir / (model or self.model)["pack"]

    def _unchecked(self, model: dict | None = None) -> Path:
        pack = self._pack(model)
        return pack.with_name(pack.name + setup_packs.UNCHECKED)

    def _orphans(self) -> list[Path]:
        """Packs that were never compared, and cannot be, or are there under their own name too."""
        packs = self._packs()
        return [p for p in sorted(self.models_dir.glob("*.basalt" + setup_packs.UNCHECKED))
                if (name := p.name.removesuffix(setup_packs.UNCHECKED)) not in packs or p.with_name(name).exists()]

    def _named(self, pack: Path) -> str:
        """A pack as the config names it: relative to its folder where it lies below it."""
        pack, folder = pack.resolve(), self.config.parent.resolve()
        return pack.relative_to(folder).as_posix() if pack.is_relative_to(folder) else str(pack)

    def _later(self) -> tuple[str, str, list[str]]:
        """The settings file, the folder to be in, and the command that starts Tegel: both paths relative to Tegel's folder where they
        lie in it, so that the command is short enough for one line of a terminal."""
        paths = [Path(self.engine_bin).absolute(), self.config.absolute()]
        engine, config = (str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p) for p in paths)
        return config, str(ROOT), [engine, "serve", "--config", config]

    def _sources(self, model: dict | None = None) -> list[Path]:
        return [self.models_dir / f.get("to", f["path"]) for f in (model or self.model)["source"]["files"]]

    def _deletable(self) -> list[Path]:
        return [p for p in self.verified if p.is_file()]

    def _partials(self) -> list[Path]:
        """Unfinished files of the converter, for the chosen model or for every one there is to choose."""
        packs = {} if self.model else self._packs()
        known = self._wanted() if self.model else self._models(packs)
        names = dict.fromkeys([m["pack"] for m in known] + list(packs))
        return [p for name in names for p in self.models_dir.glob(f".{name}.*.partial")]

    def _still_needed(self, model: dict) -> int:
        if self._pack(model).exists():
            return 0
        need = self._to_download(model) + (0 if self._unchecked(model).exists() else model["pack-bytes"])
        return need and need + SPARE

    def _to_download(self, model: dict) -> int:
        return sum(fetching.missing_bytes(p, f["bytes"]) for f, p in zip(model["source"]["files"], self._sources(model)))

    def _disk_free(self) -> int | None:
        from serve.doctor import disk_report
        return disk_report(self.models_dir)[0]["free_bytes"]

    def _fit(self, model: dict) -> dict:
        parts = self._wanted() if model is self.model else [model]
        part = model["pictures"] if model is self.model and self._to_add() else None
        more = self._to_download(part) + table.download_bytes(part) if part else 0           # what is left of its file, and the file again in the pack
        return table.fit(model, self.report, sum(map(self._still_needed, parts)) + more, self._disk_free())

    def _refuse(self, model: dict) -> None:
        if (fit := self._fit(model))["fit"] == table.NO:
            raise SetupError(f"{model['name']} {model['quant']} cannot be set up here. {words.verdict(fit)}" + (
                f". {words.other_disk(str(self.models_dir), web=self.web)}" if fit["verdict"] == "disk" else ""))

    def _packs(self) -> dict[str, dict]:
        """The packs in the folder that this program runs, by file name. One with the name of the table's is that entry. One that is not
        yet compared is among them if its source files are there."""
        known, out = {m["pack"]: m for m in table.load()}, {}
        for path in sorted(self.models_dir.glob("*.basalt")) + sorted(self.models_dir.glob("*.basalt" + setup_packs.UNCHECKED)):
            name = path.name.removesuffix(setup_packs.UNCHECKED)
            with contextlib.suppress(OSError):              # deleted in between
                stat = path.stat()
                key = path.name, stat.st_size, stat.st_mtime_ns
                if key not in self._read:
                    self._read[key] = known.get(name) or setup_packs.entry(path, table.load())
                m = self._read[key]
                if m and path.name != name and name not in known:
                    m = {**m, "source": {**m["source"], "files": setup_packs.source_files(m, self.models_dir)}}
                if m and table.runs(m, self.report) and (path.name == name or m["source"]["files"] and not self._to_download(m)):
                    out.setdefault(name, m)
        return out

    def _models(self, packs: dict[str, dict]) -> list[dict]:
        """What this program runs of the table, and what is behind the link. Of a file of the link that is in `packs`, the pack says what
        it needs."""
        found = [{**packs[m["pack"]], **{k: m[k] for k in ("id", "model", "name", "quant", "about", "source")}}
                 if m.get("estimate") and m["pack"] in packs else m for m in self.found]
        return [*(m for m in table.load() if table.runs(m, self.report)), *found]

    def _rows(self) -> list[dict]:
        """What there is to choose from: the packs that are here, then the models, each with the sizes that are not
        here; of both the ones that fit best first and of equal ones in the order of the table, a model that still owes a test (`unproven`)
        behind the others that run, the model behind the link last."""
        packs = self._packs()
        models, found = self._models(packs), self.found[0]["model"] if self.found else None
        here = [self._row(m["id"], [m], packs) | {"about": m["pack"] if self._pack(m).exists() else words.unchecked(m["pack"]),
                                                  "installed": True} for m in packs.values()]
        out = []
        for name in dict.fromkeys(m["model"] for m in models):
            entries = sorted((m for m in models if m["model"] == name), key=table.download_bytes)
            if name == found or any(m["pack"] not in packs for m in entries):
                source, row = entries[0]["source"], self._row(name, entries, packs, name != found)
                out.append(row | {"about": entries[0]["about"], "page": f"{fetching.HUB}/{source['repo']}",
                                                              "licence_text": words.licence(source.get("licence")), "installed": False})
        rank = (table.GOOD, table.SLOW, table.POOR, table.NO)
        good = next((r for r in [*out, *here] if r["fit"] == table.GOOD and not next(s["ask"] for s in r["sizes"] if s["id"] == r["size"])), None)
        for s in (s for r in [*here, *out] for s in r["sizes"] if good and s["ask"]):
            s["ask"] += words.better(good["name"])
        for r in out:
            if r["id"] != found and any(m["model"] == r["id"] and m["pack"] in packs for m in models):
                r["name"] = words.ANOTHER + r["name"]
        late = {m["model"] for m in models if m.get("unproven")}          # behind every other model that runs: a test of it is owed
        place = self._places(packs)
        return [*sorted(here, key=lambda m: (rank.index(m["fit"]), *place[m["id"]])),
                *sorted(out, key=lambda m: len(rank) if m["id"] == found else max(rank.index(m["fit"]), len(rank) - 1.5 if m["id"] in late else 0))]

    def _places(self, packs: dict[str, dict]) -> dict[str, tuple[int, bool]]:
        """By id, what sorts the packs that are here and fit equally: the place of the model in the table, one that is not in it last, then
        whether another size of the model that is here would be chosen before this one."""
        models = list(dict.fromkeys(m["model"] for m in table.load()))
        out = {}
        for m in packs.values():
            sizes = sorted((s for s in packs.values() if s["model"] == m["model"]), key=table.download_bytes)
            pick, _ = table.preselected([(s, self._fit(s)) for s in sizes])
            out[m["id"]] = models.index(m["model"]) if m["model"] in models else len(models), m is not pick
        return out

    def _row(self, name: str, entries: list[dict], packs: dict[str, dict], missing: bool = False) -> dict:
        """`missing`: only with the sizes that are not in the folder. What is recommended is said of all."""
        fits = [self._fit(m) for m in entries]
        sizes = [self._size(m, f, m["pack"] in packs) for m, f in zip(entries, fits)]
        pick, recommend = table.preselected(list(zip(entries, fits)))
        for s in sizes:
            s["recommended"] = recommend and len(sizes) > 1 and s["id"] == pick["id"]
        if missing:
            sizes = [s for s in sizes if not s["installed"]]
            if pick and pick["pack"] in packs:
                pick, _ = table.preselected([(m, f) for m, f in zip(entries, fits) if m["pack"] not in packs])
        first = next((s for s in sizes if pick and s["id"] == pick["id"]), sizes[0])
        if pick and table.bits(pick["quant"]) < table.LEAST and (larger := [
                f for m, f in zip(entries, fits) if f["verdict"] == "disk" and table.bits(m["quant"]) >= table.LEAST]):
            first["ask"] = " ".join(filter(None, (first["ask"], words.tiny(pick, min(larger, key=lambda f: f["disk"])))))
        return {"id": name, "name": entries[0]["name"], "size": pick and pick["id"], "sizes": sizes, "why": first["verdict"].removeprefix(words.NO),
                **{k: first[k] for k in ("title", "fit", "takes", "verdict", "note", "disk_short")}}

    def _size(self, model: dict, fit: dict, installed: bool) -> dict:
        row = {"id": model["id"], "name": model["name"], "quant": model["quant"], "title": words.size_title(model["quant"], model["source"]["repo"]),
               "fit": fit["fit"], "takes": words.takes(fit), "verdict": words.how_it_fits(fit), "note": words.warning(fit, model.get("note", "")),
               "installed": installed, "disk_short": fit["verdict"] == "disk",
               "ask": words.against(model["name"], fit, table.whole(model, self.report)) if fit["fit"] == table.POOR else "",
               "estimate": bool(model.get("estimate")), "asks": table.asks(model),
               "download_bytes": self._to_download(model), "pack_bytes": model["pack-bytes"]}
        return {**row, "size": words.size(row), "download_text": words.download(row, str(self.models_dir))}

    def _download_text(self, drafts: bool, pictures: bool) -> str:
        """What the answers to the drafter and to pictures lead to; empty when all is there."""
        parts = [self.model, *([self.model["drafter"]] if drafts and "source" in self.model.get("drafter", {}) else [])]
        adds = pictures and "pictures" in self.model and not setup_packs.reads_pictures(self._pack())
        return words.downloads([(self._to_download(p), p["pack-bytes"]) for p in parts if not self._pack(p).exists()],
                               self._to_download(self.model["pictures"]) if adds else None)


def doctor_report(engine_bin: str, *words: str) -> dict:
    """What `tegel doctor` says of this PC. SetupError where Tegel cannot run on it."""
    run = subprocess.run([engine_bin, "doctor", "--json", *words, "--python", sys.executable], capture_output=True, text=True, encoding="utf-8",
                         errors="replace", stdin=subprocess.DEVNULL, timeout=DOCTOR_S)
    try:
        report = json.loads(run.stdout)
        failed = [c["message"] for c in report["checks"] if c["id"] in NEEDED and c["status"] == "fail"]
    except (ValueError, KeyError, TypeError):
        raise SetupError(f"tegel doctor gave no report: {(run.stderr or run.stdout).strip()[-300:]}") from None
    if failed:
        raise SetupError("\n".join(failed))
    return report


def another(config: Path) -> Path:
    """A name for the settings that is not taken."""
    return next(p for i in range(2, 10000) if not (p := config.with_name(f"{config.stem}-{i}{config.suffix}")).exists())


def write_config(config: Path, doc: dict, engine_bin: str) -> Path | None:
    """Writes the settings, checked as `tegel config check` does. A file that is there is kept under another name, which is returned."""
    from serve.config_check import problems
    config.parent.mkdir(parents=True, exist_ok=True)
    new, old = config.with_name(f".{config.name}.new"), None
    try:
        new.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        if wrong := problems(str(new), engine_bin):
            raise SetupError("Tegel refuses these settings: " + "; ".join(e["message"] for e in wrong))
        if config.exists():
            old = Path(shutil.copy2(config, another(config)))              # a copy, so that there is a settings file at every moment
        os.replace(new, config)
        return old
    finally:
        new.unlink(missing_ok=True)


def must_not_exist(pack: Path) -> None:
    if pack.exists():
        raise SetupError(f"{pack} is there already, and Tegel cannot use it: move it away or delete it, then try again")


def end(child: subprocess.Popen) -> None:
    """Ends a tool with the processes it started."""
    if os.name == "nt":
        child.kill()
    else:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
    child.wait()


def answers(port: int) -> bool:
    """Whether the server has its model loaded."""
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            return bool(json.load(r).get("loaded"))
    except (OSError, ValueError):
        return False


def check_port(port: int) -> None:
    from serve.server import check_listener
    check_listener("127.0.0.1", port, "--port")


def free_port() -> int:
    for port in range(PORT, PORT + PORTS):
        with contextlib.suppress(OSError):
            check_port(port)
            return port
    return PORT
