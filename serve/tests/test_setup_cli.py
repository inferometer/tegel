"""`tegel setup` in the terminal, over the stand-ins of test_setup."""
import json
import os
import re

from serve import setup_cli
from serve.tests.test_setup import drafts, hub, pc, posix  # noqa: F401 - fixtures


@posix
def test_the_terminal_asks_and_starts(pc, tmp_path, monkeypatch, capsys):
    (tmp_path / "basalt_config.json").write_text("mine")
    answers = iter(["x", "1", "", "", "4", "16k", "16384", "", "", "", "", "", "", "", ""])   # one of them for how many chats write at once
    started = []
    monkeypatch.setattr(setup_cli, "ask", lambda q: next(answers))
    monkeypatch.setattr(setup_cli.os, "execv", lambda path, words: started.append(words))
    setup_cli.run(pc)
    shown = capsys.readouterr().out
    shown = " ".join(shown.split())
    assert "a whole number from 2,048" in shown and "RTX 3070, 8 GB" in shown
    assert "A number from 1 to 2" in shown and "UD-IQ4_XS by a: 5.3 GB VRAM, 19 GB RAM. Fits" in shown
    assert (tmp_path / "models/sub/0").exists()                             # Enter alone deletes nothing
    assert (tmp_path / "basalt_config.json").read_text() == "mine"          # nor does it replace the settings
    assert json.loads((tmp_path / "basalt_config-2.json").read_text())["models"][0]["max-context"] == 16384
    assert started and started[0][3] == str(tmp_path / "basalt_config-2.json")


@posix
def test_the_downloads_are_deleted_after_a_yes(pc, tmp_path, monkeypatch, capsys):
    pc.check()
    pc.wait()
    pc.begin("qwen4/UD-IQ4_XS")
    pc.wait()
    monkeypatch.setattr(setup_cli, "ask", lambda q: "y")
    setup_cli.offer_delete(pc, pc.view())
    assert "Deleted, 1 MB." in capsys.readouterr().out and not (tmp_path / "models/sub/0").exists()


def test_text_is_wrapped_at_words_and_coloured_after_that(monkeypatch, capsys):
    monkeypatch.setattr(setup_cli.shutil, "get_terminal_size", lambda: os.terminal_size((20, 40)))
    setup_cli.say(("Name", "label"), "  three little words", ("\nand one", "ok"), indent=2, hang=4)
    plain = capsys.readouterr().out
    assert plain == "  Name  three\n    little words\n  and one\n"
    monkeypatch.setattr(setup_cli, "color_on", lambda: True)
    setup_cli.say(("Name", "label"), "  three little words", ("\nand one", "ok"), indent=2, hang=4)
    coloured = capsys.readouterr().out
    assert "\x1b[" in coloured and re.sub(r"\x1b\[[0-9;]*m", "", coloured) == plain


def test_without_a_terminal_it_says_so(monkeypatch, capsys):
    monkeypatch.setattr(setup_cli.sys.stdin, "isatty", lambda: False, raising=False)
    monkeypatch.setattr(setup_cli.doctor, "environment_problems", list)
    assert setup_cli.main(["--engine-bin", "b"]) == 2 and "terminal" in capsys.readouterr().err


@posix
def test_the_terminal_names_a_full_disk(pc, monkeypatch, capsys):
    monkeypatch.setattr(pc, "_disk_free", lambda: 0)
    pc.check()
    pc.wait()
    monkeypatch.setattr(setup_cli, "ask", lambda q: "")
    assert setup_cli.choose_model(pc.view()) is None                        # nothing but the link is left to choose
    shown = " ".join(capsys.readouterr().out.split())
    assert "--models-dir FOLDER" in shown and "Not enough free disk Qwen4-35B-A3B" in shown and "Does not fit this PC" not in shown


@posix
def test_a_link_in_the_terminal(pc, monkeypatch, capsys):
    from serve import setup_fetch, setup_link
    asked = []

    def look(where, known):
        asked.append(where)
        if len(asked) == 1:
            raise setup_fetch.FetchError("nothing there")
        return [{**known[0], "model": "a/b", "name": "Linked"}]
    monkeypatch.setattr(setup_link, "look", look)
    answers = iter(["2", "", "2", "http://evil", "2", "a/b", "y", "", "", "", "1", "", "n"])
    monkeypatch.setattr(setup_cli, "ask", lambda q: next(answers))
    setup_cli.run(pc)
    shown = capsys.readouterr().out
    assert "This is no link" in shown and "Nothing there" in shown and "Linked" in shown and [w["repo"] for w in asked] == ["a/b", "a/b"]
    assert next(answers, None) is None and pc.view()["state"] == "ready"


@posix
def test_the_yes_for_a_link_comes_when_its_numbers_are_known(pc, tmp_path, monkeypatch, capsys):
    from serve import setup_link
    from serve.tests.test_setup import table
    entry = table.load()[0]
    guess = {k: v for k, v in entry.items() if k != "memory"} | {"id": "x", "model": "a/b", "name": "Linked", "estimate": True, "pack-bytes": 1}
    monkeypatch.setattr(setup_link, "look", lambda where, known: [guess])

    def inspect():
        pc.model = {**{k: v for k, v in guess.items() if k != "estimate"}, "memory": entry["memory"], "pack-bytes": 3_800_000_000}
        pc.found, pc.state = [pc.model], "confirm"
    monkeypatch.setattr(pc, "_inspect", inspect)
    said = []

    def answer(question, answers=iter(["2", "a/b", "n", "2", "y", "", "", "", "n"])):
        said.append((question, capsys.readouterr().out))
        return next(answers)
    monkeypatch.setattr(setup_cli, "ask", answer)
    setup_cli.run(pc)
    asked = [out for q, out in said if q.startswith("Start the download?")]
    assert len(asked) == 2 and all("makes a file of 3.8 GB" in " ".join(out.split()) for out in asked)      # a no, then a yes to the same size
    assert pc.view()["state"] == "ready" and (tmp_path / "models/p.basalt").exists()


@posix
def test_a_pack_that_is_there_goes_straight_to_the_settings(pc, tmp_path, monkeypatch, capsys):
    (tmp_path / "models").mkdir()
    (tmp_path / "models/p.basalt").write_bytes(b"ready")
    answers = iter(["", "", "", "n"])                                       # the model, the settings, no tune, no start
    monkeypatch.setattr(setup_cli, "ask", lambda q: next(answers))
    setup_cli.run(pc)
    shown = capsys.readouterr().out
    assert next(answers, None) is None and shown.index("On this PC") < shown.index("p.basalt") < shown.index("Another model from")
    assert pc.view()["state"] == "ready"


@posix
def test_what_it_is_for_is_asked_before_the_yes(drafts, tmp_path, monkeypatch, capsys):
    """The one yes to the download comes after the answer, since the drafter belongs to it."""
    said = []

    def answer(question, answers=iter(["", "3", "", "n", "", "1", "", "", "", "", "", "n"])):
        said.append(question)
        return next(answers)
    monkeypatch.setattr(setup_cli, "ask", answer)
    drafts.back()
    setup_cli.run(drafts)
    shown = " ".join(capsys.readouterr().out.split())
    asked = [q.removesuffix(" ") for q in said if q.startswith(("For", "Use the", "Start the"))]
    assert asked == ["For [4]", "Use the drafter? [y/N]", "Start the download? [Y/n]", "For [4]", "Use the drafter? [Y/n]", "Start the download? [Y/n]"]
    assert said[-2:] == ["Tune it now? [y/N]", "Start it now? [Y/n]"] and "Drafting: the drafter" in shown
    assert "So setup leaves it off" in shown and "Downloads 3 MB and makes files of" in shown
    assert json.loads((tmp_path / "basalt_config.json").read_text())["models"][0]["mtp"] == "models/d.basalt"


@posix
def test_pictures_are_asked_for_and_off_by_itself(pc, monkeypatch, capsys):
    from serve.tests.test_setup import file_of, table
    monkeypatch.setitem(table.load()[0], "pictures", {"card-mib": [10, 20], "source": {"repo": "a/b", "revision": "r", "files": [file_of(1)]}})
    said = []

    def answer(question, answers=iter(["", "", "", "", "", "", "n"])):
        said.append(question)
        return next(answers)
    monkeypatch.setattr(setup_cli, "ask", answer)
    setup_cli.run(pc)
    assert said[1:3] == ["Read pictures too? [y/N]", "Start the download? [Y/n]"] and "adds the part for pictures" not in capsys.readouterr().out
    assert "vision" not in json.loads(pc.config.read_text())["models"][0]


@posix
def test_a_model_with_short_chats_only_is_asked_for_once(pc, monkeypatch, capsys):
    from serve.tests.test_setup import table
    entry = table.load()[0]
    monkeypatch.setattr(table, "fit", lambda *a, fit=table.fit, **k: {**fit(*a, **k), **({} if k.get("context") else {
        "fit": table.POOR, "verdict": "short", "context": 24576, "wanted": 131072, "slower": None})})
    said = []

    def answer(question, answers=iter(["2", "", "2", "y", "", "", "", "", "n"])):
        said.append(question)
        return next(answers)
    monkeypatch.setattr(setup_cli, "ask", answer)
    setup_cli.run(pc)
    shown = " ".join(capsys.readouterr().out.split())
    assert shown.index("Another model from Hugging Face") < shown.index("Not recommended on this PC") < shown.index(entry["name"])
    assert "a chat of 128K tokens does not fit, 24K does" in shown and "only with chats of up to 24K tokens" in shown
    assert said.count("Set it up all the same? [y/N]") == 2 and pc.view()["state"] == "ready"
    assert json.loads(pc.config.read_text())["models"][0]["max-context"] == 24576


@posix
def test_tune_is_offered_with_its_command_and_only_a_yes_can_fail(pc, tmp_path, monkeypatch, capsys):
    from serve.tune import TuneError
    pc.config = tmp_path / "mine.json"
    (tmp_path / "models").mkdir()
    (tmp_path / "models/p.basalt").write_bytes(b"ready")

    class Tuning:
        trials = {"x": None}

        def __init__(self, busy, breaks):
            self.busy, self.breaks = busy, breaks

        def show(self):
            if self.busy:
                raise TuneError("The cards are in use")

        def run(self, use):
            if self.breaks:
                raise TuneError("no answer")

    def offered(answers, **how):
        monkeypatch.setattr(pc, "tuning", lambda: Tuning(**how))
        monkeypatch.setattr(setup_cli, "ask", lambda q, left=iter(answers): next(left))
        capsys.readouterr()
        setup_cli.offer_tune(pc)
        return " ".join(capsys.readouterr().out.split())
    pc.use = "mix"
    monkeypatch.setattr(pc, "tuning", lambda: Tuning(False, False))
    pc.check()
    pc.wait()
    pc.begin("qwen4/UD-IQ4_XS")
    pc.wait()
    pc.save("recommended")
    pc.use = "mix"
    command = f"tune --config {tmp_path / 'mine.json'}"
    no, busy, broken = offered(["n"], busy=False, breaks=False), offered([], busy=True, breaks=False), offered(["y"], busy=False, breaks=True)
    assert command in no and "cannot" not in no and "did not work" not in no
    assert "Tune cannot be offered now: The cards are in use" in busy and command in busy and "did not work" not in busy
    assert broken.count(command) == 1 and broken.endswith("The tune did not work: no answer")
