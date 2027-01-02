"""`tegel tune`: what it tries on which PC, when it changes a setting, and that the settings file is safe. No model is loaded."""
import io
import json
import sys
from pathlib import Path

import pytest

from serve import bench, setup_models as table, tune
from serve.tests.test_setup import ENGINE, G1080, R2070, R3070, card, posix, report
from serve.util import vram

QWEN, NEMO, MUSE = (next(m for m in table.load() if m["id"].startswith(name)) for name in ("qwen4/UD-IQ4_XS", "nemochonk", "muse"))
CORES = {"cores": 6, "performance_cores": 6, "l3_cores": [3, 3], "expert_threads": 6}
MATRIX, = QWEN["rounding"]
# an option that only speeds reading, and only on newer cards: the table's rows have no such one at present
READS = {"flag": "kv", "value": "int8", "title": "K/V", "choices": ["in 16 bits", "in 8 bits"], "faster": "K/V in 8 bits", "speeds": "reading", "arch-min": 7.5,
         "cards": "a GTX card reads no faster with it", "price": "It changes the output a little.", "file": "UD-IQ4_XS", "figures": "The figures of a test."}


@pytest.fixture
def pc(tmp_path, monkeypatch):
    """A settings file with Qwen4 and its drafter on two cards. `times` maps an entry and the number of the start to seconds of a turn."""
    from serve.config import ENGINE_FLAGS
    monkeypatch.setattr(vram, "processes", lambda index: [])
    (tmp_path / "report").write_text(json.dumps(report(R3070, R2070, free=20) | {"cpu": CORES}))       # no room for the table in RAM
    engine = tmp_path / "tegel"
    engine.write_text(ENGINE.format(python=sys.executable, report=str(tmp_path / "report"), flags="\n".join("--" + k for k in ENGINE_FLAGS)))
    engine.chmod(0o755)
    (tmp_path / "models").mkdir()
    for name in (QWEN["pack"], QWEN["drafter"]["pack"]):
        (tmp_path / "models" / name).write_bytes(b"")
    config = tmp_path / "basalt_config.json"
    config.write_text(json.dumps({"version": 2, "server": {"port": 9}, "models": [
        {"model": f"models/{QWEN['pack']}", "alias": "qwen", "gpu": "0,1", "gpu-mode": "split", "mtp": f"models/{QWEN['drafter']['pack']}"}]}))

    class Pc:
        path, engine_bin, tried = config, str(engine), []

        @staticmethod
        def offers(option):
            """The option is the only one that the model's table has."""
            monkeypatch.setattr(table, "load", lambda known=table.load(): [{**m, "rounding": [option]} if m["model"] == "qwen4" else m for m in known])

        @staticmethod
        def times(seconds, read=lambda _entry: 1.0):
            def measure(_self, entry, title=""):
                Pc.tried.append(seen(entry))
                return {"read": read(entry), "write": seconds(entry, len(Pc.tried)), "turns": [{}], "state": state(entry)}
            monkeypatch.setattr(tune.Tune, "measure", measure)

        @staticmethod
        def tune(*words):
            return tune.main(["--engine-bin", str(engine), "--config", str(config), *words])
    return Pc


def state(entry):
    """What a server would say of the entry: a cut after 20 of 48 layers where nothing is set."""
    first = entry.get("gpu-share", "20,28").split(",")[0]
    return {"two_cards": f"split:{first}/48" if "," in entry["gpu"] else None, "lookup": entry.get("suffix-draft", 3),
            "drafter": entry.get("mtp"), "rounding": [o["flag"] for o in (READS, MATRIX) if o["flag"] in entry]}


def seen(entry):
    return " ".join([entry["gpu"], *(["cut " + entry["gpu-share"]] if "gpu-share" in entry else []), *(["drafter"] if "mtp" in entry else []),
                     *(["lookup"] if state(entry)["lookup"] else []), *(["int8"] if entry.get("kv") == "int8" else [])])


def runs(*seconds):
    return [{"read": 0.0, "write": s} for s in seconds]


def test_a_setting_changes_only_when_both_runs_are_clearly_better():
    def pick(a, b):
        found = tune.decide([runs(*a), runs(*b)])
        return found["pick"], found["decided"]
    assert pick((10, 10.1), (9, 9.1)) == (1, True)
    assert pick((9, 9.1), (10, 10.1)) == (0, True)              # the present one is better
    assert pick((10, 10.1), (9.8, 9.8)) == (0, False)           # by 2.5 %
    assert pick((10, 12), (9, 9.5)) == (0, False)               # by less than the runs differ
    assert pick((10, 11), (9, 10.5)) == (0, False)              # one run is not better
    assert pick((10,), (5,)) == (0, False)                      # the time was up
    assert pick((10,), (10.1,)) == (0, False) and pick((10,), (11,)) == (0, True)       # it cannot win any more


def tried(model, entry, tmp_path, *cards, cpu=CORES, state=None, **ram):
    """What there is to try for each setting: the choices beside the present one, or why there is none."""
    made = {title: make(model, entry, report(*cards, **ram) | {"cpu": cpu}, tmp_path, state) for title, make in tune.SETTINGS.items()}
    return {title: c if isinstance(c, str) else [label for label, _ in c.others] or c.text for title, c in made.items()}


def test_the_cards_are_tried_where_there_is_a_choice(tmp_path):
    muse, nemo = ({"model": m["pack"], "gpu": "0,1", "gpu-mode": m["two-cards"]} for m in (MUSE, NEMO))
    one = tried(NEMO, {"model": NEMO["pack"]}, tmp_path, G1080)
    assert (one["Cards"], one["First card"], one["Second card"], one["Layer cut"]) == ("there is one card", *["one card is used"] * 3)
    assert tried(NEMO, {"model": NEMO["pack"], "gpu": 0}, tmp_path, R3070, R2070)["Cards"] == ["RTX 3070 and RTX 2070 SUPER"]
    two = tried(MUSE, muse, tmp_path, R3070, R2070)
    assert two["First card"] == ["RTX 2070 SUPER"] and "less of the model" in two["Cards"] and "one way" in two["Second card"]
    assert "one kind" in tried(MUSE, muse, tmp_path, R3070, {**R3070, "index": 1})["First card"]
    assert "experts only" in tried(NEMO, nemo, tmp_path, R3070, R2070)["Second card"]
    split, peer = (tried(NEMO, nemo, tmp_path, R3070, R2070, state={"two_cards": s}) for s in ("split:9/12", "peer"))
    assert (split["Second card"], split["Layer cut"]) == (["experts only"], ["11 of 12", "7 of 12"])
    assert peer["Second card"] == ["a part of the layers"] and "do not share" in peer["Layer cut"]
    assert tried(NEMO, nemo, tmp_path, R3070, R2070, state={"two_cards": "split:11/12"})["Layer cut"] == ["9 of 12"]


def size(name):
    return next(m for m in table.load() if m["id"] == name)


@pytest.mark.parametrize("name, context, main_alone", [
    # (24 + 8 GB, 16 + 8 GB, 12 + 12 GB): with experts the main card alone is always a choice, since RAM holds the others
    ("qwen4/UD-IQ4_XS", 0, (True, True, True)), ("qwen4/UD-IQ1_S", 0, (True, True, True)), ("nemochonk/UD-Q4_K_XL", 0, (True, True, True)),
    # a model without experts: where the main card holds as much of it as both, which 12 GB do not
    ("muse/GSQ-RCO-IQ3_S", 0, (True, True, False)),
    # the 27B's chat is large: 16 GB hold the model with 32,768 tokens of it and not with 131,072
    ("qwen38-27b/UD-IQ3_XXS", 0, (True, False, False)), ("qwen38-27b/UD-IQ3_XXS", 32768, (True, True, False)),
    ("qwen38-27b/UD-Q3_K_XL", 32768, (True, True, False))])
def test_the_main_card_alone_is_tried_where_it_holds_as_much(tmp_path, name, context, main_alone):
    model = size(name)
    entry = {"model": model["pack"], "gpu": "0,1", "gpu-mode": model["two-cards"], **({"max-context": context} if context else {})}
    pairs = ((card(0, "RTX 3090", "8.6", 24), R2070), (card(0, "RTX A4000", "8.6", 16), R2070),
             (card(0, "RTX 3060", "8.6", 12), card(1, "RTX 2060", "7.5", 12)))
    for (main, second), offered in zip(pairs, main_alone):
        found = tried(model, entry, tmp_path, main, second)["Cards"]
        assert found == [f"{main['name']} alone"] if offered else "less of the model" in found, (name, main["name"], found)
        back = tried(model, {**entry, "gpu": "0"} | {"gpu-mode": None}, tmp_path, main, second)["Cards"]    # and from one card to both
        assert back == [f"{main['name']} and {second['name']}"]


def test_a_setting_of_the_cards_counts_the_chats_first_reading():
    """Two cards that read a long chat faster and a question in it slower: the long reading decides with the rest, only for the cards."""
    one, two = ([{"read": r, "write": 3.0, "long": long} for _ in range(2)] for r, long in ((0.5, 5.0), (0.6, 4.0)))
    assert tune.decide([one, two])["pick"] == 0 and tune.decide([one, two], whole=True) == {"pick": 1, "decided": True, "gain": pytest.approx(0.9 / 8.5)}
    assert tune.turn(one[0]) == 3.5 and tune.turn(one[0], True) == 8.5 and tune.turn({"read": 1.0, "write": 2.0}, True) == 3.0
    assert tune.seconds(one, True) == {"read": 5.5, "write": 3.0} and tune.seconds(one) == {"read": 0.5, "write": 3.0}
    assert {"Cards", "First card", "Second card", "Layer cut"} == tune.WHOLE <= set(tune.SETTINGS)
    r = {"title": "Cards", "arms": (("RTX 3070 alone", {}), ("RTX 3070 and RTX 2070 SUPER", {})), "runs": (one, two), "whole": True, "pick": 1,
         "decided": True, "gain": 0.1}
    for run in one + two:
        run["turns"] = [{}]
    text = tune.result_text(r)
    assert "A turn and the chat's first reading took 7.60 s, and 8.50 s with RTX 3070 alone. Reading 4.60 against 5.50 s" in text
    assert "A turn took 3.60 s, and 3.50 s" in tune.result_text({**r, "whole": False})


def test_drafter_and_lookup_are_tried_alone_and_together(tmp_path):
    drafter = QWEN["drafter"]["pack"]
    on = {"model": QWEN["pack"], "mtp": drafter}
    (tmp_path / drafter).write_bytes(b"")
    both, alone = {"lookup": 3}, {"lookup": 0}
    assert tried(QWEN, on, tmp_path, G1080, state=both)["Drafting"] == ["repeats from the chat alone", "the drafter alone"]
    assert tried(QWEN, on, tmp_path, G1080, state=alone)["Drafting"] == ["the drafter and repeats from the chat", "repeats from the chat alone"]
    choice = tune.drafting(QWEN, on, {}, tmp_path, both)
    assert [entry for _, entry in choice.others] == [{"model": QWEN["pack"], "suffix-draft": 3}, {**on, "suffix-draft": 0}]
    own = {"model": NEMO["pack"], "gpu": "0,1", "mtp": drafter}                                  # a file that the setup does not offer
    assert tried(NEMO, own, tmp_path, R3070, R2070, state=both)["Drafting"] == ["repeats from the chat alone", "the drafter alone"]
    assert "mtp" not in tune.drafting(NEMO, own, {}, tmp_path, both).others[0][1]
    assert tried(NEMO, {"model": NEMO["pack"]}, tmp_path, R3070, state=both)["Drafting"] == ["no drafting"]
    (tmp_path / drafter).unlink()
    assert tried(QWEN, {"model": QWEN["pack"]}, tmp_path, G1080, state=both)["Drafting"] == ["no drafting"]
    assert tried(MUSE, {"model": MUSE["pack"]}, tmp_path, R3070, state=alone)["Drafting"] == ["no drafting"]
    assert tried(MUSE, {"model": MUSE["pack"], "spec": 0}, tmp_path, R3070, state=alone)["Drafting"] == ["the drafter alone"]


def test_the_threads_are_tried_on_a_cpu_with_unlike_cores(tmp_path):
    def of(cpu, **more):
        return tried(QWEN, {"model": QWEN["pack"], **more}, tmp_path, R3070, cpu=cpu)["CPU threads"]
    assert of(CORES) == "its 6 cores are alike" and "not known" in of(None)
    assert of({**CORES, "cores": 14, "performance_cores": 6, "l3_cores": [14], "expert_threads": 14}) == ["6"]
    assert of({**CORES, "cores": 16, "performance_cores": 16, "l3_cores": [8, 8], "expert_threads": 16}) == ["8"]
    assert "quota" in of({**CORES, "cores": 16, "performance_cores": 16, "l3_cores": [16], "expert_threads": 5})
    assert of(CORES, **{"pool-workers": 4}) == ["6"]                                            # the engine's own number
    small = {**QWEN, "memory": {**QWEN["memory"], "experts": 10 << 20}}
    assert "whole model" in tried(small, {"model": "x", "max-context": 8192}, tmp_path, R3070, cpu={**CORES, "performance_cores": 4})["CPU threads"]


def test_the_table_is_tried_in_ram_where_it_has_room(tmp_path, monkeypatch):
    entry = {"model": QWEN["pack"]}
    assert tried(NEMO, entry, tmp_path, R3070)["N-gram table"] == "the model has none"
    if hasattr(tune.os, "posix_fadvise"):
        assert "RAM lacks" in tried(QWEN, entry, tmp_path, R3070, free=25)["N-gram table"]
        assert tried(QWEN, entry, tmp_path, R3070, free=40)["N-gram table"][0]== "the table in RAM (11 GB for as long as the model is loaded)"
        assert tried(QWEN, {**entry, "ple-io": "ram"}, tmp_path, R3070, free=5)["N-gram table"] == ["the table on the drive"]
    monkeypatch.delattr(tune.os, "posix_fadvise", raising=False)
    assert "Linux" in tried(QWEN, entry, tmp_path, R3070, free=40)["N-gram table"]


def test_long_chats_are_tried_in_ram_where_vram_holds_them(tmp_path):
    def of(cards, context=131072, model=QWEN, **more):
        entry = {"model": model["pack"], "gpu": ",".join(str(c["index"]) for c in cards), "max-context": context}
        return tried(model, entry, tmp_path, *cards, **more)["Long chats"]
    assert of([R3070, R2070]) == ["the chat in RAM"]
    assert "already" in of([R3070], 262144) and "too short" in of([R3070, R2070], 65536) and "no room" in of([R3070, R2070], free=14)
    assert "in VRAM" in of([R3070, R2070], model=NEMO)


def test_the_result_is_a_sentence_with_every_label(tmp_path):
    nemo = {"model": NEMO["pack"], "gpu": "0,1", "gpu-mode": "auto"}
    choices = tune.second_card(NEMO, nemo, {"usable_gpus": [0, 1], "gpus": [R3070, R2070]}, tmp_path, {"two_cards": "peer"})
    run = [{"read": 6.0, "write": 9.0, "turns": [{}]}], [{"read": 8.0, "write": 9.0, "turns": [{}]}]
    text = tune.result_text({"title": "Second card", "arms": ((choices.now, nemo), choices.others[0]), "runs": run, **tune.decide(run)})
    assert text.startswith("Second card: stays experts only. A turn took 15.00 s, and 17.00 s with a part of the layers. ")


@posix
def test_the_faster_settings_are_written_and_can_be_undone(pc, capsys):
    pc.offers(READS)
    before = pc.path.read_text()
    pc.times(lambda entry, n: 9 - ("mtp" not in entry) - {"20": 0, "22": 1, "24": 2}.get(state(entry)["two_cards"][6:8], 0)
             if "," in entry["gpu"] else 12)
    assert pc.tune("--for", "stories") == 0
    assert pc.tried == [
        "0,1 drafter lookup", "0 drafter lookup",                                   # one card cannot win any more after one start
        "1,0 drafter lookup",                                                       # against the start that is known
        "0,1 lookup", "0,1 lookup", "0,1 drafter lookup", "0,1 drafter",
        "0,1 cut 22,26 lookup", "0,1 cut 22,26 lookup", "0,1 lookup",               # it wins, so one step more that way
        "0,1 cut 24,24 lookup", "0,1 cut 24,24 lookup", "0,1 cut 22,26 lookup",
        "0,1 cut 24,24 lookup int8", "0,1 cut 24,24 lookup int8", "0,1 cut 24,24 lookup"]      # all four: reading decides it
    shown = " ".join(capsys.readouterr().out.split())
    assert "Measured on this PC" in shown and "CPU threads" in shown.split("Nothing to choose here: ")[1] and "Not " not in shown.split("The cards must")[0]
    assert ("Drafting: now repeats from the chat alone. A turn took 9.00 s, and 10.00 s with the drafter and repeats from the chat. "
            "Reading 1.00 against 1.00 s") in shown
    entry = json.loads(pc.path.read_text())["models"][0]
    assert "mtp" not in entry and entry["gpu-share"] == "24,24" and "measured" not in pc.path.read_text()
    note = json.loads(tune.note_path(pc.path).read_text())
    assert note["what"].startswith("measured on this PC") and note["model"] == "qwen" and note["date"] and note["for"] == "stories"
    assert (pc.path.parent / note["before"]).read_text() == before
    assert pc.tune("--undo") == 0 and pc.path.read_text() == before
    assert pc.tune("--undo") == 1 and "nothing to undo" in capsys.readouterr().err


@posix
def test_without_a_clear_winner_nothing_changes(pc, capsys):
    before = pc.path.read_text()
    pc.times(lambda _entry, n: 5 - (n == 2) + (n == 3))
    assert pc.tune("--for", "mix") == 0
    assert pc.path.read_text() == before and "too close to decide" in " ".join(capsys.readouterr().out.split())
    assert not list(pc.path.parent.glob("basalt_config-*.json"))


@posix
def test_a_second_run_that_loses_is_no_lack_of_time(pc, capsys):
    pc.times(lambda _entry, n: {2: 9, 3: 11}.get(n, 10))
    assert pc.tune("--for", "mix", "--full") == 0
    shown = " ".join(capsys.readouterr().out.split())
    assert "too close to decide" in shown and "the time was up" not in shown


@posix
def test_a_stop_changes_nothing(pc, capsys):
    before = pc.path.read_text()

    def stop(entry, n):
        if n == 6:
            raise KeyboardInterrupt
        return 5 + (entry["gpu"] == "0,1")                      # one card has won by then
    pc.times(stop)
    assert pc.tune("--for", "mix") == 130
    assert pc.path.read_text() == before and not tune.note_path(pc.path).exists() and "as they were" in capsys.readouterr().out


@posix
def test_a_choice_the_pc_cannot_run_or_that_changes_nothing_loses(pc, monkeypatch, capsys):
    def seconds(entry, _n):
        if entry["gpu"] == "0":
            raise bench.BenchError("no room")
        return 1.0 + len(entry)
    pc.times(seconds)
    monkeypatch.setitem(globals(), "state", lambda entry: {"two_cards": "split:20/48", "lookup": 3, "drafter": entry.get("mtp")})
    assert pc.tune("--for", "mix") == 0
    shown = " ".join(capsys.readouterr().out.split())
    assert "RTX 3070 alone: does not start" in shown and "The drafter alone: changes nothing here" in shown


@posix
def test_no_start_begins_that_ends_after_the_time(pc, monkeypatch, capsys):
    clock = [0.0]
    monkeypatch.setattr(tune.time, "monotonic", lambda: clock[0])

    def slow(*_):
        clock[0] += 40
        return 5
    pc.times(slow)
    assert pc.tune("--for", "mix") == 0
    assert len(pc.tried) == 5                                   # a choice can take three starts, and the last would then end at 320 s
    shown = " ".join(capsys.readouterr().out.split())
    assert "A start takes 40 s here, so 5 minutes at most are enough for: Cards, First card. These follow only if time is left: Drafting," in shown
    note = json.loads(tune.note_path(pc.path).read_text())
    assert "was not measured: the time was up" in note["results"][-1]["text"]
    pc.tried.clear()
    assert pc.tune("--for", "coding", "--full") == 0 and len(pc.tried) > 5


@posix
def test_slow_starts_still_decide_the_first_setting(pc, monkeypatch, capsys):
    clock = [0.0]
    monkeypatch.setattr(tune.time, "monotonic", lambda: clock[0])

    def slow(entry, _n):
        clock[0] += 100
        return 5 + (entry["gpu"] == "0,1")
    pc.times(slow)
    assert pc.tune("--for", "mix") == 0
    assert pc.tried == ["0,1 drafter lookup", "0 drafter lookup", "0 drafter lookup", "0,1 drafter lookup"]
    assert "so 8 minutes at most are enough for: Cards." in " ".join(capsys.readouterr().out.split())
    assert json.loads(pc.path.read_text())["models"][0]["gpu"] == "0"


@posix
def test_an_undo_leaves_later_settings_alone(pc, capsys):
    pc.times(lambda entry, _n: 5 + (entry["gpu"] == "0,1"))
    assert pc.tune("--for", "mix") == 0
    doc = json.loads(pc.path.read_text())
    doc["models"][0]["model"] = "models/another.basalt"
    pc.path.write_text(json.dumps(doc))
    assert pc.tune("--undo") == 1 and "changed after the tune" in capsys.readouterr().err
    assert json.loads(pc.path.read_text()) == doc


@posix
def test_it_refuses_beside_a_running_server_and_without_an_answer(pc, monkeypatch, capsys):
    pc.times(lambda *_: 1)
    assert pc.tune() == 1 and "--for" in capsys.readouterr().err
    monkeypatch.setattr(bench, "get", lambda *_: {"loaded": False})
    assert pc.tune("--for", "mix") == 1 and "stop it" in capsys.readouterr().err
    assert pc.tried == []


@posix
def test_nothing_left_is_one_line(pc, monkeypatch, capsys):
    monkeypatch.setitem(tune.SETTINGS, "Drafting", lambda *_: "the model has no drafter")
    (pc.path.parent / "report").write_text(json.dumps(report(R3070, free=20)))
    doc = json.loads(pc.path.read_text())
    doc["models"][0] = {"model": doc["models"][0]["model"]}
    pc.path.write_text(json.dumps(doc))
    (pc.path.parent / "models" / QWEN["drafter"]["pack"]).unlink()
    assert pc.tune() == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "nothing is left to tune" in out and "Drafting: the model has no drafter" in out
    assert "Prompt attention" not in out and "Output matrix: it takes output.weight in Q6_K" in out


def test_a_model_is_named_by_its_alias_or_file():
    doc = {"models": [{"model": "models/a.basalt", "alias": "one"}, {"model": "b.basalt"}]}
    assert [tune.pick_model(doc, w) for w in ("one", "/some/where/b", "b.basalt")] == [0, 1, 1]
    for wanted in (None, "c"):
        with pytest.raises(tune.TuneError, match="one, b.basalt"):
            tune.pick_model(doc, wanted)


def test_a_start_is_timed_with_the_text_of_the_use(tmp_path, monkeypatch):
    asked, given = [], {}

    class Server(bench.OwnServer):
        def __init__(self, engine, words, log, tell):
            super().__init__(engine, words, log, tell)
            given.update(json.loads(Path(words[1]).read_text()), words=words)

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            pass

    def request(_base, chat, count):
        nonlocal asked
        asked.append((chat, count))
        long = len(chat) == 1 and len(chat[0]["content"]) > 4 * tune.COLD and not chat[0]["content"].startswith("Read this.")
        return {"read": 5.0 if long else 1.0, "write": 1.0, "prompt": 16000 if long else 9, "kept": 0, "written": min(count, 16)}
    monkeypatch.setattr(bench, "OwnServer", Server)
    monkeypatch.setattr(tune, "request", request)
    entry = {"model": "m.basalt", "conversation-cache-disk-mib": 100, "mtp": "d.basalt"}
    monkeypatch.setattr(tune, "state_of", lambda _base: {"lookup": 3})
    found = tune.Tune("tegel", tmp_path / "c.json", "mix", 300, {}, 131072).measure(entry)
    assert (found["read"], found["write"], found["long"]) == (3.0, 3.0, 5.0) and list(tmp_path.iterdir()) == []
    assert given["models"] == [{"model": "m.basalt", "mtp": "d.basalt"}] and given["words"][2:] == ["--totals-file", "none"]
    assert [n for _, n in asked[:5]] == [16, 16, 106, 106, 106]  # the first start of all answers them once before, the kept chat too
    assert asked[1][0][0]["content"].startswith("Read this.") and asked[5][0][0]["content"] in asked[1][0][0]["content"]
    asked = asked[5:]
    kept = asked[0][0]
    assert all(chat[:1] == kept and len(chat) == 3 for chat, _ in asked[1:]) and [n for _, n in asked] == [16, 106, 106, 106]
    shared = {"conversation-cache-disk-mib": 4096, "conversation-cache-dir": "chats", "draft-log": "drafts.txt", "conversation-cache-mib": 512}
    tune.Tune("tegel", tmp_path / "c.json", "stories", 300, shared, 131072).measure({**entry, "conversation-cache-dir": "mine"})
    assert given["engine"] == {"conversation-cache-mib": 512} and given["models"] == [{"model": "m.basalt", "mtp": "d.basalt"}]
    asked = []
    tune.Tune("tegel", tmp_path / "c.json", "stories", 300, {}, 131072).measure(entry)
    # hello, the kept chat and both turns once before; then the kept chat, the next turn in it and a new chat
    assert [n for _, n in asked] == [16, 16, 160, 160, 16, 160, 160] and all("lighthouse" in asked[i][0][-1]["content"] for i in (5, 6))
    kept, turn, cold = (asked[i][0] for i in (4, 5, 6))
    assert turn[:1] == kept and len(turn) == 3 and len(cold) == 1 and cold[0]["content"][:200] not in kept[0]["content"]
    assert 4000 * 4 <= len(kept[0]["content"]) < 4100 * 4 and 300 * 4 <= len(turn[2]["content"]) < 400 * 4 and len(cold[0]["content"]) > 2000 * 4
    short = tune.text_of("chat", 4096)
    assert len(short) == 3 and 2048 * 4 <= len(short[0][0]["content"]) < 2148 * 4
    asked = []
    tune.Tune("tegel", tmp_path / "c.json", "code", 300, {}, 131072, full=True).measure(entry, "N-gram table")
    assert [n for _, n in asked] == [1, 16, 16, 480, 16, 480]     # other text first


@pytest.mark.parametrize("context, full, kept, new", [(131072, False, 16000, 4000), (131072, True, 60000, 12000), (32768, True, 16000, 4000),
                                                      (8192, False, 4096, 1024)])
def test_a_follow_up_has_the_shape_of_work_on_code(context, full, kept, new):
    first, turn = tune.text_of("code", context, full)
    sizes = [len(chat[-1]["content"]) / tune.CHARS for chat in (first, turn)]
    assert sizes == pytest.approx([kept, new], abs=60) and turn[0] == first[0] and turn[-1]["content"][:400] not in first[0]["content"]


@posix
def test_a_choice_whose_server_fails_in_a_question_loses(pc, capsys):
    def seconds(entry, _n):
        if "," not in entry["gpu"]:
            raise tune.TuneError("the server did not answer a question: gone")
        return 10 - (entry["gpu"] == "1,0")                 # the setting after it is still measured, and changed
    pc.times(seconds)
    assert pc.tune("--for", "coding") == 0
    shown = " ".join(capsys.readouterr().out.split())
    assert "Cards: RTX 3070 alone: its server failed in a question" in shown and "First card: now RTX 2070 SUPER" in shown
    assert json.loads(pc.path.read_text())["models"][0]["gpu"] == "1,0"


@posix
def test_the_present_choice_that_fails_later_keeps_its_place(pc, capsys):
    def seconds(entry, n):
        if n == 4:                                          # its second start, after two faster ones of the other choice
            raise bench.BenchError("no")
        return 10 if "," in entry["gpu"] else 9
    pc.times(seconds)
    assert pc.tune("--for", "coding") == 0
    assert "RTX 3070 alone: not decided, since the present choice did not work again" in " ".join(capsys.readouterr().out.split())
    assert "," in json.loads(pc.path.read_text())["models"][0]["gpu"]


@posix
@pytest.mark.parametrize("held, whole, said", [([(7, 6 << 30)], 0, "6.0 GB of the RTX 2070 SUPER by a server"), ([(7, None)], 5 << 30, "5.0 GB of the RTX 2070 SUPER"),
                                               ([(7, None)], 1 << 30, ""), ([(7, 200 << 20)], 5 << 30, "")])
def test_cards_that_another_program_uses_stop_it_before_a_start(pc, monkeypatch, capsys, held, whole, said):
    monkeypatch.setattr(vram, "processes", lambda index: held if index == 1 else [])
    monkeypatch.setattr(vram, "used", lambda index: whole)
    monkeypatch.setattr(vram, "command", lambda pid: "a server")
    pc.times(lambda *_: 10)
    before = pc.path.read_bytes()
    assert pc.tune("--for", "coding") == bool(said) and bool(pc.tried) != bool(said)
    if said:
        assert f"The cards are in use: {said}. " in capsys.readouterr().err and pc.path.read_bytes() == before


def test_a_card_that_nothing_is_measured_on_may_be_in_use(pc, monkeypatch):
    monkeypatch.setattr(vram, "processes", lambda index: [(7, 6 << 30)] if index == 5 else [])
    tuning = tune.Tuning(pc.engine_bin, pc.path)
    tuning.report["gpus"].append({**G1080, "index": 5})
    tuning.free_cards()


@posix
def test_a_load_has_a_time_limit_by_the_size_of_the_file(tmp_path):
    model, config = tmp_path / "m.basalt", tmp_path / "c.json"
    with open(model, "wb") as f:
        f.truncate(30 * 10**9)
    config.write_text(json.dumps({"version": 2, "models": [{"model": "m.basalt"}]}))
    assert bench.model_bytes(["--config", str(config)]) == bench.model_bytes(["--model", str(model)]) == 30 * 10**9
    assert bench.model_bytes([]) == bench.model_bytes(["--model", str(tmp_path / "none")]) == bench.UNKNOWN
    assert bench.OwnServer("x", ["--model", str(model)], tmp_path / "log").limit == pytest.approx(600 + 1000)
    engine = tmp_path / "tegel"
    engine.write_text("#!/bin/sh\necho reading the model\nexec sleep 60\n")
    engine.chmod(0o755)
    server = bench.OwnServer(str(engine), ["--config", str(config)], tmp_path / "log", lambda _text: None)
    server.limit = 0.5
    with pytest.raises(bench.BenchError, match="(?s)was not loaded after 0 minutes, so the server was stopped.*reading the model"):
        server.__enter__()
    assert server.proc.poll() is not None


def test_what_rounds_more_is_tried_where_the_cards_and_the_file_can_run_it(tmp_path, monkeypatch):
    entry = {"model": QWEN["pack"], "gpu": "0"}

    def found(option, entry, *cards, shared=None):
        c = tune.rounding(option, QWEN, entry, shared or {}, report(*cards), tmp_path)
        return c if isinstance(c, str) else [(label, {k: v for k, v in e.items() if k not in entry}) for label, e in c.others]
    assert found(READS, entry, R3070) == [("in 8 bits", {"kv": "int8"})]
    assert "GTX" in found(READS, entry, G1080) and "GTX" in found(READS, {**entry, "gpu": "0,1"}, R3070, {**G1080, "index": 1})
    assert "already" in found(READS, {**entry, "kv": "fp16"}, R3070) and "already" in found(READS, entry, R3070, shared={"kv": "int8"})
    assert "does not have it" in found({**READS, "flag": "no-such-flag"}, entry, R3070)
    newer = {**READS, "arch-min": 8.0, "cards": "it is slower there"}
    assert found(newer, entry, R3070) == [("in 8 bits", {"kv": "int8"})]
    for cards in ((G1080,), (R2070,), (R3070, R2070)):
        assert "slower" in found(newer, {**entry, "gpu": ",".join(str(c["index"]) for c in cards)}, *cards)
    assert "Q6_K" in found(MATRIX, entry, G1080)                # the file does not say
    monkeypatch.setattr(tune, "tensor_type", lambda _pack, name: {"output.weight": "Q6_K"}[name])
    assert found(MATRIX, entry, G1080) == [("the likeliest words only", {"head-shortlist": True})]


def test_where_the_default_rounds_already_no_rounding_is_offered_and_elsewhere_16_bits_are(tmp_path, monkeypatch):
    for name in ("muse", "qwen38-27b"):
        model = next(m for m in table.load() if m["model"] == name)
        rows16, rows8 = model["rounding"]
        entry = {"model": model["pack"], "gpu": "0"}
        assert (rows16["value"], rows8["value"]) == ("int16", "int8") and rows16["own-arch-min"] == rows8["own-arch-min"] == 8.0

        def found(option, *cards):
            c = tune.rounding(option, model, {**entry, "gpu": ",".join(str(c["index"]) for c in cards)}, {}, report(*cards), tmp_path)
            return c if isinstance(c, str) else [(label, {k: v for k, v in e.items() if k not in entry and k != "gpu"}) for label, e in c.others]
        monkeypatch.setattr(tune, "led_by_low_types", lambda _pack: True)       # a file of the measured kind: on RTX 30 the default is int16
        for option in (rows16, rows8):
            back = found(option, R3070)
            assert isinstance(back, str) and "16 bits by default" in back and 'row-inputs = "fp32"' in back
        assert "not offered" in found(rows8, R3070)
        monkeypatch.setattr(tune, "led_by_low_types", lambda _pack: False)      # another file: the default is exact, and both are offered
        assert found(rows16, R3070) == [("in 16 bits", {"row-inputs": "int16"})] and found(rows8, R3070) == [("in 8 bits", {"row-inputs": "int8"})]
        for kind in (True, False):
            monkeypatch.setattr(tune, "led_by_low_types", lambda _pack, kind=kind: kind)
            assert found(rows8, R2070) == [("in 8 bits", {"row-inputs": "int8"})]                             # an RTX 20: the default is exact
            assert found(rows8, R3070, {**R2070, "index": 1}) == [("in 8 bits", {"row-inputs": "int8"})]      # and so with one beside an RTX 30
            assert "RTX 30 cards only" in found(rows16, R2070) and "RTX 30 cards only" in found(rows16, R3070, {**R2070, "index": 1})
            assert "GTX" in found(rows8, G1080) and "GTX" in found(rows8, R3070, {**G1080, "index": 1})


def test_a_packs_kind_is_read_from_its_tensors(tmp_path, monkeypatch):
    def pack(tensors):
        monkeypatch.setattr(tune.setup_packs, "ModelFile", lambda _path: type("F", (), {"read": lambda self, _part: json.dumps({"tensors": tensors})})())
        return tune.led_by_low_types(tmp_path / "x.basalt")
    t = lambda kind, size, dims=2: {"type": kind, "bytes": size, "shape": [4] * dims}
    assert pack({"blk.0.ffn_up.weight": t("IQ3_XXS", 7047), "blk.0.attn_q.weight": t("IQ4_XS", 2000), "output.weight": t("Q4_K", 961)})    # 70 %
    assert not pack({"blk.0.ffn_up.weight": t("IQ3_S", 4756), "blk.0.attn_q.weight": t("IQ4_XS", 7238)})                                  # 40 %
    assert not pack({"blk.0.ffn_up.weight": t("Q8_0", 9000), "token_embd.weight": t("IQ3_S", 99999), "blk.0.norm.weight": t("IQ3_S", 99999, 1)})
    assert not pack({"blk.0.ffn_up.weight": t("BF16", 9000)}) and not pack({})
    monkeypatch.setattr(tune.setup_packs, "ModelFile", lambda _path: (_ for _ in ()).throw(OSError("no such file")))
    assert not tune.led_by_low_types(tmp_path / "none.basalt")


def test_only_a_model_with_an_accuracy_test_has_what_rounds_more():
    have = {m["model"] for m in table.load() if m.get("rounding")}
    assert have == {"qwen4", "muse", "qwen38-27b"} and all(o["price"] and o["figures"] and o["file"] == "UD-IQ4_XS" for o in QWEN["rounding"])
    rows16, rows8 = next(m for m in table.load() if m["model"] == "muse")["rounding"]
    assert (rows16["flag"], rows16["value"], rows16["file"]) == ("row-inputs", "int16", "GSQ-RCO-IQ3_S") and "lost nothing" in rows16["price"]      # it missed a depth: the price has to say so
    assert (rows8["flag"], rows8["value"]) == ("row-inputs", "int8") and "outside Tegel's limit" in rows8["price"] and "-0.40 (-0.57)" in rows8["figures"]
    assert "17,408 test positions" in MATRIX["price"]


@posix
@pytest.mark.parametrize("named", [None, "accurate", "fast"])
def test_a_default_is_no_offer_and_a_named_prompt_attention_stays(pc, capsys, named):
    """One rounding is Qwen4's default on RTX cards: tune neither tries it nor calls it a rounding that somebody agreed to."""
    doc = json.loads(pc.path.read_text())
    if named:
        doc["models"][0]["prompt-attention"] = named
        pc.path.write_text(json.dumps(doc))
    pc.times(lambda entry, _n: 5 + (entry["gpu"] == "0,1"))      # one card wins, so the settings are written again
    assert pc.tune("--for", "stories", "--allow-rounding") == 0
    note, kept = tune.note_path(pc.path).read_text(), json.loads(pc.path.read_text())["models"][0]
    assert kept["gpu"] == "0" and kept.get("prompt-attention") == named
    assert "ttention" not in note and '"answer"' not in note and "ttention" not in capsys.readouterr().out


@posix
def test_what_rounds_more_is_kept_only_after_a_yes(pc, monkeypatch, capsys):
    pc.offers(READS)
    before = pc.path.read_text()

    class Terminal(io.StringIO):
        def isatty(self):
            return True
    pc.times(lambda *_: 10.0, lambda entry: 0.9 if "kv" in entry else 1.0)

    def tuned(*words, typed=None):
        if typed is not None:
            monkeypatch.setattr(sys, "stdin", Terminal(typed))
        assert pc.tune("--for", "stories", *words) == 0
        note = json.loads(tune.note_path(pc.path).read_text())["results"][-1]
        return " ".join(capsys.readouterr().out.split()), json.loads(pc.path.read_text())["models"][0].get("kv"), note
    shown, kept, note = tuned()                                 # nobody to ask
    assert pc.tried[-3:] == ["0,1 drafter lookup int8"] * 2 + ["0,1 drafter lookup"]         # B B A after the start that is known
    assert "It asks before it turns any of these on: K/V: in 16 bits or in 8 bits" in shown
    assert ("K/V in 8 bits: reading is 11 % faster here (0.90 s instead of 1.00). With the writing a turn took 10.90 s "
            "instead of 11.00. It changes the output a little. Left off: it changes the output") in shown
    assert "nobody is here to be asked" in shown and "--allow-rounding turns it on" in shown
    assert kept is None and pc.path.read_text() == before and (note["answer"], note["accuracy"]) == ("no", READS["price"])
    shown, kept, note = tuned(typed="?\n\n")                    # the figures, then Enter alone
    assert "Use it? Enter keeps the exact form. [y/N] (? shows the figures) UD-IQ4_XS. The figures of a test." in shown
    assert kept is None and pc.path.read_text() == before and note["answer"] == "no" and "K/V: stays in 16 bits" in note["text"]
    shown, kept, note = tuned(typed="y\n")
    assert kept == "int8" and note["answer"] == "yes" and "K/V: now in 8 bits" in note["text"] and "--undo" in shown
    assert pc.tune("--undo") == 0 and pc.path.read_text() == before
    shown, kept, note = tuned("--allow-rounding")
    assert kept == "int8" and "as --allow-rounding says" in shown and "Use it?" not in shown
    shown, kept, _ = tuned(typed="y\n")                         # it is in the settings now
    assert kept == "int8" and "Use it?" not in shown and "K/V" not in shown.split("Measured on this PC")[1]


def test_a_file_of_another_size_is_told_what_the_accuracy_was_measured_with(capsys):
    r = {"title": "Output matrix", "arms": (("a", {}), ("b", {})), "runs": ([{"read": 1, "write": 2, "turns": [{}]}] * 2, [{"read": 1, "write": 1.5, "turns": [{}]}] * 2)}
    tuning = tune.Tuning.__new__(tune.Tuning)
    tuning.rounding, tuning.model = {"Output matrix": MATRIX}, QWEN
    assert not tuning.keeps(r, False) and r["price"] == MATRIX["price"]
    for other in (next(m for m in table.load() if m["id"] == "qwen4/UD-Q4_K_XL"),
                  {**QWEN, "id": "pack/someone--tuned-UD-IQ4_XS.basalt", "model": "pack/someone--tuned-UD-IQ4_XS.basalt"}):      # the same size's name
        tuning.model = other
        assert not tuning.keeps(r, False) and r["price"].endswith("That was measured with UD-IQ4_XS, not with this file.")
    assert "Scoring only the likeliest words is faster here: a turn took 2.50 s instead of 3.00 (reading the same, writing 1.50 instead of 2.00)." in " ".join(
        capsys.readouterr().out.split())


def test_what_only_speeds_reading_is_judged_by_the_reading():
    def pick(a, b, reading=True):
        found = tune.decide([[{"read": r, "write": w} for r, w in arm] for arm in (a, b)], reading)
        return found["pick"], found["decided"]
    slow, fast = [(2.09, 6.7), (2.10, 6.9)], [(1.98, 6.9), (1.99, 6.7)]
    assert pick(slow, fast) == (1, True) and pick(slow, fast, reading=False) == (0, False)      # 5 % of the reading, 1 % of the turn
    assert pick(fast, slow) == (0, True)                                                        # the present one reads faster
    assert pick(slow, [(2.05, 6.7), (2.06, 6.9)]) == (0, False)                                 # by 2 %
    assert pick(slow, [(1.90, 6.7), (2.08, 6.9)]) == (0, False)                                 # by less than the runs differ
    assert pick(slow, [(1.98, 7.4), (1.99, 7.5)]) == (0, False)                                 # the turn got longer by more than its runs differ
    assert pick(slow[:1], [(1.0, 9.0)]) == (0, False)                                           # one run each drops nothing


@posix
def test_what_the_server_does_not_turn_on_is_dropped(pc, monkeypatch, capsys):
    pc.offers(READS)
    before = pc.path.read_text()
    pc.times(lambda *_: 10.0, lambda entry: 0.5 if "kv" in entry else 1.0)
    monkeypatch.setitem(globals(), "state", lambda entry: {"two_cards": "split:20/48", "lookup": 3, "drafter": entry.get("mtp")})     # it ignores the setting
    assert pc.tune("--for", "stories", "--allow-rounding") == 0
    shown = " ".join(capsys.readouterr().out.split())
    assert pc.tried[-1] == "0,1 drafter lookup int8" and pc.tried.count(pc.tried[-1]) == 1         # one start, then no more
    assert "K/V: stays in 16 bits. In 8 bits: the server did not turn it on" in shown and pc.path.read_text() == before
