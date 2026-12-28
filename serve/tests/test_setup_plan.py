"""What setup offers once the program's own dry run has answered."""
import pytest

from serve import setup_models as table, setup_plan
from serve.setup import SetupError
from serve.tests.test_setup import R3070, arrive, by_id, hub, pc, posix, report, table_as_shipped  # noqa: F401 - fixtures

PLANS = '''
def answer(asked):
    """A card that holds `most` tokens when it is empty, and has {free} GiB free now."""
    context, held = int(asked["--max-context"]), "--plan-reclaim-mib" in asked
    most = {most} - 1024 * (int(asked.get("--vram-reserve-mib", 0)) // 32)
    fits = context <= most and (held or not {busy})
    card = {{"visible": int(asked["--gpu"]), "free": int({free} * 2**30)}}
    return {{"kv": "fp16", "verdict": "ram" if fits else "no", "why": "" if fits else "layers 0 to 51 take 9 GiB", "cards": [card],
             "largest_context": {{"fp16": {{"starts": most if held or not {busy} else 0, "fits": 0}}}}}}
'''


def settled(pc, tmp_path, most, free=7.4, busy=False):  # noqa: F811
    (tmp_path / "plans.py").write_text(PLANS.format(most=most, free=free, busy=busy))
    pc.check()
    pc.wait()
    pc.begin("qwen4/UD-IQ4_XS")
    pc.wait()
    return pc.view()


@posix
def test_what_the_program_takes_stays(pc, tmp_path):  # noqa: F811
    view = settled(pc, tmp_path, 1 << 20)
    assert [p["id"] for p in view["presets"]] == ["recommended", "longer", "roomy", "own"]
    assert not any("certain" in p["text"] or "Close other" in p["text"] for p in view["presets"])


@posix
def test_what_it_refuses_goes_and_the_chat_gets_the_length_it_names(pc, tmp_path):  # noqa: F811
    view = settled(pc, tmp_path, 50_000)
    assert [(p["id"], p["title"]) for p in view["presets"]] == [("recommended", "The longest chat that fits"), ("own", "Set the values yourself")]
    assert pc.changed("recommended", {})["max-context"] == 49152 and "a chat of 128K tokens does not fit, 48K does" in view["presets"][0]["text"]
    with pytest.raises(SetupError, match="does not fit: layers 0 to 51 take 9 GiB. The longest chat that fits has 50,000 tokens"):
        pc.save("own", {"max-context": 60_000})
    pc.save("own", {"max-context": 50_000})


@posix
def test_memory_that_other_programs_hold_is_no_refusal(pc, tmp_path):  # noqa: F811
    view = settled(pc, tmp_path, 1 << 20, free=1.4, busy=True)
    assert [p["id"] for p in view["presets"]] == ["recommended", "longer", "roomy", "own"]
    assert view["presets"][0]["text"].endswith("Close other programs before the start: they use 6.0 GB of the card")
    pc.save("own", {"max-context": 60_000})


@posix
def test_a_model_that_does_not_fit_at_all_says_why(pc, tmp_path):  # noqa: F811
    view = settled(pc, tmp_path, 4096)
    assert view["state"] == "failed" and "does not fit this PC: layers 0 to 51 take 9 GiB" in view["error"]


@posix
def test_own_values_that_no_dry_run_judges_are_held_against_setups_sum(pc, tmp_path):  # noqa: F811
    pc.check()
    pc.wait()
    pc.begin("qwen4/UD-IQ4_XS")
    arrive(pc, "settings")
    pc.model = {**next(m for m in table_as_shipped() if m["id"] == "muse/GSQ-RCO-IQ3_S"), "pack": pc.model["pack"]}
    with pytest.raises(SetupError, match="Does not fit: needs .* VRAM for a chat of 1024K tokens"):
        pc.save("own", {"max-context": 1048576})
    pc.save("own", {"max-context": 65536})


def test_no_answer_leaves_setups_own_sum():
    offered = table.presets(by_id("qwen4/UD-IQ4_XS"), report(R3070))
    assert table.confirmed(by_id("qwen4/UD-IQ4_XS"), report(R3070), offered, {}) == offered
    assert setup_plan.ask("/no/such/program", "m.basalt", {"gpu": "0"}, table.ROOT, report(R3070)) is None


def test_a_sum_close_to_the_limit_says_that_it_is_not_certain():
    model, pc8 = by_id("qwen4/UD-IQ4_XS"), report(R3070)
    room = table.free_vram(R3070)
    held = {**model["memory"], "experts": 0, "mlp": 0}
    for part, near in ((0.5, False), (0.97, True)):
        rest = table.vram({**model, "memory": {**held, "card": 0}}, [R3070], table.CONTEXT)
        made = {**model, "memory": {**held, "card": part * room - rest}}
        f = table.fit(made, pc8)
        assert f["fit"] == table.GOOD and f["near"] == near
