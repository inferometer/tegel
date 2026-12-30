"""Chats on disk in the guided setup: the drives, what is written, and the offer in the terminal and over the page's way in."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from serve import setup_cli, setup_disk as disk, setup_models as table
from serve.setup import SetupError
from serve.tests.test_setup import R3070, arrive, by_id, hub, pc, posix, report  # noqa: F401 - fixtures


@pytest.fixture
def offered(pc, tmp_path, monkeypatch):  # noqa: F811
    """The setup at its settings, for a model that is offered chats on disk, on a PC with two drives; the second one is nearly full."""
    monkeypatch.setitem(table.load()[0], "disk", {"state-mib": 63})
    folders = [tmp_path / "a", tmp_path / "b"]
    monkeypatch.setattr(disk, "folders", lambda models_dir: folders)
    kinds = {"a": (disk.HARD, 60 << 30), "b": (disk.NVME, 9 << 30), "c": (disk.SATA, 500 << 30)}

    def drive(folder):
        kind, free = kinds[folder.name]
        return {"folder": str(folder), "kind": kind, "free": free, "total": 1 << 40, "writable": True, "own": folder.name != "c"}
    monkeypatch.setattr(disk, "drive", drive)
    pc.check()
    pc.wait()
    pc.begin("qwen4/UD-IQ4_XS")
    arrive(pc, "settings")
    return pc


def test_the_drive_of_a_folder(tmp_path):
    text = "/dev/sda2 / ext4 rw 0 0\nproc /proc proc rw 0 0\n/dev/loop3 /snap/x squashfs ro 0 0\n/dev/nvme0n1p1 /mnt/my\\040disk xfs rw 0 0\n"
    assert disk.mounts(text) == [("/mnt/my disk", "/dev/nvme0n1p1", "xfs"), ("/", "/dev/sda2", "ext4")]
    here = disk.drive(tmp_path / "not" / "yet")
    assert here["free"] > 0 and here["writable"] and here["kind"] in (disk.NVME, disk.SATA, disk.HARD, disk.USB, disk.OTHER)


@posix
@pytest.mark.parametrize("below, rotating, kind", [("pci/nvme/nvme0/nvme0n1", 0, disk.NVME), ("pci/ata5/host4/block/sda", 0, disk.SATA),
                                                   ("pci/ata5/host4/block/sda", 1, disk.HARD), ("pci/usb2/host4/block/sdb", 1, disk.USB),
                                                   ("virtual/block/zram0", 0, disk.OTHER)])
def test_the_kind_of_a_drive(tmp_path, monkeypatch, below, rotating, kind):
    monkeypatch.setattr(disk, "wsl", lambda: False)
    drive = tmp_path / "devices" / below
    (drive / "queue").mkdir(parents=True)
    (drive / "queue/rotational").write_text(f"{rotating}\n")
    (drive / "p1").mkdir()
    (drive / "p1/partition").write_text("1\n")
    joined = tmp_path / "devices/virtual/block/dm-0/slaves"                 # an encrypted drive over the partition
    joined.mkdir(parents=True)
    (joined / "p1").symlink_to(drive / "p1")
    (tmp_path / "dev/block").mkdir(parents=True)
    number = os.stat("/dev/null").st_rdev
    link = tmp_path / "dev/block" / f"{os.major(number)}:{os.minor(number)}"
    for target in (drive / "p1", joined.parent):
        link.unlink(missing_ok=True)
        link.symlink_to(target)
        assert disk.kind("/dev/null", tmp_path) == kind
        with monkeypatch.context() as m:                                    # under WSL2 every drive says that it rotates
            m.setattr(disk, "wsl", lambda: True)
            assert disk.kind("/dev/null", tmp_path) == (disk.SATA if kind == disk.HARD else kind)     # by its bus, as a drive that does not
    assert disk.kind("/dev/not-there", tmp_path) == disk.OTHER


def test_what_the_chats_write():
    model = by_id("qwen4/UD-IQ4_XS")
    full, less = (disk.writes(model, {**report(R3070), "kv": {"qwen4exp": kv}}) for kv in ("fp16", "int8"))
    assert full["heavy"] == pytest.approx(225e9, rel=.02) and less["heavy"] == pytest.approx(116e9, rel=.02)
    assert full["chat"] == pytest.approx(100_000 * 20 * 1024 + 3 * 63 * 2**20)
    assert disk.writes({k: v for k, v in model.items() if k != "disk"}, report(R3070)) is None
    assert disk.sizes(100 << 30) == [16, 32, 64] and disk.sizes(20 << 30) == []


def test_a_model_without_the_entry_is_not_offered_it(pc):  # noqa: F811
    pc.check()
    pc.wait()
    pc.begin("qwen4/UD-IQ4_XS")
    arrive(pc, "settings")
    assert pc.view()["chats"] is None
    with pytest.raises(SetupError, match="no such drive"):
        pc.save("recommended", chats={"drive": "0", "gib": "16"})


@posix
def test_only_an_offered_drive_and_size_is_taken(offered, tmp_path):
    chats = offered.view()["chats"]
    assert [(d["id"], d["title"], [s["id"] for s in d["sizes"]]) for d in chats["drives"]] == [("0", "Hard disk, 64 GB free", ["16", "32"])]
    assert "less than about 8,000 tokens: those are not saved" in chats["text"][0]
    assert "not encrypted" in chats["text"][3] and "one user's log" in chats["text"][1]
    for wrong in ({}, {"drive": "0"}, {"drive": "0", "gib": "64"}, {"drive": "1", "gib": "16"}, {"drive": "/etc", "gib": "16"}):
        with pytest.raises(SetupError, match="no such drive"):
            offered.save("recommended", chats=wrong)
    offered.save("recommended", chats={"drive": "0", "gib": "32"})
    entry = json.loads((tmp_path / "basalt_config.json").read_text())["models"][0]
    assert entry["conversation-cache-disk-mib"] == 32768 and Path(entry["conversation-cache-dir"]) == tmp_path / "a"


@posix
def test_the_terminal_asks_for_the_drive(offered, tmp_path, monkeypatch, capsys):
    answers = iter(["y", "2", str(tmp_path / "b"), "2", str(tmp_path / "c"), "2", "4", "y"])
    monkeypatch.setattr(setup_cli, "ask", lambda q: next(answers))
    assert setup_cli.choose_chats(offered, offered.view()["chats"]) == {"drive": "2", "gib": "128"}
    assert "too little room" in " ".join(capsys.readouterr().out.split()) and next(answers, None) is None
    for said in ([""], ["y", "1", "1", ""]):                                # Enter alone never turns it on
        answers = iter(said)
        assert setup_cli.choose_chats(offered, offered.view()["chats"]) is None


@pytest.mark.parametrize("system, folder, files, own", [("posix", "/home/a/.cache/tegel-chats", "ext4", True), ("posix", "/mnt/usb/tegel-chats", "exfat", False)])
def test_who_can_read_the_files_there(monkeypatch, system, folder, files, own):
    monkeypatch.setattr(disk, "_existing", lambda f: Path(f))
    monkeypatch.setattr(disk, "_mounted", lambda: [("/", "/dev/x", files)])
    monkeypatch.setattr(disk.shutil, "disk_usage", lambda _p: SimpleNamespace(free=1, total=2))
    if os.name == system:
        assert disk.drive(Path(folder))["own"] == own


def test_on_windows_only_the_users_folder_is_their_own(monkeypatch, tmp_path):
    monkeypatch.setattr(disk.Path, "home", lambda: tmp_path / "me")
    (tmp_path / "me").mkdir()
    folders = [tmp_path / "me/.cache/tegel-chats", tmp_path / "tegel-chats"]
    monkeypatch.setattr(disk, "windows", lambda: True)
    assert [disk.drive(f)["own"] for f in folders] == [True, False]


def test_the_promise_of_privacy_stands_only_where_it_holds(offered, tmp_path):
    one = offered.view()["chats"]
    assert "Only your account can read them" in one["text"][3] and "Other accounts" not in one["drives"][0]["text"]
    offered.add_folder(str(tmp_path / "c"))
    two = offered.view()["chats"]
    assert "Only your account" not in two["text"][3] and ["Other accounts" in d["text"] for d in two["drives"]] == [False, True]
