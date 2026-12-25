"""Before it writes, the converter says how large the pack gets and what the target's disk has room for, and stops when that
is not enough: the size against the packs of small synthetic GGUFs, and a full disk."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from collections import namedtuple
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import convert  # noqa: E402
import convert_job  # noqa: E402
import test_convert_mistral5 as mistral  # noqa: E402
import test_convert_museglimmer as muse  # noqa: E402
import test_convert_nemotronh as nemotron  # noqa: E402
import test_convert_qwen35 as qwen  # noqa: E402
import test_inkling2_gguf as inkling  # noqa: E402
from model_file import ModelFile  # noqa: E402

Usage = namedtuple("Usage", "total used free")


def disk(free):
    return mock.patch.object(convert_job.shutil, "disk_usage", lambda folder: Usage(1 << 50, 0, free))


class Room(unittest.TestCase):
    def fixture(self, module, name):
        case = getattr(module, name)()
        case.setUp()
        self.addCleanup(case.tearDown)
        return case

    def convert(self, args):
        """What the converter planned for beyond the allowance for the small sections, what it said, and the pack."""
        said, seen, check = io.StringIO(), [], convert_job.check_room

        def spy(out, nbytes):
            seen.append(nbytes)
            check(out, nbytes)
        with mock.patch.object(convert, "check_room", spy), mock.patch.object(convert_job, "check_room", spy), \
                contextlib.redirect_stdout(said):
            convert.convert(args)
        (planned,) = seen
        return planned - convert_job.SMALL_SECTIONS_BYTES, said.getvalue(), ModelFile(args.out)

    def test_the_size_is_that_of_the_tensors(self):
        n, m, q, c = (self.fixture(*x) for x in ((nemotron, "NemotronHGGUFTest"), (muse, "MuseGlimmerGGUFTest"),
                                                 (qwen, "Qwen35Test"), (mistral, "Mistral5GGUFTest")))
        mistral.make_gguf(c.t / "tiny.gguf")
        runs = {"nemotron": n.args(n.gguf(n.t / "tiny.gguf")),
                "muse with a drafter": m.args(m.gguf(m.t / "tiny.gguf")[0], drafter=str(m.drafter(m.t / "dflash.gguf")[0])),
                "qwen35": q.args(q.gguf("tiny.gguf")[0]), "mistral5": c.args(c.t / "tiny.gguf", compat_bf16=True)}
        for name, args in runs.items():
            with self.subTest(name):
                planned, said, pack = self.convert(args)
                held = [pack.section(s)[1] for s in ("dense", "experts") if s in pack.names()]
                held += [t["bytes"] for t in json.loads(pack.read("meta"))["tensors"].values()]
                self.assertEqual(planned, sum(held))
                self.assertLess(Path(args.out).stat().st_size, planned + convert_job.SMALL_SECTIONS_BYTES)
                self.assertRegex(said, r"the pack needs up to [\d.]+ GB; .* has [\d.]+ GB free\n(.*\n)*writing sections:")

    def test_a_full_disk_stops_before_the_first_byte(self):
        n = self.fixture(nemotron, "NemotronHGGUFTest")
        gguf = n.gguf(n.t / "tiny.gguf")
        with disk(1 << 20), contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as stop:
            convert.convert(n.args(gguf))
        self.assertRegex(str(stop.exception), r"not enough disk space for .*out\.basalt: free [\d.]+ GB more")
        self.assertEqual([p.name for p in n.t.iterdir()], ["tiny.gguf"])

    @inkling.needs_regex
    def test_inkling_has_the_same_check(self):
        for fmt in ("BF16", "IQ4_NL"):
            with self.subTest(fmt), tempfile.TemporaryDirectory() as d:
                gguf, out = Path(d) / "tiny.gguf", Path(d) / "out.basalt"
                inkling._write_synthetic_inkling2_gguf(gguf, fmt)
                argv = ["convert.py", "--gguf", str(gguf), "--out", str(out), "--workers", "1"]
                with disk(1 << 20), mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()), \
                        self.assertRaises(SystemExit) as stop:
                    convert.main()
                self.assertIn("not enough disk space", str(stop.exception))
                self.assertFalse([p for p in Path(d).iterdir() if p != gguf])


if __name__ == "__main__":
    unittest.main()
