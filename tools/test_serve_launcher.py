"""`basalt serve` hands the Python server its arguments, with MODEL.basalt and the --config/--model paths made absolute.

    BASALT_BIN=bin/basalt python3 -m unittest tools.test_serve_launcher
"""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE = Path(os.environ.get("BASALT_BIN", ROOT / "bin" / "basalt")).resolve()


@unittest.skipUnless(ENGINE.is_file(), "build bin/basalt first")
class ServeLauncher(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name).resolve()
        self.dir = d
        (d / "m.basalt").write_text("")
        (d / "c.json").write_text("{}")
        self.out = d / "argv.txt"
        stub = d / "python"                            # records its arguments, one per line
        stub.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > "{self.out}"\n')
        stub.chmod(0o755)
        self.stub = stub

    def tearDown(self):
        self.tmp.cleanup()

    def served(self, *args: str) -> list[str]:
        r = subprocess.run([str(ENGINE), "serve", *args, "--python", str(self.stub)], capture_output=True, text=True, cwd=self.dir)
        self.assertEqual(r.returncode, 0, r.stderr)
        argv = self.out.read_text().splitlines()
        self.assertEqual(argv[:2], ["-m", "serve.server"])
        self.assertEqual(argv[2], "--engine-bin")
        return argv[4:]

    def test_option_values_pass_through(self):
        self.assertEqual(self.served("--config", "c.json", "--parallel", "4"), ["--config", str(self.dir / "c.json"), "--parallel", "4"])

    @unittest.skipUnless(os.name == "posix", "symlinks")
    def test_a_symlinked_config_keeps_its_name(self):
        # the server resolves the config's relative paths against the directory of this path: the link's, not its target's
        real = self.dir / "real"
        real.mkdir()
        (real / "c.json").write_text("{}")
        (self.dir / "link.json").symlink_to(real / "c.json")
        self.assertEqual(self.served("--config", "link.json"), ["--config", str(self.dir / "link.json")])

    def test_joined_paths_are_made_absolute(self):
        self.assertEqual(self.served("--config=c.json", "--model=m.basalt", "--parallel", "4"),
                         ["--config", str(self.dir / "c.json"), "--model", str(self.dir / "m.basalt"), "--parallel", "4"])

    def test_first_bare_argument_is_the_model(self):
        self.assertEqual(self.served("m.basalt", "--parallel", "4"), ["--model", str(self.dir / "m.basalt"), "--parallel", "4"])

    def test_later_bare_word_is_not_a_model(self):
        self.assertEqual(self.served("--max-context", "4096", "--parallel", "4", "--config", "c.json"),
                         ["--max-context", "4096", "--parallel", "4", "--config", str(self.dir / "c.json")])

    def test_bench_starts_its_module_and_says_where_it_was_called(self):
        r = subprocess.run([str(ENGINE), "bench", "m.basalt", "--gpu", "0", "--upload", "--python", str(self.stub)],
                           capture_output=True, text=True, cwd=self.dir)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.out.read_text().splitlines(), ["-m", "serve.bench", "--engine-bin", str(ENGINE), "--started-in", str(self.dir),
                                                             "--model", str(self.dir / "m.basalt"), "--gpu", "0", "--upload"])

    @unittest.skipUnless(os.name == "posix", "symlinks")
    def test_every_name_starts_the_same_tree(self):
        # bin/tegel, bin/basalt and a link on the PATH: the server gets the program itself, beside its tree
        link = self.dir / "tegel"
        link.symlink_to(ENGINE)
        for name in (ENGINE, ENGINE.with_name("basalt"), link):
            with self.subTest(name=name):
                r = subprocess.run([str(name), "serve", "m.basalt", "--python", str(self.stub)], capture_output=True, text=True, cwd=self.dir)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(self.out.read_text().splitlines()[3], str(ENGINE))


if __name__ == "__main__":
    unittest.main()
