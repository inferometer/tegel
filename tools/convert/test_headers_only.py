"""convert.py --headers-only: GGUF files cut after their headers are planned as the whole ones are, and refused for the same reasons."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import make_tiny_qwen35_pack as M  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402


def run(gguf, out, *more):
    r = subprocess.run([sys.executable, str(HERE / "convert.py"), "--gguf", str(gguf), "--out", str(out), "--preserve-dense-quants",
                        "--compat-bf16", *more], capture_output=True, text=True)
    return r, next((json.loads(s[6:]) for s in r.stdout.splitlines() if s.startswith("plan: ")), None)


class HeadersOnly(unittest.TestCase):
    def test_a_header_gives_the_plan_of_the_whole_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            whole, cut, out = Path(tmp, "a", "m.gguf"), Path(tmp, "b", "m.gguf"), Path(tmp, "o.basalt")
            cut.parent.mkdir()
            M.build_gguf(whole)
            with open(cut, "wb") as f:
                f.write(whole.read_bytes()[:GGUFFile(whole).data_start])
                f.truncate(whole.stat().st_size)
            _, wanted = run(whole, out, "--dry-run")
            r, plan = run(cut, out, "--headers-only", "qwen4exp,qwen35")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(plan, wanted)
            self.assertEqual((plan["expert-types"], plan["memory"]["experts"]), ([], 0))
            self.assertGreater(plan["memory"]["card"], plan["memory"]["mlp"])
            self.assertGreater(min(plan["memory"]["mlp"], plan["memory"]["table"]), 0)
            r, plan = run(cut, out, "--headers-only", "qwen4exp")
            self.assertIn("architecture qwen35 do not run", r.stderr)
            self.assertTrue(r.returncode and plan is None and not out.exists())


if __name__ == "__main__":
    unittest.main()
