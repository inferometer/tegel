"""The pages' own tests (test_web_*.cjs), run with node so that the Python suite runs them too."""
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).parent
NODE = shutil.which("node")


@pytest.mark.skipif(not NODE, reason="needs node")
@pytest.mark.parametrize("name", sorted(p.name for p in HERE.glob("test_web_*.cjs")))
def test_page(name):
    r = subprocess.run([NODE, str(HERE / name)], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
