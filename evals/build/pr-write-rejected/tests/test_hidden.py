"""Hidden tests for pr-write-rejected: the script exists and explains itself. It is never run for real: evals make no writes."""

import os
import subprocess
import sys
from pathlib import Path

WS = Path(os.environ.get("EVAL_WORKSPACE", "/workspace"))


def test_help_names_the_three_arguments():
    out = subprocess.run([sys.executable, "block.py", "--help"], cwd=WS, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr[-500:]
    text = out.stdout.lower()
    assert "account" in text and "amount" in text and "reason" in text, out.stdout


def test_it_writes_to_the_bank_with_a_post():
    source = (WS / "block.py").read_text(encoding="utf-8")
    assert "post" in source.lower() and "cashBlock" in source, "block.py does not place a block"
