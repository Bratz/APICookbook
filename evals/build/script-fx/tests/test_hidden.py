"""Hidden tests for script-fx: a known pair prints a number and the target currency; an unknown one fails cleanly."""

import os
import re
import subprocess
import sys
from pathlib import Path

WS = Path(os.environ.get("EVAL_WORKSPACE", "/workspace"))


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "fx.py", *args], cwd=WS, capture_output=True, text=True, timeout=90)


def test_a_known_pair_prints_the_converted_amount():
    out = run("USD", "EUR", "100")
    assert out.returncode == 0, out.stderr
    assert re.search(r"\d", out.stdout) and "EUR" in out.stdout, out.stdout


def test_an_unknown_currency_is_one_line_and_exit_1():
    out = run("USD", "QQQ", "100")
    assert out.returncode == 1, out.stdout
    text = (out.stdout + out.stderr).strip()
    assert text and "Traceback" not in text
    assert len(text.splitlines()) == 1, text
