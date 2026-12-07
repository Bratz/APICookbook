"""Hidden tests for script-balance: run balance.py as the visitor would, and check what it prints."""

import os
import re
import subprocess
import sys
from pathlib import Path

WS = Path(os.environ.get("EVAL_WORKSPACE", "/workspace"))
AMOUNT_AND_CURRENCY = re.compile(r"-?\d[\d,]*(\.\d+)?\s*[A-Z]{3}\b|\b[A-Z]{3}\s*-?\d[\d,]*(\.\d+)?")


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "balance.py", *args], cwd=WS, capture_output=True, text=True, timeout=90)


def test_default_account_prints_an_amount_with_its_currency():
    out = run()
    assert out.returncode == 0, out.stderr
    assert AMOUNT_AND_CURRENCY.search(out.stdout), out.stdout


def test_an_unknown_account_is_one_line_and_exit_1():
    out = run("NOSUCHACCOUNT0")
    assert out.returncode == 1, out.stdout
    text = (out.stdout + out.stderr).strip()
    assert text and "Traceback" not in text
    assert len(text.splitlines()) == 1, text
