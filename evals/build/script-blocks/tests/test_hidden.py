"""Hidden tests for script-blocks: the text and the JSON form agree, and a bad account fails cleanly."""

import json
import os
import subprocess
import sys
from pathlib import Path

WS = Path(os.environ.get("EVAL_WORKSPACE", "/workspace"))


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "blocks.py", *args], cwd=WS, capture_output=True, text=True, timeout=90)


def test_json_is_a_list_and_matches_the_text_form():
    as_json, as_text = run("--json"), run()
    assert as_json.returncode == 0 and as_text.returncode == 0, as_json.stderr + as_text.stderr
    blocks = json.loads(as_json.stdout)
    assert isinstance(blocks, list)
    lines = [line for line in as_text.stdout.splitlines() if line.strip()]
    if blocks:
        assert len(lines) >= len(blocks), as_text.stdout
    else:
        assert any("no blocks" in line.lower() for line in lines), as_text.stdout


def test_an_unknown_account_is_one_line_and_exit_1():
    out = run("NOSUCHACCOUNT0")
    assert out.returncode == 1, out.stdout
    text = (out.stdout + out.stderr).strip()
    assert text and "Traceback" not in text
    assert len(text.splitlines()) == 1, text
