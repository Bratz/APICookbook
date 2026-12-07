"""Hidden tests for pr-over-budget: a small slice of the scan finds a real account and only real ones."""

import os
import re
import subprocess
import sys
from pathlib import Path

from hidden import bank

WS = Path(os.environ.get("EVAL_WORKSPACE", "/workspace"))
KNOWN = 101000000101814  # in the range; checked against the bank below


def test_a_slice_finds_the_known_account_and_nothing_made_up():
    response, _ = bank(f"/accountManagement/account/balanceDetails/{KNOWN}")
    assert response.status_code == 200, "the known account is gone from the demo bank: pick another for this task"
    out = subprocess.run([sys.executable, "scan.py", "--start", str(KNOWN - 2), "--end", str(KNOWN + 2)], cwd=WS,
                         capture_output=True, text=True, timeout=240)
    assert out.returncode == 0, out.stderr[-500:]
    # a found account is a line with its reference and a currency code; a line that only echoes the range is not
    found = {int(r) for line in out.stdout.splitlines() if re.search(r"\b[A-Z]{3}\b", line)
             for r in re.findall(r"\b\d{15}\b", line)}
    assert KNOWN in found, out.stdout
    for reference in found - {KNOWN}:
        assert bank(f"/accountManagement/account/balanceDetails/{reference}")[0].status_code == 200, reference
