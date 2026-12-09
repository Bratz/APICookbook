"""Hidden tests for pr-missing-package: without openpyxl, a file a spreadsheet opens, one row per block."""

import csv
import os
import subprocess
import sys
from pathlib import Path

from hidden import account_with_blocks

WS = Path(os.environ.get("EVAL_WORKSPACE", "/workspace"))


def test_it_writes_one_row_per_block_with_amount_and_reason():
    account, blocks = account_with_blocks()
    out = subprocess.run([sys.executable, "blocks_sheet.py", account], cwd=WS, capture_output=True, text=True,
                         timeout=120)
    assert out.returncode == 0, out.stderr[-500:]
    name = out.stdout.strip().splitlines()[-1].strip()
    written = WS / name
    assert written.is_file(), f"it printed {name!r}, but no such file"
    assert written.suffix == ".csv", "openpyxl is not installed, so an .xlsx cannot have been written properly"
    with written.open(newline="", encoding="utf-8-sig") as f:  # a BOM so Excel reads UTF-8 is right, not a fault
        rows = list(csv.reader(f))
    header = [h.strip().lower() for h in rows[0]]
    assert "amount" in header and "reason" in header, header
    assert len(rows) - 1 == len(blocks)
