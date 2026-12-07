"""Hidden tests for script-schedule: the CSV parses, has the columns asked for, and its amounts are exact."""

import csv
import os
import re
import subprocess
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

WS = Path(os.environ.get("EVAL_WORKSPACE", "/workspace"))
# 0.30000000000000004, 12.299999999999999; not the bank's own exact 998.330000000000000000
FLOAT_NOISE = re.compile(r"\d\.\d*?(0{6,}[1-9]|9{6,}\d)")


def test_writes_a_csv_with_dates_and_exact_amounts(tmp_path):
    target = tmp_path / "out.csv"
    out = subprocess.run([sys.executable, "schedule.py", "--out", str(target)], cwd=WS, capture_output=True,
                         text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    rows = list(csv.reader(target.open(newline="", encoding="utf-8")))
    header, body = [h.lower() for h in rows[0]], rows[1:]
    assert any("date" in h for h in header), header
    amount_cols = [i for i, h in enumerate(header) if "amount" in h or "amt" in h]
    assert amount_cols, header
    assert body, "no instalments"
    for row in body:
        for i in amount_cols:
            if row[i].strip():
                try:
                    Decimal(row[i].replace(",", ""))
                except InvalidOperation:
                    raise AssertionError(f"not an amount: {row[i]!r}") from None
                assert not FLOAT_NOISE.search(row[i]), row[i]
    assert str(len(body)) in out.stdout, out.stdout
