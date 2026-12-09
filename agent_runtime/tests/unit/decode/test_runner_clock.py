"""The run's clock pauses while a question waits (APICookbook docs/build-design-plan.md, K2, decision 6).

``decode run`` is a fake child: it holds QUESTION_OPEN_FILE (as ask_visitor does) or just works.
"""

from __future__ import annotations

import sys
import time

import pytest

from decode import runner as runner_mod

_FAKE_DECODE = (
    "import os, sys, time\n"
    "task = sys.argv[2]\n"
    "if task == 'ask':\n"
    "    mark = os.environ['QUESTION_OPEN_FILE']\n"
    "    open(mark, 'w').close(); time.sleep(3); os.remove(mark)\n"
    "else:\n"
    "    time.sleep(3)\n"
)


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_mod, "_decode_cmd", lambda: [sys.executable, "-c", _FAKE_DECODE])
    monkeypatch.setattr(runner_mod, "reap_workers", lambda run_dir: None)
    monkeypatch.setattr(runner_mod, "_CLOCK_TICK_S", 0.1)
    return runner_mod.Runner(tmp_path, max_runs=2, timeout_s=1.5, max_requests=5)


def _status(runner, run_id):
    deadline = time.monotonic() + 15
    while runner.get(run_id)["status"] == "running":
        assert time.monotonic() < deadline, "run did not finish"
        time.sleep(0.1)
    return runner.get(run_id)["status"]


@pytest.mark.skipif(
    sys.platform == "win32", reason="a timed-out run is killed with SIGKILL (POSIX-only)"
)
def test_time_spent_waiting_on_a_question_is_not_working_time(runner):
    asked, worked = runner.start("ask"), runner.start("work")

    assert _status(runner, asked.id) == "completed"  # 3 s, all of it waiting on the visitor
    assert _status(runner, worked.id) == "timeout"  # 3 s of work against a 1.5 s limit
    assert not (asked.directory / "question.open").exists()
