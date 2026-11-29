"""Unit tests for the gated ``bash`` tool (``decode.tools.bash``) — ADR-0002 §3,7,10.

Covers gating, stdout/stderr/exit-code capture, cwd, timeout (kill + partial output + child
reaping + the clamped ceiling), truncation with temp-file spill and ``ExecResult.note`` rendering.
``bash`` is not in the SQL fork's registry (ADR-0025), so no test runs it through an agent.
All commands are real-but-tiny so the suite stays hermetic and fast — no network.
"""

import asyncio
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest
from pydantic import SecretStr
from pydantic_ai import ApprovalRequired, ModelRetry, RunContext

from decode.agent.deps import AgentDeps
from decode.agent.factory import build_agent
from decode.entities.permissions import PermissionDecision, PermissionRequest
from decode.permissions.gate import PermissionGate
from decode.tools import bash as bash_module
from decode.tools.askuser import deny_user_question_resolver
from decode.tools.exec import ExecResult


async def _deny_resolver(request: PermissionRequest) -> PermissionDecision:
    return PermissionDecision.deny()


def _ctx(
    cwd: Path,
    *,
    approved: bool = True,
    resolve: Callable[[PermissionRequest], Awaitable[PermissionDecision]] = _deny_resolver,
) -> RunContext[AgentDeps]:
    deps = AgentDeps(
        cwd=cwd,
        emit=lambda _e: None,
        gate=PermissionGate(),
        resolve_permission=resolve,
        resolve_user_question=deny_user_question_resolver,
    )
    return RunContext(deps=deps, model=None, usage=None, tool_call_approved=approved)  # type: ignore[arg-type]


# gating


async def test_bash_requires_approval_when_not_approved(tmp_path: Path):
    sentinel = tmp_path / "ran.txt"

    with pytest.raises(ApprovalRequired):
        await bash_module.bash(_ctx(tmp_path, approved=False), command=f"touch {sentinel.name}")
    # Gated BEFORE execution: a denied/unapproved call never runs the command.
    assert not sentinel.exists()


# output capture


async def test_bash_reports_stdout_and_exit_code(tmp_path: Path):
    out = await bash_module.bash(_ctx(tmp_path), command="echo hello")

    assert "hello" in out
    assert "Exit code: 0" in out


async def test_bash_reports_stderr(tmp_path: Path):
    out = await bash_module.bash(_ctx(tmp_path), command="printf boom 1>&2")

    assert "stderr:" in out
    assert "boom" in out


async def test_bash_reports_non_zero_exit_code(tmp_path: Path):
    out = await bash_module.bash(_ctx(tmp_path), command="false")

    # The non-zero status is surfaced to the model (not swallowed).
    assert "Exit code: 0" not in out
    assert "Exit code:" in out


async def test_bash_runs_in_ctx_cwd_not_process_cwd(tmp_path: Path):
    sub = tmp_path / "project"
    sub.mkdir()
    (sub / "marker.txt").write_text("", encoding="utf-8")

    out = await bash_module.bash(_ctx(sub), command="ls")

    assert "marker.txt" in out


async def test_bash_empty_command_returns_model_retry(tmp_path: Path):
    with pytest.raises(ModelRetry):
        await bash_module.bash(_ctx(tmp_path), command="   ")


# timeout


async def test_bash_times_out_and_tells_the_model(tmp_path: Path):
    out = await bash_module.bash(
        _ctx(tmp_path),
        command=f"{sys.executable} -c 'import time; time.sleep(30)'",
        timeout=0.2,
    )

    assert "timed out" in out.lower()


async def test_bash_timeout_returns_partial_output_to_the_model(tmp_path: Path):
    """The "Partial output below." header must not lie: a flushed-then-hung command's output
    that was captured before the deadline has to reach the model.

    The child writes a sentinel line, flushes, then sleeps past the 0.4s timeout. The reply
    must both flag the timeout AND carry the sentinel under a stdout section — otherwise the
    header promises partial output the model never sees.
    """
    command = (
        f"{sys.executable} -c "
        "'import sys, time; "
        'sys.stdout.write("EARLY-OUT\\n"); sys.stdout.flush(); '
        "time.sleep(30)'"
    )

    out = await bash_module.bash(_ctx(tmp_path), command=command, timeout=0.4)

    assert "timed out" in out.lower()
    assert "stdout:" in out
    assert "EARLY-OUT" in out


async def test_bash_timeout_kills_a_spawned_child(tmp_path: Path):
    """A timed-out command's backgrounded child must not keep running after the kill.

    Same guarantee as the executor test, but exercised through the ``bash`` tool: the child
    appends to a sentinel every 50ms; after the 0.2s timeout the group is killed, so the
    sentinel must stop growing.
    """
    sentinel = tmp_path / "child-alive.log"
    child_script = tmp_path / "child.py"
    child_script.write_text(
        "import time\n"
        f"f = open({str(sentinel)!r}, 'a')\n"
        "while True:\n"
        "    f.write('tick\\n'); f.flush()\n"
        "    time.sleep(0.05)\n",
        encoding="utf-8",
    )
    command = f"{sys.executable} {child_script} & wait"

    out = await bash_module.bash(_ctx(tmp_path), command=command, timeout=0.2)
    assert "timed out" in out.lower()

    size_at_kill = sentinel.stat().st_size if sentinel.exists() else 0
    await asyncio.sleep(0.5)
    size_after = sentinel.stat().st_size if sentinel.exists() else 0

    assert size_after == size_at_kill, "the spawned child outlived the timed-out bash call"


async def test_bash_clamps_a_too_large_timeout_to_the_configured_max(tmp_path: Path, mocker):
    # The model cannot extend its own leash: a requested timeout above the configured ceiling
    # is clamped down to settings.bash_timeout_s.
    mocker.patch("decode.tools.bash.settings.bash_timeout_s", 0.2, create=False)
    run = mocker.patch(
        "decode.tools.bash._EXECUTOR.run",
        autospec=True,
        return_value=bash_module.ExecResult(stdout="", stderr="", exit_code=0, timed_out=False),
    )

    await bash_module.bash(_ctx(tmp_path), command="echo hi", timeout=9999.0)

    # The executor was asked to run with the clamped ceiling, not the model's 9999s.
    assert run.call_args.kwargs["timeout_s"] == 0.2


async def test_bash_defaults_timeout_to_settings(tmp_path: Path, mocker):
    mocker.patch("decode.tools.bash.settings.bash_timeout_s", 7.5, create=False)
    run = mocker.patch(
        "decode.tools.bash._EXECUTOR.run",
        autospec=True,
        return_value=bash_module.ExecResult(stdout="", stderr="", exit_code=0, timed_out=False),
    )

    await bash_module.bash(_ctx(tmp_path), command="echo hi")

    assert run.call_args.kwargs["timeout_s"] == 7.5


async def test_bash_rejects_non_positive_timeout(tmp_path: Path):
    with pytest.raises(ModelRetry):
        await bash_module.bash(_ctx(tmp_path), command="echo hi", timeout=0)


# truncation + temp-file overflow


async def test_bash_truncates_long_output_and_spills_to_a_temp_file(tmp_path: Path, mocker):
    # Force a tiny line cap so a small command overflows; assert the spill path is mentioned
    # AND the full content lands in the spilled file.
    mocker.patch("decode.tools.bash.settings.max_output_lines", 5, create=False)
    mocker.patch("decode.tools.bash.settings.max_output_bytes", 50_000, create=False)

    out = await bash_module.bash(
        _ctx(tmp_path),
        command=f"{sys.executable} -c 'for i in range(2500): print(i)'",
    )

    assert "truncated" in out.lower()
    # The spill notice names a temp-file path; that file holds the full output (line 2499).
    notice = out.splitlines()[-1]
    assert "full content at" in notice
    spill = Path(notice.split("full content at", 1)[1].strip().rstrip("]"))
    assert spill.exists()
    full = spill.read_text(encoding="utf-8")
    assert "2499" in full  # the full stream is reachable, not just the truncated head


# ExecResult.note rendering


def test_render_is_byte_identical_when_note_is_empty():
    """An empty ``note`` (every ``none``-mode LocalExecutor result) renders exactly as before the field.

    Pins the byte-for-byte output so the sandbox ``note`` plumbing cannot regress the default path.
    """
    result = ExecResult(stdout="hi\n", stderr="", exit_code=0, timed_out=False)

    assert bash_module._render(result, timeout_s=120.0) == "Exit code: 0.\n\nstdout:\nhi"


def test_render_appends_a_non_empty_note_after_the_streams():
    """A non-empty ``note`` (a sandbox executor's out-of-band notice) is appended as the last section."""
    result = ExecResult(
        stdout="hi\n", stderr="", exit_code=0, timed_out=False, note="Note: the shell was reset."
    )

    rendered = bash_module._render(result, timeout_s=120.0)

    assert rendered == "Exit code: 0.\n\nstdout:\nhi\n\nNote: the shell was reset."


def test_render_includes_the_note_even_when_streams_are_empty():
    """A timed-out sandbox command with no captured output still carries its reset note to the model."""
    result = ExecResult(stdout="", stderr="", exit_code=-9, timed_out=True, note="Note: reset.")

    rendered = bash_module._render(result, timeout_s=1.0)

    assert "Note: reset." in rendered
    assert rendered.endswith("Note: reset.")


# through a real agent: forced bash call, approved


def _agent(mocker):
    """A real ``decode`` agent built with a dummy key (the model is overridden per test)."""
    mocker.patch(
        "decode.agent.factory.settings.gemini_api_key", SecretStr("test-key"), create=False
    )
    return build_agent()
