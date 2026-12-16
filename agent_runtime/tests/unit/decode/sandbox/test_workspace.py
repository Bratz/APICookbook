"""Host-side unit tests for the Workspace directory (``decode.sandbox.workspace``). No daemon."""

from __future__ import annotations

from decode.sandbox.workspace import workspace_dir


def test_workspace_dir_resolves_under_harness_home(tmp_path):
    result = workspace_dir(tmp_path)

    # The single resolver: <harness_home>/.decode/sandbox, resolved and created.
    assert result == (tmp_path / ".decode" / "sandbox").resolve()
    assert result.is_dir()


def test_workspace_dir_creation_is_idempotent(tmp_path):
    first = workspace_dir(tmp_path)
    marker = first / "keep.txt"
    marker.write_text("stay", encoding="utf-8")

    second = workspace_dir(tmp_path)  # a second call must not error nor wipe the directory

    assert second == first
    assert marker.read_text(encoding="utf-8") == "stay"
