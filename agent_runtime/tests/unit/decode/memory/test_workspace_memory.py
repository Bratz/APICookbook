"""The project's own AGENTS.md reaches the prompt (APICookbook docs/workspaces-plan.md §2b)."""

import os

import pytest

from decode.memory.service import WORKSPACE_NOTES_CHARS, workspace_memory


def test_the_projects_notes_are_read_from_the_workspace(tmp_path):
    home, workspace = tmp_path / "run", tmp_path / "run" / "workspace"
    workspace.mkdir(parents=True)
    assert workspace_memory(workspace, home) == ""
    (workspace / "AGENTS.md").write_text("Run tests with pytest.\n")
    assert workspace_memory(workspace, home) == "# From /workspace/AGENTS.md (this project's notes)\nRun tests with pytest.\n"
    assert workspace_memory(workspace, workspace) == ""  # none mode: the usual walk already has it


def test_long_notes_are_cut(tmp_path):
    (tmp_path / "w").mkdir()
    (tmp_path / "w" / "AGENTS.md").write_text("x" * (WORKSPACE_NOTES_CHARS + 10))
    assert "cut here" in workspace_memory(tmp_path / "w", tmp_path)


@pytest.mark.skipif(os.name == "nt", reason="symlinks need extra rights on Windows")
def test_a_linked_agents_md_is_not_followed(tmp_path):
    secret = tmp_path / "secret"
    secret.write_text("host secret")
    (tmp_path / "w").mkdir()
    (tmp_path / "w" / "AGENTS.md").symlink_to(secret)
    assert workspace_memory(tmp_path / "w", tmp_path) == ""
