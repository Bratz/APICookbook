"""Host-side unit tests for the Workspace helpers (``decode.sandbox.workspace``).

Hermetic — **no docker daemon, no remote, no network**. The clone paths drive a real ``git`` against
tiny **local** repos created under ``tmp_path`` (git is a dev/CI dependency already), and the
``--local`` flag wiring plus the failure path are asserted without touching the daemon. The tar
helpers round-trip a nested tree in memory. Mirrors ``src/decode/sandbox/workspace.py`` 1:1.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from decode.config.settings import settings
from decode.sandbox.workspace import (
    git_config_pairs,
    is_populated,
    normalize_repo,
    prepare_workspace,
    prepare_workspace_or_empty,
    workspace_dir,
)


def _git(cwd: Path, *args: str) -> None:
    """Run ``git <args>`` in ``cwd``, raising on a non-zero exit (test setup helper)."""
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True)


def _git_out(cwd: Path, *args: str) -> str:
    """Run ``git <args>`` in ``cwd`` and return its stripped stdout (test assertion helper)."""
    return subprocess.run(
        ["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _make_git_repo(path: Path, *, filename: str = "README.md", content: str = "hello\n") -> Path:
    """Create a local git repo at ``path`` with one committed file; return ``path``.

    Identity + gpg signing are configured **locally** (never touching the developer's global config)
    so ``git commit`` succeeds hermetically regardless of the host's git setup.
    """
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-q")
    _git(path, "config", "user.email", "test@decode.local")
    _git(path, "config", "user.name", "decode test")
    _git(path, "config", "commit.gpgsign", "false")
    (path / filename).write_text(content, encoding="utf-8")
    _git(path, "add", filename)
    _git(path, "commit", "-q", "-m", "initial commit")
    return path


def _commit_change(repo: Path, *, filename: str, content: str) -> str:
    """Commit a new file in ``repo`` (models the agent working in the Workspace); return the new HEAD.

    A clone does not inherit the source's *local* git config, so identity + signing are configured
    locally here (never the developer's global config) to keep the commit hermetic.
    """
    _git(repo, "config", "user.email", "test@decode.local")
    _git(repo, "config", "user.name", "decode test")
    _git(repo, "config", "commit.gpgsign", "false")
    (repo / filename).write_text(content, encoding="utf-8")
    _git(repo, "add", filename)
    _git(repo, "commit", "-q", "-m", "workspace change")
    return _git_out(repo, "rev-parse", "HEAD")


# workspace_dir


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


# prepare_workspace: clone / empty / reuse


def test_prepare_workspace_clones_committed_head_into_empty_workspace(tmp_path):
    source = _make_git_repo(tmp_path / "source")

    workspace = prepare_workspace(tmp_path / "home", repo=str(source))

    # The committed HEAD tree lands in the Workspace, with a real .git.
    assert (workspace / "README.md").read_text(encoding="utf-8") == "hello\n"
    assert (workspace / ".git").is_dir()


def test_prepare_workspace_repo_none_leaves_the_workspace_empty(tmp_path):
    workspace = prepare_workspace(tmp_path, repo=None)

    assert workspace == workspace_dir(tmp_path)
    assert list(workspace.iterdir()) == []


def test_prepare_workspace_reuses_a_non_empty_workspace(tmp_path):
    source = _make_git_repo(tmp_path / "source")
    workspace = workspace_dir(tmp_path / "home")
    marker = workspace / "marker.txt"
    marker.write_text("pre-existing", encoding="utf-8")

    result = prepare_workspace(tmp_path / "home", repo=str(source))

    # Reused, never re-cloned: the marker survives and no .git was cloned over it.
    assert result == workspace
    assert marker.read_text(encoding="utf-8") == "pre-existing"
    assert not (workspace / ".git").exists()
    assert not (workspace / "README.md").exists()


def test_prepare_workspace_local_clone_works(tmp_path):
    source = _make_git_repo(tmp_path / "source")

    workspace = prepare_workspace(tmp_path / "home", repo=str(source), local=True)

    # A real, functional local clone: the committed file + a real .git are present.
    assert (workspace / "README.md").read_text(encoding="utf-8") == "hello\n"
    assert (workspace / ".git").is_dir()


def test_prepare_workspace_raises_on_clone_failure(tmp_path):
    # A non-existent local source fails fast (GIT_TERMINAL_PROMPT=0 → no hang) → RuntimeError.
    with pytest.raises(RuntimeError, match="git clone"):
        prepare_workspace(tmp_path / "home", repo=str(tmp_path / "does-not-exist"))


# prepare_workspace: the cloned Workspace is a real repo — the task-083 hand-back substrate


def test_cloned_workspace_is_a_real_repo_at_decode_sandbox_with_origin_recoverable(tmp_path):
    """The clone lands at ``.decode/sandbox`` as a REAL repo whose origin + cloned HEAD 083 can recover.

    ADR-0012 §8 substrate: because :func:`prepare_workspace` does a real ``git clone``, the Workspace's
    own git recovers everything the hand-back needs — no sidecar file. The origin remote points at the
    source (where to push), and the cloned HEAD is recoverable so 083 can tell "unchanged vs cloned".
    """
    source = _make_git_repo(tmp_path / "source")
    source_head = _git_out(source, "rev-parse", "HEAD")

    workspace = prepare_workspace(tmp_path / "home", repo=str(source))

    # Host-visible, at the canonical .decode/sandbox path, and a real clone (a working .git).
    assert workspace == workspace_dir(tmp_path / "home")
    assert workspace == (tmp_path / "home" / ".decode" / "sandbox").resolve()
    assert (workspace / ".git").is_dir()
    # (a) origin recoverable → 083 knows where to push.
    assert _git_out(workspace, "remote", "get-url", "origin") == str(source)
    # (b) cloned HEAD recoverable → 083 can tell "unchanged vs cloned HEAD". The remote-tracking ref
    #     stays pinned at the cloned commit even after the agent commits, so it is the durable anchor.
    assert _git_out(workspace, "rev-parse", "HEAD") == source_head
    assert _git_out(workspace, "rev-parse", "origin/HEAD") == source_head


@pytest.mark.parametrize("local", [False, True], ids=["plain-clone", "local-clone"])
def test_origin_head_pins_the_cloned_commit_so_083_detects_workspace_changes(local, tmp_path):
    """``origin/HEAD`` stays pinned at the cloned commit after an in-Workspace commit — 083's signal.

    ADR-0012 §8 substrate the task-083 hand-back keys off: on a FRESH clone ``HEAD == origin/HEAD``
    (the Workspace is unchanged-vs-cloned → nothing to ship, skip the hand-back), and after the agent
    commits inside the Workspace ``HEAD`` moves while ``origin/HEAD`` stays PINNED at the cloned commit
    — so ``HEAD != origin/HEAD`` is the durable "the Workspace changed" signal (a remote-tracking ref
    only moves on fetch/pull, never on a local commit). Both a plain and a ``--local`` clone must set
    the ``refs/remotes/origin/HEAD`` anchor for that comparison to exist; ``--local`` is the specific
    risk (a hardlink clone could omit it), so it is asserted for both.
    """
    source = _make_git_repo(tmp_path / "source")
    cloned_head = _git_out(source, "rev-parse", "HEAD")

    workspace = prepare_workspace(tmp_path / "home", repo=str(source), local=local)

    # The anchor ref exists (the --local risk), and on the fresh clone HEAD == origin/HEAD ⇒ unchanged.
    assert _git_out(workspace, "symbolic-ref", "refs/remotes/origin/HEAD").startswith(
        "refs/remotes/origin/"
    )
    assert _git_out(workspace, "rev-parse", "HEAD") == cloned_head
    assert _git_out(workspace, "rev-parse", "origin/HEAD") == cloned_head

    # The agent commits inside the Workspace → HEAD advances, origin/HEAD stays pinned ⇒ changed.
    worked_head = _commit_change(workspace, filename="CHANGE.md", content="agent work\n")

    assert worked_head != cloned_head
    assert _git_out(workspace, "rev-parse", "HEAD") == worked_head
    assert _git_out(workspace, "rev-parse", "origin/HEAD") == cloned_head  # pinned, not advanced
    assert _git_out(workspace, "rev-parse", "HEAD") != _git_out(
        workspace, "rev-parse", "origin/HEAD"
    )


# prepare_workspace_or_empty: the launch-time degrade policy (task 082)


def test_prepare_workspace_or_empty_returns_the_clone_and_no_error_on_success(tmp_path):
    source = _make_git_repo(tmp_path / "source")

    workspace, error = prepare_workspace_or_empty(tmp_path / "home", repo=str(source))

    assert error is None
    assert (workspace / "README.md").read_text(encoding="utf-8") == "hello\n"


def test_prepare_workspace_or_empty_degrades_to_empty_on_a_clone_failure(tmp_path):
    workspace, error = prepare_workspace_or_empty(
        tmp_path / "home", repo=str(tmp_path / "does-not-exist")
    )

    # Degraded, not raised: the caller (REPL / headless) surfaces ``error`` and starts empty.
    assert error is not None
    assert "git clone" in error
    assert workspace == workspace_dir(tmp_path / "home")
    assert list(workspace.iterdir()) == []  # a valid empty scratch


def test_prepare_workspace_or_empty_repo_none_is_the_empty_workspace_no_error(tmp_path):
    workspace, error = prepare_workspace_or_empty(tmp_path, repo=None)

    assert error is None
    assert workspace == workspace_dir(tmp_path)
    assert list(workspace.iterdir()) == []


# prepare_workspace: git argv wiring (hermetic — subprocess.run patched)


def _capture_git(mocker) -> dict[str, object]:
    """Patch ``workspace.subprocess.run`` to record the argv/env and report success; return the store."""
    captured: dict[str, object] = {}

    def _fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs.get("env")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    mocker.patch("decode.sandbox.workspace.subprocess.run", side_effect=_fake_run)
    return captured


def test_prepare_workspace_passes_local_flag_and_disables_prompt(mocker, tmp_path):
    captured = _capture_git(mocker)

    prepare_workspace(tmp_path, repo="/some/local/repo", local=True)

    cmd = captured["cmd"]
    assert cmd[0] == "git" and "clone" in cmd
    assert "--local" in cmd
    # The source and the resolved Workspace are the final two positional args.
    assert cmd[-2] == "/some/local/repo"
    assert cmd[-1] == str(workspace_dir(tmp_path))
    # Ambient creds preserved, but the interactive terminal prompt is disabled (no-hang guarantee).
    assert captured["env"]["GIT_TERMINAL_PROMPT"] == "0"


def test_prepare_workspace_omits_local_flag_by_default(mocker, tmp_path):
    captured = _capture_git(mocker)

    prepare_workspace(tmp_path, repo="https://example.test/repo.git")

    assert "--local" not in captured["cmd"]


# git_config_pairs: the sandbox git identity (user.name / user.email)


def test_git_config_pairs_returns_the_default_decode_identity():
    # Defaults match the hand-back's own capture-commit identity, so git commit works out of the box.
    assert git_config_pairs() == [
        ("user.name", "decode"),
        ("user.email", "decode@localhost"),
    ]


def test_git_config_pairs_reflects_an_override(monkeypatch):
    monkeypatch.setattr(settings, "sandbox_git_user_name", "Ada Lovelace")
    monkeypatch.setattr(settings, "sandbox_git_user_email", "ada@example.com")

    assert git_config_pairs() == [
        ("user.name", "Ada Lovelace"),
        ("user.email", "ada@example.com"),
    ]


def test_git_config_pairs_skips_a_cleared_field(monkeypatch):
    # An empty value is dropped (not configured), so clearing both yields no pairs at all.
    monkeypatch.setattr(settings, "sandbox_git_user_name", "bot")
    monkeypatch.setattr(settings, "sandbox_git_user_email", "")

    assert git_config_pairs() == [("user.name", "bot")]


# a browser URL is not a repo — normalize what humans actually paste (ADR-0012 §3)


@pytest.mark.parametrize(
    ("pasted", "expected"),
    [
        # The copy-paste that cost three paid agent runs: a page ABOUT the repo, not the repo.
        (
            "https://github.com/owner/repo/tree/main",
            "https://github.com/owner/repo",
        ),
        (
            "https://github.com/owner/repo/blob/main/README.md",
            "https://github.com/owner/repo",
        ),
        ("https://github.com/owner/repo/pull/38", "https://github.com/owner/repo"),
        ("https://github.com/owner/repo/commit/abc123", "https://github.com/owner/repo"),
        ("https://gitlab.com/group/sub/repo/-/tree/main", "https://gitlab.com/group/sub/repo"),
        # Browser cruft.
        ("https://github.com/owner/repo?tab=readme-ov-file", "https://github.com/owner/repo"),
        ("https://github.com/owner/repo#readme", "https://github.com/owner/repo"),
        ("https://github.com/owner/repo/", "https://github.com/owner/repo"),
        # Already-correct forms survive untouched.
        ("https://github.com/owner/repo.git", "https://github.com/owner/repo.git"),
        ("https://github.com/owner/repo", "https://github.com/owner/repo"),
        ("git@github.com:owner/repo.git", "git@github.com:owner/repo.git"),
        # Local paths are NOT urls: a directory is allowed to be called `blob`, and stripping it
        # would clone the wrong thing (or nothing).
        ("/src/blob/my-repo", "/src/blob/my-repo"),
        ("../tree/checkout", "../tree/checkout"),
        (".", "."),
    ],
)
def test_normalize_repo(pasted, expected):
    assert normalize_repo(pasted) == expected


def test_prepare_workspace_clones_a_browser_url(tmp_path):
    """A `…/tree/main` URL clones the repo it obviously means — at the harness's one clone site."""
    source = tmp_path / "source"
    source.mkdir()
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    (source / "README.md").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(source), "add", "-A"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(source),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "commit",
            "-qm",
            "init",
        ],
        check=True,
    )
    home = tmp_path / "home"

    # file:// so the browser-URL markers are exercised on a real (clonable) url, not a local path.
    workspace = prepare_workspace(home, repo=f"file://{source}/tree/main")

    assert (workspace / "README.md").read_text(encoding="utf-8") == "hi\n"


@pytest.mark.parametrize(("entries", "expected"), [([], False), (["README.md"], True)])
def test_is_populated_is_true_for_any_entry(tmp_path, entries, expected):
    for rel in entries:
        (tmp_path / rel).write_text("", encoding="utf-8")

    assert is_populated(tmp_path) is expected
