"""Hermetic unit tests for the Docker sandbox backend (``decode.sandbox.docker_backend``, ADR-0012 §2,4).

No docker daemon: subprocess spawns are faked (a real ``sleep`` child stands in for the exec-timeout
kill), and the pathlib file ops run against a plain tmp dir — truthful, since the bind mount IS the
Workspace. Fresh-exec means no persistent shell, so the retired marker/``$?`` protocol tests are gone
with the code. The live-container contract is the ``@skipif``-guarded
``tests/integration/test_docker_executor.py``.
"""

from __future__ import annotations

import asyncio
import itertools
import os
from pathlib import Path

import pytest

from decode.config.settings import settings
from decode.sandbox.docker_backend import (
    _DAEMON_LOST_EXIT,
    _TIMEOUT_EXIT,
    _WORKSPACE,
    STEERING_DIR,
    DockerBackend,
)
from decode.sandbox.executor import FileStat, WorkspaceEscape


def _fake_proc(mocker, *, stdout=b"", stderr=b"", returncode=0):
    """A fake asyncio subprocess: awaitable ``communicate`` + a ``returncode`` (no real process)."""
    proc = mocker.MagicMock()
    proc.communicate = mocker.AsyncMock(return_value=(stdout, stderr))
    proc.returncode = returncode
    proc.kill = mocker.MagicMock()
    proc.wait = mocker.AsyncMock()
    return proc


# docker run argv — always the hardened worker (APICookbook fork F1)


def test_run_args_mount_the_workspace_and_carry_no_credential():
    # Mount the resolved Workspace at /workspace and run a bare ``sleep infinity``. No skills mount
    # (they are seeded host-side, ADR-0012 §5) and no git token: no credential enters the worker.
    args = DockerBackend()._run_args(Path("/ws"))

    assert args[:7] == ["run", "-d", "--rm", "-v", f"{Path('/ws')}:{_WORKSPACE}", "-w", _WORKSPACE]
    assert args[-3:] == [settings.sandbox_image, "sleep", "infinity"]
    assert "GITHUB_TOKEN" not in args


def test_construction_is_inert():
    backend = DockerBackend()

    assert backend._container_id is None
    assert backend._workspace is None


# create: start the keeper container (no daemon — docker run is faked)


async def test_create_starts_the_container_and_caches_the_id(mocker, tmp_path):
    run_proc = _fake_proc(mocker, stdout=b"container123\n")
    spawn = mocker.patch(
        "asyncio.create_subprocess_exec", new=mocker.AsyncMock(side_effect=[run_proc])
    )
    backend = DockerBackend()

    await backend.create(tmp_path)
    await backend.create(tmp_path)  # idempotent: the cached id short-circuits

    assert backend._container_id == "container123"
    assert backend._workspace == tmp_path.resolve()
    assert spawn.await_count == 1  # one docker run, no apt install, no second container
    argv = spawn.await_args_list[0].args
    assert argv[0] == "docker"
    assert list(argv[1:]) == backend._run_args(tmp_path.resolve())


async def test_create_raises_on_a_docker_run_failure(mocker, tmp_path):
    # A non-zero ``docker run`` (bad image / mount) raises so the executor renders it; no id is cached.
    run_proc = _fake_proc(mocker, stderr=b"No such image", returncode=1)
    mocker.patch("asyncio.create_subprocess_exec", new=mocker.AsyncMock(side_effect=[run_proc]))
    backend = DockerBackend()

    with pytest.raises(RuntimeError, match="docker run failed"):
        await backend.create(tmp_path)

    assert backend._container_id is None  # nothing cached → a later create re-attempts


async def test_create_inherits_the_host_env(mocker, tmp_path):
    # No ``env=`` at all: the docker client just inherits os.environ.
    run_proc = _fake_proc(mocker, stdout=b"cid\n")
    spawn = mocker.patch(
        "asyncio.create_subprocess_exec", new=mocker.AsyncMock(side_effect=[run_proc])
    )

    await DockerBackend().create(tmp_path)

    assert "env" not in spawn.await_args_list[0].kwargs


# exec: a fresh docker exec per command


async def test_exec_runs_a_fresh_docker_exec_with_separate_streams(mocker):
    proc = _fake_proc(mocker, stdout=b"out\n", stderr=b"err\n", returncode=0)
    spawn = mocker.patch("asyncio.create_subprocess_exec", new=mocker.AsyncMock(side_effect=[proc]))
    backend = DockerBackend()
    backend._container_id = "cid-live"  # container already up

    result = await backend.exec("bash", "-lc", "echo hi", timeout_s=30.0)

    # A fresh ``docker exec -w /workspace <id> bash -lc echo hi`` — separate stdout/stderr preserved.
    argv = spawn.await_args_list[0].args
    assert list(argv) == ["docker", "exec", "-w", _WORKSPACE, "cid-live", "bash", "-lc", "echo hi"]
    assert result.stdout == "out\n"
    assert result.stderr == "err\n"  # NOT merged — separate streams (unlike the retired shell)
    assert result.exit_code == 0
    assert result.timed_out is False
    assert result.note == ""


async def test_exec_reports_a_non_zero_exit_code(mocker):
    proc = _fake_proc(mocker, stderr=b"nope\n", returncode=3)
    mocker.patch("asyncio.create_subprocess_exec", new=mocker.AsyncMock(side_effect=[proc]))
    backend = DockerBackend()
    backend._container_id = "cid"

    result = await backend.exec("bash", "-lc", "false", timeout_s=30.0)

    assert result.exit_code == 3
    assert result.timed_out is False


async def test_exec_renders_a_failure_when_no_container_is_running(mocker):
    # Defensive: exec called before a successful create renders exit-125, never crashes.
    spawn = mocker.patch("asyncio.create_subprocess_exec")
    backend = DockerBackend()  # _container_id is None

    result = await backend.exec("bash", "-lc", "echo hi", timeout_s=30.0)

    assert result.exit_code == _DAEMON_LOST_EXIT
    assert result.timed_out is False
    assert result.note  # a session-lost note is set
    spawn.assert_not_called()  # nothing was spawned — there is no container to exec in


async def test_exec_renders_a_failure_when_docker_cannot_spawn(mocker):
    # The ``docker`` CLI vanished mid-session (OSError on spawn): render exit-125, do not crash the tool.
    mocker.patch(
        "asyncio.create_subprocess_exec",
        new=mocker.AsyncMock(side_effect=FileNotFoundError("docker")),
    )
    backend = DockerBackend()
    backend._container_id = "cid"

    result = await backend.exec("bash", "-lc", "echo hi", timeout_s=30.0)

    assert result.exit_code == _DAEMON_LOST_EXIT
    assert result.note  # never an empty, silent failure


def _pid_alive(pid: int) -> bool:
    """True while ``pid`` names a live process; False once it is gone (fully reaped, no zombie)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


async def test_exec_timeout_kills_only_the_client_process_group(mocker):
    # A real ``sleep`` child stands in for the ``docker exec`` client (no daemon), spawned with the same
    # pipe + ``start_new_session`` shape, so it exercises the identical process-group kill. On timeout
    # the client is killed (SIGTERM→SIGKILL), timed_out=True, note="" (fresh-exec — no shell reset).
    real_spawn = asyncio.create_subprocess_exec  # capture before patching (avoid self-recursion)

    async def _spawn_real_sleep(*_args, **_kwargs):
        return await real_spawn(
            "sleep",
            "30",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )

    mocker.patch("asyncio.create_subprocess_exec", side_effect=_spawn_real_sleep)
    backend = DockerBackend()
    backend._container_id = "cid"

    result = await backend.exec("bash", "-lc", "sleep 30", timeout_s=0.3)

    assert result.timed_out is True
    assert result.exit_code == _TIMEOUT_EXIT
    assert result.note == ""  # fresh-exec: only the command died, no session-level reset note


# file ops on the bind mount (truthful against a plain tmp dir)


async def test_file_ops_round_trip_on_the_workspace(tmp_path):
    backend = DockerBackend()
    backend._workspace = tmp_path  # the mount source IS the sandbox fs

    await backend.write_bytes("sub/f.txt", b"hi there")
    assert (tmp_path / "sub" / "f.txt").read_bytes() == b"hi there"  # parents created
    assert await backend.read_bytes("sub/f.txt") == b"hi there"

    await backend.make_directory("made/deep")
    assert (tmp_path / "made" / "deep").is_dir()

    stat = await backend.stat("sub/f.txt")
    assert stat == FileStat(path="sub/f.txt", is_dir=False, size=len(b"hi there"))
    dir_stat = await backend.stat("sub")
    assert dir_stat is not None and dir_stat.is_dir is True
    assert await backend.stat("missing") is None  # absent → None, never raises


async def test_list_dir_returns_logical_paths(tmp_path):
    backend = DockerBackend()
    backend._workspace = tmp_path
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.txt").write_bytes(b"aa")
    (tmp_path / "sub" / "b").mkdir()

    entries = await backend.list_dir("sub")

    # Logical (workspace-relative, POSIX) paths, sorted by name; dirs flagged.
    assert entries == [
        FileStat(path="sub/a.txt", is_dir=False, size=2),
        FileStat(path="sub/b", is_dir=True, size=(tmp_path / "sub" / "b").stat().st_size),
    ]


async def test_list_dir_at_the_root_uses_bare_names(tmp_path):
    backend = DockerBackend()
    backend._workspace = tmp_path
    (tmp_path / "top.txt").write_bytes(b"x")

    entries = await backend.list_dir("")

    assert entries == [FileStat(path="top.txt", is_dir=False, size=1)]


async def test_remove_deletes_files_and_directory_trees(tmp_path):
    backend = DockerBackend()
    backend._workspace = tmp_path
    (tmp_path / "f.txt").write_bytes(b"x")
    (tmp_path / "tree" / "nested").mkdir(parents=True)
    (tmp_path / "tree" / "nested" / "g.txt").write_bytes(b"y")

    await backend.remove("f.txt")
    await backend.remove("tree")
    await backend.remove("already-gone")  # missing_ok — no raise

    assert not (tmp_path / "f.txt").exists()
    assert not (tmp_path / "tree").exists()


async def test_file_ops_require_a_created_workspace():
    backend = DockerBackend()  # _workspace is None

    with pytest.raises(RuntimeError, match="created workspace"):
        await backend.read_bytes("f.txt")


async def test_file_ops_refuse_a_symlink_that_escapes_the_workspace(tmp_path):
    # SECURITY (ADR-0012 §4): a symlink planted inside the Workspace (as sandboxed ``bash`` can) that
    # points onto the HOST must not be followed off the bind mount by the host-side pathlib file ops.
    # ``_path`` resolves symlinks physically and raises WorkspaceEscape, so read/write/stat refuse the
    # escape — the host file outside the mount is never read from and never written to.
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "outside_secret.txt"
    outside.write_bytes(b"HOST SECRET")

    backend = DockerBackend()
    backend._workspace = workspace.resolve()  # create()'s invariant: the mount root is resolved
    # An absolute-target symlink, a ``../``-chain symlink, and a root symlink — all escape the mount.
    os.symlink(outside, workspace / "evil_abs")
    os.symlink("../outside_secret.txt", workspace / "evil_rel")
    os.symlink(os.sep, workspace / "rootlink")

    for name in ("evil_abs", "evil_rel"):
        with pytest.raises(WorkspaceEscape):
            await backend.read_bytes(name)
        with pytest.raises(WorkspaceEscape):
            await backend.stat(name)
        with pytest.raises(WorkspaceEscape):
            await backend.write_bytes(name, b"pwned")
    # Writing THROUGH a symlinked dir onto the host is refused too (the host file is never created).
    with pytest.raises(WorkspaceEscape):
        await backend.write_bytes("rootlink/tmp/decode_created_outside.txt", b"pwned")

    assert outside.read_bytes() == b"HOST SECRET"  # byte-unchanged: never read, never overwritten


async def test_file_ops_allow_the_root_new_nested_paths_and_in_workspace_symlinks(tmp_path):
    # Containment must not over-reject: the root itself, a brand-new nested path (nothing on disk yet),
    # and an in-workspace symlink pointing INSIDE the Workspace all resolve within the mount.
    workspace = tmp_path / "ws"
    workspace.mkdir()
    backend = DockerBackend()
    backend._workspace = workspace.resolve()

    assert backend._path("") == workspace.resolve()  # the root resolves to the mount, not an escape

    await backend.write_bytes("a/b/c.txt", b"nested")  # brand-new nested path is contained
    assert await backend.read_bytes("a/b/c.txt") == b"nested"
    assert await backend.stat("a/b/c.txt") == FileStat(
        path="a/b/c.txt", is_dir=False, size=len(b"nested")
    )

    # An in-workspace symlink pointing INSIDE is allowed and operates on the real (contained) target.
    (workspace / "real.txt").write_bytes(b"real")
    os.symlink(workspace / "real.txt", workspace / "inside_link")
    assert await backend.read_bytes("inside_link") == b"real"


# destroy: docker rm -f, loop-free + idempotent


async def test_destroy_force_removes_the_container(mocker):
    reap = mocker.patch("decode.sandbox.docker_backend._run_docker_quiet", new=mocker.AsyncMock())
    backend = DockerBackend()
    backend._container_id = "cid-live"
    backend._workspace = Path("/ws")

    await backend.destroy()

    reap.assert_awaited_once_with("rm", "-f", "cid-live")
    assert backend._container_id is None  # cleared so a later create is a fresh session
    assert backend._workspace is None


async def test_destroy_is_a_safe_noop_when_nothing_was_created(mocker):
    reap = mocker.patch("decode.sandbox.docker_backend._run_docker_quiet", new=mocker.AsyncMock())
    backend = DockerBackend()

    await backend.destroy()
    await backend.destroy()  # double destroy must not raise

    reap.assert_not_awaited()  # no container → nothing to remove


# --- APICookbook fork (F1): the hardened worker on the public sandbox host ---


def test_hardened_worker_runs_under_gvisor_on_the_locked_network(monkeypatch):
    monkeypatch.setattr(settings, "sandbox_docker_runtime", "runsc")
    monkeypatch.setattr(settings, "sandbox_docker_network", "bancs-only")

    args = DockerBackend()._run_args(Path("/ws"))
    pairs = set(itertools.pairwise(args))

    assert ("--runtime", "runsc") in pairs
    assert ("--network", "bancs-only") in pairs
    assert ("--cap-drop", "ALL") in pairs
    assert ("--user", f"{os.getuid()}:{os.getgid()}") in pairs  # owns the Workspace
    assert ("--pids-limit", "256") in pairs
    assert ("--label", f"decode.workspace={Path('/ws')}") in pairs  # the runner reaps by it
    assert "--read-only" in args
    assert args[-3:] == [settings.sandbox_image, "sleep", "infinity"]  # flags all precede the image


def test_a_project_clone_keeps_its_git_history_read_only(monkeypatch, tmp_path):
    # APICookbook projects (docs/workspaces-plan.md §4): git log and blame work; commits do not.
    assert not any(
        ".git:" in a for a in DockerBackend()._run_args(tmp_path)
    )  # no clone, no extra mount
    (tmp_path / ".git").mkdir()

    args = DockerBackend()._run_args(tmp_path)

    assert ("-v", f"{tmp_path}/.git:/workspace/.git:ro") in set(itertools.pairwise(args))
    assert args.index(f"{tmp_path}:/workspace") < args.index(f"{tmp_path}/.git:/workspace/.git:ro")


def test_a_hardened_worker_gets_the_steering_files_read_only(monkeypatch):
    # docs/build-design-plan.md K2: outside /workspace, so a run's files and a project's review never hold them.
    args = DockerBackend()._run_args(Path("/ws"))

    assert ("-v", f"{STEERING_DIR}:/steering:ro") in set(itertools.pairwise(args))
    assert {"product.md", "tech.md", "structure.md"} <= {p.name for p in STEERING_DIR.iterdir()}


async def test_the_backend_spawns_with_docker_exec_and_piped_stdio(mocker):
    backend = DockerBackend()  # the Language Server's process (the lsp tool) runs in the worker
    with pytest.raises(RuntimeError):  # no container yet
        await backend.spawn("ty", "server")
    backend._container_id = "abc123"
    spawn = mocker.patch.object(asyncio, "create_subprocess_exec", return_value="process")

    assert await backend.spawn("ty", "server") == "process"

    assert spawn.call_args.args == (
        "docker",
        "exec",
        "-i",
        "-w",
        "/workspace",
        "abc123",
        "ty",
        "server",
    )
    assert spawn.call_args.kwargs["stdin"] == asyncio.subprocess.PIPE
    assert spawn.call_args.kwargs["stderr"] == asyncio.subprocess.DEVNULL  # nothing reads it
