"""The sandbox executor over the docker backend (ADR-0012 §2,4).

One :class:`SandboxExecutor` (a :class:`~decode.tools.exec.CommandExecutor` behind the ``run`` seam)
over a :class:`~decode.sandbox.docker_backend.DockerBackend` (exec + pathlib file ops on a live bind
mount + lifecycle). **Fresh-exec, one sandbox per session**: the sandbox is created once and its
filesystem persists, but each command is a brand-new process — ``cd`` / ``export`` do **not** carry
over. Commands always run in ``/workspace`` (backed by the host ``settings.sandbox_workspace_dir``).
Teardown (``destroy``) is loop-independent — fresh-exec holds no loop-bound handle — and idempotent.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from decode.sandbox.workspace import workspace_dir
from decode.tools.exec import ExecResult

if TYPE_CHECKING:
    from decode.sandbox.docker_backend import DockerBackend

logger = logging.getLogger(__name__)

# Exit code + note rendered when the backend could not be created (daemon down / bad image / missing
# creds): the never-crash contract — 125 is docker's "failed to run" convention, and the backend's own
# error text rides on ``stderr`` so the model still sees the specific cause.
_SANDBOX_UNAVAILABLE_EXIT = 125
_SANDBOX_UNAVAILABLE_NOTE = "The sandbox backend became unreachable — the session was lost."


@dataclass(frozen=True, slots=True)
class FileStat:
    """Metadata for one Workspace entry on a **logical** (workspace-relative, POSIX) path (ADR-0012 §4).

    The backend-agnostic shape the file/search tools read through the seam: ``path`` is never a host
    path; ``size`` is ``0`` for a directory. Frozen so a stat result is an immutable snapshot.
    """

    path: str
    is_dir: bool
    size: int


class WorkspaceEscape(OSError):
    """A logical path resolved (following symlinks) **outside** the Workspace root (ADR-0012 §4).

    The physical containment layer: string math above the seam rejects ``..`` / absolute escapes but
    cannot see a symlink planted inside the Workspace that points onto the host, so a backend whose
    file ops are plain pathlib on a host-shared mount (docker) resolves physically and raises this;
    modal is naturally host-safe. Subclasses :class:`OSError` **on purpose**: the file-tool layer
    renders it through its existing ``(RuntimeError, OSError)`` boundary without importing this class,
    so the ``none`` path pulls in no sandbox module (the laziness invariant).
    """


class SandboxExecutor:
    """One :class:`~decode.tools.exec.CommandExecutor` over a :class:`DockerBackend` (ADR-0012 §2).

    Construction is **inert** — no container, no remote sandbox, no backend-SDK import: the backend is
    created lazily on the first :meth:`run` (or eagerly by :meth:`start`). Not safe for concurrent
    :meth:`run` calls on one instance. Call :meth:`aclose` to reap the session. Every backend-specific
    concern (credential injection included) lives on the *backend*, so the executor stays agnostic.
    """

    def __init__(self, backend: DockerBackend) -> None:
        self._backend = backend
        # The resolved host Workspace root; set by :meth:`start` or derived lazily, fixed per session.
        self._workspace: Path | None = None
        # Memo guard: create the sandbox at most once.
        self._created = False

    async def run(self, command: str, *, cwd: Path, timeout_s: float) -> ExecResult:
        """Ensure the sandbox exists, then ``bash -lc`` ``command`` in ``/workspace``.

        **Fresh-exec** — no persistent shell (``cd`` / ``export`` do not persist; the filesystem
        does). ``cwd`` is **not** the workdir; it only derives the Workspace when nothing was started.
        A backend create failure is rendered as exit-125 (never a crash), and the memo is left
        un-created so a later ``run`` re-attempts from scratch.
        """
        try:
            await self._ensure_created(cwd)
        except (RuntimeError, OSError) as exc:
            # The backend could not start (daemon down / bad image / missing creds); render it.
            logger.warning("[sandbox] backend create failed; rendering infra failure: %s", exc)
            return ExecResult(
                "",
                str(exc),
                _SANDBOX_UNAVAILABLE_EXIT,
                timed_out=False,
                note=_SANDBOX_UNAVAILABLE_NOTE,
            )
        return await self._backend.exec("bash", "-lc", command, timeout_s=timeout_s)

    async def start(self, workspace: Path) -> None:
        """Eagerly create the sandbox against ``workspace`` — the warm-up hook (idempotent).

        ``workspace`` is the already-resolved host Workspace root, stored verbatim — never re-derived
        (which would double-nest a ``.decode/sandbox`` under it). Failures propagate; the call site
        degrades to the lazy path.
        """
        self._workspace = workspace
        await self._ensure_created(workspace)

    async def file_backend(self, cwd: Path) -> DockerBackend:
        """Return the **created** backend for the file/search tools' byte transport (ADR-0012 §4).

        Shares the **one** backend ``bash`` runs through, so a file written by a tool is visible to
        ``bash`` and vice-versa. Ensures the sandbox exists first (reusing the memo, exactly as
        :meth:`run` does); ``cwd`` only derives the Workspace when nothing was started.
        """
        await self._ensure_created(cwd)
        return self._backend

    async def aclose(self) -> None:
        """Reap the session — ``destroy()`` (idempotent, best-effort, loop-independent)."""
        self._created = False
        await self._backend.destroy()

    async def _ensure_created(self, cwd: Path) -> None:
        """Create the sandbox once: resolve the Workspace, then ``backend.create``."""
        if self._created:
            return
        workspace = self._resolve_workspace(cwd)
        self._workspace = workspace
        await self._backend.create(workspace)
        self._created = True

    def _resolve_workspace(self, cwd: Path) -> Path:
        """The session Workspace: the one set by :meth:`start`, else ``workspace_dir(cwd)`` (lazy fallback).

        The single place ``harness_home/.decode/sandbox`` is derived from ``cwd`` (a direct ``run`` in
        a test, or the lazy first ``bash`` after a failed warm-up) — ADR-0012 §3.
        """
        if self._workspace is not None:
            return self._workspace
        return workspace_dir(cwd)
