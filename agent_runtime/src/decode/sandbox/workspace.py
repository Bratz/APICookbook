"""The host-side Workspace directory (ADR-0012 §3,6).

Kept free of any docker import so it unit-tests without a daemon.
"""

from __future__ import annotations

from pathlib import Path

from decode.config.settings import settings


def workspace_dir(harness_home: Path) -> Path:
    """Resolve (and idempotently create) the host Workspace directory for ``harness_home``.

    The single place the Workspace path is computed: ``harness_home /
    settings.sandbox_workspace_dir``. Only the *tool scope* — Harness Home still anchors every other
    ``.decode`` artifact (ADR-0012 §3,6).
    """
    workspace = harness_home / settings.sandbox_workspace_dir
    workspace.mkdir(parents=True, exist_ok=True)
    return workspace.resolve()
