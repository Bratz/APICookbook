"""Build & run projects on the sandbox host (APICookbook docs/workspaces-plan.md §2-§3).

A project is ``<root>/<user>/<project>/``, a git repository whose ``main`` is what the user sees.
git runs here, on the host; a sandbox never holds a project's ``.git`` writable. Every change from
the page is one commit authored by the user. Names and paths are checked twice: by shape, and by
where they land on disk (no ``..``, no absolute path, no ``.git``, no symlink followed).

The runner routes ``/projects/<user>/...`` here through :func:`handle`; cookbook-api has already
checked the user's build pass, so ``user`` is trusted to be who it says, but is still checked by shape.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import posixpath
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
import zipfile
from collections.abc import Callable
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
USER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,39}")  # the SQL app's USER_NAME: the build pass carries it as is
MAX_PROJECTS = 25
MAX_USER_BYTES = 1_000_000_000
MAX_FILE_BYTES = 20_000_000
MAX_FILES = 2_000
MAX_SEARCH_HITS = 500
MAX_DIFF_CHARS = 400_000
MAX_ZIP_BYTES = 200_000_000
SKIP_DIRS = {"__pycache__", "node_modules", ".venv", "venv", ".pytest_cache", ".angular"}
GITIGNORE = "__pycache__/\n.venv/\nnode_modules/\n.pytest_cache/\n*.db\n*.sqlite\n*.sqlite3\n"
AGENT = "Build & run agent"

_locks: dict[Path, threading.Lock] = {}
_locks_guard = threading.Lock()


class ProjectError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def _lock(directory: Path) -> threading.Lock:
    # ponytail: one lock per project in this process; the runner is the only writer.
    with _locks_guard:
        return _locks.setdefault(directory, threading.Lock())


# ---------------------------------------------------------------- names and paths


def check_name(name: str, what: str = "project") -> str:
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ProjectError(400, f"bad_{what}_name",
                           f"A {what} name is 1 to 40 lower-case letters, digits or hyphens, starting with a letter or digit.")
    return name


def check_user(user: str) -> str:
    if not isinstance(user, str) or not USER.fullmatch(user):
        raise ProjectError(400, "bad_user_name", "That is not a Build with Data user name.")
    return user


def user_dir(root: Path, user: str) -> Path:
    return root / check_user(user)


def project_dir(root: Path, user: str, project: str, *, must_exist: bool = True) -> Path:
    directory = user_dir(root, user) / check_name(project)
    if must_exist and not (directory / ".git").is_dir():
        raise ProjectError(404, "no_project", f"There is no project called {project}.")
    return directory


def clean_path(raw: Any) -> str:
    """A relative POSIX path inside a project, or 400."""
    # git quotes a name with '"', '\' or a control character even with core.quotePath=false: keep them out
    if not isinstance(raw, str) or not raw or "\\" in raw or '"' in raw or len(raw) > 400 or any(
        ord(c) < 32 or c == "\x7f" for c in raw
    ):
        raise ProjectError(400, "bad_path", "A path is a relative path such as src/app.py.")
    pure = PurePosixPath(raw)
    parts = pure.parts
    if pure.is_absolute() or not parts or any(p in ("", ".", "..") for p in parts) or any(
        p.lower().startswith(".git") for p in parts
    ):
        raise ProjectError(400, "bad_path", "A path must stay inside the project and not touch .git.")
    return pure.as_posix()


def _on_disk(directory: Path, path: str) -> Path:
    """``directory / path`` with no symlink anywhere on the way (a link could point out of the project)."""
    here = directory
    for part in PurePosixPath(path).parts:
        here = here / part
        if here.is_symlink():
            raise ProjectError(400, "bad_path", "Links are not followed in a project.")
    resolved = here.resolve()
    if directory.resolve() not in resolved.parents and resolved != directory.resolve():
        raise ProjectError(400, "bad_path", "A path must stay inside the project.")
    return here


# ---------------------------------------------------------------- git


def git(directory: Path, *args: str, author: str | None = None, check: bool = True,
        stdin: bytes | None = None) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_TERMINAL_PROMPT="0", GIT_CONFIG_NOSYSTEM="1", HOME=str(directory))
    if author:
        email = f"{re.sub(r'[^a-z0-9-]', '-', author.lower())}@build.local"
        env.update(GIT_AUTHOR_NAME=author, GIT_AUTHOR_EMAIL=email, GIT_COMMITTER_NAME=author,
                   GIT_COMMITTER_EMAIL=email)
    done = subprocess.run(
        ["git", "-c", "core.hooksPath=" + os.devnull, "-c", "commit.gpgsign=false", "-c", "core.autocrlf=false",
         "-c", "core.symlinks=false", "-c", "core.quotePath=false", *args],
        cwd=directory, env=env, input=stdin, capture_output=True, timeout=60,
    )
    if check and done.returncode != 0:
        raise ProjectError(500, "git_failed", f"git {args[0]} failed: {done.stderr.decode(errors='replace')[:300]}")
    return done.stdout.decode("utf-8", errors="replace")


def commit_all(directory: Path, message: str, author: str) -> str | None:
    """Commit every change in the folder; the new commit id, or ``None`` when nothing changed."""
    git(directory, "add", "--all")
    if not git(directory, "status", "--porcelain"):
        return None
    git(directory, "commit", "--quiet", "-m", message, author=author)
    return git(directory, "rev-parse", "HEAD").strip()


def init_repo(directory: Path) -> None:
    directory.mkdir(parents=True)
    git(directory, "init", "--quiet", "--initial-branch=main")
    (directory / ".gitignore").write_text(GITIGNORE)


# ---------------------------------------------------------------- sizes and limits


def _size(directory: Path) -> int:
    total = 0
    for here, _dirs, names in os.walk(directory):  # .git counts too: it is the user's disk
        for name in names:
            with contextlib.suppress(OSError):
                total += (Path(here) / name).lstat().st_size
    return total


def _check_room(root: Path, user: str, adding: int) -> None:
    if adding > 0 and _size(user_dir(root, user)) + adding > MAX_USER_BYTES:
        raise ProjectError(413, "over_quota", "This would take your projects past 1 GB. Delete something first.")


def _files(directory: Path) -> list[Path]:
    found: list[Path] = []
    for here, dirs, names in os.walk(directory):
        dirs[:] = sorted(d for d in dirs if d != ".git" and d not in SKIP_DIRS)
        for name in sorted(names):
            path = Path(here) / name
            if stat.S_ISREG(path.lstat().st_mode):
                found.append(path)
    return found


def _is_text(data: bytes) -> bool:
    if b"\0" in data[:8000]:
        return False
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


# ---------------------------------------------------------------- the store


def list_projects(root: Path, user: str) -> list[dict[str, Any]]:
    home = user_dir(root, user)
    if not home.is_dir():
        return []
    out = []
    for directory in sorted(p for p in home.iterdir() if (p / ".git").is_dir()):
        last = git(directory, "log", "-1", "--format=%cI%x00%s", check=False).strip().split("\0")
        out.append({"name": directory.name, "updated": last[0] if last[0] else None,
                    "last_change": last[1] if len(last) > 1 else ""})
    return out


def create_from_files(root: Path, user: str, name: str, files: Any) -> dict[str, Any]:
    """A new project from ``[{"path", "content"}]``: written to a scratch folder, then saved like a run's."""
    if not isinstance(files, list) or not files or len(files) > MAX_FILES:
        raise ProjectError(400, "bad_files", "Send 1 to 2,000 files as {path, content}.")
    with tempfile.TemporaryDirectory() as scratch:
        for item in files:
            if not isinstance(item, dict):
                raise ProjectError(400, "bad_files", "Each file is {path, content}.")
            target = Path(scratch) / clean_path(item.get("path"))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(_content(item))
        return create_from(root, user, name, Path(scratch), "Fixture for the build eval")


def create_from(root: Path, user: str, name: str, source: Path, message: str,
                replace: tuple[str, str] | None = None) -> dict[str, Any]:
    """A new project from the files in ``source`` (a finished run's workspace)."""
    home = user_dir(root, user)
    directory = project_dir(root, user, name, must_exist=False)
    if directory.exists():
        raise ProjectError(409, "project_exists", f"You already have a project called {name}.")
    if len(list_projects(root, user)) >= MAX_PROJECTS:
        raise ProjectError(413, "too_many_projects", "You have 25 projects. Delete one first.")
    if not source.is_dir() or source.is_symlink():
        raise ProjectError(404, "no_run_files", "That run left no files to save.")
    files = [p for p in _files(source) if not any(part.startswith(".") for part in p.relative_to(source).parts)]
    if not files:
        raise ProjectError(404, "no_run_files", "That run left no files to save.")
    adding = sum(p.lstat().st_size for p in files)
    home.mkdir(parents=True, exist_ok=True)
    _check_room(root, user, adding)
    skipped = [p.relative_to(source).as_posix() for p in files[MAX_FILES:]]  # past 2,000 files
    with _lock(directory):
        init_repo(directory)
        try:
            for path in files[:MAX_FILES]:
                data = path.read_bytes()
                if len(data) > MAX_FILE_BYTES:
                    skipped.append(path.relative_to(source).as_posix())
                    continue
                if replace and _is_text(data):
                    data = data.decode().replace(replace[0], replace[1]).encode()
                target = directory / path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            commit_all(directory, message, user)
        except Exception:
            shutil.rmtree(directory, ignore_errors=True)
            raise
    # the page names what was left out: files over 20 MB, and any past 2,000
    return {"name": name, "skipped": sorted(skipped)[:50], "skipped_count": len(skipped)}


def rename(root: Path, user: str, project: str, new: str) -> dict[str, Any]:
    directory = project_dir(root, user, project)
    target = project_dir(root, user, new, must_exist=False)
    if target.exists():
        raise ProjectError(409, "project_exists", f"You already have a project called {new}.")
    with _lock(directory):
        directory.rename(target)
    return {"name": new}


def delete(root: Path, user: str, project: str) -> dict[str, Any]:
    directory = project_dir(root, user, project)
    with _lock(directory):
        _rmtree(directory)
    return {"deleted": project}


def _rmtree(directory: Path) -> None:
    def writable(func: Callable[..., Any], path: str, _: Any) -> None:  # git makes objects read-only
        os.chmod(path, stat.S_IWRITE)
        func(path)

    shutil.rmtree(directory, onexc=writable)


def tree(root: Path, user: str, project: str) -> dict[str, Any]:
    directory = project_dir(root, user, project)
    entries = []
    for path in _files(directory):
        info = path.lstat()
        entries.append({"path": path.relative_to(directory).as_posix(), "size": info.st_size,
                        "modified": int(info.st_mtime)})
    folders = set()
    for here, dirs, _ in os.walk(directory):  # every folder, empty ones the user made included
        dirs[:] = [d for d in dirs if d != ".git" and d not in SKIP_DIRS and not (Path(here) / d).is_symlink()]
        if Path(here) != directory:
            folders.add(Path(here).relative_to(directory).as_posix())
    return {"files": entries, "folders": sorted(folders)}


def read_file(root: Path, user: str, project: str, raw_path: Any) -> dict[str, Any]:
    directory = project_dir(root, user, project)
    path = clean_path(raw_path)
    target = _on_disk(directory, path)
    if not target.is_file():
        raise ProjectError(404, "no_file", f"There is no file {path}.")
    data = target.read_bytes()
    if _is_text(data) and len(data) <= 2_000_000:
        return {"path": path, "size": len(data), "text": True, "content": data.decode()}
    return {"path": path, "size": len(data), "text": False}


def _content(body: dict[str, Any]) -> bytes:
    if isinstance(body.get("content"), str):
        return body["content"].encode()
    if isinstance(body.get("content_b64"), str):
        try:
            return base64.b64decode(body["content_b64"], validate=True)
        except ValueError:
            raise ProjectError(400, "bad_content", "content_b64 is not base64.") from None
    raise ProjectError(400, "bad_content", "Send content (text) or content_b64.")


def write_files(root: Path, user: str, project: str, items: list[tuple[str, bytes]], message: str,
                locked: set[str] = frozenset()) -> dict[str, Any]:
    directory = project_dir(root, user, project)
    paths = [clean_path(p) for p, _ in items]
    for path, (_, data) in zip(paths, items, strict=True):
        if len(data) > MAX_FILE_BYTES:
            raise ProjectError(413, "file_too_big", f"{path} is over 20 MB.")
        if path in locked:
            raise ProjectError(409, "agent_editing", f"The agent is changing {path}; wait for its review.")
    with _lock(directory):
        existing = {p.relative_to(directory).as_posix(): p.lstat().st_size for p in _files(directory)}
        new = [p for p in paths if p not in existing]
        if len(existing) + len(new) > MAX_FILES:
            raise ProjectError(413, "too_many_files", "A project holds at most 2,000 files.")
        _check_room(root, user, sum(len(d) for _, d in items) - sum(existing.get(p, 0) for p in paths))
        for path, (_, data) in zip(paths, items, strict=True):
            target = _on_disk(directory, path)
            if target.is_dir():
                raise ProjectError(409, "is_a_folder", f"{path} is a folder.")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        commit = commit_all(directory, message, user)
    return {"paths": paths, "commit": commit}


def make_folder(root: Path, user: str, project: str, raw_path: Any) -> dict[str, Any]:
    directory = project_dir(root, user, project)
    path = clean_path(raw_path)
    with _lock(directory):
        target = _on_disk(directory, path)
        if target.exists() and not target.is_dir():
            raise ProjectError(409, "is_a_file", f"{path} is a file.")
        target.mkdir(parents=True, exist_ok=True)
    return {"path": path}


def delete_path(root: Path, user: str, project: str, raw_path: Any, locked: set[str] = frozenset()) -> dict[str, Any]:
    directory = project_dir(root, user, project)
    path = clean_path(raw_path)
    if any(p == path or p.startswith(path + "/") for p in locked):
        raise ProjectError(409, "agent_editing", f"The agent is changing {path}; wait for its review.")
    with _lock(directory):
        target = _on_disk(directory, path)
        if target.is_dir():
            _rmtree(target)
        elif target.is_file():
            target.unlink()
        else:
            raise ProjectError(404, "no_file", f"There is no file or folder {path}.")
        commit = commit_all(directory, f"Delete {path}", user)
    return {"deleted": path, "commit": commit}


def move(root: Path, user: str, project: str, raw_from: Any, raw_to: Any, locked: set[str] = frozenset()) -> dict[str, Any]:
    directory = project_dir(root, user, project)
    src, dst = clean_path(raw_from), clean_path(raw_to)
    if any(p == src or p.startswith(src + "/") for p in locked):
        raise ProjectError(409, "agent_editing", f"The agent is changing {src}; wait for its review.")
    with _lock(directory):
        source, target = _on_disk(directory, src), _on_disk(directory, dst)
        if not source.exists():
            raise ProjectError(404, "no_file", f"There is no file or folder {src}.")
        if target.exists():
            raise ProjectError(409, "path_exists", f"{dst} already exists.")
        if dst.startswith(src + "/"):
            raise ProjectError(400, "bad_path", "A folder cannot move inside itself.")
        target.parent.mkdir(parents=True, exist_ok=True)
        source.rename(target)
        commit = commit_all(directory, f"Move {src} to {dst}", user)
    return {"from": src, "to": dst, "commit": commit}


_COMMIT = re.compile(r"[0-9a-f]{7,40}")


def _commit_id(raw: Any) -> str:
    if not isinstance(raw, str) or not _COMMIT.fullmatch(raw):
        raise ProjectError(400, "bad_commit", "A commit is 7 to 40 hex characters.")
    return raw


def history(root: Path, user: str, project: str, limit: int = 50, offset: int = 0) -> dict[str, Any]:
    directory = project_dir(root, user, project)
    limit, offset = max(1, min(int(limit), 200)), max(0, int(offset))
    out = git(directory, "log", f"--max-count={limit}", f"--skip={offset}", "--format=%H%x00%an%x00%cI%x00%s",
              check=False)
    commits = []
    for line in out.splitlines():
        sha, author, when, subject = ([*line.split("\x00"), "", "", "", ""])[:4]
        found = load_pipeline(directory, sha) if sha else None
        pipeline = found and {"status": found.get("status"), "release": bool(found.get("release")),
                             "started": found.get("started"), "finished": found.get("finished")}
        commits.append({"commit": sha, "author": author, "when": when, "message": subject, "pipeline": pipeline})
    return {"commits": commits, "limit": limit, "offset": offset}


def diff(root: Path, user: str, project: str, raw_commit: Any) -> dict[str, Any]:
    directory = project_dir(root, user, project)
    sha = _commit_id(raw_commit)
    if git(directory, "cat-file", "-t", sha, check=False).strip() != "commit":
        raise ProjectError(404, "no_commit", "There is no such commit in this project.")
    stats = git(directory, "show", "--format=", "--numstat", sha)
    files = []
    for line in stats.splitlines():
        added, removed, path = ([*line.split("\t"), "", "", ""])[:3]
        files.append({"path": path, "added": None if added == "-" else int(added),
                      "removed": None if removed == "-" else int(removed)})
    patch = git(directory, "show", "--format=", sha)
    return {"commit": sha, "files": files, "patch": patch[:MAX_DIFF_CHARS], "cut": len(patch) > MAX_DIFF_CHARS}


def restore(root: Path, user: str, project: str, body: dict[str, Any], locked: set[str] = frozenset()) -> dict[str, Any]:
    """Bring one file back as it was at a commit, or undo a whole commit with ``git revert``."""
    directory = project_dir(root, user, project)
    if body.get("revert"):
        sha = _commit_id(body["revert"])
        if git(directory, "cat-file", "-t", sha, check=False).strip() != "commit":
            raise ProjectError(404, "no_commit", "There is no such commit in this project.")
        with _lock(directory):
            try:
                git(directory, "revert", "--no-edit", sha, author=user)
            except ProjectError:
                git(directory, "revert", "--abort", check=False)
                raise ProjectError(409, "revert_clash", "Later changes touch the same lines; undo it file by file.") from None
        return {"reverted": sha, "commit": git(directory, "rev-parse", "HEAD").strip()}
    path, sha = clean_path(body.get("path")), _commit_id(body.get("commit"))
    if path in locked:
        raise ProjectError(409, "agent_editing", f"The agent is changing {path}; wait for its review.")
    blob = subprocess.run(["git", "cat-file", "blob", f"{sha}:{path}"], cwd=directory, capture_output=True, timeout=60)
    if blob.returncode != 0:
        raise ProjectError(404, "no_file", f"{path} did not exist at that commit.")
    return write_files(root, user, project, [(path, blob.stdout)], f"Restore {path} from {sha[:7]}", locked)


def search(root: Path, user: str, project: str, query: Any, regex: bool = False) -> dict[str, Any]:
    directory = project_dir(root, user, project)
    if not isinstance(query, str) or not query or len(query) > 200:
        raise ProjectError(400, "bad_query", "Search for 1 to 200 characters.")
    mode = "--extended-regexp" if regex else "--fixed-strings"
    out = git(directory, "grep", "--untracked", "-I", "-n", "--no-color", "--ignore-case", mode, "-e", query,
              check=False)
    hits = []
    for line in out.splitlines():
        path, _, rest = line.partition(":")
        number, _, text = rest.partition(":")
        if number.isdigit():
            hits.append({"path": path, "line": int(number), "text": text[:300]})
        if len(hits) >= MAX_SEARCH_HITS:
            break
    return {"hits": hits, "cut": len(hits) >= MAX_SEARCH_HITS}


def zip_project(root: Path, user: str, project: str) -> bytes:
    directory = project_dir(root, user, project)
    buffer = io.BytesIO()
    total = 0
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in _files(directory):
            total += path.lstat().st_size
            if total > MAX_ZIP_BYTES:
                raise ProjectError(413, "too_big_to_zip", "This project is over 200 MB; download it in parts.")
            archive.write(path, f"{project}/{path.relative_to(directory).as_posix()}")
    return buffer.getvalue()


# ---------------------------------------------------------------- runs on a project, and their review (§4)

RUN_ID = re.compile(r"[0-9a-f]{32}")
KEEP_RUN_REFS_S = 7 * 86_400
_PATH_ARG = re.compile(r'"path"\s*:\s*"((?:[^"\\]|\\.)*)"')


def _run_id(raw: Any) -> str:
    if not isinstance(raw, str) or not RUN_ID.fullmatch(raw):
        raise ProjectError(400, "bad_run", "A run id is 32 hex characters.")
    return raw


def pending_review(directory: Path) -> str | None:
    """The run whose changes wait for review in this project, if any (at most one)."""
    out = git(directory, "for-each-ref", "--format=%(refname:strip=2)", "refs/review/", check=False)
    return out.split()[0] if out.split() else None


def swap_text(folder: Path, old: str, new: str) -> None:
    """Replace ``old`` with ``new`` in every text file of ``folder`` (the bank address, both ways)."""
    if not old or not new:
        return
    for path in _files(folder):
        data = path.read_bytes()
        if old.encode() in data and _is_text(data):
            path.write_bytes(data.replace(old.encode(), new.encode()))


def clone_for_run(directory: Path, workspace: Path, swap: tuple[str, str] | None, fix_of: str = "") -> str:
    """The run's own copy of ``main`` at ``workspace``; returns the commit it starts from.

    ``fix_of``: a run whose change waits for review; this run starts on top of it, so its own change
    (made against ``main`` by finish_run) holds both and replaces that review."""
    with _lock(directory):
        git(directory.parent, "clone", "--quiet", "--local", "--no-hardlinks", str(directory), str(workspace))
        if fix_of:
            git(workspace, "fetch", "--quiet", "--no-tags", "origin", f"refs/review/{_run_id(fix_of)}")
    if fix_of:
        git(workspace, "reset", "--quiet", "--hard", "FETCH_HEAD")  # main moves to the change; origin/HEAD stays
    start = git(workspace, "rev-parse", "HEAD").strip()
    if swap:
        swap_text(workspace, *swap)
        # committed in the clone only, so the agent's `git status` starts clean; finish_run squashes it away
        commit_all(workspace, "Run setup: the bank address points at this run's proxy", AGENT)
    return start


def finish_run(directory: Path, workspace: Path, run_id: str, task: str, swap_back: tuple[str, str] | None) -> bool:
    """Commit what the run changed and park it as ``refs/review/<run>`` in the project. True if anything changed."""
    if not (workspace / ".git").is_dir():
        return False
    if swap_back:
        swap_text(workspace, *swap_back)
    # one commit on the start: drops the setup commit and any agent commits, so no proxy address is kept
    start = git(workspace, "rev-parse", "--verify", "--quiet", "origin/HEAD^{commit}", check=False).strip()
    if start:
        git(workspace, "reset", "--quiet", "--soft", start)
    # An Angular page links web/node_modules to the image's packages: a link, which "node_modules/" in a
    # project's .gitignore does not match. Its build cache (.angular/) stays out too. Not a project file.
    exclude = workspace / ".git" / "info" / "exclude"
    exclude.parent.mkdir(exist_ok=True)
    with exclude.open("a", encoding="utf-8") as out:
        out.write("\nnode_modules\n.angular/\n")
    first_line = (task.strip().splitlines() or [""])[0][:100]
    if commit_all(workspace, f"Run {run_id}: {first_line}", AGENT) is None:
        return False
    with _lock(directory):
        git(directory, "fetch", "--quiet", "--no-tags", str(workspace), f"HEAD:refs/review/{run_id}")
    return True


def agent_paths(events_path: Path) -> set[str]:
    """The files a running agent has written or edited, from its step log."""
    paths: set[str] = set()
    try:
        lines = events_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return paths
    for line in lines:
        if '"tool_call"' not in line or not ('"write"' in line or '"edit"' in line):
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("tool") not in ("write", "edit"):
            continue
        raw = row.get("path")  # logged on its own since the step log cuts long arguments
        if not isinstance(raw, str):
            found = _PATH_ARG.search(str(row.get("args", "")))
            raw = found.group(1).replace("\\/", "/") if found else ""
        raw = posixpath.normpath(raw) if raw else ""  # ./a.py, a//b.py, src/../a.py
        raw = raw[len("/workspace/"):] if raw.startswith("/workspace/") else raw
        with contextlib.suppress(ProjectError):
            paths.add(clean_path(raw))
    return paths


def _blob(directory: Path, spec: str) -> bytes | None:
    done = subprocess.run(["git", "cat-file", "blob", spec], cwd=directory, capture_output=True, timeout=60)
    return done.stdout if done.returncode == 0 else None


def _changes(directory: Path, run_id: str) -> tuple[str, list[dict[str, Any]]]:
    ref = f"refs/review/{run_id}"
    if git(directory, "rev-parse", "--verify", "--quiet", ref, check=False).strip() == "":
        raise ProjectError(404, "no_review", "No changes from that run wait for review.")
    base = git(directory, "rev-parse", f"{ref}^").strip()
    status = {}
    for line in git(directory, "diff", "--no-renames", "--name-status", base, ref).splitlines():
        kind, _, path = line.partition("\t")
        status[path] = {"A": "added", "D": "deleted"}.get(kind[:1], "changed")
    counts = {}
    for line in git(directory, "diff", "--no-renames", "--numstat", base, ref).splitlines():
        added, removed, path = ([*line.split("\t"), "", "", ""])[:3]
        counts[path] = (None if added == "-" else int(added), None if removed == "-" else int(removed))
    links = {line.split("\t", 1)[1] for line in git(directory, "ls-tree", "-r", ref).splitlines()
             if line.startswith("120000")}
    mine = set(git(directory, "diff", "--no-renames", "--name-only", base, "HEAD").splitlines())
    files = [{"path": path, "status": kind, "added": counts.get(path, (None, None))[0],
              "removed": counts.get(path, (None, None))[1], "clash": path in mine, "link": path in links}
             for path, kind in sorted(status.items())]
    return base, files


def review_paths(directory: Path, run_id: str) -> set[str]:
    try:
        return {f["path"] for f in _changes(directory, run_id)[1]}
    except ProjectError:
        return set()


def review(root: Path, user: str, project: str, raw_run: Any) -> dict[str, Any]:
    directory = project_dir(root, user, project)
    run_id = _run_id(raw_run)
    base, files = _changes(directory, run_id)
    return {"run": run_id, "base": base, "files": files, "tests": load_tests(directory, run_id),
            "acceptance": load_acceptance(directory, run_id), "checks": load_checks(directory, run_id),
            "review": load_review(directory, run_id)}


# ---------------------------------------------------------------- the run's tests, run again for its review
# The runner runs a finished run's pytest tests once more, in a sandbox, on a copy of what it left; the
# result rides with the review so the user sees it before accepting. Kept in .git, never a project file.
_SUMMARY = re.compile(r"^(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\s+(\S+)")
_REQUIREMENT = re.compile(r"^\W*R(\d+)\W+(.+)$")
_TEST_REQ = re.compile(r"test_r(\d+)(?:_|$)", re.IGNORECASE)
_SKIPPED = re.compile(r"^SKIPPED\s+\[\d+\]\s+(\S+?:\d+):\s*(.*)$")
_REQ_IN_TEXT = re.compile(r"\bR(\d+)\b")


def has_tests(workspace: Path) -> bool:
    """A Python test file anywhere outside .git and the dependency folders."""
    for path in workspace.rglob("*.py"):
        parts = path.relative_to(workspace).parts
        if ".git" in parts or SKIP_DIRS.intersection(parts):
            continue
        if path.name.startswith("test_") or path.name.endswith("_test.py"):
            return True
    return False


def parse_pytest(output: str, exit_code: int, spec: str = "") -> dict[str, Any]:
    """``pytest -rA`` output -> each test's outcome and the SPEC.md requirement its name points at
    (``test_r2_...`` -> R2), plus the requirements no test names."""
    requirements = {}
    for line in spec.splitlines():
        found = _REQUIREMENT.match(line.strip())
        if found and int(found[1]) not in requirements:
            requirements[int(found[1])] = found[2].strip().strip("*").strip()[:200]
    tests, seen = [], set()
    for line in output.splitlines():
        skip = _SKIPPED.match(line.strip())  # "SKIPPED [1] path:line: reason": the place names it, the reason says why
        found = (skip and ("", "SKIPPED", skip[1])) or _SUMMARY.match(line.strip())
        if not found or found[2] in seen:
            continue
        seen.add(found[2])
        number = (_REQ_IN_TEXT if skip else _TEST_REQ).search(skip[2] if skip else found[2].rsplit("::", 1)[-1])
        req = int(number[1]) if number else None
        tests.append({"name": found[2][:300], "outcome": found[1].lower(), **({"reason": skip[2][:300]} if skip else {}),
                      "requirement": f"R{req}" if req else None, "requirement_text": requirements.get(req, "")})
    counts = {k: sum(t["outcome"] == k for t in tests) for k in ("passed", "failed", "error", "skipped")}
    named = {t["requirement"] for t in tests}
    untested = [{"requirement": f"R{n}", "text": text} for n, text in sorted(requirements.items()) if f"R{n}" not in named]
    # exit 5: pytest found no tests; any other non-zero with nothing parsed is a crash (import error, timeout)
    status = "passed" if exit_code == 0 else "none" if exit_code == 5 else "failed" if tests else "error"
    return {"status": status, "counts": counts, "tests": tests[:200], "untested": untested,
            "output": "" if status == "passed" else output[-3000:]}


def _tests_file(directory: Path, run_id: str) -> Path:
    return directory / ".git" / "decode-tests" / f"{run_id}.json"


def save_tests(directory: Path, run_id: str, result: dict[str, Any]) -> None:
    target = _tests_file(directory, _run_id(run_id))
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(result), encoding="utf-8")


def load_tests(directory: Path, run_id: str) -> dict[str, Any] | None:
    try:
        return json.loads(_tests_file(directory, run_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------- the independent checks (docs/build-acceptance-tests-plan.md)
# After an open build, a test writer that never sees the code writes tests/acceptance/ from SPEC.md and openapi.yaml,
# with the live bank as the answer key. The runner owns those files: it puts its copy back before every test run.
ACCEPTANCE_DIR = "tests/acceptance"
ACCEPTANCE_HELPER = "bankcheck.py"
ACCEPTANCE_SUMS = "checks.sha256"  # what the runner put there: check.py flags only a file that differs from it
_STEERING = Path(__file__).resolve().parents[2] / "steering"
WRITER_INPUTS = ("SPEC.md", "openapi.yaml")  # all the writer sees of the build
_MAX_ACCEPTANCE_FILES, _MAX_ACCEPTANCE_BYTES = 10, 200_000


def is_open_build(workspace: Path) -> bool:
    return (workspace / "SPEC.md").is_file()


def writer_copy(workspace: Path, target: Path) -> None:
    """The test writer's whole view of the build: SPEC.md, openapi.yaml and the project's own rules (steering/*.md)."""
    target.mkdir(parents=True, exist_ok=True)
    steering = workspace / "steering"
    rules = sorted(steering.glob("*.md")) if steering.is_dir() and not steering.is_symlink() else []
    for source in [workspace / name for name in WRITER_INPUTS] + rules:
        if source.is_file() and not source.is_symlink():
            (target / source.relative_to(workspace)).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target / source.relative_to(workspace))


def take_acceptance(writer: Path, workspace: Path) -> list[str]:
    """Move the writer's tests into the build as tests/acceptance/ (the old checks go), with the helper beside them.

    Only regular .py files directly in the writer's tests/acceptance/, within the caps: nothing else it wrote."""
    found = writer / ACCEPTANCE_DIR
    picked, total = [], 0
    if found.is_dir() and not found.is_symlink():
        for path in sorted(found.iterdir()):
            info = path.lstat()
            if (not stat.S_ISREG(info.st_mode) or path.suffix != ".py" or path.name == ACCEPTANCE_HELPER
                    or len(picked) >= _MAX_ACCEPTANCE_FILES or total + info.st_size > _MAX_ACCEPTANCE_BYTES):
                continue
            picked.append(path)
            total += info.st_size
    if not any(p.name.startswith("test_") for p in picked):
        return []
    target = workspace / ACCEPTANCE_DIR
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    for path in picked:
        shutil.copyfile(path, target / path.name)
    shutil.copyfile(_STEERING / ACCEPTANCE_HELPER, target / ACCEPTANCE_HELPER)
    names = [p.name for p in picked] + [ACCEPTANCE_HELPER]
    (target / ACCEPTANCE_SUMS).write_text(
        "".join(f"{hashlib.sha256((target / n).read_bytes()).hexdigest()}  {n}\n" for n in names), encoding="utf-8")
    return [f"{ACCEPTANCE_DIR}/{n}" for n in [*names, ACCEPTANCE_SUMS]]


def restore_acceptance(workspace: Path, start: str) -> None:
    """A project run's tests/acceptance/ as it was when the run started: the build agent's edits there are undone."""
    target = workspace / ACCEPTANCE_DIR
    shutil.rmtree(target, ignore_errors=True)
    if start and git(workspace, "ls-tree", "-d", start, ACCEPTANCE_DIR, check=False).strip():
        git(workspace, "checkout", "--quiet", start, "--", ACCEPTANCE_DIR)
        git(workspace, "reset", "--quiet", "--", ACCEPTANCE_DIR)  # back in the files, not staged


def has_acceptance(workspace: Path) -> bool:
    target = workspace / ACCEPTANCE_DIR
    return target.is_dir() and any(p.name.startswith("test_") and p.suffix == ".py" for p in target.iterdir())


def acceptance_task(task: str) -> str:
    """The test writer's whole brief. It sees the task, SPEC.md and openapi.yaml, never the code."""
    asked = task.split(_TASK_START, 1)[-1].strip()
    if FOLLOW_UP_NOTE in task:  # the backend's note on the run before carries the builder's own report: never the writer's
        asked = "A change to an earlier build. SPEC.md holds its requirements as they stand now."
    return (
        "You are the independent test writer. Another agent built an app for the task below; you will never see "
        "its code, its tests or its answer, and that is the point: your tests check what the task and the "
        "requirements say, so a shared mistake cannot pass. /workspace holds only SPEC.md and openapi.yaml (when "
        "the app has routes), and the project's own rules in /workspace/steering/ when it has any: they win where they "
        "differ from the house's. Read them, then /steering/bank-checks.md (the house's banking checks), "
        "/steering/product.md (the bank's rules: what it says about data, codes, balances and amounts is what the app "
        "must show; its rules on writing code and sending writes are the builder's) and /steering/bankcheck.py (the "
        "helper your tests import).\n"
        "- You have 25 model turns and 7 minutes; a run that ends with no test file leaves the build unchecked. "
        "Write the file early and improve it.\n"
        "Write tests/acceptance/test_acceptance.py with pytest, and nothing else:\n"
        "- One test per requirement line of SPEC.md (R1, R2, ...), named test_r<number>_<what> with the R line in "
        "its assert message. Then one test per bank check that applies to this app, named test_bank_<number>_<what>.\n"
        "- Start with `from bankcheck import api, bank, all_rows, assert_error, money, open_page, seen, page_text`. Call the app only through "
        "api(), by the routes and fields openapi.yaml names, and compare with what bank() answers for the same "
        "question in the same test: the same records, every amount to the cent with its currency, the flagged rows "
        "exactly those that meet the rule. Never compare with numbers you wrote down: the bank's data changes.\n"
        "- Find records with GET calls (a list, a search), never by an id you invented. The house's example customer "
        "146020 is a real one to start from. Before you finish, run with curl every call your tests use to find "
        "records and see it return rows: a check that skips because your own search found nothing is your bug.\n"
        "- Your curl calls and the test run share 300 bank calls, and a refused call fails a check. Start from a few "
        "known records and never loop over the bank's whole customer or account list.\n"
        "- For what the officer sees, open the page with open_page() and use it as they would: you never see its "
        "code, so find fields and buttons by role and visible name (page.get_by_role(\"textbox\").first.fill(...), "
        "page.get_by_role(\"button\", name=re.compile(\"search\", re.I)).click()), then read seen(page), the text "
        "on screen once the app's calls finish. page_text() is the page's code: use it only for what the code holds "
        "(a link, a label), never the HTML alone.\n"
        "- A check passes on a value the bank gave appearing on screen or in the app's answer (an amount to the cent, "
        "an account number), never on a word alone: a sentence the page always shows proves nothing.\n"
        "- Only reads. A route that changes data is tested for its input checks (a bad body gets the house error, "
        "assert_error) and never with a valid write: here every write is refused.\n"
        "- When a requirement is unclear, test the reading a banker would expect and say so in a comment above the "
        "test; never skip it. When the bank cannot answer a check (an operation that fails, data that is not "
        "there), call pytest.skip with the reason, so it shows as could not check, not as a failure.\n"
        "- You cannot run the app here. Call the bank with bank() or curl to learn its answers and field names, "
        "and check that your file imports and is valid Python with python -m py_compile.\n"
        "Finish with one line: how many tests you wrote, for which R lines and bank checks.\n\nTask: " + asked)


def _acceptance_file(directory: Path, run_id: str) -> Path:
    return directory / ".git" / "decode-acceptance" / f"{run_id}.json"


def save_acceptance(directory: Path, run_id: str, result: dict[str, Any]) -> None:
    target = _acceptance_file(directory, _run_id(run_id))
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(result), encoding="utf-8")


def load_acceptance(directory: Path, run_id: str) -> dict[str, Any] | None:
    try:
        return json.loads(_acceptance_file(directory, run_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------- the house rules a text check can see
# steering/check.py: the agent runs it in the sandbox before it finishes, and the runner runs the same file on the
# files a run changed; the misses ride with the review, as the tests do.
_CHECK = Path(__file__).resolve().parents[2] / "steering" / "check.py"


def _check_module() -> Any:
    spec = importlib.util.spec_from_file_location("house_check", _CHECK)
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def house_check(workspace: Path, paths: list[str]) -> dict[str, Any]:
    return {"misses": _check_module().check(workspace, paths)}


def house_check_agents_md(workspace: Path, paths: list[str]) -> list[dict[str, Any]]:
    return _check_module().agents_md(workspace, paths)


def _checks_file(directory: Path, run_id: str) -> Path:
    return directory / ".git" / "decode-checks" / f"{run_id}.json"


def save_checks(directory: Path, run_id: str, result: dict[str, Any]) -> None:
    target = _checks_file(directory, _run_id(run_id))
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(result), encoding="utf-8")


def load_checks(directory: Path, run_id: str) -> dict[str, Any] | None:
    try:
        return json.loads(_checks_file(directory, run_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------- pipelines and releases (docs/ci-pipeline-plan.md)
# The runner runs act on a commit; this part keeps the rules for the pipeline file, the results and the releases.
# Both live in .git, never as project files.
PIPELINE_FILE = ".ci/pipeline.yml"
KEEP_RELEASES = 3
_NOT_IN_PIPELINE = re.compile(r"^[ \t-]*(uses|container|services|options)\s*:", re.MULTILINE)
_RUN_STEP = re.compile(r"^[ \t-]*run\s*:", re.MULTILINE)


def pipeline_problem(text: str) -> str | None:
    """Why act must not run this pipeline file, or ``None``. Only ``run:`` steps in the sandbox image:
    ``uses:`` would download code, ``container:``/``services:``/``options:`` would pick other images or flags."""
    found = _NOT_IN_PIPELINE.search(text)
    if found:
        return f'"{found[1]}:" is not allowed in {PIPELINE_FILE}: a pipeline only runs commands (run:) in the sandbox image.'
    if not _RUN_STEP.search(text):
        return f"{PIPELINE_FILE} has no run: steps."
    return None


# ---------------------------------------------------------------- the independent review
# After a run, a second agent on a stronger model reads the change cold: the task, the change and the
# test results, never the builder's conversation. Its findings ride with the review; it changes nothing.
_REVIEW_JSON = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)
_TASK_START = "\n\nTask: "  # cookbook-api puts its project note before the visitor's task
FOLLOW_UP_NOTE = "This task follows on from your previous run"  # cookbook-api's note on a follow-up (backend/build_routes.py)


# What every review looks for in the code, whatever the task (docs/build-acceptance-tests-plan.md, part D).
SECURITY_CHECKS = (
    "every SQL statement is parameterised, no text joined into SQL; "
    "no secret, token or full account number in code, logs or answers (an account number shows its last 4 digits); "
    "a route that changes data checks who may do it when the task names roles; "
    "no HTML built from bank or user text without escaping; "
    "no call to any host but the bank's address in bank.py")


def review_task(task: str, tests: dict[str, Any] | None, acceptance: dict[str, Any] | None = None) -> str:
    """The reviewer's whole brief: what was asked, and how to judge and report the change."""
    asked = task.split(_TASK_START, 1)[-1].strip()
    counts = (tests or {}).get("counts") or {}
    ran = (f"The runner ran the project's tests after the change: {counts.get('passed', 0)} passed, "
           f"{counts.get('failed', 0) + counts.get('error', 0)} failed." if tests else "The change has no tests the runner could run.")
    if acceptance and acceptance.get("tests"):
        bad = [t["name"] for t in acceptance["tests"] if t.get("outcome") in ("failed", "error")]
        ran += (f" Independent checks, written from SPEC.md without seeing the code and run against the live bank "
                f"(tests/acceptance/): {len(acceptance['tests']) - len(bad)} of {len(acceptance['tests'])} passed."
                + (f" Failed: {', '.join(bad[:10])}. Judge each: a real failure is a must_fix; a check that misread "
                   "SPEC.md is worth_a_look." if bad else ""))
    return (
        "You are an independent reviewer. Another agent changed this project for the task below; you have not "
        "seen its work or its reasons, so judge the change fresh. You review, you do not fix: anything you edit "
        "is thrown away. /workspace holds the project with the change as its last commit: git show --stat HEAD "
        "and git diff HEAD~1 show it. Read the house rules (cat /steering/*.md, and the project's own steering/ "
        "if it has one), then AGENTS.md and SPEC.md where they exist, and the code around the change. "
        f"{ran} You may run them (python -m pytest -q); there is no network here, so a test that calls the bank "
        "fails for that reason alone, which is not a finding.\n"
        "Check, in order: does the change do everything the task asks; is it correct (edge cases, errors, "
        "numbers, money); is it safe (no bank change without the user's approval, and these security "
        f"checks: {SECURITY_CHECKS}; label such a finding with \"security\": true); does each requirement have a test that would fail if the code were wrong; does it keep the "
        "house rules. Report only real problems you can point at a file and line. must_fix: wrong behaviour, a "
        "security hole, a broken house rule or a requirement not met. worth_a_look: anything else worth the "
        "user's time. No style comments. Write for a business user, in plain words.\n"
        'End your answer with one json block: ```json {"verdict": "one sentence for the user", "findings": '
        '[{"severity": "must_fix", "security": false, "file": "app.py", "line": 12, "problem": "what is wrong", '
        '"fix": "what to change"}]} ``` with an empty findings list when there is nothing to report.\n\nTask: ' + asked)


def parse_review(answer: str) -> dict[str, Any]:
    """The reviewer's answer -> its verdict and findings (its plain answer when it wrote no json block)."""
    blocks = _REVIEW_JSON.findall(answer)
    try:
        data = json.loads(blocks[-1]) if blocks else None
    except ValueError:
        data = None
    if not isinstance(data, dict):
        return {"status": "done", "verdict": "", "findings": [], "text": answer.strip()[-3000:]}
    findings = []
    for f in data.get("findings") or []:
        if isinstance(f, dict):
            line = f.get("line")
            findings.append({"severity": "must_fix" if f.get("severity") == "must_fix" else "worth_a_look",
                             "security": f.get("security") is True,
                             "file": str(f.get("file") or "")[:300],
                             "line": line if isinstance(line, int) and line > 0 else None,
                             "problem": str(f.get("problem") or "")[:1000], "fix": str(f.get("fix") or "")[:1000]})
    return {"status": "done", "verdict": str(data.get("verdict") or "")[:500], "findings": findings[:30], "text": ""}


def _review_file(directory: Path, run_id: str) -> Path:
    return directory / ".git" / "decode-reviews" / f"{run_id}.json"


def save_review(directory: Path, run_id: str, result: dict[str, Any]) -> None:
    target = _review_file(directory, _run_id(run_id))
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(result), encoding="utf-8")


def load_review(directory: Path, run_id: str) -> dict[str, Any] | None:
    try:
        return json.loads(_review_file(directory, run_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def clone_for_review(directory: Path, workspace: Path, run_id: str) -> None:
    """A throwaway copy of the project with the run's change checked out as its last commit."""
    with _lock(directory):
        git(directory.parent, "clone", "--quiet", "--local", "--no-hardlinks", "--no-checkout", str(directory), str(workspace))
        git(workspace, "fetch", "--quiet", "--no-tags", "origin", f"refs/review/{_run_id(run_id)}")
    git(workspace, "checkout", "--quiet", "--detach", "FETCH_HEAD")


# ---------------------------------------------------------------- AGENTS.md, kept current after each accepted change
# The runner starts a small model run on the accepted commit; it rewrites AGENTS.md (run, tests, layout,
# conventions, gotchas, recent changes), checks it with steering/check.py --agents-md, and the runner commits it.
_FAILED = re.compile(r"Exit code: [1-9]|Traceback|\bFAILED\b|\bError\b")


def run_trips(events_path: Path, most: int = 8) -> list[str]:
    """What tripped a run, from its step log: the last failed steps, each its command and the start of the output."""
    calls: dict[str, str] = {}
    trips: list[str] = []
    for line in _read_text(events_path).splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") == "tool_call":
            calls[event.get("id", "")] = f"{event.get('tool')} {str(event.get('args', ''))[:200]}"
        elif event.get("type") == "tool_result" and (event.get("ok") is False or _FAILED.search(str(event.get("output", "")))):
            output = " ".join(str(event.get("output", "")).split())[:300]
            trips.append(f"- {calls.get(event.get('id', ''), event.get('tool'))} -> {output}")
    return trips[-most:]


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def accepted_paths(directory: Path, commit: str) -> list[str]:
    """The files an accept commit added or changed."""
    return sorted(git(directory, "diff", "--no-renames", "--diff-filter=d", "--name-only", f"{commit}^", commit).splitlines())


def agents_md_task(project: str, run_id: str, task: str, answer: str, trips: list[str], paths: list[str]) -> str:
    task = task.split(_TASK_START, 1)[-1]  # the visitor's own words, not cookbook-api's project note
    return (
        f"You keep the AGENTS.md of the project {project} current: the notes the next agent run reads first. "
        f"A change from run {run_id[:8]} was just accepted; `git show HEAD` shows it and `git log` the ones before. "
        "Read AGENTS.md if it exists, preview.json, and the files the change touched. Then write AGENTS.md with the "
        "write tool, at most 60 lines of plain English, with these parts in this order:\n"
        f"# {project}\n"
        "## Run: how to start the app (the command and port in preview.json) and any environment variables.\n"
        "## Tests: the command, and how the bank is stubbed.\n"
        "## Layout: each file or folder and what lives there. Name every code file, or its folder.\n"
        "## Conventions: the patterns the code follows that the next change must copy.\n"
        "## Gotchas: what tripped a run and how it was solved, at most 10, newest first. Keep older ones that are "
        "still true.\n"
        f"## Recent changes: one line per accepted change, newest first, at most 10: \"{time.strftime('%Y-%m-%d')} "
        f"run {run_id[:8]}: what changed\".\n"
        "Keep what is still true, drop what is not, and name only files that exist. Change no other file, run "
        "nothing but the check, and call no bank. Then run "
        f"`python /steering/check.py --agents-md AGENTS.md {' '.join(paths)}` and fix AGENTS.md until it prints no "
        "misses. Answer with one line: what you changed in AGENTS.md.\n\n"
        f"The task of that run:\n{task[:2000]}\n\nWhat the run answered:\n{answer[-2000:] or '(nothing)'}\n\n"
        f"What tripped it (failed steps, for Gotchas):\n{chr(10).join(trips) or '(nothing)'}\n"
    )


def clone_at(directory: Path, workspace: Path, commit: str) -> None:
    """A throwaway copy of the project with ``commit`` checked out."""
    with _lock(directory):
        git(directory.parent, "clone", "--quiet", "--local", "--no-hardlinks", "--no-checkout", str(directory), str(workspace))
    git(workspace, "checkout", "--quiet", "--detach", commit)


def save_agents_md(directory: Path, base: str, workspace: Path, run_id: str, note: str) -> str | None:
    """Commit the AGENTS.md the update wrote; ``None`` when it wrote nothing new, or AGENTS.md changed meanwhile."""
    new = (workspace / "AGENTS.md").read_bytes() if (workspace / "AGENTS.md").is_file() else None
    if new is None or new == _blob(directory, f"{base}:AGENTS.md") or len(new) > 100_000:
        return None
    with _lock(directory):
        if _blob(directory, f"{base}:AGENTS.md") != _blob(directory, "HEAD:AGENTS.md"):  # the user changed it: theirs wins
            return None
        (directory / "AGENTS.md").write_bytes(new)
        git(directory, "add", "--", "AGENTS.md")
        git(directory, "commit", "--quiet", "-m", f"Update AGENTS.md after run {run_id[:8]}{note}", "--", "AGENTS.md",
            author=AGENT)
        return git(directory, "rev-parse", "HEAD").strip()


def drop_review(directory: Path, run_id: str) -> None:
    """Close a review without taking anything (a fix run's change replaced it)."""
    with _lock(directory):
        git(directory, "update-ref", "-d", f"refs/review/{run_id}", check=False)
    _drop_results(directory, run_id)


def _drop_results(directory: Path, run_id: str) -> None:
    """What the runner kept for a review: its tests, the independent checks, the house-rule checks and the review."""
    for file in (_tests_file(directory, run_id), _acceptance_file(directory, run_id), _checks_file(directory, run_id),
                 _review_file(directory, run_id)):
        file.unlink(missing_ok=True)


def _act_time(entry: dict[str, Any]) -> float | None:
    """An ``act --json`` line's time in seconds (it writes nanoseconds, Python reads up to micro)."""
    try:
        return datetime.fromisoformat(re.sub(r"(\.\d{6})\d+", r"\1", str(entry["time"])).replace("Z", "+00:00")).timestamp()
    except (KeyError, ValueError):
        return None


def parse_act(output: str, exit_code: int) -> dict[str, Any]:
    """``act --json`` output -> each step's outcome, time and log, and the lines outside any step."""
    steps: list[dict[str, Any]] = []
    log: list[str] = []
    current: dict[str, dict[str, Any]] = {}  # job -> the step it is running
    for line in output.splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            entry = None
        if not isinstance(entry, dict):
            log.append(line)
            continue
        job, message = str(entry.get("job", ""))[:100], str(entry.get("msg", "")).rstrip()
        name = str(entry.get("step", ""))[:200]
        if name and entry.get("stage") == "Main" and current.get(job, {}).get("step") != name:
            current[job] = {"job": job, "step": name, "lines": [], "from": _act_time(entry)}
        step = current.get(job)
        if message:
            if step:
                step["lines"].append(message)
            else:
                log.append(f"[{job}] {message}" if job else message)
        if "stepResult" in entry and entry.get("stage") == "Main" and step:
            began, ended = step.pop("from"), _act_time(entry)
            step.update(ok=entry["stepResult"] == "success", result=str(entry["stepResult"])[:20],
                        seconds=round(ended - began, 1) if began and ended else None,
                        log="\n".join(step.pop("lines"))[-4000:])
            steps.append(step)
            del current[job]
    status = "passed" if exit_code == 0 else "failed" if steps else "error"
    return {"status": status, "steps": steps[:100], "output": "\n".join(log)[-6000:]}


def _pipeline_file(directory: Path, commit: str) -> Path:
    return directory / ".git" / "decode-pipelines" / f"{commit}.json"


def save_pipeline(directory: Path, commit: str, result: dict[str, Any]) -> None:
    target = _pipeline_file(directory, _commit_id(commit))
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(result), encoding="utf-8")


def load_pipeline(directory: Path, commit: str) -> dict[str, Any] | None:
    try:
        found = json.loads(_pipeline_file(directory, commit).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if found.get("status") == "running" and time.time() - found.get("started", 0) > 900:  # the runner restarted
        found = {**found, "status": "error", "steps": [], "output": "The pipeline stopped when the sandbox host restarted."}
    return found


def pipeline_at(directory: Path, commit: str) -> str:
    """The commit's full id, once its pipeline file is there and allowed (else ProjectError)."""
    sha = git(directory, "rev-parse", "--verify", "--quiet", f"{_commit_id(commit)}^{{commit}}", check=False).strip()
    if not sha:
        raise ProjectError(404, "no_commit", "There is no such commit in this project.")
    text = git(directory, "show", f"{sha}:{PIPELINE_FILE}", check=False)
    if not text:
        raise ProjectError(404, "no_pipeline", f"This commit has no {PIPELINE_FILE}.")
    problem = pipeline_problem(text)
    if git(directory, "ls-tree", "--name-only", sha, ".actrc", check=False).strip():
        problem = "Remove .actrc: act would read its own settings from it."  # e.g. --privileged
    if problem:
        raise ProjectError(422, "bad_pipeline", problem)
    return sha


def _releases(directory: Path) -> Path:
    return directory / ".git" / "decode-releases"


def make_release(directory: Path, commit: str, result: dict[str, Any]) -> str:
    """Pack a green commit as a zip with RELEASE.md; keep the newest few. Returns the release's name."""
    folder = _releases(directory)
    folder.mkdir(exist_ok=True)
    name = f"release-{commit[:12]}.zip"
    git(directory, "archive", "--format=zip", "-o", str(folder / name), commit)
    when = git(directory, "show", "-s", "--format=%cI", commit).strip()
    passed = sum(s["ok"] for s in result.get("steps", []))
    with zipfile.ZipFile(folder / name, "a") as archive:
        archive.writestr("RELEASE.md", f"# Release {commit[:12]}\n\n- Commit: {commit}\n- Committed: {when}\n"
                                       f"- Pipeline: passed, {passed} step(s)\n")
    for old in sorted(folder.glob("release-*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)[KEEP_RELEASES:]:
        old.unlink(missing_ok=True)
    return name


def release(root: Path, user: str, project: str, raw_commit: Any) -> dict[str, Any]:
    directory = project_dir(root, user, project)
    found = load_pipeline(directory, _commit_id(raw_commit)) or {}
    path = _releases(directory) / str(found.get("release") or "-")
    if not path.is_file():
        raise ProjectError(404, "no_release", "There is no release for this commit (only the last few are kept).")
    return {"name": f"{project}-{raw_commit[:12]}.zip", "zip_b64": base64.b64encode(path.read_bytes()).decode()}


def review_diff(root: Path, user: str, project: str, raw_run: Any, raw_path: Any) -> dict[str, Any]:
    directory = project_dir(root, user, project)
    run_id, path = _run_id(raw_run), clean_path(raw_path)
    base, files = _changes(directory, run_id)
    entry = next((f for f in files if f["path"] == path), None)
    if entry is None:
        raise ProjectError(404, "no_file", f"That run did not change {path}.")

    def text(data: bytes | None) -> str | None:
        return data.decode() if data is not None and _is_text(data) else None

    before, agent = _blob(directory, f"{base}:{path}"), _blob(directory, f"refs/review/{run_id}:{path}")
    out = {**entry, "before": text(before), "agent": text(agent),
           "binary": any(d is not None and not _is_text(d) for d in (before, agent))}
    if entry["clash"]:
        out["mine"] = text(_on_disk(directory, path).read_bytes()) if _on_disk(directory, path).is_file() else None
    return out


def decide(root: Path, user: str, project: str, body: dict[str, Any]) -> dict[str, Any]:
    """Accept some files of a run (the rest are rejected), then close its review."""
    directory = project_dir(root, user, project)
    run_id = _run_id(body.get("run"))
    accept, resolved = body.get("accept", []), body.get("resolved") or {}
    if not isinstance(accept, list) or not isinstance(resolved, dict):
        raise ProjectError(400, "bad_review", "Send accept as a list of paths and resolved as {path: content}.")
    _, files = _changes(directory, run_id)
    by_path = {f["path"]: f for f in files}
    accept = [clean_path(p) for p in accept]
    for path in accept:
        entry = by_path.get(path)
        if entry is None:
            raise ProjectError(400, "bad_review", f"That run did not change {path}.")
        if entry["link"]:
            raise ProjectError(400, "bad_review", f"{path} is a link; links are not taken into a project.")
        if entry["clash"] and not isinstance(resolved.get(path), str):
            raise ProjectError(409, "needs_choice", f"You also changed {path}; choose a version first.")
    agent_sizes = {}  # path -> size in the run's version, so accepting keeps to the same limits as saving
    for line in git(directory, "ls-tree", "-r", "--long", f"refs/review/{run_id}").splitlines():
        meta, _, path = line.partition("\t")
        size = ([*meta.split(), "", "", "", ""])[3]
        agent_sizes[path] = int(size) if size.isdigit() else 0
    with _lock(directory):
        existing = {p.relative_to(directory).as_posix(): p.lstat().st_size for p in _files(directory)}
        new_sizes = {}
        for path in accept:
            if isinstance(resolved.get(path), str):
                new_sizes[path] = len(resolved[path].encode())
            elif by_path[path]["status"] != "deleted":
                new_sizes[path] = agent_sizes.get(path, 0)
            if new_sizes.get(path, 0) > MAX_FILE_BYTES:
                raise ProjectError(413, "file_too_big", f"{path} is over 20 MB.")
        gone = sum(1 for p in accept if p not in new_sizes and p in existing)
        if len(existing) - gone + sum(1 for p in new_sizes if p not in existing) > MAX_FILES:
            raise ProjectError(413, "too_many_files", "A project holds at most 2,000 files.")
        _check_room(root, user, sum(new_sizes.values()) - sum(existing.get(p, 0) for p in accept))
        for path in accept:
            target = _on_disk(directory, path)
            if isinstance(resolved.get(path), str):
                data: bytes | None = resolved[path].encode()
            elif by_path[path]["status"] == "deleted":
                data = None
            else:
                data = _blob(directory, f"refs/review/{run_id}:{path}")
            if data is None:
                if target.is_file():
                    target.unlink()
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        names = ", ".join(accept[:3]) + (" and more" if len(accept) > 3 else "")
        commit = commit_all(directory, f"Accept run {run_id}: {names}", user) if accept else None
        sha = git(directory, "rev-parse", f"refs/review/{run_id}").strip()
        git(directory, "update-ref", f"refs/runs/{run_id}", sha)
        git(directory, "update-ref", "-d", f"refs/review/{run_id}")
        _drop_results(directory, run_id)
        _prune_run_refs(directory)
    return {"run": run_id, "accepted": accept, "rejected": sorted(set(by_path) - set(accept)), "commit": commit}


def _prune_run_refs(directory: Path) -> None:
    cutoff = time.time() - KEEP_RUN_REFS_S
    out = git(directory, "for-each-ref", "--format=%(refname) %(committerdate:unix)", "refs/runs/", check=False)
    for line in out.splitlines():
        ref, _, when = line.partition(" ")
        if when.isdigit() and int(when) < cutoff:
            git(directory, "update-ref", "-d", ref, check=False)


# ---------------------------------------------------------------- Python errors (§6)

CHECK_CONFIG = {"pyproject.toml", "ty.toml"}
MAX_CHECK_BYTES = 50_000_000  # past it, the file is checked on its own
_TY_LINE = re.compile(r"^(?P<path>[^:\n]+):(?P<line>\d+):(?P<col>\d+): (?P<sev>error|warning|info)\[(?P<rule>[\w-]+)\] (?P<msg>.*)$")


def parse_ty(output: str) -> list[dict[str, Any]]:
    problems = []
    for line in output.splitlines():
        found = _TY_LINE.match(line.strip())
        if found:
            problems.append({"path": found["path"], "line": int(found["line"]), "column": int(found["col"]),
                             "severity": found["sev"], "rule": found["rule"], "message": found["msg"][:500]})
    return problems[:200]


def check_copy(directory: Path, scratch: Path, path: str, content: bytes) -> Path:
    """``scratch`` filled with ``main`` and ``path`` swapped for ``content``: what a check runs on."""
    import tarfile

    wanted, total = [], 0  # only what ty reads, not the whole project (it can be 1 GB)
    for line in git(directory, "ls-tree", "-r", "--long", "HEAD", check=False).splitlines():
        meta, _, name = line.partition("\t")
        size = ([*meta.split(), "", "", "", ""])[3]
        if size.isdigit() and (name.endswith((".py", ".pyi")) or name.rsplit("/", 1)[-1] in CHECK_CONFIG):
            total += int(size)
            wanted.append(name)
    if wanted and total <= MAX_CHECK_BYTES:
        archive = subprocess.run(["git", "archive", "--format=tar", "HEAD", "--", *wanted], cwd=directory,
                                 env={**os.environ, "GIT_LITERAL_PATHSPECS": "1"}, capture_output=True, timeout=60)
        if archive.returncode == 0 and archive.stdout:
            with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
                tar.extractall(scratch, filter="data")
    scratch.mkdir(parents=True, exist_ok=True)
    target = scratch / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    return scratch


# ---------------------------------------------------------------- HTTP dispatch (called by the runner)


def handle(method: str, parts: list[str], query: dict[str, str], body: dict[str, Any] | None, root: Path,
           run_files: Callable[[str], tuple[Path, str | None] | None],
           locked: Callable[[str, str], set[str]] = lambda u, p: set(),
           check: Callable[[Path, str, bytes], dict[str, Any]] | None = None,
           running: Callable[[str, str], bool] = lambda u, p: False,
           pipeline: Callable[[Path, str], dict[str, Any]] | None = None,
           accepted: Callable[[Path, str, str], None] | None = None) -> tuple[int, Any]:
    """One ``/projects/<user>[/<project>[/<action>]]`` call; ``(status, JSON body)``.

    ``run_files(run_id)`` gives a finished run's workspace folder and its proxy base (or ``None``).
    ``locked(user, project)`` names the files a run on that project is changing.
    ``running(user, project)``: a run works on it now, so it may not be renamed or deleted.
    ``check(project folder, path, content)`` runs the Python check (the runner owns docker).
    ``pipeline(project folder, commit)`` starts that commit's pipeline (the runner owns act).
    """
    body = body or {}
    try:
        if not parts or len(parts) > 3:
            raise ProjectError(404, "not_found", "No such route.")
        user = check_user(parts[0])
        if len(parts) == 1:
            if method == "GET":
                return 200, {"projects": list_projects(root, user)}
            if method == "POST" and "files" in body:  # a fixture for the build eval (cookbook-api: operator only)
                return 201, create_from_files(root, user, check_name(body.get("name", "")), body["files"])
            if method == "POST":
                found = run_files(str(body.get("run", "")))
                if found is None:
                    raise ProjectError(404, "no_run", "That run is not finished, or its files are gone.")
                source, proxy = found
                bank = str(body.get("bank_root", ""))
                swap = (proxy, bank) if proxy and bank else None
                name = check_name(body.get("name", ""))
                return 201, create_from(root, user, name, source, f"Saved from run {body.get('run')}", swap)
        project = parts[1]
        action = parts[2] if len(parts) == 3 else ""
        held = locked(user, check_name(project)) if method in ("PUT", "DELETE", "POST") else set()
        if (method, action) in (("PATCH", ""), ("DELETE", ""), ("POST", "review")) and running(user, project):
            # the run hands its changes back to this folder by name when it ends (finish_run).
            # ponytail: a run starting in the same instant can still slip past; hold the runner's lock here if that bites.
            raise ProjectError(409, "project_busy", "A run is working on this project; wait for it to finish.")
        routes: dict[tuple[str, str], Callable[[], tuple[int, Any]]] = {
            ("PATCH", ""): lambda: (200, rename(root, user, project, check_name(body.get("name", "")))),
            ("DELETE", ""): lambda: (200, delete(root, user, project)),
            ("GET", "tree"): lambda: (200, {**tree(root, user, project),
                                             "locked": sorted(locked(user, project)),
                                             "review": pending_review(project_dir(root, user, project))}),
            ("GET", "file"): lambda: (200, read_file(root, user, project, query.get("path"))),
            ("PUT", "file"): lambda: (200, _save(root, user, project, query.get("path"), _content(body), held, pipeline)),
            ("DELETE", "file"): lambda: (200, delete_path(root, user, project, query.get("path"), held)),
            ("POST", "folder"): lambda: (201, make_folder(root, user, project, body.get("path"))),
            ("POST", "move"): lambda: (200, move(root, user, project, body.get("from"), body.get("to"), held)),
            ("POST", "upload"): lambda: (200, _upload(root, user, project, body, held)),
            ("GET", "history"): lambda: (200, history(root, user, project, int(query.get("limit", 50)),
                                                       int(query.get("offset", 0)))),
            ("GET", "diff"): lambda: (200, diff(root, user, project, query.get("commit"))),
            ("POST", "restore"): lambda: (200, restore(root, user, project, body, held)),
            ("GET", "search"): lambda: (200, search(root, user, project, query.get("q"),
                                                     query.get("regex") in ("1", "true"))),
            ("GET", "zip"): lambda: (200, {"zip_b64": base64.b64encode(zip_project(root, user, project)).decode()}),
            ("GET", "review"): lambda: (200, review(root, user, project, query.get("run"))),
            ("GET", "review-diff"): lambda: (200, review_diff(root, user, project, query.get("run"), query.get("path"))),
            ("POST", "review"): lambda: (200, _decide(root, user, project, body, pipeline, accepted)),
            ("POST", "pipeline"): lambda: (202, _pipeline(root, user, project, body.get("commit"), pipeline)),
            ("GET", "pipeline"): lambda: (200, _pipeline_result(root, user, project, query.get("commit"))),
            ("GET", "release"): lambda: (200, release(root, user, project, query.get("commit"))),
            ("POST", "check"): lambda: (200, _check(root, user, project, body, check)),
            ("GET", "files"): lambda: (200, preview_files(root, user, project, query.get("run"))),
        }
        route = routes.get((method, action))
        if route is None:
            raise ProjectError(404, "not_found", "No such route.")
        return route()
    except ProjectError as exc:
        return exc.status, {"error": exc.code, "message": exc.message}
    except (ValueError, TypeError):
        return 400, {"error": "bad_request", "message": "The request is not in the expected shape."}


PREVIEW_FILES, PREVIEW_BYTES = 50, 1_000_000  # what the runner's preview takes (runner._valid_seed)
SEED_PATH = re.compile(r"(?:[\w-][\w.-]*/){0,8}[\w-][\w.-]*")  # relative, no hidden names (runner._valid_seed)


def preview_files(root: Path, user: str, project: str, raw_run: Any = None) -> dict[str, Any]:
    """The text files of ``main``, or of a run waiting for review, within the preview's caps."""
    directory = project_dir(root, user, project)
    ref = f"refs/review/{_run_id(raw_run)}" if raw_run else "HEAD"
    if raw_run and git(directory, "rev-parse", "--verify", "--quiet", ref, check=False).strip() == "":
        raise ProjectError(404, "no_review", "No changes from that run wait for review.")
    files, skipped, total = [], 0, 0
    for line in git(directory, "ls-tree", "-r", "--long", ref).splitlines():
        meta, _, path = line.partition("\t")
        mode, _, sha, size = ([*meta.split(), "", "", "", ""])[:4]
        if not SEED_PATH.fullmatch(path) or ".." in path:
            continue  # hidden files such as .gitignore: the runner refuses a preview that holds one
        if mode not in ("100644", "100755") or not size.isdigit():  # links and folders stay out
            skipped += 1
            continue
        if len(files) >= PREVIEW_FILES or total + int(size) > PREVIEW_BYTES:
            skipped += 1
            continue
        data = _blob(directory, sha)
        if data is None or not _is_text(data):
            skipped += 1
            continue
        files.append({"path": path, "content": data.decode()})
        total += len(data)
    return {"files": files, "skipped": skipped}


def _pipeline(root: Path, user: str, project: str, raw_commit: Any,
              start: Callable[[Path, str], dict[str, Any]] | None) -> dict[str, Any]:
    directory = project_dir(root, user, project)
    commit = pipeline_at(directory, raw_commit or git(directory, "rev-parse", "HEAD").strip())
    if start is None:
        raise ProjectError(503, "no_pipelines", "Pipelines do not run on this server.")
    return start(directory, commit)


def _pipeline_result(root: Path, user: str, project: str, raw_commit: Any) -> dict[str, Any]:
    found = load_pipeline(project_dir(root, user, project), _commit_id(raw_commit))
    if found is None:
        raise ProjectError(404, "no_pipeline_run", "No pipeline has run on this commit.")
    return found


def _decide(root: Path, user: str, project: str, body: dict[str, Any],
            start: Callable[[Path, str], dict[str, Any]] | None,
            accepted: Callable[[Path, str, str], None] | None = None) -> dict[str, Any]:
    """Accept a review; a new commit starts the AGENTS.md update, and its pipeline when it has a pipeline file."""
    done = decide(root, user, project, body)
    if done.get("commit") and accepted is not None:
        accepted(project_dir(root, user, project), done["commit"], done["run"])
        done["agents_md"] = "updating"
    _start_after(root, user, project, done, start)
    return done


def _save(root: Path, user: str, project: str, raw_path: Any, content: bytes, held: set[str],
          start: Callable[[Path, str], dict[str, Any]] | None) -> dict[str, Any]:
    """A save in the editor is a commit, so it starts that commit's pipeline too."""
    done = write_files(root, user, project, [(raw_path, content)], f"Edit {raw_path}", held)
    _start_after(root, user, project, done, start)
    return done


def _start_after(root: Path, user: str, project: str, done: dict[str, Any],
                 start: Callable[[Path, str], dict[str, Any]] | None) -> None:
    """Start the pipeline of a new commit; the commit stands whether or not it starts."""
    if done.get("commit") and start is not None:
        try:
            done["pipeline"] = _pipeline(root, user, project, done["commit"], start)
        except ProjectError as exc:  # no pipeline file, a refused one, or the host is busy
            done["pipeline"] = {"status": "not_started", "message": exc.message}


def _check(root: Path, user: str, project: str, body: dict[str, Any],
           check: Callable[[Path, str, bytes], dict[str, Any]] | None) -> dict[str, Any]:
    directory = project_dir(root, user, project)
    path = clean_path(body.get("path"))
    if not path.endswith(".py"):
        raise ProjectError(400, "not_python", "Only .py files are checked.")
    content = _content(body)
    if len(content) > 1_000_000:
        raise ProjectError(413, "file_too_big", "A file to check is at most 1 MB.")
    if check is None:
        raise ProjectError(503, "no_checker", "Python checks are not available here.")
    return check(directory, path, content)


def _upload(root: Path, user: str, project: str, body: dict[str, Any], locked: set[str]) -> dict[str, Any]:
    files = body.get("files")
    if not isinstance(files, list) or not files or len(files) > 200:
        raise ProjectError(400, "bad_upload", "Upload 1 to 200 files at a time.")
    items = []
    for item in files:
        if not isinstance(item, dict):
            raise ProjectError(400, "bad_upload", "Each file is {path, content_b64}.")
        items.append((item.get("path"), _content(item)))
    names = ", ".join(str(p) for p, _ in items[:3]) + (" and more" if len(items) > 3 else "")
    return write_files(root, user, project, items, f"Upload {names}", locked)
