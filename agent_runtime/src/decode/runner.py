"""The Build & run runner on the sandbox host (APICookbook fork F1; docs/decode-fork-plan.md).

A small private HTTP service that cookbook-api calls to run ``decode run`` for a visitor's task.
Each run is its own ``decode run`` subprocess in its own directory (its harness home, so its session
log and Workspace are separate), because decode keeps per-process state (the bash executor memo).

    POST   /runs          {"task", "model"?, "proxy_url"?, "files"?}  → 202 {"id"} · 429 when all slots are busy
           ("files": [{"path", "content"}] written into the new Workspace first: a follow-up run)
    GET    /runs/<id>     → {"id", "status", "exit_code", "answer", "summary", "stderr_tail"}
    GET    /runs/<id>/events?after=N  → {"status", "events": [...from line N], "next"}  (F2b)
    GET    /runs/<id>/files  → {"status", "files": [{"path", "content"}], "skipped"}  (text files the agent
           wrote; empty while the run is still going)
    DELETE /runs/<id>     → stop it (process group killed, its worker container removed)
    POST   /previews      {"files", "command", "port"}  → 201 {"id", "expires_in"} · 429 · 422
           (a built web app, started in a worker with the same isolation as a run's; it lives 10 minutes)
    POST   /previews/<id>/term  {"input_b64"?, "seen", "wait_ms", "cols"?, "rows"?} → {"from", "data_b64", "alive"}
    POST   /previews/<id>/http  {"method", "path", "content_type"?, "body_b64"?}
           → {"status", "content_type", "body_b64"}  (one request to the app, made INSIDE its container
           with ``docker exec``: no port is published and nothing new can reach the sandbox)
    DELETE /previews/<id> → stop it
    GET    /health        → {"ok", "active", "max"}  (no token: a liveness probe)

Every other call needs ``Authorization: Bearer <RUNNER_TOKEN>``. The host firewall also admits only
cookbook-api's address. The Anthropic key lives in this process's env and is inherited by
``decode run``; the worker containers never see it (decode passes them no env but an opt-in git
token, which is unset here).

ponytail: stdlib ``http.server`` + one thread per run. A start past ``RUNNER_MAX_RUNS`` gets 429 and
cookbook-api retries, which is the queue. Live per-step events arrive in F2 with approvals.
"""

from decode.logging import init_logger

init_logger()

import base64  # noqa: E402
import contextlib  # noqa: E402
import hmac  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import shlex  # noqa: E402
import shutil  # noqa: E402
import signal  # noqa: E402
import stat  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import uuid  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402
from pathlib import Path  # noqa: E402
from urllib.parse import parse_qs, unquote, urlsplit  # noqa: E402

from decode import projects  # noqa: E402
from decode.config.settings import settings  # noqa: E402

logger = logging.getLogger(__name__)

MAX_TASK_CHARS = 8000  # the visitor's 4000 plus a follow-up's note on the run before
_STOP_GRACE_S = 5.0
_KEEP_RUN_DIRS_S = 86_400.0
_TAIL_CHARS = 4000
_RUN_PATH = re.compile(r"^/runs/([0-9a-f]{32})$")
_EVENTS_PATH = re.compile(r"^/runs/([0-9a-f]{32})/events(?:\?after=(\d{1,6}))?$")
_MAX_EVENTS_PER_READ = 200
_FILES_PATH = re.compile(r"^/runs/([0-9a-f]{32})/files$")
# ponytail: caps sized for scripts, not projects; a zip of the raw folder when someone needs more.
# One file may use the whole 1 MB: an Angular page's built bundle is over 200 KB, and the preview and the
# build eval take a run's files from this list.
_MAX_FILES, _MAX_FILE_BYTES, _MAX_FILES_BYTES = 50, 1_000_000, 1_000_000
_SKIP_DIRS = {"__pycache__", "node_modules", "venv"}
_SEED_PATH = projects.SEED_PATH  # relative, no hidden names
# A preview: a visitor's built web app, running for a short time so its page can be tried.
_PREVIEW_PATH = re.compile(r"^/previews/([0-9a-f]{32})$")
_PREVIEW_HTTP_PATH = re.compile(r"^/previews/([0-9a-f]{32})/http$")
MAX_PREVIEWS = 2
PREVIEW_TTL_S = 600.0
_PREVIEW_START_WAIT_S = 20.0
# One request to the app. The app may make several slow bank calls for it, and a bank write it makes
# waits up to 120 s at the proxy for the visitor's approval.
_PREVIEW_REQUEST_S = 150
_PREVIEW_TERM_PATH = re.compile(r"^/previews/([0-9a-f]{32})/term$")
_TERM_KEEP = 200_000  # bytes of terminal output kept for a reader that fell behind
_TERM_MAX_INPUT = 10_000
_TERM_MAX_WAIT_S = 25.0
# The shell gets its terminal inside the container, so the runner talks to it over plain pipes. This
# wrapper copies between the pipes and the shell's terminal, and takes one control sequence out of the
# input, TERM_RESIZE, to set the terminal's size (the shell is told, as on any window resize).
# The prompt comes in as TERM_PS1: a non-interactive bash unsets PS1.
_TERM_RESIZE = b"\x1b]resize;%d;%d\x07"  # cols, rows
_TERM_SIZES = (range(20, 501), range(5, 201))  # what a resize may ask for: cols, rows
_TERM_SHELL = r"""
import fcntl, os, pty, re, select, struct, termios
pid, fd = pty.fork()
if pid == 0:
    os.execvp('bash', ['bash', '-c', 'PS1=$TERM_PS1 exec bash --norc -i'])
def size(cols, rows):
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack('HHHH', rows, cols, 0, 0))
size(80, 24)
mark = re.compile(rb'\x1b\]resize;(\d+);(\d+)\x07')
inputs = [0, fd]
while True:
    ready = select.select(inputs, [], [])[0]
    if fd in ready:
        try:
            out = os.read(fd, 65536)
        except OSError:
            break
        if not out:
            break
        os.write(1, out)
    if 0 in ready:
        data = os.read(0, 65536)
        if not data:
            inputs = [fd]  # no more input: show the shell's output until it ends
            continue
        for m in mark.finditer(data):
            size(min(int(m[1]), 500), min(int(m[2]), 200))
        data = mark.sub(b'', data)
        if data:
            os.write(fd, data)
"""
_MAX_PREVIEW_BODY = 1_000_000  # one request or one response
_CHECK_TIMEOUT_S = 30
_TESTS_TIMEOUT_S = 120  # a finished project run's tests, run again for its review
_CHECKS_TIMEOUT_S = 240  # the independent checks call the bank, which can take tens of seconds an answer
_CHECKS = threading.BoundedSemaphore(2)  # Python checks at once, across every user
_QUESTION_OPEN = "question.open"  # in the run's directory, outside its Workspace
_CLOCK_TICK_S = 1.0
_MAX_QUESTION_WAIT_S = 9 * 330  # 6 questions and 3 approval cards, each held up to 5.5 minutes
_PIPELINES = threading.BoundedSemaphore(2)  # pipelines at once, across every user
_REVIEWS = threading.BoundedSemaphore(2)  # independent reviews at once, across every user
_REVIEW_TIMEOUT_S = 600
_WRITER_TIMEOUT_S = 420  # the independent test writer (docs/build-acceptance-tests-plan.md)
_AGENTS_MD_TIMEOUT_S = 300
_PIPELINE_TIMEOUT_S = 300
_PIPELINE_LABELS = ("ubuntu-latest", "ubuntu-24.04", "ubuntu-22.04")  # runs-on values mapped to the sandbox image
_MAX_PROJECT_BODY = 32_000_000  # one project request: a 20 MB file as base64, and room
_PREVIEW_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE"}
_PREVIEW_URL_PATH = re.compile(r"/[\x21-\x7e]{0,2000}")  # starts with "/", printable, no spaces


@dataclass
class Run:
    id: str
    directory: Path
    process: subprocess.Popen[bytes]
    status: str = "running"  # running | completed | failed | timeout | stopped
    exit_code: int | None = None
    stopped: bool = field(default=False, repr=False)
    proxy_url: str = ""  # the run's proxy base, swapped for the bank's when its files become a project
    project: tuple[str, str] | None = None  # (user, project) when the run works on a project's copy
    bank_root: str = ""
    task: str = ""
    fix_of: str = ""  # the run whose change waits for review, which this run fixes and replaces
    phase: str = ""  # "checking" while the independent checks are written and run; "reviewing" during the review
    review_cost: float = 0.0
    check_proxy_url: str = ""  # the checks' read-only proxy: the test writer and the acceptance tests use only this
    start: str = ""  # a project run's first commit: its tests/acceptance/ is put back from here
    acceptance: dict[str, object] | None = None  # the independent checks' result
    check_cost: float = 0.0


@dataclass
class Terminal:
    """A shell in a preview's container. Output is one byte stream with absolute offsets, so a reader
    says how much it has seen and gets the rest."""

    process: subprocess.Popen[bytes] | None = None
    output: bytearray = field(default_factory=bytearray)
    start: int = 0  # the offset of output[0]: older bytes were dropped
    changed: threading.Condition = field(default_factory=threading.Condition)
    size: tuple[int, int] = (80, 24)  # cols, rows: what the shell's terminal was last set to

    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def pump(self, process: subprocess.Popen[bytes]) -> None:
        while chunk := process.stdout.read(4096):  # type: ignore[union-attr]
            with self.changed:
                self.output += chunk
                extra = len(self.output) - _TERM_KEEP
                if extra > 0:
                    del self.output[:extra]
                    self.start += extra
                self.changed.notify_all()
        process.wait()
        for pipe in (process.stdin, process.stdout):
            pipe.close()  # type: ignore[union-attr]
        with self.changed:
            self.changed.notify_all()


@dataclass
class Preview:
    id: str
    directory: Path
    container: str
    port: int | None  # None: no server, only the terminal
    expires: float
    terminal: Terminal = field(default_factory=Terminal)


class Runner:
    """The run table and its lifecycle; the HTTP handler is a thin shell over it."""

    def __init__(self, runs_dir: Path, *, max_runs: int, timeout_s: float, max_requests: int):
        self.runs_dir = runs_dir
        self.max_runs = max_runs
        self.timeout_s = timeout_s
        self.max_requests = max_requests
        self._runs: dict[str, Run] = {}
        self._previews: dict[str, Preview] = {}
        self._lock = threading.Lock()
        self._pipelines: set[Path] = set()  # projects with a pipeline running
        self._pipeline_next: dict[Path, str] = {}  # the newest commit that waits for that pipeline to end
        self._updating: set[Path] = set()  # projects whose AGENTS.md is being updated

    # ------------------------------------------------------------------ previews
    def start_preview(
        self, files: list[dict[str, str]], command: str | None, port: int | None
    ) -> Preview | str | None:
        """Start the built app in a worker of its own; with no command, only the worker (a build with
        no server still gets a terminal). ``None``: every preview slot is busy.
        A string: the app did not start, and this is why (the end of its log)."""
        with self._lock:
            for old in [p for p in self._previews.values() if p.expires <= time.time()]:
                self._drop_preview(old)
            if len(self._previews) >= MAX_PREVIEWS:
                return None
            preview_id = uuid.uuid4().hex
            directory = self.runs_dir / preview_id
            workspace = (directory / settings.sandbox_workspace_dir).resolve()
            for seed in files:
                target = workspace / seed["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(seed["content"].encode())
            started = _docker(*_preview_run_args(workspace))
            container = started.stdout.decode().strip()
            if started.returncode != 0 or not container:
                shutil.rmtree(directory, ignore_errors=True)
                return "the sandbox could not start a preview worker"
            preview = Preview(
                id=preview_id,
                directory=directory,
                container=container,
                port=port,
                expires=time.time() + PREVIEW_TTL_S,
            )
            self._previews[preview_id] = preview
        timer = threading.Timer(PREVIEW_TTL_S, self.stop_preview, [preview_id])
        timer.daemon = True
        timer.start()
        if not command:
            logger.info("[runner] preview %s is up with no server", preview_id)
            return preview
        # The app: the visitor's own command, inside the same sandbox their run used.
        _docker(
            "exec", "-d", container, "bash", "-c",
            f"cd /workspace && exec {command} > /tmp/preview.log 2>&1",
        )  # fmt: skip
        deadline = time.time() + _PREVIEW_START_WAIT_S
        while time.time() < deadline:
            probe = _docker(
                "exec", container, "curl", "-s", "-o", "/dev/null", "--max-time", "2",
                f"http://127.0.0.1:{port}/",
            )  # fmt: skip
            if probe.returncode == 0:
                logger.info("[runner] preview %s is up on port %s", preview_id, port)
                return preview
            time.sleep(0.5)
        log = _docker("exec", container, "tail", "-c", "1500", "/tmp/preview.log")
        self.stop_preview(preview_id)
        return log.stdout.decode(errors="replace").strip() or "the app did not answer on its port"

    def preview_http(
        self, preview_id: str, method: str, path: str, content_type: str, body: bytes
    ) -> dict[str, object] | None:
        """One request to the app, made inside its container; ``None`` when there is no such preview."""
        preview = self._previews.get(preview_id)
        if preview is None or preview.expires <= time.time():
            return None
        if preview.port is None:
            return {"status": 502, "content_type": "text/plain", "body_b64": base64.b64encode(
                b"This preview has no server.").decode()}  # fmt: skip
        # Every value is its own argv element: nothing here is read by a shell.
        argv = [
            "exec", "-i", preview.container, "curl", "-s", "-o", "-", "-X", method,
            "--max-time", str(_PREVIEW_REQUEST_S), "--max-filesize", str(_MAX_PREVIEW_BODY),
            "-w", "\n%{http_code}\t%{content_type}",
            # a cookie jar in the preview's own container, so a sign-in lasts as it would in a browser
            "-b", "/tmp/preview.cookies", "-c", "/tmp/preview.cookies",
        ]  # fmt: skip
        if body:
            argv += [
                "--data-binary",
                "@-",
                "-H",
                f"Content-Type: {content_type or 'application/json'}",
            ]
        argv.append(f"http://127.0.0.1:{preview.port}{path}")
        done = _docker(*argv, stdin=body or None, timeout=_PREVIEW_REQUEST_S + 10)
        payload, _, trailer = done.stdout.rpartition(b"\n")
        status, _, kind = trailer.decode(errors="replace").partition("\t")
        if done.returncode != 0 or not status.isdigit() or status == "000":
            return {"status": 502, "content_type": "text/plain", "body_b64": base64.b64encode(
                b"The app in the preview did not answer.").decode()}  # fmt: skip
        return {
            "status": int(status),
            "content_type": kind or "application/octet-stream",
            "body_b64": base64.b64encode(payload[:_MAX_PREVIEW_BODY]).decode(),
        }

    def terminal(
        self, preview_id: str, data: bytes, seen: int, wait_s: float, size: tuple[int, int] | None = None
    ) -> dict[str, object] | None:
        """Type ``data`` into the preview's shell, then give its output from offset ``seen`` on, waiting
        up to ``wait_s`` for some. The shell starts on first use, and again after it exits. ``size``
        (cols, rows) is the visitor's window: the shell's terminal is resized when it changes."""
        preview = self._previews.get(preview_id)
        if preview is None or preview.expires <= time.time():
            return None
        term = preview.terminal
        with self._lock:
            if not term.alive():
                term.process = _open_shell(preview.container)
                term.size = (80, 24)  # a new shell starts at the wrapper's size
                threading.Thread(target=term.pump, args=[term.process], daemon=True).start()
            if size and size != term.size:
                data, term.size = _TERM_RESIZE % size + data, size
        process = term.process
        if data and process is not None:
            try:
                process.stdin.write(data)  # type: ignore[union-attr]
                process.stdin.flush()  # type: ignore[union-attr]
            except (OSError, ValueError):
                pass  # the shell just exited (its pipe is broken or closed); the reader sees alive=False
        with term.changed:
            term.changed.wait_for(
                lambda: term.start + len(term.output) > seen or not term.alive(), timeout=wait_s
            )
            first = min(max(seen, term.start), term.start + len(term.output))
            chunk = bytes(term.output[first - term.start :])
        return {
            "from": first,
            "data_b64": base64.b64encode(chunk).decode(),
            "alive": term.alive(),
        }

    def stop_preview(self, preview_id: str) -> bool:
        with self._lock:
            preview = self._previews.get(preview_id)
            if preview is None:
                return False
            self._drop_preview(preview)
        return True

    def _drop_preview(self, preview: Preview) -> None:
        self._previews.pop(preview.id, None)
        if preview.terminal.process is not None:
            preview.terminal.process.kill()
        _docker("rm", "-f", preview.container)
        shutil.rmtree(preview.directory, ignore_errors=True)
        logger.info("[runner] preview %s stopped", preview.id)

    def active(self) -> int:
        with self._lock:
            return sum(run.status == "running" for run in self._runs.values())

    def start(
        self,
        task: str,
        model: str | None = None,
        proxy_url: str = "",
        files: list[dict[str, str]] | None = None,
        project: tuple[str, str] | None = None,
        bank_root: str = "",
        fix_of: str = "",
        check_proxy_url: str = "",
    ) -> Run | None:
        """Start a run, or return ``None`` when every slot is busy.

        With ``project`` the run works on its own clone of that project's ``main``
        (docs/workspaces-plan.md §4); a busy project or one waiting for review raises ProjectError.
        """
        with self._lock:
            if sum(run.status == "running" for run in self._runs.values()) >= self.max_runs:
                return None
            if project:
                project_dir = projects.project_dir(settings.runner_workspaces_dir, *project)
                if any(r.status == "running" and r.project == project for r in self._runs.values()):
                    raise projects.ProjectError(409, "project_busy", "A run is already working on this project.")
                if project_dir in self._updating:
                    raise projects.ProjectError(409, "project_busy", "AGENTS.md is being updated after your accept; "
                                                "try again in a minute.")
                waiting = projects.pending_review(project_dir)
                if waiting and waiting != fix_of:
                    raise projects.ProjectError(409, "review_pending", "Review the last run's changes first.")
                if fix_of and not waiting:
                    raise projects.ProjectError(404, "no_review", "No changes from that run wait for review.")
            self._prune_old_dirs()
            run_id = uuid.uuid4().hex
            directory = self.runs_dir / run_id
            directory.mkdir(parents=True)
            workspace = directory / settings.sandbox_workspace_dir
            start = ""
            if project:
                swap = (bank_root, proxy_url) if bank_root and proxy_url else None
                start = projects.clone_for_run(project_dir, workspace, swap, fix_of)
            for seed in files or []:  # a follow-up starts from the files the run before left
                target = workspace / seed["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(seed["content"].encode())
            argv = [*_decode_cmd(), "run", task, "--max-requests", str(self.max_requests)]
            argv += ["--summary-json", str(directory / "summary.json")]
            argv += ["--events-jsonl", str(directory / "events.jsonl")]
            if model:
                argv += ["--model", model]
            with (
                (directory / "answer.txt").open("wb") as out,
                (directory / "stderr.txt").open("wb") as err,
            ):
                process = subprocess.Popen(
                    argv,
                    cwd=directory,  # the run's harness home: its sessions and Workspace live here
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    env={
                        **{k: v for k, v in os.environ.items() if k != "RUNNER_TOKEN"},  # the runner's own secret
                        "DECODE_LOG_FILE": str(directory / "decode.log"),
                        "BANCS_PROXY_URL": proxy_url,  # this run's proxy address (F2a)
                        "QUESTION_OPEN_FILE": str(directory / _QUESTION_OPEN),  # the clock pauses while it exists
                    },
                    start_new_session=True,  # its own process group, so a stop kills the whole tree
                )
            run = Run(id=run_id, directory=directory, process=process, proxy_url=proxy_url,
                      project=project, bank_root=bank_root, task=task, fix_of=fix_of if project else "",
                      check_proxy_url=check_proxy_url, start=start)
            self._runs[run_id] = run
        threading.Thread(target=self._watch, args=(run,), daemon=True).start()
        logger.info("[runner] started %s (pid %s)", run_id, process.pid)
        return run

    def stop(self, run_id: str) -> bool:
        run = self._runs.get(run_id)
        if run is None:
            return False
        if run.status == "running":
            run.stopped = True
            _kill_group(run.process)
        return True

    def get(self, run_id: str) -> dict[str, object] | None:
        run = self._runs.get(run_id)
        if run is None:
            return None
        summary_path = run.directory / "summary.json"
        summary = (
            json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
        )
        if run.review_cost or run.check_cost:  # the reviewer's and the test writer's requests are this run's cost too
            summary = {**(summary or {}), "review_cost_usd": run.review_cost, "acceptance_cost_usd": run.check_cost,
                       "cost_usd": ((summary or {}).get("cost_usd") or 0) + run.review_cost + run.check_cost}
        return {
            "id": run.id,
            "status": run.status,
            "phase": run.phase,
            "exit_code": run.exit_code,
            "answer": _read(run.directory / "answer.txt"),
            "summary": summary,
            "stderr_tail": _read(run.directory / "stderr.txt")[-_TAIL_CHARS:],
            "acceptance": run.acceptance,
        }

    def events(self, run_id: str, after: int = 0) -> dict[str, object] | None:
        """The run's step log from line ``after`` on (a cursor: pass back ``next``)."""
        run = self._runs.get(run_id)
        if run is None:
            return None
        # Status first: a run that is already finished has written its last line.
        status = run.status
        lines = _read(run.directory / "events.jsonl").splitlines()
        page = lines[after : after + _MAX_EVENTS_PER_READ]
        events = []
        for line in page:
            try:
                events.append(json.loads(line))
            except ValueError:
                break  # a line still being written: stop here and send it next time
        return {"status": status, "phase": run.phase, "events": events, "next": after + len(events)}

    def locked(self, user: str, name: str) -> set[str]:
        """Files the page may not change: what a running agent writes, and what waits for review."""
        paths: set[str] = set()
        with self._lock:
            running = [r for r in self._runs.values() if r.status == "running" and r.project == (user, name)]
        for run in running:
            paths |= projects.agent_paths(run.directory / "events.jsonl")
        directory = projects.project_dir(settings.runner_workspaces_dir, user, name)
        waiting = projects.pending_review(directory)
        if waiting:
            paths |= projects.review_paths(directory, waiting)
        return paths

    def running_on(self, user: str, name: str) -> bool:
        """A run, or the AGENTS.md update after an accept, is working on this project."""
        with self._lock:
            return any(r.status == "running" and r.project == (user, name) for r in self._runs.values()) or (
                projects.project_dir(settings.runner_workspaces_dir, user, name, must_exist=False) in self._updating)

    def check_python(self, directory: Path, path: str, content: bytes) -> dict[str, object]:
        """``ty check`` on a copy of the project with ``path`` swapped in, in a sandbox with no network."""
        from decode.sandbox.docker_backend import _HARDENED_ARGS  # POSIX-only module (signals)

        if not _CHECKS.acquire(blocking=False):  # the host also runs every visitor's agent
            return {"problems": [], "note": "The sandbox host is busy; the check was skipped."}
        name = f"decode-check-{uuid.uuid4().hex}"
        scratch = self.runs_dir / name
        try:
            projects.check_copy(directory, scratch, path, content)
            args = ["docker", "run", "--rm", "--name", name, "--network", "none", *_HARDENED_ARGS,
                    "--user", f"{os.getuid()}:{os.getgid()}", "-v", f"{scratch}:/workspace:ro", "-w", "/workspace"]
            if settings.sandbox_docker_runtime:
                args += ["--runtime", settings.sandbox_docker_runtime]
            args += [settings.sandbox_image, "ty", "check", "--output-format", "concise", "--no-progress", path]
            try:
                done = subprocess.run(args, capture_output=True, timeout=_CHECK_TIMEOUT_S)
            except subprocess.TimeoutExpired:  # killing the docker client leaves the container running
                subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=30)
                return {"problems": [], "note": "The check took too long."}
            output = done.stdout.decode("utf-8", errors="replace")
            return {"problems": [p for p in projects.parse_ty(output) if p["path"] == path]}
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
            _CHECKS.release()

    def _run_tests(self, workspace: Path, checks: Run | None = None) -> dict[str, object] | None:
        """The run's pytest tests, run again on a copy of what it left (so they cannot change the review),
        in a worker exactly like the run's own. ``None`` when there are no tests.

        The build's own tests leave tests/acceptance/ out. With ``checks`` only those run, on a copy whose bank
        address (the run's proxy, in the app's files) is the checks' read-only one, so no write is ever held.
        ponytail: Python and pytest only; other test runners when a project needs them."""
        if not (projects.has_acceptance(workspace) if checks else projects.has_tests(workspace)):
            return None
        scratch = self.runs_dir / f"decode-tests-{uuid.uuid4().hex}"
        container = ""
        try:
            shutil.copytree(workspace, scratch, symlinks=True, ignore=shutil.ignore_patterns(".git", *projects.SKIP_DIRS))
            env: list[str] = []
            if checks:
                projects.swap_text(scratch, checks.proxy_url, checks.check_proxy_url)
                env = ["-e", f"BANK_URL={checks.check_proxy_url}/Core", "-e", "CHECK_WORKSPACE=/workspace"]
            started = _docker(*_preview_run_args(scratch.resolve()))
            container = started.stdout.decode().strip()
            if started.returncode != 0 or not container:
                return {"status": "error", "counts": {}, "tests": [], "untested": [],
                        "output": "The sandbox could not start a worker to run the tests."}
            which = [projects.ACCEPTANCE_DIR] if checks else [f"--ignore={projects.ACCEPTANCE_DIR}"]
            limit = _CHECKS_TIMEOUT_S if checks else _TESTS_TIMEOUT_S
            done = _docker("exec", *env, "-w", "/workspace", container, "timeout", str(limit), "python", "-m",
                           "pytest", "-q", "-rA", "--tb=line", "-p", "no:cacheprovider", *which, timeout=limit + 30)
            output = (done.stdout + done.stderr).decode("utf-8", errors="replace")
            if done.returncode == 124:
                output += f"\nThe tests took over {limit} seconds and were stopped."
            spec = workspace / "SPEC.md"
            return projects.parse_pytest(output, done.returncode, spec.read_text("utf-8", "replace") if spec.is_file() else "")
        finally:
            if container:
                _docker("rm", "-f", container)
            shutil.rmtree(scratch, ignore_errors=True)

    # ------------------------------------------------------------------ pipelines (docs/ci-pipeline-plan.md)
    def start_pipeline(self, directory: Path, commit: str) -> dict[str, object]:
        """Run a commit's pipeline with act in the background; one per project, two on the host.

        While one runs on the project, the newest commit asked for waits and runs next: quick saves in a row
        test the last of them, not each one.
        """
        if shutil.which("act") is None:
            raise projects.ProjectError(503, "no_act", "Pipelines are not set up on the sandbox host yet.")
        with self._lock:
            if directory in self._pipelines:
                self._pipeline_next[directory] = commit
                return {"commit": commit, "status": "queued"}
            if not _PIPELINES.acquire(blocking=False):
                raise projects.ProjectError(429, "host_busy", "Two pipelines are running; try again in a few minutes.")
            self._pipelines.add(directory)
        try:
            projects.save_pipeline(directory, commit, {"status": "running", "started": time.time()})
            threading.Thread(target=self._pipeline, args=(directory, commit), daemon=True).start()
        except BaseException:
            with self._lock:
                self._pipelines.discard(directory)
            _PIPELINES.release()
            raise
        return {"commit": commit, "status": "running"}

    def _pipeline(self, directory: Path, commit: str) -> None:
        started, label = time.time(), f"decode-pipeline={uuid.uuid4().hex}"
        scratch = self.runs_dir / f"decode-pipeline-{uuid.uuid4().hex}"
        result: dict[str, object]
        try:
            projects.git(self.runs_dir, "clone", "--quiet", "--no-hardlinks", "--no-checkout", str(directory), str(scratch))
            projects.git(scratch, "checkout", "--quiet", "--detach", commit)
            if (scratch / ".actrc").exists():  # pipeline_at refuses one; never let act read flags from the project
                raise RuntimeError(".actrc in the project")
            _open_to_the_job(scratch)
            try:
                done = subprocess.run(_act_args(label), cwd=scratch, stdin=subprocess.DEVNULL, capture_output=True,
                                      timeout=_PIPELINE_TIMEOUT_S, check=False)
                result = projects.parse_act((done.stdout + done.stderr).decode("utf-8", "replace"), done.returncode)
            except subprocess.TimeoutExpired:
                result = {"status": "error", "steps": [],
                          "output": f"The pipeline took over {_PIPELINE_TIMEOUT_S // 60} minutes and was stopped."}
            if result["status"] == "passed":
                result["release"] = projects.make_release(directory, commit, result)
        except Exception as exc:  # a broken pipeline run must not stay "running" for ever
            logger.exception("[runner] pipeline on %s failed to run", directory.name)
            result = {"status": "error", "steps": [], "output": f"The pipeline could not run ({type(exc).__name__})."}
        finally:
            leftover = _docker("ps", "-aq", "--filter", f"label={label}").stdout.decode().split()
            if leftover:
                _docker("rm", "-f", *leftover)
            shutil.rmtree(scratch, ignore_errors=True)
            with self._lock:
                self._pipelines.discard(directory)
                waiting = self._pipeline_next.pop(directory, None)
            _PIPELINES.release()
        projects.save_pipeline(directory, commit, {**result, "started": started, "finished": time.time()})
        if waiting and waiting != commit:
            try:
                self.start_pipeline(directory, waiting)
            except projects.ProjectError as exc:  # the host is busy: the commit can still be run by hand
                logger.info("[runner] the waiting pipeline on %s did not start: %s", directory.name, exc.message)

    def finished_files(self, run_id: str) -> tuple[Path, str] | None:
        """A finished run's Workspace folder and proxy base, for "Save as project"; None while it runs."""
        with self._lock:
            run = self._runs.get(run_id)
        if run is None or run.status == "running":
            return None
        return run.directory / settings.sandbox_workspace_dir, run.proxy_url

    def files(self, run_id: str) -> dict[str, object] | None:
        """The text files the agent left in its Workspace, once the run has finished.

        Read on the host, so: only after the run (its worker container is gone, nothing can swap a file),
        only regular files (a symlink could point at this process's secrets), no hidden paths.
        """
        run = self._runs.get(run_id)
        if run is None:
            return None
        if run.status == "running":
            return {"status": run.status, "files": [], "skipped": 0}
        root = run.directory / settings.sandbox_workspace_dir
        files: list[dict[str, str]] = []
        skipped = total = 0
        if root.is_dir() and not root.is_symlink():
            # os.walk does not follow links (followlinks=False): a linked folder is not entered
            for here, dirs, names in os.walk(root):
                dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in _SKIP_DIRS)
                for name in sorted(names):
                    path = Path(here) / name
                    info = path.lstat()
                    if name.startswith(".") or not stat.S_ISREG(info.st_mode):
                        skipped += 1
                        continue
                    if (
                        len(files) >= _MAX_FILES
                        or info.st_size > _MAX_FILE_BYTES
                        or total + info.st_size > _MAX_FILES_BYTES
                    ):
                        skipped += 1
                        continue
                    data = path.read_bytes()
                    if b"\0" in data:  # binary: not code to show
                        skipped += 1
                        continue
                    files.append(
                        {
                            "path": path.relative_to(root).as_posix(),
                            "content": data.decode("utf-8", errors="replace"),
                        }
                    )
                    total += len(data)
        return {"status": run.status, "files": files, "skipped": skipped}

    def _working_time_out(self, run: Run) -> bool:
        """Wait for the run; True when its working time ran out. A question waiting for the visitor
        does not count (docs/build-design-plan.md, decision 6): ask_visitor keeps QUESTION_OPEN_FILE
        while it waits, and each question times out on its own after 5 minutes."""
        mark, worked, started = run.directory / _QUESTION_OPEN, 0.0, time.monotonic()
        # ponytail: a 1 s tick. The wall clock is still capped (every question a run may ask, at its
        # longest wait), in case the mark is left behind.
        while worked < self.timeout_s and time.monotonic() - started < self.timeout_s + _MAX_QUESTION_WAIT_S:
            try:
                run.exit_code = run.process.wait(timeout=_CLOCK_TICK_S)
                return False
            except subprocess.TimeoutExpired:
                if not mark.exists():
                    worked += _CLOCK_TICK_S
        return True

    def _watch(self, run: Run) -> None:
        timed_out = self._working_time_out(run)
        if timed_out:
            _kill_group(run.process)
            run.exit_code = run.process.wait()
        reap_workers(run.directory)
        workspace = run.directory / settings.sandbox_workspace_dir
        tests = acceptance = None
        # Before the status changes, so "finished" means its checks and review are ready, and while the files
        # still point at this run's proxy (which ends with the run).
        if not run.stopped:
            if run.project:  # a plain run's own tests are not shown, so they are not run again
                with contextlib.suppress(Exception):  # the build agent's edits to the checks are undone
                    projects.restore_acceptance(workspace, run.start)
                try:
                    tests = self._run_tests(workspace)
                except Exception:  # a test run that breaks must not cost the run its review
                    logger.exception("[runner] %s: could not run its tests", run.id)
            try:
                acceptance = self._acceptance(run, workspace)
            except Exception:  # nor do its independent checks
                logger.exception("[runner] %s: could not run its independent checks", run.id)
                acceptance = {"status": "error", "counts": {}, "tests": [], "untested": [],
                              "output": "The independent checks could not run."}
            run.acceptance = acceptance
        if run.project:
            try:
                project_dir = projects.project_dir(settings.runner_workspaces_dir, *run.project)
                changed = projects.finish_run(project_dir, workspace, run.id, run.task,
                                              (run.proxy_url, run.bank_root) if run.proxy_url and run.bank_root else None)
                if changed and tests:
                    projects.save_tests(project_dir, run.id, tests)
                if changed and acceptance:
                    projects.save_acceptance(project_dir, run.id, acceptance)
                if changed and run.fix_of:  # this run's change holds the one it fixed
                    projects.drop_review(project_dir, run.fix_of)
            except Exception:  # a failed hand-over must not leave the run "running"
                changed = False
                logger.exception("[runner] %s: could not park its changes for review", run.id)
            if changed:  # the house rules, on the files this run changed (steering/check.py)
                try:
                    # the checks are the runner's own files: the house rule against editing them is for the agent
                    ran_checks = set(acceptance.get("paths") or []) if acceptance else set()
                    paths = sorted(p for p in projects.review_paths(project_dir, run.id)
                                   if (workspace / p).is_file() and p not in ran_checks)
                    projects.save_checks(project_dir, run.id, projects.house_check(workspace, paths))
                except Exception:  # a check that breaks must not cost the run its review
                    logger.exception("[runner] %s: could not check the house rules", run.id)
            if changed and not run.stopped and settings.runner_review_model:
                run.phase = "reviewing"
                self._review(run, project_dir, tests, acceptance)
                run.phase = ""
        if run.stopped:
            run.status = "stopped"
        elif timed_out:
            run.status = "timeout"
        else:
            run.status = "completed" if run.exit_code == 0 else "failed"
        logger.info("[runner] %s %s (exit %s)", run.id, run.status, run.exit_code)

    def _acceptance(self, run: Run, workspace: Path) -> dict[str, object] | None:
        """The independent checks of an open build: write them when its SPEC.md or openapi.yaml changed (or it has
        none yet), then run them on the checks' read-only proxy. ``None`` for a script or a run without checks."""
        if not run.check_proxy_url or not projects.is_open_build(workspace):
            return None
        written: list[str] = []
        changed = projects.agent_paths(run.directory / "events.jsonl")
        run.phase = "checking"
        try:
            # new checks when there are none, when what they are written from changed, or when the agent touched them
            if settings.runner_test_writer_model and (
                    not projects.has_acceptance(workspace) or changed & set(projects.WRITER_INPUTS)
                    or any(p.startswith(projects.ACCEPTANCE_DIR + "/") for p in changed)):
                written = self._write_acceptance(run, workspace)
                if not written and not projects.has_acceptance(workspace):
                    return {"status": "error", "counts": {}, "tests": [], "untested": [], "paths": [],
                            "output": "The test writer did not leave any checks.", "cost_usd": run.check_cost}
            result = self._run_tests(workspace, checks=run)
        finally:
            run.phase = ""
        if result is None:
            return None
        return {**result, "paths": written, "cost_usd": run.check_cost, "model": settings.runner_test_writer_model}

    def _write_acceptance(self, run: Run, workspace: Path) -> list[str]:
        """The test writer: a run that sees only SPEC.md and openapi.yaml, on the read-only proxy."""
        directory = self.runs_dir / f"{run.id}-checks"
        try:
            with _REVIEWS:  # shares the reviewers' slots: the 1-CPU host runs no more workers at once
                directory.mkdir(parents=True)
                writer = directory / settings.sandbox_workspace_dir
                projects.writer_copy(workspace, writer)
                argv = [*_decode_cmd(), "run", projects.acceptance_task(run.task),
                        "--max-requests", str(settings.runner_test_writer_max_requests),
                        "--model", settings.runner_test_writer_model, "--summary-json", str(directory / "summary.json")]
                with (directory / "answer.txt").open("wb") as out, (directory / "stderr.txt").open("wb") as err:
                    process = subprocess.Popen(
                        argv, cwd=directory, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                        env={**{k: v for k, v in os.environ.items() if k != "RUNNER_TOKEN"},
                             "DECODE_LOG_FILE": str(directory / "decode.log"),
                             "BANCS_PROXY_URL": run.check_proxy_url, "BANCS_ROLE": "checks"},
                        start_new_session=True)
                try:
                    process.wait(timeout=_WRITER_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    _kill_group(process)
                    process.wait()
                with contextlib.suppress(OSError, ValueError, TypeError, AttributeError):  # no summary: no cost known
                    run.check_cost = float(json.loads((directory / "summary.json").read_text(encoding="utf-8")).get("cost_usd") or 0)
                reap_workers(directory)
                return projects.take_acceptance(writer, workspace)
        finally:
            reap_workers(directory)
            shutil.rmtree(directory, ignore_errors=True)

    def _review(self, run: Run, project_dir: Path, tests: dict[str, object] | None,
                acceptance: dict[str, object] | None = None) -> None:
        """The independent review: a second agent reads the change in its own throwaway sandbox."""
        started = time.time()
        projects.save_review(project_dir, run.id, {"status": "running", "started": started})
        directory = self.runs_dir / f"{run.id}-review"
        result: dict[str, object]
        with _REVIEWS:
            try:
                directory.mkdir(parents=True)
                projects.clone_for_review(project_dir, directory / settings.sandbox_workspace_dir, run.id)
                argv = [*_decode_cmd(), "run", projects.review_task(run.task, tests, acceptance),
                        "--max-requests", str(settings.runner_review_max_requests),
                        "--model", settings.runner_review_model, "--summary-json", str(directory / "summary.json")]
                with (directory / "answer.txt").open("wb") as out, (directory / "stderr.txt").open("wb") as err:
                    process = subprocess.Popen(
                        argv, cwd=directory, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                        env={**{k: v for k, v in os.environ.items() if k != "RUNNER_TOKEN"},
                             "DECODE_LOG_FILE": str(directory / "decode.log"),
                             "BANCS_PROXY_URL": ""},  # no bank: the reviewer reads, and its tests run offline
                        start_new_session=True)
                try:
                    process.wait(timeout=_REVIEW_TIMEOUT_S)
                    result = projects.parse_review(_read(directory / "answer.txt"))
                    if process.returncode and not result["findings"] and not result["verdict"]:
                        result = {"status": "error", "message": "The reviewer stopped before it finished."}
                except subprocess.TimeoutExpired:
                    _kill_group(process)
                    process.wait()
                    result = {"status": "error", "message": f"The review took over {_REVIEW_TIMEOUT_S // 60} minutes and was stopped."}
                with contextlib.suppress(OSError, ValueError, TypeError, AttributeError):  # no summary: no cost known
                    run.review_cost = float(json.loads((directory / "summary.json").read_text(encoding="utf-8")).get("cost_usd") or 0)
            except Exception as exc:  # a review that breaks must not cost the run its review of the files
                logger.exception("[runner] %s: the independent review failed", run.id)
                result = {"status": "error", "message": f"The review could not run ({type(exc).__name__})."}
            finally:
                reap_workers(directory)
                shutil.rmtree(directory, ignore_errors=True)
        if projects.pending_review(project_dir) == run.id:  # still waiting (no fix run replaced it)
            projects.save_review(project_dir, run.id, {**result, "started": started, "finished": time.time(),
                                                       "model": settings.runner_review_model, "cost_usd": run.review_cost})

    def update_agents_md(self, directory: Path, commit: str, run_id: str) -> None:
        """After an accept: a small run rewrites AGENTS.md on the accepted commit, in the background."""
        if not settings.runner_agents_md_model:
            return
        with self._lock:
            if directory in self._updating:
                return
            self._updating.add(directory)
        threading.Thread(target=self._agents_md, args=(directory, commit, run_id), daemon=True).start()

    def _agents_md(self, project_dir: Path, commit: str, run_id: str) -> None:
        work = self.runs_dir / f"{run_id}-agents-md"
        try:
            with _REVIEWS:  # shares the reviewers' slots
                shutil.rmtree(work, ignore_errors=True)
                work.mkdir(parents=True)
                workspace = work / settings.sandbox_workspace_dir
                projects.clone_at(project_dir, workspace, commit)
                ran = self.runs_dir / run_id  # the accepted run's own files, while they are kept
                accepted = self._runs.get(run_id)  # its task, unless the runner restarted since
                task = projects.agents_md_task(project_dir.name, run_id, accepted.task if accepted else "",
                                               _read(ran / "answer.txt"), projects.run_trips(ran / "events.jsonl"),
                                               projects.accepted_paths(project_dir, commit))
                argv = [*_decode_cmd(), "run", task, "--max-requests", str(settings.runner_agents_md_max_requests),
                        "--model", settings.runner_agents_md_model, "--summary-json", str(work / "summary.json")]
                with (work / "answer.txt").open("wb") as out, (work / "stderr.txt").open("wb") as err:
                    process = subprocess.Popen(
                        argv, cwd=work, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                        env={**{k: v for k, v in os.environ.items() if k != "RUNNER_TOKEN"},
                             "DECODE_LOG_FILE": str(work / "decode.log"), "BANCS_PROXY_URL": ""},  # no bank
                        start_new_session=True)
                try:
                    process.wait(timeout=_AGENTS_MD_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    _kill_group(process)
                    process.wait()
                cost = 0.0
                with contextlib.suppress(OSError, ValueError, TypeError, AttributeError):
                    cost = float(json.loads((work / "summary.json").read_text(encoding="utf-8")).get("cost_usd") or 0)
                misses = projects.house_check_agents_md(workspace, projects.accepted_paths(project_dir, commit))
                note = f" (${cost:.2f}" + (f", {len(misses)} check misses" if misses else "") + ")"
                saved = projects.save_agents_md(project_dir, commit, workspace, run_id, note)
                logger.info("[runner] %s: AGENTS.md %s%s", run_id, "updated" if saved else "unchanged", note)
        except Exception:  # the accept stands whatever happens here
            logger.exception("[runner] %s: could not update AGENTS.md", run_id)
        finally:
            reap_workers(work)
            shutil.rmtree(work, ignore_errors=True)
            with self._lock:
                self._updating.discard(project_dir)

    def _prune_old_dirs(self) -> None:
        cutoff = time.time() - _KEEP_RUN_DIRS_S
        for directory in self.runs_dir.glob("*"):
            if directory.is_dir() and directory.stat().st_mtime < cutoff:
                self._runs.pop(directory.name, None)
                shutil.rmtree(directory, ignore_errors=True)


def reap_workers(run_dir: Path) -> None:
    """Remove any worker container this run left (a killed ``decode run`` never reaches destroy)."""
    from decode.sandbox.docker_backend import WORKSPACE_LABEL  # POSIX-only module (signals)

    workspace = (run_dir / settings.sandbox_workspace_dir).resolve()
    found = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"label={WORKSPACE_LABEL}={workspace}"],
        capture_output=True,
        text=True,
        check=False,
    )
    ids = found.stdout.split()
    if ids:
        subprocess.run(["docker", "rm", "-f", *ids], capture_output=True, check=False)
        logger.info("[runner] removed %d leftover worker(s) for %s", len(ids), run_dir.name)


def _docker(
    *args: str, stdin: bytes | None = None, timeout: float = 60
) -> subprocess.CompletedProcess[bytes]:
    """One ``docker`` command, never through a shell; a hang or a missing docker reads as a failure."""
    try:
        return subprocess.run(
            ["docker", *args], input=stdin, capture_output=True, timeout=timeout, check=False
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        logger.warning("[runner] docker %s failed: %s", args[0], type(exc).__name__)
        return subprocess.CompletedProcess(["docker", *args], 1, b"", b"")


def _open_shell(container: str) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        ["docker", "exec", "-i", "-e", "TERM=xterm-256color", "-e", "TERM_PS1=\\w\\$ ", "-w", "/workspace", container,
         "python3", "-c", _TERM_SHELL],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0,
    )  # fmt: skip


def _preview_run_args(workspace: Path) -> list[str]:
    """``docker run`` for a preview worker: exactly the argv a run's worker gets (gVisor, the locked
    network, read-only root, no capabilities), so a preview is never less isolated than a run."""
    from decode.sandbox.docker_backend import DockerBackend  # POSIX-only module (signals)

    return DockerBackend()._run_args(workspace)


def _open_to_the_job(scratch: Path) -> None:
    """Let the job's user read and write the throwaway copy of the commit that act binds into the job.

    act's chown of the folder to the job's user fails with no capabilities (--cap-drop ALL), and the
    job's user is not the host user that made the copy. The copy is the run's own and deleted after it;
    the project folder is not touched.
    """
    for path in [scratch, *scratch.rglob("*")]:
        if not path.is_symlink():
            path.chmod(0o777 if path.is_dir() else path.stat().st_mode | 0o666)


def _act_args(label: str) -> list[str]:
    """``act`` for one pipeline: only the project's pipeline file, every job in the sandbox image with a
    run's isolation (gVisor, no capabilities, no network), no Docker socket, and no container settings
    from the file itself (``--container-options-policy restrict``). ``--bind`` mounts the throwaway copy
    of the commit as the job's folder: without ``actions/checkout`` (``uses:`` is refused) act copies
    nothing in, and the steps ran on an empty folder. The root stays writable; /tmp, memory, CPU and
    process limits are a run's."""
    from decode.sandbox.docker_backend import _HARDENED_ARGS  # POSIX-only module (signals)

    options = [a for a in _HARDENED_ARGS if a != "--read-only"] + ["--label", label]
    if settings.sandbox_docker_runtime:
        options += ["--runtime", settings.sandbox_docker_runtime]
    platforms = [x for p in _PIPELINE_LABELS for x in ("-P", f"{p}={settings.sandbox_image}")]
    return ["act", "push", "-W", projects.PIPELINE_FILE, "-C", ".", "--bind", *platforms, "--json", "--rm",
            "--pull=false", "--action-offline-mode", "--no-cache-server", "--network", "none",
            "--container-daemon-socket", "-", "--container-options-policy", "restrict",
            "--concurrent-jobs", "1", "--container-options", shlex.join(options),
            # every step: Python's compiled files and pytest's cache go to /tmp (act's top folder may stay root's)
            "--env", "PYTHONPYCACHEPREFIX=/tmp/pycache", "--env", "PYTEST_ADDOPTS=-p no:cacheprovider"]


def _kill_group(process: subprocess.Popen[bytes]) -> None:
    """SIGTERM the run's process group, then SIGKILL it after a grace period."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=_STOP_GRACE_S)
            return
        except subprocess.TimeoutExpired:
            continue


def _decode_cmd() -> list[str]:
    """``decode`` from this interpreter's environment (the console script sits next to python)."""
    return [sys.executable, "-m", "decode"]


def _valid_proxy_url(url: object) -> bool:
    """Only the cookbook proxy's per-run address: the configured prefix plus a token, nothing else."""
    prefix = settings.runner_proxy_prefix
    return (
        isinstance(url, str)
        and url.startswith(prefix)
        and bool(re.fullmatch(r"[A-Za-z0-9_-]{16,64}", url[len(prefix) :]))
    )


def _valid_seed(files: object) -> bool:
    """Seed files for a follow-up: plain relative paths, text, inside the same caps as the listing."""
    if not isinstance(files, list) or len(files) > _MAX_FILES:
        return False
    total = 0
    for seed in files:
        if not (
            isinstance(seed, dict)
            and isinstance(seed.get("path"), str)
            and isinstance(seed.get("content"), str)
            and _SEED_PATH.fullmatch(seed["path"])
            and ".." not in seed["path"]
        ):
            return False
        total += len(seed["content"].encode())
    return total <= _MAX_FILES_BYTES


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


def make_handler(runner: Runner, token: str) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "decode-runner"

        def log_message(self, fmt: str, *args: object) -> None:
            logger.info("[runner] %s %s", self.address_string(), fmt % args)

        def _send(self, code: int, body: dict[str, object]) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self) -> bool:
            given = self.headers.get("Authorization", "")
            if hmac.compare_digest(given.encode(), f"Bearer {token}".encode()):
                return True
            self._send(401, {"error": "unauthorized"})
            return False

        def _projects(self, method: str) -> bool:
            """``/projects/...`` (docs/workspaces-plan.md): True when this call was one and is answered."""
            if not self.path.startswith("/projects/"):
                return False
            if not self._authorized():
                return True
            url = urlsplit(self.path)
            parts = [unquote(p) for p in url.path.split("/")[2:] if p]
            query = {k: v[-1] for k, v in parse_qs(url.query).items()}
            body = None
            if method in ("POST", "PUT", "PATCH"):
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length > _MAX_PROJECT_BODY:
                    self._send(413, {"error": "too_big", "message": "One request carries at most 32 MB."})
                    return True
                try:
                    body = json.loads(self.rfile.read(length) or b"{}")
                except ValueError:
                    body = None
                if not isinstance(body, dict):
                    self._send(400, {"error": "bad_request", "message": "The body must be a JSON object."})
                    return True
            status, answer = projects.handle(method, parts, query, body, settings.runner_workspaces_dir,
                                             runner.finished_files, runner.locked, runner.check_python,
                                             runner.running_on, runner.start_pipeline, runner.update_agents_md)
            self._send(status, answer)
            return True

        def do_PUT(self) -> None:
            if not self._projects("PUT"):
                self._send(404, {"error": "not found"})

        def do_PATCH(self) -> None:
            if not self._projects("PATCH"):
                self._send(404, {"error": "not found"})

        def do_GET(self) -> None:
            if self._projects("GET"):
                return
            if self.path == "/health":
                self._send(200, {"ok": True, "active": runner.active(), "max": runner.max_runs})
                return
            if not self._authorized():
                return
            events = _EVENTS_PATH.match(self.path)
            listing = _FILES_PATH.match(self.path)
            if events:
                body = runner.events(events.group(1), int(events.group(2) or 0))
            elif listing:
                body = runner.files(listing.group(1))
            else:
                match = _RUN_PATH.match(self.path)
                body = runner.get(match.group(1)) if match else None
            self._send(200, body) if body else self._send(404, {"error": "no such run"})

        def do_POST(self) -> None:
            if self._projects("POST"):
                return
            if not self._authorized():
                return
            relay = _PREVIEW_HTTP_PATH.match(self.path)
            term = _PREVIEW_TERM_PATH.match(self.path)
            if self.path not in ("/runs", "/previews") and not relay and not term:
                self._send(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(min(length, 3 * _MAX_FILES_BYTES)) or b"{}")
                if not isinstance(payload, dict):
                    raise ValueError
                task = str(payload.get("task", "")).strip()
                model = payload.get("model")
            except (ValueError, AttributeError):
                self._send(400, {"error": "body must be a JSON object"})
                return
            if relay:
                self._preview_http(relay.group(1), payload)
                return
            if term:
                self._preview_term(term.group(1), payload)
                return
            if self.path == "/previews":
                self._preview_start(payload)
                return
            if not task or len(task) > MAX_TASK_CHARS:
                self._send(400, {"error": f"task must be 1-{MAX_TASK_CHARS} characters"})
                return
            if model is not None and not (
                isinstance(model, str) and re.fullmatch(r"[\w.:-]{1,80}", model)
            ):
                self._send(400, {"error": "bad model id"})
                return
            proxy_url = payload.get("proxy_url") or ""
            if proxy_url and not _valid_proxy_url(proxy_url):
                self._send(400, {"error": "proxy_url must be the cookbook proxy's per-run address"})
                return
            check_proxy_url = payload.get("check_proxy_url") or ""
            if check_proxy_url and not _valid_proxy_url(check_proxy_url):
                self._send(400, {"error": "check_proxy_url must be the cookbook proxy's per-run address"})
                return
            files = payload.get("files") or []
            if not _valid_seed(files):
                self._send(
                    400, {"error": "files must be a list of {path, content} within the caps"}
                )
                return
            project = payload.get("project")
            if project is not None and not (
                isinstance(project, dict) and isinstance(project.get("user"), str) and isinstance(project.get("name"), str)
            ):
                self._send(400, {"error": "project must be {user, name}"})
                return
            bank_root = str(payload.get("bank_root") or "")
            try:
                fix_of = str(payload.get("fix_of") or "")
                if fix_of and not re.fullmatch(r"[0-9a-f]{32}", fix_of):
                    self._send(400, {"error": "fix_of must be a run id"})
                    return
                run = runner.start(task, model, proxy_url, files,
                                   (project["user"], project["name"]) if project else None, bank_root, fix_of,
                                   check_proxy_url)
            except projects.ProjectError as exc:
                self._send(exc.status, {"error": exc.code, "message": exc.message})
                return
            if run is None:
                self._send(429, {"error": "all sandboxes are busy", "max": runner.max_runs})
                return
            self._send(202, {"id": run.id})

        def _preview_start(self, payload: dict[str, object]) -> None:
            files, command, port = payload.get("files"), payload.get("command"), payload.get("port")
            server = (
                isinstance(command, str)
                and 0 < len(command.strip()) <= 300
                and len(command.splitlines()) == 1
                and isinstance(port, int)
                and 1024 <= port <= 65535
            )
            if not (
                _valid_seed(files) and files and (server or (command is None and port is None))
            ):
                self._send(
                    400,
                    {
                        "error": "a preview needs files, and a one-line command with a port or neither"
                    },
                )
                return
            preview = runner.start_preview(
                files,  # type: ignore[arg-type]
                command.strip() if server else None,  # type: ignore[union-attr]
                port if server else None,  # type: ignore[arg-type]
            )
            if preview is None:
                self._send(429, {"error": "all preview slots are busy", "max": MAX_PREVIEWS})
            elif isinstance(preview, str):
                self._send(422, {"error": "the app did not start", "log": preview})
            else:
                self._send(201, {"id": preview.id, "expires_in": int(PREVIEW_TTL_S)})

        def _preview_http(self, preview_id: str, payload: dict[str, object]) -> None:
            method, path = str(payload.get("method", "GET")).upper(), payload.get("path")
            try:
                body = base64.b64decode(str(payload.get("body_b64") or ""), validate=True)
            except ValueError:
                body = None
            if (
                method not in _PREVIEW_METHODS
                or not isinstance(path, str)
                or not _PREVIEW_URL_PATH.fullmatch(path)
                or body is None
                or len(body) > _MAX_PREVIEW_BODY
            ):
                self._send(400, {"error": "bad preview request"})
                return
            kind = str(payload.get("content_type") or "")[:100]
            if not re.fullmatch(r"[\w!#$&^.+*/; =-]*", kind):
                kind = ""
            answer = runner.preview_http(preview_id, method, path, kind, body)
            self._send(200, answer) if answer else self._send(404, {"error": "no such preview"})

        def _preview_term(self, preview_id: str, payload: dict[str, object]) -> None:
            seen, wait_ms = payload.get("seen", 0), payload.get("wait_ms", 0)
            cols, rows = payload.get("cols"), payload.get("rows")
            sized = cols is not None or rows is not None
            try:
                data = base64.b64decode(str(payload.get("input_b64") or ""), validate=True)
            except ValueError:
                data = None
            if (
                data is None
                or len(data) > _TERM_MAX_INPUT
                or not isinstance(seen, int)
                or seen < 0
                or not isinstance(wait_ms, int)
                or wait_ms < 0
                or (sized and not (cols in _TERM_SIZES[0] and rows in _TERM_SIZES[1]))
            ):
                self._send(400, {"error": "bad terminal request"})
                return
            size = (int(cols), int(rows)) if sized else None  # type: ignore[arg-type]
            answer = runner.terminal(preview_id, data, seen, min(wait_ms / 1000, _TERM_MAX_WAIT_S), size)
            self._send(200, answer) if answer else self._send(404, {"error": "no such preview"})

        def do_DELETE(self) -> None:
            if self._projects("DELETE"):
                return
            if not self._authorized():
                return
            gone = _PREVIEW_PATH.match(self.path)
            if gone:
                if runner.stop_preview(gone.group(1)):
                    self._send(200, {"id": gone.group(1), "stopped": True})
                else:
                    self._send(404, {"error": "no such preview"})
                return
            match = _RUN_PATH.match(self.path)
            if match and runner.stop(match.group(1)):
                self._send(200, {"id": match.group(1), "stopping": True})
            else:
                self._send(404, {"error": "no such run"})

    return Handler


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build & run runner (decode fork F1)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7700)
    args = parser.parse_args()
    token = settings.runner_token.get_secret_value()
    if len(token) < 32:
        raise SystemExit("decode.runner: set RUNNER_TOKEN (at least 32 characters) to start.")
    if settings.sandbox_mode != "docker":  # fail closed: a run's code must never run on this host
        raise SystemExit("decode.runner: set SANDBOX_MODE=docker to start; runs never use the host's shell.")
    runner = Runner(
        settings.runner_runs_dir,
        max_runs=settings.runner_max_runs,
        timeout_s=settings.runner_run_timeout_s,
        max_requests=settings.runner_max_requests,
    )
    settings.runner_runs_dir.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runner, token))
    logger.info("[runner] listening on %s:%s (max %d runs)", args.host, args.port, runner.max_runs)
    server.serve_forever()


if __name__ == "__main__":
    main()
