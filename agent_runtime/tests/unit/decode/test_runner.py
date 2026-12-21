"""The Build & run runner (APICookbook fork F1): run table, slot cap, auth and request checks.

``decode run`` is swapped for a tiny fake child (prints an answer, writes a summary), and the docker
reap is a no-op, so this runs anywhere with no daemon and no model.
"""

from __future__ import annotations

import contextlib
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from decode import runner as runner_mod

TOKEN = "t" * 40

_FAKE_DECODE = (
    "import json, os, sys, time\n"
    "args = sys.argv[1:]\n"
    "if 'sleep' in args[1]: time.sleep(30)\n"
    "summary = args[args.index('--summary-json') + 1]\n"
    "open(summary, 'w').write(json.dumps({'exit_reason': 'completed', 'task': args[1]}))\n"
    "events = open(args[args.index('--events-jsonl') + 1], 'w')\n"
    "events.write(json.dumps({'type': 'tool_call', 'tool': 'bash'}) + chr(10))\n"
    "events.write(json.dumps({'type': 'tool_result', 'tool': 'bash', 'ok': True}) + chr(10))\n"
    "events.close()\n"
    "print(('answer for ' + args[1] + ' via ' + os.environ.get('BANCS_PROXY_URL', '')).strip())\n"
)


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_mod, "_decode_cmd", lambda: [sys.executable, "-c", _FAKE_DECODE])
    monkeypatch.setattr(runner_mod, "reap_workers", lambda run_dir: None)
    return runner_mod.Runner(tmp_path, max_runs=1, timeout_s=20, max_requests=5)


def _wait(runner, run_id, timeout=15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = runner.get(run_id)
        if body["status"] != "running":
            return body
        time.sleep(0.1)
    raise AssertionError("run did not finish")


def test_a_run_completes_with_its_answer_and_summary(runner):
    run = runner.start("list accounts")

    body = _wait(runner, run.id)

    assert body["status"] == "completed"
    assert body["exit_code"] == 0
    assert body["answer"].strip() == "answer for list accounts via"  # no proxy given
    assert body["summary"] == {"exit_reason": "completed", "task": "list accounts"}


def test_a_start_past_the_slot_cap_is_refused(runner):
    first = runner.start("sleep a while")

    assert runner.start("second") is None  # max_runs=1: the caller gets 429 and retries

    runner._runs[first.id].process.kill()
    _wait(runner, first.id)
    assert runner.start("now there is room") is not None


@pytest.fixture
def server(runner):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), runner_mod.make_handler(runner, TOKEN))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def _call(url, method="GET", body=None, token=TOKEN):
    request = urllib.request.Request(
        url, method=method, data=json.dumps(body).encode() if body else None
    )
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        with error:
            return error.code, json.loads(error.read())


def test_health_needs_no_token_but_everything_else_does(server):
    assert _call(f"{server}/health", token=None)[0] == 200
    assert _call(f"{server}/runs", "POST", {"task": "x"}, token=None)[0] == 401
    assert _call(f"{server}/runs", "POST", {"task": "x"}, token="wrong")[0] == 401


def test_bad_requests_are_refused_before_any_run_starts(server, runner):
    assert _call(f"{server}/runs", "POST", {"task": ""})[0] == 400
    assert _call(f"{server}/runs", "POST", {"task": "x" * 9000})[0] == 400
    assert _call(f"{server}/runs", "POST", {"task": "x", "model": "a b; rm -rf /"})[0] == 400
    assert _call(f"{server}/runs/../../etc/passwd")[0] == 404
    assert runner.active() == 0


def test_a_run_round_trips_over_http(server, runner):
    code, body = _call(f"{server}/runs", "POST", {"task": "get balance"})
    assert code == 202

    _wait(runner, body["id"])
    code, result = _call(f"{server}/runs/{body['id']}")

    assert code == 200
    assert result["status"] == "completed"
    assert "get balance" in result["answer"]


def test_only_the_cookbook_proxys_per_run_address_is_passed_on(server, runner):
    good = "http://10.0.0.49:7601/r/" + "a" * 32
    for bad in (
        "http://evil.example/r/" + "a" * 32,
        good + "/../x",
        "http://10.0.0.49:7601/r/short",
    ):
        assert _call(f"{server}/runs", "POST", {"task": "x", "proxy_url": bad})[0] == 400

    code, body = _call(f"{server}/runs", "POST", {"task": "use the bank", "proxy_url": good})
    assert code == 202
    assert _wait(runner, body["id"])["answer"].strip() == f"answer for use the bank via {good}"


def test_a_runs_steps_stream_through_a_cursor(server, runner):
    code, body = _call(f"{server}/runs", "POST", {"task": "two steps"})
    _wait(runner, body["id"])

    code, first = _call(f"{server}/runs/{body['id']}/events")
    assert code == 200
    assert [e["type"] for e in first["events"]] == ["tool_call", "tool_result"]
    assert first["next"] == 2 and first["status"] == "completed"

    _, rest = _call(f"{server}/runs/{body['id']}/events?after=2")
    assert rest["events"] == [] and rest["next"] == 2  # nothing new past the cursor


def test_a_finished_runs_text_files_come_back_but_not_links_hidden_or_binary(runner):
    run = runner.start("list accounts")
    _wait(runner, run.id)
    workspace = run.directory / ".decode" / "sandbox"
    (workspace / "pkg").mkdir(parents=True)
    (workspace / "main.py").write_bytes(b"print('hi')\n")
    (workspace / "pkg" / "util.py").write_text("X = 1\n")
    (workspace / ".env").write_text("SECRET=1\n")
    (workspace / ".git").mkdir()
    (workspace / ".git" / "config").write_text("[core]\n")
    (workspace / "blob.bin").write_bytes(bytes([0, 1, 2]))
    outside = run.directory / "stderr.txt"  # a host file next to the Workspace
    outside.write_text("runner secret")
    with contextlib.suppress(OSError):  # no symlink rights: the rest still checks regular files
        (workspace / "link.txt").symlink_to(outside)

    body = runner.files(run.id)

    assert [f["path"] for f in body["files"]] == ["main.py", "pkg/util.py"]
    assert body["files"][0]["content"] == "print('hi')\n"
    assert all("runner secret" not in f["content"] for f in body["files"])
    assert runner.files("0" * 32) is None


def test_an_angular_bundle_over_200_kb_comes_back_with_the_run(runner):
    run = runner.start("an angular page")
    _wait(runner, run.id)
    browser = run.directory / ".decode" / "sandbox" / "web" / "dist" / "angular" / "browser"
    browser.mkdir(parents=True)
    (browser / "main-X.js").write_text("x" * 230_000)
    (browser / "index.html").write_text("<app-root></app-root>\n")
    paths = [f["path"] for f in runner.files(run.id)["files"]]
    assert "web/dist/angular/browser/main-X.js" in paths


def test_files_come_back_over_http_only_after_the_run(server, runner):
    code, started = _call(f"{server}/runs", "POST", {"task": "sleep a while"})
    assert code == 202
    run = runner._runs[started["id"]]
    (run.directory / ".decode" / "sandbox").mkdir(parents=True)
    (run.directory / ".decode" / "sandbox" / "main.py").write_bytes(b"print(1)\n")

    assert _call(f"{server}/runs/{run.id}/files")[1]["files"] == []  # still running

    run.process.kill()
    _wait(runner, run.id)
    code, body = _call(f"{server}/runs/{run.id}/files")
    assert code == 200
    assert body["files"] == [{"path": "main.py", "content": "print(1)\n"}]
    assert _call(f"{server}/runs/{run.id}/files", token="wrong")[0] == 401


def test_a_follow_up_starts_from_the_files_it_is_given(server, runner):
    seed = [
        {"path": "td.py", "content": "print(1)\n"},
        {"path": "lib/client.py", "content": "X = 1\n"},
    ]

    code, started = _call(f"{server}/runs", "POST", {"task": "add a column", "files": seed})

    assert code == 202
    workspace = runner._runs[started["id"]].directory / ".decode" / "sandbox"
    assert (workspace / "td.py").read_bytes() == b"print(1)\n"
    assert (workspace / "lib" / "client.py").read_bytes() == b"X = 1\n"


@pytest.mark.parametrize(
    "files",
    [
        [{"path": "../escape.py", "content": "x"}],
        [{"path": "/etc/cron.d/x", "content": "x"}],
        [{"path": ".bashrc", "content": "x"}],
        [{"path": "a.py"}],
        [{"path": "a.py", "content": "x" * 1_000_001}],
        "not a list",
    ],
)
def test_seed_files_outside_the_rules_are_refused_before_any_run_starts(server, runner, files):
    assert _call(f"{server}/runs", "POST", {"task": "x", "files": files})[0] == 400
    assert runner.active() == 0


# ------------------------------------------------------------------ previews: a built app, tried in its sandbox
NL, TAB = chr(10).encode(), chr(9).encode()
APP = [
    {"path": "app.py", "content": "print(1)"},
    {"path": "templates/index.html", "content": "<p>hi</p>"},
]


class FakeDocker:
    """Stands in for the docker CLI: a container id for ``run``, an HTTP answer for a relayed request."""

    def __init__(self):
        self.calls, self.ready, self.body = [], True, b'{"ok": true}'

    def __call__(self, *args, stdin=None, timeout=60):
        import subprocess

        self.calls.append((args, stdin))
        out, code = b"", 0
        if args[0] == "run":
            out = b"c0ffee" + NL
        elif "curl" in args and "-w" in args:
            out = self.body + NL + b"200" + TAB + b"application/json"
        elif "curl" in args:
            code = 0 if self.ready else 7
        elif "tail" in args:
            out = b"ModuleNotFoundError: No module named 'flask_x'"
        return subprocess.CompletedProcess(args, code, out, b"")


@pytest.fixture
def docker(monkeypatch):
    fake = FakeDocker()
    monkeypatch.setattr(runner_mod, "_docker", fake)
    monkeypatch.setattr(runner_mod, "_preview_run_args", lambda workspace: ["run", "-d", "image"])
    monkeypatch.setattr(runner_mod, "_PREVIEW_START_WAIT_S", 0.6)
    return fake


def test_a_preview_starts_the_app_in_a_worker_and_relays_requests_inside_it(runner, docker):
    preview = runner.start_preview(APP, "python app.py", 5000)

    workspace = preview.directory / runner_mod.settings.sandbox_workspace_dir
    assert (workspace / "templates/index.html").read_text() == "<p>hi</p>"
    started = next(args for args, _ in docker.calls if args[:2] == ("exec", "-d"))
    assert started[2] == "c0ffee" and "exec python app.py" in started[-1]

    answer = runner.preview_http(preview.id, "GET", "/api/x?y=1", "", b"")
    assert answer["status"] == 200 and answer["content_type"] == "application/json"
    assert json.loads(__import__("base64").b64decode(answer["body_b64"])) == {"ok": True}
    relayed, _ = docker.calls[-1]
    # made INSIDE the container, on its loopback: no published port, and the path is one argv element
    assert (
        relayed[:3] == ("exec", "-i", "c0ffee") and relayed[-1] == "http://127.0.0.1:5000/api/x?y=1"
    )
    jar = "/tmp/preview.cookies"  # cookies carry from one request to the next: a sign-in lasts
    assert relayed[relayed.index("-b") + 1] == jar and relayed[relayed.index("-c") + 1] == jar

    runner.preview_http(preview.id, "POST", "/api/budgets", "application/json", b'{"a": 1}')
    posted, stdin = docker.calls[-1]
    assert (
        stdin == b'{"a": 1}'
        and "--data-binary" in posted
        and "Content-Type: application/json" in posted
    )


def test_a_preview_whose_app_never_answers_reports_its_log_and_leaves_nothing(runner, docker):
    docker.ready = False

    result = runner.start_preview(APP, "python app.py", 5000)

    assert "No module named 'flask_x'" in result  # the reason, for the visitor
    assert any(args[:2] == ("rm", "-f") for args, _ in docker.calls)
    assert runner._previews == {} and not list(runner.runs_dir.iterdir())


def test_previews_have_their_own_slot_cap_and_an_end(runner, docker, monkeypatch):
    first = runner.start_preview(APP, "python app.py", 5000)
    second = runner.start_preview(APP, "python app.py", 5001)
    assert runner.start_preview(APP, "python app.py", 5002) is None  # MAX_PREVIEWS

    assert runner.stop_preview(first.id) and not first.directory.exists()
    assert runner.preview_http(first.id, "GET", "/", "", b"") is None  # stopped
    assert not runner.stop_preview(first.id)

    second.expires = time.time() - 1  # its 10 minutes are over
    assert runner.preview_http(second.id, "GET", "/", "", b"") is None
    assert runner.start_preview(APP, "python app.py", 5003) is not None  # the expired one made room


def test_previews_over_http_need_the_token_and_a_well_formed_request(server, runner, docker):
    assert _call(f"{server}/previews", "POST", {"files": APP}, token=None)[0] == 401
    good = {"files": APP, "command": "python app.py", "port": 5000}
    for bad in (
        {**good, "files": []},
        {**good, "command": "python app.py" + chr(10) + "curl evil"},
        {**good, "port": 80},
        {**good, "files": [{"path": "../x", "content": ""}]},
    ):
        assert _call(f"{server}/previews", "POST", bad)[0] == 400
    assert runner._previews == {}

    code, made = _call(f"{server}/previews", "POST", good)
    assert code == 201 and made["expires_in"] == 600
    relay = f"{server}/previews/{made['id']}/http"

    assert _call(relay, "POST", {"method": "GET", "path": "/api/x"})[1]["status"] == 200
    assert _call(relay, "POST", {"method": "GET", "path": "/a b"})[0] == 400  # not a clean path
    assert _call(relay, "POST", {"method": "TRACE", "path": "/"})[0] == 400
    assert (
        _call(f"{server}/previews/{'0' * 32}/http", "POST", {"method": "GET", "path": "/"})[0]
        == 404
    )
    assert _call(f"{server}/previews/{made['id']}", "DELETE")[0] == 200
    assert _call(relay, "POST", {"method": "GET", "path": "/"})[0] == 404


def test_a_build_with_no_server_gets_a_worker_and_no_app(runner, docker):
    preview = runner.start_preview(APP, None, None)

    assert preview.port is None and preview.id in runner._previews
    assert not any(args[:2] == ("exec", "-d") for args, _ in docker.calls)  # nothing to start
    answer = runner.preview_http(preview.id, "GET", "/", "", b"")
    assert answer["status"] == 502  # there is no app to ask


ECHO_SHELL = "import sys; [sys.stdout.write('got ' + line.strip() + chr(10)) for line in sys.stdin]"


@pytest.fixture
def shell(monkeypatch):
    """A stand-in for the shell in the container: it answers each line typed into it."""
    import subprocess

    opened = []

    def open_shell(container):
        opened.append(container)
        return subprocess.Popen(
            [sys.executable, "-u", "-c", ECHO_SHELL],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0,
        )  # fmt: skip

    monkeypatch.setattr(runner_mod, "_open_shell", open_shell)
    return opened


def _text(answer):
    return __import__("base64").b64decode(answer["data_b64"]).decode()


def test_a_preview_terminal_takes_input_and_gives_output_by_offset(runner, docker, shell):
    preview = runner.start_preview(APP, None, None)

    first = runner.terminal(preview.id, b"hello" + NL, 0, 10)
    assert shell == ["c0ffee"]  # the shell runs in the preview's own container
    assert first["from"] == 0 and "got hello" in _text(first) and first["alive"]
    seen = len(_text(first).encode())

    quiet = runner.terminal(preview.id, b"", seen, 0.05)  # nothing new: an empty read, not a repeat
    assert quiet == {"from": seen, "data_b64": "", "alive": True}
    more = runner.terminal(preview.id, b"again" + NL, seen, 10)
    assert more["from"] == seen and _text(more).strip() == "got again"
    assert "got hello" in _text(runner.terminal(preview.id, b"", 0, 0))  # a reader that starts over

    old = preview.terminal.process
    old.stdin.close()  # the shell exits (the visitor typed "exit")
    old.wait(timeout=10)
    assert runner.terminal(preview.id, b"new" + NL, 0, 0)["alive"]  # the next use opens a new one
    assert len(shell) == 2

    process = preview.terminal.process
    runner.stop_preview(preview.id)
    assert process.wait(timeout=10) is not None  # stopped with the preview
    assert runner.terminal(preview.id, b"", 0, 0) is None
    deadline = time.time() + 10
    while not (old.stdout.closed and process.stdout.closed) and time.time() < deadline:
        time.sleep(0.02)
    assert old.stdout.closed and process.stdout.closed  # no pipe is left open


def test_the_shell_is_resized_once_when_the_window_size_changes(runner, docker, shell):
    preview = runner.start_preview(APP, None, None)

    first = _text(runner.terminal(preview.id, b"a" + NL, 0, 10, (120, 40)))
    assert "got \x1b]resize;120;40\x07a" in first  # the stand-in shell echoes what reached it: the size, then the line
    seen = len(first.encode())
    again = _text(runner.terminal(preview.id, b"b" + NL, seen, 10, (120, 40)))
    assert "resize" not in again and "got b" in again  # the same size is not sent twice
    seen += len(again.encode())
    assert "resize;100;30" in _text(runner.terminal(preview.id, b"c" + NL, seen, 10, (100, 30)))


@pytest.mark.skipif(sys.platform == "win32", reason="the wrapper needs a POSIX pty and bash")
def test_the_terminal_wrapper_sets_the_size_the_resize_asks_for():
    import subprocess

    shell = subprocess.run(
        [sys.executable, "-c", runner_mod._TERM_SHELL], input=runner_mod._TERM_RESIZE % (100, 30) + b"stty size\nexit\n",
        capture_output=True, timeout=20, env={"PATH": "/usr/bin:/bin", "TERM_PS1": "$ "},
    )  # fmt: skip
    assert b"30 100" in shell.stdout and b"resize" not in shell.stdout  # applied, and not typed into the shell


def test_the_terminal_over_http_needs_a_well_formed_request(server, runner, docker, shell):
    _, made = _call(f"{server}/previews", "POST", {"files": APP})  # no command, no port: a terminal
    term = f"{server}/previews/{made['id']}/term"

    code, answer = _call(term, "POST", {"input_b64": "aGkK", "seen": 0, "wait_ms": 10_000})
    assert code == 200 and "got hi" in _text(answer)
    for bad in ({"input_b64": "!!"}, {"seen": -1}, {"seen": "0"}, {"wait_ms": "1"}, {"cols": 80}, {"cols": 9000, "rows": 24}):
        assert _call(term, "POST", bad)[0] == 400
    assert _call(term, "POST", {}, token=None)[0] == 401
    assert _call(f"{server}/previews/{'0' * 32}/term", "POST", {})[0] == 404
    assert _call(f"{server}/previews", "POST", {"files": APP, "command": "python app.py"})[0] == 400


@pytest.mark.skipif(sys.platform == "win32", reason="the docker backend is POSIX-only")
def test_a_preview_worker_gets_the_same_isolation_as_a_runs_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_mod.settings, "sandbox_docker_runtime", "runsc")
    monkeypatch.setattr(runner_mod.settings, "sandbox_docker_network", "bancs-only")

    args = runner_mod._preview_run_args(tmp_path)

    assert args[args.index("--runtime") : args.index("--runtime") + 2] == ["--runtime", "runsc"]
    assert args[args.index("--network") : args.index("--network") + 2] == [
        "--network",
        "bancs-only",
    ]
    assert "--read-only" in args and "--cap-drop" in args
    assert not any(a in ("-p", "--publish", "-P") for a in args)  # nothing is published


def test_the_runner_refuses_to_start_without_the_docker_sandbox(monkeypatch):
    from pydantic import SecretStr

    from decode import runner as runner_module

    monkeypatch.setattr(runner_module.settings, "runner_token", SecretStr("x" * 40))
    monkeypatch.setattr(runner_module.settings, "sandbox_mode", "none")
    monkeypatch.setattr("sys.argv", ["decode.runner"])

    with pytest.raises(SystemExit, match="SANDBOX_MODE=docker"):
        runner_module.main()


def test_a_finished_run_can_be_saved_as_a_project_through_the_runner(runner, server, tmp_path, monkeypatch):
    # docs/workspaces-plan.md §2a: the runner serves /projects/<user>/... with the same token.
    monkeypatch.setattr(runner_mod.settings, "runner_workspaces_dir", tmp_path / "workspaces")
    proxy = "http://10.0.0.49:7601/r/abc"
    run = runner.start("build it", None, proxy)
    _wait(runner, run.id)
    workspace = run.directory / runner_mod.settings.sandbox_workspace_dir
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "app.py").write_bytes(f"URL = '{proxy}/Core'\n".encode())

    assert _call(f"{server}/projects/alice", token=None)[0] == 401
    status, saved = _call(f"{server}/projects/alice", "POST",
                          {"name": "loans", "run": run.id, "bank_root": "https://bank.example"})
    assert status == 201 and saved == {"name": "loans", "skipped": [], "skipped_count": 0}
    status, file = _call(f"{server}/projects/alice/loans/file?path=app.py")
    assert status == 200 and file["content"] == "URL = 'https://bank.example/Core'\n"
    status, put = _call(f"{server}/projects/alice/loans/file?path=src%2Fnew.py", "PUT", {"content": "x = 1\n"})
    assert status == 200 and put["paths"] == ["src/new.py"]
    assert _call(f"{server}/projects/alice/loans", "PATCH", {"name": "Bad"})[1]["error"] == "bad_project_name"
    assert _call(f"{server}/projects/alice/loans", "DELETE")[0] == 200


_FAKE_AGENT = (
    "import sys, pathlib\n"
    f"ws = pathlib.Path({str(runner_mod.settings.sandbox_workspace_dir)!r})\n"
    "assert (ws / '.git').is_dir()\n"
    "(ws / 'agent.py').write_text('print(1)' + chr(10))\n"
    "print('changed')\n"
)


def test_a_run_on_a_project_works_on_a_clone_and_ends_in_review(tmp_path, monkeypatch):
    # docs/workspaces-plan.md §4: one clone per run; the project's main is untouched until review.
    from decode import projects

    monkeypatch.setattr(runner_mod, "_decode_cmd", lambda: [sys.executable, "-c", _FAKE_AGENT])
    monkeypatch.setattr(runner_mod, "reap_workers", lambda run_dir: None)
    monkeypatch.setattr(runner_mod.settings, "runner_workspaces_dir", tmp_path / "workspaces")
    runner = runner_mod.Runner(tmp_path / "runs", max_runs=2, timeout_s=20, max_requests=5)
    source = tmp_path / "src"
    source.mkdir()
    (source / "app.py").write_text("x = 1\n")
    projects.create_from(tmp_path / "workspaces", "alice", "loans", source, "first")
    directory = tmp_path / "workspaces" / "alice" / "loans"

    run = runner.start("add agent.py", None, "", None, ("alice", "loans"), "")
    with pytest.raises(projects.ProjectError) as busy:
        runner.start("again", None, "", None, ("alice", "loans"), "")
    assert busy.value.code == "project_busy"
    body = _wait(runner, run.id)

    assert body["status"] == "completed", body["stderr_tail"]
    assert projects.pending_review(directory) == run.id
    assert not (directory / "agent.py").exists()  # main waits for the user's review
    assert runner.locked("alice", "loans") == {"agent.py"}
    with pytest.raises(projects.ProjectError) as waiting:
        runner.start("next", None, "", None, ("alice", "loans"), "")
    assert waiting.value.code == "review_pending"


_FAKE_BUILDER_OR_REVIEWER = (
    "import json, pathlib, sys\n"
    "args = sys.argv[1:]\n"
    "reviewer = '--model' in args\n"
    f"ws = pathlib.Path({str(runner_mod.settings.sandbox_workspace_dir)!r})\n"
    "summary = args[args.index('--summary-json') + 1]\n"
    "open(summary, 'w').write(json.dumps({'cost_usd': 0.4 if reviewer else 0.1}))\n"
    "if reviewer:\n"
    "    assert (ws / 'agent.py').read_text().startswith('print(')  # it sees the change it reviews\n"
    "    (ws / 'agent.py').write_text('the reviewer edits nothing that is kept')\n"
    "    found = {'verdict': 'One problem.', 'findings': [{'severity': 'must_fix', 'file': 'agent.py', 'line': 1,\n"
    "             'problem': 'Prints 1.'}]}\n"
    "    print('Read it.' + chr(10) + '```json ' + json.dumps(found) + ' ```')\n"
    "else:\n"
    "    (ws / 'agent.py').write_text(('print(2)' if 'fix' in args[1] else 'print(1)') + chr(10))\n"
)


def test_an_independent_reviewer_reads_each_change_and_a_fix_run_replaces_it(tmp_path, monkeypatch):
    from decode import projects

    monkeypatch.setattr(runner_mod, "_decode_cmd", lambda: [sys.executable, "-c", _FAKE_BUILDER_OR_REVIEWER])
    monkeypatch.setattr(runner_mod, "reap_workers", lambda run_dir: None)
    monkeypatch.setattr(runner_mod.settings, "runner_workspaces_dir", tmp_path / "workspaces")
    runner = runner_mod.Runner(tmp_path / "runs", max_runs=2, timeout_s=20, max_requests=5)
    source = tmp_path / "src"
    source.mkdir()
    (source / "app.py").write_text("x = 1\n")
    projects.create_from(tmp_path / "workspaces", "alice", "loans", source, "first")
    directory = tmp_path / "workspaces" / "alice" / "loans"

    run = runner.start("add agent.py", None, "", None, ("alice", "loans"), "")
    body = _wait(runner, run.id)
    assert body["status"] == "completed", body["stderr_tail"]
    review = projects.load_review(directory, run.id)
    assert review["status"] == "done" and review["findings"][0]["problem"] == "Prints 1."
    assert review["model"] == "claude-opus-5-5" and review["cost_usd"] == 0.4
    assert body["summary"]["cost_usd"] == pytest.approx(0.5)  # the review counts against the budget too
    assert projects.git(directory, "show", f"refs/review/{run.id}:agent.py").strip() == "print(1)"  # its edit is gone
    assert not (tmp_path / "runs" / f"{run.id}-review").exists()

    with pytest.raises(projects.ProjectError) as other:
        runner.start("fix", None, "", None, ("alice", "loans"), "", "c" * 32)
    assert other.value.code == "review_pending"
    fix = runner.start("fix the findings", None, "", None, ("alice", "loans"), "", run.id)
    assert _wait(runner, fix.id)["status"] == "completed"
    assert projects.pending_review(directory) == fix.id and projects.load_review(directory, run.id) is None
    assert projects.git(directory, "show", f"refs/review/{fix.id}:agent.py").strip() == "print(2)"
    assert projects.load_review(directory, fix.id)["status"] == "done"  # the fixed change is reviewed again


_FAKE_BUILDER_OR_NOTE_KEEPER = (
    "import json, pathlib, sys\n"
    "args = sys.argv[1:]\n"
    f"ws = pathlib.Path({str(runner_mod.settings.sandbox_workspace_dir)!r})\n"
    "summary = args[args.index('--summary-json') + 1]\n"
    "open(summary, 'w').write(json.dumps({'cost_usd': 0.03}))\n"
    "if 'AGENTS.md of the project loans' in args[1]:\n"
    "    assert args[args.index('--model') + 1] == 'claude-haiku-5-5'\n"
    "    assert 'add agent.py' in args[1] and '--agents-md AGENTS.md agent.py' in args[1]\n"
    "    (ws / 'AGENTS.md').write_text('# loans' + chr(10) + '- Layout: app.py starts it, agent.py prints.' + chr(10))\n"
    "    (ws / 'app.py').write_text('the note keeper changes nothing else that is kept')\n"
    "else:\n"
    "    (ws / 'agent.py').write_text('print(1)' + chr(10))\n"
)


def test_an_accepted_change_gets_agents_md_updated_in_its_own_commit(tmp_path, monkeypatch):
    from decode import projects

    monkeypatch.setattr(runner_mod, "_decode_cmd", lambda: [sys.executable, "-c", _FAKE_BUILDER_OR_NOTE_KEEPER])
    monkeypatch.setattr(runner_mod, "reap_workers", lambda run_dir: None)
    monkeypatch.setattr(runner_mod.settings, "runner_workspaces_dir", tmp_path / "workspaces")
    monkeypatch.setattr(runner_mod.settings, "runner_review_model", "")
    runner = runner_mod.Runner(tmp_path / "runs", max_runs=2, timeout_s=20, max_requests=5)
    source = tmp_path / "src"
    source.mkdir()
    (source / "app.py").write_text("x = 1\n")
    projects.create_from(tmp_path / "workspaces", "alice", "loans", source, "first")
    directory = tmp_path / "workspaces" / "alice" / "loans"
    run = runner.start("add agent.py", None, "", None, ("alice", "loans"), "")
    assert _wait(runner, run.id)["status"] == "completed"

    done = projects._decide(tmp_path / "workspaces", "alice", "loans", {"run": run.id, "accept": ["agent.py"]},
                            None, runner.update_agents_md)
    assert done["agents_md"] == "updating"
    deadline = time.time() + 20
    while runner.running_on("alice", "loans") and time.time() < deadline:
        time.sleep(0.1)
    assert projects.git(directory, "log", "-1", "--format=%s").strip() == f"Update AGENTS.md after run {run.id[:8]} ($0.03)"
    assert (directory / "AGENTS.md").read_text().startswith("# loans")
    assert (directory / "app.py").read_text() == "x = 1\n"  # only AGENTS.md is taken from the update
    assert not (tmp_path / "runs" / f"{run.id}-agents-md").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="the docker backend is POSIX-only")
def test_act_runs_a_pipeline_with_a_runs_isolation_and_no_docker_socket(monkeypatch):
    import shlex

    monkeypatch.setattr(runner_mod.settings, "sandbox_docker_runtime", "runsc")
    args = runner_mod._act_args("decode-pipeline=x")
    flag = lambda name: args[args.index(name) + 1]  # noqa: E731
    assert flag("-W") == ".ci/pipeline.yml" and flag("--network") == "none"
    assert flag("--container-daemon-socket") == "-" and flag("--container-options-policy") == "restrict"
    assert "--action-offline-mode" in args and "--pull=false" in args and "--bind" in args
    options = shlex.split(flag("--container-options"))
    assert {"--cap-drop", "ALL", "no-new-privileges", "runsc", "decode-pipeline=x"} <= set(options)
    assert "--privileged" not in options
    envs = {args[i + 1] for i, a in enumerate(args) if a == "--env"}
    assert envs == {"PYTHONPYCACHEPREFIX=/tmp/pycache", "PYTEST_ADDOPTS=-p no:cacheprovider"}


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_the_jobs_copy_is_open_to_the_jobs_user(tmp_path):
    (tmp_path / "tests").mkdir(mode=0o700)
    (tmp_path / "tests" / "test_app.py").write_text("def test_x(): pass\n")
    (tmp_path / "tests" / "test_app.py").chmod(0o600)
    runner_mod._open_to_the_job(tmp_path)
    assert (tmp_path / "tests").stat().st_mode & 0o777 == 0o777
    assert (tmp_path / "tests" / "test_app.py").stat().st_mode & 0o666 == 0o666


def test_a_commit_saved_while_a_pipeline_runs_waits_and_runs_next(tmp_path, monkeypatch, docker):
    from decode import projects

    project = tmp_path / "work" / "loans"
    projects.init_repo(project)
    (project / "a.py").write_text("x = 1\n")
    first = projects.commit_all(project, "one", "alice")
    (project / "a.py").write_text("x = 2\n")
    second = projects.commit_all(project, "two", "alice")
    (project / "a.py").write_text("x = 3\n")
    third = projects.commit_all(project, "three", "alice")
    monkeypatch.setattr(runner_mod.shutil, "which", lambda name: "/usr/bin/act")
    monkeypatch.setattr(runner_mod, "_act_args", lambda label: [sys.executable, "-c", "import time; time.sleep(1)"])
    runner = runner_mod.Runner(tmp_path / "runs", max_runs=1, timeout_s=20, max_requests=5)

    assert runner.start_pipeline(project, first)["status"] == "running"
    assert runner.start_pipeline(project, second)["status"] == "queued"
    assert runner.start_pipeline(project, third)["status"] == "queued"  # only the newest waits
    deadline = time.time() + 15
    while time.time() < deadline and ((projects.load_pipeline(project, third) or {}).get("status") in (None, "running")):
        time.sleep(0.1)
    assert projects.load_pipeline(project, first)["status"] != "running"
    assert projects.load_pipeline(project, second) is None
    assert projects.load_pipeline(project, third)["status"] != "running"


# ---------------------------------------------------------------- the independent checks (docs/build-acceptance-tests-plan.md)
_CHECK_URL = "http://10.0.0.49:7601/r/" + "c" * 32
_FAKE_BUILDER_OR_WRITER = (
    "import json, os, pathlib, sys\n"
    "args = sys.argv[1:]\n"
    f"ws = pathlib.Path({str(runner_mod.settings.sandbox_workspace_dir)!r})\n"
    "summary = args[args.index('--summary-json') + 1]\n"
    "writer = 'independent test writer' in args[1]\n"
    "open(summary, 'w').write(json.dumps({'cost_usd': 0.2 if writer else 0.1}))\n"
    "if writer:\n"
    "    assert sorted(p.name for p in ws.iterdir()) == ['SPEC.md']  # no code, no tests\n"
    f"    assert os.environ['BANCS_PROXY_URL'] == {_CHECK_URL!r} and os.environ['BANCS_ROLE'] == 'checks'\n"
    "    assert args[args.index('--model') + 1] == 'claude-sonnet-5-5'\n"
    "    (ws / 'tests' / 'acceptance').mkdir(parents=True)\n"
    "    (ws / 'tests' / 'acceptance' / 'test_acceptance.py').write_text('def test_r1_lists(): pass' + chr(10))\n"
    "    (ws / 'app.py').write_text('never taken')\n"
    "else:\n"
    "    ws.mkdir(parents=True, exist_ok=True)\n"
    "    (ws / 'SPEC.md').write_text('R1 List the accounts.' + chr(10))\n"
    "    (ws / 'app.py').write_text('print(1)' + chr(10))\n"
)


def test_an_open_build_gets_independent_checks_written_blind_and_run_read_only(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_mod, "_decode_cmd", lambda: [sys.executable, "-c", _FAKE_BUILDER_OR_WRITER])
    monkeypatch.setattr(runner_mod, "reap_workers", lambda run_dir: None)
    ran = []

    def run_tests(self, workspace, checks=None):
        ran.append(checks)
        if checks is None:
            return None  # the build left no tests of its own
        assert (workspace / "tests" / "acceptance" / "bankcheck.py").is_file()
        return {"status": "failed", "counts": {"passed": 0, "failed": 1}, "untested": [], "output": "",
                "tests": [{"name": "tests/acceptance/test_acceptance.py::test_r1_lists", "outcome": "failed",
                           "requirement": "R1", "requirement_text": "List the accounts."}]}

    monkeypatch.setattr(runner_mod.Runner, "_run_tests", run_tests)
    runner = runner_mod.Runner(tmp_path / "runs", max_runs=2, timeout_s=20, max_requests=5)
    run = runner.start("list the accounts", None, "http://10.0.0.49:7601/r/" + "p" * 32, None, None, "", "", _CHECK_URL)
    body = _wait(runner, run.id)
    assert body["status"] == "completed" and body["phase"] == "", body["stderr_tail"]
    assert ran == [run]  # only the checks, on the checks' proxy (a plain run's own tests are not shown)
    assert body["acceptance"]["counts"]["failed"] == 1 and body["acceptance"]["cost_usd"] == 0.2
    assert body["acceptance"]["paths"] == ["tests/acceptance/test_acceptance.py", "tests/acceptance/bankcheck.py",
                                           "tests/acceptance/.checks.sha256"]
    assert body["summary"]["cost_usd"] == pytest.approx(0.3)  # the writer counts against the budget too
    workspace = run.directory / runner_mod.settings.sandbox_workspace_dir
    assert (workspace / "app.py").read_text() == "print(1)\n"  # the writer's own files never reach the build
    assert not (tmp_path / "runs" / f"{run.id}-checks").exists()


def test_a_script_or_a_run_without_the_checks_address_gets_no_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_mod, "_decode_cmd", lambda: [sys.executable, "-c", _FAKE_BUILDER_OR_WRITER])
    monkeypatch.setattr(runner_mod, "reap_workers", lambda run_dir: None)
    monkeypatch.setattr(runner_mod.Runner, "_run_tests", lambda self, workspace, checks=None: None)
    runner = runner_mod.Runner(tmp_path / "runs", max_runs=2, timeout_s=20, max_requests=5)
    run = runner.start("list the accounts", None, "", None)
    assert _wait(runner, run.id)["acceptance"] is None
    assert not (tmp_path / "runs" / f"{run.id}-checks").exists()


def test_the_checks_address_must_be_the_proxys_own(server, runner):
    status, body = _call(f"{server}/runs", "POST", {"task": "t", "check_proxy_url": "http://evil.example/r/" + "a" * 32})
    assert status == 400 and "check_proxy_url" in body["error"]
