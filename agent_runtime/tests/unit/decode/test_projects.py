"""Build & run projects on the sandbox host (APICookbook docs/workspaces-plan.md §2-§3)."""

import base64
import io
import json
import os
import zipfile

import pytest

from decode import projects, runner

PROXY = "http://10.0.0.49:7601/r/tok"
BANK = "https://demoapps.tcsbancs.com"


@pytest.fixture
def env(tmp_path):
    root = tmp_path / "workspaces"
    run = tmp_path / "run" / "workspace"
    (run / "static").mkdir(parents=True)
    (run / "app.py").write_bytes(f'BASE = "{PROXY}/Core"\n'.encode())
    (run / "static" / "index.html").write_text("<p>hi</p>\n")
    (run / ".hidden").write_text("not copied\n")
    runs = {"r1": (run, PROXY)}
    locks: dict[tuple[str, str], set[str]] = {}
    busy: set[tuple[str, str]] = set()

    def call(method, path, query=None, body=None):
        parts = [p for p in path.split("/") if p]
        return projects.handle(method, parts, query or {}, body, root, runs.get,
                               lambda u, p: locks.get((u, p), set()), running=lambda u, p: (u, p) in busy)

    call.root, call.locks, call.busy = root, locks, busy
    return call


def _saved(env, name="loans"):
    status, body = env("POST", "alice", body={"name": name, "run": "r1", "bank_root": BANK})
    assert status == 201, body
    return name


def test_a_finished_run_becomes_a_project_with_the_bank_address_and_one_commit(env):
    _saved(env)
    status, listing = env("GET", "alice")
    assert status == 200 and [p["name"] for p in listing["projects"]] == ["loans"]
    _, file = env("GET", "alice/loans/file", {"path": "app.py"})
    assert file["content"] == f'BASE = "{BANK}/Core"\n'  # the run's proxy address is not kept
    _, tree = env("GET", "alice/loans/tree")
    assert sorted(f["path"] for f in tree["files"]) == [".gitignore", "app.py", "static/index.html"]
    _, log = env("GET", "alice/loans/history")
    assert [c["message"] for c in log["commits"]] == ["Saved from run r1"]
    assert log["commits"][0]["author"] == "alice"


def test_names_are_checked_and_projects_are_per_user(env):
    assert env("POST", "alice", body={"name": "Bad Name", "run": "r1"})[1]["error"] == "bad_project_name"
    assert env("GET", "../etc")[1]["error"] == "bad_user_name"
    assert env("POST", "alice", body={"name": "x", "run": "nope"})[0] == 404
    _saved(env)
    assert env("POST", "alice", body={"name": "loans", "run": "r1"})[0] == 409
    assert env("GET", "bob/loans/tree")[0] == 404  # bob cannot reach alice's project
    assert env("GET", "bob")[1] == {"projects": []}


@pytest.mark.parametrize("bad", ["../x", "/etc/passwd", ".git/config", "a/../../x", "a\\b", "", ".GIT/x"])
def test_a_path_cannot_leave_the_project_or_touch_git(env, bad):
    _saved(env)
    for method, route in (("GET", "file"), ("PUT", "file"), ("DELETE", "file")):
        status, body = env(method, f"alice/loans/{route}", {"path": bad}, {"content": "x"})
        assert status == 400 and body["error"] == "bad_path", (method, bad)


@pytest.mark.skipif(os.name == "nt", reason="symlinks need extra rights on Windows")
def test_a_link_is_never_followed(env, tmp_path):
    _saved(env)
    secret = tmp_path / "secret.txt"
    secret.write_text("host secret")
    (env.root / "alice" / "loans" / "peek").symlink_to(secret)
    assert env("GET", "alice/loans/file", {"path": "peek"})[1]["error"] == "bad_path"
    assert env("PUT", "alice/loans/file", {"path": "peek"}, {"content": "x"})[1]["error"] == "bad_path"
    assert secret.read_text() == "host secret"


def test_each_change_is_a_commit_and_can_be_restored_or_undone(env):
    _saved(env)
    assert env("PUT", "alice/loans/file", {"path": "app.py"}, {"content": "v2\n"})[0] == 200
    assert env("POST", "alice/loans/move", body={"from": "static", "to": "web"})[0] == 200
    assert env("DELETE", "alice/loans/file", {"path": "web/index.html"})[0] == 200
    _, log = env("GET", "alice/loans/history")
    assert [c["message"] for c in log["commits"]] == [
        "Delete web/index.html", "Move static to web", "Edit app.py", "Saved from run r1"]
    first = log["commits"][-1]["commit"]
    edit = log["commits"][2]["commit"]
    _, shown = env("GET", "alice/loans/diff", {"commit": edit})
    assert shown["files"] == [{"path": "app.py", "added": 1, "removed": 1}] and "+v2" in shown["patch"]
    env("POST", "alice/loans/restore", body={"path": "app.py", "commit": first})
    assert env("GET", "alice/loans/file", {"path": "app.py"})[1]["content"].startswith("BASE")
    status, _undone = env("POST", "alice/loans/restore", body={"revert": log["commits"][0]["commit"]})
    assert status == 200 and env("GET", "alice/loans/file", {"path": "web/index.html"})[0] == 200
    assert env("GET", "alice/loans/diff", {"commit": "zz"})[0] == 400


def test_upload_folders_search_and_zip(env):
    _saved(env)
    data = base64.b64encode(b"\x89PNG\0binary").decode()
    status, up = env("POST", "alice/loans/upload", body={"files": [
        {"path": "img/logo.png", "content_b64": data}, {"path": "notes.md", "content": "find ME here\n"}]})
    assert status == 200 and up["paths"] == ["img/logo.png", "notes.md"]
    assert env("GET", "alice/loans/file", {"path": "img/logo.png"})[1]["text"] is False
    assert env("POST", "alice/loans/folder", body={"path": "empty/inner"})[0] == 201
    _, tree = env("GET", "alice/loans/tree")
    assert {"empty", "empty/inner", "img", "static"} <= set(tree["folders"])
    _, found = env("GET", "alice/loans/search", {"q": "find me"})
    assert found["hits"] == [{"path": "notes.md", "line": 1, "text": "find ME here"}]
    _, found = env("GET", "alice/loans/search", {"q": "B[A-Z]SE", "regex": "1"})
    assert [h["path"] for h in found["hits"]] == ["app.py"]
    _, zipped = env("GET", "alice/loans/zip")
    names = zipfile.ZipFile(io.BytesIO(base64.b64decode(zipped["zip_b64"]))).namelist()
    assert "loans/app.py" in names and not any("/.git/" in n for n in names)


def test_limits(env, monkeypatch):
    _saved(env)
    monkeypatch.setattr(projects, "MAX_FILE_BYTES", 10)
    big = env("PUT", "alice/loans/file", {"path": "big.txt"}, {"content": "x" * 11})
    assert big[0] == 413 and big[1]["error"] == "file_too_big"
    monkeypatch.setattr(projects, "MAX_FILE_BYTES", 20_000_000)
    monkeypatch.setattr(projects, "MAX_USER_BYTES", 1)
    assert env("PUT", "alice/loans/file", {"path": "more.txt"}, {"content": "hello"})[1]["error"] == "over_quota"
    monkeypatch.setattr(projects, "MAX_USER_BYTES", 1_000_000_000)
    monkeypatch.setattr(projects, "MAX_PROJECTS", 1)
    assert env("POST", "alice", body={"name": "two", "run": "r1"})[1]["error"] == "too_many_projects"


def test_files_the_agent_is_changing_are_locked(env):
    _saved(env)
    env.locks[("alice", "loans")] = {"app.py", "static/index.html"}
    for method, route, query, body in (
        ("PUT", "file", {"path": "app.py"}, {"content": "x"}),
        ("DELETE", "file", {"path": "static"}, None),
        ("POST", "move", {}, {"from": "app.py", "to": "b.py"}),
    ):
        status, answer = env(method, f"alice/loans/{route}", query, body)
        assert status == 409 and answer["error"] == "agent_editing", route
    assert env("PUT", "alice/loans/file", {"path": "other.py"}, {"content": "ok"})[0] == 200


def test_rename_and_delete(env):
    _saved(env)
    assert env("PATCH", "alice/loans", body={"name": "collect"})[0] == 200
    assert env("GET", "alice/loans/tree")[0] == 404
    assert env("DELETE", "alice/collect")[0] == 200
    assert env("GET", "alice")[1] == {"projects": []}
    assert not (env.root / "alice" / "collect").exists()


# ---------------------------------------------------------------- phase 3: runs on a project, and review


def _agent_run(env, tmp_path, run_id="a" * 32):
    """A run's clone with the bank address swapped in, changed as an agent would, then parked for review."""
    directory = env.root / "alice" / "loans"
    workspace = tmp_path / "runs" / run_id / "workspace"
    workspace.parent.mkdir(parents=True)
    base = projects.clone_for_run(directory, workspace, (BANK, PROXY))
    assert (workspace / "app.py").read_text() == f'BASE = "{PROXY}/Core"\n'  # the run sees its proxy
    assert projects.git(workspace, "status", "--porcelain") == ""  # ...without it looking like an edit
    (workspace / "app.py").write_bytes(f'BASE = "{PROXY}/Core"\nTIMEOUT = 30\n'.encode())
    projects.commit_all(workspace, "the agent commits on its own", "agent")
    (workspace / "new.py").write_bytes(b"print('new')\n")
    (workspace / "static" / "index.html").unlink()
    assert projects.finish_run(directory, workspace, run_id, "add a timeout\nmore", (PROXY, BANK))
    history = projects.git(directory, "log", "-p", f"{base}..refs/review/{run_id}")
    assert PROXY not in history and history.count("\ncommit ") == 0  # one commit, no proxy anywhere
    return directory, base, run_id


def test_a_runs_changes_wait_for_review_with_the_bank_address_back(env, tmp_path):
    _saved(env)
    directory, base, run_id = _agent_run(env, tmp_path)
    assert projects.pending_review(directory) == run_id
    assert env("GET", "alice/loans/file", {"path": "app.py"})[1]["content"] == f'BASE = "{BANK}/Core"\n'  # main unchanged
    status, listing = env("GET", "alice/loans/review", {"run": run_id})
    assert status == 200 and listing["base"] == base
    assert [(f["path"], f["status"], f["clash"]) for f in listing["files"]] == [
        ("app.py", "changed", False), ("new.py", "added", False), ("static/index.html", "deleted", False)]
    _, one = env("GET", "alice/loans/review-diff", {"run": run_id, "path": "app.py"})
    assert one["before"] == f'BASE = "{BANK}/Core"\n' and one["agent"] == f'BASE = "{BANK}/Core"\nTIMEOUT = 30\n'
    _, log = env("GET", "alice/loans/history")
    assert len(log["commits"]) == 1  # the agent's commit is not on main


def test_accept_some_files_and_the_rest_are_rejected(env, tmp_path):
    _saved(env)
    directory, _, run_id = _agent_run(env, tmp_path)
    status, done = env("POST", "alice/loans/review", body={"run": run_id, "accept": ["new.py", "static/index.html"]})
    assert status == 200 and done["rejected"] == ["app.py"]
    assert env("GET", "alice/loans/file", {"path": "new.py"})[1]["content"] == "print('new')\n"
    assert env("GET", "alice/loans/file", {"path": "static/index.html"})[0] == 404  # the accepted delete
    assert "TIMEOUT" not in env("GET", "alice/loans/file", {"path": "app.py"})[1]["content"]
    assert projects.pending_review(directory) is None
    _, log = env("GET", "alice/loans/history")
    assert log["commits"][0]["message"].startswith(f"Accept run {run_id}: new.py") and log["commits"][0]["author"] == "alice"
    assert env("GET", "alice/loans/review", {"run": run_id})[0] == 404  # closed; kept as refs/runs for 7 days
    assert projects.git(directory, "rev-parse", "--verify", f"refs/runs/{run_id}").strip()


def test_a_file_the_user_also_changed_needs_a_choice(env, tmp_path):
    _saved(env)
    _directory, _, run_id = _agent_run(env, tmp_path)
    projects.write_files(env.root, "alice", "loans", [("app.py", b"MINE = 1\n")], "Edit app.py")  # during the run
    _, listing = env("GET", "alice/loans/review", {"run": run_id})
    assert {f["path"]: f["clash"] for f in listing["files"]}["app.py"] is True
    _, one = env("GET", "alice/loans/review-diff", {"run": run_id, "path": "app.py"})
    assert one["mine"] == "MINE = 1\n"
    refused = env("POST", "alice/loans/review", body={"run": run_id, "accept": ["app.py"]})
    assert refused[0] == 409 and refused[1]["error"] == "needs_choice"
    ok = env("POST", "alice/loans/review", body={"run": run_id, "accept": ["app.py"], "resolved": {"app.py": "BOTH = 1\n"}})
    assert ok[0] == 200
    assert env("GET", "alice/loans/file", {"path": "app.py"})[1]["content"] == "BOTH = 1\n"


def test_reject_all_closes_the_review_and_nothing_changes(env, tmp_path):
    _saved(env)
    directory, _, run_id = _agent_run(env, tmp_path)
    assert env("POST", "alice/loans/review", body={"run": run_id, "accept": []})[1]["commit"] is None
    assert projects.pending_review(directory) is None
    assert env("GET", "alice/loans/history")[1]["commits"][0]["message"] == "Saved from run r1"


def test_files_waiting_for_review_and_files_the_agent_writes_are_known(env, tmp_path):
    _saved(env)
    directory, _, run_id = _agent_run(env, tmp_path)
    assert projects.review_paths(directory, run_id) == {"app.py", "new.py", "static/index.html"}
    env.locks[("alice", "loans")] = {"app.py"}
    _, tree = env("GET", "alice/loans/tree")
    assert tree["review"] == run_id and tree["locked"] == ["app.py"]  # the page marks and locks these
    events = tmp_path / "events.jsonl"
    events.write_text("\n".join([
        '{"type": "tool_call", "tool": "write", "args": "{\\"path\\": \\"/workspace/src/a.py\\", \\"content\\": \\"x'
        + "y" * 5000 + '"}',  # cut mid-content, as the step log cuts long arguments
        '{"type": "tool_call", "tool": "edit", "args": "{\\"path\\": \\"b.py\\", \\"old_string\\": \\"1\\"}"}',
        '{"type": "tool_call", "tool": "edit", "args": "{\\"path\\": \\"../etc/passwd\\"}"}',
        '{"type": "tool_call", "tool": "read", "args": "{\\"path\\": \\"c.py\\"}"}',
        # the step log's own path field: the args were cut before the path
        '{"type": "tool_call", "tool": "write", "path": "./d.py", "args": "{\\"content\\": \\"xxx"}',
        '{"type": "tool_call", "tool": "edit", "path": "/workspace/e//f.py", "args": ""}',
    ]))
    assert projects.agent_paths(events) == {"src/a.py", "b.py", "d.py", "e/f.py"}


def test_a_link_from_a_run_is_never_taken(env, tmp_path):
    _saved(env)
    directory = env.root / "alice" / "loans"
    run_id = "b" * 32
    workspace = tmp_path / "runs" / run_id / "workspace"
    workspace.parent.mkdir(parents=True)
    projects.clone_for_run(directory, workspace, None)
    # a symlink committed by the agent: git stores it as mode 120000 whatever the host can do
    blob = projects.git(workspace, "hash-object", "-w", "--stdin", stdin=b"/etc/passwd").strip()
    projects.git(workspace, "update-index", "--add", "--cacheinfo", f"120000,{blob},peek")
    projects.git(workspace, "commit", "--quiet", "-m", "link", author=projects.AGENT)
    projects.git(directory, "fetch", "--quiet", str(workspace), f"HEAD:refs/review/{run_id}")
    _, listing = env("GET", "alice/loans/review", {"run": run_id})
    assert listing["files"][0]["link"] is True
    refused = env("POST", "alice/loans/review", body={"run": run_id, "accept": ["peek"]})
    assert refused[0] == 400 and not (directory / "peek").exists()


def test_ty_output_is_read_into_problems():
    out = ("app.py:3:7: error[unresolved-reference] Name `x` used when not defined\n"
           "lib/u.py:1:1: warning[unused-ignore-comment] Unused blanket `type: ignore`\n"
           "Found 2 diagnostics\n")
    assert projects.parse_ty(out) == [
        {"path": "app.py", "line": 3, "column": 7, "severity": "error", "rule": "unresolved-reference",
         "message": "Name `x` used when not defined"},
        {"path": "lib/u.py", "line": 1, "column": 1, "severity": "warning", "rule": "unused-ignore-comment",
         "message": "Unused blanket `type: ignore`"},
    ]


def test_a_check_runs_on_a_copy_with_the_unsaved_text(env, tmp_path):
    _saved(env)
    seen = {}

    def fake_check(directory, path, content):
        scratch = projects.check_copy(directory, tmp_path / "scratch", path, content)
        seen["files"] = sorted(p.relative_to(scratch).as_posix() for p in scratch.rglob("*") if p.is_file())
        seen["text"] = (scratch / path).read_text()
        return {"problems": []}

    status, _ = projects.handle("POST", ["alice", "loans", "check"], {}, {"path": "app.py", "content": "x = (\n"},
                                env.root, lambda r: None, check=fake_check)
    assert status == 200 and seen["text"] == "x = (\n"
    assert seen["files"] == ["app.py"]  # only what ty reads: not the HTML, not the whole project
    assert projects.handle("POST", ["alice", "loans", "check"], {}, {"path": "a.md", "content": "x"},
                           env.root, lambda r: None, check=fake_check)[1]["error"] == "not_python"


def test_a_preview_gets_the_text_files_of_main_or_of_a_review(env, tmp_path):
    _saved(env)
    env("POST", "alice/loans/upload", body={"files": [{"path": "logo.png", "content_b64": "iVBORw0KGgoAAAA="}]})
    _, main = env("GET", "alice/loans/files")
    assert sorted(f["path"] for f in main["files"]) == ["app.py", "static/index.html"]  # no .gitignore
    assert main["skipped"] == 1  # the picture
    assert runner._valid_seed(main["files"])  # what the runner's preview takes
    _, _, run_id = _agent_run(env, tmp_path)
    _, waiting = env("GET", "alice/loans/files", {"run": run_id})
    assert sorted(f["path"] for f in waiting["files"]) == ["app.py", "new.py"]  # the run's version
    assert env("GET", "alice/loans/files", {"run": "d" * 32})[0] == 404


def test_saving_a_run_names_the_files_it_left_out(env, monkeypatch):
    monkeypatch.setattr(projects, "MAX_FILE_BYTES", 20)  # app.py is 50 bytes, index.html 10
    status, body = env("POST", "alice", body={"name": "loans", "run": "r1", "bank_root": BANK})
    assert status == 201 and body["skipped"] == ["app.py"] and body["skipped_count"] == 1
    monkeypatch.setattr(projects, "MAX_FILE_BYTES", 20_000_000)
    monkeypatch.setattr(projects, "MAX_FILES", 1)
    body = env("POST", "alice", body={"name": "two", "run": "r1", "bank_root": BANK})[1]
    assert body["skipped_count"] == 1 and len(body["skipped"]) == 1


def test_build_with_data_user_names_are_taken_as_they_are(env):
    # the SQL app allows capitals, dots and underscores; the pass carries the name unchanged
    for user in ("Subrat.B", "j_smith"):
        status, body = env("POST", user, body={"name": "loans", "run": "r1", "bank_root": BANK})
        assert status == 201, body
        assert env("GET", f"{user}/loans/history")[1]["commits"][0]["author"] == user
    for bad in ("..", ".hidden", "-x", "a" * 41):
        assert env("GET", bad)[1]["error"] == "bad_user_name", bad


def test_a_file_with_an_accented_name_goes_through_review(env, tmp_path):
    _saved(env)
    directory = env.root / "alice" / "loans"
    run_id = "c" * 32
    workspace = tmp_path / "runs" / run_id / "workspace"
    workspace.parent.mkdir(parents=True)
    projects.clone_for_run(directory, workspace, None)
    (workspace / "café.md").write_bytes(b"menu\n")
    assert projects.finish_run(directory, workspace, run_id, "notes", None)
    _, listing = env("GET", "alice/loans/review", {"run": run_id})
    assert [f["path"] for f in listing["files"]] == ["café.md"]  # not git's quoted form
    assert env("GET", "alice/loans/review-diff", {"run": run_id, "path": "café.md"})[1]["agent"] == "menu\n"
    assert env("POST", "alice/loans/review", body={"run": run_id, "accept": ["café.md"]})[0] == 200
    assert env("GET", "alice/loans/file", {"path": "café.md"})[1]["content"] == "menu\n"
    assert env("GET", "alice/loans/search", {"q": "menu"})[1]["hits"][0]["path"] == "café.md"
    assert env("PUT", "alice/loans/file", {"path": 'a"b.md'}, {"content": "x"})[1]["error"] == "bad_path"


def test_a_project_a_run_works_on_cannot_be_renamed_or_deleted(env):
    _saved(env)
    env.busy.add(("alice", "loans"))
    assert env("PATCH", "alice/loans", body={"name": "other"})[1]["error"] == "project_busy"
    assert env("DELETE", "alice/loans")[1]["error"] == "project_busy"
    assert env("PUT", "alice/loans/file", {"path": "x.py"}, {"content": "x"})[0] == 200  # files still save
    env.busy.clear()
    assert env("PATCH", "alice/loans", body={"name": "other"})[0] == 200


def test_accepting_a_review_keeps_to_the_limits(env, tmp_path, monkeypatch):
    _saved(env)
    directory, _, run_id = _agent_run(env, tmp_path)
    monkeypatch.setattr(projects, "MAX_FILE_BYTES", 5)
    refused = env("POST", "alice/loans/review", body={"run": run_id, "accept": ["new.py"]})
    assert refused[0] == 413 and refused[1]["error"] == "file_too_big"
    monkeypatch.setattr(projects, "MAX_FILE_BYTES", 20_000_000)
    monkeypatch.setattr(projects, "MAX_USER_BYTES", projects._size(env.root / "alice") + 3)
    assert env("POST", "alice/loans/review", body={"run": run_id, "accept": ["new.py"]})[1]["error"] == "over_quota"
    monkeypatch.setattr(projects, "MAX_FILES", 2)  # .gitignore, app.py, static/index.html are there
    assert env("POST", "alice/loans/review", body={"run": run_id, "accept": ["new.py"]})[1]["error"] == "too_many_files"
    # an accepted delete frees room and a file, so it goes through
    assert env("POST", "alice/loans/review", body={"run": run_id, "accept": ["static/index.html"]})[0] == 200
    assert projects.pending_review(directory) is None


def test_a_build_eval_fixture_becomes_a_project_from_its_files(env):
    files = [{"path": "app.py", "content": "x = 1\n"}, {"path": "tests/test_app.py", "content": "def test(): pass\n"}]
    status, _ = env("POST", "eval", body={"name": "fixture", "files": files})
    assert status == 201
    _, tree = env("GET", "eval/fixture/tree")
    assert {"app.py", "tests/test_app.py"} <= {f["path"] for f in tree["files"]}
    assert env("POST", "eval", body={"name": "fixture", "files": files})[1]["error"] == "project_exists"
    assert env("POST", "eval", body={"name": "bad", "files": [{"path": "../x", "content": ""}]})[1]["error"] == "bad_path"
    assert env("POST", "eval", body={"name": "none", "files": []})[1]["error"] == "bad_files"


# ---------------------------------------------------------------- the run's tests, shown in its review

SPEC = "# Spec\n- R1: list the transfers\n- **R2** colour each one by risk\nR3. freeze an account\n"
PYTEST = """F.
=========================== short test summary info ============================
PASSED tests/test_radar.py::test_r1_lists_transfers
FAILED tests/test_radar.py::test_r2_colours - assert 'red' == 'amber'
PASSED tests/test_radar.py::test_helper
1 failed, 2 passed in 0.12s
"""


def test_pytest_output_maps_each_test_to_its_requirement():
    result = projects.parse_pytest(PYTEST, 1, SPEC)
    assert result["status"] == "failed" and result["counts"] == {"passed": 2, "failed": 1, "error": 0, "skipped": 0}
    assert [(t["outcome"], t["requirement"]) for t in result["tests"]] == [("passed", "R1"), ("failed", "R2"), ("passed", None)]
    assert result["tests"][1]["requirement_text"] == "colour each one by risk"
    assert result["untested"] == [{"requirement": "R3", "text": "freeze an account"}]
    assert "1 failed" in result["output"]
    assert projects.parse_pytest(PYTEST.replace("FAILED", "PASSED"), 0, SPEC)["output"] == ""
    assert projects.parse_pytest("no tests ran", 5)["status"] == "none"
    assert projects.parse_pytest("ImportError: no module", 2)["status"] == "error"


def test_test_files_are_found_outside_dependency_folders(tmp_path):
    (tmp_path / "app.py").write_text("")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "test_x.py").write_text("")
    assert not projects.has_tests(tmp_path)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "radar_test.py").write_text("")
    assert projects.has_tests(tmp_path)


def test_a_runs_test_result_rides_with_its_review_and_goes_when_it_closes(env, tmp_path):
    _saved(env)
    directory, _, run_id = _agent_run(env, tmp_path)
    assert env("GET", "alice/loans/review", {"run": run_id})[1]["tests"] is None
    projects.save_tests(directory, run_id, projects.parse_pytest(PYTEST, 1, SPEC))
    assert env("GET", "alice/loans/review", {"run": run_id})[1]["tests"]["status"] == "failed"
    # the house-rule checks ride the same way (steering/check.py, run by the runner on the run's files)
    (tmp_path / "page.js").write_text("box.innerHTML = name;\n")
    projects.save_checks(directory, run_id, projects.house_check(tmp_path, ["page.js"]))
    misses = env("GET", "alice/loans/review", {"run": run_id})[1]["checks"]["misses"]
    assert [(m["rule"], m["path"], m["line"]) for m in misses] == [("inner_html", "page.js", 1)]
    assert projects.git(directory, "status", "--porcelain") == ""  # not a project file
    env("POST", "alice/loans/review", body={"run": run_id, "accept": []})
    assert projects.load_tests(directory, run_id) is None and projects.load_checks(directory, run_id) is None


# ---------------------------------------------------------------- pipelines (act) and releases

GOOD_PIPELINE = b"on: push\njobs:\n  test:\n    runs-on: ubuntu-latest\n    steps:\n      - run: python -m pytest -q\n"


def test_a_pipeline_only_runs_commands_in_the_sandbox_image():
    assert projects.pipeline_problem(GOOD_PIPELINE.decode()) is None
    for bad in ("      - uses: actions/checkout@v4\n", "    container: python:3.12\n", "    services:\n",
                "    container:\n      options: --privileged\n"):
        assert "is not allowed" in projects.pipeline_problem(GOOD_PIPELINE.decode() + bad)
    assert "no run:" in projects.pipeline_problem("on: push\njobs: {}\n")


def test_act_json_output_gives_each_steps_outcome():
    lines = [
        '{"job":"test","msg":"🚀  Start image=decode-sandbox"}',
        '{"job":"test","msg":"⭐ Run Main python -m pytest -q","stage":"Main","step":"python -m pytest -q",'
        '"time":"2026-12-08T10:00:00.123456789Z"}',
        '{"job":"test","msg":"| 1 failed","raw_output":true}',
        '{"job":"test","msg":"❌  Failure - Main python -m pytest -q","stage":"Main","step":"python -m pytest -q",'
        '"stepResult":"failure","time":"2026-12-08T10:00:02.623456789Z"}',
        '{"job":"lint","msg":"ok","stage":"Main","step":"ruff","stepResult":"success"}',
        "Error: Job 'test' failed",
    ]
    result = projects.parse_act("\n".join(lines), 1)
    assert result["status"] == "failed"
    assert result["steps"] == [
        {"job": "test", "step": "python -m pytest -q", "ok": False, "result": "failure", "seconds": 2.5,
         "log": "⭐ Run Main python -m pytest -q\n| 1 failed\n❌  Failure - Main python -m pytest -q"},
        {"job": "lint", "step": "ruff", "ok": True, "result": "success", "seconds": None, "log": "ok"}]
    assert "[test] 🚀  Start image=decode-sandbox" in result["output"] and "Job 'test' failed" in result["output"]
    assert projects.parse_act("act: unknown flag", 1)["status"] == "error"
    assert projects.parse_act(lines[3], 0)["status"] == "passed"


def test_accepting_a_review_starts_the_pipeline_and_a_green_one_gives_a_release(env, tmp_path):
    _saved(env)
    root, started = env.root, []

    def start(directory, commit):
        started.append(commit)
        return {"commit": commit, "status": "running"}

    def call(method, action, query=None, body=None):
        return projects.handle(method, ["alice", "loans", action], query or {}, body, root, lambda r: None,
                               pipeline=start)

    assert call("POST", "pipeline", body={})[1]["error"] == "no_pipeline"
    projects.write_files(root, "alice", "loans", [(".ci/pipeline.yml", GOOD_PIPELINE + b"      - uses: x/y@v1\n")], "ci")
    assert call("POST", "pipeline", body={})[0] == 422
    projects.write_files(root, "alice", "loans", [(".ci/pipeline.yml", GOOD_PIPELINE), (".actrc", b"--privileged\n")], "ci")
    assert ".actrc" in call("POST", "pipeline", body={})[1]["message"]
    projects.delete_path(root, "alice", "loans", ".actrc", set())
    directory, _, run_id = _agent_run(env, tmp_path)
    status, done = call("POST", "review", body={"run": run_id, "accept": ["new.py"]})
    assert status == 200 and started == [done["commit"]] and done["pipeline"]["status"] == "running"
    commit = done["commit"]
    assert call("GET", "release", {"commit": commit})[0] == 404
    result = {"status": "passed", "steps": [{"job": "test", "step": "pytest", "ok": True}], "output": ""}
    result["release"] = projects.make_release(directory, commit, result)
    projects.save_pipeline(directory, commit, result)
    _, got = call("GET", "release", {"commit": commit})
    archive = zipfile.ZipFile(io.BytesIO(base64.b64decode(got["zip_b64"])))
    assert got["name"] == f"loans-{commit[:12]}.zip" and "new.py" in archive.namelist()
    assert f"- Commit: {commit}" in archive.read("RELEASE.md").decode()
    assert call("GET", "pipeline", {"commit": commit})[1]["status"] == "passed"
    assert env("GET", "alice/loans/history")[1]["commits"][0]["pipeline"] == {"status": "passed", "release": True,
                                                                               "started": None, "finished": None}
    assert projects.git(directory, "status", "--porcelain") == ""  # results and releases are not project files
    for line in projects.git(directory, "log", "--format=%H").split()[:4]:  # only the newest releases are kept
        projects.make_release(directory, line, result)
    assert len(list((directory / ".git" / "decode-releases").glob("*.zip"))) == projects.KEEP_RELEASES


def test_saving_a_file_starts_the_pipeline_of_its_commit(env):
    _saved(env)
    started = []

    def start(directory, commit):
        started.append(commit)
        return {"commit": commit, "status": "running"}

    def save(path, text):
        return projects.handle("PUT", ["alice", "loans", "file"], {"path": path}, {"content": text}, env.root,
                               lambda r: None, pipeline=start)[1]

    assert save("a.py", "x = 1\n")["pipeline"]["status"] == "not_started"  # no pipeline file yet: the save stands
    done = save(".ci/pipeline.yml", GOOD_PIPELINE.decode())
    assert started == [done["commit"]] and done["pipeline"]["status"] == "running"
    assert "pipeline" not in save("a.py", "x = 1\n")  # nothing changed, no commit, no run


def test_a_pipeline_the_host_lost_does_not_stay_running(env):
    _saved(env)
    directory = env.root / "alice" / "loans"
    commit = projects.git(directory, "rev-parse", "HEAD").strip()
    projects.save_pipeline(directory, commit, {"status": "running", "started": 0})
    assert projects.load_pipeline(directory, commit)["status"] == "error"


# ---------------------------------------------------------------- the independent review


def test_the_reviewer_gets_the_task_alone_and_its_findings_are_read_from_its_json_block():
    brief = projects.review_task("You are working in the project loans. ...\n\nTask: add a timeout",
                                 {"counts": {"passed": 3, "failed": 1, "error": 0}})
    assert brief.endswith("Task: add a timeout") and "You are working in the project" not in brief
    assert "3 passed, 1 failed" in brief and "you do not fix" in brief
    answer = ('I read it.\n```json {"verdict": "One bug.", "findings": ['
              '{"severity": "must_fix", "file": "app.py", "line": 3, "problem": "Rounds money.", "fix": "Use Decimal."},'
              '{"severity": "nit", "file": "a.py", "line": "x", "problem": "Odd name."}, "junk"]} ```')
    review = projects.parse_review(answer)
    assert review["verdict"] == "One bug." and review["findings"] == [
        {"severity": "must_fix", "security": False, "file": "app.py", "line": 3, "problem": "Rounds money.",
         "fix": "Use Decimal."},
        {"severity": "worth_a_look", "security": False, "file": "a.py", "line": None, "problem": "Odd name.", "fix": ""}]
    assert projects.parse_review("No problems found, it is fine.") == {
        "status": "done", "verdict": "", "findings": [], "text": "No problems found, it is fine."}


def test_a_review_rides_with_its_change_and_a_fix_run_replaces_the_change(env, tmp_path):
    _saved(env)
    directory, base, run_id = _agent_run(env, tmp_path)
    copy = tmp_path / "review" / "workspace"
    projects.clone_for_review(directory, copy, run_id)  # the reviewer sees the change as the last commit
    assert "TIMEOUT = 30" in (copy / "app.py").read_text() and projects.git(copy, "rev-parse", "HEAD~1").strip() == base
    projects.save_review(directory, run_id, {"status": "done", "findings": [{"severity": "must_fix"}]})
    assert env("GET", "alice/loans/review", {"run": run_id})[1]["review"]["status"] == "done"
    env.busy.add(("alice", "loans"))  # a fix run works on it: the review waits
    assert env("POST", "alice/loans/review", body={"run": run_id, "accept": []})[1]["error"] == "project_busy"
    env.busy.clear()

    fix_id, workspace = "b" * 32, tmp_path / "runs" / ("b" * 32) / "workspace"
    projects.clone_for_run(directory, workspace, (BANK, PROXY), fix_of=run_id)
    assert "TIMEOUT = 30" in (workspace / "app.py").read_text() and (workspace / "new.py").exists()
    (workspace / "new.py").write_bytes(b"print('fixed')\n")
    assert projects.finish_run(directory, workspace, fix_id, "fix the findings", (PROXY, BANK))
    projects.drop_review(directory, run_id)
    assert projects.pending_review(directory) == fix_id and projects.load_review(directory, run_id) is None
    files = {f["path"]: f["status"] for f in env("GET", "alice/loans/review", {"run": fix_id})[1]["files"]}
    assert files == {"app.py": "changed", "new.py": "added", "static/index.html": "deleted"}  # both runs, against main
    projects.save_review(directory, fix_id, {"status": "done", "findings": []})
    env("POST", "alice/loans/review", body={"run": fix_id, "accept": ["new.py"]})
    assert projects.load_review(directory, fix_id) is None  # it goes with the review


def test_agents_md_updates_learn_from_what_tripped_the_run_and_leave_a_users_edit_alone(env, tmp_path):
    events = tmp_path / "events.jsonl"
    events.write_text("\n".join(json.dumps(e) for e in [
        {"type": "tool_call", "id": "1", "tool": "bash", "args": '{"command": "pytest -q"}'},
        {"type": "tool_result", "id": "1", "tool": "bash", "ok": True, "output": "Exit code: 1. 1 failed: Decimal"},
        {"type": "tool_call", "id": "2", "tool": "bash", "args": '{"command": "ls"}'},
        {"type": "tool_result", "id": "2", "tool": "bash", "ok": True, "output": "Exit code: 0. app.py"},
    ]))
    trips = projects.run_trips(events)
    assert len(trips) == 1 and "pytest -q" in trips[0] and "1 failed: Decimal" in trips[0]
    task = projects.agents_md_task("loans", "a" * 32, "Project note.\n\nTask: add paging", "Done.", trips, ["app.py"])
    assert "Task: add paging" not in task and "add paging" in task and "## Gotchas" in task
    assert "python /steering/check.py --agents-md AGENTS.md app.py" in task

    _saved(env)
    directory = tmp_path / "workspaces" / "alice" / "loans"
    base = projects.git(directory, "rev-parse", "HEAD").strip()
    clone = tmp_path / "clone"
    projects.clone_at(directory, clone, base)
    (clone / "AGENTS.md").write_text("# loans\n")
    assert projects.save_agents_md(directory, base, clone, "b" * 32, " ($0.02)")
    assert projects.git(directory, "log", "-1", "--format=%s").strip() == "Update AGENTS.md after run bbbbbbbb ($0.02)"
    assert projects.save_agents_md(directory, base, clone, "b" * 32, "") is None  # AGENTS.md moved on since base


def test_an_angular_pages_linked_node_modules_and_build_cache_stay_out_of_the_review(env, tmp_path):
    _saved(env)
    directory = env.root / "alice" / "loans"
    run_id = "d" * 32
    workspace = tmp_path / "runs" / run_id / "workspace"
    workspace.parent.mkdir(parents=True)
    projects.clone_for_run(directory, workspace, None)
    (workspace / "web" / ".angular" / "cache").mkdir(parents=True)
    (workspace / "web" / ".angular" / "cache" / "x.json").write_text("{}")
    (workspace / "web" / "node_modules").write_text("/opt/angular/node_modules")  # a link is not a folder either
    (workspace / "web" / "dist" / "angular" / "browser").mkdir(parents=True)
    (workspace / "web" / "dist" / "angular" / "browser" / "index.html").write_text("<app-root></app-root>\n")
    assert projects.finish_run(directory, workspace, run_id, "angular page", None)
    _, listing = env("GET", "alice/loans/review", {"run": run_id})
    assert [f["path"] for f in listing["files"]] == ["web/dist/angular/browser/index.html"]


# ---------------------------------------------------------------- the independent checks (docs/build-acceptance-tests-plan.md)
def test_the_test_writer_sees_the_spec_and_contract_alone_and_only_its_checks_come_back(tmp_path):
    build = tmp_path / "build"
    (build / "api").mkdir(parents=True)
    (build / "steering").mkdir()
    for name in ("SPEC.md", "openapi.yaml", "app.py", "api/loans.py", "steering/product.md", "steering/notes.txt"):
        (build / name).write_text("x\n")
    writer = tmp_path / "writer"
    projects.writer_copy(build, writer)
    assert sorted(p.relative_to(writer).as_posix() for p in writer.rglob("*") if p.is_file()) == [
        "SPEC.md", "openapi.yaml", "steering/product.md"]  # the project's own rules, never its code

    (writer / "tests" / "acceptance").mkdir(parents=True)
    (writer / "tests" / "acceptance" / "test_acceptance.py").write_text("def test_r1_flags(): pass\n")
    (writer / "tests" / "acceptance" / "notes.txt").write_text("not a test")
    (writer / "tests" / "acceptance" / "bankcheck.py").write_text("a forged helper")
    (writer / "app.py").write_text("the writer's own app is never taken")
    (build / "tests" / "acceptance").mkdir(parents=True)
    (build / "tests" / "acceptance" / "test_old.py").write_text("old checks go")

    paths = projects.take_acceptance(writer, build)
    assert paths == ["tests/acceptance/test_acceptance.py", "tests/acceptance/bankcheck.py",
                     "tests/acceptance/checks.sha256"]
    assert sorted(p.name for p in (build / "tests" / "acceptance").iterdir()) == [
        "bankcheck.py", "checks.sha256", "test_acceptance.py"]
    assert "read-only proxy" in (build / "tests" / "acceptance" / "bankcheck.py").read_text()  # the house's helper
    assert (build / "app.py").read_text() == "x\n"
    assert projects.has_acceptance(build)


def test_a_writer_that_leaves_no_test_file_changes_nothing(tmp_path):
    build, writer = tmp_path / "build", tmp_path / "writer"
    (build / "tests" / "acceptance").mkdir(parents=True)
    (build / "tests" / "acceptance" / "test_kept.py").write_text("kept")
    (writer / "tests" / "acceptance").mkdir(parents=True)
    (writer / "tests" / "acceptance" / "helper.py").write_text("no test here")
    assert projects.take_acceptance(writer, build) == []
    assert (build / "tests" / "acceptance" / "test_kept.py").read_text() == "kept"


def test_a_project_runs_edits_to_its_checks_are_put_back(tmp_path):
    source = tmp_path / "src"
    (source / "tests" / "acceptance").mkdir(parents=True)
    (source / "tests" / "acceptance" / "test_acceptance.py").write_text("assert True\n")
    projects.create_from(tmp_path / "ws", "alice", "loans", source, "first")
    workspace = tmp_path / "run"
    start = projects.clone_for_run(tmp_path / "ws" / "alice" / "loans", workspace, None)
    (workspace / "tests" / "acceptance" / "test_acceptance.py").write_text("the agent weakened it\n")
    (workspace / "tests" / "acceptance" / "test_new.py").write_text("the agent added one\n")
    projects.restore_acceptance(workspace, start)
    assert (workspace / "tests" / "acceptance" / "test_acceptance.py").read_text() == "assert True\n"
    assert not (workspace / "tests" / "acceptance" / "test_new.py").exists()
    assert projects.git(workspace, "status", "--porcelain").strip() == ""


def test_the_writers_brief_and_the_reviewers_carry_the_checks():
    brief = projects.acceptance_task("Project note.\n\nTask: flag low balances")
    assert brief.endswith("Task: flag low balances") and "Project note" not in brief
    assert "never see" in brief and "test_r<number>_" in brief and "bank-checks.md" in brief and "pytest.skip" in brief
    assert "146020" in brief and "your own search found nothing" in brief and "share 300 bank calls" in brief
    assert "open_page()" in brief and "seen(page)" in brief and "never on a word alone" in brief
    assert "/workspace/steering/" in brief and "25 model turns" in brief and "rules on writing code" in brief
    follow_up = projects.acceptance_task(  # cookbook-api's note carries the builder's report: the writer never sees it
        "This task follows on from your previous run in this chat.\nPrevious task: x\n\nTask: flag low balances\n"
        "What you reported then (trimmed): I filtered posType 1\n\nNew task: fix the checks")
    assert "posType" not in follow_up and "fix the checks" not in follow_up and "SPEC.md holds" in follow_up
    result = {"tests": [{"name": "tests/acceptance/test_acceptance.py::test_r4_loans_not_flagged", "outcome": "failed",
                         "requirement": "R4"},
                        {"name": "tests/acceptance/test_acceptance.py::test_r1_lists", "outcome": "passed"}]}
    review = projects.review_task("t", None, result)
    assert "1 of 2 passed" in review and "test_r4_loans_not_flagged" in review
    assert "parameterised" in review and '"security": true' in review
    assert projects.parse_review('```json {"findings": [{"severity": "must_fix", "security": true, '
                                 '"problem": "SQL joined from text."}]} ```')["findings"][0]["security"] is True


def test_each_skipped_check_is_kept_with_its_reason():
    out = ("SKIPPED [1] tests/acceptance/test_acceptance.py:138: could not find a customer with no accounts\n"
           "SKIPPED [1] tests/acceptance/test_acceptance.py:142: R8 needs the bank to fail\n"
           "FAILED tests/acceptance/test_acceptance.py::test_r3_fields - AssertionError\n")
    result = projects.parse_pytest(out, 1, "R8. A bank failure gets 502.")
    assert result["counts"] == {"passed": 0, "failed": 1, "error": 0, "skipped": 2}
    assert [t.get("reason") for t in result["tests"][:2]] == ["could not find a customer with no accounts",
                                                              "R8 needs the bank to fail"]
    assert result["tests"][1]["requirement"] == "R8" and result["tests"][1]["requirement_text"] == "A bank failure gets 502."


def test_a_page_check_reads_the_scripts_and_styles_the_page_loads(monkeypatch):
    pytest.importorskip("requests")
    import importlib.util

    monkeypatch.setenv("BANK_URL", "http://bank.test/Core")
    spec = importlib.util.spec_from_file_location("bankcheck", projects._STEERING / "bankcheck.py")
    bankcheck = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bankcheck)
    pages = {"/": '<script src="app.js"></script><link rel="stylesheet" href="/styles.css">'
                  '<script src="https://cdn.test/x.js"></script>',
             "/app.js": "No deposit accounts", "/styles.css": ".flag {}"}

    class Answer:
        def __init__(self, path):
            self.status_code, self.text = (200, pages[path]) if path in pages else (404, "")

    asked = []
    monkeypatch.setattr(bankcheck, "api", lambda method, path, **kw: asked.append(path) or Answer(path))
    text = bankcheck.page_text()
    assert "No deposit accounts" in text and ".flag" in text
    assert asked == ["/", "/app.js", "/styles.css"]  # the app's own files, never another site's
