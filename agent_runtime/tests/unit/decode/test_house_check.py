"""steering/check.py: the house rules a text check can see, on the files a change touches."""

import importlib.util
import subprocess

from decode import projects

spec = importlib.util.spec_from_file_location("house_check", projects._CHECK)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

STYLE = check.house_style(projects._CHECK.parent)


def _rules(tmp_path, files: dict[str, str], paths: list[str] | None = None) -> set[tuple[str, str]]:
    for path, text in files.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text, encoding="utf-8")
    return {
        (m["rule"], m["path"])
        for m in check.check(tmp_path, paths if paths is not None else list(files))
    }


def test_each_rule_finds_its_miss(tmp_path):
    found = _rules(
        tmp_path,
        {
            "bank.py": 'BASE = "https://demoapps.tcsbancs.com/Core"\nr = requests.get(BASE + "/x")\n',
            "services/loans.py": 'from flask import jsonify\ndb.execute("SELECT 1")\n',
            "store.py": "CREATE TABLE t (id INTEGER, amount REAL)\n"
            'c.execute(f"SELECT * FROM t WHERE id = {tid}")\n'
            'c.execute("DELETE FROM t WHERE id = ?", (tid,))\n'
            'total = float(row["balance"])\n',
            "config.py": 'API_KEY = "sk-live-abcdef123456"\n',
            "app.py": 'from flask import Flask\napp = Flask(__name__)\n@app.get("/api/loans")\n'
            'def loans():\n    return "<div>loans</div>"\n'
            'URL = "https://demoapps.tcsbancs.com/Core/loans"\n',
            "static/app.js": 'out.innerHTML = name;\nfetch("https://elsewhere.example/x");\n'
            'row.innerText = "<td>1</td>";\n',
            "static/styles.css": "body{margin:0}\n",
        },
    )
    assert found == {
        ("money_real", "store.py"),
        ("sql_params", "store.py"),
        ("hard_delete", "store.py"),
        ("money_float", "store.py"),
        ("secret_in_file", "config.py"),
        ("html_in_python", "app.py"),
        ("bank_outside", "app.py"),
        ("inner_html", "static/app.js"),
        ("fetch_relative", "static/app.js"),
        ("data_label", "static/app.js"),
        ("house_style", "static/styles.css"),
        ("healthz", "app.py"),
        ("openapi", "openapi.yaml"),
        ("services_flask", "services/loans.py"),
        ("sql_outside_store", "services/loans.py"),
        ("bank_timeout", "bank.py"),
        ("requirements", "requirements.txt"),
        ("security_headers", "app.py"),
    }


def test_a_build_that_follows_the_rules_has_no_misses(tmp_path):
    found = _rules(
        tmp_path,
        {
            "bank.py": 'BASE = "https://demoapps.tcsbancs.com/Core"\nr = requests.get(BASE, timeout=(10, 30))\n',
            "services/loans.py": "from decimal import Decimal\n",
            "requirements.txt": "flask==3.1.0\n",
            "app.py": 'from flask import Flask\napp = Flask(__name__)\n'
            'HEADERS = ("Content-Security-Policy", "X-Content-Type-Options", "Referrer-Policy")\n@app.get("/healthz")\ndef health():\n'
            '    return {"status": "ok"}\n@app.get("/api/loans/<int:lid>")\ndef loan(lid):\n'
            '    row = db.execute(f"{COLUMNS} WHERE id = ?", (lid,))\n'
            '    db.execute("UPDATE loan SET status = ?, deleted_at = ? WHERE id = ?", ("deleted", now, lid))\n',
            "openapi.yaml": "paths:\n  /healthz:\n    get: {}\n  /api/loans/{lid}:\n    get: {}\n",
            "static/app.js": 'cell.textContent = name;\ncell.dataset.label = "Name";\ndocument.createElement("td");\n'
            'fetch("/api/loans");\n',
            "static/styles.css": STYLE + ".extra{color:red}\n",
            "tests/test_app.py": 'assert "<div>" in page\nc.execute("DELETE FROM t")\n',  # tests may clean up
        },
    )
    assert found == set()


def test_only_the_files_named_are_judged_and_a_script_needs_no_bank_py(tmp_path):
    files = {
        "report.py": 'BASE = "https://demoapps.tcsbancs.com/Core"\n',
        "old.js": "a.innerHTML = b;\n",
    }
    assert _rules(tmp_path, files, ["report.py"]) == set()


def test_changed_lists_what_the_run_added_or_changed(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "old.py").write_text("x = 1\n")
    (tmp_path / "gone.py").write_text("y = 1\n")
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "start")
    (tmp_path / "old.py").write_text("x = 2\n")
    (tmp_path / "gone.py").unlink()
    (tmp_path / "new.py").write_text("z = 1\n")
    assert check.changed(tmp_path) == ["new.py", "old.py"]


def test_agents_md_names_only_files_that_exist_and_each_code_file_touched(tmp_path):
    files = {
        "app.py": "",
        "api/loans.py": "",
        "static/app.js": "",
        "conftest.py": "",
        "tests/acceptance/test_acceptance.py": "",  # the runner's, not the build's to place
        "AGENTS.md": "# loans\n- Layout: app.py starts it; api/ holds the routes.\n- Gone: old.py did the paging.\n",
    }
    _rules(tmp_path, files)  # writes them
    found = {
        (m["rule"], m["line"], m["message"].split(",")[0])
        for m in check.check(tmp_path, list(files))
        if m["group"] == "AGENTS.md"
    }
    assert found == {
        ("agents_md_stale", 3, "AGENTS.md names old.py"),
        ("agents_md_missing_file", 0, "AGENTS.md does not say where static/app.js fits (name it"),
    }
    assert check.agents_md(
        tmp_path, ["static/app.js", "AGENTS.md"]
    )  # the update's own check, by itself
    (tmp_path / "AGENTS.md").unlink()
    assert [m["rule"] for m in check.agents_md(tmp_path, ["app.py"])] == ["agents_md"]


def test_an_angular_page_is_judged_by_its_source_not_its_build(tmp_path):
    found = _rules(
        tmp_path,
        {
            "web/src/app/app.ts": "this.http.get('/api/loans');\n",
            "web/src/app/app.html": '<td [innerHTML]="name"></td>\n',
            "web/src/styles.css": "body{margin:0}\n",
            "web/dist/angular/browser/main-X.js": "a.innerHTML=b;new XMLHttpRequest;\n",
            "web/.angular/cache/x.js": "a.innerHTML=b;\n",
        },
    )
    assert found == {
        ("inner_html", "web/src/app/app.html"),
        ("data_label", "web/src/app/app.html"),
        ("house_style", "web/src/styles.css"),
    }


def test_every_task_line_names_a_requirement(tmp_path):
    tasks = "- [x] T1 bank.py: the call (R1)\n- [x] T2 pipeline and AGENTS.md\n- [ ] T3 checks (R1-R8)\nNotes, not a task\n"
    (tmp_path / "TASKS.md").write_text(tasks, encoding="utf-8")
    assert [(m["rule"], m["line"]) for m in check.check(tmp_path, ["TASKS.md"])] == [("task_requirement", 2)]


def test_a_build_that_changes_the_independent_checks_gets_a_miss(tmp_path):
    (tmp_path / "tests" / "acceptance").mkdir(parents=True)
    (tmp_path / "tests" / "acceptance" / "test_acceptance.py").write_text("def test_r1(): assert True\n")
    misses = check.check(tmp_path, ["tests/acceptance/test_acceptance.py"])
    assert [m["rule"] for m in misses] == ["acceptance_edited"]
    import hashlib  # as the runner wrote them (its checks.sha256): not an edit, however git sees the files
    body = (tmp_path / "tests" / "acceptance" / "test_acceptance.py").read_bytes()
    (tmp_path / "tests" / "acceptance" / "checks.sha256").write_text(
        f"{hashlib.sha256(body).hexdigest()}  test_acceptance.py\n")
    listed = ["tests/acceptance/test_acceptance.py", "tests/acceptance/checks.sha256"]
    assert check.check(tmp_path, listed) == []
    (tmp_path / "tests" / "acceptance" / "test_acceptance.py").write_text("def test_r1(): pass\n")
    assert [m["rule"] for m in check.check(tmp_path, listed)] == ["acceptance_edited"]


def test_the_checks_as_the_runner_wrote_them_are_no_edit(tmp_path):
    writer, build = tmp_path / "writer", tmp_path / "build"
    (writer / "tests" / "acceptance").mkdir(parents=True)
    (writer / "tests" / "acceptance" / "test_acceptance.py").write_text("def test_r1(): assert True\n")
    build.mkdir()
    paths = projects.take_acceptance(writer, build)
    assert check.check(build, paths) == []
    (build / "tests" / "acceptance" / "bankcheck.py").write_text("# weakened\n")
    assert [m["path"] for m in check.check(build, paths)] == ["tests/acceptance/bankcheck.py"]
