"""The house rules that a plain text check can see (tech.md, structure.md), for the files a change touches.

In a run:  python /steering/check.py            (the files git sees as changed, or every file if there is no git)
           python /steering/check.py app.py ...  (these files)
It prints one line per miss and exits 1 when there is one. The runner loads this same file after each project run
and shows the misses in the review. Standard library only: it runs in the sandbox as it is.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from pathlib import Path

# dist and .angular: an Angular build's output and cache, generated code the rules do not judge
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".pytest_cache", "steering", "dist", ".angular"}
TEXT = (
    ".py",
    ".js",
    ".ts",
    ".html",
    ".css",
    ".sql",
    ".yaml",
    ".yml",
    ".json",
    ".toml",
    ".cfg",
    ".ini",
    ".env",
    ".txt",
)
BANK = re.compile(r"tcsbancs\.com|https?://[^\s\"'`]+/Core\b")
HTTP_CALL = re.compile(r"\b(?:requests|httpx|session|client)\.(?:get|post|put|patch|delete|request)\(", re.I)
ROUTE = re.compile(r"""(?m)^\s*@\w+\.(?:route|get|post|put|patch|delete)\(\s*["']([^"']+)""")

# (rule, group, which files, pattern, message). Each pattern is matched line by line.
ACCEPTANCE_DIR = "tests/acceptance"

LINE_RULES = [
    (
        "money_real",
        "Money and data",
        (".py", ".sql"),
        re.compile(r"\b\w*(amount|balance|price|total|fee|cost)\w*\s+REAL\b", re.I),
        "Money is kept as REAL. Keep it as Decimal stored as TEXT, or as INTEGER minor units.",
    ),
    (
        "money_float",
        "Money and data",
        (".py",),
        re.compile(r"\bfloat\([^)]*(amount|balance|price|total|fee|cost)", re.I),
        "Money is turned into a float. Use Decimal.",
    ),
    (
        "sql_params",
        "Money and data",
        (".py",),
        # an f-string with a value in it (not an UPPER_CASE constant) and no parameters, or text joined with %, .format, +
        re.compile(
            r"""\.execute(?:many|script)?\(\s*(?:f(["'])(?:(?!\1).)*\{(?![A-Z0-9_]+\})(?:(?!\1).)*\1\s*\)|["'][^"']*["']\s*(?:%|\.format|\+))"""
        ),
        "SQL is built from text. Pass the values as parameters (?).",
    ),
    (
        "hard_delete",
        "Money and data",
        (".py", ".sql"),
        re.compile(r"\bDELETE\s+FROM\b", re.I),
        'A record is deleted for good. Set its status to "deleted" and its deleted_at instead.',
    ),
    (
        "secret_in_file",
        "Money and data",
        TEXT,
        re.compile(
            r"""(?i)\b(api[_-]?key|secret|password|passwd|accesstoken|token)["']?\s*[:=]\s*["'][^"'\s]{8,}["']"""
        ),
        "A secret is written in a file. Read it from the environment.",
    ),
    (
        "inner_html",
        "Page",
        (".js", ".ts", ".html"),
        re.compile(r"\.(?:inner|outer)HTML\s*\+?=|insertAdjacentHTML\(|\[(?:inner|outer)HTML\]|bypassSecurityTrust"),
        "Text goes on the page as HTML. Use textContent.",
    ),
    (
        "fetch_relative",
        "Page",
        (".js", ".ts", ".html"),
        re.compile(r"""\bfetch\(\s*["'`](?!/)|\bXMLHttpRequest\b"""),
        'The page calls something other than its own API. Use fetch with a relative URL ("/api/...").',
    ),
    (
        "data_label",
        "Page",
        (".js", ".html"),
        re.compile(r"<td\b(?![^>]*data-label)", re.I),
        "A table cell has no data-label, so the row does not become a card on a phone.",
    ),
    (
        "html_in_python",
        "API and layout",
        (".py",),
        re.compile(r"""["'][^"'\n]*<(?:!doctype|html|body|div|table|form)\b""", re.I),
        "HTML is inside a Python string. Put the page in static/ and serve it with send_static_file.",
    ),
]


def _is_test(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return path.startswith("tests/") or name.startswith("test_") or name == "conftest.py"


def house_style(steering: Path) -> str:
    """The house style block from tech.md: the first lines of static/styles.css, unchanged."""
    text = (steering / "tech.md").read_text(encoding="utf-8")
    found = re.search(r"```css\n(.*?)```", text, re.S)
    return found.group(1) if found else ""


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


def check(root: Path, paths: list[str], steering: Path | None = None) -> list[dict[str, object]]:
    """The misses in ``paths`` (relative to ``root``): [{rule, group, path, line, message}]."""
    steering = steering or Path(__file__).resolve().parent
    misses: list[dict[str, object]] = []

    def miss(rule: str, group: str, path: str, line: int, message: str) -> None:
        misses.append(
            {"rule": rule, "group": group, "path": path, "line": line, "message": message}
        )

    def read(path: str) -> str:
        try:
            return (root / path).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return ""

    has_bank = (root / "bank.py").is_file()
    has_store = (root / "store.py").is_file()
    paths = [p for p in paths if not SKIP_DIRS & set(p.split("/"))]
    sums = dict(  # the independent checks as the runner wrote them: only a file that differs was edited
        reversed(line.split("  ", 1)) for line in read(f"{ACCEPTANCE_DIR}/checks.sha256").splitlines() if "  " in line)
    for path in paths:  # the independent checks: the runner writes them, a build never does
        name = path.removeprefix(ACCEPTANCE_DIR + "/")
        if path.startswith(ACCEPTANCE_DIR + "/") and name != "checks.sha256" and (
                not (root / path).is_file() or sums.get(name) != hashlib.sha256((root / path).read_bytes()).hexdigest()):
            miss("acceptance_edited", "Tests", path, 0,
                 "tests/acceptance/ holds the independent checks, written without seeing the code. "
                 "Do not change them: the runner puts them back before every test run. Fix the code instead.")
    texts = {p: read(p) for p in paths if p.endswith(TEXT) and (root / p).is_file()}
    for path, text in texts.items():
        lines = text.splitlines()
        test = _is_test(path)
        for rule, group, kinds, pattern, message in LINE_RULES:
            if not path.endswith(kinds) or (test and group != "Page" and rule != "secret_in_file"):
                continue
            for number, line in enumerate(lines, 1):
                if pattern.search(line):
                    miss(rule, group, path, number, message)
        if (
            path.endswith((".js", ".html"))
            and re.search(r"createElement\(\s*[\"']td[\"']", text)
            and not re.search(r"data-label|dataset\.label", text)
        ):
            miss(
                "data_label",
                "Page",
                path,
                0,
                "Table cells are made with no data-label, so rows do not become cards on a phone.",
            )
        # structure.md: a script is one file and needs no bank.py; a build that has one keeps the bank in it
        if (
            has_bank
            and path.rsplit("/", 1)[-1] != "bank.py"
            and path.endswith((".py", ".js", ".ts", ".html"))
            and not test
        ):
            for number, line in enumerate(lines, 1):
                if BANK.search(line):
                    miss(
                        "bank_outside",
                        "API and layout",
                        path,
                        number,
                        "The bank's address is outside bank.py. Call the bank through bank.py.",
                    )
        # structure.md's tiers: services/ holds the rules without Flask, store.py holds every SQL statement
        if path.startswith("services/") and path.endswith(".py") and not test:
            for number, line in enumerate(lines, 1):
                if re.match(r"\s*(?:import flask\b|from flask\b)", line):
                    miss("services_flask", "API and layout", path, number,
                         "services/ imports Flask. Keep the rules free of HTTP; the route turns them into JSON.")
        if has_store and path.endswith(".py") and path != "store.py" and not test:
            for number, line in enumerate(lines, 1):
                if re.search(r"\.execute(?:many|script)?\(", line):
                    miss("sql_outside_store", "Money and data", path, number,
                         "SQL runs outside store.py. Put every statement in store.py.")
        # tech.md: every bank call has a timeout
        if path == "bank.py" and HTTP_CALL.search(text) and "timeout" not in text:
            miss("bank_timeout", "API and layout", path, 0,
                 "A bank call has no timeout. Give each one timeout=(10, 30).")
        if path in ("static/styles.css", "web/src/styles.css"):
            style = house_style(steering)
            if style and not _squash(text).startswith(_squash(style)):
                miss(
                    "house_style",
                    "Page",
                    path,
                    1,
                    "styles.css does not start with the house style, unchanged (tech.md).",
                )

    # the whole app, when the change touches a file that declares routes
    if any(ROUTE.search(t) for p, t in texts.items() if p.endswith(".py") and not _is_test(p)):
        every = [
            p.relative_to(root).as_posix()
            for p in root.rglob("*.py")
            if not SKIP_DIRS & set(p.relative_to(root).parts)
        ]
        routes = {
            re.sub(r"<(?:\w+:)?(\w+)>", r"{\1}", r)
            for p in every
            if not _is_test(p)
            for r in ROUTE.findall(read(p))
        }
        code = "\n".join(read(p) for p in every if not _is_test(p))
        if not (root / "requirements.txt").is_file():
            miss("requirements", "API and layout", "requirements.txt", 0,
                 "The app has no requirements.txt pinning the packages it imports.")
        for header in ("Content-Security-Policy", "X-Content-Type-Options", "Referrer-Policy"):
            if header not in code:
                miss("security_headers", "API and layout", "app.py", 0,
                     f"The app does not send the {header} header (tech.md, Security).")
        if "/healthz" not in routes:
            miss(
                "healthz",
                "API and layout",
                "app.py",
                0,
                'The app does not answer GET /healthz with {"status": "ok"}.',
            )
        contract = read("openapi.yaml")
        if not contract:
            miss(
                "openapi",
                "API and layout",
                "openapi.yaml",
                0,
                "The app serves routes but has no openapi.yaml.",
            )
        else:
            for route in sorted(
                r
                for r in routes
                if r != "/" and not r.startswith("/static") and f"{r}:" not in contract
            ):
                miss(
                    "openapi",
                    "API and layout",
                    "openapi.yaml",
                    0,
                    f"openapi.yaml does not name the route {route}.",
                )
    if "AGENTS.md" in paths:
        misses += agents_md(root, paths)
    if "TASKS.md" in paths:
        for number, line in enumerate(read("TASKS.md").splitlines(), 1):
            if re.match(r"\s*[-*]\s*\[[ xX]\]", line) and not re.search(r"\bR\d+\b", line):
                miss(
                    "task_requirement",
                    "API and layout",
                    "TASKS.md",
                    number,
                    'A task names no requirement. End it with the ones it serves, e.g. "(R1)" or "(R1-R8)".',
                )
    return misses


# A file named in AGENTS.md: a path or a name with one of these endings ("app.py", "static/app.js", "tests/").
_NAMED = re.compile(
    r"(?<![\w/.-])((?:[\w-]+/)*[\w-]+\.(?:py|js|html|css|sql|yaml|yml|json|md|toml)|[\w-]+/)(?![\w/-])"
)


def agents_md(root: Path, paths: list[str]) -> list[dict[str, object]]:
    """AGENTS.md names only files that exist, and names each code file among ``paths`` (by path, name or folder)."""
    try:
        text = (root / "AGENTS.md").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return [
            {
                "rule": "agents_md",
                "group": "AGENTS.md",
                "path": "AGENTS.md",
                "line": 0,
                "message": "The project has no AGENTS.md.",
            }
        ]
    names = {p.name for p in root.rglob("*") if not SKIP_DIRS & set(p.relative_to(root).parts)}
    misses: list[dict[str, object]] = []
    for number, line in enumerate(text.splitlines(), 1):
        for named in _NAMED.findall(line):
            if not (root / named).exists() and named.rstrip("/").rsplit("/", 1)[-1] not in names:
                misses.append(
                    {
                        "rule": "agents_md_stale",
                        "group": "AGENTS.md",
                        "path": "AGENTS.md",
                        "line": number,
                        "message": f"AGENTS.md names {named}, which the project does not have.",
                    }
                )
    named = set(_NAMED.findall(text))
    for path in sorted(
        p
        for p in paths
        if p.endswith((".py", ".js", ".html", ".css", ".sql")) and (root / p).is_file()
    ):
        parts = path.split("/")
        if parts[-1] in ("conftest.py", "__init__.py") or path.startswith(ACCEPTANCE_DIR + "/"):
            continue  # boilerplate, or the independent checks the runner writes: nothing for the build to place
        if not (
            {path, parts[-1]} & named
            or {"/".join(parts[:i]) + "/" for i in range(1, len(parts))} & named
        ):
            misses.append(
                {
                    "rule": "agents_md_missing_file",
                    "group": "AGENTS.md",
                    "path": "AGENTS.md",
                    "line": 0,
                    "message": f"AGENTS.md does not say where {path} fits (name it, or its folder).",
                }
            )
    return misses


def changed(root: Path) -> list[str]:
    """The files added or changed since the run started (origin/HEAD in a project run, else the last commit), and new
    files git does not track yet; every file when there is no git."""

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)

    base = git("rev-parse", "--verify", "--quiet", "origin/HEAD").stdout.strip() or "HEAD"
    diff, new = (
        git("diff", "--name-only", "--no-renames", "--diff-filter=d", base),
        git("ls-files", "--others", "--exclude-standard"),
    )
    if (root / ".git").exists() and diff.returncode == 0 and new.returncode == 0:
        return sorted(set(diff.stdout.splitlines() + new.stdout.splitlines()))
    return sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and not SKIP_DIRS & set(p.relative_to(root).parts)
    )


def main(argv: list[str]) -> int:
    """``--agents-md FILE...``: only the AGENTS.md rules, for those files (the update after an accepted change)."""
    root = Path.cwd()
    if argv[:1] == ["--agents-md"]:
        misses = agents_md(root, argv[1:])
    else:
        misses = check(root, argv or changed(root))
    for m in misses:
        print(
            f"{m['path']}{':' + str(m['line']) if m['line'] else ''}  {m['rule']}: {m['message']}"
        )
    print(
        f"{len(misses)} house-rule miss{'es' if len(misses) != 1 else ''}."
        if misses
        else "House rules: no misses."
    )
    return 1 if misses else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
