"""The SQL agent's database proxy (docs/sql-agent-plan.md). It is the security boundary.

The agent's only route to the database. Every path carries a run's token, ``/r/<token>/...``, so each
call belongs to one question of one signed-in user and stops working when the run ends.

    GET  /r/<token>/index      the semantic index, cut to the views of the user's role
    GET  /r/<token>/codes      the code values of one code column (rows of the codes view only)
    POST /r/<token>/check      checks 1 to 10 on a statement; never rows
    POST /r/<token>/verdict    the evaluator's verdict on a statement
    POST /r/<token>/run        run a statement that has a pass verdict; never rows
    POST /r/<token>/cached     run the verified statement of an earlier, equal question, if there is one
    POST /r/<token>/_ask       one clarifying question for the user

The proxy does not trust the agent. It parses every statement, runs the seven static checks again,
checks the views against the user's role, and executes the statement that it rebuilds from the parsed
form. ``run`` returns only a status, a row count and error text; the rows stay here, under the run,
for the user's browser. Personal data columns are masked unless the user's role allows them.

It runs inside the SQL app's process (``backend.sql_routes`` starts ``server()``), so the routes read
the runs, the rows and the jobs without any IPC. Nothing in the public cookbook app imports it.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import json
import logging
import os
import secrets
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from sqlcheck import checks
from sqlglot import exp
from sqlcheck.index import Index

logger = logging.getLogger(__name__)

SCOPE = "scope"  # the proxy's own check: a view outside the user's role
PII = "personal_data"  # the proxy's own check: a condition on personal data, for a role that cannot see it
MASK = "***"
VERDICTS = ("pass", "fail", "unsure")


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Limits:
    """The numbers of the two lanes are settings (environment variables of the same name).
    ``code_rows`` is fixed here: it is in the eval's version stamp, and a cut list says so ("more")."""

    cost_limit: float = float(_env("SQL_LANE_COST_LIMIT", "100000"))  # plan cost over this goes to the long lane
    short_rows: int = int(_env("SQL_SHORT_ROWS", "1000"))
    long_rows: int = int(_env("SQL_LONG_ROWS", "100000"))
    short_timeout_s: int = int(_env("SQL_SHORT_TIMEOUT_S", "30"))
    long_timeout_s: int = int(_env("SQL_LONG_TIMEOUT_S", "900"))
    short_parallel: int = int(_env("SQL_SHORT_PARALLEL", "10"))
    long_parallel: int = int(_env("SQL_LONG_PARALLEL", "2"))
    result_ttl_s: int = int(_env("SQL_RESULT_TTL_S", str(24 * 3600)))
    daily_rows_per_user: int = int(_env("SQL_DAILY_ROWS_PER_USER", "200000"))
    code_rows: int = 50
    question_timeout_s: float = float(_env("SQL_QUESTION_TIMEOUT_S", "300"))
    run_ttl_s: int = int(_env("SQL_RUN_TTL_S", "1200"))


LIMITS = Limits()
DATABASE_URL = _env("SQL_DATABASE_URL", "")  # the read-only user of this bank project
CACHE_ENABLED = _env("SQL_STATEMENT_CACHE", "on") != "off"  # the evals turn it off: every run must do the work
TEST_DATA_VERSION = _env("SQL_TEST_DATA_VERSION", "")  # part of the version stamp; empty outside tests and evals
DATA_DIR = Path(_env("SQL_DATA_DIR", "sql_data"))


@dataclass
class Role:
    views: frozenset[str]  # upper-case view names; "*" means every view
    pii: bool = False

    def allows(self, view: str) -> bool:
        return "*" in self.views or view.upper() in self.views


MAX_ASKS = 2  # clarifying questions in one run


@dataclass
class HeldQuestion:
    id: str
    question: str
    options: list[dict[str, str]]
    status: str = "pending"  # pending | answered | timeout
    answer: str = ""
    term: str = ""  # the unclear word, as the agent names it: the analysts' inbox groups by it
    event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)


@dataclass
class Job:
    """A long-lane statement: queued, then run with the long limits into one result table."""

    id: str
    user: str
    statement: str
    columns: list[tuple[str, bool]]
    answer: dict[str, Any]
    status: str = "queued"  # queued | running | done | failed | cancelled
    row_count: int = 0
    error: str = ""
    created: float = field(default_factory=time.time)
    role: Optional[Role] = None  # the user's role when the job was queued: its masking applies to the rows
    task: Optional[asyncio.Task] = field(default=None, repr=False)
    connection: Any = field(default=None, repr=False)

    def public(self) -> dict[str, Any]:
        return {"id": self.id, "status": self.status, "row_count": self.row_count, "error": self.error,
                "created": self.created, **self.answer}


@dataclass
class SqlRun:
    token: str
    user: str
    role: Role
    index: Index  # the published index, cut to the role's views
    all_views: frozenset[str] = frozenset()  # every published view name, to tell "out of scope" from "unknown"
    question: str = ""
    visitor: bool = True  # False for evals: nobody answers a question
    created: float = field(default_factory=time.time)
    ended: bool = False
    verdicts: dict[str, dict[str, Any]] = field(default_factory=dict)  # rebuilt statement -> verdict
    checks_log: list[dict[str, Any]] = field(default_factory=list)  # every check, verdict and run, in order
    questions: dict[str, HeldQuestion] = field(default_factory=dict)
    asks: int = 0  # how often the agent called its question tool in this run, answered or not
    misses: list[dict[str, str]] = field(default_factory=list)  # code lookups that found nothing, for the inbox
    result: Optional[dict[str, Any]] = None  # the short-lane answer for the user: columns, rows, sql, ...
    job_id: str = ""
    cached: bool = False  # the answer came from the verified statement cache

    @property
    def alive(self) -> bool:
        return not self.ended and time.time() - self.created < LIMITS.run_ttl_s


RUNS: dict[str, SqlRun] = {}
JOBS: dict[str, Job] = {}
_ROWS_TODAY: dict[tuple[str, str], int] = {}
_short = asyncio.Semaphore(LIMITS.short_parallel)
_long = asyncio.Semaphore(LIMITS.long_parallel)


# ---------------------------------------------------------------- used by the SQL app's routes

def scoped(index: Index, role: Role) -> Index:
    """The index with only the views of ``role``, and only the joins between them."""
    views = {name: view for name, view in index.views.items() if role.allows(name)}
    return Index(
        version=index.version,
        views=views,
        joins=tuple(j for j in index.joins if j.from_view in views and j.to_view in views),
        code_pairs=tuple(p for p in index.code_pairs if p.view in views),
        codes_view=index.codes_view if index.codes_view in views else "",
        families={name: text for name, text in index.families.items() if any(v.family == name for v in views.values())},
        rules=tuple(r for r in index.rules if r.applies(views)),  # a rule about views the role cannot read stays out
    )


def new_run(user: str, role: Role, index: Index, *, question: str = "", visitor: bool = True) -> SqlRun:
    for token in [t for t, r in RUNS.items() if time.time() - r.created > 2 * LIMITS.run_ttl_s]:
        RUNS.pop(token, None)
    run = SqlRun(token=secrets.token_urlsafe(24), user=user, role=role, index=scoped(index, role),
                 all_views=frozenset(index.views), question=question, visitor=visitor)
    RUNS[run.token] = run
    return run


def end_run(token: str) -> None:
    run = RUNS.get(token)
    if run:
        run.ended = True
        for question in run.questions.values():
            if question.status == "pending":
                question.status = "timeout"
                question.event.set()


def answer_question(token: str, question_id: str, answer: str) -> bool:
    run = RUNS.get(token)
    question = run.questions.get(question_id) if run else None
    if question is None or question.status != "pending":
        return False
    question.answer, question.status = answer.strip()[:500], "answered"
    question.event.set()
    return True


def rows_today(user: str) -> int:
    return _ROWS_TODAY.get((user, datetime.date.today().isoformat()), 0)


def _count_rows(user: str, count: int) -> None:
    key = (user, datetime.date.today().isoformat())
    _ROWS_TODAY[key] = _ROWS_TODAY.get(key, 0) + count


# ---------------------------------------------------------------- the database

def _connect(timeout_s: int) -> psycopg.Connection:
    """A read-only connection with a statement timeout (a seam: tests point DATABASE_URL at a test database)."""
    if not DATABASE_URL:
        raise RuntimeError("SQL_DATABASE_URL is not set")
    connection = psycopg.connect(DATABASE_URL, autocommit=True, connect_timeout=10)
    connection.execute("SET default_transaction_read_only = on")
    connection.execute(f"SET statement_timeout = {int(timeout_s) * 1000}")
    return connection


def _query(sql: str, params: Any = ()) -> list[tuple[Any, ...]]:
    """One read with the short timeout: the checks' own questions to the database."""
    with _connect(LIMITS.short_timeout_s) as connection:
        return connection.execute(sql, params or None).fetchall()


def _plain(value: Any) -> Any:
    """A cell as JSON can carry it."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _masked(rows: list[tuple[Any, ...]], columns: list[tuple[str, bool]], role: Role) -> list[list[Any]]:
    hide = [pii and not role.pii for _, pii in columns]
    return [[MASK if hidden and cell is not None else _plain(cell) for cell, hidden in zip(row, hide)] for row in rows]


def _first_line(exc: BaseException) -> str:
    return (str(exc).strip().splitlines() or [type(exc).__name__])[0][:300]


# ---------------------------------------------------------------- checks

@dataclass
class Checked:
    report: checks.Report
    failures: list[checks.Failure]
    statement: str = ""  # the rebuilt statement, when the static checks pass
    cost: Optional[float] = None


def _static(run: SqlRun, sql: str, dropped: list[str]) -> Checked:
    """Checks 1 to 7 and the role's scope, on the proxy's own parse of ``sql``."""
    report = checks.static_checks(sql, run.index, dropped_filters=dropped, max_rows=LIMITS.long_rows)
    failures = list(report.failures)
    # A view outside the role is not in the run's index, so it already failed names_exist. Say why.
    if report.tree is not None:
        for table in report.tree.find_all(exp.Table):
            name = table.name.upper()
            if name in run.all_views and name not in run.index.views:
                failures.append(checks.Failure(SCOPE, f"The user's role cannot read {name}."))
        # Masking hides a shown value, not a condition: a count WHERE name = 'X', or one group per
        # person, tells what the mask hides. So a role without personal data cannot use it in one.
        if not run.role.pii and report.ok:
            names = checks.pii_conditions(report)
            if names:
                failures.append(checks.Failure(PII, f"The user's role cannot filter, group, sort or compare on "
                                               f"personal data: {', '.join(names)}. Such a column can only be shown, masked."))
    checked = Checked(report=report, failures=failures)
    if not failures:
        checked.statement = checks.rebuild(report, run.index, max_rows=LIMITS.long_rows)
    return checked


async def _check(run: SqlRun, sql: str, dropped: list[str]) -> Checked:
    """Checks 1 to 10. A database error fails closed, as a ``plan`` failure."""
    checked = _static(run, sql, dropped)
    if checked.failures:
        return checked
    try:
        checked.cost, failures = await asyncio.to_thread(
            checks.database_checks, checked.report, run.index, _query, max_rows=LIMITS.long_rows)
        checked.failures = list(failures)
    except Exception as exc:
        logger.warning("database checks failed: %s", _first_line(exc))
        checked.failures = [checks.Failure(checks.PLAN, f"The database did not answer the checks: {_first_line(exc)}")]
    return checked


def _failures(checked: Checked) -> list[dict[str, str]]:
    return [{"check": f.check, "message": f.message} for f in checked.failures]


# ---------------------------------------------------------------- the proxy app

proxy_app = FastAPI(title="APICookbook SQL proxy", docs_url=None, redoc_url=None, openapi_url=None)


def _run_or_404(token: str) -> SqlRun:
    run = RUNS.get(token)
    if run is None or not run.alive:
        raise HTTPException(status_code=404, detail="This run is over.")
    return run


async def _body(request: Request) -> dict[str, Any]:
    try:
        data = json.loads(await request.body() or b"{}")
    except ValueError:
        raise HTTPException(status_code=400, detail="The body is not JSON.") from None
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="The body must be a JSON object.")
    return data


def _sql_and_dropped(data: dict[str, Any]) -> tuple[str, list[str]]:
    sql = data.get("sql")
    dropped = data.get("dropped_filters") or []
    if not isinstance(sql, str) or not isinstance(dropped, list):
        raise HTTPException(status_code=400, detail="Send {\"sql\": \"...\", \"dropped_filters\": [...]}.")
    return sql, [str(d) for d in dropped]


@proxy_app.get("/r/{token}/index")
def index(token: str) -> Any:
    return _run_or_404(token).index.to_json()


@proxy_app.get("/r/{token}/codes")
async def codes(token: str, view: str, column: str, q: str = "", value: str = "") -> Any:
    """The code values of ``view.column``, from the codes view, in the fixed language. The statement is
    built here from the index; nothing the agent sends becomes SQL text. ``q`` searches; ``value`` asks
    for exactly one code value, which a long list would cut off (the list is capped at ``code_rows``)."""
    run = _run_or_404(token)
    target = run.index.view(view)
    pair = run.index.code_pair(target.name, column.upper()) if target else None
    join = run.index.code_join(view, column) if pair else None
    codes_view = run.index.view(run.index.codes_view) if run.index.codes_view else None
    if pair is None or join is None or codes_view is None:
        raise HTTPException(status_code=404, detail=f"{view}.{column} is not a code column in the semantic layer.")
    id_column, value_column = join.to_columns
    fixed = "".join(f" AND c.{name} = %s" for name in join.fixed)
    description = [n for n in codes_view.fields if n not in (id_column, value_column, *join.fixed)]
    shown = description[0] if description else value_column
    statement = (
        f"SELECT DISTINCT c.{value_column}, c.{shown} FROM {codes_view.source} c "
        f"WHERE c.{id_column} IN (SELECT DISTINCT v.{pair.code_column} FROM {target.source} v){fixed} "
        f"AND (%s = '' OR c.{shown}::text ILIKE %s OR c.{value_column}::text ILIKE %s) "
        f"AND (%s = '' OR c.{value_column}::text = %s) ORDER BY 1 LIMIT {LIMITS.code_rows + 1}"
    )
    try:
        rows = await asyncio.to_thread(_query, statement, [*join.fixed.values(), q, f"%{q}%", f"%{q}%", value, value])
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"The code lookup failed: {_first_line(exc)}") from None
    if not rows:  # the analysts' inbox groups these by the word searched for (sql_routes.py)
        miss = {"view": target.name, "column": pair.val_column, "search": (q or value).strip()[:80]}
        if miss not in run.misses:
            run.misses.append(miss)
    # One row more than the cap was asked for: "more" says that the list was cut, so that no reader
    # takes a value that is not shown for a value that does not exist.
    return {"view": target.name, "column": pair.val_column, "more": len(rows) > LIMITS.code_rows,
            "codes": [{"value": _plain(value), "description": _plain(text)} for value, text in rows[:LIMITS.code_rows]]}


@proxy_app.post("/r/{token}/check")
async def check(token: str, request: Request) -> Any:
    run = _run_or_404(token)
    sql, dropped = _sql_and_dropped(await _body(request))
    checked = await _check(run, sql, dropped)
    out = {
        "ok": not checked.failures,
        "failures": _failures(checked),
        "cost": checked.cost,
        "lane": None if checked.cost is None else ("long" if checked.cost > LIMITS.cost_limit else "short"),
        "views": checked.report.views,
    }
    run.checks_log.append({"step": "check", "sql": sql, **out})
    return out


@proxy_app.post("/r/{token}/verdict")
async def verdict(token: str, request: Request) -> Any:
    """Record the evaluator's verdict. A ``pass`` is recorded only if checks 1 to 10 pass here too."""
    run = _run_or_404(token)
    data = await _body(request)
    sql, dropped = _sql_and_dropped(data)
    value = str(data.get("verdict", ""))
    if value not in VERDICTS:
        raise HTTPException(status_code=400, detail=f"The verdict must be one of {', '.join(VERDICTS)}.")
    entry = {"verdict": value, "reason": str(data.get("reason", ""))[:1000],
             "failed_checks": [str(c) for c in data.get("failed_checks") or []]}
    if value == "pass":
        checked = await _check(run, sql, dropped)
        if checked.failures:
            entry = {"verdict": "fail", "reason": "The proxy's own checks fail.",
                     "failed_checks": [f.check for f in checked.failures]}
        else:
            run.verdicts[checked.statement] = entry
    run.checks_log.append({"step": "verdict", "sql": sql, **entry})
    return entry


@proxy_app.post("/r/{token}/run")
async def run_statement(token: str, request: Request) -> Any:
    """Run a statement. The answer never holds rows: a status, a row count and error text."""
    run = _run_or_404(token)
    data = await _body(request)
    sql, dropped = _sql_and_dropped(data)
    out = await execute(run, sql, dropped, verified=False)
    run.checks_log.append({"step": "run", "sql": sql, **out})
    if out["status"] in ("ok", "queued") and isinstance(data.get("question"), str):
        remember(run, data["question"], _stamp(run, data), sql, dropped)
    return out


# ---------------------------------------------------------------- the verified statement cache

def _stamp(run: SqlRun, data: dict[str, Any]) -> dict[str, str]:
    """The version stamp: a cached statement is good only while every part is the same."""
    return {"semantic": str(run.index.version), "checker": checks.CHECKER_VERSION,
            "prompt": str(data.get("prompt_version", "")), "model": str(data.get("model", "")),
            "test_data": TEST_DATA_VERSION}


def _cache_key(question: str) -> str:
    """The question in lower case with its words only: "Show X, and Y." and "show x and y" are one key."""
    return " ".join("".join(c if c.isalnum() else " " for c in question.lower()).split())


def _cache_path() -> Path:
    return DATA_DIR / "data" / "verified_statements.json"


def _load_cache() -> dict[str, Any]:
    try:
        return json.loads(_cache_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"stamp": {}, "statements": {}}


def remember(run: SqlRun, question: str, stamp: dict[str, str], sql: str, dropped: list[str]) -> None:
    """Keep a verified statement for an equal question later. SQL only, never rows. A change of any
    version empties the cache."""
    if not CACHE_ENABLED:
        return
    cache = _load_cache()
    if cache.get("stamp") != stamp:
        cache = {"stamp": stamp, "statements": {}}
    cache["statements"][_cache_key(question)] = {"sql": sql, "dropped_filters": dropped,
                                                 "verdict": run.verdicts.get(_rebuilt(run, sql, dropped), {})}
    path = _cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=1), encoding="utf-8")


def _rebuilt(run: SqlRun, sql: str, dropped: list[str]) -> str:
    return _static(run, sql, dropped).statement


@proxy_app.post("/r/{token}/cached")
async def cached(token: str, request: Request) -> Any:
    """If an equal question was verified under the same version stamp, run its statement again for
    fresh rows. The statement goes through checks 1 to 10 and the role's scope like any other."""
    run = _run_or_404(token)
    data = await _body(request)
    cache = _load_cache()
    entry = cache["statements"].get(_cache_key(str(data.get("question", ""))))
    if not CACHE_ENABLED or entry is None or cache.get("stamp") != _stamp(run, data):
        return {"hit": False}
    out = await execute(run, entry["sql"], list(entry["dropped_filters"]), verified=True)
    run.checks_log.append({"step": "cached", "sql": entry["sql"], **out})
    if out["status"] not in ("ok", "queued"):
        return {"hit": False}  # for example a view outside this user's role: go the normal way
    run.cached = True
    return {"hit": True, "sql": entry["sql"], "dropped_filters": entry["dropped_filters"],
            "verdict": entry.get("verdict") or {"verdict": "pass", "reason": "", "failed_checks": []}, **out}


async def execute(run: SqlRun, sql: str, dropped: list[str], *, verified: bool) -> dict[str, Any]:
    """Check, pick the lane and run. ``verified`` is True only for a statement from the verified
    statement cache, which the SQL app looked up itself; from the agent it is always False."""
    checked = await _check(run, sql, dropped)
    if checked.failures:
        return {"status": "refused", "row_count": 0, "error": "; ".join(f"{f.check}: {f.message}" for f in checked.failures),
                "failed_checks": [f.check for f in checked.failures]}
    if not verified and run.verdicts.get(checked.statement, {}).get("verdict") != "pass":
        return {"status": "refused", "row_count": 0, "failed_checks": ["not_verified"],
                "error": "This statement has no pass verdict from the evaluation agent in this run."}
    if rows_today(run.user) >= LIMITS.daily_rows_per_user:
        return {"status": "refused", "row_count": 0, "failed_checks": ["daily_row_cap"],
                "error": "The user's daily row cap is used up."}
    columns = checks.output_columns(checked.report)
    answer = {"sql": checked.statement, "views": checked.report.views, "filters": checks.filters_used(checked.report),
              "columns": [name for name, _ in columns],
              "masked": [name for name, pii in columns if pii and not run.role.pii]}
    assert checked.cost is not None
    if checked.cost > LIMITS.cost_limit:
        job = _submit(run, checked.statement, columns, answer)
        run.job_id = job.id
        return {"status": "queued", "row_count": 0, "error": "", "lane": "long", "job_id": job.id}
    # One row over the short lane's cap tells a long result: it goes to the long lane whole, not cut.
    statement = _capped(checked.report, run, LIMITS.short_rows + 1)
    try:
        async with _short:
            rows = await asyncio.to_thread(_fetch, statement, LIMITS.short_timeout_s, LIMITS.short_rows + 1)
    except Exception as exc:
        return {"status": "error", "row_count": 0, "error": _first_line(exc), "lane": "short"}
    if len(rows) > LIMITS.short_rows:
        job = _submit(run, checked.statement, columns, answer)
        run.job_id = job.id
        return {"status": "queued", "row_count": 0, "error": "", "lane": "long", "job_id": job.id}
    _count_rows(run.user, len(rows))
    # The statement shown has the cap itself, not the one row over it that was read to tell the lane.
    run.result = {**answer, "sql": _capped(checked.report, run, LIMITS.short_rows), "rows": _masked(rows, columns, run.role), "lane": "short",
                  "empty": empty_columns(answer["columns"], rows),
                  "absent": [] if rows else await asyncio.to_thread(absent_values, checked.report, run.role)}
    return {"status": "ok", "row_count": len(rows), "error": "", "lane": "short"}


def absent_values(report: checks.Report, role: Role) -> list[dict[str, Any]]:
    """For an answer with no rows: each ``column = 'value'`` filter whose value the column never
    holds, with up to 12 values it does hold. On 2026-12-15 "five account numbers in INR" came back
    empty with no reason: the data holds no INR account. Columns with personal data are skipped for a
    role that cannot see them. Names come from the semantic layer, never from the statement's text.
    ponytail: = filters only; a range or LIKE filter that matches nothing gets no reason."""
    found: list[dict[str, Any]] = []
    for node in report.tree.find_all(exp.EQ) if report.tree is not None else ():
        hit = checks._column_literal(node)
        owner = checks._resolve(hit[0], report.aliases) if hit else None
        if owner is None:
            continue
        view, column, value = report.aliases[owner[0]], owner[1], hit[2]
        if view.fields[column].pii and not role.pii:
            continue
        try:
            with _connect(LIMITS.short_timeout_s) as connection:
                if connection.execute(f"SELECT 1 FROM {view.source} WHERE {column}::text = %s LIMIT 1", [value]).fetchone():
                    continue
                held = connection.execute(f"SELECT DISTINCT {column}::text FROM {view.source} "
                                          f"WHERE {column} IS NOT NULL ORDER BY 1 LIMIT 12").fetchall()
        except Exception as exc:  # a reason is a help, never a reason to lose the answer
            logger.warning("could not look up the values of %s.%s: %s", view.name, column, _first_line(exc))
            continue
        found.append({"view": view.name, "column": column, "value": value, "held": [r[0] for r in held]})
    return found


def empty_columns(names: list[str], rows: list[tuple[Any, ...]]) -> list[str]:
    """The columns that have no value in any returned row. The agent and the judge never see rows,
    so a correct statement over a column that the load never filled passes every check, and the user
    gets blanks (2026-12-02: a total of the available limit for each customer, 25 rows, all empty).
    The user's page says so; nothing of it goes to a model."""
    if not rows:
        return []
    return [name for i, name in enumerate(names) if all(row[i] is None for row in rows)]


def _capped(report: checks.Report, run: SqlRun, max_rows: int) -> str:
    return checks.rebuild(report, run.index, max_rows=max_rows)


def _fetch(statement: str, timeout_s: int, max_rows: int) -> list[tuple[Any, ...]]:
    with _connect(timeout_s) as connection:
        return connection.execute(statement).fetchmany(max_rows)


# ---------------------------------------------------------------- the long lane
#
# The DungBeetle pattern (Zerodha): a slow statement becomes a job, its rows go into a result table of
# their own in a results database, and the page polls by job id. The results database is the schema
# `results` of the SQL agent's PostgreSQL, owned by its own user (SQL_RESULTS_URL). That user can
# write only there; the agent's read-only user cannot see it, and the agent cannot name it, because
# every statement is checked against the semantic layer.
#   results.jobs          one row for each job: owner, statement, columns, status, row count
#   results.job_<id>      one table for each finished job: row_no, then one column for each output column
# A start of the app reads results.jobs back: queued jobs, and jobs that were running when the app
# stopped, run again (a statement only reads, so a second run is safe); finished jobs stay readable
# until their results expire. With no SQL_RESULTS_URL the long lane refuses: fail closed.
# ponytail: one process, no broker and no separate worker. Add a worker when a slow statement must
# not share the app's process.

RESULTS_URL = _env("SQL_RESULTS_URL", "")  # the results user: it writes only the schema `results`
_JOBS_TABLE = """CREATE TABLE IF NOT EXISTS results.jobs (
    id text PRIMARY KEY, owner text NOT NULL, statement text NOT NULL, columns jsonb NOT NULL,
    answer jsonb NOT NULL, views jsonb NOT NULL, pii boolean NOT NULL, status text NOT NULL,
    row_count bigint NOT NULL, error text NOT NULL, created double precision NOT NULL)"""


def _results() -> psycopg.Connection:
    if not RESULTS_URL:
        raise RuntimeError("no results database is set (SQL_RESULTS_URL)")
    connection = psycopg.connect(RESULTS_URL, autocommit=True, connect_timeout=10)
    connection.execute(_JOBS_TABLE)
    return connection


def _table(job_id: str) -> sql.Identifier:
    return sql.Identifier("results", f"job_{job_id}")


def _save(job: Job) -> None:
    """Write the job as it is now. A failed write is logged: the record must never cost the user the answer."""
    role = job.role or Role(views=frozenset())
    try:
        with _results() as db:
            db.execute(
                "INSERT INTO results.jobs VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (id) DO UPDATE "
                "SET status = EXCLUDED.status, row_count = EXCLUDED.row_count, error = EXCLUDED.error",
                (job.id, job.user, job.statement, Jsonb(job.columns), Jsonb(json.loads(json.dumps(job.answer, default=str))),
                 Jsonb(sorted(role.views)), role.pii, job.status, job.row_count, job.error, job.created))
    except (psycopg.Error, RuntimeError):
        logger.warning("could not record the job %s", job.id, exc_info=True)


async def restore_jobs() -> int:
    """At the app's start: read the jobs back. Queued and cut-off jobs are queued again. How many."""
    if not RESULTS_URL:
        return 0
    try:
        with _results() as db:
            rows = db.execute("SELECT id, owner, statement, columns, answer, views, pii, status, row_count, error, created "
                              "FROM results.jobs").fetchall()
    except psycopg.Error:
        logger.warning("could not read the jobs; none are restored", exc_info=True)
        return 0
    again = 0
    for (job_id, owner, statement, columns, answer, views, pii, status, row_count, error, created) in rows:
        if job_id in JOBS:
            continue
        job = Job(id=job_id, user=owner, statement=statement, columns=[tuple(c) for c in columns], answer=answer,
                  status=status, row_count=row_count, error=error, created=created,
                  role=Role(views=frozenset(views), pii=bool(pii)))
        JOBS[job_id] = job
        if status in ("queued", "running"):
            job.status = "queued"
            _save(job)
            job.task = asyncio.create_task(_work(job, job.role))
            again += 1
    _purge_jobs()
    return again


def _submit(run: SqlRun, statement: str, columns: list[tuple[str, bool]], answer: dict[str, Any]) -> Job:
    """Queue the statement, or give back the job of the same user that runs the same statement now:
    as DungBeetle does with a repeated job id, one heavy query is not queued twice at once."""
    _purge_jobs()
    same = next((j for j in JOBS.values() if j.user == run.user and j.statement == statement
                 and j.status in ("queued", "running")), None)
    if same is not None:
        return same
    job = Job(id=uuid.uuid4().hex[:16], user=run.user, statement=statement, columns=columns,
              answer={**answer, "lane": "long", "question": run.question}, role=run.role)
    JOBS[job.id] = job
    _save(job)
    job.task = asyncio.create_task(_work(job, run.role))
    return job


async def _work(job: Job, role: Role) -> None:
    async with _long:
        if job.status == "cancelled":
            return
        job.status = "running"
        _save(job)
        try:
            rows, types = await asyncio.to_thread(_fetch_job, job)
            await asyncio.to_thread(_store, job, _masked(rows, job.columns, role), types)
            job.row_count, job.status = len(rows), "done"
            _count_rows(job.user, len(rows))
        except Exception as exc:
            if job.status != "cancelled":
                job.status, job.error = "failed", _first_line(exc)
        _save(job)


def _fetch_job(job: Job) -> tuple[list[tuple[Any, ...]], list[str]]:
    """The rows, and the PostgreSQL type of each column, for the result table."""
    with _connect(LIMITS.long_timeout_s) as connection:
        job.connection = connection
        try:
            cursor = connection.execute(job.statement)
            rows = cursor.fetchmany(LIMITS.long_rows)
            oids = [d.type_code for d in cursor.description or []]
            names = dict(connection.execute(
                "SELECT oid, format_type(oid, NULL) FROM pg_type WHERE oid = ANY(%s)", (oids,)).fetchall())
            return rows, [names.get(oid, "text") for oid in oids]
        finally:
            job.connection = None


def _store(job: Job, rows: list[list[Any]], types: list[str]) -> None:
    """One result table for each job, in the results database. A masked column is text ("***")."""
    masked = {name for name, pii in job.columns if pii and not (job.role and job.role.pii)}
    columns = [sql.SQL("{} {}").format(sql.Identifier(name), sql.SQL("text" if name in masked else kind))
               for (name, _), kind in zip(job.columns, types, strict=True)]
    with _results() as db, db.transaction():
        db.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(_table(job.id)))  # a job run again starts empty
        db.execute(sql.SQL("CREATE TABLE {} (row_no bigint PRIMARY KEY, {})").format(_table(job.id), sql.SQL(", ").join(columns)))
        with db.cursor().copy(sql.SQL("COPY {} FROM STDIN").format(_table(job.id))) as copy:
            for number, row in enumerate(rows, start=1):
                copy.write_row([number, *row])


def job_rows(job_id: str, user: str, *, offset: int = 0, limit: int = 1000) -> Optional[dict[str, Any]]:
    """A page of a finished job's rows, for the user who owns it."""
    job = JOBS.get(job_id)
    if job is None or job.user != user or job.status != "done":
        return None
    names = sql.SQL(", ").join(sql.Identifier(name) for name, _ in job.columns)
    with _results() as db:
        rows = db.execute(sql.SQL("SELECT {} FROM {} ORDER BY row_no LIMIT %s OFFSET %s").format(names, _table(job.id)),
                          (min(limit, 1000), offset)).fetchall()
    return {**job.public(), "rows": [list(r) for r in rows]}


def list_jobs(user: str) -> list[dict[str, Any]]:
    """The user's jobs whose results are still kept, newest first: for the page's "My queries" panel."""
    _purge_jobs()
    keep = ("id", "status", "row_count", "error", "created", "question", "views")
    mine = sorted((j for j in JOBS.values() if j.user == user), key=lambda j: j.created, reverse=True)
    return [{k: v for k, v in j.public().items() if k in keep} for j in mine]


def job_status(job_id: str, user: str) -> Optional[dict[str, Any]]:
    job = JOBS.get(job_id)
    return job.public() if job and job.user == user else None


def cancel_job(job_id: str, user: str) -> bool:
    job = JOBS.get(job_id)
    if job is None or job.user != user or job.status not in ("queued", "running"):
        return False
    job.status = "cancelled"
    _save(job)
    if job.connection is not None:
        with contextlib.suppress(Exception):
            job.connection.cancel()
    return True


def _purge_jobs() -> None:
    """Results are kept for 24 hours (SQL_RESULT_TTL_S): the job's row and its table go."""
    old = [i for i, j in JOBS.items() if time.time() - j.created > LIMITS.result_ttl_s]
    for job_id in old:
        JOBS.pop(job_id)
        with contextlib.suppress(psycopg.Error, RuntimeError), _results() as db:
            db.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(_table(job_id)))
            db.execute("DELETE FROM results.jobs WHERE id = %s", (job_id,))


# ---------------------------------------------------------------- the clarifying question

@proxy_app.post("/r/{token}/_ask")
async def ask(token: str, request: Request) -> Any:
    """Hold one clarifying question until the user answers in the chat, or the wait ends."""
    run = _run_or_404(token)
    data = await _body(request)
    text = str(data.get("question", "")).strip()[:600]
    options = [{"label": str(o.get("label", ""))[:80], "detail": str(o.get("detail", ""))[:200]}
               for o in (data.get("options") or []) if isinstance(o, dict)][:4]
    if not text:
        raise HTTPException(status_code=400, detail="The question is empty.")
    run.asks += 1
    # Two questions: on 2026-12-15 a user answered what "CASA" means, and the agent then rightly
    # asked whether joint accounts count once. A question left unanswered gets no second one: the
    # user is not there, and the run would wait for nothing.
    if run.asks > MAX_ASKS or any(q.status == "timeout" for q in run.questions.values()):
        # "stop" ends the run on the agent's side. Words alone did not: a run of 2026-12-02 was told
        # this twice, went on, and used all 40 of its model requests.
        return {"answer": "", "stop": True,
                "message": "No more clarifying questions in this run. Do not guess: say what is still unclear."}
    if not run.visitor:
        return {"answer": "", "message": "Nobody can answer in this run. Do not guess: say that the question is unclear."}
    question = HeldQuestion(id=uuid.uuid4().hex[:12], question=text, options=options,
                            term=str(data.get("term") or "").strip()[:60])
    run.questions[question.id] = question
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(question.event.wait(), LIMITS.question_timeout_s)
    if question.status == "answered":
        return {"answer": question.answer}
    question.status = "timeout"
    return {"answer": "", "message": "The user did not answer in time. Do not guess: say what is still unclear."}


class _QuietServer(uvicorn.Server):
    """A second server in the SQL app's event loop: it must not take over the process's signals."""

    @contextlib.contextmanager
    def capture_signals(self):  # uvicorn >= 0.29
        yield


def server(port: int, host: str = "127.0.0.1") -> uvicorn.Server:
    """The proxy's server; the SQL app's lifespan runs ``serve()`` as a task."""
    return _QuietServer(uvicorn.Config(proxy_app, host=host, port=port, log_level="warning",
                                       access_log=False, lifespan="off", ws="none"))
