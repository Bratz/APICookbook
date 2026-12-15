"""The SQL agent's own web app (docs/sql-agent-plan.md): sign-in, the chat, the BA form, long-lane jobs.

It is a separate app with its own port, and it starts the database proxy (``backend.sql_proxy``) in the
same process. The public cookbook app (``backend.main``) does not import it.

    python -m backend.sql_routes serve              start the app (SQL_APP_PORT) and the proxy (SQL_PROXY_PORT)
    python -m backend.sql_routes adduser NAME ROLE  add a user, or change a user's password and role

Sign-in is by name and password; there is no anonymous use. Users and roles are in a file outside git
(``<SQL_DATA_DIR>/data/users.json``). A role lists the views it can read, whether it sees personal data,
and whether it can edit the semantic layer.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import httpx
from decode.semantics import ossie
from decode.semantics import rules as okf
from decode.semantics.store import SemanticStore, StoreError
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from sqlcheck.index import text_hash

from backend import build_pass, sql_proxy

logger = logging.getLogger(__name__)

SESSION_COOKIE = "sqlsession"
SESSION_SECONDS = 8 * 3600
MAX_FAILED_LOGINS = 5
LOCKOUT_SECONDS = 300
STATIC = Path(__file__).parent / "sql_static"
_NO_CACHE = {"Cache-Control": "no-cache"}  # a browser asks for the page each time, so a new version is seen at once
DEFAULT_ROLES = {
    "analyst": {"views": ["*"], "pii": False, "edit_semantics": False},
    "officer": {"views": ["*"], "pii": True, "edit_semantics": False},
    "ba": {"views": ["*"], "pii": False, "edit_semantics": True, "manage_users": True},
}
USER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,39}")

_secret = os.environ.get("SQL_SESSION_SECRET", "").encode() or secrets.token_bytes(32)
_failed: dict[str, tuple[int, float]] = {}  # name -> (failed sign-ins in a row, time of the last one)


def data_dir() -> Path:
    return sql_proxy.DATA_DIR


def store() -> SemanticStore:
    return SemanticStore(data_dir())


# ---------------------------------------------------------------- users and sessions

@dataclass(frozen=True)
class User:
    name: str
    role_name: str
    role: sql_proxy.Role
    edit_semantics: bool = False
    manage_users: bool = False


def _users_path() -> Path:
    return data_dir() / "data" / "users.json"


def _load_users() -> dict[str, Any]:
    path = _users_path()
    if not path.exists():
        return {"roles": dict(DEFAULT_ROLES), "users": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    # A file written by an older version has no value for a newer right: take it from the default role.
    for name, default in DEFAULT_ROLES.items():
        data["roles"][name] = {**default, **data["roles"].get(name, {})}
    return data


def _hash(password: str, salt: bytes) -> str:
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32).hex()


def add_user(name: str, role: str, password: str) -> None:
    """Add a user, or replace a user's password and role. The password is stored only as a scrypt hash."""
    data = _load_users()
    if not USER_NAME.fullmatch(name):
        raise ValueError("a name is 1 to 40 letters, digits, dots, dashes or underscores, and starts with a letter or digit")
    if role not in data["roles"]:
        raise ValueError(f"no role named {role!r}; roles: {', '.join(sorted(data['roles']))}")
    if len(password) < 10:
        raise ValueError("the password needs at least 10 characters")
    salt = secrets.token_bytes(16)
    data["users"][name] = {"role": role, "salt": salt.hex(), "hash": _hash(password, salt)}
    _save_users(data)


def remove_user(name: str) -> bool:
    """Remove a user. Their session stops working at once, because a session only holds the name."""
    data = _load_users()
    if data["users"].pop(name, None) is None:
        return False
    _save_users(data)
    return True


def _save_users(data: dict[str, Any]) -> None:
    path = _users_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")


def _user(name: str) -> Optional[User]:
    data = _load_users()
    entry = data["users"].get(name)
    role = data["roles"].get(entry["role"]) if entry else None
    if not entry or not role:
        return None
    return User(name=name, role_name=entry["role"], edit_semantics=bool(role.get("edit_semantics")),
                manage_users=bool(role.get("manage_users")),
                role=sql_proxy.Role(views=frozenset(v.upper() for v in role.get("views", [])), pii=bool(role.get("pii"))))


def check_password(name: str, password: str) -> Optional[User]:
    """The user if the password is right. After 5 wrong passwords in a row the name waits 5 minutes."""
    count, last = _failed.get(name, (0, 0.0))
    if count >= MAX_FAILED_LOGINS and time.time() - last < LOCKOUT_SECONDS:
        return None
    entry = _load_users()["users"].get(name)
    # Hash even for an unknown name, so the answer takes the same time.
    salt = bytes.fromhex(entry["salt"]) if entry else b"\0" * 16
    right = hmac.compare_digest(_hash(password, salt), entry["hash"] if entry else "")
    if not right:
        _failed[name] = (count + 1 if time.time() - last < LOCKOUT_SECONDS else 1, time.time())
        return None
    _failed.pop(name, None)
    return _user(name)


def _sign(payload: str) -> str:
    return hmac.new(_secret, payload.encode(), hashlib.sha256).hexdigest()


def make_session(name: str) -> str:
    payload = base64.urlsafe_b64encode(json.dumps({"n": name, "e": int(time.time()) + SESSION_SECONDS}).encode()).decode()
    return f"{payload}.{_sign(payload)}"


def read_session(cookie: str) -> Optional[str]:
    payload, _, signature = cookie.partition(".")
    if not payload or not hmac.compare_digest(_sign(payload), signature):
        return None
    try:
        data = json.loads(base64.urlsafe_b64decode(payload))
    except ValueError:
        return None
    return data["n"] if data.get("e", 0) > time.time() else None


def current_user(request: Request) -> User:
    name = read_session(request.cookies.get(SESSION_COOKIE, ""))
    user = _user(name) if name else None
    if user is None:
        raise HTTPException(status_code=401, detail="Sign in first.")
    return user


def semantic_editor(user: User = Depends(current_user)) -> User:
    if not user.edit_semantics:
        raise HTTPException(status_code=403, detail="Your role cannot edit the semantic layer.")
    return user


def user_manager(user: User = Depends(current_user)) -> User:
    if not user.manage_users:
        raise HTTPException(status_code=403, detail="Your role cannot manage users.")
    return user


# ---------------------------------------------------------------- the app

@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    """Start the database proxy as a second server in this process, on the private address only."""
    port = int(os.environ.get("SQL_PROXY_PORT", "0") or 0)
    proxy = sql_proxy.server(port, os.environ.get("SQL_PROXY_HOST", "127.0.0.1")) if port else None
    task = asyncio.create_task(proxy.serve()) if proxy else None
    again = await sql_proxy.restore_jobs()  # the long lane's jobs from before this start
    if again:
        logger.info("queued again after the start: %d long-lane job(s)", again)
    yield
    if proxy and task:
        proxy.should_exit = True
        with contextlib.suppress(Exception):
            await task


app = FastAPI(title="APICookbook SQL agent", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)


async def _json(request: Request) -> dict[str, Any]:
    """The JSON body. A form post from another site cannot send this content type, so it also stops CSRF."""
    if "application/json" not in request.headers.get("content-type", ""):
        raise HTTPException(status_code=415, detail="Send JSON.")
    try:
        data = json.loads(await request.body() or b"{}")
    except ValueError:
        raise HTTPException(status_code=400, detail="The body is not JSON.") from None
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="The body must be a JSON object.")
    return data


@app.post("/sql/login")
async def login(request: Request, response: Response) -> Any:
    data = await _json(request)
    user = check_password(str(data.get("name", "")), str(data.get("password", "")))
    if user is None:
        raise HTTPException(status_code=401, detail="The name or the password is wrong, or the name must wait 5 minutes.")
    response.set_cookie(SESSION_COOKIE, make_session(user.name), max_age=SESSION_SECONDS, httponly=True,
                        samesite="strict", secure=os.environ.get("SQL_COOKIE_SECURE", "1") != "0", path="/sql")
    return _me(user)


@app.post("/sql/logout")
def logout(response: Response) -> Any:
    response.delete_cookie(SESSION_COOKIE, path="/sql")
    return {"ok": True}


def _me(user: User) -> dict[str, Any]:
    return {"name": user.name, "role": user.role_name, "pii": user.role.pii, "edit_semantics": user.edit_semantics,
            "manage_users": user.manage_users}


@app.get("/sql/me")
def me(user: User = Depends(current_user)) -> Any:
    return _me(user)


@app.post("/sql/build-pass")
def build_pass_for(user: User = Depends(current_user)) -> Any:
    """A 10-minute pass that tells Build & run who this user is (docs/workspaces-plan.md §1)."""
    issued = build_pass.make(user.name)
    if issued is None:
        raise HTTPException(status_code=503, detail="Build & run projects are not set up here.")
    return issued


# ---------------------------------------------------------------- users (for a role that may manage them)

@app.get("/sql/users")
def list_users(user: User = Depends(user_manager)) -> Any:
    data = _load_users()
    return {"roles": sorted(data["roles"]),
            "users": [{"name": name, "role": entry["role"]} for name, entry in sorted(data["users"].items())]}


@app.put("/sql/users/{name}")
async def save_user(name: str, request: Request, user: User = Depends(user_manager)) -> Any:
    """Add a user, or give a user a new password and role."""
    data = await _json(request)
    role = str(data.get("role", ""))
    if name == user.name and role != user.role_name:
        raise HTTPException(status_code=409, detail="You cannot change your own role.")
    try:
        add_user(name, role, str(data.get("password", "")))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    _failed.pop(name, None)  # a new password also ends a wait after wrong passwords
    logger.info("user %s saved with role %s by %s", name, role, user.name)
    return {"ok": True}


@app.delete("/sql/users/{name}")
def delete_user(name: str, user: User = Depends(user_manager)) -> Any:
    if name == user.name:
        raise HTTPException(status_code=409, detail="You cannot remove yourself.")
    if not remove_user(name):
        raise HTTPException(status_code=404, detail=f"No user named {name}.")
    logger.info("user %s removed by %s", name, user.name)
    return {"ok": True}


@app.get("/sql/")
def chat_page() -> Any:
    return FileResponse(STATIC / "chat.html", headers=_NO_CACHE)


@app.get("/sql/ba")
def ba_page() -> Any:
    return FileResponse(STATIC / "ba.html", headers=_NO_CACHE)


# ---------------------------------------------------------------- the BA form (no model inside)

def _refuse(exc: StoreError) -> HTTPException:
    return HTTPException(status_code=409, detail=str(exc))


def _metrics_payload(semantic_store: SemanticStore, dataset: dict[str, Any]) -> list[dict[str, Any]]:
    """The metrics of one view as the form shows them: the draft, its rule errors, and whether the
    published version holds the same expression (``live``)."""
    view = dataset["name"]
    errors = semantic_store._metric_rules(semantic_store.models())[0]
    live = {}
    if semantic_store.current_version():
        published = semantic_store.index().views.get(view)
        live = {m.name: m.expression for m in published.metrics} if published else {}
    out = []
    for metric in dataset.get("metrics", []):
        name, expression = metric["name"], (metric.get("expression") or {}).get("sql", "")
        head = f"metric {name} of {view}: "
        out.append({
            "name": name, "expression": expression, "description": metric.get("description", ""),
            "datatype": metric.get("datatype", ""),
            "errors": [e[len(head):] for e in errors if e.startswith(head)],
            "live": live.get(name) == expression,
        })
    return out


def _view_payload(view: str) -> dict[str, Any]:
    """One view as the form shows it: the dataset, its pre-filled joins, who holds the lock."""
    semantic_store = store()
    for model in semantic_store.models().values():
        for dataset in model["datasets"]:
            if dataset["name"] == view.upper():
                context = dataset.get("ai_context") if isinstance(dataset.get("ai_context"), dict) else {}
                return {
                    "name": dataset["name"], "family": model["name"], "source": dataset["source"],
                    "primary_key": dataset.get("primary_key", []), "use_when": dataset.get("description", ""),
                    "synonyms": context.get("synonyms", []),
                    "default_filters": ossie.get_ext(dataset).get("default_filters", []),
                    "fields": [{
                        "name": f["name"], "datatype": f.get("datatype", ""), "label": f.get("label", ""),
                        "description": f.get("description", ""), "pii": bool(ossie.get_ext(f).get("pii")),
                        "synonyms": (f.get("ai_context") or {}).get("synonyms", []) if isinstance(f.get("ai_context"), dict) else [],
                    } for f in dataset.get("fields", [])],
                    "joins": [{
                        "name": r["name"], "to": r["to"], "from_columns": r["from_columns"], "to_columns": r["to_columns"],
                        "fixed": ossie.get_ext(r).get("fixed", {}), "confirmed": ossie.get_ext(r).get("confirmed"),
                    } for m in semantic_store.models().values() for r in m.get("relationships", []) if r["from"] == dataset["name"]],
                    "locked_by": semantic_store.lock_owner(dataset["name"]),
                    "metrics": _metrics_payload(semantic_store, dataset),
                }
    raise HTTPException(status_code=404, detail=f"No view named {view}.")


@app.get("/sql/semantics/views")
def semantic_views(user: User = Depends(semantic_editor)) -> Any:
    semantic_store = store()
    errors = semantic_store.rule_errors()
    version = semantic_store.current_version()
    published = set(semantic_store.index().views) if version else set()
    locks = semantic_store._locks()  # read once: a real store has hundreds of views
    # An error starts with "VIEW:" or "VIEW.ATTRIBUTE:"; a join error is counted for no view here.
    counts: dict[str, int] = {}
    for error in errors:
        head = error.split(":", 1)[0].split(".", 1)[0]
        counts[head] = counts.get(head, 0) + 1
    return {
        "published_version": version,
        "rule_errors": errors,
        "held_back": len(semantic_store.held_back()),
        "views": [{"name": d["name"], "family": m["name"], "locked_by": (locks.get(d["name"]) or {}).get("user"),
                   "errors": counts.get(d["name"], 0), "published": d["name"] in published}
                  for m in semantic_store.models().values() for d in m["datasets"]],
    }


@app.get("/sql/semantics/views/{view}")
def semantic_view(view: str, user: User = Depends(semantic_editor)) -> Any:
    return _view_payload(view)


@app.post("/sql/semantics/views/{view}/lock")
def lock_view(view: str, user: User = Depends(semantic_editor)) -> Any:
    try:
        store().lock(view, user.name)
    except StoreError as exc:
        raise _refuse(exc) from None
    return _view_payload(view)


@app.delete("/sql/semantics/views/{view}/lock")
def unlock_view(view: str, user: User = Depends(semantic_editor)) -> Any:
    store().unlock(view, user.name)
    return {"ok": True}


@app.put("/sql/semantics/views/{view}")
async def save_view(view: str, request: Request, user: User = Depends(semantic_editor)) -> Any:
    edit = await _json(request)
    try:
        store().save_view(view, user.name, edit)
    except (StoreError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=409, detail=str(exc) or "The edit is not valid.") from None
    return _view_payload(view)


@app.put("/sql/semantics/views/{view}/metrics/{name}")
async def save_metric(view: str, name: str, request: Request, user: User = Depends(semantic_editor)) -> Any:
    """Add or replace one metric of a view. It is a draft until a publish, and a publish leaves it
    out while it has a rule error. The caller must hold the lock of the view."""
    data = await _json(request)
    try:
        store().save_metric(view, user.name, name, str(data.get("expression", "")),
                            str(data.get("description", "")), str(data.get("datatype", "")))
    except StoreError as exc:
        raise _refuse(exc) from None
    return _view_payload(view)


@app.delete("/sql/semantics/views/{view}/metrics/{name}")
def delete_metric(view: str, name: str, user: User = Depends(semantic_editor)) -> Any:
    try:
        store().save_metric(view, user.name, name)  # an empty expression removes the draft
    except StoreError as exc:
        raise _refuse(exc) from None
    return _view_payload(view)


@app.post("/sql/semantics/joins/{name}")
async def confirm_join(name: str, request: Request, user: User = Depends(semantic_editor)) -> Any:
    data = await _json(request)
    try:
        store().confirm_join(name, user.name, bool(data.get("confirmed")))
    except StoreError as exc:
        raise _refuse(exc) from None
    return {"ok": True}


def _rules_payload() -> dict[str, Any]:
    """The house rules as the form shows them: each draft with its problems, whether the published
    version holds the same wording (``live``), who holds its lock; and what a scope can name."""
    semantic_store = store()
    found = semantic_store.rule_problems()
    index = semantic_store.index() if semantic_store.current_version() else None
    live = {r.id: r.sha256 for r in index.rules} if index else {}
    live_concepts = {m.name: m.concept for v in index.views.values() for m in v.metrics if m.dimensions} if index else {}
    locks = semantic_store._locks()
    models = semantic_store.models()
    out = []
    for rid, (meta, body) in semantic_store.rules().items():
        verified = meta.get("verified") or []
        last = (verified[-1] if isinstance(verified, list) else verified) if verified else {}
        out.append({
            "id": rid, "title": meta.get("title", ""), "text": body, "status": meta.get("status", "stable"),
            "scope": list(okf.scope_of(meta)), "semantic_model": okf.model_stem(meta),
            "approved_by": last.get("by", ""), "approved_at": last.get("at", ""),
            "problems": found.get(rid, []),
            "live": live_concepts.get(str(meta.get("metric", "")).upper()) == body
            if meta.get("type") == okf.METRIC else live.get(rid) == text_hash(body),
            "locked_by": (locks.get(f"RULE:{rid.upper()}") or {}).get("user"),
            "type": meta.get("type", okf.TYPE), "metric": meta.get("metric", ""),
            "dimensions": list(okf.dimensions_of(meta)),
            "default_time": "".join(okf.dimensions_of({"dimensions": meta.get("default_time_dimension") or ""})),
        })
    metrics = sorted(m["name"] for model in models.values() for d in model.get("datasets", []) for m in d.get("metrics", []))
    return {"rules": out, "families": sorted(m["name"] for m in models.values()), "models": sorted(models),
            "metrics": metrics}


def _rule_call(action: Callable[[], None]) -> Any:
    try:
        action()
    except StoreError as exc:
        raise _refuse(exc) from None
    return _rules_payload()


@app.get("/sql/semantics/rules")
def semantic_rules(user: User = Depends(semantic_editor)) -> Any:
    return _rules_payload()


@app.post("/sql/semantics/rules/{rid}/lock")
def lock_rule(rid: str, user: User = Depends(semantic_editor)) -> Any:
    return _rule_call(lambda: store().lock_rule(rid, user.name))


@app.delete("/sql/semantics/rules/{rid}/lock")
def unlock_rule(rid: str, user: User = Depends(semantic_editor)) -> Any:
    return _rule_call(lambda: store().unlock_rule(rid, user.name))


@app.put("/sql/semantics/rules/{rid}")
async def save_rule(rid: str, request: Request, user: User = Depends(semantic_editor)) -> Any:
    """Add or change a house rule. It is a draft until an analyst approves it, and it reaches the agent
    at the next publish."""
    data = await _json(request)
    scope = data.get("scope") or ["all"]
    if not isinstance(scope, list) or not all(isinstance(x, str) for x in scope):
        raise HTTPException(status_code=400, detail="scope must be a list of texts.")
    dimensions = data.get("dimensions") or []
    if not isinstance(dimensions, list) or not all(isinstance(x, str) for x in dimensions):
        raise HTTPException(status_code=400, detail="dimensions must be a list of texts.")
    edit = {"title": str(data.get("title", "")), "text": str(data.get("text", "")), "scope": scope,
            "semantic_model": str(data.get("semantic_model", "")), "type": str(data.get("type", "Rule")),
            "metric": str(data.get("metric", "")), "dimensions": dimensions,
            "default_time_dimension": str(data.get("default_time", ""))}
    return _rule_call(lambda: store().save_rule(rid, user.name, edit))


@app.post("/sql/semantics/rules/{rid}/approve")
def approve_rule(rid: str, user: User = Depends(semantic_editor)) -> Any:
    return _rule_call(lambda: store().approve_rule(rid, user.name))


@app.post("/sql/semantics/rules/{rid}/retire")
async def retire_rule(rid: str, request: Request, user: User = Depends(semantic_editor)) -> Any:
    data = await _json(request)
    return _rule_call(lambda: store().deprecate_rule(rid, user.name, str(data.get("superseded_by", ""))))


@app.post("/sql/semantics/publish")
async def publish(request: Request, user: User = Depends(semantic_editor)) -> Any:
    """Publish the views with no rule error as a new version. A view with an error is held back as a
    draft. Refused when a view that is published now has an error, or when no view is without one.

    With ``views`` in the body (a list of names), the new version holds the views that are published
    now plus the named ones, and no other: this is how the page publishes. Without it, every view with
    no rule error is published."""
    data = await _json(request)
    chosen = data.get("views")
    if chosen is not None and (not isinstance(chosen, list) or not all(isinstance(v, str) for v in chosen)):
        raise HTTPException(status_code=400, detail="views must be a list of view names.")
    semantic_store = store()
    try:
        version = semantic_store.publish(add=None if chosen is None else {v.upper() for v in chosen})
    except StoreError as exc:
        raise HTTPException(status_code=409, detail={"message": str(exc), "rule_errors": semantic_store.rule_errors()[:200]}) from None
    index = semantic_store.index()
    held = len(semantic_store.held_back())
    logger.info("semantic version %s published by %s: %s views, %s held back", version, user.name, len(index.views), held)
    return {"version": version, "views": len(index.views), "held_back": held,
            "next": "Run the smoke set (SQL eval, gate: smoke) before users rely on this version."}


# ---------------------------------------------------------------- long-lane jobs

@app.get("/sql/jobs")
def jobs(user: User = Depends(current_user)) -> Any:
    """The user's long queries whose results are still kept, newest first."""
    return {"jobs": sql_proxy.list_jobs(user.name)}


@app.get("/sql/jobs/{job_id}")
def job(job_id: str, user: User = Depends(current_user)) -> Any:
    status = sql_proxy.job_status(job_id, user.name)
    if status is None:
        raise HTTPException(status_code=404, detail="No such job.")
    return status


@app.get("/sql/jobs/{job_id}/rows")
def job_rows(job_id: str, offset: int = 0, limit: int = 1000, user: User = Depends(current_user)) -> Any:
    page = sql_proxy.job_rows(job_id, user.name, offset=max(offset, 0), limit=max(1, limit))
    if page is None:
        raise HTTPException(status_code=404, detail="No finished job with this id.")
    return page


@app.delete("/sql/jobs/{job_id}")
def cancel_job(job_id: str, user: User = Depends(current_user)) -> Any:
    if not sql_proxy.cancel_job(job_id, user.name):
        raise HTTPException(status_code=404, detail="No queued or running job with this id.")
    return {"ok": True}


# ---------------------------------------------------------------- the chat

MAX_QUESTION_CHARS = 2000
HISTORY_TURNS = 5  # how many earlier questions a follow-up is restated from
POLL_S = 0.5
PING_S = 15.0
RUN_MAX_S = float(os.environ.get("SQL_RUN_MAX_S", "180"))  # a question that takes longer is stopped
NOT_AVAILABLE = "The service is not available now. Nothing was run. Try again later."
STEP_TEXT = {
    "intent": "Choosing the data areas for the question",
    "list_views": "Reading the list of views",
    "get_view_semantics": "Reading the meaning of the chosen views",
    "get_join_path": "Looking up the approved joins",
    "lookup_codes": "Looking up code values",
    "ask_user": "Asking you a question",
    "static_check": "Checking the statement",
    "back_translation": "Comparing the statement with your question",
    "verdict": "Recording the check's verdict",
    "cache_hit": "Using a statement that was verified before",
    "run": "Running the statement",
}


@dataclass
class Turn:
    """One question of one user, from the start of its run to its answer."""

    run_id: str
    user: str
    session_id: str
    question: str
    token: str  # the proxy run's token
    started: float = field(default_factory=time.time)
    answer: Optional[dict[str, Any]] = None


_TURNS: dict[str, Turn] = {}
_SESSIONS: dict[tuple[str, str], list[str]] = {}  # (user, session id) -> the complete questions asked so far


def _append(name: str, record: dict[str, Any]) -> None:
    """One JSON line in ``<data dir>/logs/<name>``. A log that cannot be written never stops an answer."""
    try:
        path = data_dir() / "logs" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as out:
            out.write(json.dumps({"at": round(time.time(), 3), **record}, ensure_ascii=False) + "\n")
    except OSError:
        logger.warning("could not write the log %s", name, exc_info=True)


async def _runner(method: str, path: str, body: Any = None) -> httpx.Response:
    """One call to the SQL runner (a seam: the tests put a scripted runner here)."""
    url = os.environ.get("SQL_RUNNER_URL", "http://127.0.0.1:7800").rstrip("/")
    token = os.environ.get("SQL_RUNNER_TOKEN", "")
    async with httpx.AsyncClient(timeout=15.0) as client:
        return await client.request(method, f"{url}{path}", json=body, headers={"Authorization": f"Bearer {token}"})


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _step_text(event: dict[str, Any]) -> Optional[str]:
    name = event.get("tool") if event.get("type") == "tool_call" else event.get("step") if event.get("type") == "pipeline" else None
    return STEP_TEXT.get(str(name))


def stamp_of(result: dict[str, Any]) -> dict[str, str]:
    """The version stamp of an answer: it is on every log line and every answer."""
    return {"semantic": str(result.get("semantic_version", "")), "prompt": str(result.get("prompt_version", "")),
            "model": str(result.get("model", "")), "checker": str(result.get("checker_version", "")),
            "test_data": sql_proxy.TEST_DATA_VERSION}


# ---------------------------------------------------------------- the daily spend cap

DAILY_USD_PER_USER = float(os.environ.get("SQL_DAILY_USD_PER_USER", "10"))  # 2 until 2026-12-15
DAILY_USD = float(os.environ.get("SQL_DAILY_USD", "30"))  # all users together; 10 until 2026-12-15
RESERVED_USD = 0.10  # held for a question while it runs, and charged when the runner reports no cost


def _today() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime())  # the day changes at 00:00 UTC


def spent_today() -> dict[str, float]:
    """Model spend of today for each user. It is in a file, so a restart does not reset the cap."""
    path = data_dir() / "data" / "spend.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return dict(data["users"]) if data.get("day") == _today() else {}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, KeyError, TypeError):
        # Fail closed: a ledger that cannot be read stops questions, it does not make them free.
        raise HTTPException(status_code=503, detail=NOT_AVAILABLE) from None


def _add_spend(user: str, usd: float) -> None:
    users = spent_today()
    users[user] = round(max(users.get(user, 0.0) + usd, 0.0), 6)
    path = data_dir() / "data" / "spend.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"day": _today(), "users": users}), encoding="utf-8")


def _reserve_spend(user: str) -> None:
    """Refuse the question if a daily limit is reached; else hold an amount for it until it ends.
    Holding it first means many questions sent at the same moment cannot pass the limit together."""
    users = spent_today()
    if users.get(user, 0.0) >= DAILY_USD_PER_USER:
        raise HTTPException(status_code=429, detail="You have reached today's limit for questions. It starts again at 00:00 UTC.")
    if sum(users.values()) >= DAILY_USD:
        raise HTTPException(status_code=429, detail="Today's limit for all users is reached. It starts again at 00:00 UTC.")
    _add_spend(user, RESERVED_USD)


def _finish(turn: Turn, run: sql_proxy.SqlRun, result: dict[str, Any], summary: Optional[dict[str, Any]],
            ran: bool = True) -> dict[str, Any]:
    """Build the answer for the browser, log it, and queue it for the analysts if it is a refusal.
    ``ran`` is False when the runner never started the question, so no model was called."""
    cost = (summary or {}).get("cost_usd")
    try:  # replace the held amount by the real cost; an unknown cost of a started run keeps the held amount
        _add_spend(turn.user, (float(cost) if cost is not None else RESERVED_USD if ran else 0.0) - RESERVED_USD)
    except Exception:
        logger.warning("could not record the spend of %s; the held amount stays", turn.run_id, exc_info=True)
    answer: dict[str, Any] = {
        "run_id": turn.run_id, "status": result.get("status", "refused"), "message": result.get("message", ""),
        "question": turn.question, "restated": result.get("restated", turn.question),
        "sql": result.get("sql", ""), "views": result.get("views", []), "filters": [],
        "verdict": result.get("verdict"), "tag": result.get("tag", ""), "cached": bool(result.get("cached")),
        "stamp": stamp_of(result), "columns": [], "rows": [], "masked": [], "empty": [],
        "rules": list(result.get("rules") or []),
    }
    if answer["status"] == "answered":
        if run.result is None:  # the pipeline says "answered" but the proxy holds no rows: never trust that
            answer.update(status="refused", message=NOT_AVAILABLE, tag="data")
        else:
            answer.update({k: run.result[k] for k in ("sql", "views", "filters", "columns", "rows", "masked")})
            answer["empty"] = list(run.result.get("empty") or [])
    elif answer["status"] == "queued":
        job = sql_proxy.job_status(run.job_id, turn.user) if run.job_id else None
        if job is None:
            answer.update(status="refused", message=NOT_AVAILABLE, tag="data")
        else:
            answer.update(job_id=run.job_id, sql=job["sql"], views=job["views"], filters=job["filters"])
    elif answer["status"] != "refused":
        answer.update(status="refused", message=NOT_AVAILABLE, tag="data")
    turn.answer = answer
    usage = summary or {}
    logged = {k: answer[k] for k in ("run_id", "status", "question", "restated", "sql", "views", "verdict", "tag", "cached", "stamp", "rules")}
    logged.update(user=turn.user, session_id=turn.session_id, row_count=len(answer["rows"]),
                  seconds=round(time.time() - turn.started, 2), cost_usd=usage.get("cost_usd"),
                  requests=usage.get("requests"), message=answer["message"],
                  # for the analysts' inbox (below): what the agent asked, and what it looked up in vain
                  asked=[{"question": q.question, "term": q.term, "options": [o["label"] for o in q.options],
                          "status": q.status, "answer": q.answer} for q in run.questions.values()],
                  misses=list(run.misses))
    _append("questions.jsonl", logged)
    if answer["status"] == "refused":
        _append("queue.jsonl", {**logged, "source": "refusal"})
    if answer["status"] in ("answered", "queued"):
        _SESSIONS.setdefault((turn.user, turn.session_id), []).append(answer["restated"])
    return answer


async def _stream(turn: Turn, run: sql_proxy.SqlRun, history: list[str]) -> AsyncIterator[str]:
    """One question, live: start the run, pass on its steps and its clarifying question, then the answer.
    Whatever goes wrong, the user gets a refusal and nothing unverified runs."""
    yield _sse("run", {"run_id": turn.run_id, "session_id": turn.session_id})
    result: dict[str, Any] = {"status": "refused", "message": NOT_AVAILABLE, "tag": "data"}
    summary = None
    runner_id = ""
    try:
        task = json.dumps({"question": turn.question, "history": history})
        proxy_url = f"{os.environ.get('SQL_PROXY_URL_FOR_RUNS', 'http://127.0.0.1:7801').rstrip('/')}/r/{run.token}"
        started = await _runner("POST", "/runs", {"task": task, "proxy_url": proxy_url, **({"model": m} if (m := os.environ.get("SQL_MODEL")) else {})})
        if started.status_code != 202:
            raise RuntimeError(f"the runner answered {started.status_code}")
        runner_id = started.json()["id"]
        cursor, asked, last_sent = 0, set(), time.monotonic()
        while time.time() - turn.started < _run_limit(run):
            page = (await _runner("GET", f"/runs/{runner_id}/events?after={cursor}")).json()
            cursor = page.get("next", cursor)
            out = []
            for event in page.get("events", []):
                if event.get("type") == "pipeline" and event.get("step") == "restated":
                    out.append(_sse("restated", {"question": event.get("question", "")}))
                elif text := _step_text(event):
                    out.append(_sse("step", {"text": text}))
            for question in run.questions.values():
                if question.id not in asked:
                    asked.add(question.id)
                    out.append(_sse("question", {"id": question.id, "question": question.question, "options": question.options}))
            for chunk in out:
                yield chunk
            if out:
                last_sent = time.monotonic()
            if page.get("status") != "running" and not page.get("events"):
                final = (await _runner("GET", f"/runs/{runner_id}")).json()
                summary = final.get("summary")
                text = str(final.get("answer") or "").strip()
                parsed = json.loads(text[text.index("{"):]) if "{" in text else None
                if isinstance(parsed, dict) and final.get("exit_code") == 0:
                    result = parsed
                break
            if time.monotonic() - last_sent > PING_S:
                yield ": ping\n\n"
                last_sent = time.monotonic()
            await asyncio.sleep(POLL_S)
        else:
            with contextlib.suppress(Exception):
                await _runner("DELETE", f"/runs/{runner_id}")
            waiting = any(q.status == "pending" for q in run.questions.values())
            message = (
                f"The agent asked you a question and had no answer within {sql_proxy.LIMITS.question_timeout_s / 60:g} minutes, so it "
                "stopped. Nothing was run. Ask again and choose one of its answers, or say it in the question."
                if waiting
                else "The question took too long. Nothing was run."
            )
            result = {"status": "refused", "message": message, "tag": "data"}
    except Exception:
        logger.warning("the question %s failed; refusing", turn.run_id, exc_info=True)
    finally:
        answer = _finish(turn, run, result, summary, ran=bool(runner_id))
        sql_proxy.end_run(run.token)
    yield _sse("answer", answer)



def _run_limit(run: sql_proxy.SqlRun) -> float:
    """How long a question may run. RUN_MAX_S is the agent's own working time; each question the
    agent asks the user adds the time it may wait for the answer, so the agent's own "no answer"
    path ends the run rather than this limit (two questions: 780 s, under the runner's 900 s)."""
    return RUN_MAX_S + sql_proxy.LIMITS.question_timeout_s * len(run.questions)


@app.post("/sql/ask")
async def ask(request: Request, user: User = Depends(current_user)) -> StreamingResponse:
    data = await _json(request)
    question = str(data.get("question", "")).strip()
    if not question or len(question) > MAX_QUESTION_CHARS:
        raise HTTPException(status_code=400, detail=f"The question must have 1 to {MAX_QUESTION_CHARS} characters.")
    try:
        index = store().index()
    except StoreError:
        raise HTTPException(status_code=503, detail="No semantic version is published yet.") from None
    session_id = str(data.get("session_id") or "")
    if (user.name, session_id) not in _SESSIONS:
        session_id = uuid.uuid4().hex[:16]
        _SESSIONS[(user.name, session_id)] = []
    history = _SESSIONS[(user.name, session_id)][-HISTORY_TURNS:]
    _reserve_spend(user.name)
    run = sql_proxy.new_run(user.name, user.role, index, question=question)
    turn = Turn(run_id=uuid.uuid4().hex[:16], user=user.name, session_id=session_id, question=question, token=run.token)
    _TURNS[turn.run_id] = turn
    for old in [i for i, item in _TURNS.items() if time.time() - item.started > 24 * 3600]:
        _TURNS.pop(old, None)
    return StreamingResponse(_stream(turn, run, list(history)), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/sql/evaluate")
async def evaluate(request: Request, user: User = Depends(semantic_editor)) -> Any:
    """The evaluator alone, on one question and one statement: its verdict. Nothing is run and no row
    is read. It is for the gate's test of the deployed evaluator; it costs model money, so it counts
    for the user's day like a question. Whatever goes wrong, the verdict is "unsure"."""
    data = await _json(request)
    question, sql = str(data.get("question", "")).strip(), str(data.get("sql", "")).strip()
    if not question or len(question) > MAX_QUESTION_CHARS or not sql or len(sql) > 8000:
        raise HTTPException(status_code=400, detail="A question and a statement are needed, of a fair length.")
    try:
        index = store().index()
    except StoreError:
        raise HTTPException(status_code=503, detail="No semantic version is published yet.") from None
    _reserve_spend(user.name)
    run = sql_proxy.new_run(user.name, user.role, index, question=question, visitor=False)
    verdict: dict[str, Any] = {"verdict": "unsure", "reason": NOT_AVAILABLE}
    cost, runner_id, started_at = None, "", time.time()
    try:
        task = json.dumps({"mode": "evaluate", "question": question, "sql": sql,
                           "dropped_filters": [str(v) for v in (data.get("dropped_filters") or [])][:20]})
        proxy_url = f"{os.environ.get('SQL_PROXY_URL_FOR_RUNS', 'http://127.0.0.1:7801').rstrip('/')}/r/{run.token}"
        started = await _runner("POST", "/runs", {"task": task, "proxy_url": proxy_url, **({"model": m} if (m := os.environ.get("SQL_MODEL")) else {})})
        if started.status_code != 202:
            raise RuntimeError(f"the runner answered {started.status_code}")
        runner_id = started.json()["id"]
        while time.time() - started_at < RUN_MAX_S:
            if (await _runner("GET", f"/runs/{runner_id}/events?after=0")).json().get("status") != "running":
                final = (await _runner("GET", f"/runs/{runner_id}")).json()
                cost = (final.get("summary") or {}).get("cost_usd")
                text = str(final.get("answer") or "").strip()
                parsed = json.loads(text[text.index("{"):]) if "{" in text else None
                if isinstance(parsed, dict) and final.get("exit_code") == 0 and isinstance(parsed.get("verdict"), dict):
                    verdict = parsed["verdict"]
                break
            await asyncio.sleep(POLL_S)
        else:
            with contextlib.suppress(Exception):
                await _runner("DELETE", f"/runs/{runner_id}")
    except Exception:
        logger.warning("the evaluation for %s failed; the verdict is unsure", user.name, exc_info=True)
    finally:
        sql_proxy.end_run(run.token)
        try:  # as for a question: the real cost replaces the held amount
            _add_spend(user.name, (float(cost) if cost is not None else RESERVED_USD if runner_id else 0.0) - RESERVED_USD)
        except Exception:
            logger.warning("could not record the spend of an evaluation; the held amount stays", exc_info=True)
    return {"verdict": verdict.get("verdict", "unsure"), "reason": str(verdict.get("reason", ""))[:600], "cost_usd": cost}


def _turn_of(run_id: str, user: User) -> Turn:
    turn = _TURNS.get(run_id)
    if turn is None or turn.user != user.name:
        raise HTTPException(status_code=404, detail="No such question.")
    return turn


@app.post("/sql/runs/{run_id}/questions/{question_id}")
async def answer_question(run_id: str, question_id: str, request: Request, user: User = Depends(current_user)) -> Any:
    """The user's answer to the clarifying question of their own run."""
    data = await _json(request)
    turn = _turn_of(run_id, user)
    if not str(data.get("answer", "")).strip() or not sql_proxy.answer_question(turn.token, question_id, str(data["answer"])):
        raise HTTPException(status_code=409, detail="This question is not open any more.")
    return {"ok": True}


@app.post("/sql/feedback")
async def feedback(request: Request, user: User = Depends(current_user)) -> Any:
    """The user marks an answer as wrong. It goes to the queue that the analysts and QA read."""
    data = await _json(request)
    turn = _turn_of(str(data.get("run_id", "")), user)
    if turn.answer is None:
        raise HTTPException(status_code=409, detail="This question has no answer yet.")
    answer = turn.answer
    # A wrong answer that the evaluator passed is an evaluator miss; a refusal keeps its own tag.
    tag = "evaluator miss" if answer["status"] in ("answered", "queued") else answer["tag"]
    _append("queue.jsonl", {**{k: answer[k] for k in ("run_id", "status", "question", "restated", "sql", "views", "verdict", "stamp")},
                            "user": user.name, "tag": tag, "source": "user", "note": str(data.get("note", ""))[:1000]})
    return {"ok": True}



# ---------------------------------------------------------------- the analysts' inbox
# What users ran into, grouped by the term the agent did not know (docs/sql-feedback-loop-plan.md).
# Built from the log files at each request, by plain code: no model, and no user names in the output.


def _words(text: str) -> str:
    return " ".join("".join(c if c.isalnum() else " " for c in str(text).lower()).split())


def _log_lines(name: str) -> list[dict[str, Any]]:
    path = data_dir() / "logs" / name
    if not path.exists():
        return []
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        with contextlib.suppress(ValueError):
            lines.append(json.loads(line))
    return lines


def _inbox_path() -> Path:
    return data_dir() / "data" / "inbox.json"


def _inbox_state() -> dict[str, Any]:
    with contextlib.suppress(OSError, ValueError):
        state = json.loads(_inbox_path().read_text(encoding="utf-8"))
        return {"merged": dict(state.get("merged") or {}), "dismissed": dict(state.get("dismissed") or {})}
    return {"merged": {}, "dismissed": {}}


def _save_inbox_state(state: dict[str, Any]) -> None:
    # ponytail: read, change, write without a lock; two analysts clicking at the same moment can lose one
    # click. Add a file lock if the inbox gets more than a few analysts.
    path = _inbox_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")


def _terms_of(line: dict[str, Any]) -> set[str]:
    """The unclear words the agent named when it asked; else the words it searched the code lists for
    and found nothing; else the restated question."""
    named = {_words(q.get("term", "")) for q in line.get("asked") or []} - {""}
    searched = {_words(m.get("search", "")) for m in line.get("misses") or []} - {""}
    return named or searched or {_words(line.get("restated") or line.get("question") or "")} - {""}


def _top(counter: dict[str, int], n: int) -> list[list[Any]]:
    return [[k, v] for k, v in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[:n]]


def inbox_rows() -> list[dict[str, Any]]:
    state = _inbox_state()
    wrong: dict[str, list[str]] = {}
    for item in _log_lines("queue.jsonl"):
        if item.get("source") == "user":
            wrong.setdefault(str(item.get("run_id", "")), []).append(str(item.get("note") or "")[:300])

    def merged(term: str) -> str:
        for _ in range(10):  # a chain of merges; ten is more than anyone makes by hand
            term = state["merged"].get(term, term)
        return term

    rows: dict[str, dict[str, Any]] = {}
    for line in _log_lines("questions.jsonl"):
        asked = line.get("asked") or []
        refused = line.get("status") == "refused"
        notes = wrong.get(str(line.get("run_id", "")), [])
        if not (asked or line.get("misses") or refused or notes):
            continue
        for term in {merged(t) for t in _terms_of(line)}:
            row = rows.setdefault(term, {"term": term, "runs": 0, "asked": 0, "answered": 0, "unanswered": 0,
                                         "refusals": {}, "wrong": 0, "notes": [], "answers": {}, "agent_asked": {},
                                         "misses": {}, "questions": {}, "first": line.get("at", 0), "last": 0})
            row["runs"] += 1
            row["first"], row["last"] = min(row["first"], line.get("at", 0)), max(row["last"], line.get("at", 0))
            row["questions"][line.get("question", "")] = row["questions"].get(line.get("question", ""), 0) + 1
            for q in asked:
                row["asked"] += 1
                row["agent_asked"][q.get("question", "")] = row["agent_asked"].get(q.get("question", ""), 0) + 1
                if q.get("status") == "answered":
                    row["answered"] += 1
                    row["answers"][q.get("answer", "")] = row["answers"].get(q.get("answer", ""), 0) + 1
                else:
                    row["unanswered"] += 1
            for m in line.get("misses") or []:
                key = f"{m.get('view')}.{m.get('column')}" + (f' "{m["search"]}"' if m.get("search") else " (no values)")
                row["misses"][key] = row["misses"].get(key, 0) + 1
            if refused:
                tag = line.get("tag") or "refused"
                row["refusals"][tag] = row["refusals"].get(tag, 0) + 1
            row["wrong"] += len(notes)
            row["notes"] += [n for n in notes if n][:3]
    out = []
    for term, row in rows.items():
        gone = state["dismissed"].get(term)
        row["status"] = "open" if not gone else ("came back" if row["last"] > gone["at"] else "dismissed")
        row["dismissed"] = gone
        row["merged_from"] = sorted(t for t in state["merged"] if merged(t) == term)
        for key, n in (("answers", 5), ("agent_asked", 3), ("misses", 5), ("questions", 5)):
            row[key] = _top(row[key], n)
        row["notes"] = row["notes"][:3]
        out.append(row)
    return sorted(out, key=lambda r: (r["status"] == "dismissed", -r["last"]))


@app.get("/sql/semantics/inbox")
def inbox(user: User = Depends(semantic_editor)) -> Any:
    """What users ran into, one row for each term: the agent's questions and the answers given, the code
    lookups that found nothing, refusals and answers marked wrong. For analysts only; no user names."""
    return {"rows": inbox_rows()}


@app.post("/sql/semantics/inbox/merge")
async def inbox_merge(request: Request, user: User = Depends(semantic_editor)) -> Any:
    """Count the row ``term`` under ``into`` from now on; an empty ``into`` undoes the merge."""
    data = await _json(request)
    term, into = _words(data.get("term", "")), _words(data.get("into", ""))
    if not term or term == into:
        raise HTTPException(status_code=400, detail="Give a row and another row to merge it into.")
    state = _inbox_state()
    if into:
        state["merged"][term] = into
    else:
        state["merged"].pop(term, None)
    _save_inbox_state(state)
    return {"rows": inbox_rows()}


@app.post("/sql/semantics/inbox/dismiss")
async def inbox_dismiss(request: Request, user: User = Depends(semantic_editor)) -> Any:
    """Set a row aside with a reason. It comes back when the term turns up again later. An empty reason
    opens the row again."""
    data = await _json(request)
    term, reason = _words(data.get("term", "")), str(data.get("reason", "")).strip()[:300]
    if not term:
        raise HTTPException(status_code=400, detail="Give the row to set aside.")
    state = _inbox_state()
    if reason:
        state["dismissed"][term] = {"reason": reason, "by": user.name, "at": round(time.time(), 3)}
    else:
        state["dismissed"].pop(term, None)
    _save_inbox_state(state)
    return {"rows": inbox_rows()}

def main() -> None:
    import argparse
    import getpass

    import uvicorn

    parser = argparse.ArgumentParser(description="The SQL agent's app")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("serve")
    adduser = commands.add_parser("adduser")
    adduser.add_argument("name")
    adduser.add_argument("role")
    args = parser.parse_args()
    if args.command == "adduser":
        add_user(args.name, args.role, getpass.getpass("Password (10 characters or more): "))
        print(f"saved {args.name} ({args.role}) in {_users_path()}")
        return
    uvicorn.run(app, host=os.environ.get("SQL_APP_HOST", "127.0.0.1"), port=int(os.environ.get("SQL_APP_PORT", "7810")))


if __name__ == "__main__":
    main()
