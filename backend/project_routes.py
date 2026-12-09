"""Build & run projects: a lasting, private folder per Build with Data user (docs/workspaces-plan.md).

Every route needs ``X-Build-Pass`` (see ``build_pass``); the user name comes from the pass only, and
the runner, which holds the folders, does the file work. Errors are
``{"error": "<code>", "message": "<one sentence>"}``.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
from typing import Any
from urllib.parse import quote, urlencode

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from backend import api_lookup, build_pass, build_proxy, build_routes

router = APIRouter(prefix="/api/build/projects")
MAX_BODY = 32_000_000  # a 20 MB file as base64, and room
ACTIONS = {"tree", "file", "folder", "move", "upload", "history", "diff", "restore", "search", "zip",
           "review", "review-diff", "check", "pipeline", "release"}
PER_HOUR, DAILY_USD = 20, 10.0  # per signed-in user (docs/workspaces-plan.md §8)
PREVIEWS_PER_HOUR = 10
PIPELINES_PER_HOUR = 20  # each one runs act on the sandbox host (docs/ci-pipeline-plan.md)
CHECKS_PER_HOUR = 600  # Python checks: one a second of typing, after the page's 1-second pause
_PREVIEWS: dict[str, str] = {}  # user (a hash) -> the run id holding their open project preview


class ProjectError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


async def project_error(_: Request, exc: ProjectError) -> JSONResponse:
    return JSONResponse({"error": exc.code, "message": exc.message}, status_code=exc.status)


def build_user(x_build_pass: str = Header("")) -> str:
    name = build_pass.read(x_build_pass)
    if name is None:
        raise ProjectError(401, "sign_in", "Sign in to Build with Data to use projects.")
    return name


@router.get("/whoami")
def whoami(user: str = Depends(build_user)) -> dict[str, Any]:
    return {"user": user}


async def _runner(method: str, path: str, query: dict[str, str] | None = None, body: Any = None) -> Response:
    """Forward to the runner's ``/projects/...`` and hand its answer back as it is."""
    url = path + (("?" + urlencode(query)) if query else "")
    try:
        answer = await build_routes._call_runner(method, url, body, timeout=60.0)
    except Exception:  # noqa: BLE001 - _call_runner raises HTTPException(502) when the host is down
        raise ProjectError(502, "runner_down", "The sandbox host did not answer. Try again in a minute.") from None
    try:
        data = answer.json()
    except ValueError:
        raise ProjectError(502, "runner_down", "The sandbox host gave an answer that is not JSON.") from None
    return JSONResponse(data, status_code=answer.status_code)


def _base(user: str) -> str:
    return f"/projects/{quote(user, safe='')}"


async def _body(request: Request) -> Any:
    if int(request.headers.get("content-length", "0") or 0) > MAX_BODY:
        raise ProjectError(413, "too_big", "One request carries at most 32 MB.")
    raw = await request.body()
    if len(raw) > MAX_BODY:
        raise ProjectError(413, "too_big", "One request carries at most 32 MB.")
    try:
        return await request.json() if raw else {}
    except ValueError:
        raise ProjectError(400, "bad_request", "The body must be JSON.") from None


@router.get("")
async def list_projects(user: str = Depends(build_user)) -> Response:
    return await _runner("GET", _base(user))


@router.post("")
async def save_run(request: Request, user: str = Depends(build_user), x_run_key: str = Header("")) -> Response:
    """A finished run's files become a new project. The browser must hold that run's key."""
    body = await _body(request)
    run_id = str(body.get("run", ""))
    run = build_routes._RUNS.get(run_id)
    if run is None or not x_run_key or not hmac.compare_digest(x_run_key.encode(), run.key.encode()):
        raise ProjectError(404, "no_run", "That run is not yours, or it has gone.")
    return await _runner("POST", _base(user), body={
        "name": body.get("name", ""), "run": run_id, "bank_root": api_lookup.BASE_URL.removesuffix("/Core")})


@router.patch("/{project}")
async def rename(project: str, request: Request, user: str = Depends(build_user)) -> Response:
    return await _runner("PATCH", f"{_base(user)}/{quote(project, safe='')}", body=await _body(request))


@router.delete("/{project}")
async def delete(project: str, user: str = Depends(build_user)) -> Response:
    return await _runner("DELETE", f"{_base(user)}/{quote(project, safe='')}")


@router.post("/{project}/runs", status_code=202)
async def start_run(project: str, body: build_routes.StartRequest, user: str = Depends(build_user),
                    accesstoken: str = Header("")) -> Response:
    """A run on the project's own copy; its changes come back for review (§4)."""
    if not build_routes._public():
        raise ProjectError(401, "closed", "Build & run is not open on this server.")
    token = build_proxy.visitor_token(accesstoken)
    if build_proxy.settings.bancs_token_required and not token:
        raise ProjectError(401, "bank_token", build_proxy.TOKEN_NEEDED)
    who = _who(user)
    client = f"user:{who}"
    blocked = build_routes._guard().check(client, per_hour=PER_HOUR, who=who, who_daily_usd=DAILY_USD)
    if blocked:
        message = build_routes._CAP_MESSAGES.get(blocked[0], blocked[1]).format(n=PER_HOUR)
        raise ProjectError(429, blocked[0], message)
    started = False
    try:
        response = await build_routes._start(body.model_copy(update={"previous": None}), False, token,
                                             (user, project), who)
        started = response.status_code == 202
        return response
    finally:
        if not started:
            build_routes._guard().give_back(client)


def _who(user: str) -> str:
    return hashlib.sha256(f"build-user:{user}".encode()).hexdigest()[:16]  # the ledger keeps no names


@router.post("/{project}/preview")
async def preview(project: str, request: Request, user: str = Depends(build_user),
                  accesstoken: str = Header("")) -> Any:
    """A preview and terminal on a copy of ``main``, or of a run waiting for review (§5).

    It reuses the run preview: the answer carries a run id and key for the usual
    ``/api/build/runs/{id}/preview/...`` routes. Nothing done in it is saved back.
    """
    body = await _body(request)
    who = _who(user)  # with who, the visitors' daily budget does not apply: a preview calls no model
    blocked = build_routes._guard().check(f"preview:{who}", per_hour=PREVIEWS_PER_HOUR, who=who)
    if blocked:
        if blocked[0] == "rate_limited":
            raise ProjectError(429, "preview_limit", f"You have opened {PREVIEWS_PER_HOUR} previews in the last hour.")
        raise ProjectError(429, blocked[0], build_routes._CAP_MESSAGES.get(blocked[0], blocked[1]))
    query = {"run": str(body["run"])} if body.get("run") else None
    answer = await _runner("GET", f"{_base(user)}/{quote(project, safe='')}/files", query)
    if answer.status_code != 200:
        return answer
    listing = json.loads(answer.body)
    earlier = build_routes._RUNS.pop(_PREVIEWS.pop(who, ""), None)
    if earlier is not None:  # one project preview per user, so one user cannot hold every preview slot
        await build_routes._stop_preview(earlier)
    run_id, key = "p" + secrets.token_hex(16)[:31], secrets.token_urlsafe(24)
    holder = build_routes.BuildRun(token="", key=key, settled=True, task=f"preview of project {project}")
    build_routes._RUNS[run_id] = holder
    _PREVIEWS[who] = run_id
    try:
        opened = await build_routes.open_preview(holder, listing, False, accesstoken)
    except HTTPException as exc:
        build_routes._RUNS.pop(run_id, None)
        raise ProjectError(exc.status_code, "preview_failed", str(exc.detail)) from None
    if isinstance(opened, Response):  # busy, or the app did not start
        build_routes._RUNS.pop(run_id, None)
        return opened
    return {"run": run_id, "key": key, "skipped": listing.get("skipped", 0), **opened}


@router.api_route("/{project}/{action}", methods=["GET", "POST", "PUT", "DELETE"])
async def project_action(project: str, action: str, request: Request, user: str = Depends(build_user)) -> Response:
    if action not in ACTIONS:
        raise ProjectError(404, "not_found", "No such route.")
    if action == "check":  # each one starts a container on the sandbox host
        who = _who(user)
        if build_routes._guard().check(f"check:{who}", per_hour=CHECKS_PER_HOUR, who=who):
            raise ProjectError(429, "check_limit", "Python checks are paused for a while; saving still works.")
    if action == "pipeline" and request.method == "POST":
        who = _who(user)
        if build_routes._guard().check(f"pipeline:{who}", per_hour=PIPELINES_PER_HOUR, who=who):
            raise ProjectError(429, "pipeline_limit", f"You have run {PIPELINES_PER_HOUR} pipelines in the last hour.")
    path = f"{_base(user)}/{quote(project, safe='')}/{action}"
    query = dict(request.query_params)
    body = await _body(request) if request.method in ("POST", "PUT") else None
    answer = await _runner(request.method, path, query, body)
    if action in ("zip", "release") and answer.status_code == 200:
        data = json.loads(answer.body)
        name = data.get("name") or f"{project}.zip"
        return Response(base64.b64decode(data["zip_b64"]), media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="{quote(name, safe=".-_")}"'})
    return answer
