"""The build pass: a Build with Data user, vouched for to Build & run (docs/workspaces-plan.md §1).

The SQL app signs ``{"n": name, "e": expiry}`` with ``BUILD_PASS_SECRET``; cookbook-api checks it.
The ``sqlsession`` cookie keeps its narrow path. No secret set = no passes, made or accepted.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from typing import Optional

PASS_SECONDS = 600


def _secret() -> bytes:
    return os.environ.get("BUILD_PASS_SECRET", "").encode()


def _sign(payload: str, secret: bytes) -> str:
    return hmac.new(secret, b"build-pass:" + payload.encode(), hashlib.sha256).hexdigest()


def make(name: str, now: Optional[float] = None) -> Optional[dict]:
    """A pass for ``name``, or ``None`` when no secret is set."""
    secret = _secret()
    if not secret:
        return None
    expires = int((now or time.time()) + PASS_SECONDS)
    payload = base64.urlsafe_b64encode(json.dumps({"n": name, "e": expires}).encode()).decode()
    return {"pass": f"{payload}.{_sign(payload, secret)}", "user": name, "expires": expires}


def read(token: str, now: Optional[float] = None) -> Optional[str]:
    """The user name a good, unexpired pass names; ``None`` for anything else."""
    secret = _secret()
    payload, _, signature = (token or "").partition(".")
    if not secret or not payload or not hmac.compare_digest(_sign(payload, secret), signature):
        return None
    try:
        data = json.loads(base64.urlsafe_b64decode(payload))
    except ValueError:
        return None
    name = data.get("n") if isinstance(data, dict) else None
    if not isinstance(name, str) or not name or data.get("e", 0) <= (now or time.time()):
        return None
    return name
