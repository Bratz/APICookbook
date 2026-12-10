"""Starts the server: serves the Angular page and the API."""
import json
import logging
import os
import secrets
import time
from datetime import datetime, timezone

from flask import Flask, g, jsonify, request

from api.ladder import bp as ladder_bp

log = logging.getLogger("ladder")
if not log.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(h)
    log.setLevel(logging.INFO)


def create_app():
    app = Flask(__name__, static_folder="web/dist/angular/browser", static_url_path="")
    app.register_blueprint(ladder_bp)

    @app.get("/healthz")
    def healthz():
        return jsonify({"status": "ok"})

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.before_request
    def start():
        g.t0 = time.perf_counter()

    @app.after_request
    def access_log(resp):
        parts = request.headers.get("traceparent", "").split("-")
        trace = parts[1] if len(parts) == 4 else secrets.token_hex(16)
        log.info(json.dumps({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "severity_text": "INFO",
            "trace_id": trace,
            "span_id": secrets.token_hex(8),
            "http.request.method": request.method,
            "http.route": request.url_rule.rule if request.url_rule else request.path,
            "http.response.status_code": resp.status_code,
            "duration_ms": round((time.perf_counter() - g.t0) * 1000, 2),
        }))
        return resp

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")))
