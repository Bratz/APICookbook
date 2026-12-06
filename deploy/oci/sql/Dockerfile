# The SQL agent's app and its proxy, for the OCI VM (deploy/oci/sql/docker-compose.yml).
# Build from the repo root:  docker build -f deploy/oci/sql/Dockerfile -t cookbook-sql-app .
# It is a small image: no torch and no model library. The model is called only by the SQL runner
# on the sandbox host, never from here.
FROM python:3.12.15-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/sql_runtime/src:/app/sql_runtime:/app
WORKDIR /app

COPY deploy/oci/sql/requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Only the SQL files of backend/: the cookbook's API is another image.
COPY backend/__init__.py backend/sql_routes.py backend/sql_proxy.py backend/build_pass.py backend/
COPY backend/sql_static/ backend/sql_static/
COPY sql_runtime/src/ sql_runtime/src/
# The made-up sample schema (stage A of docs/edl-sandbox-plan.md, E4). No real name is in it.
COPY sql_runtime/fixtures/ sql_runtime/fixtures/
COPY deploy/oci/sql/init_sample.py deploy/oci/sql/init_sample.py

# /data is a volume in compose: the semantic store, the users file, the logs and the job results.
RUN useradd --create-home --uid 10002 app && mkdir -p /data && chown app /data
USER app
EXPOSE 7810 7801
CMD ["python", "-m", "backend.sql_routes", "serve"]
