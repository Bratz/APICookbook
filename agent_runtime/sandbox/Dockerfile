# The Build & run session image: what a visitor's code runs in (decode fork F1).
# Built on the sandbox host (aarch64) by .github/workflows/sandbox-host-setup.yml as decode-session:latest.
#
# The worker runs hardened (SANDBOX_DOCKER_HARDENED): as the Workspace owner's uid, read-only root, no capabilities and
# no network except the BaNCS proxy. So everything a generated client needs is baked in here: the
# container cannot apt-get or pip install at run time. The Python packages below are named in the agent's
# prompt (decode/tools/bancs.py) and imported by verify-host.sh: change all three together.
# ty is the agent's Language Server (the lsp tool): it runs here, next to those packages, started by
# `docker exec -i`. Keep its version equal to the one in agent_runtime/uv.lock.
FROM python:3.12-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      bash curl ca-certificates git jq libatomic1 openjdk-17-jdk-headless procps xz-utils \
 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir requests==2.32.3 httpx==0.28.1 \
      flask==3.1.0 fastapi==0.135.1 uvicorn==0.42.0 pytest==9.0.2 pandas==2.2.3 \
      ty==0.0.99 \
 && useradd --uid 1000 --create-home --shell /bin/bash sandbox \
 && git config --system user.name "decode" \
 && git config --system user.email "decode@localhost" \
 && git config --system --add safe.directory /workspace

# Node.js from nodejs.org (Debian's is 18, too old for Angular), checked against its published SHA-256.
# ponytail: arm64 only, because the sandbox host is aarch64; take the arch from `dpkg --print-architecture` if that changes.
ARG NODE_VERSION=26.15.0
ARG NODE_SHA256=9e5b85bcf94d014fa1790a3215f9d72974ad5832fa9f9b9459fa01d415fd30af
RUN curl -fsSL -o /tmp/node.tar.xz "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-arm64.tar.xz" \
 && echo "${NODE_SHA256}  /tmp/node.tar.xz" | sha256sum -c - \
 && tar -xJf /tmp/node.tar.xz -C /usr/local --strip-components=1 --exclude='*/include' --exclude='*/share' \
 && rm /tmp/node.tar.xz

# A ready Angular workspace, installed now because a worker has no network (docs/angular-in-sandbox-plan.md).
# A run copies everything but node_modules into web/ and links node_modules here. The test build proves it
# compiles, then its output is removed.
ARG ANGULAR_VERSION=22.3.1
ENV NG_CLI_ANALYTICS=false
RUN cd /opt \
 && npx -y "@angular/cli@${ANGULAR_VERSION}" new angular --defaults --interactive=false --skip-git \
      --minimal --style=css --ssr=false </dev/null \
 && cd angular && ./node_modules/.bin/ng build \
 && rm -rf dist .angular \
 && npm cache clean --force

# A headless browser for the independent checks (docs/build-acceptance-tests-plan.md): bankcheck.open_page opens
# the app's page as the officer does. Chromium's headless shell only, baked in because a worker has no network;
# verify-host.sh proves it starts under gVisor with a run's limits.
ENV PLAYWRIGHT_BROWSERS_PATH=/opt/pw-browsers
RUN pip install --no-cache-dir playwright==1.66.1 \
 && playwright install --with-deps --only-shell chromium \
 && rm -rf /var/lib/apt/lists/* \
 && chmod -R a+rX /opt/pw-browsers

USER 1000:1000
WORKDIR /workspace
