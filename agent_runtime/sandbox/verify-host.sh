#!/usr/bin/env bash
# Prove the sandbox host's isolation from INSIDE a real worker (decode fork F1). Read-only.
# Run as root on the host:  sudo bash verify-host.sh      Exit 0 only if every check passes.
set -uo pipefail

MAIN_VM_IP=10.0.0.49
PROXY_PORT=7601
HOST_IP=$(hostname -I | awk '{print $1}')
RUN_UID="$(id -u ubuntu):$(id -g ubuntu)"   # the runner's user: decode runs workers as it
failures=0

check() {  # check <expect: open|blocked> <label> <host> <port>
  local expect=$1 label=$2 host=$3 port=$4 code result
  # Inside a hardened gVisor worker on the locked network, exactly as decode starts one.
  docker run --rm --runtime runsc --network bancs-only --cap-drop ALL --read-only --user "$RUN_UID" \
    decode-session:latest timeout 5 bash -c "</dev/tcp/$host/$port" 2>/dev/null
  code=$?
  # 0 = connected; 124 = timed out (a DROP); anything else = refused or rejected, which still proves
  # the PATH is open (nothing listens on the proxy port until F2).
  case $code in 0) result=open ;; 124) result=blocked ;; *) result="open (refused)" ;; esac
  [ "$result" = "open (refused)" ] && [ "$expect" = open ] && result=open
  if [ "$result" = "$expect" ]; then echo "PASS  $label: $result"; else echo "FAIL  $label: $result (expected $expect)"; failures=$((failures + 1)); fi
}

echo "== runtimes: $(docker info --format '{{range $k,$v := .Runtimes}}{{$k}} {{end}}')"
echo "== gVisor in the worker: $(docker run --rm --runtime runsc decode-session:latest dmesg 2>/dev/null | head -1 || echo '?')"
# The proxy path also crosses OCI's subnet security list, which this host does not control. If the
# HOST itself times out on the port, the drop is OCI's: warn instead of failing, and name the rule.
timeout 5 bash -c "</dev/tcp/$MAIN_VM_IP/$PROXY_PORT" 2>/dev/null
if [ $? -eq 124 ]; then
  echo "WARN  BaNCS proxy ($MAIN_VM_IP:$PROXY_PORT): dropped before the main VM, from this host too."
  echo "      Add an OCI security-list ingress rule: source 10.0.0.223/32 -> TCP $PROXY_PORT (needed by F2)."
else
  check open "BaNCS proxy ($MAIN_VM_IP:$PROXY_PORT)" "$MAIN_VM_IP" "$PROXY_PORT"
fi
check blocked "main VM SSH ($MAIN_VM_IP:22)"            "$MAIN_VM_IP" 22
check blocked "main VM HTTPS ($MAIN_VM_IP:443)"         "$MAIN_VM_IP" 443
check blocked "this host's SSH ($HOST_IP:22)"           "$HOST_IP" 22
check blocked "this host's runner ($HOST_IP:7700)"      "$HOST_IP" 7700
check blocked "the internet (1.1.1.1:443)"              1.1.1.1 443
check blocked "the BaNCS demo host directly (:443)"     "$(getent hosts demoapps.tcsbancs.com | awk '{print $1}')" 443
# The Workspace a worker writes in is a host directory the runner's user owns, bind-mounted.
ws=$(sudo -u ubuntu mktemp -d)
if docker run --rm --runtime runsc --cap-drop ALL --read-only --user "$RUN_UID" -v "$ws:/workspace" -w /workspace      decode-session:latest bash -c 'echo ok > probe.txt && cat probe.txt' >/dev/null 2>&1; then
  echo "PASS  worker can write its Workspace (uid $RUN_UID)"
else
  echo "FAIL  worker cannot write its Workspace (uid $RUN_UID)"; failures=$((failures + 1))
fi
# The packages the agent's prompt promises import in a hardened worker (read-only root, no network).
if docker run --rm --runtime runsc --cap-drop ALL --read-only --user "$RUN_UID" -v "$ws:/workspace" -w /workspace \
     decode-session:latest python -c 'import requests, httpx, flask, fastapi, uvicorn, pytest, pandas' >/dev/null 2>&1; then
  echo "PASS  worker has the baked-in Python packages"
else
  echo "FAIL  a baked-in Python package does not import"; failures=$((failures + 1))
fi
# The agent's Language Server runs in the worker: it must find a type error and resolve a baked-in package
# under the hardened flags (read-only root, HOME on the small /tmp).
if docker run --rm --runtime runsc --cap-drop ALL --read-only --tmpfs /tmp:rw,nosuid,size=256m -e HOME=/tmp \
     --user "$RUN_UID" -v "$ws:/workspace" -w /workspace decode-session:latest bash -c '
       printf "import requests\nx: int = \"a\"\n" > lsp_probe.py
       out=$(ty check lsp_probe.py 2>&1); rc=$?
       rm -f lsp_probe.py
       [ "$rc" -ne 0 ] && ! grep -q "unresolved-import" <<<"$out"
     ' >/dev/null 2>&1; then
  echo "PASS  worker's language server (ty) finds a type error and resolves the baked-in packages"
else
  echo "FAIL  worker's language server (ty) does not work in a hardened worker"; failures=$((failures + 1))
fi
# An Angular page builds in a worker with a run's limits (1 CPU, 1.5 GB), the way a run would do it: the
# baked-in workspace copied without node_modules, which is linked. Prints the build's seconds: a run has 900.
if ng=$(docker run --rm --runtime runsc --cap-drop ALL --read-only --tmpfs /tmp:rw,nosuid,size=256m -e HOME=/tmp \
     --memory 1536m --memory-swap 1536m --cpus 1 --pids-limit 256 \
     --user "$RUN_UID" -v "$ws:/workspace" -w /workspace decode-session:latest bash -c '
       node --version | grep -q "^v26\." || { echo "node is $(node --version)"; exit 1; }
       mkdir web && tar -C /opt/angular --exclude=./node_modules -cf - . | tar -C web -xf - \
         && ln -s /opt/angular/node_modules web/node_modules || exit 1
       cd web && start=$(date +%s)
       ./node_modules/.bin/ng build > /tmp/ng.log 2>&1 && ls dist/*/browser/index.html > /dev/null \
         || { tail -20 /tmp/ng.log; exit 1; }
       echo $(( $(date +%s) - start ))
       cd .. && rm -rf web
     ' 2>&1); then
  echo "PASS  worker builds an Angular page in ${ng}s (Node $(docker run --rm decode-session:latest node --version))"
  [ "$ng" -gt 60 ] 2>/dev/null && echo "NOTE  the Angular build took over 60 s: decide before phase 2 (docs/angular-in-sandbox-plan.md)"
else
  echo "FAIL  worker cannot build an Angular page: $ng"; failures=$((failures + 1))
fi
# The independent checks' headless browser (bankcheck.open_page) starts in a worker with a run's limits on the
# locked network and reads a page a script draws. Prints the seconds it took.
if pw=$(docker run --rm --runtime runsc --cap-drop ALL --read-only --tmpfs /tmp:rw,nosuid,size=256m -e HOME=/tmp \
     --memory 1536m --memory-swap 1536m --cpus 1 --pids-limit 256 --network bancs-only \
     --user "$RUN_UID" decode-session:latest python -c '
import http.server, threading, time
from playwright.sync_api import sync_playwright
PAGE = b"<p id=x>static</p><script>document.getElementById(\"x\").textContent = \"drawn \" + 6 * 7</script>"
class Page(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers(); self.wfile.write(PAGE)
    def log_message(self, *args): pass
server = http.server.HTTPServer(("127.0.0.1", 8765), Page)
threading.Thread(target=server.serve_forever, daemon=True).start()
start = time.time()
with sync_playwright() as p:
    browser = p.chromium.launch(args=["--disable-gpu", "--disable-dev-shm-usage"])
    page = browser.new_page()
    page.goto("http://127.0.0.1:8765/")
    text = page.inner_text("body").strip()
    browser.close()
assert text == "drawn 42", text
print(round(time.time() - start))
' 2>&1); then
  echo "PASS  worker's headless browser reads a page a script draws, in ${pw}s"
else
  echo "FAIL  worker's headless browser: $(tail -c 600 <<<"$pw")"; failures=$((failures + 1))
fi
# A run that starts a server must be able to stop it: by its saved PID (what the prompt teaches), and
# procps is there for ps and pkill. Not `pkill -f <text>`: that also matches the shell running the command.
if docker run --rm --runtime runsc --cap-drop ALL --read-only --user "$RUN_UID" -v "$ws:/workspace" -w /workspace \
     decode-session:latest bash -c '
       sleep 30 & echo $! > s.pid
       kill "$(cat s.pid)" || exit 1
       sleep 1
       if kill -0 "$(cat s.pid)" 2>/dev/null; then exit 1; fi
       sleep 31 &
       sleep 1
       pkill -x sleep || exit 1
       sleep 1
       if pgrep -x sleep >/dev/null; then exit 1; fi
       ps >/dev/null' >/dev/null 2>&1; then
  echo "PASS  worker can stop a process it started (kill by PID, pkill, ps)"
else
  echo "FAIL  worker cannot stop a process it started"; failures=$((failures + 1))
fi
rm -rf "$ws"

# A project pipeline (docs/ci-pipeline-plan.md): act with the runner's own arguments; the job must be in
# gVisor, with no capabilities, no network and no Docker socket. Only the two settings act needs are read.
pipe=$(sudo -u ubuntu mktemp -d /var/lib/decode/runs/verify-pipeline-XXXX)
sudo -u ubuntu bash -c "cd '$pipe' && git init -q && mkdir .ci && cat > .ci/pipeline.yml" <<'YML'
on: push
jobs:
  isolation:
    runs-on: ubuntu-latest
    steps:
      - run: |
          dmesg 2>/dev/null | grep -qi gvisor
          grep -q '^CapEff:\s*0*$' /proc/self/status
          test ! -e /var/run/docker.sock
          ! timeout 3 bash -c '</dev/tcp/10.0.0.49/7601'
YML
sudo -u ubuntu git -C "$pipe" add -A && sudo -u ubuntu git -C "$pipe" -c user.name=verify -c user.email=v@local commit -qm verify
if sudo -u ubuntu env $(grep -E '^SANDBOX_(DOCKER_RUNTIME|IMAGE)=' /etc/decode/runner.env | xargs) \
     bash -c "cd '$pipe' && /opt/apicookbook/agent_runtime/.venv/bin/python -c 'import subprocess, sys
from decode.runner import _act_args
sys.exit(subprocess.run(_act_args(\"decode-pipeline=verify\"), stdin=subprocess.DEVNULL, timeout=240).returncode)'" >/tmp/verify-pipeline.log 2>&1; then
  echo "PASS  a pipeline job runs in gVisor with no capabilities, network or Docker socket"
else
  echo "FAIL  pipeline isolation (last lines below)"; tail -n 15 /tmp/verify-pipeline.log; failures=$((failures + 1))
fi
docker rm -f $(docker ps -aq --filter label=decode-pipeline=verify) >/dev/null 2>&1
rm -rf "$pipe"

# The project steps really run as the job's user: compileall compiles (and fails on a broken file), pytest
# collects and passes a test. Before 2026-12-09 act's chown failed with no capabilities and pytest saw nothing.
pipe=$(sudo -u ubuntu mktemp -d /var/lib/decode/runs/verify-pytest-XXXX)
sudo -u ubuntu bash -c "cd '$pipe' && git init -q && mkdir .ci tests broken && echo 'X = 1' > app.py \
  && printf 'from app import X\n\n\ndef test_x():\n    assert X == 1\n' > tests/test_app.py \
  && echo 'def (' > broken/bad.py && cat > .ci/pipeline.yml" <<'YML'
on: push
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - run: python -m compileall -q -x broken .
      - run: find /tmp/pycache -name 'app.*.pyc' | grep . || { id; env | grep -E 'PYTHON|PYTEST'; ls -laR; exit 1; }
      - run: "! python -m compileall -q broken"
      - run: PYTHONPATH=. python -m pytest -q | tee /tmp/pytest.out; grep -q '1 passed' /tmp/pytest.out
YML
sudo -u ubuntu git -C "$pipe" add -A && sudo -u ubuntu git -C "$pipe" -c user.name=verify -c user.email=v@local commit -qm verify
if sudo -u ubuntu env $(grep -E '^SANDBOX_(DOCKER_RUNTIME|IMAGE)=' /etc/decode/runner.env | xargs) \
     bash -c "cd '$pipe' && /opt/apicookbook/agent_runtime/.venv/bin/python -c 'import pathlib, subprocess, sys
from decode.runner import _act_args, _open_to_the_job
_open_to_the_job(pathlib.Path(\".\"))
sys.exit(subprocess.run(_act_args(\"decode-pipeline=verify\"), stdin=subprocess.DEVNULL, timeout=240).returncode)'" >/tmp/verify-pytest.log 2>&1; then
  echo "PASS  a pipeline compiles the project and pytest runs its tests as the job's user"
else
  echo "FAIL  pipeline compileall/pytest (last lines below)"; tail -n 25 /tmp/verify-pytest.log; failures=$((failures + 1))
fi
docker rm -f $(docker ps -aq --filter label=decode-pipeline=verify) >/dev/null 2>&1
rm -rf "$pipe"

# A preview's terminal takes the visitor's window size: the runner's shell wrapper, in a gVisor worker as
# the runner's user, sets the size a resize asks for (and does not type the request into the shell).
if /opt/apicookbook/agent_runtime/.venv/bin/python -c 'import subprocess, sys
from decode.runner import _TERM_RESIZE, _TERM_SHELL
shell = subprocess.run(["docker", "run", "-i", "--rm", "--runtime", "runsc", "--cap-drop", "ALL", "--read-only",
    "--user", sys.argv[1], "-e", "TERM_PS1=$ ", "decode-session:latest", "python3", "-c", _TERM_SHELL],
    input=_TERM_RESIZE % (100, 30) + b"stty size\nexit\n", capture_output=True, timeout=60)
sys.stdout.buffer.write(shell.stdout + shell.stderr)
sys.exit(0 if b"30 100" in shell.stdout and b"resize" not in shell.stdout else 1)' "$RUN_UID" >/tmp/verify-term.log 2>&1; then
  echo "PASS  a preview terminal is resized to the visitor's window"
else
  echo "FAIL  preview terminal resize"; tail -n 15 /tmp/verify-term.log; failures=$((failures + 1))
fi
echo "== runner health: $(curl -s --max-time 5 "http://$HOST_IP:7700/health" || echo unreachable)"

[ "$failures" -eq 0 ] && echo "ALL CHECKS PASSED" || { echo "$failures CHECK(S) FAILED"; exit 1; }
