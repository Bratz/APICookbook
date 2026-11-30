#!/usr/bin/env bash
# Set up the SQL runner on the sandbox host (docs/edl-sandbox-plan.md, E4, stage A, step 5).
# Idempotent: safe to re-run. Run as root on the host:  sudo REPO_SHA=<commit> bash setup-runner.sh
# (.github/workflows/sql-runner-setup.yml does this over SSH.) The runner's secrets are written
# separately, from the workflow, into /etc/decode-sql/runner.env.
#
# It changes NOTHING of Build & run: not its checkout (/opt/apicookbook), not its service
# (decode-runner), not its firewall unit (decode-firewall), not docker. The SQL runner has its own
# user, checkout, Python environment, runs directory, port, env file and units.
#
# The SQL runner needs no docker and no gVisor: the SQL agent has no shell and no file tool. One
# question is one `decode run` process, which talks only to the model and to the SQL proxy.
set -euo pipefail

MAIN_VM_IP=10.0.0.49          # the SQL app: the runner's only client, and the SQL proxy's host
RUNNER_PORT=7800              # the SQL runner, on this host's private address
RUN_USER=sqlrunner            # a user of its own: not in the docker group, cannot read Build & run's files
HOME_DIR=/var/lib/decode-sql  # its home, its runs and its Python
REPO_URL=https://github.com/Bratz/APICookbook.git
REPO_DIR=/opt/apicookbook-sql
REPO_SHA=${REPO_SHA:?set REPO_SHA to the commit to deploy}
export DEBIAN_FRONTEND=noninteractive

step() { echo; echo "== $*"; }

step "packages: git, curl"
command -v git >/dev/null && command -v curl >/dev/null || { apt-get update -q; apt-get install -yq git curl ca-certificates; }

step "user $RUN_USER"
id "$RUN_USER" >/dev/null 2>&1 || useradd --system --home-dir "$HOME_DIR" --shell /usr/sbin/nologin "$RUN_USER"
install -d -o "$RUN_USER" -g "$RUN_USER" -m 750 "$HOME_DIR" "$HOME_DIR/runs"

step "uv (for every user, in /usr/local/bin)"
command -v /usr/local/bin/uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh

step "code at $REPO_SHA, and its Python env"
if [ ! -d "$REPO_DIR/.git" ]; then git clone -q "$REPO_URL" "$REPO_DIR"; fi
# After the first run the checkout belongs to $RUN_USER, and git refuses to work as root in a
# repository of another user ("dubious ownership"). Name this one directory as safe, for these calls only.
git -c safe.directory="$REPO_DIR" -C "$REPO_DIR" fetch -q origin
git -c safe.directory="$REPO_DIR" -C "$REPO_DIR" reset -q --hard "$REPO_SHA"
chown -R "$RUN_USER:$RUN_USER" "$REPO_DIR"
sudo -u "$RUN_USER" -H bash -c "cd '$REPO_DIR/sql_runtime' && /usr/local/bin/uv sync --frozen --no-dev -q"

step "firewall: the runner answers only the main VM"
cat > /usr/local/sbin/decode-sql-firewall.sh <<EOF
#!/usr/bin/env bash
# One rule, re-applied at boot by decode-sql-firewall.service. It only ADDS an accept for the SQL
# runner's port from the main VM (Oracle's INPUT chain rejects everything else anyway).
set -euo pipefail
iptables -C INPUT -p tcp -s $MAIN_VM_IP --dport $RUNNER_PORT -j ACCEPT 2>/dev/null \\
  || iptables -I INPUT 1 -p tcp -s $MAIN_VM_IP --dport $RUNNER_PORT -j ACCEPT
EOF
chmod 755 /usr/local/sbin/decode-sql-firewall.sh
cat > /etc/systemd/system/decode-sql-firewall.service <<'EOF'
[Unit]
Description=SQL runner firewall rule (APICookbook SQL agent)
After=network-online.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/local/sbin/decode-sql-firewall.sh

[Install]
WantedBy=multi-user.target
EOF

step "runner service"
install -d -m 750 -o root -g "$RUN_USER" /etc/decode-sql
PRIVATE_IP=$(hostname -I | awk '{print $1}')
cat > /etc/systemd/system/decode-sql-runner.service <<EOF
[Unit]
Description=SQL runner (APICookbook SQL agent)
After=network-online.target decode-sql-firewall.service
Wants=decode-sql-firewall.service

[Service]
User=$RUN_USER
EnvironmentFile=/etc/decode-sql/runner.env
WorkingDirectory=$REPO_DIR/sql_runtime
ExecStart=$REPO_DIR/sql_runtime/.venv/bin/python -m decode.runner --host $PRIVATE_IP --port $RUNNER_PORT
Restart=on-failure
RestartSec=5
# /usr, /boot and /etc are read-only for it, and it sees no home directory of another user.
NoNewPrivileges=true
ProtectSystem=full
ProtectHome=true
PrivateTmp=true

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable decode-sql-firewall.service decode-sql-runner.service
systemctl restart decode-sql-firewall.service
if [ -f /etc/decode-sql/runner.env ]; then systemctl restart decode-sql-runner.service; fi
echo "setup done (SQL runner on $PRIVATE_IP:$RUNNER_PORT)"
