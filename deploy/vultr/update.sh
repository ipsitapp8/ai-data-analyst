#!/usr/bin/env bash
# Update Silt on the Vultr server to the latest code of a branch (default: main).
#
#     bash /opt/silt/deploy/vultr/update.sh            # latest main
#     bash /opt/silt/deploy/vultr/update.sh deploy/vultr   # another branch
#
# Run as root on the server. Safe to run again. It does NOT run setup.sh (that would put the Caddyfile back to plain
# HTTP and change file permissions); it only moves the code, installs what the requirements need, rebuilds the sandbox
# image if its Dockerfile changed, restarts the two services and checks that they answer.
set -euo pipefail

BRANCH=${1:-main}
cd /opt/silt

OLD=$(git rev-parse HEAD)
git fetch origin "$BRANCH"
git checkout "$BRANCH"
git merge --ff-only "origin/$BRANCH"
NEW=$(git rev-parse HEAD)
echo "code: ${OLD:0:7} -> ${NEW:0:7} (branch $BRANCH)"

/opt/silt/.venv/bin/python -m pip install -q -r backend/requirements.txt -r frontend/requirements.txt
chmod -R a+rX /opt/silt

if [ "$OLD" != "$NEW" ] && git diff --name-only "$OLD" "$NEW" | grep -q '^backend/app/sandbox/Dockerfile$'; then
  echo "sandbox Dockerfile changed: rebuilding the image"
  SILT_UID=$(id -u silt)
  RUNDIR=/run/user/$SILT_UID
  sudo -u silt -H env XDG_RUNTIME_DIR="$RUNDIR" DOCKER_HOST="unix://$RUNDIR/docker.sock" \
    docker build -q -t ai-data-analyst-sandbox:latest backend/app/sandbox
fi

systemctl restart silt-api silt-ui
for _ in $(seq 1 40); do curl -fsS http://127.0.0.1:8000/api/health >/dev/null 2>&1 && break; sleep 2; done
curl -fsS http://127.0.0.1:8000/api/health | python3 -c '
import json, sys
h = json.load(sys.stdin)
print("database ok:  ", h.get("database_ok"))
print("sandbox ready:", (h.get("sandbox") or {}).get("ready"))'
for _ in $(seq 1 20); do curl -fsS -o /dev/null http://127.0.0.1:8501/ 2>/dev/null && break; sleep 2; done
curl -sS -o /dev/null -w 'web page:      HTTP %{http_code}\n' http://127.0.0.1:8501/ || true
echo "Update finished. Open the site and refresh once (Ctrl+F5)."
