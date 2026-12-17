#!/usr/bin/env bash
set -euo pipefail

SELF_PATH="$(readlink -f -- "${BASH_SOURCE[0]}")"
BON_ROOT="${BONSAI_ROOT:-$(cd "$(dirname -- "$SELF_PATH")/.." && pwd)}"
cd "$BON_ROOT"
mkdir -p logs
exec 9>"logs/npu-server.lock"
flock -w 90 9 || { echo "Another Bonsai server start/stop operation is in progress." >&2; exit 1; }
source "$BON_ROOT/scripts/server-lifecycle.sh"
if [[ -f "logs/npu-server.pid" ]]; then
    pid=$(cat "logs/npu-server.pid")
    stop_project_server "$pid"
    rm -f "logs/npu-server.pid"
fi
