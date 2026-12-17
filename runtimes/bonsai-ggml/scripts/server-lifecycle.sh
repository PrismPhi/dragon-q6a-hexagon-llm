# SPDX-License-Identifier: Apache-2.0
# Shared server lifecycle helpers; caller holds logs/npu-server.lock.
project_server_live() {
    local pid=$1
    [[ -r "/proc/$pid/cmdline" ]] && grep -aq 'llama-server' "/proc/$pid/cmdline"
}

stop_project_server() {
    local pid=$1 state
    if ! project_server_live "$pid"; then
        return 0
    fi
    kill "$pid" 2>/dev/null || true
    for ((attempt = 0; attempt < 150; ++attempt)); do
        state=$(ps -o stat= -p "$pid" 2>/dev/null || true)
        if [[ -z "$state" || "$state" == Z* ]]; then
            return 0
        fi
        sleep 0.2
    done
    echo "Bonsai NPU server (PID $pid) is still shutting down after 30 seconds." >&2
    return 1
}
