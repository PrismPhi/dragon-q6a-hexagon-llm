#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SELF_PATH="$(readlink -f -- "${BASH_SOURCE[0]}")"
Q6_ROOT="$(cd "$(dirname -- "$SELF_PATH")/.." && pwd)"
REPO_ROOT="$(cd "$Q6_ROOT/../.." && pwd)"

if [[ -x "$Q6_ROOT/build/lfm-run" && -f "$Q6_ROOT/build/liblfm_htp_skel.so" ]]; then
    BIN_DIR="$Q6_ROOT/build"
else
    BIN_DIR="$REPO_ROOT/prebuilt/linux-aarch64/q6-native"
fi
COMMON_DIR="$REPO_ROOT/prebuilt/linux-aarch64/common"

if [[ -f "$COMMON_DIR/libcdsprpc.so" && ! -e "$COMMON_DIR/libcdsprpc.so.1" ]]; then
    ln -sf libcdsprpc.so "$COMMON_DIR/libcdsprpc.so.1" 2>/dev/null || true
fi

BONSAI_STOP="$REPO_ROOT/runtimes/bonsai-ggml/scripts/stop-server.sh"
BONSAI_PID_FILE="$REPO_ROOT/runtimes/bonsai-ggml/logs/npu-server.pid"
if [[ -f "$BONSAI_PID_FILE" && -f "$BONSAI_STOP" ]]; then
    bon_pid="$(cat "$BONSAI_PID_FILE" 2>/dev/null || true)"
    if [[ -n "$bon_pid" ]] && kill -0 "$bon_pid" 2>/dev/null; then
        echo "Releasing Hexagon cDSP VTCM held by background Bonsai server (PID $bon_pid)..." >&2
        bash "$BONSAI_STOP"
        sleep 0.3
    fi
fi

chmod +x "$BIN_DIR/lfm-run" 2>/dev/null || true
export LD_LIBRARY_PATH="$BIN_DIR:$COMMON_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ADSP_LIBRARY_PATH="$BIN_DIR;/usr/lib/dsp/cdsp"
LOCK_FILE="${Q6_SESSION_LOCK:-$REPO_ROOT/models/.q6-native-session.lock}"
mkdir -p "$(dirname "$LOCK_FILE")"

TARGET_CPUS="${LFM_CPUS:-7}"
if command -v taskset >/dev/null 2>&1 && taskset -c "$TARGET_CPUS" true >/dev/null 2>&1; then
    exec flock -n "$LOCK_FILE" taskset -c "$TARGET_CPUS" "$BIN_DIR/lfm-run" "$@"
else
    exec flock -n "$LOCK_FILE" "$BIN_DIR/lfm-run" "$@"
fi
