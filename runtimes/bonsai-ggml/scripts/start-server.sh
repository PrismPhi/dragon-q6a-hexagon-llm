#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SELF_PATH="$(readlink -f -- "${BASH_SOURCE[0]}")"
BON_ROOT="${BONSAI_ROOT:-$(cd "$(dirname -- "$SELF_PATH")/.." && pwd)}"
REPO_ROOT="$(cd "$BON_ROOT/../.." && pwd)"
cd "$BON_ROOT"
mkdir -p logs
exec 9>"logs/npu-server.lock"
flock -w 90 9 || { echo "Another Bonsai server start/stop operation is in progress." >&2; exit 1; }

Q6_LOCK="${Q6_SESSION_LOCK:-$REPO_ROOT/models/.q6-native-session.lock}"
if [[ -f "$Q6_LOCK" ]] && ! flock -n "$Q6_LOCK" true 2>/dev/null; then
    echo "Error: An active LFM3 session currently owns Hexagon cDSP VTCM. Exit './lfm3' before starting Bonsai." >&2
    exit 1
fi

source "$BON_ROOT/scripts/server-lifecycle.sh"

MODEL_NAME="${BONSAI_MODEL:-2B}"
MODEL_NAME="${MODEL_NAME^^}"
PORT="${BONSAI_PORT:-8093}"

mapfile -t MODEL_SETTINGS < <(python3 "$BON_ROOT/tools/model-config.py" --model "$MODEL_NAME" --lines)
MODEL_FILE="${MODEL_SETTINGS[0]}"
DEFAULT_VMEM="${MODEL_SETTINGS[1]}"
STARTUP_TIMEOUT="${BONSAI_STARTUP_TIMEOUT:-${MODEL_SETTINGS[2]}}"
DEFAULT_BATCH="${MODEL_SETTINGS[3]}"
DEFAULT_TUNING_FLAGS="${MODEL_SETTINGS[4]}"
CONTEXT="$(python3 "$BON_ROOT/tools/model-config.py" --context "${BONSAI_CONTEXT:-2048}" --normalize-context)"

if ! [[ "$STARTUP_TIMEOUT" =~ ^[0-9]+$ ]] || (( STARTUP_TIMEOUT < 5 || STARTUP_TIMEOUT > 300 )); then
    echo "BONSAI_STARTUP_TIMEOUT must be 5..300 seconds." >&2
    exit 2
fi

wait_ready() {
    local server_pid=$1
    local quiet_fail=${2:-0}
    for ((attempt = 0; attempt < STARTUP_TIMEOUT; ++attempt)); do
        local state
        state=$(ps -o stat= -p "$server_pid" 2>/dev/null || true)
        if [[ -z "$state" || "$state" == Z* ]]; then
            if [[ "$quiet_fail" != "1" ]]; then
                tail -30 logs/native-server.log >&2 || true
            fi
            return 1
        fi
        if curl --connect-timeout 1 --max-time 2 -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
            echo "Bonsai HTP0 server ready: http://127.0.0.1:${PORT} (PID $server_pid)"
            return 0
        fi
        sleep 1
    done
    echo "Bonsai server (PID $server_pid) not healthy after ${STARTUP_TIMEOUT}s; inspect $BON_ROOT/logs/native-server.log." >&2
    tail -30 logs/native-server.log >&2 || true
    return 1
}

if [[ -f logs/npu-server.pid ]]; then
    old_pid=$(cat logs/npu-server.pid)
    if project_server_live "$old_pid"; then
        match_args=(--model "$MODEL_NAME" --matches-pid "$old_pid")
        if [[ -n "${BONSAI_CONTEXT:-}" ]]; then
            match_args+=(--context "$CONTEXT")
        fi
        if python3 "$BON_ROOT/tools/model-config.py" "${match_args[@]}"; then
            wait_ready "$old_pid"
            exit $?
        fi
        echo "Reconfiguring Bonsai server: model=$MODEL_NAME, context=$CONTEXT..."
        stop_project_server "$old_pid"
        sleep 0.3
    fi
fi

if [[ -x "$BON_ROOT/build/bin/llama-server" && -f "$BON_ROOT/build/libggml-htp-v68.so" ]]; then
    BIN_DIR="$BON_ROOT/build"
    SERVER_BIN="$BON_ROOT/build/bin/llama-server"
    LIB_DIRS="$BON_ROOT/build:$BON_ROOT/build/bin:$REPO_ROOT/prebuilt/linux-aarch64/common"
else
    BIN_DIR="$REPO_ROOT/prebuilt/linux-aarch64/bonsai-ggml"
    SERVER_BIN="$BIN_DIR/llama-server"
    LIB_DIRS="$BIN_DIR:$REPO_ROOT/prebuilt/linux-aarch64/common"
fi

chmod +x "$SERVER_BIN" 2>/dev/null || true
COMMON_DIR="$REPO_ROOT/prebuilt/linux-aarch64/common"
if [[ -f "$COMMON_DIR/libcdsprpc.so" && ! -e "$COMMON_DIR/libcdsprpc.so.1" ]]; then
    ln -sf libcdsprpc.so "$COMMON_DIR/libcdsprpc.so.1" 2>/dev/null || true
fi
for base_so in libggml-base.so libggml.so libllama.so libllama-common.so libmtmd.so; do
    if [[ -f "$BIN_DIR/${base_so}.0" && ! -e "$BIN_DIR/${base_so}" ]]; then
        ln -sf "${base_so}.0" "$BIN_DIR/${base_so}" 2>/dev/null || true
    fi
done

export LC_ALL=C
export ADSP_LIBRARY_PATH="$BIN_DIR;/usr/lib/dsp/cdsp"
export LD_LIBRARY_PATH="$LIB_DIRS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GGML_BACKEND_PATH="$BIN_DIR/libggml-hexagon-v68.so"
export GGML_HEXAGON_ARCH=68
export GGML_HEXAGON_NHVX=2
export GGML_HEXAGON_NHMX=0
export GGML_HEXAGON_NDEV=1
export GGML_HEXAGON_VMEM="${BONSAI_VMEM:-$DEFAULT_VMEM}"
export GGML_HEXAGON_OPFUSION="${BONSAI_FUSION:-2}"
export GGML_HEXAGON_OPPOLL=1
export GGML_HEXAGON_HOSTBUF=0
export BONSAI_DDR_MODE=auto
export BONSAI_RPC_QOS="${BONSAI_RPC_QOS:-2}"
export BONSAI_B5_PREFILL_PAIR="${BONSAI_B5_PREFILL_PAIR:-1}"
export BONSAI_B5_NONTEMPORAL="${BONSAI_B5_NONTEMPORAL:-3}"
export BONSAI_TUNING_FLAGS="${BONSAI_TUNING_FLAGS:-$DEFAULT_TUNING_FLAGS}"
export GGML_HEXAGON_PROFILE="${BONSAI_PROFILE:-0}"
export GGML_HEXAGON_VERBOSE="${BONSAI_VERBOSE:-0}"

EXTRA_ARGS=()
if [[ "${BONSAI_BACKEND_SAMPLING:-1}" == "1" ]]; then
    EXTRA_ARGS+=(--backend-sampling)
fi

TARGET_CPUS="${BONSAI_CPUS:-7}"
TASKSET_CMD=()
if command -v taskset >/dev/null 2>&1 && taskset -c "$TARGET_CPUS" true >/dev/null 2>&1; then
    TASKSET_CMD=(taskset -c "$TARGET_CPUS")
fi

launch_once() {
    rm -f logs/npu-server.pid
    nohup "${TASKSET_CMD[@]}" "$SERVER_BIN" \
        -m "$MODEL_FILE" \
        --alias "Bonsai-2-$MODEL_NAME" \
        --device HTP0 -ngl 99 \
        --override-tensor '^token_embd\.weight$=HTP0' \
        --samplers "${BONSAI_SAMPLERS:-temperature}" \
        --ctx-size "$CONTEXT" \
        --batch-size "${BONSAI_BATCH:-$DEFAULT_BATCH}" \
        --ubatch-size "${BONSAI_BATCH:-$DEFAULT_BATCH}" \
        --threads "${BONSAI_THREADS:-1}" \
        --threads-batch "${BONSAI_THREADS:-1}" \
        --poll 0 --poll-batch 0 --fit off --parallel 1 \
        --host 127.0.0.1 --port "$PORT" \
        -lv "${BONSAI_LOG_LEVEL:-3}" \
        --no-warmup --no-mmap "${EXTRA_ARGS[@]}" --flash-attn on \
        > logs/native-server.log 2>&1 < /dev/null 9>&- &
    LAUNCHER_PID=$!
    echo "$LAUNCHER_PID" > logs/npu-server.pid
}

for start_try in 1 2; do
    launch_once
    quiet=$(( start_try == 1 ? 1 : 0 ))
    if wait_ready "$LAUNCHER_PID" "$quiet"; then
        exit 0
    fi
    if [[ "$start_try" == "1" ]] && grep -q "failed to open session" logs/native-server.log 2>/dev/null; then
        echo "cDSP session busy or tearing down; retrying server launch after 1.5s..." >&2
        sleep 1.5
        continue
    fi
    tail -30 logs/native-server.log >&2 || true
    break
done

if grep -q "0xffffffff" logs/native-server.log 2>/dev/null; then
    echo "Hint: FastRPC cDSP session open returned 0xffffffff (GLINK channel timeout or busy PD). Run './bonsai --reset-cdsp' to hot-restart the cDSP without rebooting." >&2
fi
exit 1
