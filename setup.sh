#!/usr/bin/env bash
set -euo pipefail

SELF_PATH="$(readlink -f -- "${BASH_SOURCE[0]}")"
REPO_ROOT="$(cd "$(dirname -- "$SELF_PATH")" && pwd)"
FETCH_TARGET=""
SKIP_VENV=0

usage() {
    cat <<'EOF'
Usage: ./setup.sh [OPTIONS]

Prepare Radxa Dragon Q6A (Ubuntu 24.04 ARM64) for Hexagon v68 LLM inference.

Options:
  --fetch <lfm3|bonsai|all>   Download and SHA-256 verify official GGUF model checkpoint(s)
  --skip-venv                 Skip creating .venv for LFM3 tokenizer/chat-template dependencies
  -h, --help                  Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --fetch)
            FETCH_TARGET="${2:-}"
            shift 2
            ;;
        --skip-venv)
            SKIP_VENV=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

chmod +x "$REPO_ROOT/lfm3" "$REPO_ROOT/bonsai" \
    "$REPO_ROOT/runtimes/q6-native/scripts/"*.sh \
    "$REPO_ROOT/runtimes/bonsai-ggml/scripts/"*.sh \
    "$REPO_ROOT/prebuilt/linux-aarch64/q6-native/lfm-run" \
    "$REPO_ROOT/prebuilt/linux-aarch64/bonsai-ggml/llama-server" 2>/dev/null || true

# 1. Check FastRPC cDSP driver presence when running on the board
if [[ "$(uname -m)" == "aarch64" ]]; then
    if [[ ! -e /dev/fastrpc-cdsp && ! -e /dev/fastrpc-cdsp-secure ]]; then
        echo "Warning: /dev/fastrpc-cdsp* not found. Ensure the Qualcomm cDSP FastRPC kernel driver is loaded." >&2
    fi
fi

# 2. Ensure SONAME symlinks exist for prebuilt shared libraries
COMMON_PRE="$REPO_ROOT/prebuilt/linux-aarch64/common"
BON_PRE="$REPO_ROOT/prebuilt/linux-aarch64/bonsai-ggml"
if [[ -f "$COMMON_PRE/libcdsprpc.so" ]]; then
    ln -sf libcdsprpc.so "$COMMON_PRE/libcdsprpc.so.1"
fi
for base_so in libggml-base.so libggml.so libllama.so libllama-common.so libmtmd.so; do
    if [[ -f "$BON_PRE/${base_so}.0" ]]; then
        ln -sf "${base_so}.0" "$BON_PRE/${base_so}"
    fi
done

# 3. Verify prebuilt binary checksums against manifest.json if present
if [[ -f "$REPO_ROOT/prebuilt/linux-aarch64/manifest.json" ]]; then
    python3 - "$REPO_ROOT/prebuilt/linux-aarch64" <<'PY'
import hashlib, json, pathlib, sys
base = pathlib.Path(sys.argv[1])
manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
for rel, info in manifest.get("binaries", {}).items():
    p = base / rel
    if not p.is_file():
        raise SystemExit(f"Missing prebuilt binary: {p}")
    actual = hashlib.sha256(p.read_bytes()).hexdigest()
    if actual != info["sha256"]:
        raise SystemExit(f"SHA-256 mismatch for {rel}: {actual} != {info['sha256']}")
print(f"Verified {len(manifest.get('binaries', {}))} prebuilt binaries.")
PY
fi

# 4. Set up local Python virtual environment for LFM3 (tokenizers + jinja2)
if [[ "$SKIP_VENV" == "0" ]]; then
    if [[ ! -x "$REPO_ROOT/.venv/bin/python3" ]]; then
        echo "Creating Python virtual environment at $REPO_ROOT/.venv..."
        python3 -m venv "$REPO_ROOT/.venv"
    fi
    "$REPO_ROOT/.venv/bin/pip" install --quiet --upgrade pip
    "$REPO_ROOT/.venv/bin/pip" install --quiet -r "$REPO_ROOT/runtimes/q6-native/requirements.txt"
    echo "Python dependencies ready (.venv)."
fi

# 5. Optional official GGUF model download
mkdir -p "$REPO_ROOT/models"
case "${FETCH_TARGET,,}" in
    "")
        ;;
    lfm3)
        python3 "$REPO_ROOT/runtimes/q6-native/tools/fetch-model.py" --model qad-q4 --directory "$REPO_ROOT/models"
        "$REPO_ROOT/lfm3" --prepare
        ;;
    bonsai|bonsai2)
        python3 "$REPO_ROOT/runtimes/bonsai-ggml/tools/fetch-model.py" --model 2B --directory "$REPO_ROOT/models"
        ;;
    all)
        python3 "$REPO_ROOT/runtimes/q6-native/tools/fetch-model.py" --model qad-q4 --directory "$REPO_ROOT/models"
        "$REPO_ROOT/lfm3" --prepare
        python3 "$REPO_ROOT/runtimes/bonsai-ggml/tools/fetch-model.py" --model 2B --directory "$REPO_ROOT/models"
        ;;
    *)
        echo "Unknown --fetch target: $FETCH_TARGET (expected: lfm3, bonsai, or all)" >&2
        exit 1
        ;;
esac

echo "Setup complete. Run './lfm3' or './bonsai' to start NPU inference."
