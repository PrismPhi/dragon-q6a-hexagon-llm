#!/usr/bin/env bash
set -euo pipefail

Q6_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO_ROOT="$(cd "$Q6_ROOT/../.." && pwd)"
ABI_INC="$REPO_ROOT/platform/cdsp-abi/include"
OUT_DIR="${Q6_BUILD_DIR:-$Q6_ROOT/build}"
FASTRPC_LIB="${FASTRPC_LIB_DIR:-$REPO_ROOT/prebuilt/linux-aarch64/common}"

if [[ "$(uname -m)" == "aarch64" ]]; then
    CC_ARM="${CC:-gcc}"
    CXX_ARM="${CXX:-g++}"
    STRIP_ARM="${STRIP:-strip}"
else
    CC_ARM="${CROSS_CC:-aarch64-linux-gnu-gcc}"
    CXX_ARM="${CROSS_CXX:-aarch64-linux-gnu-g++}"
    STRIP_ARM="${CROSS_STRIP:-aarch64-linux-gnu-strip}"
fi

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/q6-native-host.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT
mkdir -p "$OUT_DIR"

INCS=(
    -ffile-prefix-map="$REPO_ROOT"=
    -ffile-prefix-map="$WORK_DIR"=
    -I "$Q6_ROOT/include"
    -I "$Q6_ROOT/rpc"
    -I "$ABI_INC"
    -include "$Q6_ROOT/rpc/release-types.h"
)

"$CC_ARM" -O3 -fPIC "${INCS[@]}" -c "$Q6_ROOT/rpc/lfm_htp_stub.c" -o "$WORK_DIR/stub.o"
"$CC_ARM" -O3 -ffp-contract=off -fPIC "${INCS[@]}" -c "$Q6_ROOT/src/q6-model.c" -o "$WORK_DIR/q6-model.o"
"$CC_ARM" -O3 -ffp-contract=off -fPIC "${INCS[@]}" -c "$Q6_ROOT/src/q6-engine.c" -o "$WORK_DIR/q6-engine.o"

"$CXX_ARM" -O3 -std=c++17 -pthread "${INCS[@]}"     "$Q6_ROOT/src/lfm-run.cpp"     "$WORK_DIR/stub.o" "$WORK_DIR/q6-model.o" "$WORK_DIR/q6-engine.o"     -L "$FASTRPC_LIB" -l:libcdsprpc.so     -Wl,--allow-shlib-undefined -Wl,-rpath,'$ORIGIN:$ORIGIN/../common'     -lm -ldl -o "$OUT_DIR/lfm-run"

"$CC_ARM" -O3 -fPIC -ffile-prefix-map="$REPO_ROOT"= -shared     "$Q6_ROOT/src/q6-pack.c" -lm -o "$OUT_DIR/libq6-pack.so"

"$STRIP_ARM" --strip-unneeded "$OUT_DIR/lfm-run" "$OUT_DIR/libq6-pack.so"
sha256sum "$OUT_DIR/lfm-run" "$OUT_DIR/libq6-pack.so"
