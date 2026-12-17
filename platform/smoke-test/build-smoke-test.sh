#!/usr/bin/env bash
set -euo pipefail

SMOKE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SMOKE_DIR/../.." && pwd)"
LLVM_ROOT="${LLVM_ROOT:-$HOME/.cache/dragon-q6a-hexagon-llm/llvm-24}"
LLVM_BIN="${LLVM_BIN:-$LLVM_ROOT/tree/usr/lib/llvm-24/bin}"
HOST_MULTIARCH="$(uname -m)-linux-gnu"
export LD_LIBRARY_PATH="$LLVM_ROOT/tree/usr/lib/$HOST_MULTIARCH:$LLVM_ROOT/tree/usr/lib/x86_64-linux-gnu:$LLVM_ROOT/tree/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [[ ! -x "$LLVM_BIN/clang" || ! -x "$LLVM_BIN/ld.lld" ]]; then
    echo "Pinned upstream LLVM 24 not found at $LLVM_BIN. Run: python3 platform/toolchain/fetch-llvm.py" >&2
    exit 1
fi

RES_DIR="$("$LLVM_BIN/clang" -print-resource-dir)"
ABI_DIR="$REPO_ROOT/platform/cdsp-abi"
OUT_DIR="${SMOKE_OUT_DIR:-$SMOKE_DIR/build}"
mkdir -p "$OUT_DIR"

python3 "$REPO_ROOT/platform/hmx-codegen/gen_hmx_v68.py"     --isa "$REPO_ROOT/platform/hmx-codegen/hmx_v68_isa.json"     --out "$OUT_DIR/hmx_v68_inline.h"

"$LLVM_BIN/clang" --target=hexagon -mcpu=hexagonv68 -mhvx=v68 -mhvx-length=128B -mhmx     -O2 -fPIC -G0 -fno-stack-protector -nostdinc     -ffile-prefix-map="$REPO_ROOT"=     -ffile-prefix-map="$OUT_DIR"=     -isystem "$RES_DIR/include"     -isystem "$ABI_DIR/libc"     -isystem "$ABI_DIR/include"     -I "$OUT_DIR"     -Wall -Wextra -Werror     -c "$SMOKE_DIR/dsp_smoke_skel.c" -o "$OUT_DIR/dsp_smoke_skel.o"

"$LLVM_BIN/ld.lld" -shared -Bsymbolic --hash-style=sysv -z max-page-size=4096 -z norelro     -soname libdsp_smoke_skel.so     -T "$ABI_DIR/cdsp-skel.ld"     "$OUT_DIR/dsp_smoke_skel.o"     -o "$OUT_DIR/libdsp_smoke_skel.so"

FASTRPC_LIB="${FASTRPC_LIB_DIR:-$REPO_ROOT/prebuilt/linux-aarch64/common}"
if [[ "$(uname -m)" == "aarch64" ]]; then
    DEFAULT_ARM64_CC="gcc"
else
    DEFAULT_ARM64_CC="aarch64-linux-gnu-gcc"
fi
CC_ARM64="${CROSS_CC:-$DEFAULT_ARM64_CC}"
"$CC_ARM64" -O2 -Wall -Wextra -Werror     -ffile-prefix-map="$REPO_ROOT"=     -I "$ABI_DIR/include"     "$SMOKE_DIR/dsp_smoke_host.c"     -L "$FASTRPC_LIB" -l:libcdsprpc.so     -Wl,--allow-shlib-undefined -Wl,-rpath,'$ORIGIN:$ORIGIN/../../../prebuilt/linux-aarch64/common'     -o "$OUT_DIR/dsp-smoke-host"

sha256sum "$OUT_DIR/libdsp_smoke_skel.so" "$OUT_DIR/dsp-smoke-host"
