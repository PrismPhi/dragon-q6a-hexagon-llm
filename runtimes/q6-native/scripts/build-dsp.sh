#!/usr/bin/env bash
set -euo pipefail

Q6_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO_ROOT="$(cd "$Q6_ROOT/../.." && pwd)"
ABI_DIR="$REPO_ROOT/platform/cdsp-abi"

LLVM_ROOT="${LLVM_ROOT:-$HOME/.cache/dragon-q6a-hexagon-llm/llvm-24}"
LLVM_BIN="${LLVM_BIN:-$LLVM_ROOT/tree/usr/lib/llvm-24/bin}"
HOST_MULTIARCH="$(uname -m)-linux-gnu"
export LD_LIBRARY_PATH="$LLVM_ROOT/tree/usr/lib/$HOST_MULTIARCH:$LLVM_ROOT/tree/usr/lib/x86_64-linux-gnu:$LLVM_ROOT/tree/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [[ ! -x "$LLVM_BIN/clang" || ! -x "$LLVM_BIN/ld.lld" ]]; then
    echo "Pinned upstream LLVM 24 not found at $LLVM_BIN. Run: python3 platform/toolchain/fetch-llvm.py" >&2
    exit 1
fi

RES_DIR="$("$LLVM_BIN/clang" -print-resource-dir)"
OUT_DIR="${Q6_BUILD_DIR:-$Q6_ROOT/build}"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/q6-native-dsp.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT
OBJ_DIR="$WORK_DIR/obj"
GEN_DIR="$WORK_DIR/gen"
mkdir -p "$OUT_DIR" "$OBJ_DIR" "$GEN_DIR"

python3 "$REPO_ROOT/platform/hmx-codegen/gen_hmx_v68.py"     --isa "$REPO_ROOT/platform/hmx-codegen/hmx_v68_isa.json"     --out "$GEN_DIR/hmx_v68_inline.h"

COMMON_FLAGS=(
    --target=hexagon
    -mcpu=hexagonv68
    -fPIC
    -G0
    -fno-stack-protector
    -nostdinc
    -ffile-prefix-map="$REPO_ROOT"=
    -ffile-prefix-map="$WORK_DIR"=
    -isystem "$RES_DIR/include"
    -isystem "$ABI_DIR/libc"
    -isystem "$ABI_DIR/include"
    -I "$GEN_DIR"
    -I "$Q6_ROOT/include"
    -I "$Q6_ROOT/rpc"
    -I "$Q6_ROOT/dsp"
)

compile_unit() {
    local name="$1"
    local src="$2"
    shift 2
    echo "[CC-DSP] $name"
    "$LLVM_BIN/clang" "${COMMON_FLAGS[@]}" "$@" -c "$src" -o "$OBJ_DIR/${name}.o"
}

compile_unit skel          "$Q6_ROOT/rpc/lfm_htp_skel.c"      -O2 -include "$Q6_ROOT/rpc/release-types.h"
compile_unit hmx           "$Q6_ROOT/dsp/q6-hmx.c"            -mhmx -mhvx=v68 -mhvx-length=128B -mhvx-ieee-fp -O3
compile_unit fullk         "$Q6_ROOT/dsp/q6-fullk.c"          -mhmx -mhvx=v68 -mhvx-length=128B -mhvx-ieee-fp -O3 -ffp-contract=off
compile_unit fullk16       "$Q6_ROOT/dsp/q6-fullk16.c"        -mhmx -mhvx=v68 -mhvx-length=128B -mhvx-ieee-fp -O3 -ffp-contract=off
compile_unit softmax       "$Q6_ROOT/dsp/q6-softmax.c"        -O3 -ffp-contract=off
compile_unit g32-producer  "$Q6_ROOT/dsp/q6-g32-producer.c"   -mhmx -O3 -ffp-contract=off
compile_unit g32-scale     "$Q6_ROOT/dsp/q6-g32-scale.c"      -mhvx=v68 -mhvx-length=128B -mhvx-ieee-fp -O2 -fno-lto -ffp-contract=off
compile_unit gemv          "$Q6_ROOT/dsp/q6-gemv.c"           -mhvx=v68 -mhvx-length=128B -mhvx-ieee-fp -O2 -fno-lto -ffp-contract=off
compile_unit exp-exact     "$Q6_ROOT/dsp/q6-exp-exact.c"      -mhvx=v68 -mhvx-length=128B -mhvx-ieee-fp -O2 -fno-lto -ffp-contract=off
compile_unit divide        "$Q6_ROOT/dsp/q6-divide.c"         -mhvx=v68 -mhvx-length=128B -mhvx-ieee-fp -O3 -ffp-contract=off
compile_unit hmx-attn-prod "$Q6_ROOT/dsp/q6-hmx-attn-prod.c"  -mhmx -O2 -fno-lto -ffp-contract=off
compile_unit hmx-attn      "$Q6_ROOT/dsp/q6-hmx-attn.c"       -mhvx=v68 -mhvx-length=128B -mhvx-ieee-fp -O2 -fno-lto -ffp-contract=off
compile_unit pointwise     "$Q6_ROOT/dsp/q6-pointwise.c"      -mhvx=v68 -mhvx-length=128B -mhvx-ieee-fp -O2 -fno-lto -ffp-contract=off
compile_unit lfm-htp       "$Q6_ROOT/dsp/lfm-htp.c"           -mhvx=v68 -mhvx-length=128B -mhvx-ieee-fp -O3 -ffp-contract=off -include "$Q6_ROOT/rpc/release-types.h"
compile_unit q6-hvx        "$Q6_ROOT/dsp/q6-hvx.c"            -mhvx=v68 -mhvx-length=128B -mhvx-ieee-fp -O3 -ffp-contract=off
compile_unit q6-model      "$Q6_ROOT/src/q6-model.c"          -mhvx=v68 -mhvx-length=128B -mhvx-ieee-fp -O3 -ffp-contract=off
compile_unit q6-engine     "$Q6_ROOT/src/q6-engine.c"         -mhvx=v68 -mhvx-length=128B -mhvx-ieee-fp -O3 -ffp-contract=off
compile_unit q6-workers    "$Q6_ROOT/dsp/q6-workers.c"        -mhvx=v68 -mhvx-length=128B -mhvx-ieee-fp -O3 -ffp-contract=off

OBJS=(
    "$OBJ_DIR/lfm-htp.o"
    "$OBJ_DIR/q6-hvx.o"
    "$OBJ_DIR/hmx.o"
    "$OBJ_DIR/fullk.o"
    "$OBJ_DIR/fullk16.o"
    "$OBJ_DIR/softmax.o"
    "$OBJ_DIR/g32-producer.o"
    "$OBJ_DIR/g32-scale.o"
    "$OBJ_DIR/gemv.o"
    "$OBJ_DIR/exp-exact.o"
    "$OBJ_DIR/divide.o"
    "$OBJ_DIR/hmx-attn-prod.o"
    "$OBJ_DIR/hmx-attn.o"
    "$OBJ_DIR/pointwise.o"
    "$OBJ_DIR/q6-model.o"
    "$OBJ_DIR/q6-engine.o"
    "$OBJ_DIR/skel.o"
    "$OBJ_DIR/q6-workers.o"
)

"$LLVM_BIN/ld.lld" -shared -Bsymbolic --threads=1 --hash-style=sysv -z max-page-size=4096 -z norelro     -soname liblfm_htp_skel.so     -T "$ABI_DIR/cdsp-skel.ld"     "${OBJS[@]}"     -o "$OUT_DIR/liblfm_htp_skel.so"

sha256sum "$OUT_DIR/liblfm_htp_skel.so"
