#!/usr/bin/env bash
set -euo pipefail

BON_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO_ROOT="$(cd "$BON_ROOT/../.." && pwd)"
ABI_DIR="$REPO_ROOT/platform/cdsp-abi"

LLVM_ROOT="${LLVM_ROOT:-$HOME/.cache/dragon-q6a-hexagon-llm/llvm-24}"
LLVM_BIN="${LLVM_BIN:-$LLVM_ROOT/tree/usr/lib/llvm-24/bin}"
HOST_MULTIARCH="$(uname -m)-linux-gnu"
export LD_LIBRARY_PATH="$LLVM_ROOT/tree/usr/lib/$HOST_MULTIARCH:$LLVM_ROOT/tree/usr/lib/x86_64-linux-gnu:$LLVM_ROOT/tree/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [[ ! -x "$LLVM_BIN/clang" || ! -x "$LLVM_BIN/ld.lld" ]]; then
    echo "Pinned upstream LLVM 24 not found at $LLVM_BIN. Run: python3 platform/toolchain/fetch-llvm.py" >&2
    exit 1
fi

PRISM_SRC="${BONSAI_PRISM_SRC:-$BON_ROOT/work/llama.cpp}"
if [[ ! -d "$PRISM_SRC/ggml/src/ggml-hexagon/htp" ]]; then
    echo "Prepared llama.cpp tree not found at $PRISM_SRC. Running prepare-sources.py..." >&2
    python3 "$BON_ROOT/scripts/prepare-sources.py" --destination "$PRISM_SRC"
fi

RES_DIR="$("$LLVM_BIN/clang" -print-resource-dir)"
OUT_DIR="${BONSAI_BUILD_DIR:-$BON_ROOT/build}"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/bonsai-dsp.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT
OBJ_DIR="$WORK_DIR/obj"
GEN_DIR="$WORK_DIR/gen"
HTP_DIR="$PRISM_SRC/ggml/src/ggml-hexagon/htp"
DSP_DIR="$BON_ROOT/dsp"
mkdir -p "$OUT_DIR" "$OBJ_DIR" "$GEN_DIR"

python3 "$REPO_ROOT/platform/hmx-codegen/gen_hmx_v68.py"     --isa "$REPO_ROOT/platform/hmx-codegen/hmx_v68_isa.json"     --out "$GEN_DIR/hmx_v68_inline.h"

cp "$BON_ROOT/rpc/htp_iface.h" "$GEN_DIR/htp_iface.h"

COMMON_FLAGS=(
    --target=hexagon
    -mcpu=hexagonv68
    -G0
    -fPIC
    -fno-stack-protector
    -fno-zero-initialized-in-bss
    -fdata-sections
    -fno-builtin-memcpy
    -fno-builtin-memmove
    -DHEX_CDSP_INLINE_SMALL_MEMCPY=1
    -Wno-int-conversion
    -nostdinc
    -DNDEBUG=1
    -ffile-prefix-map="$REPO_ROOT"=
    -ffile-prefix-map="$PRISM_SRC"=
    -ffile-prefix-map="$WORK_DIR"=
    -include stdbool.h
    -include "$BON_ROOT/rpc/release-types.h"
    -isystem "$RES_DIR/include"
    -isystem "$ABI_DIR/libc"
    -isystem "$ABI_DIR/include"
    -I "$GEN_DIR"
    -I "$BON_ROOT/rpc"
    -I "$PRISM_SRC/ggml/include"
    -I "$PRISM_SRC/ggml/src"
    -I "$PRISM_SRC/ggml/src/ggml-hexagon"
    -I "$HTP_DIR"
    -I "$DSP_DIR"
    -I "$BON_ROOT/include"
)

HVX_FLAGS=(
    -mhvx=v68
    -mhvx-length=128B
    -mhvx-ieee-fp
    -mhmx
    -fvectorize
)

OBJS=()
compile_unit() {
    local name="$1"
    local src="$2"
    shift 2
    echo "[CC-DSP] $name"
    "$LLVM_BIN/clang" "${COMMON_FLAGS[@]}" "$@" -c "$src" -o "$OBJ_DIR/${name}.o"
    OBJS+=("$OBJ_DIR/${name}.o")
}

compile_unit qaic-skel "$BON_ROOT/rpc/htp_iface_skel.c" -O2 -fno-lto

HTP_UNITS=(
    main work-queue dma-queue hmx-queue htp-tensor matmul-ops
    flash-attn-ops gated-delta-net-ops binary-ops unary-ops
    sum-rows-ops softmax-ops act-ops rope-ops set-rows-ops
    get-rows-ops cpy-ops repeat-ops ssm-conv cumsum-ops
    fill-ops concat-ops diag-ops solve-tri-ops pad-ops
    argsort-ops im2col-ops
)
for u in "${HTP_UNITS[@]}"; do
    compile_unit "$u" "$HTP_DIR/${u}.c" "${HVX_FLAGS[@]}" -flto -O2
done

compile_unit native-prefill-aux  "$DSP_DIR/native-prefill-aux.c"  "${HVX_FLAGS[@]}" -O2 -fno-lto -ffunction-sections
compile_unit native-hmx-prefill  "$DSP_DIR/native-hmx-prefill.c"  "${HVX_FLAGS[@]}" -O2 -fno-lto
compile_unit native-hmx-producer "$DSP_DIR/native-hmx-producer.c" -mno-hvx -mhmx -O2 -fno-lto -ffp-contract=off
compile_unit native-hmx-post     "$DSP_DIR/native-hmx-post.c"     "${HVX_FLAGS[@]}" -O2 -fno-lto -ffp-contract=off
compile_unit native-hmx-fa       "$DSP_DIR/native-hmx-fa.c"       "${HVX_FLAGS[@]}" -O2 -fno-lto -ffp-contract=off
compile_unit native-tl2          "$DSP_DIR/native-tl2.c"          "${HVX_FLAGS[@]}" -O2 -fno-lto
compile_unit b5-dma              "$DSP_DIR/b5-dma.c"              "${HVX_FLAGS[@]}" -O2 -fno-lto
compile_unit native-fwht         "$DSP_DIR/native-fwht.c"         "${HVX_FLAGS[@]}" -O2 -fno-lto
compile_unit native-memory       "$DSP_DIR/native-memory.c"       "${HVX_FLAGS[@]}" -O2 -fno-lto
compile_unit native-f32          "$DSP_DIR/native-f32.c"          "${HVX_FLAGS[@]}" -O2 -fno-lto
compile_unit native-gdn          "$DSP_DIR/native-gdn.c"          "${HVX_FLAGS[@]}" -O2 -fno-lto
compile_unit native-aux-direct   "$DSP_DIR/native-aux-direct.c"   "${HVX_FLAGS[@]}" -O2 -fno-lto
compile_unit native-fa           "$DSP_DIR/native-fa.c"           "${HVX_FLAGS[@]}" -O2 -fno-lto
compile_unit native-sample       "$DSP_DIR/native-sample.c"       "${HVX_FLAGS[@]}" -flto -O2

echo "[LD-DSP] libggml-htp-v68.so (${#OBJS[@]} objects)"
"$LLVM_BIN/ld.lld" -shared -Bsymbolic --threads=1 --hash-style=sysv -z max-page-size=4096 -z norelro     --wrap=malloc --wrap=calloc --wrap=free --wrap=realloc --wrap=memalign     -soname libggml-htp-v68.so     -T "$ABI_DIR/cdsp-skel.ld"     "${OBJS[@]}"     -o "$OUT_DIR/libggml-htp-v68.so"

sha256sum "$OUT_DIR/libggml-htp-v68.so"
