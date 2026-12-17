#!/usr/bin/env bash
set -euo pipefail

BON_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO_ROOT="$(cd "$BON_ROOT/../.." && pwd)"
ABI_INC="$REPO_ROOT/platform/cdsp-abi/include"
PRISM_SRC="${BONSAI_PRISM_SRC:-$BON_ROOT/work/llama.cpp}"
OUT_DIR="${BONSAI_BUILD_DIR:-$BON_ROOT/build}"

if [[ ! -d "$PRISM_SRC/ggml/src/ggml-hexagon" ]]; then
    python3 "$BON_ROOT/scripts/prepare-sources.py" --destination "$PRISM_SRC"
fi

if [[ "$(uname -m)" == "aarch64" ]]; then
    CC_ARM="${CC:-gcc}"
    CXX_ARM="${CXX:-g++}"
    STRIP_ARM="${STRIP:-strip}"
else
    CC_ARM="${CROSS_CC:-aarch64-linux-gnu-gcc}"
    CXX_ARM="${CROSS_CXX:-aarch64-linux-gnu-g++}"
    STRIP_ARM="${CROSS_STRIP:-aarch64-linux-gnu-strip}"
fi

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/bonsai-host.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT
mkdir -p "$OUT_DIR"

INC=(
    -ffile-prefix-map="$REPO_ROOT"=
    -ffile-prefix-map="$PRISM_SRC"=
    -ffile-prefix-map="$WORK_DIR"=
    -include "$BON_ROOT/rpc/release-types.h"
    -I "$BON_ROOT/rpc"
    -I "$ABI_INC"
    -I "$BON_ROOT/include"
    -I "$PRISM_SRC/ggml/include"
    -I "$PRISM_SRC/ggml/src"
    -I "$PRISM_SRC/ggml/src/ggml-hexagon/htp"
    -I "$PRISM_SRC/ggml/src/ggml-hexagon"
)

"$CC_ARM" -O2 -fPIC "${INC[@]}" -c "$BON_ROOT/rpc/htp_iface_stub.c" -o "$WORK_DIR/stub.o"
"$CXX_ARM" -std=c++17 -O3 -fPIC -shared "${INC[@]}"     -DMAX_DOMAIN_NAMELEN=32 -DGGML_BACKEND_DL -DGGML_BACKEND_BUILD -DGGML_BACKEND_SHARED     "$PRISM_SRC/ggml/src/ggml-hexagon/ggml-hexagon.cpp"     "$PRISM_SRC/ggml/src/ggml-hexagon/htp-drv.cpp"     "$WORK_DIR/stub.o"     -ldl -o "$OUT_DIR/libggml-hexagon-v68.so"

"$STRIP_ARM" --strip-unneeded "$OUT_DIR/libggml-hexagon-v68.so"
sha256sum "$OUT_DIR/libggml-hexagon-v68.so"

# When invoked natively on AArch64 (or with BUILD_LLAMA_SERVER=1 and cmake installed), also build llama-server
if [[ "${BUILD_LLAMA_SERVER:-0}" == "1" ]]; then
    CMAKE_FLAGS=(
        -S "$PRISM_SRC"
        -B "$OUT_DIR/cmake-server"
        -DCMAKE_BUILD_TYPE=Release
        -DGGML_BACKEND_DL=ON
        -DGGML_CPU_ALL_VARIANTS=OFF
        -DLLAMA_BUILD_SERVER=ON
        -DLLAMA_BUILD_TESTS=OFF
        -DLLAMA_CURL=OFF
        -DLLAMA_BUILD_UI=OFF
        -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
        -DCMAKE_INSTALL_RPATH='$ORIGIN'
        -DCMAKE_C_FLAGS="-ffile-prefix-map=$PRISM_SRC= -ffile-prefix-map=$REPO_ROOT="
        -DCMAKE_CXX_FLAGS="-ffile-prefix-map=$PRISM_SRC= -ffile-prefix-map=$REPO_ROOT="
    )
    if [[ "$(uname -m)" != "aarch64" ]]; then
        CMAKE_FLAGS+=(
            -DCMAKE_SYSTEM_NAME=Linux
            -DCMAKE_SYSTEM_PROCESSOR=aarch64
            -DCMAKE_C_COMPILER="$CC_ARM"
            -DCMAKE_CXX_COMPILER="$CXX_ARM"
        )
    fi
    cmake "${CMAKE_FLAGS[@]}"
    cmake --build "$OUT_DIR/cmake-server" --target llama-server -j "${JOBS:-4}"
    mkdir -p "$OUT_DIR/bin"
    cp -a "$OUT_DIR/cmake-server/bin/"* "$OUT_DIR/bin/"
    find "$OUT_DIR/bin" -type f \( -name 'llama-server' -o -name '*.so*' \) -exec "$STRIP_ARM" --strip-unneeded {} +
fi
