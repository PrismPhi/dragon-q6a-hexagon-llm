#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pack the pinned official LFM3-1.7B-QAD-Q4_0 GGUF into the lossless tiled runtime layout."""
import argparse
import ctypes as ct
import fcntl
import hashlib
import json
import mmap
import os
from pathlib import Path
import struct
import tempfile

Q6_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Q6_ROOT.parents[1]
INPUT_HASH = "43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452"
OUTPUT_HASH = "2c257adf8b1be96b096643ec66f43763bb1b8e15be456a3c6f6b7fac6c04ddf4"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def align(n: int) -> int:
    return (n + 127) & ~127


def find_pack_library() -> Path:
    candidates = [
        Q6_ROOT / "build/libq6-pack.so",
        REPO_ROOT / "prebuilt/linux-aarch64/q6-native/libq6-pack.so",
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError("libq6-pack.so not found in build/ or prebuilt/linux-aarch64/q6-native/")


def pack(source: Path, output: Path) -> None:
    layout = json.loads((Q6_ROOT / "tools/qad-layout.json").read_text(encoding="utf-8"))
    lib = ct.CDLL(str(find_pack_library()))
    convert = lib.pack_tensor
    convert.argtypes = [
        ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t,
        ct.c_uint, ct.c_uint, ct.c_uint, ct.c_int,
    ]
    convert.restype = ct.c_int
    with source.open("rb") as original, output.open("w+b") as packed:
        if hashlib.file_digest(original, "sha256").hexdigest() != INPUT_HASH:
            raise ValueError("Expected official LFM3-1.7B-QAD-Q4_0.gguf (SHA-256 mismatch)")
        packed.truncate(layout["file_bytes"])
        with mmap.mmap(original.fileno(), 0, access=mmap.ACCESS_COPY) as src, mmap.mmap(packed.fileno(), 0) as dst:
            src_addr = ct.addressof(ct.c_char.from_buffer(src))
            dst_addr = ct.addressof(ct.c_char.from_buffer(dst))
            rowspecs = layout["tensors"]
            dst[:512] = bytes.fromhex(layout["q6m1_header"])
            offset = align(512 + 128 * len(rowspecs))
            for i, (name, pos, size, kind, rows, cols) in enumerate(rowspecs):
                transpose = ".shortconv.conv." in name
                width, group = {0: (0, 0), 2: (4, 32), 14: (8, 16)}[kind]
                count = size if not width else ((rows + 31) // 32) * (cols // group) * 640
                if pos < 0 or pos + size > len(src) or offset + count > len(dst):
                    raise ValueError(f"Invalid tensor bounds for {name}")
                if convert(src_addr + pos, size, dst_addr + offset, count, kind, rows, cols, transpose):
                    raise ValueError(f"Invalid tensor layout for {name}")
                out_rows, out_cols = (cols, rows) if transpose else (rows, cols)
                struct.pack_into(
                    "<64s8I16xI12x", dst, 512 + i * 128,
                    name.encode(), offset, width, out_rows, out_cols, group, count, 0, 0, int(bool(width)),
                )
                offset = align(offset + count)
            if offset != len(dst):
                raise ValueError("Unexpected packed model size")
            dst.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if out.exists() and digest(out) == OUTPUT_HASH:
            return
        if out.exists():
            raise ValueError(f"Existing file has an unexpected SHA-256 digest: {out}")
        with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            pack(args.source, temporary)
            if digest(temporary) != OUTPUT_HASH:
                raise ValueError("Packed model failed byte-for-byte SHA-256 verification")
            os.replace(temporary, out)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
