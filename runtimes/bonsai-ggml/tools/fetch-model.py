#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Download and SHA-256 verify the official Ternary Bonsai 2 GGUF checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.request

BON_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BON_ROOT.parents[1]
CATALOG = json.loads((BON_ROOT / "tools/model-catalog.json").read_text(encoding="utf-8"))
CHOICES = tuple(CATALOG.keys())


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=str.upper, choices=CHOICES, default="2B")
    p.add_argument("--directory", type=Path, help="Optional external storage directory (symlinked into models/)")
    a = p.parse_args()
    model = CATALOG[a.model]
    directory = (a.directory or (REPO_ROOT / "models")).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / model["file"]

    if target.exists():
        if digest(target) != model["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for existing file at {target}")
        print(f"Verified {target}")
    else:
        part = target.with_suffix(target.suffix + ".part")
        offset = part.stat().st_size if part.exists() else 0
        needed = model.get("size", 0) - offset + 128 * 1024 * 1024
        if model.get("size") and shutil.disk_usage(directory).free < needed:
            raise RuntimeError(f"Insufficient disk space: need {needed} bytes at {directory}")
        url = f"https://huggingface.co/{model['repo']}/resolve/{model.get('revision', 'main')}/{model['file']}"
        print(f"Downloading {model['file']}...")
        req = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
        with urllib.request.urlopen(req, timeout=120) as response:
            append = bool(offset and response.status == 206)
            with part.open("ab" if append else "wb") as f:
                last = time.monotonic()
                while chunk := response.read(4 * 1024 * 1024):
                    f.write(chunk)
                    if time.monotonic() - last >= 10:
                        print(f"{a.model}: {f.tell() / 1048576:.1f} MiB downloaded", flush=True)
                        last = time.monotonic()
        if digest(part) != model["sha256"]:
            raise RuntimeError("Downloaded GGUF SHA-256 digest mismatch")
        part.replace(target)
        print(f"Downloaded and verified {target}")

    link = REPO_ROOT / "models" / model["file"]
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.absolute() != target.absolute():
        if link.exists() or link.is_symlink():
            if link.resolve() != target.resolve():
                raise RuntimeError(f"Conflicting model path already exists: {link}")
        else:
            link.symlink_to(target)


if __name__ == "__main__":
    main()
