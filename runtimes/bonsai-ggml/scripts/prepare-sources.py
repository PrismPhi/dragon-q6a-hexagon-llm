#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Clone pinned upstream PrismML llama.cpp, verify local bonsai-ggml source integrity, and apply SDK-free Hexagon v68 patches."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

BON_ROOT = Path(__file__).resolve().parents[1]


def sha256_file(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_source_tree(lock: dict) -> None:
    sources = lock.get("sources", {})
    for rel, expected_sha in sources.items():
        fp = BON_ROOT / rel
        if not fp.is_file():
            raise RuntimeError(f"Missing locked bonsai-ggml file: {rel}")
        actual_sha = sha256_file(fp)
        if actual_sha != expected_sha:
            raise RuntimeError(f"Source SHA-256 mismatch for {rel}: {actual_sha} != {expected_sha}")


def git_applies(repo: Path, patch: Path, reverse: bool = False) -> bool:
    cmd = ["git", "apply", "--check"]
    if reverse:
        cmd.append("--reverse")
    cmd.append(str(patch))
    return subprocess.run(cmd, cwd=repo, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--destination", type=Path, default=BON_ROOT / "work/llama.cpp")
    ap.add_argument("--verify-only", action="store_true", help="Only verify local source-lock.json SHA-256 digests")
    ap.add_argument("--with-fastrpc", action="store_true", help="Also clone pinned qualcomm/fastrpc v1.0.8")
    args = ap.parse_args()

    lock = json.loads((BON_ROOT / "source-lock.json").read_text(encoding="utf-8"))
    verify_source_tree(lock)
    for patch_rel, expected_sha in lock["patches"].items():
        patch_path = BON_ROOT / patch_rel
        actual_sha = sha256_file(patch_path)
        if actual_sha != expected_sha:
            raise RuntimeError(f"Patch SHA-256 mismatch for {patch_rel}: {actual_sha} != {expected_sha}")

    if args.verify_only:
        print(f"Verified {len(lock.get('sources', {}))} source files and {len(lock['patches'])} patches.")
        return

    pin = lock["prism"]
    dest = args.destination.resolve()

    if not (dest / ".git").exists():
        if dest.exists() and any(dest.iterdir()):
            raise RuntimeError(f"Checkout destination is not empty: {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "-c", "core.autocrlf=false", "clone", "--branch", "prism", pin["url"], str(dest)], check=True)
        subprocess.run(["git", "checkout", "--detach", pin["commit"]], cwd=dest, check=True)

    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if head != pin["commit"]:
        raise RuntimeError(f"Unexpected llama.cpp commit: {head} != {pin['commit']}")

    for patch_rel in lock["patches"]:
        patch_path = BON_ROOT / patch_rel
        if git_applies(dest, patch_path, reverse=True):
            print(f"Already applied: {patch_rel}")
        elif git_applies(dest, patch_path):
            subprocess.run(["git", "apply", str(patch_path)], cwd=dest, check=True)
            print(f"Applied: {patch_rel}")
        else:
            raise RuntimeError(f"Patch {patch_rel} could not be applied cleanly to {dest}")

    if args.with_fastrpc:
        fpin = lock["fastrpc"]
        fdest = (BON_ROOT / "work/fastrpc").resolve()
        if not (fdest / ".git").exists():
            fdest.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "-c", "core.autocrlf=false", "clone", "--branch", fpin["tag"], fpin["url"], str(fdest)], check=True)
            subprocess.run(["git", "checkout", "--detach", fpin["commit"]], cwd=fdest, check=True)
        fhead = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=fdest, text=True).strip()
        if fhead != fpin["commit"]:
            raise RuntimeError(f"Unexpected FastRPC commit: {fhead} != {fpin['commit']}")
        print(f"Verified FastRPC {fpin['tag']} ({fhead}) at {fdest}")


if __name__ == "__main__":
    main()
