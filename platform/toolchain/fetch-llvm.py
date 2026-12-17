#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fetch and cryptographically verify upstream LLVM 24 on Ubuntu 24.04 (x86_64 or arm64)."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import urllib.request

SITE = "https://apt.llvm.org/noble/"
BRANCH = "dists/llvm-toolchain-noble/"
KEY_URL = "https://apt.llvm.org/llvm-snapshot.gpg.key"
FINGERPRINT = "6084F3CF814B57C1CF12EFD515CF4D18AF4F7421"


def detect_deb_arch() -> str:
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"):
        return "amd64"
    if machine in ("aarch64", "arm64"):
        return "arm64"
    raise RuntimeError(f"Unsupported host architecture for apt.llvm.org packages: {machine}")


def default_cache_dir() -> Path:
    env_root = os.environ.get("LLVM_ROOT")
    if env_root:
        return Path(env_root)
    return Path.home() / ".cache/dragon-q6a-hexagon-llm/llvm-24"


def sha256_path(p: Path) -> str:
    return hashlib.sha256(p.resolve().read_bytes()).hexdigest()


def verify_existing(root: Path, lock: dict, deb_arch: str, strict_lock: bool) -> str | None:
    manifest_file = root / "verified-manifest.json"
    if deb_arch == "amd64":
        matches_lock = True
        for info in lock["tools"].values():
            p = root / info["rel_path"]
            if not p.exists() or sha256_path(p) != info["sha256"]:
                matches_lock = False
                break
        if matches_lock:
            return f"pinned lock ({lock['upstream_commit']}, amd64)"
        if strict_lock:
            if (root / "tree").exists():
                raise RuntimeError(f"Existing toolchain at {root} does not match strict amd64 lock ({lock['upstream_commit']})")
            return None

    if manifest_file.is_file():
        recorded = json.loads(manifest_file.read_text(encoding="utf-8"))
        if recorded.get("arch") == deb_arch:
            for rel_path, expected in recorded.get("tools", {}).items():
                p = root / rel_path
                if not p.exists() or sha256_path(p) != expected:
                    return None
            return f"GPG-authenticated apt.llvm.org ({recorded.get('version', 'llvm-24')}, {deb_arch})"
    return None


def verify_inrelease_entry(inrelease_text: str, rel_entry: str, content: bytes) -> None:
    digest = hashlib.sha256(content).hexdigest()
    pattern = rf"^\s*{re.escape(digest)}\s+{len(content)}\s+{re.escape(rel_entry)}\s*$"
    if not re.search(pattern, inrelease_text, flags=re.MULTILINE):
        raise RuntimeError(f"{rel_entry} SHA-256 ({digest}) not authenticated by signed InRelease")


def sanity_check_hexagon_toolchain(root: Path, deb_arch: str) -> str:
    gnu_triple = "x86_64-linux-gnu" if deb_arch == "amd64" else "aarch64-linux-gnu"
    lib_dir = root / f"tree/usr/lib/{gnu_triple}"
    bin_dir = root / "tree/usr/lib/llvm-24/bin"
    env = {**os.environ, "LD_LIBRARY_PATH": f"{lib_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}".rstrip(":")}
    ver = subprocess.check_output([str(bin_dir / "clang"), "--version"], env=env, text=True).splitlines()[0].strip()
    res_dir = Path(subprocess.check_output([str(bin_dir / "clang"), "-print-resource-dir"], env=env, text=True).strip())
    if not (res_dir / "include/hexagon_protos.h").is_file():
        raise RuntimeError(f"Hexagon builtin headers missing under {res_dir}")
    return ver


def fetch_and_extract(root: Path, lock: dict, deb_arch: str, strict_lock: bool) -> str:
    if strict_lock and deb_arch != "amd64":
        raise RuntimeError("--strict-lock is only applicable to the reference amd64 lockfile")

    root.mkdir(parents=True, exist_ok=True)

    def read(url: str) -> bytes:
        with urllib.request.urlopen(url, timeout=90) as r:
            return r.read()

    key = read(KEY_URL)
    (root / "key.asc").write_bytes(key)
    subprocess.run(
        ["gpg", "--batch", "--yes", "--dearmor", "--output", str(root / "llvm.gpg"), str(root / "key.asc")],
        check=True,
    )
    signed_bytes = read(SITE + BRANCH + "InRelease")
    (root / "InRelease").write_bytes(signed_bytes)
    auth = subprocess.check_output(
        ["gpgv", "--status-fd", "1", "--keyring", str(root / "llvm.gpg"), str(root / "InRelease")],
        stderr=subprocess.STDOUT,
        text=True,
    )
    if f"VALIDSIG {FINGERPRINT}" not in auth and FINGERPRINT not in auth:
        raise RuntimeError("GPG key fingerprint mismatch on apt.llvm.org InRelease")

    signed_text = signed_bytes.decode("utf-8", errors="replace")
    pkg_rel = f"main/binary-{deb_arch}/Packages.gz"
    gz = read(SITE + BRANCH + pkg_rel)
    verify_inrelease_entry(signed_text, pkg_rel, gz)

    wanted = {k.removesuffix(".deb") for k in lock["debs"]}

    def parse_record(block: str) -> dict:
        out = {}
        for line in block.splitlines():
            if line and not line[0].isspace() and ": " in line:
                k, v = line.split(": ", 1)
                out[k] = v.strip()
        return out

    pkgs = [
        rec
        for raw in gzip.decompress(gz).decode("utf-8", errors="replace").split("\n\n")
        if raw.strip() and (rec := parse_record(raw)).get("Package") in wanted
    ]
    found_names = {p["Package"] for p in pkgs}
    if found_names != wanted:
        missing = sorted(wanted - found_names)
        raise RuntimeError(f"Missing packages in {pkg_rel}: {missing}")

    def download(rec: dict) -> Path:
        deb_name = rec["Package"] + ".deb"
        deb_path = root / deb_name
        data = read(SITE + rec["Filename"])
        digest = hashlib.sha256(data).hexdigest()
        if digest != rec.get("SHA256"):
            raise RuntimeError(f"APT Packages.gz SHA-256 mismatch for {deb_name}: {digest} != {rec.get('SHA256')}")
        if strict_lock:
            expected = lock["debs"][deb_name]["sha256"]
            if digest != expected:
                raise RuntimeError(f"Strict lock SHA-256 mismatch for {deb_name}: {digest} != {expected}")
        deb_path.write_bytes(data)
        return deb_path

    with ThreadPoolExecutor(4) as pool:
        debs = list(pool.map(download, pkgs))

    tree = root / "tree"
    tree.mkdir(exist_ok=True)
    for deb in debs:
        subprocess.run(["dpkg-deb", "-x", str(deb), str(tree)], check=True)

    clang_ver = sanity_check_hexagon_toolchain(root, deb_arch)
    recorded_tools = {}
    for info in lock["tools"].values():
        rel_p = info["rel_path"]
        p = root / rel_p
        if not p.exists():
            raise RuntimeError(f"Expected LLVM binary missing after extraction: {p}")
        recorded_tools[rel_p] = sha256_path(p)

    (root / "verified-manifest.json").write_text(
        json.dumps(
            {
                "arch": deb_arch,
                "gpg_fingerprint": FINGERPRINT,
                "reference_commit": lock["upstream_commit"],
                "version": clang_ver,
                "tools": recorded_tools,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return f"{clang_ver} ({deb_arch})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lock", type=Path, default=Path(__file__).resolve().parent / "llvm-lock.json")
    ap.add_argument("--dest", type=Path, default=None)
    ap.add_argument("--arch", choices=("amd64", "arm64"), default=None, help="Override Debian package architecture")
    ap.add_argument("--strict-lock", action="store_true", help="Require exact reference amd64 snapshot SHA-256")
    args = ap.parse_args()

    deb_arch = args.arch or detect_deb_arch()
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    dest = args.dest or default_cache_dir()

    verified = verify_existing(dest, lock, deb_arch, args.strict_lock)
    if verified:
        print(f"Verified upstream LLVM 24 [{verified}] at {dest}")
    else:
        desc = fetch_and_extract(dest, lock, deb_arch, args.strict_lock)
        print(f"Fetched and GPG/SHA-256 verified upstream LLVM 24 [{desc}] at {dest}")


if __name__ == "__main__":
    main()
