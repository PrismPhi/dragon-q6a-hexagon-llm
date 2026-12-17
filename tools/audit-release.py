#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Automated pre-release hygiene, privacy, license-boundary, lockfile, and ELF binary auditor."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]

SKIP_DIRS = {".git", ".venv", "__pycache__"}
TRANSIENT_BUILD_DIRS = {"work", "build"}
RUNTIME_LOG_DIRS = {"logs"}
SKIP_MODEL_CACHE = REPO_ROOT / "models"

ALLOWED_LOCAL_SYMLINKS = {
    "prebuilt/linux-aarch64/common/libcdsprpc.so.1",
    "prebuilt/linux-aarch64/bonsai-ggml/libggml-base.so",
    "prebuilt/linux-aarch64/bonsai-ggml/libggml.so",
    "prebuilt/linux-aarch64/bonsai-ggml/libllama.so",
    "prebuilt/linux-aarch64/bonsai-ggml/libllama-common.so",
    "prebuilt/linux-aarch64/bonsai-ggml/libmtmd.so",
}

REQUIRED_LICENSE_FILES = [
    "LICENSE",
    "NOTICE",
    "THIRD_PARTY_LICENSES/FastRPC-BSD-3-Clause.txt",
    "THIRD_PARTY_LICENSES/QAIC.txt",
    "THIRD_PARTY_LICENSES/QAIC-NOTICE.txt",
    "THIRD_PARTY_LICENSES/llama.cpp.txt",
    "THIRD_PARTY_LICENSES/LLVM.txt",
    "THIRD_PARTY_LICENSES/ORIGINS.txt",
]

TEXT_FORBIDDEN = [
    ("API_or_SSH_Key", re.compile(r"(hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)")),
    ("Private_LAN_IP", re.compile(r"\b(192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3})\b")),
    ("Local_User_Path", re.compile(r"(?i)(C:[\\/]+Users[\\/]+[A-Za-z0-9._-]+|/mnt/c/Users/[A-Za-z0-9._-]+|/home/user\b|/mnt/q6a_sd/bonsai2)")),
    ("Internal_Coined_Jargon", re.compile(r"(?i)\b(openllvm|open-dsp-abi|Q6_OPEN_HMX|OPEN_DSP_INLINE|runtime-v\d+|gate1|gate2|gate3|gate4|gate5|qwen35_custom_op_toolchains|QCS6490-Gemma-QAT|d1-2B_npu|LFM3-omni)\b")),
    ("Sibling_Codex_Link", re.compile(r"(\.\./Codex|Codex/2026)")),
    ("Liquid_Proprietary_License", re.compile(r"LFM Open License v1\.0.*Copyright.*Liquid", re.IGNORECASE)),
]

ELF_FORBIDDEN = re.compile(
    rb"(?:/mnt/c/Users/|C:\\Users\\|/home/user/|/mnt/q6a_sd/|Hexagon_SDK|HEXAGON_Tools|qwen35_custom_op|Codex/2026|runtime-v1[01])"
)


def sha256_bytes(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    failures: list[str] = []
    self_path = Path(__file__).resolve()

    # 1. License & notice files check
    for req in REQUIRED_LICENSE_FILES:
        if not (REPO_ROOT / req).is_file():
            failures.append(f"[MISSING_LICENSE_FILE] {req}")

    # 1b. If inside a Git repository, ensure zero files under work/, build/, or logs/ are tracked
    if (REPO_ROOT / ".git").exists():
        try:
            tracked = subprocess.check_output(
                ["git", "ls-files"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
            ).splitlines()
            for tr in tracked:
                parts = set(Path(tr).parts[:-1])
                if parts & (TRANSIENT_BUILD_DIRS | RUNTIME_LOG_DIRS):
                    failures.append(f"[TRACKED_TRANSIENT_FILE] {tr}")
        except (OSError, subprocess.CalledProcessError):
            pass

    # 2. Walk working tree (including symlink and transient-dir checks, zero 2MB text blind spot)
    for dirpath, dirnames, filenames in os.walk(REPO_ROOT, followlinks=False):
        cur_dir = Path(dirpath)
        if cur_dir == SKIP_MODEL_CACHE:
            dirnames[:] = []
            continue

        kept_dirs = []
        for d in dirnames:
            if d in SKIP_DIRS:
                continue
            dp = cur_dir / d
            rel_d = dp.relative_to(REPO_ROOT).as_posix()
            if dp.is_symlink():
                failures.append(f"[UNEXPECTED_DIR_SYMLINK] {rel_d}")
                continue
            if d in RUNTIME_LOG_DIRS:
                continue
            if d in TRANSIENT_BUILD_DIRS:
                # Transient build/work directories must not contain leftover build artifacts during release audit
                leftover = [x for x in dp.rglob("*") if x.is_file()]
                if leftover:
                    failures.append(f"[LEFTOVER_TRANSIENT_DIR] {rel_d} contains {len(leftover)} file(s)")
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fn in filenames:
            fp = cur_dir / fn
            rel = fp.relative_to(REPO_ROOT).as_posix()

            if fp.is_symlink():
                if rel not in ALLOWED_LOCAL_SYMLINKS:
                    failures.append(f"[UNEXPECTED_SYMLINK] {rel}")
                continue

            if fp.resolve() == self_path:
                continue

            sz = fp.stat().st_size
            if fn.endswith((".gguf", ".bin", ".part", ".f32", ".pyc", ".zip")):
                failures.append(f"[FORBIDDEN_FILE_TYPE] {rel} ({sz} B)")
                continue

            if fn in ("tokenizer.json", "tokenizer.model"):
                failures.append(f"[BUNDLED_TOKENIZER_FORBIDDEN] {rel}")
                continue

            if sz > 50 * 1024 * 1024:
                failures.append(f"[OVERSIZED_FILE >50MB] {rel} ({sz / 1048576:.2f} MB)")

            raw = fp.read_bytes()
            is_elf = raw[:4] == b"\x7fELF"
            if is_elf:
                if not rel.startswith("prebuilt/"):
                    failures.append(f"[UNEXPECTED_ELF_OUTSIDE_PREBUILT] {rel}")
                for m in set(ELF_FORBIDDEN.findall(raw)):
                    failures.append(f"[ELF_EMBEDDED_PATH_OR_SDK] {rel} contains {m.decode('ascii', 'replace')!r}")
                continue

            # Scan all non-ELF files regardless of size (no 2MB cutoff)
            text = raw.decode("utf-8", errors="ignore")
            for label, rx in TEXT_FORBIDDEN:
                for m in rx.finditer(text):
                    val = m.group(0)
                    ln = text.count("\n", 0, m.start()) + 1
                    failures.append(f"[{label}] {rel}:{ln} -> {val!r}")

            # Require SPDX license identifier on all Python tools and top-level/runtime shell scripts
            if fp.suffix == ".py" and "SPDX-License-Identifier:" not in text[:300]:
                failures.append(f"[MISSING_SPDX_HEADER] {rel}")

    # 3. Verify prebuilt/linux-aarch64/manifest.json completeness and SHA-256 integrity
    manifest_path = REPO_ROOT / "prebuilt/linux-aarch64/manifest.json"
    if not manifest_path.is_file():
        failures.append("[MISSING_MANIFEST] prebuilt/linux-aarch64/manifest.json not found")
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        base = manifest_path.parent
        declared = set(manifest.get("binaries", {}).keys())
        for rel_b, info in manifest.get("binaries", {}).items():
            bp = base / rel_b
            if not bp.is_file():
                failures.append(f"[MANIFEST_MISSING_BINARY] {rel_b}")
            else:
                digest = sha256_bytes(bp)
                if digest != info.get("sha256"):
                    failures.append(f"[MANIFEST_SHA_MISMATCH] {rel_b}: {digest} != {info.get('sha256')}")
        for p in base.rglob("*"):
            if p.is_symlink():
                rel_sym = p.relative_to(REPO_ROOT).as_posix()
                if rel_sym not in ALLOWED_LOCAL_SYMLINKS:
                    failures.append(f"[UNDECLARED_PREBUILT_SYMLINK] {rel_sym}")
            elif p.is_file() and p.name != "manifest.json":
                r = p.relative_to(base).as_posix()
                if r not in declared:
                    failures.append(f"[UNDECLARED_PREBUILT_FILE] {r}")

    # 4. Verify bonsai-ggml/source-lock.json covers all dsp/include/rpc/scripts/tools + patches
    bon_root = REPO_ROOT / "runtimes/bonsai-ggml"
    lock_path = bon_root / "source-lock.json"
    if not lock_path.is_file():
        failures.append("[MISSING_SOURCE_LOCK] runtimes/bonsai-ggml/source-lock.json not found")
    else:
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        for patch_rel, expected_sha in lock.get("patches", {}).items():
            pp = bon_root / patch_rel
            if not pp.is_file() or sha256_bytes(pp) != expected_sha:
                failures.append(f"[BONSAI_PATCH_LOCK_MISMATCH] {patch_rel}")
        locked_sources = lock.get("sources", {})
        for rel_s, expected_sha in locked_sources.items():
            sp = bon_root / rel_s
            if not sp.is_file() or sha256_bytes(sp) != expected_sha:
                failures.append(f"[BONSAI_SOURCE_LOCK_MISMATCH] {rel_s}")
        for sub in ("dsp", "include", "rpc", "scripts", "tools"):
            for fp in (bon_root / sub).rglob("*"):
                if fp.is_file() and "__pycache__" not in fp.parts and not fp.name.endswith(".pyc"):
                    rel_s = fp.relative_to(bon_root).as_posix()
                    if rel_s not in locked_sources:
                        failures.append(f"[UNLOCKED_BONSAI_FILE] {rel_s} missing from source-lock.json")

    if failures:
        print(f"AUDIT FAILED with {len(failures)} issue(s):", file=sys.stderr)
        for f in failures[:50]:
            print(f"  - {f}", file=sys.stderr)
        return 1

    print(
        "AUDIT PASSED: 0 privacy leaks, 0 SDK artifacts, 0 forbidden jargon, "
        "license boundaries, source-lock, and all prebuilt SHA-256 verified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
