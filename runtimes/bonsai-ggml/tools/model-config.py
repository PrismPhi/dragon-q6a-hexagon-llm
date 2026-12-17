#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Resolve a cataloged Bonsai model size to its runtime settings."""
import argparse
import json
import os
from pathlib import Path
from server_options import context_size

BON_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BON_ROOT.parents[1]
CATALOG = json.loads((BON_ROOT / "tools/model-catalog.json").read_text(encoding="utf-8"))
CHOICES = tuple(CATALOG.keys())


def resolve_model_path(entry: dict) -> Path:
    override = os.environ.get("BONSAI_GGUF")
    if override:
        return Path(override).resolve()
    return REPO_ROOT / "models" / entry["file"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=str.upper, choices=CHOICES, default="2B")
    p.add_argument("--lines", action="store_true")
    p.add_argument("--matches-pid", type=int)
    p.add_argument("--context", type=context_size)
    p.add_argument("--normalize-context", action="store_true")
    a = p.parse_args()

    if a.normalize_context:
        if a.context is None:
            p.error("--normalize-context requires --context")
        print(a.context)
        raise SystemExit(0)

    entry = CATALOG[a.model]
    path = resolve_model_path(entry)

    if a.matches_pid:
        proc = Path(f"/proc/{a.matches_pid}")
        try:
            args = [x.decode() for x in (proc / "cmdline").read_bytes().split(b"\0") if x]
            current = Path(args[args.index("-m") + 1])
            if not current.is_absolute():
                current = (proc / "cwd").resolve() / current
            matches = current.resolve() == path.resolve()
            if a.context is not None:
                option = next((x for x in ("--ctx-size", "-c") if x in args), None)
                matches &= option is not None and context_size(args[args.index(option) + 1]) == a.context
            raise SystemExit(0 if matches else 1)
        except (OSError, ValueError, IndexError):
            raise SystemExit(1)

    if not path.is_file():
        p.error(
            f"Model not found at {path}. Run './setup.sh --fetch bonsai' "
            "or set BONSAI_GGUF=/path/to/Ternary-Bonsai-2-2B-PQ2_0.gguf"
        )

    if a.lines:
        print(path)
        print(entry["vmem_mib"])
        print(entry["startup_timeout"])
        print(entry["batch"])
        print(entry["tuning_flags"])
    else:
        print(json.dumps(dict(entry, path=str(path), model=a.model), indent=2))


if __name__ == "__main__":
    main()
