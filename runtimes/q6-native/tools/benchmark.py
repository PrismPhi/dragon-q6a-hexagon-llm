#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reproducible on-device prefill/decode throughput and determinism benchmark for LFM3-1.7B."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

Q6_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Q6_ROOT.parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=REPO_ROOT / "models/cache/lfm3-qad-q4-tiled.bin")
    ap.add_argument("--context", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--decode-tokens", type=int, default=128)
    ap.add_argument("--decode-batch", type=int, default=1, help="DSP decode steps per RPC (1=per-token mailbox, 8=batched DSP)")
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0.0=greedy, e.g. 0.3 for LFM3 sampling)")
    ap.add_argument("--min-p", type=float, default=0.15)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--warmup-tokens", type=int, default=32, help="Excluded warmup decode tokens for automatic DDR DVFS")
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    if not args.model.is_file():
        print(f"Packed model not found at {args.model}. Run './lfm3 --prepare' first.", file=sys.stderr)
        return 1

    cmd = [
        "bash",
        str(Q6_ROOT / "scripts/run-local.sh"),
        "--model",
        str(args.model),
        "--context",
        str(args.context),
        "--batch",
        str(args.batch),
        "--kv-type",
        "f16",
        "--numerics",
        "ggml",
        "--temperature",
        str(args.temperature),
        "--top-k",
        str(args.top_k),
        "--top-p",
        str(args.top_p),
        "--min-p",
        str(args.min_p),
        "--seed",
        str(args.seed),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1)
    try:
        def call(line: str) -> dict:
            assert proc.stdin and proc.stdout
            proc.stdin.write(line + "\n")
            proc.stdin.flush()
            out = proc.stdout.readline()
            if not out:
                raise RuntimeError("lfm-run exited unexpectedly")
            return json.loads(out)

        assert proc.stdout is not None
        ready = json.loads(proc.stdout.readline())
        prompt_ids: list[int] = []
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import cli as _lfm_cli  # type: ignore

            tok, cfg, tmpl = _lfm_cli.load_tokenizer()
            needed_lines = max(64, (args.prompt_tokens // 10) + 64)
            bench_text = "A fixed mixed-language technical note for runtime validation.\n" + "".join(
                f"Record {i}: matrix {i % 13}, count {i * 7 + 3}. Preserve original tensor values and compare the inference states.\n"
                f"行{i}: 推論の状態と位置情報を保持し、参照結果と一致することを確認します。\n"
                for i in range(needed_lines)
            )
            encoded = _lfm_cli.encode_messages(tok, cfg, tmpl, [{"role": "user", "content": bench_text}], False)
            if len(encoded) >= args.prompt_tokens:
                prompt_ids = encoded[: args.prompt_tokens]
        except Exception:
            prompt_ids = []
        if not prompt_ids:
            prompt_ids = [100 + (i % 900) for i in range(args.prompt_tokens)]

        if args.warmup_tokens > 0:
            call("reset")
            w_prompt = prompt_ids[: min(64, len(prompt_ids))]
            r = call("prefill 1 " + " ".join(map(str, w_prompt)))
            wtok = r["next_token"]
            for _ in range(args.warmup_tokens):
                r = call(f"step {wtok} 1")
                wtok = r["next_token"]

        prefill_rates = []
        decode_rates = []
        token_traces = []

        for _ in range(args.runs):
            call("reset")
            t0 = time.perf_counter()
            for idx in range(0, len(prompt_ids), args.batch):
                chunk = prompt_ids[idx : idx + args.batch]
                last = int(idx + len(chunk) == len(prompt_ids))
                r = call(f"prefill {last} " + " ".join(map(str, chunk)))
            prefill_sec = time.perf_counter() - t0
            prefill_rates.append(len(prompt_ids) / prefill_sec)

            tok = r["next_token"]
            trace = [tok]
            t1 = time.perf_counter()
            decoded = 0
            while decoded < args.decode_tokens:
                if args.decode_batch > 1:
                    step_n = min(args.decode_batch, args.decode_tokens - decoded)
                    r = call(f"generate {tok} {step_n}")
                    step_count = r["input_tokens"]
                    if step_count == 0:
                        r = call(f"step {tok} 1")
                        tok = r["next_token"]
                        trace.append(tok)
                        decoded += 1
                    else:
                        tok = r["next_token"]
                        trace.extend(r["generated_ids"][1:])
                        trace.append(tok)
                        decoded += step_count
                else:
                    r = call(f"step {tok} 1")
                    tok = r["next_token"]
                    trace.append(tok)
                    decoded += 1
            decode_sec = time.perf_counter() - t1
            decode_rates.append(decoded / decode_sec)
            token_traces.append(trace[: args.decode_tokens])

        summary = {
            "model": "LFM3-1.7B-QAD-Q4_0",
            "runtime_version": ready.get("runtime_version"),
            "vtcm_bytes": ready.get("vtcm_bytes"),
            "context": args.context,
            "batch": args.batch,
            "decode_batch": args.decode_batch,
            "temperature": args.temperature,
            "min_p": args.min_p if args.temperature > 0 else 0.0,
            "top_p": args.top_p if args.temperature > 0 else 1.0,
            "top_k": args.top_k if args.temperature > 0 else 0,
            "seed": args.seed,
            "prompt_tokens": args.prompt_tokens,
            "decode_tokens": args.decode_tokens,
            "runs": args.runs,
            "deterministic_tokens": all(t == token_traces[0] for t in token_traces),
            "prefill_tps_median": round(statistics.median(prefill_rates), 2),
            "decode_tps_median": round(statistics.median(decode_rates), 2),
        }
        print(json.dumps(summary, indent=2))
    finally:
        if proc.stdin:
            try:
                proc.stdin.write("quit\n")
                proc.stdin.flush()
            except Exception:
                pass
        proc.wait(timeout=15)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
