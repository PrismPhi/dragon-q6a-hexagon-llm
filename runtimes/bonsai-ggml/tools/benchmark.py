#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reproducible throughput benchmark for Ternary Bonsai 2 on local Hexagon v68 HTP0 server."""
import argparse
import http.client
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

BON_ROOT = Path(__file__).resolve().parents[1]


def post_json(port: int, path: str, payload: dict, timeout: int = 600) -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(
            "POST",
            path,
            json.dumps(payload).encode("utf-8"),
            {"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        data = json.loads(resp.read())
        return resp.status, data
    finally:
        conn.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=int(os.environ.get("BONSAI_PORT", "8093")))
    ap.add_argument("--prompt-tokens", type=int, default=128)
    ap.add_argument("--decode-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0.0=DSP greedy, e.g. 0.7 for host sampling)")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--min-p", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warmup-seconds", type=float, default=5.0, help="Excluded warmup duration for automatic DDR DVFS")
    args = ap.parse_args()

    required_ctx = ((args.prompt_tokens + args.decode_tokens + 255) // 256) * 256
    current_ctx = int(os.environ.get("BONSAI_CONTEXT", "2048"))
    target_ctx = max(current_ctx, required_ctx)

    env = {
        **os.environ,
        "BONSAI_ROOT": str(BON_ROOT),
        "BONSAI_PORT": str(args.port),
        "BONSAI_CONTEXT": str(target_ctx),
    }
    subprocess.run(["bash", str(BON_ROOT / "scripts/start-server.sh")], env=env, check=True)

    base_sentence = (
        "A small garden has a wooden bench beside a maple tree. "
        "In the morning, the gardener waters the flowers and listens to birds. "
    )
    repeats = max(64, (args.prompt_tokens // 20) + 32)
    prompt_ids: list[int] = []
    while len(prompt_ids) < args.prompt_tokens:
        st, tok_res = post_json(args.port, "/tokenize", {"content": base_sentence * repeats, "add_special": True})
        if st != 200:
            print(f"Tokenize failed ({st}): {tok_res}", file=sys.stderr)
            return 1
        prompt_ids = tok_res["tokens"]
        repeats *= 2
    prompt_ids = prompt_ids[: args.prompt_tokens]

    sampling_fields: dict = {"temperature": args.temperature, "seed": args.seed}
    if args.temperature > 0.0 and args.top_k != 1:
        sampling_fields.update({"top_p": args.top_p, "top_k": args.top_k, "min_p": args.min_p})
        chain = []
        if args.top_k > 0:
            chain.append("top_k")
        if args.top_p < 1.0:
            chain.append("top_p")
        if args.min_p > 0.0:
            chain.append("min_p")
        chain.append("temperature")
        sampling_fields["samplers"] = chain
    else:
        sampling_fields["samplers"] = ["temperature"]

    if args.warmup_seconds > 0:
        w_start = time.monotonic()
        while time.monotonic() - w_start < args.warmup_seconds:
            st, w_res = post_json(
                args.port,
                "/completion",
                {
                    "prompt": prompt_ids[: min(32, len(prompt_ids))],
                    "n_predict": 16,
                    **sampling_fields,
                    "ignore_eos": True,
                    "cache_prompt": False,
                },
            )
            if st != 200:
                print(f"Warmup request failed ({st}): {w_res}", file=sys.stderr)
                return 1

    prefill_rates = []
    decode_rates = []
    token_traces = []

    for _ in range(args.runs):
        st, data = post_json(
            args.port,
            "/completion",
            {
                "prompt": prompt_ids,
                "n_predict": args.decode_tokens,
                **sampling_fields,
                "ignore_eos": True,
                "cache_prompt": False,
                "return_tokens": True,
            },
        )
        if st != 200:
            print(f"Benchmark request failed ({st}): {data}", file=sys.stderr)
            return 1
        timings = data["timings"]
        prefill_rates.append(timings["prompt_per_second"])
        decode_rates.append(timings["predicted_per_second"])
        token_traces.append(data.get("tokens", []))

    deterministic = all(t == token_traces[0] for t in token_traces)
    print(
        json.dumps(
            {
                "model": "Bonsai-2-2B",
                "context": target_ctx,
                "temperature": args.temperature,
                "top_p": args.top_p if args.temperature > 0 else 1.0,
                "top_k": args.top_k if args.temperature > 0 else 0,
                "min_p": args.min_p if args.temperature > 0 else 0.0,
                "seed": args.seed,
                "prompt_tokens": args.prompt_tokens,
                "decode_tokens": args.decode_tokens,
                "runs": args.runs,
                "deterministic_tokens": deterministic,
                "prefill_tps_median": round(statistics.median(prefill_rates), 2),
                "decode_tps_median": round(statistics.median(decode_rates), 2),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
