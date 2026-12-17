#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Interactive terminal chat and character-level streaming CLI for LFM3 on Hexagon v68."""
import argparse
import json
import math
from pathlib import Path
import sys
import time
from tokenizers.decoders import DecodeStream
from runtime_session import Session, load_tokenizer, encode_messages

REPO_ROOT = Path(__file__).resolve().parents[3]

HELP = """Press Enter to send. Conversation history is retained until you quit.
  /new, /clear       Reset conversation history
  /tokens 1024       Set maximum generated tokens per turn
  /context 4096      Change maximum context length (retains history; /ctx alias)
  /context           Show current context, token limit, sampling, and decode batch settings
  /temperature 0.3   Set sampling temperature (0 = deterministic DSP greedy argmax)
  /min-p 0.15        Set min-p relative probability threshold [0.0, 1.0)
  /top-p 1.0         Set nucleus sampling threshold (0.0, 1.0]
  /top-k 0           Set top-k candidate cap (0 = unlimited)
  /seed 42           Set deterministic PRNG seed for sampling
  /paste             Enter multi-line input; finish with a line containing only /send
  /decode-batch 1    1 = character streaming per token; 8 = batched DSP throughput mode
  /status            Show runtime status, VTCM allocation, and cached token count
  /help              Show this command list
  /exit, /quit       Exit and release the DSP session
Press Ctrl+C during generation to cancel the current turn while keeping the session alive.
Press Ctrl+C or Ctrl+D at the input prompt to exit."""


def status(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


class CharacterStream:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.decoder = DecodeStream(skip_special_tokens=False)
        self.parts = []

    def emit(self, text: str) -> None:
        for char in text:
            sys.stdout.write(char)
            sys.stdout.flush()
        self.parts.append(text)

    def step(self, token: int) -> None:
        chunk = self.decoder.step(self.tokenizer, token)
        if chunk:
            self.emit(chunk)

    def finish(self, text: str) -> None:
        prefix = "".join(self.parts)
        if not text.startswith(prefix):
            raise ValueError("Streaming decoder diverged from full decode")
        if len(prefix) < len(text):
            self.emit(text[len(prefix):])


def positive_int(value: str, maximum: int | None = None) -> int:
    try:
        n = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected an integer") from exc
    if n < 1 or (maximum is not None and n > maximum):
        bound = f"between 1 and {maximum}" if maximum else ">= 1"
        raise argparse.ArgumentTypeError(f"value must be {bound}")
    return n


def nonneg_int(value: str, maximum: int | None = None) -> int:
    try:
        n = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a non-negative integer") from exc
    if n < 0 or (maximum is not None and n > maximum):
        bound = f"between 0 and {maximum}" if maximum else ">= 0"
        raise argparse.ArgumentTypeError(f"value must be {bound}")
    return n


def temperature_value(value: str) -> float:
    try:
        n = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a float") from exc
    if not math.isfinite(n) or n < 0.0:
        raise argparse.ArgumentTypeError("temperature must be a finite number >= 0")
    return n


def top_p_value(value: str) -> float:
    try:
        n = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a float") from exc
    if not math.isfinite(n) or n <= 0.0 or n > 1.0:
        raise argparse.ArgumentTypeError("top-p must be in (0.0, 1.0]")
    return n


def min_p_value(value: str) -> float:
    try:
        n = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a float") from exc
    if not math.isfinite(n) or n < 0.0 or n >= 1.0:
        raise argparse.ArgumentTypeError("min-p must be in [0.0, 1.0)")
    return n


def sampler_summary(a) -> str:
    if a.temperature == 0.0 or a.top_k == 1:
        return "temperature=0 (greedy)"
    parts = [f"temperature={a.temperature:g}", f"min_p={a.min_p:g}", f"top_p={a.top_p:g}"]
    if a.top_k > 0:
        parts.append(f"top_k={a.top_k}")
    parts.append(f"seed={a.seed}")
    return " / ".join(parts)


def generate_turn(s, a, tok, cfg, template, messages):
    ids = encode_messages(tok, cfg, template, messages, a.thinking)
    if len(ids) >= a.context:
        raise ValueError(
            f"History + prompt requires {len(ids)} tokens, exceeding context {a.context}. "
            "Increase /context or clear history with /new."
        )
    cached = s.cached_ids
    if cached is None or not cached or len(cached) >= len(ids) or ids[: len(cached)] != cached:
        s.call("reset")
        cached = []
    cached_tokens = len(cached)
    suffix = ids[cached_tokens:]
    start = time.perf_counter()
    stats = []
    for first in range(0, len(suffix), a.batch):
        chunk = suffix[first : first + a.batch]
        is_last = int(first + len(chunk) == len(suffix))
        r = s.call("prefill " + str(is_last) + " " + " ".join(map(str, chunk)))
        stats.append(r)
    prefill = time.perf_counter() - start
    prefill_calls = len(stats)
    generated = []
    decode_calls = 0
    stream = None if a.json else CharacterStream(tok)
    start = time.perf_counter()
    limit = min(a.tokens, a.context - len(ids))
    finish = "length"
    im_end_id = tok.token_to_id("<|im_end|>")
    while len(generated) < limit:
        next_id = r["next_token"]
        if next_id in (s.ready["eos"], im_end_id):
            finish = "eos"
            break
        if a.decode_batch > 1:
            r = s.call(f"generate {next_id} {min(a.decode_batch, limit - len(generated))}")
            stats.append(r)
            decode_calls += r["input_tokens"]
            raw_ids = r["generated_ids"]
            new_ids = []
            hit_stop = False
            for tid in raw_ids:
                if tid in (s.ready["eos"], im_end_id):
                    hit_stop = True
                    break
                new_ids.append(tid)
            if not new_ids:
                if hit_stop or r["eos"] or r["context_full"]:
                    finish = "eos" if (hit_stop or r["eos"]) else "context"
                    break
                raise RuntimeError("DSP returned an empty generation block")
        else:
            new_ids = [next_id]
        generated.extend(new_ids)
        if stream is not None:
            for token in new_ids:
                stream.step(token)
        if a.decode_batch > 1 and hit_stop:
            finish = "eos"
            break
        if len(generated) >= limit:
            if a.decode_batch > 1 and r["eos"]:
                finish = "eos"
            elif limit < a.tokens:
                finish = "context"
            break
        if a.decode_batch == 1:
            r = s.call(f"step {next_id} 1")
            stats.append(r)
            decode_calls += 1
    text = tok.decode(generated, skip_special_tokens=False)
    if stream is not None:
        stream.finish(text)
    decode = time.perf_counter() - start
    return dict(
        text=text,
        input_tokens=len(ids),
        output_tokens=len(generated),
        generated_ids=generated,
        cached_tokens=cached_tokens,
        prefill_tokens=len(suffix),
        prefill_calls=prefill_calls,
        decode_evaluations=decode_calls,
        decode_batch=a.decode_batch,
        temperature=a.temperature,
        min_p=a.min_p,
        top_p=a.top_p,
        top_k=a.top_k,
        seed=a.seed,
        stream_unit="character",
        finish_reason=finish,
        context=a.context,
        prefill_seconds=prefill,
        decode_seconds=decode,
        prefill_tps=len(suffix) / prefill if prefill else 0.0,
        decode_tps=decode_calls / decode if decode else 0.0,
        stats=stats,
    )


def recover(s, a):
    try:
        s.recover()
        return s
    except (OSError, RuntimeError, TimeoutError):
        s.close()
        return Session(a)


def run(a) -> int:
    tok, cfg, template = load_tokenizer()
    base = [{"role": "system", "content": a.system}] if a.system is not None else []
    history = list(base)
    last_result = None
    prompt = a.prompt_text if a.prompt_text is not None else a.prompt
    if a.prompt_file is not None:
        prompt = sys.stdin.read() if str(a.prompt_file) == "-" else a.prompt_file.read_text(encoding="utf-8-sig")
    if prompt is not None and not prompt.strip():
        raise ValueError("Prompt must not be empty")
    interactive = prompt is None or a.interactive
    s = Session(a)
    try:
        if a.decode_batch > 1 and s.ready.get("decode_batch_max", 0) < a.decode_batch:
            raise RuntimeError("Matching host runner and DSP library required for batched decode")
        if interactive:
            try:
                import readline  # noqa: F401
            except ImportError:
                pass
            status("LFM3-1.7B on Hexagon v68 — type /help for commands, /exit to quit.")
            status(f"max_tokens={a.tokens} / {sampler_summary(a)} / context {a.context}")
        while True:
            if prompt is None:
                try:
                    prompt = input("" if a.json else "\nYou> ")
                except (EOFError, KeyboardInterrupt):
                    if not a.json:
                        print()
                    break
                command = prompt.strip()
                if not command:
                    prompt = None
                    continue
                if command in ("/exit", "/quit"):
                    break
                if command in ("/new", "/clear"):
                    s.call("reset")
                    history = list(base)
                    last_result = None
                    status("Conversation history cleared.")
                    prompt = None
                    continue
                if command == "/help":
                    status(HELP)
                    prompt = None
                    continue
                if command == "/status":
                    data = dict(
                        s.ready,
                        tokens=a.tokens,
                        context=a.context,
                        decode_batch=a.decode_batch,
                        temperature=a.temperature,
                        min_p=a.min_p,
                        top_p=a.top_p,
                        top_k=a.top_k,
                        seed=a.seed,
                        stream_unit="character",
                        history_turns=(len(history) - len(base)) // 2,
                        cached_tokens=len(s.cached_ids) if s.cached_ids is not None else 0,
                        last_input_tokens=last_result["input_tokens"] if last_result else 0,
                    )
                    status(json.dumps(data, ensure_ascii=False))
                    prompt = None
                    continue
                if command in ("/context", "/ctx", "/tokens", "/decode-batch", "/temperature", "/temp", "/min-p", "/top-p", "/top-k", "/seed"):
                    status(f"context={a.context} / max_tokens={a.tokens} / decode_batch={a.decode_batch} / {sampler_summary(a)}")
                    prompt = None
                    continue
                if command.startswith(("/context ", "/ctx ", "/tokens ", "/decode-batch ", "/temperature ", "/temp ", "/min-p ", "/top-p ", "/top-k ", "/seed ")):
                    name, value = command.split(maxsplit=1)
                    try:
                        if name == "/tokens":
                            a.tokens = positive_int(value)
                        elif name == "/decode-batch":
                            n = positive_int(value, 32)
                            if n > s.ready.get("decode_batch_max", 1):
                                raise ValueError("Requested decode-batch exceeds DSP limit")
                            a.decode_batch = n
                        elif name in ("/temperature", "/temp"):
                            a.temperature = temperature_value(value)
                            s.sync_sampler(a)
                        elif name == "/min-p":
                            a.min_p = min_p_value(value)
                            s.sync_sampler(a)
                        elif name == "/top-p":
                            a.top_p = top_p_value(value)
                            s.sync_sampler(a)
                        elif name == "/top-k":
                            a.top_k = nonneg_int(value, 65536)
                            s.sync_sampler(a)
                        elif name == "/seed":
                            a.seed = nonneg_int(value)
                            s.sync_sampler(a)
                        else:
                            n = positive_int(value, 32768)
                            if n != a.context:
                                s.close()
                                a.context = n
                                s = Session(a)
                        status(f"context={a.context} / max_tokens={a.tokens} / decode_batch={a.decode_batch} / {sampler_summary(a)}")
                    except (argparse.ArgumentTypeError, ValueError) as exc:
                        status(f"Error: {exc}")
                    prompt = None
                    continue
                if command == "/paste":
                    status("Multi-line mode: finish with a line containing only /send (or /cancel).")
                    lines = []
                    cancelled = False
                    while True:
                        try:
                            line = input()
                        except (EOFError, KeyboardInterrupt):
                            cancelled = True
                            break
                        if line.strip() == "/send":
                            break
                        if line.strip() == "/cancel":
                            cancelled = True
                            break
                        lines.append(line)
                    if cancelled or not "\n".join(lines).strip():
                        status("Multi-line input cancelled.")
                        prompt = None
                        continue
                    prompt = "\n".join(lines)
                elif command.startswith("/"):
                    status(f"Unknown command: {command} (type /help for commands)")
                    prompt = None
                    continue
            candidate = history + [{"role": "user", "content": prompt}]
            if not a.json and interactive:
                sys.stdout.write("LFM3> ")
                sys.stdout.flush()
            try:
                result = generate_turn(s, a, tok, cfg, template, candidate)
            except KeyboardInterrupt:
                print(flush=True)
                status("[Generation interrupted; resetting session prefix state...]")
                s = recover(s, a)
                if not interactive:
                    return 130
                prompt = None
                continue
            except ValueError as exc:
                status(f"Error: {exc}")
                if not interactive:
                    return 1
                prompt = None
                continue
            if a.json:
                print(json.dumps(result, ensure_ascii=False), flush=True)
            else:
                print()
                if not a.no_stats:
                    if result["cached_tokens"] > 0:
                        pre_info = f"Prefill {result['prefill_tps']:.2f} tok/s ({result['prefill_tokens']} new, {result['cached_tokens']} cached)"
                    else:
                        pre_info = f"Prefill {result['prefill_tps']:.2f} tok/s ({result['prefill_tokens']} tok)"
                    status(f"{pre_info}; decode {result['decode_tps']:.2f} tok/s")
                    if result["finish_reason"] != "eos":
                        status(f"[{result['finish_reason']}: adjust with /tokens or /context]")
            history = candidate + [{"role": "assistant", "content": result["text"]}]
            last_result = result
            if not interactive:
                break
            prompt = None
    finally:
        s.close()
    return 0


def main() -> int:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(
        prog="lfm3",
        description="LFM3-1.7B inference on Qualcomm QCS6490 Hexagon v68 (interactive or single-prompt).",
    )
    p.add_argument("prompt", nargs="?", help="Single prompt string (omit for interactive chat)")
    prompts = p.add_mutually_exclusive_group()
    prompts.add_argument("-p", "--prompt-text", "--prompt", dest="prompt_text", help="Prompt text")
    prompts.add_argument("-f", "--prompt-file", type=Path, help="Read prompt from file ('-' for stdin)")
    p.add_argument("-i", "--interactive", action="store_true", help="Continue interactive chat after initial prompt")
    p.add_argument("-n", "--tokens", type=lambda x: positive_int(x), default=1024, help="Max generated tokens")
    p.add_argument("-c", "--context", "--ctx-size", type=lambda x: positive_int(x, 32768), default=2048, help="Max context length (1..32768)")
    p.add_argument("--batch", type=lambda x: positive_int(x, 256), default=128, help="Prefill batch size (1..256)")
    p.add_argument("-t", "--temperature", type=temperature_value, default=0.3, help="Sampling temperature (0 = DSP greedy argmax; default: 0.3)")
    p.add_argument("--min-p", type=min_p_value, default=0.15, help="Min-p probability threshold [0.0, 1.0) (default: 0.15)")
    p.add_argument("--top-p", type=top_p_value, default=1.0, help="Top-p nucleus threshold (0.0, 1.0] (default: 1.0)")
    p.add_argument("--top-k", type=lambda x: nonneg_int(x, 65536), default=0, help="Top-k candidate limit (0 = unlimited; default: 0)")
    p.add_argument("--seed", type=lambda x: nonneg_int(x), default=42, help="Deterministic sampling seed (default: 42)")
    p.add_argument("--model", default=str(REPO_ROOT / "models/cache/lfm3-qad-q4-tiled.bin"), help="Path to packed tiled model")
    system = p.add_mutually_exclusive_group()
    system.add_argument("--system", help="Explicit system prompt (none added by default)")
    system.add_argument("--no-system", action="store_true", help="Do not add a system prompt (default)")
    p.add_argument("--thinking", action="store_true", help="Enable reasoning template flag")
    p.add_argument("--local", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--json", action="store_true", help="Emit structured JSON output")
    p.add_argument("--no-stats", action="store_true", help="Suppress throughput summary line")
    p.add_argument("--kv-type", choices=["f32", "f16"], default="f16", help="KV cache precision (default: f16)")
    p.add_argument("--numerics", choices=["native", "ggml"], default="ggml", help="Activation quantization policy")
    p.add_argument("--decode-batch", type=lambda x: positive_int(x, 32), default=1, help="DSP decode steps per RPC (1=streaming, 8=throughput)")
    a = p.parse_args()
    if a.prompt is not None and (a.prompt_text is not None or a.prompt_file is not None):
        p.error("Specify the prompt only once (positional, -p, or -f)")
    try:
        return run(a)
    except KeyboardInterrupt:
        status("\nInterrupted.")
        return 130
    except (ValueError, OSError, RuntimeError) as exc:
        status(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
