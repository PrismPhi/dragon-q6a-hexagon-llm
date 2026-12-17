#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Local interactive and single-prompt streaming CLI for Ternary Bonsai 2 on Hexagon v68."""
import argparse
import http.client
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from server_options import context_size

BON_ROOT = Path(__file__).resolve().parents[1]
CATALOG = json.loads((BON_ROOT / "tools/model-catalog.json").read_text(encoding="utf-8"))
MODEL_CHOICES = tuple(CATALOG.keys())

HELP = """Press Enter to send. Conversation history is retained until you quit.
  /new, /clear         Reset conversation history
  /tokens 1024         Set maximum generated tokens per turn
  /context 8192        Change maximum context length (restarts NPU server, retains history)
  /context             Show current context, token limit, and sampling settings (/ctx alias)
  /temperature 0.7     Set sampling temperature (0 = fast fused greedy argmax on DSP)
  /top-p 0.95          Set nucleus sampling threshold (0.0, 1.0]
  /top-k 40            Set top-k candidate limit (0 = unlimited)
  /min-p 0.05          Set min-p relative probability threshold [0.0, 1.0)
  /seed 42             Set deterministic PRNG seed
  /paste               Enter multi-line input; finish with a line containing only /send
  /help                Show this command list
  /exit, /quit         Exit CLI (the NPU server remains warm in the background; './bonsai --stop' stops it)
Press Ctrl+C during generation to abort the current turn; press Ctrl+C or Ctrl+D at the prompt to exit."""


class ChatError(Exception):
    """User-facing connection or inference error."""


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("value must be >= 1")
    return number


def nonneg_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("value must be >= 0")
    return number


def temperature_value(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("temperature must be a finite number >= 0")
    return number


def top_p_value(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0.0 or number > 1.0:
        raise argparse.ArgumentTypeError("top-p must be in (0.0, 1.0]")
    return number


def min_p_value(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0.0 or number >= 1.0:
        raise argparse.ArgumentTypeError("min-p must be in [0.0, 1.0)")
    return number


def status(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def sampler_summary(args) -> str:
    if args.temperature == 0.0 or args.top_k == 1:
        return "temperature=0 (DSP greedy)"
    parts = [f"temperature={args.temperature:g}", f"top_p={args.top_p:g}"]
    if args.top_k > 0:
        parts.append(f"top_k={args.top_k}")
    parts.append(f"min_p={args.min_p:g}")
    parts.append(f"seed={args.seed}")
    return " / ".join(parts)


class BoardAPI:
    def __init__(self, args):
        self.args = args
        self.model_label = "Bonsai 2"
        self.context = None
        self.active_model = None
        self.training_context = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def connection(self, timeout=None):
        timeout = self.args.timeout if timeout is None else timeout
        return http.client.HTTPConnection("127.0.0.1", self.args.port, timeout=timeout)

    def get_json(self, path: str):
        connection = self.connection(timeout=10)
        try:
            connection.request("GET", path)
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    def start_server(self):
        script = BON_ROOT / "scripts/start-server.sh"
        if not script.is_file():
            raise ChatError(f"Server script not found: {script}")
        status("Starting Bonsai HTP0 server...")
        selected_model = self.args.model or self.active_model or "2B"
        try:
            env = {**os.environ, "BONSAI_ROOT": str(BON_ROOT), "BONSAI_PORT": str(self.args.port)}
            if selected_model:
                env["BONSAI_MODEL"] = selected_model
            if self.args.ctx_size is not None:
                env["BONSAI_CONTEXT"] = str(self.args.ctx_size)
            result = subprocess.run(
                ["bash", str(script)],
                env=env,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=330,
            )
        except subprocess.TimeoutExpired as exc:
            raise ChatError("Bonsai NPU server did not become ready within 330 seconds.") from exc
        if result.returncode:
            raise ChatError("Failed to start Bonsai NPU server:\n" + (result.stdout + result.stderr)[-6000:])

    def ensure_ready(self):
        deadline = time.monotonic() + 330
        attempted_start = False
        waiting = False
        while True:
            try:
                code, result = self.get_json("/health")
            except (OSError, EOFError, http.client.HTTPException) as exc:
                if not self.args.no_start and not attempted_start:
                    attempted_start = True
                    self.start_server()
                    continue
                raise ChatError(f"Cannot connect to NPU server (127.0.0.1:{self.args.port}): {exc}") from exc

            if code == 200 and result.get("status") == "ok":
                code, models = self.get_json("/v1/models")
                if code != 200 or not models.get("data"):
                    raise ChatError("Unable to query active model from NPU server.")
                self.model_label = models["data"][0]["id"]
                self.active_model = next(
                    (size for size in MODEL_CHOICES if f"Bonsai-2-{size}" in self.model_label), None
                )
                self.training_context = models["data"][0].get("meta", {}).get("n_ctx_train")
                if self.args.model and self.active_model != self.args.model:
                    if self.args.no_start:
                        raise ChatError(f"Active model is {self.model_label}. Remove --no-start to switch models.")
                    if attempted_start:
                        raise ChatError(f"Server stayed on {self.model_label} after restart; check logs.")
                    self.start_server()
                    attempted_start = True
                    continue
                code, props = self.get_json("/props")
                if code == 200:
                    self.context = props.get("default_generation_settings", {}).get("n_ctx")
                requested = self.args.ctx_size
                if requested is not None and self.context != requested:
                    if self.training_context and requested > self.training_context:
                        raise ChatError(f"Requested context {requested} exceeds model limit {self.training_context}.")
                    if self.args.no_start:
                        raise ChatError(f"Active context is {self.context}. Remove --no-start to reconfigure.")
                    if attempted_start:
                        raise ChatError(f"Requested context {requested}, but server reported {self.context}.")
                    status(f"Reconfiguring max context to {requested}; restarting NPU server...")
                    self.start_server()
                    attempted_start = True
                    continue
                return
            if code != 503:
                raise ChatError(f"Health endpoint error ({code}): {result}")
            if time.monotonic() >= deadline:
                raise ChatError("Model loading timed out after 330 seconds; inspect logs/native-server.log.")
            if not waiting:
                status("Waiting for model load to complete...")
                waiting = True
            time.sleep(0.5)

    def generate(self, messages) -> str:
        payload = {
            "messages": messages,
            "max_tokens": self.args.tokens,
            "temperature": self.args.temperature,
            "seed": self.args.seed,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if self.args.temperature > 0.0 and self.args.top_k != 1:
            payload["top_p"] = self.args.top_p
            payload["top_k"] = self.args.top_k
            payload["min_p"] = self.args.min_p
            chain = []
            if self.args.top_k > 0:
                chain.append("top_k")
            if self.args.top_p < 1.0:
                chain.append("top_p")
            if self.args.min_p > 0.0:
                chain.append("min_p")
            chain.append("temperature")
            payload["samplers"] = chain
        else:
            payload["samplers"] = ["temperature"]

        connection = self.connection()
        began = time.monotonic()
        pieces, timings, usage = [], {}, {}
        finish_reason = None
        done = False
        response = None
        try:
            connection.request(
                "POST",
                "/v1/chat/completions",
                json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                {"Content-Type": "application/json", "Accept": "text/event-stream"},
            )
            response = connection.getresponse()
            if response.status != 200:
                body = response.read().decode("utf-8", errors="replace")
                try:
                    error = json.loads(body).get("error", body)
                    body = error.get("message", str(error)) if isinstance(error, dict) else str(error)
                except json.JSONDecodeError:
                    pass
                raise ChatError(f"Generation API error ({response.status}): {body}")
            if "text/event-stream" not in response.getheader("Content-Type", ""):
                raise ChatError("Server did not return a streaming SSE response.")
            for event in sse_events(response):
                if event == "[DONE]":
                    done = True
                    break
                data = json.loads(event)
                if "error" in data:
                    raise ChatError(f"Stream error: {data['error']}")
                timings = data.get("timings") or timings
                usage = data.get("usage") or usage
                for choice in data.get("choices", []):
                    content = choice.get("delta", {}).get("content") or ""
                    if content:
                        print(content, end="", flush=True)
                        pieces.append(content)
                    finish_reason = choice.get("finish_reason") or finish_reason
            if not done or finish_reason is None:
                raise ChatError("Generation stream disconnected unexpectedly.")
        finally:
            if response is not None:
                response.close()
            connection.close()
            print(flush=True)

        elapsed = time.monotonic() - began
        if not self.args.no_stats:
            details = []
            count = usage.get("completion_tokens", timings.get("predicted_n"))
            if count is not None:
                details.append(f"generated {count} tok")
            rate = timings.get("predicted_per_second")
            if rate is not None:
                details.append(f"decode {rate:.2f} tok/s")
            prompt_rate = timings.get("prompt_per_second")
            if prompt_rate is not None:
                prompt_n = timings.get("prompt_n")
                cache_n = timings.get("cache_n") or 0
                if prompt_n is not None and cache_n > 0:
                    details.append(f"prefill {prompt_rate:.2f} tok/s ({prompt_n} new, {cache_n} cached)")
                elif prompt_n is not None:
                    details.append(f"prefill {prompt_rate:.2f} tok/s ({prompt_n} tok)")
                else:
                    details.append(f"prefill {prompt_rate:.2f} tok/s")
            details.append(f"wall {elapsed:.2f}s")
            status("[" + " | ".join(details) + "]")
        if finish_reason == "length":
            status(f"[Reached max tokens ({self.args.tokens}); adjust with --tokens or /tokens]")
        return "".join(pieces)


def sse_events(response):
    fields = []
    while line := response.readline():
        line = line.decode("utf-8").rstrip("\r\n")
        if not line:
            if fields:
                yield "\n".join(fields)
                fields.clear()
        elif line.startswith("data:"):
            fields.append(line[5:].removeprefix(" "))


def interactive(api: BoardAPI, args) -> int:
    try:
        import readline  # noqa: F401
    except ImportError:
        pass
    base = [{"role": "system", "content": args.system}] if args.system else []
    history = list(base)
    ctx_info = f" / context {api.context}" if api.context else ""
    status(f"\n{api.model_label} on Hexagon v68 — type /help for commands, /exit to quit.")
    status(f"max_tokens={args.tokens} / {sampler_summary(args)}{ctx_info}")
    while True:
        try:
            prompt = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not prompt:
            continue
        if prompt in ("/exit", "/quit"):
            return 0
        if prompt in ("/new", "/clear"):
            history = list(base)
            status("Conversation history cleared.")
            continue
        if prompt == "/help":
            status(HELP)
            continue
        if prompt in ("/context", "/ctx", "/tokens", "/temperature", "/temp", "/top-p", "/top-k", "/min-p", "/seed"):
            try:
                code, props = api.get_json("/props")
                if code == 200:
                    api.context = props.get("default_generation_settings", {}).get("n_ctx")
                status(f"context={api.context} / max_tokens={args.tokens} / {sampler_summary(args)}")
            except (ChatError, OSError, EOFError, http.client.HTTPException, ValueError) as exc:
                status(f"Context check error: {exc}")
            continue
        if prompt.startswith(("/context ", "/ctx ")):
            previous = args.ctx_size
            try:
                args.ctx_size = context_size(prompt.split(maxsplit=1)[1])
                api.ensure_ready()
                status(f"context={api.context} tokens (conversation history retained).")
            except (ChatError, OSError, EOFError, http.client.HTTPException, ValueError, argparse.ArgumentTypeError) as exc:
                args.ctx_size = previous
                status(f"Context update error: {exc}")
            continue
        if prompt.startswith(("/tokens ", "/temperature ", "/temp ", "/top-p ", "/top-k ", "/min-p ", "/seed ")):
            command, value = prompt.split(maxsplit=1)
            try:
                if command == "/tokens":
                    args.tokens = positive_int(value)
                elif command in ("/temperature", "/temp"):
                    args.temperature = temperature_value(value)
                elif command == "/top-p":
                    args.top_p = top_p_value(value)
                elif command == "/top-k":
                    args.top_k = nonneg_int(value)
                elif command == "/min-p":
                    args.min_p = min_p_value(value)
                elif command == "/seed":
                    args.seed = nonneg_int(value)
                status(f"max_tokens={args.tokens} / {sampler_summary(args)}")
            except (ValueError, argparse.ArgumentTypeError) as exc:
                status(f"Configuration error: {exc}")
            continue
        if prompt == "/paste":
            status("Enter multi-line text. Type /send on its own line to submit, or Ctrl+C to cancel.")
            lines = []
            try:
                while (line := input()) != "/send":
                    lines.append(line)
            except KeyboardInterrupt:
                status("\nInput cancelled.")
                continue
            except EOFError:
                return 0
            prompt = "\n".join(lines)
            if not prompt.strip():
                continue
        elif prompt.startswith("/"):
            status("Unknown command. Type /help for available commands.")
            continue
        print("Bonsai> ", end="", flush=True)
        try:
            candidate = history + [{"role": "user", "content": prompt}]
            answer = api.generate(candidate)
        except KeyboardInterrupt:
            status("Generation cancelled; turn not added to history.")
            continue
        except (ChatError, OSError, EOFError, http.client.HTTPException, ValueError) as exc:
            status(f"Error: {exc}")
            continue
        history = candidate + [{"role": "assistant", "content": answer}]


def main() -> int:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        prog="bonsai",
        description="Ternary Bonsai 2 inference on Qualcomm QCS6490 Hexagon v68 (interactive or single-prompt).",
    )
    parser.add_argument("text", nargs="?", help="Single prompt string (omit for interactive chat)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("-p", "--prompt", help="Single prompt string")
    group.add_argument("-f", "--prompt-file", type=Path, help="Read prompt from UTF-8 file ('-' for stdin)")
    parser.add_argument("-n", "--tokens", type=positive_int, default=1024, help="Max generated tokens (default: 1024)")
    parser.add_argument(
        "-c", "--context", "--ctx-size", dest="ctx_size", type=context_size,
        help="Max context length (rounded up to multiple of 256; restarts server if changed)",
    )
    parser.add_argument("-t", "--temperature", type=temperature_value, default=0.7, help="Sampling temperature (0 = DSP greedy; default: 0.7)")
    parser.add_argument("--top-p", type=top_p_value, default=0.95, help="Top-p nucleus threshold (default: 0.95)")
    parser.add_argument("--top-k", type=nonneg_int, default=40, help="Top-k candidate limit (default: 40)")
    parser.add_argument("--min-p", type=min_p_value, default=0.05, help="Min-p probability threshold (default: 0.05)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed (default: 42)")
    system_group = parser.add_mutually_exclusive_group()
    system_group.add_argument("--system", help="Explicit system prompt (none added by default)")
    system_group.add_argument("--no-system", action="store_true", help="Do not add a system prompt (default)")
    parser.add_argument("--local", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--port", type=positive_int, default=int(os.environ.get("BONSAI_PORT", "8093")), help="Local HTTP server port")
    parser.add_argument("--no-start", action="store_true", help="Do not auto-start the NPU server if stopped")
    parser.add_argument("--model", type=str.upper, choices=MODEL_CHOICES, default="2B", help="Model size from catalog")
    parser.add_argument("--no-stats", action="store_true", help="Suppress throughput summary line")
    parser.add_argument("--timeout", type=positive_int, default=600, help="HTTP read timeout in seconds")
    args = parser.parse_args()

    if args.text is not None and (args.prompt is not None or args.prompt_file is not None):
        parser.error("Specify the prompt only once (positional, -p, or -f)")
    prompt = args.text if args.text is not None else args.prompt
    try:
        if args.prompt_file is not None:
            prompt = sys.stdin.read() if str(args.prompt_file) == "-" else args.prompt_file.read_text(encoding="utf-8-sig")
        if prompt is not None and not prompt.strip():
            parser.error("Prompt must not be empty")
        with BoardAPI(args) as api:
            api.ensure_ready()
            if prompt is None:
                return interactive(api, args)
            messages = [{"role": "system", "content": args.system}] if args.system else []
            api.generate(messages + [{"role": "user", "content": prompt}])
            return 0
    except KeyboardInterrupt:
        status("Interrupted.")
        return 130
    except (ChatError, OSError, EOFError, http.client.HTTPException, ValueError) as exc:
        status(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
