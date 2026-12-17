# SPDX-License-Identifier: Apache-2.0
"""Tokenizer and interrupt-safe local subprocess transport for the q6-native Hexagon runtime."""
import concurrent.futures
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
from tokenizers import Tokenizer
from jinja2 import Environment, StrictUndefined
from jinja2.ext import Extension

ROOT = Path(__file__).resolve().parents[1]


class GenerationBlock(Extension):
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


class Session:
    def __init__(self, a):
        self.process = None
        self.input = None
        self.output = None
        self.executor = None
        self.pending = None
        self.closed = False
        self.cached_ids = []
        self.plan_ids = None
        try:
            cmd = [
                "bash",
                str(ROOT / getattr(a, "runner", "scripts/run-local.sh")),
                "--model",
                str(a.model),
                "--context",
                str(a.context),
                "--batch",
                str(a.batch),
                "--kv-type",
                getattr(a, "kv_type", "f16"),
                "--numerics",
                getattr(a, "numerics", "ggml"),
                "--temperature",
                str(getattr(a, "temperature", 0.3)),
                "--top-k",
                str(getattr(a, "top_k", 0)),
                "--top-p",
                str(getattr(a, "top_p", 1.0)),
                "--min-p",
                str(getattr(a, "min_p", 0.15)),
                "--seed",
                str(getattr(a, "seed", 42)),
            ]
            # Keep terminal Ctrl+C owned by the Python frontend so an in-flight
            # DSP RPC completes cleanly before resetting state.
            self.process = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
                cwd=ROOT,
                start_new_session=True,
            )
            self.input = self.process.stdin
            self.output = self.process.stdout
            ready = self.read()
            if not ready.get("ready"):
                raise RuntimeError("runtime not ready")
            self.ready = ready
            self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="lfm-io")
            print(
                f"{ready['backend']} / VTCM {ready['vtcm_bytes']:,} bytes / context {ready['context']}",
                file=sys.stderr,
                flush=True,
            )
        except BaseException:
            self.close()
            raise

    def read(self):
        line = self.output.readline()
        if not line:
            raise RuntimeError("runtime terminated; see stderr")
        return json.loads(line)

    def _request(self, line: str):
        self.input.write(line + "\n")
        self.input.flush()
        record = self.read()
        parts = line.split()
        op = parts[0]
        if op == "reset" and record.get("reset"):
            self.cached_ids = []
            self.plan_ids = None
        elif op == "plan_begin" and record.get("plan_started"):
            self.plan_ids = list(map(int, parts[2:]))
        elif op == "plan_next" and record.get("plan_done"):
            added = self.plan_ids
            if added is not None and self.cached_ids is not None and record.get("position") == len(self.cached_ids) + len(added):
                self.cached_ids.extend(added)
            else:
                self.cached_ids = None
            self.plan_ids = None
        elif op in ("prefill", "step", "generate"):
            added = (
                list(map(int, parts[2:]))
                if op == "prefill"
                else [int(parts[1])]
                if op == "step"
                else record["generated_ids"]
            )
            if self.cached_ids is not None and record.get("position") == len(self.cached_ids) + len(added):
                self.cached_ids.extend(added)
            else:
                self.cached_ids = None
        return record

    def _dispatch(self, future, line: str):
        if not future.set_running_or_notify_cancel():
            return
        try:
            result = self._request(line)
        except BaseException as exc:
            future.set_exception(exc)
        else:
            future.set_result(result)

    def call(self, line: str):
        if self.closed:
            raise RuntimeError("runtime is closed")
        if self.pending is not None:
            raise RuntimeError("Recover the in-flight request before issuing another command")
        future = concurrent.futures.Future()
        self.pending = future
        try:
            try:
                self.executor.submit(self._dispatch, future, line)
            except BaseException:
                future.cancel()
                raise
            return future.result()
        finally:
            if future.done():
                self.pending = None

    def sync_sampler(self, a):
        return self.call(f"sampler {a.temperature} {a.top_k} {a.top_p} {a.min_p} {a.seed}")

    def recover(self):
        if self.pending is not None:
            try:
                self.pending.result(timeout=30)
            except concurrent.futures.CancelledError:
                pass
            finally:
                if self.pending is not None and self.pending.done():
                    self.pending = None
        return self.call("reset")

    def close(self):
        if self.closed:
            return
        self.closed = True
        previous = None
        if threading.current_thread() is threading.main_thread():
            previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            if self.input is not None:
                try:
                    self.input.write("quit\n")
                    self.input.flush()
                except (OSError, ValueError):
                    pass
            if self.process is not None:
                try:
                    self.process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(self.process.pid, signal.SIGTERM)
                    try:
                        self.process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(self.process.pid, signal.SIGKILL)
                        self.process.wait(timeout=5)
                finally:
                    if self.input is not None:
                        self.input.close()
                    if self.output is not None:
                        self.output.close()
            if self.executor is not None:
                self.executor.shutdown(wait=True, cancel_futures=True)
        finally:
            if previous is not None:
                signal.signal(signal.SIGINT, previous)


def load_tokenizer():
    assets = Path(os.environ.get("LFM_TOKENIZER_DIR", ROOT.parents[1] / "models/cache/lfm3-tokenizer-v1"))
    tokenizer = Tokenizer.from_file(str(assets / "tokenizer.json"))
    config = json.loads((assets / "tokenizer_config.json").read_text(encoding="utf-8"))
    env = Environment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True, extensions=[GenerationBlock])

    def raise_exception(s):
        raise ValueError(s)

    env.globals["raise_exception"] = raise_exception
    template = env.from_string((assets / "chat_template.jinja").read_text(encoding="utf-8"))
    return tokenizer, config, template


def encode_messages(tokenizer, config, template, messages, thinking):
    normalized = [dict(message, tool_calls=message.get("tool_calls")) for message in messages]
    text = template.render(
        messages=normalized,
        add_generation_prompt=True,
        bos_token=config["bos_token"],
        eos_token=config["eos_token"],
        enable_thinking=thinking,
        tools=None,
    )
    return tokenizer.encode(text, add_special_tokens=False).ids
