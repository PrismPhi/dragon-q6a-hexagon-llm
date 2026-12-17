#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Rebuild the local tokenizer data from the pinned GGUF. No model files are embedded."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

# LFM2 BPE segmentation used in the official QAD-Q4_0 GGUF.
PATTERN = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
FORMATS = {0:"B", 1:"b", 2:"H", 3:"h", 4:"I", 5:"i", 6:"f", 7:"?", 10:"Q", 11:"q", 12:"d"}

def number(stream, fmt):
    return struct.unpack("<" + fmt, stream.read(struct.calcsize("<" + fmt)))[0]

def value(stream, kind):
    if kind == 8:
        return stream.read(number(stream, "Q")).decode("utf-8")
    if kind == 9:
        inner, count = number(stream, "I"), number(stream, "Q")
        return [value(stream, inner) for _ in range(count)]
    return number(stream, FORMATS[kind])

def metadata(path):
    with path.open("rb") as f:
        if f.read(4) != b"GGUF" or number(f, "I") != 3:
            raise ValueError("Expected GGUF v3")
        number(f, "Q")
        result = {}
        for _ in range(number(f, "Q")):
            name = value(f, 8)
            item = value(f, number(f, "I"))
            if name.startswith("tokenizer."):
                result[name] = item
        return result

def rebuild(source, destination):
    m = metadata(source)
    words = m["tokenizer.ggml.tokens"]
    types = m["tokenizer.ggml.token_type"]
    if m["tokenizer.ggml.pre"] != "lfm2" or len(words) != 128000:
        raise ValueError("Unexpected tokenizer profile")
    # The official tokenizer also exposes the two reasoning delimiters as regular tokens.
    ordinary = {124901, 124902, 124905, 124906, *range(125017, 125029)}
    added = [dict(id=i, content=words[i], single_word=False, lstrip=False, rstrip=False,
                  normalized=False, special=i not in ordinary)
             for i in range(124893, 125033)]
    assert all(types[i] == 5 for i in range(125033, len(words)))
    def byte_level(prefix, trim, regex):
        return dict(type="ByteLevel", add_prefix_space=prefix, trim_offsets=trim, use_regex=regex)
    model = dict(type="BPE", dropout=None, unk_token=None, continuing_subword_prefix=None,
                 end_of_word_suffix=None, fuse_unk=False, byte_fallback=False, ignore_merges=True,
                 vocab={w:i for i,w in enumerate(words[:124893])},
                 merges=[s.split(" ") for s in m["tokenizer.ggml.merges"]])
    tok = dict(version="1.0", truncation=None, padding=None, added_tokens=added, normalizer=None,
               pre_tokenizer=dict(type="Sequence", pretokenizers=[
                   dict(type="Split", pattern=dict(Regex=PATTERN), behavior="Isolated", invert=False),
                   byte_level(False, True, False)]), post_processor=byte_level(True, False, True),
               decoder=byte_level(True, True, True), model=model)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "tokenizer.json").write_text(json.dumps(tok, ensure_ascii=False), encoding="utf-8")
    cfg = {k:words[m["tokenizer.ggml." + k + "_id"]] for k in ("bos_token", "eos_token")}
    (destination / "tokenizer_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (destination / "chat_template.jinja").write_text(m["tokenizer.chat_template"], encoding="utf-8")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gguf", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    with a.gguf.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != "43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452":
            raise SystemExit("Unsupported GGUF digest")
    rebuild(a.gguf, a.output)

