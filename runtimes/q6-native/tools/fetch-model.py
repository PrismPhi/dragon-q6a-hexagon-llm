#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fetch pinned official GGUF checkpoints, verify SHA256, publish atomically."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
REV = '4b423c332fd97961416f2e8b69467758fd27370d'
MODELS = {
    'qad-q4': ('LFM3-1.7B-QAD-Q4_0.gguf', 1049615680, '43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452'),
    'q8': ('LFM3-1.7B-Q8_0.gguf', 1846238496, '8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6'),
}
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()
def fetch(kind, directory):
    name,size,digest=MODELS[kind]; directory.mkdir(parents=True,exist_ok=True)
    target=directory/name
    if target.exists() and target.stat().st_size==size and sha(target)==digest:
        print('Verified',target,flush=True); return
    partial=target.with_suffix('.gguf.part')
    url=f'https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/{REV}/{name}'
    print('Downloading',name,flush=True)
    h=hashlib.sha256(); count=0; progress=0
    with urllib.request.urlopen(url,timeout=120) as response, partial.open('wb') as f:
        while b:=response.read(8<<20):
            f.write(b);h.update(b);count+=len(b)
            if count-progress>=128<<20: print(f'{count}/{size} bytes',flush=True);progress=count
    if count!=size or h.hexdigest()!=digest: raise RuntimeError('model checksum/size mismatch')
    partial.replace(target)
    print('Verified',target,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',choices=MODELS,default='qad-q4');p.add_argument('--directory',type=Path,default=ROOT/'models')
    a=p.parse_args();fetch(a.model,a.directory)
