"""Fetch only the installed official Whisper turbo checkpoint; no model inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import urllib.request
from pathlib import Path

ROOT = Path("D:/contextvoice-data")
CHECKPOINT = ROOT / "models/whisper-torch/large-v3-turbo.pt"
MAX_BYTES = 2 * 1024**3


def caches():
    for name, suffix in {
        "HF_HOME": "hf",
        "TORCH_HOME": "torch",
        "XDG_CACHE_HOME": "xdg",
        "TIKTOKEN_CACHE_DIR": "tiktoken",
    }.items():
        os.environ[name] = str(ROOT / "cache/trie-turbo" / suffix)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(4 * 1024**2):
            digest.update(chunk)
    return digest.hexdigest()


def manifest():
    caches()
    import whisper

    url = whisper._MODELS["large-v3-turbo"]
    expected = url.split("/")[-2]
    if not url.startswith("https://openaipublic.azureedge.net/main/whisper/models/"):
        raise ValueError("unexpected installed official manifest host")
    return url, expected


def download():
    url, expected = manifest()
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    if CHECKPOINT.exists():
        if sha256(CHECKPOINT) != expected:
            raise ValueError("existing checkpoint SHA mismatch; retained for inspection")
        return {
            "path": str(CHECKPOINT),
            "sha256": expected,
            "bytes": CHECKPOINT.stat().st_size,
            "downloaded": False,
        }
    partial = CHECKPOINT.with_suffix(".partial")
    if shutil.disk_usage(ROOT).free < MAX_BYTES + 1024**3:
        raise ValueError("need at least 3 GiB free on D")
    with urllib.request.urlopen(url, timeout=60) as source, partial.open("wb") as output:
        declared = int(source.headers.get("Content-Length", 0))
        if declared > MAX_BYTES:
            raise ValueError("official checkpoint exceeds authorized 2 GiB download")
        total = 0
        while block := source.read(4 * 1024**2):
            total += len(block)
            if total > MAX_BYTES:
                raise ValueError("download exceeded authorized cap")
            output.write(block)
    if sha256(partial) != expected:
        raise ValueError("download SHA mismatch; partial retained")
    partial.replace(CHECKPOINT)
    return {
        "path": str(CHECKPOINT),
        "sha256": expected,
        "bytes": CHECKPOINT.stat().st_size,
        "downloaded": True,
        "url": url,
    }


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    result = download()
    report = ROOT / "runs/trie-turbo/download.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)
