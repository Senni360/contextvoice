"""Precache a pinned phoneme checkpoint on D: without importing torch."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from contextvoice.config import MODELS_DIR, RUNS_DIR
from contextvoice.phonetics.engine import DEFAULT_MODEL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default="2c733782da5604684829819a5eb744c193fe9398")
    parser.add_argument("--output", type=Path, default=RUNS_DIR / "phonetics-real")
    args = parser.parse_args()
    from huggingface_hub import HfApi, snapshot_download

    args.output.mkdir(parents=True, exist_ok=True)
    state_path = args.output / "download.json"
    begun = time.perf_counter()
    state = {"model": args.model, "revision": args.revision, "status": "downloading"}

    def save():
        state["elapsed_s"] = time.perf_counter() - begun
        temporary = state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
        temporary.replace(state_path)

    save()
    try:
        info = HfApi().model_info(args.model, revision=args.revision, files_metadata=True)
        files = [
            f for f in info.siblings if f.rfilename.endswith((".json", ".bin", ".safetensors"))
        ]
        state.update(revision=info.sha, expected_bytes=sum(f.size or 0 for f in files))
        save()
        path = snapshot_download(
            args.model,
            revision=info.sha,
            cache_dir=str(MODELS_DIR / "phonetics"),
            allow_patterns=[f.rfilename for f in files],
            max_workers=2,
        )
        state.update(status="complete", snapshot_path=path)
        state["files"] = {f.rfilename: (Path(path) / f.rfilename).stat().st_size for f in files}
        save()
        print(json.dumps(state, indent=2))
    except Exception as exc:  # noqa: BLE001 -- sanitize upstream errors before recording
        # Record only exception class: upstream exception text can contain credentials/URLs.
        state.update(status="failed", error_type=type(exc).__name__)
        save()
        print(json.dumps(state, indent=2))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
