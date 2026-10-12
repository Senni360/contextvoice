"""Cache genuine CT2 beam alternatives, without accessing reference labels."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from contextvoice.decoder.ct2_adapter import CTranslate2NBestAdapter
from contextvoice.types import as_mono16k


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test"])
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(Path("D:/contextvoice-data").resolve()):
        parser.error("output must live under D:/contextvoice-data")
    import soundfile as sf

    engine = CTranslate2NBestAdapter(cpu_threads=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.output.exists():
        done = {
            json.loads(line)["id"] for line in args.output.read_text(encoding="utf-8").splitlines()
        }
    selected = [
        json.loads(line) for line in args.manifest.read_text(encoding="utf-8-sig").splitlines()
    ]
    selected = [row for row in selected if not args.split or row.get("split") == args.split][
        : args.limit
    ]
    try:
        for row in selected:
            if row["id"] in done:
                continue
            path = args.manifest.parent / row["audio"]
            try:
                audio, rate = sf.read(path, dtype="float32")
                transcript = engine.transcribe(as_mono16k(audio, rate))
                record = {
                    "id": row["id"],
                    "transcript": asdict(transcript),
                    "audio_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "audio_path": str(path.resolve()),
                    "status": "ok",
                }
                print(
                    json.dumps(
                        {
                            "id": row["id"],
                            "nbest": len(transcript.nbest),
                            "latency_ms": transcript.latency_ms,
                        }
                    ),
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001 -- report safe failure category.
                record = {"id": row["id"], "status": "failed", "error": type(exc).__name__}
            with args.output.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
