"""Audit frozen-identity acoustic cache coverage without inference or label selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from decoder_evaluate import read_jsonl

from contextvoice.decoder.controls_cache import canonical_digest, file_digest, read_stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("D:/contextvoice-data/cache/baselines"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(Path("D:/contextvoice-data").resolve()):
        parser.error("output must live under D:/contextvoice-data")
    if args.output.exists():
        parser.error("refusing to overwrite coverage evidence")
    frozen = json.loads(args.frozen.read_text(encoding="utf-8"))
    available = {"asr": {}, "phones": {}}
    invalid = []
    for stage, matching in available.items():
        for path in sorted((args.cache / stage).glob("*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                inputs = raw["key_inputs"]
                if inputs.get("context") is not None:
                    continue
                if canonical_digest(inputs["identity"]) not in frozen["identities"][stage]:
                    continue
                raw = read_stage(path, stage, inputs["audio_sha256"])
                sha = raw["key_inputs"]["audio_sha256"]
                if sha in matching:
                    raise ValueError("duplicate matching frozen-identity audio cache")
                matching[sha] = str(path.resolve())
            except Exception as exc:  # noqa: BLE001 -- safe invalid-cache categories.
                invalid.append({"path": str(path), "error": type(exc).__name__})
    rows = []
    for row in read_jsonl(args.manifest):
        sha = file_digest(args.manifest.parent / row["audio"])
        rows.append(
            {
                "id": row["id"],
                "split": row.get("split"),
                "audio_sha256": sha,
                **{stage: available[stage].get(sha) for stage in available},
            }
        )
    report = {
        "manifest": str(args.manifest),
        "manifest_sha256": file_digest(args.manifest),
        "frozen_sha256": file_digest(args.frozen),
        "label": "coverage only, frozen acoustic identities; no models or reference-based selection",
        "rows": rows,
        "invalid_caches": invalid,
        "summary": {
            split: {
                "rows": len(subset),
                "asr": sum(bool(r["asr"]) for r in subset),
                "phones": sum(bool(r["phones"]) for r in subset),
                "paired": sum(bool(r["asr"] and r["phones"]) for r in subset),
            }
            for split, subset in [
                ("all", rows),
                *[
                    (s, [r for r in rows if r["split"] == s])
                    for s in sorted({r["split"] for r in rows})
                ],
            ]
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"summary": report["summary"], "invalid_caches": invalid}, indent=2))
    return 1 if invalid else 0


if __name__ == "__main__":
    raise SystemExit(main())
