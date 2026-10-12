"""Import complete independent timed-ASR/phone pairs from baseline StageCache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from decoder_evaluate import read_jsonl

from contextvoice.decoder.controls_cache import file_digest, import_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("D:/contextvoice-data/cache/baselines"))
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(Path("D:/contextvoice-data").resolve()):
        parser.error("output must live under D:/contextvoice-data")
    if args.output.exists():
        parser.error("refusing to overwrite imported acoustic evidence")
    selected = [r for r in read_jsonl(args.manifest) if r.get("split") == args.split]
    source = [r for r in read_jsonl(args.records) if r.get("split") == args.split]
    by_id = {r["id"]: r for r in source}
    if len(by_id) != len(source) or len({r["id"] for r in selected}) != len(selected):
        parser.error("duplicate IDs in acoustic source or manifest")
    pairs, failures = [], []
    for label in selected:
        try:
            pair = import_pair(
                by_id[label["id"]], args.manifest.parent / label["audio"], args.cache
            )
            pair["split"] = args.split
            pairs.append(pair)
        except Exception as exc:  # noqa: BLE001 -- redact untrusted/provider error contents.
            failures.append({"id": label["id"], "error": type(exc).__name__})
    report = {
        "schema": 1,
        "split": args.split,
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": file_digest(args.manifest),
        "records": str(args.records.resolve()),
        "records_sha256": file_digest(args.records),
        "attempted": len(selected),
        "succeeded": len(pairs),
        "state": "complete" if selected and not failures else "incomplete",
        "failures": failures,
        "label": "recorded native timed ASR and independently recognized phones; no inference",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not failures and pairs:
        args.output.write_text(
            "".join(json.dumps(p, ensure_ascii=False, allow_nan=False) + "\n" for p in pairs),
            encoding="utf-8",
        )
    args.output.with_suffix(".audit.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0 if report["state"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
