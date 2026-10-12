"""Publish a complete, hash-validated unhinted ASR/phone cache handoff; no inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from baselines_harness import (
    SCHEMA,
    d_path,
    digest,
    file_digest,
    load_records,
    phones_from_dict,
    transcript_from_dict,
    utc_now,
    write_json,
)


def publish(report_path: Path, output: Path, expected_identity: Path | None = None):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report["status"] != "complete":
        raise ValueError("acoustic report must be complete")
    if len(report["plan"]["datasets"]) != 1 or len(report["results"]) != 1:
        raise ValueError("handoff requires exactly one complete acoustic cohort")
    dataset = report["plan"]["datasets"][0]
    manifest = Path(dataset["manifest"])
    expected, manifest_sha = load_records(manifest)
    source = Path(report["results"][0]["records"])
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    if len(rows) != len({row["id"] for row in rows}):
        raise ValueError("duplicate acoustic IDs")
    if {row["id"] for row in rows} != {row.id for row in expected}:
        raise ValueError("incomplete acoustic cohort")
    cache_root = Path(report["metadata"]["cache_root"])
    identities, records = {}, []
    expected_contract = (
        json.loads(expected_identity.read_text(encoding="utf-8")) if expected_identity else None
    )
    for row in rows:
        if row["status"] != "ok" or row["asr_context_applied"]:
            raise ValueError("all acoustic rows must succeed with unhinted base")
        audio_sha = file_digest(Path(row["audio"]))
        if audio_sha != row["audio_sha256"]:
            raise ValueError("recording audio SHA256 changed")
        indexed = {"id": row["id"], "audio_sha256": audio_sha, "stages": {}}
        for stage in ("asr", "phones"):
            key = row["stages"][stage]["key"]
            path = cache_root / stage / f"{key}.json"
            envelope = json.loads(path.read_text(encoding="utf-8"))
            inputs = envelope["key_inputs"]
            if (
                envelope["schema"] != SCHEMA
                or digest(inputs) != key
                or envelope["payload_sha256"] != digest(envelope["result"])
                or inputs["audio_sha256"] != audio_sha
                or inputs["context"] is not None
                or inputs["stage"] != stage
            ):
                raise ValueError(f"invalid acoustic envelope: {path}")
            decode = transcript_from_dict if stage == "asr" else phones_from_dict
            decode(envelope["result"])
            if stage == "asr" and envelope["result"] != row["base_transcript"]:
                raise ValueError("base transcript differs from unhinted ASR envelope")
            identity = inputs["identity"]
            identities.setdefault(stage, {})[digest(identity)] = identity
            if expected_contract and identity != expected_contract["identities"][stage]:
                raise ValueError(f"producer identity changed: {stage}")
            indexed["stages"][stage] = {
                "key": key,
                "path": str(path),
                "file_sha256": file_digest(path),
                "payload_sha256": envelope["payload_sha256"],
                "identity_sha256": digest(identity),
                "created_at": envelope["created_at"],
            }
        records.append(indexed)
    if any(len(items) != 1 for items in identities.values()):
        raise ValueError("producer implementation changed within cohort")
    sidecar = manifest.parent / "metadata.jsonl"
    labels = (
        {
            row["id"]: row
            for row in map(json.loads, sidecar.read_text(encoding="utf-8").splitlines())
        }
        if sidecar.exists()
        else {}
    )
    marker = {
        "status": "complete",
        "created_at": utc_now(),
        "clips": len(rows),
        "manifest": str(manifest),
        "manifest_path": str(manifest),
        "manifest_sha256": manifest_sha,
        "report": str(report_path),
        "report_sha256": file_digest(report_path),
        "source": str(source),
        "source_path": str(source),
        "source_sha256": file_digest(source),
        "source_variant": rows[0]["variant"],
        "identities": identities,
        "produceridentity": identities,
        "cache_paths": {
            stage: [record["stages"][stage]["path"] for record in records]
            for stage in ("asr", "phones")
        },
        "expected_ids": [row.id for row in expected],
        "completed_ids": [row["id"] for row in rows],
        "positive_ids": [
            row["id"] for row in rows if labels.get(row["id"], {}).get("category") == "positive"
        ],
        "negative_ids": [
            row["id"]
            for row in rows
            if labels.get(row["id"], {}).get("category") in {"negative", "near_homophone"}
        ],
        "ordinary_negative_ids": [
            row["id"] for row in rows if labels.get(row["id"], {}).get("category") == "negative"
        ],
        "near_homophone_negative_ids": [
            row["id"]
            for row in rows
            if labels.get(row["id"], {}).get("category") == "near_homophone"
        ],
        "records": records,
        "confidence_field": "prob",
        "audio_sha256_format": "encoded WAV file bytes",
        "reference_role": "scoring-only; cache inputs are audio, model/settings/source identity",
        "cost_usd": 0,
    }
    write_json(output, marker)
    return marker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-identity", type=Path)
    args = parser.parse_args()
    marker = publish(args.report, d_path(args.output), args.expected_identity)
    print(f"Complete acoustic handoff: {marker['clips']} clips, {args.output}")


if __name__ == "__main__":
    main()
