"""Build the small cached AMI fallback and announce its manifest on D:."""

import argparse
from pathlib import Path

from contextvoice.data.public import validate, write_json
from contextvoice.data.tech_secondary import build_tech_secondary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("D:/contextvoice-data/datasets/s2-tech-secondary")
    )
    parser.add_argument("--parquet", type=Path, action="append")
    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path(
            "D:/contextvoice-data/datasets/_tech_secondary_sources/ami_public_manual_1.6.2.zip"
        ),
    )
    parser.add_argument(
        "--exclude-manifest",
        type=Path,
        default=Path("D:/contextvoice-data/datasets/ami-technical-test/manifest.jsonl"),
    )
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--controls-per-split", type=int, default=6)
    parser.add_argument(
        "--ready", type=Path, default=Path("D:/contextvoice-data/runs/s2-tech-data/READY.json")
    )
    args = parser.parse_args()
    parquets = args.parquet or [
        Path(f"D:/contextvoice-data/datasets/_public_sources/ami-ihm-test-{i}.parquet")
        for i in (2, 3)
    ]
    provenance = build_tech_secondary(
        args.output,
        parquets,
        args.annotations,
        limit=args.limit,
        controls_per_split=args.controls_per_split,
        exclude_manifest=args.exclude_manifest,
    )
    result = {
        "ready": True,
        "manifest": str(args.output.resolve() / "manifest.jsonl"),
        "dataset_root": str(args.output.resolve()),
        "validation": validate(args.output),
        "manifest_sha256": provenance["manifest_sha256"],
        "clips": provenance["clips"],
        "splits": provenance["splits"],
        "target_occurrences": provenance["target_occurrences"],
        "audio_seconds": provenance["audio_seconds"],
        "speakers": provenance["speakers"],
        "clips_with_previous_context": provenance["clips_with_previous_context"],
        "evidence_role": provenance["evidence_role"],
        "asr_quality": "unmeasured",
        "split_policy": provenance["split_policy"],
        "spend_usd": 0,
    }
    write_json(args.ready, result)
    print(f"READY: {args.ready} ({provenance['clips']} real-human clips)")


if __name__ == "__main__":
    main()
