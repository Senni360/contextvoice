"""Publish the cached AMI pool and a consumer-ready manifest pointer."""

import argparse
from pathlib import Path

from contextvoice.data.ami_pool import build_ami_pool, build_positive_groups, positive_subset
from contextvoice.data.public import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path("D:/contextvoice-data")
    parser.add_argument("--output", type=Path, default=base / "datasets/s2-ami-pool")
    parser.add_argument("--parquet", type=Path, action="append")
    parser.add_argument(
        "--positive-from", type=Path, help="Publish only positives from an existing pool"
    )
    parser.add_argument(
        "--group-from", type=Path, help="Expand a positive-only pool with short-turn groups"
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=base / "datasets/_tech_secondary_sources/ami_public_manual_1.6.2.zip",
    )
    parser.add_argument("--exposed-manifest", type=Path, action="append")
    parser.add_argument(
        "--limit", type=int, help="Optional first subset; default publishes every eligible row"
    )
    parser.add_argument("--ready", type=Path, default=base / "runs/s2-ami-pool/READY.json")
    args = parser.parse_args()
    parquets = args.parquet or sorted(
        (base / "datasets/_public_sources").glob("ami-ihm-test-*.parquet")
    )
    exposed = args.exposed_manifest or [
        base / f"datasets/{name}/manifest.jsonl"
        for name in ("ami-technical-test", "s2-tech-secondary")
    ]
    if args.group_from:
        provenance = build_positive_groups(args.output, args.group_from, parquets, args.annotations)
    elif args.positive_from:
        provenance = positive_subset(args.output, args.positive_from)
    else:
        provenance = build_ami_pool(
            args.output, parquets, args.annotations, limit=args.limit, exposed_manifests=exposed
        )
    result = {
        key: provenance[key]
        for key in (
            "clips",
            "splits",
            "speakers",
            "target_occurrences",
            "audio_seconds",
            "manifest_sha256",
            "clips_with_targets",
            "clips_with_rare_targets",
            "rare_target_occurrences",
            "family_counts",
            "family_splits",
            "evidence_role",
            "split_policy",
            "asr_quality",
            "error_policy",
            "spend_usd",
            "clips_with_exposed_audio",
        )
    }
    result.update(
        ready=True,
        dataset_root=str(args.output.resolve()),
        manifest=str(args.output.resolve() / "manifest.jsonl"),
        records=str(args.output.resolve() / "records.jsonl"),
        vocabulary=str(args.output.resolve() / "vocabulary.json"),
        mining_order=str(args.output.resolve() / "mining_order.json"),
    )
    for key in (
        "supplemental_groups",
        "group_types",
        "unique_group_anchors",
        "source_overlap_policy",
    ):
        if key in provenance:
            result[key] = provenance[key]
    result["positive_clips"] = provenance["clips_with_targets"]
    write_json(args.ready, result)
    print(
        f"READY: {args.ready} ({provenance['clips']} real-human clips, "
        f"{provenance['clips_with_rare_targets']} rare-term candidates)",
        flush=True,
    )


if __name__ == "__main__":
    main()
