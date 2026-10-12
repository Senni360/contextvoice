"""Snapshot non-pilot coding DEV64 plus all original 46 DEV control negatives."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from decoder_controls_protocol import load_pairs
from decoder_evaluate import load_context

from contextvoice.decoder.controls_cache import file_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "coding-manifest",
        "coding-pairs",
        "controls-manifest",
        "controls-pairs",
        "context-catalog",
        "output-dir",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if not args.output_dir.resolve().is_relative_to(Path("D:/contextvoice-data").resolve()):
        parser.error("cohort artifacts must stay under D:/contextvoice-data")
    if args.output_dir.exists():
        parser.error("refusing to overwrite a cohort snapshot")
    coding = load_pairs(args.coding_manifest, args.coding_pairs, "dev")
    controls = load_pairs(args.controls_manifest, args.controls_pairs, "dev")
    negatives = [p for p in controls if not p[0].get("target_terms")]
    if len(coding) != 64 or len(negatives) != 46:
        parser.error("the assigned cohort requires all DEV64 plus original DEV46 negatives")
    contexts = args.output_dir / "contexts"
    contexts.mkdir(parents=True)
    labels, pairs, provenance = [], [], []
    for name, source_manifest, selected in (
        ("coding", args.coding_manifest, coding),
        ("controls", args.controls_manifest, negatives),
    ):
        for label, record, _, _, _ in selected:
            context_id = label["context_id"]
            source_context = source_manifest.parent / "contexts" / (context_id + ".json")
            target_context = contexts / (name + "-" + context_id + ".json")
            target_context.write_bytes(source_context.read_bytes())
            labels.append(
                {
                    **label,
                    "audio": str((source_manifest.parent / label["audio"]).resolve()),
                    "context_id": name + "-" + context_id,
                }
            )
            pairs.append(record)
        provenance.append(
            {
                "kind": name,
                "manifest": str(source_manifest),
                "manifest_sha256": file_digest(source_manifest),
                "rows": len(selected),
            }
        )
    # The independent whole-corpus context catalog is registered before TEST;
    # references/predictions are never read to decide which contexts to allow.
    for source_context in sorted(args.context_catalog.glob("*.json")):
        load_context(args.context_catalog.parent, source_context.stem)
        (contexts / ("coding-" + source_context.name)).write_bytes(source_context.read_bytes())
    if len({r["id"] for r in labels}) != len(labels):
        parser.error("coding and negative-control IDs overlap")
    manifest, normalized = args.output_dir / "manifest.jsonl", args.output_dir / "pairs.jsonl"
    for path, rows in ((manifest, labels), (normalized, pairs)):
        path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
        )
    report = {
        "protocol": "nonpilot-coding-DEV64-plus-original-control-DEV46-negatives",
        "split": "dev",
        "rows": len(labels),
        "positive": len(coding),
        "negative": len(negatives),
        "manifest_sha256": file_digest(manifest),
        "pairs_sha256": file_digest(normalized),
        "sources": provenance,
        "context_sha256": {p.name: file_digest(p) for p in sorted(contexts.glob("*.json"))},
        "label_role": "DEV cohort selection/scoring only; original independent acoustic inputs untouched",
    }
    (args.output_dir / "cohort.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("sources", "context_sha256")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
