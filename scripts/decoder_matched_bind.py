"""Bind unchanged DEV scalars to hardened source only after exact inventory equivalence."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from decoder_controls_protocol import load_pairs, restore_config
from decoder_matched_protocol import fingerprint, write

from contextvoice.decoder.controls_cache import canonical_digest, file_digest
from contextvoice.decoder.matched import common_candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-frozen", type=Path, required=True)
    parser.add_argument("--report", type=Path, action="append", required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.frozen, args.audit):
        if (
            not path.resolve().is_relative_to(Path("D:/contextvoice-data").resolve())
            or path.exists()
        ):
            parser.error("new binding/audit paths must be on D: and cannot overwrite evidence")
    parent = json.loads(args.parent_frozen.read_text(encoding="utf-8"))
    config = restore_config(parent["config"])
    verified, differences = [], []
    for path in args.report:
        report = json.loads(path.read_text(encoding="utf-8"))
        if (
            report["frozen_sha256"] != file_digest(args.parent_frozen)
            or report["state"] != "complete"
        ):
            parser.error("binding requires complete reports from the exact parent freeze")
        by_id = {r["id"]: r for r in report["rows"]}
        prepared = load_pairs(Path(report["manifest"]), Path(report["pairs"]), report["split"])
        for label, _, transcript, _, context in prepared:
            inventory = asdict(common_candidates(transcript, context, config))["spans"]
            previous = by_id[label["id"]]["common_inventory"]
            if canonical_digest(inventory) != canonical_digest(previous):
                differences.append({"report": str(path), "id": label["id"]})
        verified.append({"report": str(path), "sha256": file_digest(path), "rows": len(prepared)})
    audit = {
        "label": "label-independent pre-filter inventory equivalence after alias-form guard hardening",
        "reports": verified,
        "verified_rows": sum(r["rows"] for r in verified),
        "differences": differences,
        "model_calls": 0,
        "thresholds_changed": False,
    }
    write(args.audit, audit)
    if differences:
        print(json.dumps(audit, indent=2))
        return 1
    binding = {
        **parent,
        "code_sha256": fingerprint(),
        "parent_frozen": str(args.parent_frozen),
        "parent_frozen_sha256": file_digest(args.parent_frozen),
        "source_binding_at_utc": datetime.now(UTC).isoformat(),
        "source_binding_reason": "default/alternate-form ambiguous alias safety hardening; no scalar/selection change",
        "inventory_equivalence_audit": str(args.audit),
        "inventory_equivalence_sha256": file_digest(args.audit),
    }
    write(args.frozen, binding)
    print(
        json.dumps(
            {**audit, "frozen": str(args.frozen), "frozen_sha256": file_digest(args.frozen)},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
