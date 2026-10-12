"""Freeze manifests/contexts and audio hashes without modifying growing datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

from baselines_harness import d_path, file_digest, load_records, utc_now, write_json


def freeze(source: Path, destination: Path, *, selected_manifest: bytes | None = None) -> dict:
    destination.mkdir(parents=True, exist_ok=False)
    # Read each live manifest once: later appends cannot change this snapshot.
    source_bytes = (source / "manifest.jsonl").read_bytes()
    manifest_bytes = source_bytes if selected_manifest is None else selected_manifest
    (destination / "manifest.jsonl").write_bytes(manifest_bytes)
    rows = [json.loads(line) for line in manifest_bytes.decode().splitlines() if line.strip()]
    assets = {}
    paths = {row["audio"] for row in rows}
    paths.update(f"contexts/{row['context_id']}.json" for row in rows if row["context_id"])
    for relative in sorted(paths):
        src = (source / relative).resolve()
        if not src.is_relative_to(source.resolve()):
            raise ValueError(f"unsafe source path: {relative}")
        dst = destination / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        if relative.startswith("audio/"):
            # Published WAVs are immutable. Hashes detect later modifications.
            os.link(src, dst)
        else:
            shutil.copyfile(src, dst)
        assets[relative] = file_digest(dst)
    for name in (
        "provenance.json",
        "records.jsonl",
        "metadata.jsonl",
        "build.json",
        "audit.json",
        "bindings.jsonl",
        "fingerprints.json",
        "summary.json",
        "context_catalog.json",
        "experiment-policy.json",
        "hint-transport.json",
    ):
        if (source / name).is_file():
            shutil.copyfile(source / name, destination / name)
            assets[name] = file_digest(destination / name)
    records, checksum = load_records(destination / "manifest.jsonl")
    result = {
        "frozen_at": utc_now(),
        "source": str(source.resolve()),
        "manifest_sha256": checksum,
        "source_manifest_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "records": len(records),
        "splits": dict(Counter(row.split for row in records)),
        "asset_sha256": assets,
        "audio_storage": "same-volume hardlinks; verify hashes before reuse",
    }
    write_json(destination / "freeze.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = d_path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    for source in args.source:
        result = freeze(source, root / source.name)
        print(json.dumps({k: v for k, v in result.items() if k != "asset_sha256"}))


if __name__ == "__main__":
    main()
