"""Retrospectively verify cached sources and add provenance without rebuilding audio.

Dry-run by default. --apply backs up existing sidecars on D: before replacing
only records.jsonl/provenance.json. No downloads, models or original runtime claims.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import tarfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from contextvoice.data.public import (
    conversion_runtime,
    file_hash,
    read_jsonl,
    safe_relative,
    strict_json,
    unique_keys,
    validate,
    write_json,
    write_jsonl,
)

NAMES = (
    "librispeech-test-clean",
    "ami-technical-test",
    "contextasr-english",
    "hearincontext-english",
)


def verify_pcm(payload: bytes, destination: Path) -> None:
    """Check the actual source-derived PCM without writing or replacing audio."""
    data, rate = sf.read(io.BytesIO(payload), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if rate != 16000:
        factor = math.gcd(rate, 16000)
        mono = resample_poly(mono, 16000 // factor, rate // factor)
    encoded = io.BytesIO()
    sf.write(encoded, mono, 16000, format="WAV", subtype="PCM_16")
    encoded.seek(0)
    expected, _ = sf.read(encoded, dtype="int16")
    actual, _ = sf.read(destination, dtype="int16")
    if not np.array_equal(expected, actual):
        raise ValueError("Cached source conversion differs from existing output")


def snapshot(root: Path) -> dict[str, str]:
    paths = [
        root / "manifest.jsonl",
        *sorted((root / "contexts").glob("*.json")),
        *sorted((root / "audio").rglob("*.wav")),
    ]
    return {p.relative_to(root).as_posix(): file_hash(p) for p in paths}


def prepare(root: Path) -> dict:
    counts = validate(root)
    rows = list(read_jsonl(root / "manifest.jsonl"))
    records = list(read_jsonl(root / "records.jsonl"))
    unique_keys((r["id"] for r in records), "record ID")
    if [r["id"] for r in rows] != [r["id"] for r in records]:
        raise ValueError("Sidecar IDs do not align")
    provenance = strict_json((root / "provenance.json").read_text(encoding="utf-8"))
    if file_hash(root / "manifest.jsonl") != provenance["manifest_sha256"]:
        raise ValueError("Existing manifest hash differs from provenance")
    frozen = snapshot(root)
    for row, record in zip(rows, records, strict=True):
        path = safe_relative(row["audio"])
        digest = frozen[path]
        if record.get("output_audio_sha256", digest) != digest:
            raise ValueError("Previously recorded output hash differs")
        if abs(sf.info(root / path).duration - record["duration_seconds"]) > 1 / 16000:
            raise ValueError("Sidecar duration differs from audio")
        record.update(output_audio_sha256=digest)
        record.setdefault("conversion_runtime", None)
        record.setdefault("conversion_seconds", None)
        record["provenance_capture"] = "retrospective cached-source verification"
    return {
        "root": root,
        "rows": rows,
        "records": records,
        "provenance": provenance,
        "snapshot": frozen,
        "counts": counts,
        "source_verified": set(),
    }


def record_source(item, record, payload):
    digest = hashlib.sha256(payload).hexdigest()
    if record.get("source_audio_sha256", digest) != digest:
        raise ValueError("Previously recorded source hash differs")
    record["source_audio_sha256"] = digest
    row = next(r for r in item["rows"] if r["id"] == record["id"])
    if row["audio"] not in item["source_verified"]:
        verify_pcm(payload, item["root"] / row["audio"])
        item["source_verified"].add(row["audio"])


def verify_librispeech(item, cache):
    source = cache / "librispeech-test-clean.tar.gz"
    digest = file_hash(source)
    if digest != item["provenance"]["archive_sha256"]:
        raise ValueError("LibriSpeech source archive hash differs")
    selected = {r["archive_member"]: r for r in item["records"]}
    transcripts = {}
    with tarfile.open(source, "r:gz") as tar:
        for member in tar:
            if member.isfile() and member.name.endswith(".trans.txt"):
                for line in tar.extractfile(member).read().decode("utf-8").splitlines():
                    uid, text = line.split(" ", 1)
                    if uid in transcripts:
                        raise ValueError("Duplicate source transcript ID")
                    transcripts[uid] = text
            if member.name in selected:
                record = selected.pop(member.name)
                record_source(item, record, tar.extractfile(member).read())
                record.update(source_archive=source.name, source_archive_sha256=digest)
    if selected:
        raise ValueError("Missing LibriSpeech source members")
    for row, record in zip(item["rows"], item["records"], strict=True):
        if row["text"] != transcripts[record["upstream_id"]]:
            raise ValueError("LibriSpeech source reference differs")


def verify_ami(item, cache):
    import pyarrow.parquet as pq

    selected = {r["upstream"]["audio_id"]: r for r in item["records"]}
    rows = {r["id"]: r for r in item["rows"]}
    containers = item["provenance"]["parquet_sha256"]
    for name, expected in containers.items():
        source = cache / Path(name).name
        digest = file_hash(source)
        if digest != expected:
            raise ValueError("AMI source parquet hash differs")
        for batch in pq.ParquetFile(source).iter_batches(batch_size=32):
            for upstream in batch.to_pylist():
                record = selected.get(upstream["audio_id"])
                if record is None:
                    continue
                row = rows[record["id"]]
                if (
                    row["text"] != upstream["text"]
                    or row["speaker"] != upstream["speaker_id"]
                    or record["upstream"] != {k: v for k, v in upstream.items() if k != "audio"}
                    or record["source_audio_path"] != upstream["audio"]["path"]
                ):
                    raise ValueError("AMI source metadata differs")
                record_source(item, record, upstream["audio"]["bytes"])
                record.update(source_parquet=source.name, source_parquet_sha256=digest)
                del selected[upstream["audio_id"]]
    if selected:
        raise ValueError("Missing AMI source rows")


def verify_metadata(item, path, key):
    digest = file_hash(path)
    if digest != item["provenance"]["metadata_sha256"]:
        raise ValueError("Cached publisher metadata hash differs")
    selected = {r["upstream"][key]: r for r in item["records"]}
    for upstream in read_jsonl(path):
        if upstream[key] in selected:
            record = selected.pop(upstream[key])
            if record["upstream"] != upstream:
                raise ValueError("Source sidecar differs from publisher metadata")
            record["source_metadata_sha256"] = digest
    if selected:
        raise ValueError("Missing publisher metadata rows")


def verify_contextasr(item, cache):
    verify_metadata(item, cache / "contextasr-english.jsonl", "uniq_id")
    for record in item["records"]:
        record.setdefault("source_audio_sha256", None)
        record.setdefault("source_archive_sha256", None)
        record["source_audio_verification"] = "unavailable: original streamed TAR was not cached"
    families = dict(Counter(r["upstream"]["uniq_id"].split("-")[0] for r in item["records"]))
    count = len(item["records"])
    item["provenance"].setdefault("archive_sha256", None)
    item["provenance"].update(
        source_audio_verification=f"Not retrospectively verified; {count} original source WAVs unavailable",
        observed_id_families=families,
        coverage_policy=f"{count} {','.join(sorted(families))}-family publisher TTS clips; complete entity-list oracle context; narrow shard subset",
    )


def verify_hear(item, cache):
    verify_metadata(item, cache / "hearincontext-test.jsonl", "example_id")
    for record in item["records"]:
        upstream = record["upstream"]
        source = cache / "hearincontext-audio" / safe_relative(upstream["audio"])
        payload = source.read_bytes()
        if hashlib.sha256(payload).hexdigest() != upstream["audio_sha256"]:
            raise ValueError("HearInContext source hash differs from publisher")
        record_source(item, record, payload)


def update(data_root: Path, report_root: Path, *, apply: bool = False) -> dict:
    data_root, report_root = data_root.resolve(), report_root.resolve()
    if report_root.drive.upper() != "D:":
        raise ValueError("Provenance reports/backups must stay on D:")
    cache = data_root / "_public_sources"
    items = [prepare(data_root / name) for name in NAMES]
    for item, verifier in zip(
        items, [verify_librispeech, verify_ami, verify_contextasr, verify_hear], strict=True
    ):
        verifier(item, cache)
        if item["root"].name != "contextasr-english" and (
            len(item["source_verified"]) != item["counts"]["unique_audio"]
        ):
            raise ValueError("Incomplete cached source conversion verification")
    runtime, observed = conversion_runtime(), datetime.now(UTC).isoformat()
    source_documents = {p.name: file_hash(p) for p in cache.glob("*-readme.md")}
    source_documents.update({p.name: file_hash(p) for p in cache.glob("*-LICENSE")})
    report = {
        "observed_at": observed,
        "applied": apply,
        "verification_runtime": runtime,
        "conversion_runtime_policy": "Original conversion runtime/timing unavailable; not reconstructed",
        "datasets": {},
    }
    for item in items:
        root, provenance = item["root"], item["provenance"]
        if snapshot(root) != item["snapshot"]:
            raise ValueError("Dataset changed during verification")
        provenance["retrospective_verification"] = {
            "observed_at": observed,
            "runtime": runtime,
            "output_wavs_hashed": item["counts"]["unique_audio"],
            "source_pcm_verified": len(item["source_verified"]),
            "original_conversion_runtime": "unavailable; no historical version/timing record",
        }
        prefix = "contextasr" if root.name.startswith("contextasr") else "hearincontext"
        if root.name.startswith(("contextasr", "hearincontext")):
            provenance["retained_source_documents_sha256"] = {
                k: v for k, v in source_documents.items() if k.startswith(prefix)
            }
        if root.name.startswith("contextasr") and provenance.get("revision"):
            provenance["license_url"] = (
                "https://huggingface.co/datasets/MrSupW/ContextASR-Bench/blob/"
                + provenance["revision"]
                + "/README.md"
            )
        report["datasets"][root.name] = {
            **item["counts"],
            "source_pcm_verified": len(item["source_verified"]),
            "rows_with_source_audio_hash": sum(
                r["source_audio_sha256"] is not None for r in item["records"]
            ),
            "output_wavs_hashed": item["counts"]["unique_audio"],
            "manifest_sha256": item["snapshot"]["manifest.jsonl"],
        }
    if apply:
        backup = report_root / ("backup-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ"))
        backup.mkdir(parents=True, exist_ok=False)
        # Back up every original sidecar before any dataset write.
        for item in items:
            for filename in ("records.jsonl", "provenance.json"):
                destination = backup / item["root"].name / filename
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes((item["root"] / filename).read_bytes())
        report["backup"] = str(backup)
        write_json(backup / "verification.json", report)
        for item in items:
            root = item["root"]
            write_jsonl(root / "records.jsonl", item["records"])
            item["provenance"]["records_sha256"] = file_hash(root / "records.jsonl")
            write_json(root / "provenance.json", item["provenance"])
            if snapshot(root) != item["snapshot"]:
                raise ValueError("Manifest/context/audio changed during provenance update")
    write_json(
        report_root / ("provenance-applied.json" if apply else "provenance-dry-run.json"), report
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("D:/contextvoice-data/datasets"))
    parser.add_argument(
        "--report-root", type=Path, default=Path("D:/contextvoice-data/runs/data-hardening")
    )
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    report = update(args.data_root, args.report_root, apply=args.apply)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
