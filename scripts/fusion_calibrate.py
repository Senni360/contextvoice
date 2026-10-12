"""CPU-only cached ASR/recognized-phone replay; DEV selection, frozen test report.

No recognizer, model loading, LLM, network or fabricated acoustic evidence.
Pilot ALL is exploratory, including rows originally labelled test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from dataclasses import asdict, replace
from datetime import UTC, datetime
from itertools import product
from pathlib import Path

from contextvoice.eval.metrics import score_text
from contextvoice.fusion import FusionConfig, fuse, fuse_no_phones
from contextvoice.fusion.adapters import PhoneticsAdapter
from contextvoice.types import ContextBundle, Phone, PhoneSeq, Term, Transcript, WordHyp


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def jsonl(data: bytes) -> list[dict]:
    return [json.loads(line) for line in data.decode("utf-8-sig").splitlines() if line.strip()]


def threshold_grid() -> list[FusionConfig]:
    """Predeclared grid; unmeasured knobs cannot be selected without phones."""
    return [
        replace(
            FusionConfig(),
            max_asr_confidence=confidence,
            max_phone_distance=distance,
            min_replace_score=score,
            min_phone_coverage=coverage,
            min_acoustic_gain=gain,
        )
        for confidence, distance, score, coverage, gain in product(
            (0.65, 0.45), (0.20, 0.10), (0.82, 0.88), (0.50, 0.75), (0.04, 0.08)
        )
    ]


def summarize(rows: list[dict]) -> dict:
    metrics = [row["metrics"] for row in rows]
    hits = sum(m["target_hits"] for m in metrics)
    targets = sum(m["target_count"] for m in metrics)
    errors = sum(m["word_errors"] for m in metrics)
    words = sum(m["reference_words"] for m in metrics)
    false = sum(m["term_fa"] for m in metrics)
    negatives = [row for row in rows if row["metrics"]["target_count"] == 0]
    negative_fa = sum(row["metrics"]["term_fa"] for row in negatives)
    return {
        "utterances": len(rows),
        "target_hits": hits,
        "target_count": targets,
        "term_acc": hits / targets if targets else None,
        "false_terms": false,
        "term_fa_per_utterance": false / len(rows) if rows else None,
        "negative_utterances": len(negatives),
        "negative_false_terms": negative_fa,
        "negative_inserted_utterances": sum(r["metrics"]["term_fa"] > 0 for r in negatives),
        "negative_insertion_rate": (
            sum(r["metrics"]["term_fa"] > 0 for r in negatives) / len(negatives)
            if negatives
            else None
        ),
        "word_errors": errors,
        "reference_words": words,
        "wer": errors / words if words else None,
        "changed_utterances": sum(row["changed"] for row in rows),
        "accepted_spans": sum(row["accepted_spans"] for row in rows),
        "suggested_spans": sum(row["suggested_spans"] for row in rows),
    }


def load_context(dataset: Path, context_id: str) -> tuple[ContextBundle, str]:
    path = (dataset / "contexts" / f"{context_id}.json").resolve()
    if not path.is_relative_to((dataset / "contexts").resolve()):
        raise ValueError("context path leaves dataset")
    raw = path.read_bytes()
    value = json.loads(raw)
    return ContextBundle(
        [Term(**term) for term in value.get("terms", [])],
        value.get("snippets", []),
        value.get("summary", ""),
    ), digest(raw)


def load_records(args, manifest: dict[str, dict]) -> tuple[list[dict], dict]:
    records, provenance = [], {"sources": [], "skipped": []}
    seen = set()
    for index, path in enumerate(args.recordings):
        raw = path.read_bytes()
        snapshot = args.output.parent / f"{args.output.stem}.source-{index}.jsonl"
        if snapshot.resolve() == path.resolve():
            raise ValueError("output snapshot would overwrite source")
        snapshot.write_bytes(raw)
        provenance["sources"].append(
            {
                "path": str(path),
                "sha256": digest(raw),
                "snapshot": str(snapshot),
            }
        )
        for row in jsonl(raw):
            if (
                args.source_variant
                and row.get("ablation", row.get("variant")) != args.source_variant
            ):
                continue
            if row.get("status", "ok") != "ok":
                provenance["skipped"].append({"id": row["id"], "status": row.get("status")})
                continue
            if row["id"] not in manifest:
                raise ValueError(f"ASR id absent from manifest: {row['id']}")
            item = manifest[row["id"]]
            split = item["split"]
            if args.phase == "dev" and split != "dev":
                continue
            if args.phase == "heldout" and split != "test":
                continue
            if row["id"] in seen:
                raise ValueError("duplicate audio id; select one source variant/recognizer per run")
            seen.add(row["id"])
            audio = args.dataset / item["audio"]
            audio_hash = digest(audio.read_bytes())
            if row.get("audio_sha256") and row["audio_sha256"] != audio_hash:
                raise ValueError(f"ASR/audio hash mismatch: {row['id']}")
            # Only ASR text/words/phones and independently authored context enter inference.
            value = row.get("transcript", row.get("base_transcript"))
            if value is None:
                value = {"text": row["hypothesis"]}
            transcript = Transcript(
                value["text"],
                [WordHyp(**w) for w in value.get("words", [])],
                value.get("engine", "recorded"),
                [tuple(n) for n in value.get("nbest", [])],
                value.get("latency_ms", 0),
            )
            phones = None
            phone_hash = None
            phone_path = args.phones_dir / f"{row['id']}.json" if args.phones_dir else None
            if phone_path and phone_path.exists():
                phone_raw = phone_path.read_bytes()
                phone_record = json.loads(phone_raw)
                if phone_record["audio_sha256"] != audio_hash or phone_record["id"] != row["id"]:
                    raise ValueError(f"recognized phone/audio mismatch: {row['id']}")
                if not phone_record.get("model_id") or not phone_record.get("model_revision"):
                    raise ValueError("phone cache requires recognizer model provenance")
                value = phone_record["phones"]
                phones = PhoneSeq(
                    [Phone(**phone) for phone in value["phones"]],
                    value.get("engine", ""),
                    value.get("latency_ms", 0),
                )
                if not phones.engine:
                    raise ValueError("phone cache must identify acoustic recognizer engine")
                phone_hash = digest(phone_raw)
                # Save bytes: upstream phone workers can extend/replace their caches.
                snapshot_dir = args.output.parent / f"{args.output.stem}.phones"
                snapshot_dir.mkdir(exist_ok=True)
                (snapshot_dir / phone_path.name).write_bytes(phone_raw)
            records.append(
                {
                    "id": row["id"],
                    "split": split,
                    "condition": "noise" if row["id"].endswith("-noise") else "clean",
                    "manifest": item,
                    "transcript": transcript,
                    "phones": phones,
                    "audio_sha256": audio_hash,
                    "phone_cache_sha256": phone_hash,
                }
            )
    if not records:
        raise ValueError("no usable cached ASR records in requested phase")
    return records, provenance


def replay(records: list[dict], contexts: dict, config: FusionConfig | None) -> list[dict]:
    # Cache lexical G2P only; never use it as recognized acoustic phones.
    adapter = PhoneticsAdapter()
    outputs = []
    for record in records:
        source = record["transcript"]
        ctx = contexts[record["manifest"]["context_id"]]
        rich = None
        if config is None:
            text = source.text
        else:
            rich = (
                fuse(
                    source,
                    record["phones"],
                    ctx,
                    config=config,
                    g2p=lambda text: adapter.ipa(text) or "",
                    distance=adapter.distance,
                )
                if record["phones"] is not None
                else fuse_no_phones(source, ctx, config=config)
            )
            text = rich.plain()
            if "".join(span.heard for span in rich.spans) != source.text:
                raise AssertionError("fusion failed lossless source partition")
        item = record["manifest"]
        outputs.append(
            {
                "id": record["id"],
                "split": record["split"],
                "condition": record["condition"],
                "text": text,
                "asr": source.text,
                "changed": text != source.text,
                "audio_sha256": record["audio_sha256"],
                "phone_cache_sha256": record["phone_cache_sha256"],
                "metrics": score_text(
                    item["text"],
                    text,
                    item["target_terms"],
                    [term.text for term in ctx.terms],
                ).to_dict(),
                "accepted_spans": sum(span.candidates[0].term is not None for span in rich.spans)
                if rich
                else 0,
                "suggested_spans": sum(
                    span.ambiguous and span.candidates[0].source == "asr" for span in rich.spans
                )
                if rich
                else 0,
                "decisions": [
                    {
                        "heard": span.heard,
                        "best": span.best,
                        "accepted": span.candidates[0].term is not None,
                        "source": span.candidates[0].source,
                        "alternatives": [asdict(candidate) for candidate in span.candidates],
                    }
                    for span in rich.spans
                    if span.ambiguous
                ]
                if rich
                else [],
            }
        )
    return outputs


def selection_key(summary: dict, baseline: dict, index: int) -> tuple:
    """DEV objective: do not degrade negative safety or WER, then maximize terms."""
    admissible = (
        summary["negative_false_terms"] <= baseline["negative_false_terms"]
        and summary["word_errors"] <= baseline["word_errors"]
        and summary["false_terms"] <= baseline["false_terms"]
    )
    return (
        not admissible,
        -summary["target_hits"],
        summary["negative_false_terms"],
        summary["false_terms"],
        summary["word_errors"],
        index,
    )


def config_from_dict(value: dict) -> FusionConfig:
    value = dict(value)
    value["ambiguous_spoken_forms"] = tuple(
        value.get("ambiguous_spoken_forms", FusionConfig().ambiguous_spoken_forms)
    )
    return FusionConfig(**value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", default="manifest.project.jsonl")
    parser.add_argument("--recordings", type=Path, nargs="+", required=True)
    parser.add_argument("--source-variant")
    parser.add_argument("--phones-dir", type=Path)
    parser.add_argument("--phase", choices=("dev", "heldout", "exploratory"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve().drive.upper() != "D:" or args.frozen.resolve().drive.upper() != "D:":
        parser.error("outputs/freeze artifacts must stay on D:")
    if args.phase == "dev" and "pilot" in args.dataset.name.lower():
        parser.error("pilot ALL is exploratory: use a frozen config; no selection on pilot")
    if args.phase != "dev" and not args.frozen.exists():
        parser.error("heldout/exploratory requires an existing DEV freeze")
    if args.phase == "dev" and args.frozen.exists():
        parser.error("freeze already exists; use a new explicit output path for a new DEV round")
    if args.phase == "heldout" and "pilot" in args.dataset.name.lower():
        parser.error("pilot is exploratory, even rows labelled test")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = (args.dataset / args.manifest).resolve()
    if not manifest_path.is_relative_to(args.dataset.resolve()):
        parser.error("manifest must stay within dataset")
    raw = manifest_path.read_bytes()
    manifest = {row["id"]: row for row in jsonl(raw)}
    records, provenance = load_records(args, manifest)
    context_ids = {record["manifest"]["context_id"] for record in records}
    contexts, context_hashes = {}, {}
    for context_id in context_ids:
        contexts[context_id], context_hashes[context_id] = load_context(args.dataset, context_id)
    baseline_rows = replay(records, contexts, None)
    baseline = summarize(baseline_rows)
    usable_phones = sum(r["phones"] is not None and bool(r["transcript"].words) for r in records)
    grid = threshold_grid()
    # Always publish the grid, but only vary acoustic settings with recognized phones+ASR timing.
    candidates = grid if usable_phones else [FusionConfig()]
    candidates += [
        replace(FusionConfig(), ambiguous_spoken_forms=()),
        replace(FusionConfig(), mode="identifier_dictation"),
        replace(FusionConfig(), exact_mappings=False),
    ]
    trials = []
    if args.phase == "dev":
        for index, config in enumerate(candidates):
            trials.append(
                {"config": asdict(config), "summary": summarize(replay(records, contexts, config))}
            )
        chosen = min(
            range(len(trials)), key=lambda i: selection_key(trials[i]["summary"], baseline, i)
        )
        config = candidates[chosen]
        freeze = {
            "frozen_at_utc": datetime.now(UTC).isoformat(),
            "phase": "dev",
            "dataset": str(args.dataset),
            "selection": "DEV only; no increase in negative false terms, total false terms or word errors; then target hits; ties prefer default",
            "config": asdict(config),
            "selected_trial": chosen,
            "manifest_sha256": digest(raw),
            "context_sha256": context_hashes,
            "provenance": provenance,
            "development_ids": [r["id"] for r in records],
            "acoustic_thresholds_calibrated": bool(usable_phones),
            "development_request_hashes": sorted(
                {
                    digest(" ".join(r["manifest"][field].casefold().split()).encode())
                    for r in records
                    for field in ("text", "spoken")
                }
            ),
        }
        args.frozen.parent.mkdir(parents=True, exist_ok=True)
        args.frozen.write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    else:
        freeze = json.loads(args.frozen.read_bytes())
        if freeze.get("phase") != "dev":
            raise ValueError("freeze must originate from DEV selection")
        config = config_from_dict(freeze["config"])
        if args.phase == "heldout":
            used_ids = set(freeze["development_ids"])
            used_requests = set(freeze["development_request_hashes"])
            for record in records:
                if record["id"] in used_ids or any(
                    digest(" ".join(record["manifest"][field].casefold().split()).encode())
                    in used_requests
                    for field in ("text", "spoken")
                ):
                    raise ValueError("heldout utterance overlaps DEV selection")
    predictions = replay(records, contexts, config)
    no_phone_predictions = replay(
        [dict(record, phones=None) for record in records], contexts, config
    )
    grouped = defaultdict(list)
    for row in predictions:
        for key in ("all", row["condition"], row["split"], f"{row['split']}/{row['condition']}"):
            grouped[key].append(row)
    report = {
        "phase": args.phase,
        "label": "actual cached ASR, synthetic recorded audio",
        "independence": (
            "pilot ALL exploratory; no parameter selection; original test labels are not heldout"
            if "pilot" in args.dataset.name.lower()
            else "source-selected controls; prior review inspected some test examples, so heldout labels are not wholly blind"
        ),
        "manifest_sha256": digest(raw),
        "context_sha256": context_hashes,
        "provenance": provenance,
        "frozen_sha256": digest(args.frozen.read_bytes()),
        "config": asdict(config),
        "recognized_phone_records": sum(r["phones"] is not None for r in records),
        "recognized_phones_with_asr_timing": usable_phones,
        "acoustic_thresholds_calibrated": freeze["acoustic_thresholds_calibrated"],
        "acoustic_grid": [asdict(c) for c in grid],
        "trials_dev_only": trials,
        "asr": baseline,
        "fusion": summarize(predictions),
        "no_phones": summarize(no_phone_predictions),
        "groups": {key: summarize(value) for key, value in grouped.items()},
        "asr_groups": {
            key: summarize([r for r in baseline_rows if r["id"] in {p["id"] for p in value}])
            for key, value in grouped.items()
        },
        "predictions": predictions,
        "no_phone_predictions": no_phone_predictions,
        "paid_calls": 0,
        "spend_usd": 0,
    }
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "phase",
                    "asr",
                    "fusion",
                    "recognized_phone_records",
                    "acoustic_thresholds_calibrated",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
