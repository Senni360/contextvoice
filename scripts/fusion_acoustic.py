"""CPU-only StageCache replay with locked semantic policy and a DEV acoustic freeze.

DEV requires a complete baseline readiness marker. TEST is a frozen diagnostic:
previous reviews exposed controls TEST, so it is never labelled blind holdout.
"""

from __future__ import annotations

import argparse
import os
import wave
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

from contextvoice.eval.metrics import score_text
from contextvoice.fusion import FusionConfig, fuse, fuse_no_phones
from contextvoice.fusion.adapters import PhoneticsAdapter
from contextvoice.fusion.calibration import (
    acoustic_grid,
    acoustic_objective,
    byte_digest,
    load_stage,
    locked_config,
    object_digest,
    require_complete_dev,
    select_trial,
    strict_json,
    timing_eligibility,
)
from contextvoice.types import ContextBundle, Term


def jsonl(raw: bytes) -> list[dict]:
    return [
        strict_json(line.encode()) for line in raw.decode("utf-8-sig").splitlines() if line.strip()
    ]


def write_json(path: Path, value: dict) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects all earlier frozen reports and snapshots.
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))


def contained(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("manifest path leaves dataset")
    return path


def source_bundle(ready_path: Path, cache: Path, phase: str, snapshot: Path) -> tuple:
    raw = ready_path.read_bytes()
    ready = strict_json(raw)
    split = "dev" if phase == "dev" else "test"
    if ready.get("status") != "complete" or ready.get("split") != split:
        raise ValueError("required complete readiness marker has wrong status/split")
    manifest_path = Path(ready["manifest"])
    manifest_raw = manifest_path.read_bytes()
    manifest_rows = jsonl(manifest_raw)
    if (
        len({r["id"] for r in manifest_rows}) != len(manifest_rows)
        or any(r["split"] != split for r in manifest_rows)
        or len(manifest_rows) != ready["clips"]
    ):
        raise ValueError("readiness clips must match unique single-phase manifest")
    if phase == "dev" and ready["clips"] != 56:
        raise ValueError("this DEV protocol requires all 56 controls")
    dataset = manifest_path.parent
    source_paths = [
        Path(path) for name, path in ready["records"].items() if name.endswith("--fusion")
    ]
    if len(source_paths) != 1:
        raise ValueError("readiness must identify exactly one fusion recording source")
    source_raw = source_paths[0].read_bytes()
    rows = jsonl(source_raw)
    manifest = {row["id"]: row for row in manifest_rows}
    if (
        len(rows) != len(manifest)
        or {r["id"] for r in rows} != set(manifest)
        or any(r.get("status") != "ok" or r.get("variant") != "fusion" for r in rows)
    ):
        raise ValueError("complete cache source must cover every manifest ID exactly once")
    contexts, context_hashes = {}, {}
    records, identities = [], {"asr": {}, "phones": {}}
    snapshots = {"ready.json": raw, "manifest.jsonl": manifest_raw, "source.jsonl": source_raw}
    allowed = ready.get("cache_paths")
    for row in rows:
        item = manifest[row["id"]]
        audio = contained(dataset, item["audio"])
        audio_sha = byte_digest(audio.read_bytes())
        if row.get("audio_sha256") != audio_sha or row.get("split") != split:
            raise ValueError("recording audio/split does not match manifest")
        with wave.open(str(audio)) as handle:
            duration = handle.getnframes() / handle.getframerate()
            if handle.getframerate() != 16000 or handle.getnchannels() != 1 or duration <= 0:
                raise ValueError("audio must satisfy mono 16kHz contract")
        context_id = item["context_id"]
        if context_id not in contexts:
            context_raw = contained(dataset / "contexts", f"{context_id}.json").read_bytes()
            context_value = strict_json(context_raw)
            contexts[context_id] = ContextBundle(
                [Term(**t) for t in context_value["terms"]],
                context_value.get("snippets", []),
                context_value.get("summary", ""),
            )
            context_hashes[context_id] = byte_digest(context_raw)
            snapshots[f"contexts/{context_id}.json"] = context_raw
        ctx = contexts[context_id]
        if row.get("context_sha256") != object_digest(asdict(ctx)):
            raise ValueError("recording context does not match independent project context")
        loaded, stage_hashes = {}, {}
        for stage in ("asr", "phones"):
            key = row["stages"][stage]["key"]
            if allowed is not None and str((cache / stage / f"{key}.json").resolve()) not in {
                str(Path(p).resolve()) for p in allowed[stage]
            }:
                raise ValueError("cache key not in complete readiness marker")
            loaded[stage], identity, stage_raw = load_stage(cache, stage, key, audio_sha)
            identities[stage][object_digest(identity)] = identity
            stage_hashes[stage] = byte_digest(stage_raw)
            snapshots[f"{stage}/{key}.json"] = stage_raw
        if row.get("asr_context_applied") is not False:
            raise ValueError("protocol requires unhinted ASR independently of context")
        records.append(
            {
                "id": row["id"],
                "manifest": item,
                "audio_sha256": audio_sha,
                "transcript": loaded["asr"],
                "phones": loaded["phones"],
                "condition": "noise" if row["id"].endswith("-noise") else "clean",
                "audio_duration_s": duration,
                "stage_sha256": stage_hashes,
                "eligibility": timing_eligibility(loaded["asr"], loaded["phones"], duration),
            }
        )
    if any(len(values) != 1 for values in identities.values()):
        raise ValueError("each replay must use one ASR and one phone recognizer identity")
    # Snapshot inputs after validation; audio stays in the source dataset with hashes.
    snapshot.mkdir(parents=True, exist_ok=False)
    for name, content in snapshots.items():
        path = contained(snapshot, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    provenance = {
        "ready_path": str(ready_path),
        "ready_sha256": byte_digest(raw),
        "source_path": str(source_paths[0]),
        "source_sha256": byte_digest(source_raw),
        "manifest_path": str(manifest_path),
        "manifest_sha256": byte_digest(manifest_raw),
        "context_sha256": context_hashes,
        "snapshot": str(snapshot),
        "identities": identities,
    }
    return records, contexts, provenance


def replay(
    records: list[dict],
    contexts: dict,
    config: FusionConfig | None,
    phones: bool,
    adapter: PhoneticsAdapter,
) -> list[dict]:
    outputs = []
    for record in records:
        source, item = record["transcript"], record["manifest"]
        ctx = contexts[item["context_id"]]
        rich = None
        if config is not None:
            rich = (
                fuse(
                    source,
                    record["phones"],
                    ctx,
                    config=config,
                    g2p=lambda text: adapter.ipa(text) or "",
                    distance=adapter.distance,
                )
                if phones
                else fuse_no_phones(source, ctx, config=config)
            )
            if "".join(span.heard for span in rich.spans) != source.text:
                raise AssertionError("lossless source partition failed")
        text = rich.plain() if rich else source.text
        decisions = (
            [
                {
                    "heard": span.heard,
                    "best": span.best,
                    "accepted": span.candidates[0].term is not None,
                    "source": span.candidates[0].source,
                    "alternatives": [asdict(c) for c in span.candidates],
                }
                for span in rich.spans
                if span.ambiguous
            ]
            if rich
            else []
        )
        outputs.append(
            {
                "id": record["id"],
                "condition": record["condition"],
                "text": text,
                "asr": source.text,
                "positive": bool(item["target_terms"]),
                "metrics": score_text(
                    item["text"], text, item["target_terms"], [term.text for term in ctx.terms]
                ).to_dict(),
                "decisions": decisions,
                "acoustic_accepted_spans": sum(
                    d["accepted"] and d["source"] == "phonetic" for d in decisions
                ),
            }
        )
    return outputs


def summary(rows: list[dict]) -> dict:
    metrics = [row["metrics"] for row in rows]
    negatives = [row for row in rows if not row["positive"]]
    hits, targets = sum(m["target_hits"] for m in metrics), sum(m["target_count"] for m in metrics)
    errors, words = (
        sum(m["word_errors"] for m in metrics),
        sum(m["reference_words"] for m in metrics),
    )
    false = sum(m["term_fa"] for m in metrics)
    inserted = sum(r["metrics"]["term_fa"] > 0 for r in negatives)
    return {
        "utterances": len(rows),
        "positive_utterances": len(rows) - len(negatives),
        "negative_utterances": len(negatives),
        "target_hits": hits,
        "target_count": targets,
        "term_acc": hits / targets if targets else None,
        "false_terms": false,
        "term_fa_per_utterance": false / len(rows) if rows else None,
        "negative_false_terms": sum(r["metrics"]["term_fa"] for r in negatives),
        "negative_inserted_utterances": inserted,
        "negative_insertion_rate": inserted / len(negatives) if negatives else None,
        "word_errors": errors,
        "reference_words": words,
        "wer": errors / words if words else None,
        "changed_from_asr": sum(r["text"] != r["asr"] for r in rows),
        "acoustic_accepted_spans": sum(r["acoustic_accepted_spans"] for r in rows),
    }


def comparisons(methods: dict) -> dict:
    full, no_phone = methods["phones"], methods["no_phones"]
    changed = [
        {
            "id": a["id"],
            "with_phones": a["text"],
            "no_phones": b["text"],
            "positive": a["positive"],
            "metrics_with_phones": a["metrics"],
            "metrics_no_phones": b["metrics"],
        }
        for a, b in zip(full, no_phone)
        if a["text"] != b["text"]
    ]
    groups = {}
    for group in ("all", "positive", "negative", "clean", "noise"):

        def matches(row, group=group):
            return (
                group == "all"
                or group == row["condition"]
                or (group == "positive" and row["positive"])
                or (group == "negative" and not row["positive"])
            )

        groups[group] = {
            name: summary([r for r in rows if matches(r)]) for name, rows in methods.items()
        }
    return {
        "groups": groups,
        "acoustic_changed_utterances": len(changed),
        "acoustic_positive_changes": sum(r["positive"] for r in changed),
        "acoustic_negative_changes": sum(not r["positive"] for r in changed),
        "acoustic_changes": changed,
    }


def coverage_eligibility(records: list[dict]) -> dict:
    result = {}
    for coverage in (0.50, 0.75, 0.05, 0.15, 0.30):
        config = replace(FusionConfig(), min_phone_coverage=coverage)
        rows = [
            dict(
                r,
                gates=timing_eligibility(
                    r["transcript"], r["phones"], r["audio_duration_s"], config
                ),
            )
            for r in records
        ]
        result[str(coverage)] = {
            "max_asr_confidence": config.max_asr_confidence,
            "minimum_phones": config.min_phones,
            "supported_windows": sum(r["gates"]["phone_supported_windows"] for r in rows),
            "supported_positive_utterances": sum(
                bool(r["manifest"]["target_terms"]) and r["gates"]["phone_supported_windows"] > 0
                for r in rows
            ),
            "supported_negative_utterances": sum(
                not r["manifest"]["target_terms"] and r["gates"]["phone_supported_windows"] > 0
                for r in rows
            ),
        }
    return result


def implementation_hashes() -> dict:
    root = Path(__file__).resolve().parents[1] / "src/contextvoice"
    paths = list((root / "fusion").glob("*.py")) + [
        root / "phonetics/g2p.py",
        root / "phonetics/phones.py",
    ]
    paths.append(Path(__file__).resolve())
    # Git's Windows checkout conversion must not look like a policy change.
    return {
        p.relative_to(root.parent.parent).as_posix(): byte_digest(
            p.read_bytes().replace(b"\r\n", b"\n")
        )
        for p in paths
    }


def request_hashes(records: list[dict]) -> list[str]:
    return sorted(
        {
            byte_digest(" ".join(r["manifest"][field].casefold().split()).encode())
            for r in records
            for field in ("text", "spoken")
        }
    )


def reject_overlap(records: list[dict], freeze: dict) -> None:
    if (
        {r["id"] for r in records} & set(freeze["development_ids"])
        or {r["audio_sha256"] for r in records} & set(freeze["development_audio_sha256"])
        or set(request_hashes(records)) & set(freeze["development_request_sha256"])
    ):
        raise ValueError("TEST overlaps DEV IDs, audio or normalized requests")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("D:/contextvoice-data/cache/baselines"))
    parser.add_argument("--phase", choices=("dev", "test-diagnostic"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--parent-frozen", type=Path)
    args = parser.parse_args()
    for path in (args.output, args.frozen):
        if not path.is_absolute() or path.drive.upper() != "D:":
            parser.error("all output/freeze artifacts must be absolute D: paths")
    if args.output.exists() or (args.phase == "dev" and args.frozen.exists()):
        parser.error("report/freeze already exists; choose a new path")
    if args.phase == "dev" and not args.parent_frozen:
        parser.error("DEV needs the original semantic policy freeze")
    if args.phase != "dev" and not args.frozen.exists():
        parser.error("TEST needs an existing DEV acoustic freeze")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    records, contexts, provenance = source_bundle(
        args.ready, args.cache, args.phase, args.output.parent / f"{args.output.stem}.snapshot"
    )
    adapter = PhoneticsAdapter()
    # Lexical phonemization is local and only used to compare to recorded phones.
    if not adapter.ipa("auth provider"):
        raise ValueError(
            "local G2P unavailable; acoustic trial would silently degrade to no phones"
        )
    baseline_rows = replay(records, contexts, None, False, adapter)
    no_phone_rows = replay(records, contexts, FusionConfig(), False, adapter)
    no_phone = summary(no_phone_rows)
    trials = []
    if args.phase == "dev":
        parent_raw = args.parent_frozen.read_bytes()
        parent = strict_json(parent_raw)
        if parent.get("phase") != "dev" or locked_config(parent["config"]) != FusionConfig():
            raise ValueError("parent must be original conservative default DEV freeze")
        eligibility = require_complete_dev(records, {r["id"] for r in records})
        signatures = set()
        for config in acoustic_grid():
            rows = replay(records, contexts, config, True, adapter)
            signatures.add(object_digest([(r["id"], r["text"]) for r in rows]))
            trials.append(
                {
                    "config": asdict(config),
                    "summary": summary(rows),
                    "objective": acoustic_objective(summary(rows), no_phone),
                    "paired": comparisons(
                        {"asr": baseline_rows, "no_phones": no_phone_rows, "phones": rows}
                    ),
                }
            )
        selected = select_trial(trials, no_phone)
        config = acoustic_grid()[selected] if selected is not None else FusionConfig()
        freeze = {
            "schema": 1,
            "phase": "dev",
            "frozen_at_utc": datetime.now(UTC).isoformat(),
            "config": asdict(config),
            "selected_trial": selected,
            "enable_acoustic_replacements": selected is not None,
            "selection": "DEV only; maximize recovered targets minus 2*added false terms vs no-phone, then minimize word errors; original strict defaults win ties; no-phone fallback if every trial loses",
            "semantic_policy_locked": True,
            "parent_frozen_sha256": byte_digest(parent_raw),
            "parent_frozen_path": str(args.parent_frozen),
            "eligibility": eligibility,
            "acoustic_grid_evaluated": True,
            "distinct_grid_plain_outputs": len(signatures),
            "grid_size": len(trials),
            "coverage_eligibility": coverage_eligibility(records),
            "threshold_sensitivity_observed": len(signatures) > 1,
            "provenance": provenance,
            "implementation_sha256": implementation_hashes(),
            "development_ids": [r["id"] for r in records],
            "development_audio_sha256": sorted({r["audio_sha256"] for r in records}),
            "development_request_sha256": request_hashes(records),
        }
        write_json(args.frozen, freeze)
    else:
        freeze = strict_json(args.frozen.read_bytes())
        if (
            freeze.get("phase") != "dev"
            or freeze.get("schema") != 1
            or freeze.get("semantic_policy_locked") is not True
        ):
            raise ValueError("TEST requires a locked DEV acoustic freeze")
        config = locked_config(freeze["config"])
        reject_overlap(records, freeze)
        if (
            freeze["implementation_sha256"] != implementation_hashes()
            or freeze["provenance"]["identities"] != provenance["identities"]
        ):
            raise ValueError("frozen implementation or recognizer identity changed")
        eligibility = {"utterances": len(records), "selection_allowed": False}
    predictions = replay(records, contexts, config, freeze["enable_acoustic_replacements"], adapter)
    report = {
        "phase": args.phase,
        "label": "recorded ASR/phones; synthetic Kokoro controls",
        "independence": "controls DEV selection; exposed TEST/pilot are frozen diagnostics, not blind holdout",
        "provenance": provenance,
        "frozen_sha256": byte_digest(args.frozen.read_bytes()),
        "frozen_at_utc": freeze["frozen_at_utc"],
        "config": asdict(config),
        "eligibility": eligibility,
        "record_eligibility": [{"id": r["id"], **r["eligibility"]} for r in records],
        "acoustic_grid_evaluated": freeze["acoustic_grid_evaluated"],
        "threshold_sensitivity_observed": freeze["threshold_sensitivity_observed"],
        "coverage_eligibility": coverage_eligibility(records),
        "trials_dev_only": trials,
        **comparisons({"asr": baseline_rows, "no_phones": no_phone_rows, "phones": predictions}),
        "predictions": predictions,
        "no_phone_predictions": no_phone_rows,
        "spend_usd": 0,
        "paid_calls": 0,
        "latency": "cache-only CPU postprocess; no end-to-end latency claim",
    }
    write_json(args.output, report)
    import json

    print(
        json.dumps(
            {
                "phase": args.phase,
                "frozen_sha256": report["frozen_sha256"],
                "eligibility": eligibility,
                "all": report["groups"]["all"],
                "acoustic_changed_utterances": report["acoustic_changed_utterances"],
                "threshold_sensitivity_observed": report["threshold_sensitivity_observed"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
