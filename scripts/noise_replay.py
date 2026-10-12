"""Matched clean/noise replay of real cached ASR and acoustic phones, CPU only."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from noise_protocol import (
    DEFAULT_DATASET,
    DEFAULT_OUTPUT,
    d_output,
    load_asr,
    load_dataset,
    load_phones,
    sha256,
    write_json,
)

from contextvoice.eval.metrics import contains_term, score_text
from contextvoice.types import ContextBundle, Phone, PhoneSeq, Term, Transcript, WordHyp

DEFAULT_POLICY = Path("D:/contextvoice-data/runs/fusion-calibration/frozen-dev-v2.json")
METHODS = ("plain", "aliases", "fusion")


def frozen_backend(source: Path, policy_path: Path, dataset: Path):
    """Load the actual fusion package read-only; never emulate missing policy fields."""
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    if policy.get("phase") != "dev" or policy.get("manifest_sha256") != sha256(
        dataset / "manifest.jsonl"
    ):
        raise ValueError("policy must be DEV-frozen on this exact controls manifest")
    if policy.get("context_sha256", {}).get("project") != sha256(dataset / "contexts/project.json"):
        raise ValueError("frozen project context hash differs from this dataset")
    if policy["config"].get("mode") != "conservative" or set(
        policy["config"].get("ambiguous_spoken_forms", [])
    ) != {"use state", "click house"}:
        raise ValueError("expected conservative frozen use state / click house policy")
    source = source.resolve()
    # Keep imported read-only worker sources free of new bytecode caches.
    sys.dont_write_bytecode = True
    source_hashes = {p.name: sha256(p) for p in sorted(source.glob("*.py"))}
    package_name = (
        "noise_frozen_fusion_"
        + hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest()[:16]
    )
    spec = importlib.util.spec_from_file_location(
        package_name, source / "__init__.py", submodule_search_locations=[str(source)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    options = dict(policy["config"])
    options["ambiguous_spoken_forms"] = tuple(options["ambiguous_spoken_forms"])
    if "mode" not in module.FusionConfig.__dataclass_fields__:
        raise ValueError(
            "fusion source predates the conservative policy; use a read-only "
            "fusion-calibration source or wait for the lead merge"
        )
    config = module.FusionConfig(**options)
    if source_hashes != {p.name: sha256(p) for p in sorted(source.glob("*.py"))}:
        raise ValueError("fusion source changed while importing; rerun a stable snapshot")
    provenance = {
        "policy_path": str(policy_path),
        "policy_sha256": sha256(policy_path),
        "policy_frozen_at": policy["frozen_at_utc"],
        "config": asdict(config),
        "source": str(source),
        "source_sha256": source_hashes,
    }
    return module, config, provenance


def confidence(items: list[dict]) -> float | None:
    valid = [
        r
        for r in items
        if isinstance(r.get("prob"), (float, int))
        and math.isfinite(r["prob"])
        and 0 <= r["prob"] <= 1
        and r["end"] > r["start"]
    ]
    duration = sum(r["end"] - r["start"] for r in valid)
    return sum(r["prob"] * (r["end"] - r["start"]) for r in valid) / duration if duration else None


def pipeline(
    transcript_data: dict, ctx: ContextBundle, phone_data: dict | None, method: str, backend, config
) -> dict:
    """This inference boundary accepts no truth, target terms, split or metadata."""
    start = time.perf_counter()
    transcript = Transcript(
        transcript_data["text"],
        [WordHyp(**w) for w in transcript_data.get("words", [])],
        transcript_data.get("engine", ""),
        [tuple(n) for n in transcript_data.get("nbest", [])],
        transcript_data.get("latency_ms", 0),
    )
    rich = None
    phones = None
    if method == "plain":
        text = transcript.text
    elif method == "aliases":
        rich = backend.fuse_no_phones(transcript, ctx, config=config)
        text = rich.plain()
    elif method == "fusion":
        if phone_data is None:
            raise ValueError("real acoustic phones required; no alias fallback")
        phones = PhoneSeq(
            [Phone(**p) for p in phone_data["phones"]],
            phone_data["engine"],
            phone_data.get("latency_ms", 0),
        )
        rich = backend.fuse(transcript, phones, ctx, config=config)
        text = rich.plain()
    else:
        raise ValueError("unknown method")
    elapsed_ms = (time.perf_counter() - start) * 1000
    spans = (
        []
        if rich is None
        else [
            {
                "heard": s.heard,
                "best": s.best,
                "start": s.start,
                "end": s.end,
                "candidates": [
                    {"text": c.text, "score": c.score, "source": c.source} for c in s.candidates
                ],
            }
            for s in rich.spans
        ]
    )
    return {
        "hypothesis": text,
        "asr_confidence": confidence(transcript_data.get("words", [])),
        "asr_words": len(transcript.words),
        "low_confidence_words": sum(
            0 <= w.prob <= config.max_asr_confidence for w in transcript.words
        ),
        "asr_confidence_note": "duration-weighted engine word probability; not calibrated; not fused confidence",
        "phone_confidence": confidence(phone_data["phones"]) if phone_data else None,
        "phone_events": len(phones.phones) if phones else 0,
        "spans": spans,
        "changed": text != transcript.text,
        "accepted_phonetic_spans": sum(
            s["best"] != s["heard"] and s["candidates"][0]["source"] == "phonetic" for s in spans
        ),
        "timings": {
            "posthoc_cpu_ms": elapsed_ms,
            "posthoc_kind": "fresh_local_text_stage_from_cached_inputs_excluding_scoring",
            "historical_asr_ms": transcript_data.get("latency_ms"),
            "historical_phone_ms": phone_data.get("latency_ms") if phone_data else None,
            "fresh_end_to_end_ms": None,
        },
    }


def replay(manifest, metadata, asr, phones, ctx, backend, config, *, split="all", methods=METHODS):
    rows = []
    # All inference completes before any scoring; producer references were discarded.
    for uid, item in manifest.items():
        if split != "all" and item["split"] != split:
            continue
        meta = metadata[uid]
        record = asr.get(uid)
        for method in methods:
            row = {
                k: meta[k]
                for k in (
                    "id",
                    "group_id",
                    "family",
                    "split",
                    "category",
                    "condition",
                    "voice",
                    "noise_snr_db",
                    "duration_s",
                )
            }
            row.update(
                {
                    "source": item["source"],
                    "method": method,
                    "audio_sha256": meta["audio_sha256"],
                    "producer_audio_hash_verified": bool(record and record.get("audio_sha256")),
                    "status": "ok",
                    "error": None,
                }
            )
            if not record:
                row.update(status="missing_asr", error="no cached hypothesis for this condition")
            elif record["status"] != "ok" or record["transcript"] is None:
                row.update(status="asr_failure", error=record.get("error") or record["status"])
            elif method == "fusion" and uid not in phones:
                row.update(
                    status="missing_phones",
                    error="real acoustic cache unavailable; no inference performed",
                )
            else:
                try:
                    row.update(
                        pipeline(
                            record["transcript"],
                            ctx,
                            phones[uid]["phones"] if method == "fusion" else None,
                            method,
                            backend,
                            config,
                        )
                    )
                    if uid in phones and method == "fusion":
                        row["phone_provenance"] = {
                            k: phones[uid][k]
                            for k in ("model_id", "model_revision", "model_sha256", "device")
                        }
                except Exception as error:  # noqa: BLE001 -- persist every failed row in the coverage denominator
                    row.update(status="pipeline_failure", error=f"{type(error).__name__}: {error}")
            rows.append(row)
    # Truth enters only here, after pipeline outputs have been produced.
    inventory = sorted(
        {term.text for term in ctx.terms} | {"Lavender", "Marigold", "Azalea", "Juniper"}
    )
    for row in rows:
        if row["status"] == "ok":
            item = manifest[row["id"]]
            row["metrics"] = score_text(
                item["text"], row["hypothesis"], item["target_terms"], inventory
            ).to_dict()
            row["missed_terms"] = [
                t for t in item["target_terms"] if not contains_term(row["hypothesis"], t)
            ]
    return rows


def aggregate(rows):
    metrics = [r["metrics"] for r in rows]
    targets = sum(m["target_count"] for m in metrics)
    words = sum(m["reference_words"] for m in metrics)
    negatives = [r for r in rows if r["category"] != "positive"]
    return {
        "clips": len(rows),
        "target_hits": sum(m["target_hits"] for m in metrics),
        "target_count": targets,
        "term_acc": sum(m["target_hits"] for m in metrics) / targets if targets else None,
        "word_errors": sum(m["word_errors"] for m in metrics),
        "reference_words": words,
        "wer": sum(m["word_errors"] for m in metrics) / words if words else None,
        "negative_clips": len(negatives),
        "negative_false_terms": sum(r["metrics"]["term_fa"] for r in negatives),
        "negative_any_insertions": sum(r["metrics"]["term_fa"] > 0 for r in negatives),
        "negative_fa_per_clip": sum(r["metrics"]["term_fa"] for r in negatives) / len(negatives)
        if negatives
        else None,
        "negative_insertion_rate": sum(r["metrics"]["term_fa"] > 0 for r in negatives)
        / len(negatives)
        if negatives
        else None,
        "missed_terms": dict(Counter(t for r in rows for t in r["missed_terms"])),
        "false_terms": dict(Counter(t for r in rows for t in r["metrics"]["false_terms"])),
        "changed_clips": sum(r["changed"] for r in rows),
        "accepted_phonetic_spans": sum(r["accepted_phonetic_spans"] for r in rows),
    }


def vector(row, metric):
    m = row["metrics"]
    if metric == "wer":
        return m["word_errors"], m["reference_words"]
    if metric == "term_acc":
        return m["target_hits"], m["target_count"]
    if metric in ("negative_fa_per_clip", "negative_insertion_rate"):
        if row["category"] == "positive":
            return 0, 0
        return (m["term_fa"] if metric == "negative_fa_per_clip" else int(m["term_fa"] > 0)), 1
    value = row.get(metric)
    return (value, 1) if value is not None else (0, 0)


def bootstrap(pairs, metric, *, cluster="group_id", draws=2000, seed=20261012):
    """Paired resampling of whole utterance groups; ratios recomputed per draw."""
    clusters = defaultdict(list)
    for clean, noisy in pairs:
        clusters[clean[cluster]].append((clean, noisy))
    vectors = []
    for entries in clusters.values():
        vectors.append(
            [
                sum(vector(c, metric)[0] for c, _ in entries),
                sum(vector(c, metric)[1] for c, _ in entries),
                sum(vector(n, metric)[0] for _, n in entries),
                sum(vector(n, metric)[1] for _, n in entries),
            ]
        )
    if not vectors:
        return {"delta_noise_minus_clean": None, "ci95": None, "clusters": 0, "valid_draws": 0}
    values = np.asarray(vectors, dtype=float)
    total = values.sum(axis=0)
    if not total[1] or not total[3]:
        return {
            "delta_noise_minus_clean": None,
            "ci95": None,
            "clusters": len(values),
            "valid_draws": 0,
        }
    delta = total[2] / total[3] - total[0] / total[1]
    rng = np.random.default_rng(seed)
    sums = values[rng.integers(0, len(values), size=(draws, len(values)))].sum(axis=1)
    valid = sums[(sums[:, 1] > 0) & (sums[:, 3] > 0)]
    deltas = valid[:, 2] / valid[:, 3] - valid[:, 0] / valid[:, 1]
    return {
        "delta_noise_minus_clean": float(delta),
        "ci95": np.quantile(deltas, [0.025, 0.975]).tolist() if len(deltas) else None,
        "clusters": len(values),
        "valid_draws": len(deltas),
        "draws": draws,
        "seed": seed,
        "cluster": cluster,
    }


def timing_stats(values):
    values = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v) and v >= 0]
    return {
        "n": len(values),
        "p50_ms": float(np.quantile(values, 0.5)) if values else None,
        "p95_ms": float(np.quantile(values, 0.95)) if values else None,
    }


def pair_changes(clean, noisy):
    return {
        "group_id": clean["group_id"],
        "clean_id": clean["id"],
        "noise_id": noisy["id"],
        "split": clean["split"],
        "family": clean["family"],
        "voice": clean["voice"],
        "hypothesis_changed": clean["hypothesis"] != noisy["hypothesis"],
        "word_error_delta": noisy["metrics"]["word_errors"] - clean["metrics"]["word_errors"],
        "new_missed_terms": sorted(set(noisy["missed_terms"]) - set(clean["missed_terms"])),
        "recovered_terms": sorted(set(clean["missed_terms"]) - set(noisy["missed_terms"])),
        "new_false_terms": sorted(
            set(noisy["metrics"]["false_terms"]) - set(clean["metrics"]["false_terms"])
        ),
        "removed_false_terms": sorted(
            set(clean["metrics"]["false_terms"]) - set(noisy["metrics"]["false_terms"])
        ),
        "asr_confidence_delta": noisy["asr_confidence"] - clean["asr_confidence"]
        if noisy["asr_confidence"] is not None and clean["asr_confidence"] is not None
        else None,
        "phone_confidence_delta": noisy["phone_confidence"] - clean["phone_confidence"]
        if noisy["phone_confidence"] is not None and clean["phone_confidence"] is not None
        else None,
    }


def summarize(rows, *, draws=2000):
    if draws < 1:
        raise ValueError("bootstrap draws must be positive")
    by_key = {(r["id"], r["method"]): r for r in rows}
    groups = defaultdict(dict)
    for row in rows:
        groups[row["group_id"]][row["condition"]] = row["id"]
    report = {"coverage": {}, "cohorts": {}, "strata": {}, "latency": {}}
    common = [
        gid
        for gid, pair in groups.items()
        if all(
            (pair.get(c), m) in by_key and by_key[(pair[c], m)]["status"] == "ok"
            for c in ("clean", "noise")
            for m in METHODS
        )
    ]
    for method in sorted({r["method"] for r in rows}):
        attempted = [r for r in rows if r["method"] == method]
        good_groups = [
            gid
            for gid, p in groups.items()
            if all(
                (p.get(c), method) in by_key and by_key[(p[c], method)]["status"] == "ok"
                for c in ("clean", "noise")
            )
        ]
        report["coverage"][method] = {
            "attempted_clips": len(attempted),
            "status_counts": dict(Counter(r["status"] for r in attempted)),
            "matched_pairs": len(good_groups),
            "incomplete_pairs": len(groups) - len(good_groups),
            "complete_dataset": len(good_groups) == len(groups),
        }
        for name, gids in (("method_matched", good_groups), ("common_all_methods", common)):
            pairs = [
                (by_key[(groups[gid]["clean"], method)], by_key[(groups[gid]["noise"], method)])
                for gid in gids
            ]
            report["cohorts"][f"{method}/{name}"] = {
                "pairs": len(pairs),
                "group_ids": gids,
                "pair_changes": [pair_changes(c, n) for c, n in pairs],
                "clean": aggregate([c for c, _ in pairs]),
                "noise": aggregate([n for _, n in pairs]),
                "bootstrap_group": {
                    metric: bootstrap(pairs, metric, draws=draws)
                    for metric in (
                        "wer",
                        "term_acc",
                        "negative_fa_per_clip",
                        "negative_insertion_rate",
                        "asr_confidence",
                        "phone_confidence",
                    )
                },
                "bootstrap_family_sensitivity": {
                    metric: bootstrap(pairs, metric, cluster="family", draws=draws)
                    for metric in ("wer", "term_acc", "negative_fa_per_clip")
                },
            }
        matched_rows = [
            by_key[(groups[gid][c], method)] for gid in good_groups for c in ("clean", "noise")
        ]
        strata = defaultdict(list)
        for row in matched_rows:
            for field in ("split", "voice", "family", "category", "source", "noise_snr_db"):
                strata[(field, str(row[field]), row["condition"])].append(row)
        report["strata"][method] = [
            {"field": field, "value": value, "condition": condition, **aggregate(entries)}
            for (field, value, condition), entries in sorted(strata.items())
        ]
        successful = [r for r in attempted if r["status"] == "ok"]
        report["latency"][method] = {
            stage: timing_stats([r["timings"][stage] for r in successful])
            for stage in ("historical_asr_ms", "historical_phone_ms", "posthoc_cpu_ms")
        }
        report["latency"][method]["fresh_end_to_end_ms"] = timing_stats([])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--asr", type=Path, required=True)
    parser.add_argument("--source-variant", default="plain")
    parser.add_argument(
        "--phones", type=Path, default=Path("D:/runs/phonetics-real/controls-phones.jsonl")
    )
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument(
        "--fusion-source", type=Path, default=Path(__file__).parents[1] / "src/contextvoice/fusion"
    )
    parser.add_argument("--split", choices=("all", "dev", "test"), default="all")
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "parakeet-cpu-replay")
    args = parser.parse_args()
    output = d_output(args.output)
    output.mkdir(parents=True, exist_ok=True)
    manifest, metadata, _ = load_dataset(args.dataset)
    started = time.perf_counter()
    asr, provenance = load_asr(args.asr, source_variant=args.source_variant)
    asr_load_ms = (time.perf_counter() - started) * 1000
    if set(asr) - set(manifest):
        raise ValueError("ASR contains IDs outside this controls corpus")
    for uid, record in asr.items():
        if record["audio_sha256"] and record["audio_sha256"] != metadata[uid]["audio_sha256"]:
            raise ValueError(f"{uid}: ASR/audio hash mismatch")
    phones = load_phones(args.phones, metadata) if args.phones.exists() else {}
    backend, config, policy = frozen_backend(args.fusion_source, args.policy, args.dataset)
    context_path = args.dataset / "contexts/project.json"
    value = json.loads(context_path.read_text(encoding="utf-8"))
    ctx = ContextBundle(
        [Term(**t) for t in value["terms"]], value.get("snippets", []), value.get("summary", "")
    )
    rows = replay(manifest, metadata, asr, phones, ctx, backend, config, split=args.split)
    report = summarize(rows, draws=args.bootstrap_draws)
    report.update(
        {
            "created_at": datetime.now(UTC).isoformat(),
            "kind": "real_cached_matched_noise_ablation",
            "dataset": str(args.dataset),
            "manifest_sha256": sha256(args.dataset / "manifest.jsonl"),
            "metadata_sha256": sha256(args.dataset / "metadata.jsonl"),
            "context_sha256": sha256(context_path),
            "asr_provenance": provenance,
            "phones_provenance": {
                "path": str(args.phones),
                "sha256": sha256(args.phones) if args.phones.exists() else None,
            },
            "policy_provenance": policy,
            "split": args.split,
            "asr_artifact_load_ms": asr_load_ms,
            "device": "cpu_posthoc_only",
            "python_executable": sys.executable,
            "numpy_version": np.__version__,
            "worker_source_sha256": {
                p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("noise_*.py"))
            },
            "fresh_asr_calls": 0,
            "fresh_phone_calls": 0,
            "paid_calls": 0,
            "new_dependencies": [],
            "limitations": [
                "Synthetic Kokoro voices and seeded 18 dB white noise only.",
                "Producer ASR waveform hash may be absent: ID-linked outputs are explicitly weaker provenance than verified acoustic phone rows.",
                "Historical test examples were previously reviewed; frozen-policy diagnostic replay is not a newly blind holdout.",
                "Confidence is engine probability/support, not calibrated fused confidence.",
                "Cached historical recognition time and current posthoc time are separate; no fresh E2E estimate.",
                "Method-matched cohorts differ: compare methods on common_all_methods.",
            ],
        }
    )
    write_json(output / "report.json", report)
    temporary = output / "rows.jsonl.tmp"
    temporary.write_text(
        "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    temporary.replace(output / "rows.jsonl")
    print(json.dumps(report["coverage"]))


if __name__ == "__main__":
    main()
