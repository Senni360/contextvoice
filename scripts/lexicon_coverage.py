"""Offline emitted-candidate coverage. Private records stay on D:; stdout counts only."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import numpy as np

from contextvoice.context.project_lexicon import enrich_project_forms
from contextvoice.context.serialization import from_dict, load_context
from contextvoice.eval.metrics import contains_term
from contextvoice.fusion.code_suggestions import suggest as old_suggest
from contextvoice.fusion.lexicon_candidates import LexiconConfig, LexiconIndex, suggest
from contextvoice.types import Transcript, WordHyp


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def language_group(item, heard):
    """Prefer corpus per-clip flag; otherwise aggregate-only raw-text heuristic."""
    language = item.get("language")
    if language in {"en", "nl", "mixed", "undetermined"}:
        return language
    words = set(heard.casefold().split())
    dutch = len(
        words
        & {
            "het",
            "een",
            "van",
            "voor",
            "niet",
            "ik",
            "dit",
            "dat",
            "zijn",
            "wordt",
            "maar",
            "ook",
            "als",
            "met",
        }
    )
    english = len(
        words
        & {"the", "and", "with", "this", "that", "from", "please", "should", "would", "have", "not"}
    )
    return (
        "mixed"
        if dutch >= 2 and english >= 2
        else "nl"
        if dutch >= 2
        else "en"
        if english >= 2
        else "undetermined"
    )


def has_prior_context(item, ctx, *, public=False):
    if not ctx.terms and not ctx.snippets:
        return False
    if public:
        return True  # Explicit public-caption mode; source documents preclip context policy.
    provenance = item.get("context_provenance", {})
    if not isinstance(provenance, dict) or provenance.get("message_count", 0) <= 0:
        return False
    if provenance.get("sent_text_as_reference", False):
        return False
    cutoff = provenance.get("cutoff_at")
    if not cutoff:
        return False
    from contextvoice.context.project_lexicon import _timestamp

    cutoff_time = _timestamp(cutoff)
    recorded_time = _timestamp(item.get("recorded_at"))
    if cutoff_time is None or recorded_time is None or cutoff_time > recorded_time:
        return False
    # Corpus contains immutable message provenance. Exclude any equal/future timestamp.
    for message in provenance.get("messages", []):
        stamp = _timestamp(message.get("created_at", message.get("timestamp")))
        if stamp is None or stamp >= cutoff_time:
            return False
    return True


def reference_targets(reference, record, kind):
    """Fail closed on unchecked labels and source-family self-scoring."""
    if kind == "public-caption":
        return list(reference.get("target_terms", []))
    if kind == "none":
        return None
    if reference.get("label_tier") not in (
        {"silver"} if kind == "silver" else {"gold", "user_gold"}
    ):
        return None
    provenance = reference.get("provenance", reference.get("reference_provenance", {}))
    if kind == "silver":
        families = set(
            provenance.get(
                "source_families",
                provenance.get("engine_families", provenance.get("agreeing_families", [])),
            )
        )
        excluded = {record.get("engine_family"), *record.get("reference_exclude_families", [])} - {
            None,
            "",
        }
        if (
            len(families) < 2
            or not excluded
            or families & excluded
            or provenance.get("app_text_used_as_label", False)
            or provenance.get("t3_sent_text_used_as_label", False)
        ):
            return None
    elif not provenance.get("explicit_user_review", False):
        return None
    return list(reference.get("target_terms", []))


def offered(result):
    return {candidate.text for span in result.spans for candidate in span.candidates[1:]}


def percentile(values, quantile):
    return round(float(np.percentile(values, quantile)), 3) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--hypotheses", type=Path, nargs="*")
    parser.add_argument("--references", type=Path)
    parser.add_argument(
        "--subset-manifest", type=Path, help="Optional immutable JSONL id selection"
    )
    parser.add_argument(
        "--reference-kind",
        choices=["none", "public-caption", "silver", "user-gold"],
        default="none",
    )
    parser.add_argument("--baseline", choices=["raw", "post", "both"], default="both")
    parser.add_argument(
        "--max-per-stratum",
        type=int,
        default=12,
        help="0 means all; deterministic split/language/arm sample",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    all_paths = [
        args.corpus,
        args.output,
        args.references,
        args.subset_manifest,
        *(args.hypotheses or []),
    ]
    if any(path is not None and path.resolve().drive.upper() != "D:" for path in all_paths):
        parser.error("all private inputs/outputs must be copied/stored on D:")
    if args.max_per_stratum < 0:
        parser.error("sample limit must be nonnegative")
    if args.reference_kind in {"silver", "user-gold"} and not args.references:
        parser.error("reviewed/independent reference overlay is required")
    if args.output.exists():
        parser.error("choose a new output directory; freezes are immutable")
    try:
        return run(args)
    except Exception as error:  # noqa: BLE001 - no private traceback/input exposure
        print(json.dumps({"status": "failed", "error_type": type(error).__name__}))
        return 1


def run(args):
    corpus = {item["id"]: item for item in read_jsonl(args.corpus / "manifest.jsonl")}
    if args.subset_manifest:
        selected_ids = {item["id"] for item in read_jsonl(args.subset_manifest)}
        corpus = {identity: item for identity, item in corpus.items() if identity in selected_ids}
    cfg = LexiconConfig()
    references = {}
    if args.references:
        for reference in read_jsonl(args.references):
            references[(reference["id"], reference.get("arm"))] = reference
    records = []
    if args.hypotheses:
        for path in args.hypotheses:
            for record in read_jsonl(path):
                record = dict(record)
                record.setdefault("arm", "saved-raw")
                record.setdefault("engine_family", record.get("backend", "saved-unknown"))
                records.append(record)
    else:
        for item in corpus.values():
            for baseline in ["raw", "post"] if args.baseline == "both" else [args.baseline]:
                heard = (
                    item.get("original_text", "")
                    if baseline == "raw"
                    else item.get("post_processed_text", "")
                )
                records.append(
                    {
                        "id": item["id"],
                        "arm": "app-" + baseline,
                        "engine_family": "app-" + item.get("source", "unknown"),
                        "text": heard,
                        "status": "ok" if heard else "skipped",
                        "metadata": {"language_policy": "app_unspecified"},
                    }
                )
    args.output.mkdir(parents=True)
    freeze = {
        "started_utc": datetime.now(UTC).isoformat(),
        "config": asdict(cfg),
        "source_sha256": {
            str(path.relative_to(Path(__file__).resolve().parents[1])): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in [
                Path(__file__).resolve(),
                Path(__file__).resolve().parents[1]
                / "src/contextvoice/fusion/lexicon_candidates.py",
                Path(__file__).resolve().parents[1] / "src/contextvoice/context/project_lexicon.py",
                Path(__file__).resolve().parents[1] / "src/contextvoice/fusion/code_suggestions.py",
            ]
        },
        "corpus_sha256": hashlib.sha256((args.corpus / "manifest.jsonl").read_bytes()).hexdigest(),
        "input_sha256": [
            hashlib.sha256(path.read_bytes()).hexdigest() for path in args.hypotheses or []
        ],
        "reference_sha256": hashlib.sha256(args.references.read_bytes()).hexdigest()
        if args.references
        else None,
        "reference_kind": args.reference_kind,
        "subset_sha256": hashlib.sha256(args.subset_manifest.read_bytes()).hexdigest()
        if args.subset_manifest
        else None,
        "cache_policy": "Indexes/query caches isolated per arm; process-global G2P cache shared; single CPU process",
        "sample_per_stratum": args.max_per_stratum,
        "policy": "Deterministic sorted id sample after prior-context/language eligibility; no test tuning; thresholds synthetic only",
    }
    (args.output / "frozen.json").write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    groups = defaultdict(Counter)
    timings = defaultdict(lambda: defaultdict(list))
    selected = Counter()
    exclusions = Counter()
    index_cache = {}
    with (args.output / "records.jsonl").open("w", encoding="utf-8") as output:
        for record in sorted(records, key=lambda row: (row["id"], row["arm"])):
            item = corpus.get(record["id"])
            if not item:
                exclusions["unknown_clip"] += 1
                continue
            if isinstance(record.get("context"), dict):
                ctx = from_dict(record["context"])
            else:
                context_id = item.get("context_id", "")
                context_path = (args.corpus / "contexts" / (context_id + ".json")).resolve()
                if not context_path.is_relative_to((args.corpus / "contexts").resolve()):
                    raise ValueError("context path escapes corpus")
                ctx = load_context(context_path)
            if not has_prior_context(item, ctx, public=args.reference_kind == "public-caption"):
                exclusions["no_genuine_prior_context"] += 1
                continue
            raw = record.get("transcript", {})
            heard = raw.get("text", record.get("heard_text", record.get("text", "")))
            language = language_group(item, heard)
            metadata = record.get("metadata", {})
            forced = metadata.get("language", metadata.get("language_hint"))
            if language in {"nl", "mixed"} and forced in {"en", "en-us"}:
                exclusions["english_forced_dutch_or_mixed"] += 1
                continue
            key = (item.get("split", "unknown"), language, record["arm"])
            if args.max_per_stratum and selected[key] >= args.max_per_stratum:
                exclusions["outside_deterministic_sample"] += 1
                continue
            selected[key] += 1
            counters = groups[key]
            counters["items"] += 1
            reference = references.get(
                (item["id"], record["arm"]), references.get((item["id"], None), item)
            )
            targets = reference_targets(reference, record, args.reference_kind)
            if targets is None:
                counters["unscored_reference_items"] += 1
            else:
                counters["scored_reference_items"] += 1
                counters["targets"] += len(targets)
                counters["context_target_hits"] += sum(
                    target in {term.text for term in ctx.terms} for target in targets
                )
            if record.get("status", "ok") != "ok" or not heard:
                counters["failed_or_empty"] += 1
                output.write(
                    json.dumps(
                        {
                            "id": item["id"],
                            "arm": record["arm"] + "+lexicon-offerings",
                            "engine_family": record["engine_family"],
                            "reference_exclude_families": record.get(
                                "reference_exclude_families", []
                            ),
                            "split": item.get("split"),
                            "language": language,
                            "status": record.get("status")
                            if record.get("status") in {"failed", "skipped"}
                            else "skipped",
                            "text": heard,
                            "client_latency_ms": 0.0,
                            "latency_kind": "offline_CPU_candidate_stage_only",
                            "metadata": {
                                "accepted_corrections": 0,
                                "reference_kind": args.reference_kind,
                                "baseline_arm": record["arm"],
                                "proposals": [],
                            },
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                output.flush()
                continue
            ctx = enrich_project_forms(ctx)
            phonetic_language = "nl" if language in {"nl", "mixed"} else "en-us"
            local_cfg = replace(cfg, language=phonetic_language)
            cache_key = (
                record["arm"],
                item.get("context_id", record["id"]),
                LexiconIndex.key_for(ctx),
                phonetic_language,
            )
            tick = perf_counter()
            if cache_key not in index_cache:
                if len(index_cache) >= 64:
                    index_cache.clear()
                index_cache[cache_key] = LexiconIndex(ctx, config=local_cfg)
            index = index_cache[cache_key]
            build_ms = (perf_counter() - tick) * 1000
            transcript = Transcript(heard, [WordHyp(**word) for word in raw.get("words", [])])
            tick = perf_counter()
            baseline = old_suggest(transcript, ctx)
            old_ms = (perf_counter() - tick) * 1000
            tick = perf_counter()
            result = suggest(transcript, ctx, config=local_cfg, index=index)
            new_ms = (perf_counter() - tick) * 1000
            previous, current = offered(baseline), offered(result)
            counters["successful"] += 1
            counters["context_terms"] += len(ctx.terms)
            counters["baseline_alternatives"] += len(previous)
            counters["lexicon_alternatives"] += len(current)
            counters["new_alternatives"] += len(current - previous)
            counters["lost_alternatives"] += len(previous - current)
            counters["plain_changed"] += int(result.plain() != heard)
            if targets is not None:
                for target in targets:
                    counters["raw_target_hits"] += contains_term(heard, target)
                    counters["baseline_offered_hits"] += target in previous
                    counters["lexicon_offered_hits"] += target in current
                    counters["baseline_available_hits"] += (
                        contains_term(heard, target) or target in previous
                    )
                    counters["lexicon_available_hits"] += (
                        contains_term(heard, target) or target in current
                    )
            for name, value in (
                ("index_build_ms", build_ms),
                ("baseline_suggest_ms", old_ms),
                ("lexicon_suggest_ms", new_ms),
            ):
                timings[key][name].append(value)
            saved = {
                "id": item["id"],
                "arm": record["arm"] + "+lexicon-offerings",
                "engine_family": record["engine_family"],
                "reference_exclude_families": record.get("reference_exclude_families", []),
                "split": item.get("split"),
                "language": language,
                "status": "ok",
                "text": result.plain(),
                "client_latency_ms": new_ms,
                "latency_kind": "offline_CPU_candidate_stage_only",
                "metadata": {
                    "accepted_corrections": 0,
                    "reference_kind": args.reference_kind,
                    "phonetic_language": phonetic_language,
                    "baseline_arm": record["arm"],
                    "index_build_ms": build_ms,
                    "baseline_suggest_ms": old_ms,
                    "proposals": [asdict(span) for span in result.spans if span.ambiguous],
                },
            }
            output.write(json.dumps(saved, ensure_ascii=False) + "\n")
            output.flush()
    summary = {
        "reference_kind": args.reference_kind,
        "accepted_corrections_measured": False,
        "genuine_wrong_changes": None,
        "cloud_calls": 0,
        "gpu_jobs": 0,
        "input_recordings": len(corpus),
        "input_baseline_records": len(records),
        "exclusions": dict(exclusions),
        "strata": [],
    }
    for key, counters in sorted(groups.items()):
        row = {"split": key[0], "language": key[1], "arm": key[2], **dict(counters)}
        row["timings"] = {
            name: {
                "n": len(values),
                "p50_ms": percentile(values, 50),
                "p95_ms": percentile(values, 95),
            }
            for name, values in timings[key].items()
        }
        summary["strata"].append(row)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
