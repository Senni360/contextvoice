"""Saved-output scoring with explicit independence and missing-output accounting.

Uses the repository's literal, Unicode-boundary, case-sensitive term metric and
NFKC/lowercase/punctuation-removal micro WER. No reference enters generation.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from contextvoice.eval.metrics import score_text

STATUS = {"ok", "failed", "partial", "skipped", "fallback", "missing"}
WARM_SCOPES = {"local_asr", "decode", "asr_and_decode", "stop_to_text", "stop_to_editable"}


def engine_family(value: str) -> str:
    """Provider-family aliases prevent local model names evading silver exclusion."""
    value = value.lower().replace("_", "-")
    return {
        "parakeet": "nvidia",
        "nemo": "nvidia",
        "nemo-parakeet": "nvidia",
        "whisper": "openai",
        "faster-whisper": "openai",
        "hf-whisper": "openai",
        "ct2-whisper": "openai",
    }.get(value, value.split("/", 1)[0])


def language_group(row: dict) -> str:
    value = str(row.get("language", row.get("language_group", "unknown"))).lower()
    return {"english": "en", "dutch": "nl", "undetermined": "unknown", "und": "unknown"}.get(
        value, value if value in {"en", "nl", "mixed"} else "unknown"
    )


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def label_reason(case: dict, output: dict) -> str | None:
    """Reject pseudo labels and any engine family participating in silver creation."""
    tier = case.get("label_tier", "pending_silver")
    if tier == "public_caption":
        return None
    provenance = case.get("provenance", {})
    if tier == "gold":
        return None if provenance.get("explicit_user_review") is True else "unverified_gold"
    if tier != "silver":
        return "no_independent_label"
    if (
        provenance.get("app_text_used_as_label") is not False
        or provenance.get("t3_sent_text_used_as_label") is not False
    ):
        return "circular_or_unverified_pseudo_label"
    families = {
        engine_family(f)
        for f in [
            *provenance.get("available_families", []),
            *provenance.get("agreeing_families", []),
        ]
    }
    agreeing = {engine_family(f) for f in provenance.get("agreeing_families", [])}
    if len(agreeing - {"app", "unknown"}) < 2:
        return "insufficient_independent_families"
    own = output.get("engine_family")
    upstream = {engine_family(f) for f in output.get("reference_exclude_families", [])}
    if not own or own == "unknown":
        return "missing_engine_provenance"
    if families & ({engine_family(own)} | upstream):
        return "circular_engine_family"
    return None


def validate_output(row: dict) -> None:
    """Errors use fixed codes, never stringify transcript-bearing input."""
    if not isinstance(row.get("id"), str) or not row["id"]:
        raise ValueError("invalid_output_id")
    if not isinstance(row.get("arm"), str) or not row["arm"]:
        raise ValueError("invalid_output_arm")
    if row.get("status") not in STATUS:
        raise ValueError("invalid_output_status")
    if row.get("text") is not None and not isinstance(row["text"], str):
        raise ValueError("invalid_output_text")
    if row["status"] in {"ok", "fallback", "partial"} and not isinstance(row.get("text"), str):
        raise ValueError("successful_or_partial_output_requires_text")
    if not isinstance(row.get("reference_exclude_families", []), list):
        raise TypeError("invalid_upstream_family_list")


def _warm_sample(row: dict) -> tuple[str, str, float] | None:
    latency = row.get("latency")
    if not isinstance(latency, dict) or latency.get("warm") is not True:
        return None
    value = latency.get("warm_ms")
    if (
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or not math.isfinite(value)
        or value < 0
        or latency.get("scope") not in WARM_SCOPES
        or not isinstance(latency.get("device"), str)
        or not latency["device"]
    ):
        return None
    return latency["scope"], latency["device"], float(value)


def aggregate(records: list[dict]) -> dict:
    scored = [r for r in records if r["label_exclusion"] is None]
    sums = {
        key: sum(r.get(key, 0) for r in scored)
        for key in (
            "target_hits",
            "target_count",
            "term_fa_observed",
            "word_errors",
            "reference_words",
            "fa_unknown_rows",
            "fa_inventory_unknown_rows",
        )
    }
    latency = defaultdict(list)
    for row in records:
        sample = row.get("warm_sample")
        if sample is not None:
            latency[(sample[0], sample[1], "all_measured_attempts")].append(sample[2])
            if row["status"] in {"ok", "fallback"}:
                latency[(sample[0], sample[1], "complete_outputs")].append(sample[2])
    return {
        "scheduled_clips": len(records),
        "scored_clips": len(scored),
        "label_tiers": dict(Counter(r["label_tier"] for r in scored)),
        "label_exclusions": dict(
            Counter(r["label_exclusion"] for r in records if r["label_exclusion"])
        ),
        "statuses": dict(Counter(r["status"] for r in records)),
        "scored_statuses": dict(Counter(r["status"] for r in scored)),
        **sums,
        "term_acc": sums["target_hits"] / sums["target_count"] if sums["target_count"] else None,
        "term_fa": sums["term_fa_observed"]
        if scored and not (sums["fa_unknown_rows"] or sums["fa_inventory_unknown_rows"])
        else None,
        "wer": sums["word_errors"] / max(1, sums["reference_words"]) if scored else None,
        "wer_kind": "micro; unavailable final text is empty; partial text retained",
        "genuine_wrong_changes": None,
        "warm_latency_ms": [
            {
                "scope": scope,
                "device": device,
                "population": population,
                "n": len(values),
                "p50": percentile(values, 0.5),
                "p95": percentile(values, 0.95),
            }
            for (scope, device, population), values in sorted(latency.items())
        ],
        "latency_unmeasured_or_invalid_clips": sum(r.get("warm_sample") is None for r in records),
    }


def score_outputs(
    cases: list[dict], outputs: list[dict], *, arms: list[str] | None = None
) -> tuple[dict, list[dict]]:
    """Score EVERY scheduled case in each arm, including absent/failed outputs.

    The caller chooses one frozen cohort and run, never a favorable successful
    intersection. Conflicting retries are errors; identical copies deduplicate.
    """
    case_index = {case["id"]: case for case in cases}
    if len(case_index) != len(cases):
        raise ValueError("duplicate_case_id")
    index = {}
    for output in outputs:
        validate_output(output)
        key = output["arm"], output["id"]
        if key in index and index[key] != output:
            raise ValueError("conflicting_duplicate_output")
        index[key] = output
    arms = sorted(set(arms if arms is not None else [r["arm"] for r in outputs]))
    details, summaries = [], {}
    for arm in arms:
        # Use arm-level provenance for missing rows, without assuming a family.
        samples = [r for r in outputs if r["arm"] == arm]
        signatures = {
            (r.get("engine_family"), tuple(sorted(r.get("reference_exclude_families", []))))
            for r in samples
        }
        family, upstream = next(iter(signatures)) if len(signatures) == 1 else (None, ())
        records = []
        for case in cases:
            row = index.get(
                (arm, case["id"]),
                {
                    "id": case["id"],
                    "arm": arm,
                    "status": "missing",
                    "text": None,
                    "engine_family": family,
                    "reference_exclude_families": list(upstream),
                },
            )
            reason = label_reason(case, row)
            forced = row.get("english_forced") is True or row.get("language_mode") in {
                "en",
                "english_forced",
            }
            if forced and language_group(case) != "en":
                reason = "english_forced_language_unsupported"
            record = {
                "id": case["id"],
                "arm": arm,
                "split": case.get("split", "unknown"),
                "cohort": case.get("cohort", "main"),
                "language": language_group(case),
                "label_tier": case.get("label_tier", "pending_silver"),
                "label_exclusion": reason,
                "status": row["status"],
                "warm_sample": _warm_sample(row),
            }
            if reason is None:
                text = row.get("text") if isinstance(row.get("text"), str) else ""
                # An exception here may contain target text in the shared metric;
                # wrap it in a fixed code before it crosses the module boundary.
                try:
                    metrics = score_text(
                        case["reference"],
                        text,
                        case.get("target_terms", []),
                        case.get("inventory", []),
                    )
                except Exception:  # noqa: BLE001 -- shared metric errors can contain private targets.
                    raise ValueError("invalid_reference_or_term_inventory") from None
                record.update(
                    target_hits=metrics.target_hits,
                    target_count=metrics.target_count,
                    term_fa_observed=metrics.term_fa,
                    word_errors=metrics.word_errors,
                    reference_words=metrics.reference_words,
                    fa_unknown_rows=int(row["status"] not in {"ok", "fallback"}),
                    fa_inventory_unknown_rows=int(case.get("inventory_complete") is not True),
                )
            records.append(record)
        summary = aggregate(records)
        summary["out_of_cohort_outputs"] = sum(r["id"] not in case_index for r in samples)
        summary["strata"] = {
            ":".join(key): aggregate(rows) for key, rows in _strata(records).items()
        }
        summaries[arm] = summary
        details.extend(records)
    return {
        "schema_version": 1,
        "arms": summaries,
        "metric_source": "contextvoice.eval.metrics.score_text",
    }, details


def _strata(records: list[dict]) -> dict:
    grouped = defaultdict(list)
    for row in records:
        grouped[(row["split"], row["cohort"], row["language"])].append(row)
    return dict(sorted(grouped.items()))
