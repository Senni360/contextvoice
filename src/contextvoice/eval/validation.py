"""Validate untrusted report rows without discarding baseline-specific metadata."""

from __future__ import annotations

import math

from .metrics import contains_term, score_text


def _terms(value, name):
    if not isinstance(value, list) or any(
        not isinstance(t, str) or not t or t != t.strip() for t in value
    ):
        raise ValueError(f"{name} must be a list of nonempty trimmed strings")
    if len(set(value)) != len(value):
        raise ValueError(f"{name} must contain distinct names")
    return value


def _number(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number")
    try:
        valid = math.isfinite(value) and (value > 0 if positive else value >= 0)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")


def validate_row(row: dict, *, source: str = "aggregate_results") -> dict:
    """Reject inconsistent evidence, recompute counts, and return a shallow row copy.

    Older baseline rows lack context_terms. Their FA list is checked for literal
    insertions, but completeness cannot be proved without the original vocabulary.
    """
    uid = row.get("id", "<missing>") if isinstance(row, dict) else "<non-object>"
    try:
        return _validate_row(row)
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"{source}: row {uid!r}: {exc}") from exc


def _validate_row(row):
    if not isinstance(row, dict):
        raise TypeError("row must be an object")
    required = {
        "id",
        "status",
        "reference",
        "target_terms",
        "hypothesis",
        "metrics",
        "error",
        "audio_duration_s",
        "timings_ms",
        "stage_latencies_ms",
    }
    if missing := required - row.keys():
        raise ValueError(f"missing row fields: {sorted(missing)}")
    if not isinstance(row.get("id"), str) or not row["id"].strip():
        raise ValueError("id must be a nonempty string")
    if row.get("status") not in ("ok", "error"):
        raise ValueError("status must be exactly ok or error")
    if not isinstance(row.get("reference"), str):
        raise TypeError("reference must be a string")
    targets = _terms(row.get("target_terms"), "target_terms")
    for term in targets:
        if not contains_term(row["reference"], term):
            raise ValueError(f"target {term!r} is absent from reference")
    for field in ("audio_duration_s", "manifest_duration_s", "rtf"):
        if row.get(field) is not None:
            _number(row[field], field, positive=field == "audio_duration_s")
    for field in ("timings_ms", "stage_latencies_ms"):
        values = row.get(field)
        if not isinstance(values, dict):
            raise TypeError(f"{field} must be an object")
        for key, value in values.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f"{field} names must be nonempty strings")
            if value is not None:
                _number(value, f"{field}.{key}")
            elif field == "stage_latencies_ms":
                raise ValueError("reported stages cannot have null timings")
    if "context_terms" in row:
        _terms(row["context_terms"], "context_terms")
    if "targets_absent_from_context" in row:
        absent = _terms(row["targets_absent_from_context"], "targets_absent_from_context")
        if "context_terms" not in row or absent != [
            t for t in targets if t not in row["context_terms"]
        ]:
            raise ValueError("context diagnostic disagrees with context snapshot")
    for field in ("run_provenance", "execution"):
        if field in row and not isinstance(row[field], dict):
            raise TypeError(f"{field} must be an object")
    choices = {
        "cache_mode": {"unknown", "fresh", "cached", "mixed"},
        "startup_mode": {"unknown", "cold", "warm"},
        "execution_mode": {"unknown", "model", "scripted", "replay"},
    }
    for key, value in row.get("execution", {}).items():
        if key not in choices or not isinstance(value, str) or value not in choices[key]:
            raise ValueError(f"invalid execution classification {key!r}")
    result = dict(row)
    if row["status"] == "error":
        error = row.get("error")
        if (
            not isinstance(error, dict)
            or any(not isinstance(error.get(k), str) for k in ("stage", "type", "message"))
            or not error["stage"].strip()
            or not error["type"].strip()
        ):
            raise ValueError("failure requires a structured stage/type/message error")
        if row.get("metrics") is not None:
            raise ValueError("failure cannot contain scored metrics")
        if row.get("hypothesis") is not None and not isinstance(row["hypothesis"], str):
            raise ValueError("failure hypothesis must be null or a string")
        return result
    if not isinstance(row.get("hypothesis"), str) or row.get("error") is not None:
        raise ValueError("success requires a string hypothesis and no error")
    if row.get("audio_duration_s") is None:
        raise ValueError("success requires measured audio duration")
    metrics = row.get("metrics")
    if not isinstance(metrics, dict):
        raise TypeError("success requires metrics")
    for key in ("target_hits", "target_count", "term_fa", "word_errors", "reference_words"):
        if type(metrics.get(key)) is not int or metrics[key] < 0:
            raise ValueError(f"metrics.{key} must be a nonnegative integer")
    false = _terms(metrics.get("false_terms"), "metrics.false_terms")
    if any(
        contains_term(row["reference"], t) or not contains_term(row["hypothesis"], t) for t in false
    ):
        raise ValueError("false_terms must be exact hypothesis insertions")
    expected = score_text(
        row["reference"], row["hypothesis"], targets, row.get("context_terms", false)
    ).to_dict()
    for key, value in expected.items():
        if key in ("wer", "term_acc") and metrics.get(key) is not None:
            _number(metrics[key], f"metrics.{key}")
        if metrics.get(key) != value or key not in metrics:
            raise ValueError(f"metrics.{key} disagrees with recomputed score ({value!r})")
    result["metrics"] = expected
    result["metric_validation"] = (
        "reference_hypothesis_context"
        if "context_terms" in row
        else "reference_hypothesis_only_FA_completeness_unverified"
    )
    return result
