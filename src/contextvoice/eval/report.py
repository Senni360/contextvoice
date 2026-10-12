"""Portable JSON/Markdown reports and count-based aggregation."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .manifest import strict_json
from .runner import aggregate_results
from .validation import validate_row


def default_report_dir() -> Path:
    from contextvoice.config import RUNS_DIR

    return RUNS_DIR / "eval"


def _cell(value) -> str:
    return (
        str(value).replace("\\", "\\\\").replace("|", "\\|").replace("\r", " ").replace("\n", " ")
    )


def _number(value, places: int = 4) -> str:
    return "unmeasured / n/a" if value is None else f"{value:.{places}f}"


def markdown_report(report: dict) -> str:
    s = report["summary"]
    lines = [
        f"# Evaluation: {_cell(report['name'])}",
        "",
        f"Attempted **{s['attempted']}**; succeeded **{s['succeeded']}**; failed **{s['failed']}**.",
        "",
        "Quality metrics score successful utterances only; failures are listed below.",
        "No model benchmark is implied by fixture/adaptor runs.",
        (
            f"Targets absent from supplied context: **{s.get('targets_absent_from_context', 0)}** "
            f"across {s.get('context_diagnostic_rows', 0)} diagnosed rows."
        ),
        "",
        "| Metric | Value | Denominator |",
        "| --- | ---: | --- |",
        f"| TermAcc | {_number(s['term_acc'])} | {s['target_count']} successful target terms |",
        f"| TermFA | {_number(s['term_fa'])} | {s['succeeded']} successful utterances |",
        f"| WER | {_number(s['wer'])} | {s['reference_words']} reference words |",
        f"| Attempted target recall lower bound | {_number(s['attempted_target_recall_lower_bound'])} | {s['attempted_target_count']} attempted target terms; failures count as misses |",
        "",
        "## Latency and RTF",
        "",
        "Wall timings include failed attempts and use perf_counter. Stages supplied by the pipeline are labelled reported.",
        "Missing stage timings remain unmeasured. RTF is duration-weighted; stage RTF uses only timed rows.",
        "Combined timings describe callback wall time. Fresh/cached and cold/warm classifications below are caller declarations; unknown remains unknown.",
        "",
        "| Timing | Source | Timed rows | Mean ms | p50 ms | p95 ms | RTF rows | RTF |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, stat in list(s["timings_ms"].items()) + [
        ("stage: " + key, value) for key, value in s["stage_latencies_ms"].items()
    ]:
        lines.append(
            f"| {_cell(name)} | {stat['source']} | {stat['count']} | "
            f"{_number(stat['mean'], 2)} | {_number(stat['p50'], 2)} | "
            f"{_number(stat['p95'], 2)} | {stat['rtf_count']} | {_number(stat['rtf'])} |"
        )
    for group in s.get("timing_groups", []):
        lines += [
            "",
            "Timing classification: `"
            + _cell(json.dumps(group["classification"], ensure_ascii=False, sort_keys=True))
            + "`",
            "",
            "| Timing | Rows | Mean ms | RTF |",
            "| --- | ---: | ---: | ---: |",
        ]
        for key, stat in list(group["timings_ms"].items()) + [
            ("stage: " + k, v) for k, v in group.get("stage_latencies_ms", {}).items()
        ]:
            lines.append(
                f"| {_cell(key)} | {stat['count']} | {_number(stat['mean'], 2)} | "
                f"{_number(stat['rtf'])} |"
            )
    lines += [
        "",
        "## Utterances",
        "",
        "| ID | Status | TermAcc | TermFA | WER | Total ms | Error |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in report["utterances"]:
        metrics = row["metrics"] or {}
        error = row["error"]
        message = f"{error['stage']}: {error['type']}: {error['message']}" if error else ""
        lines.append(
            f"| {_cell(row['id'])} | {row['status']} | "
            f"{_number(metrics.get('term_acc'))} | {_number(metrics.get('term_fa'))} | "
            f"{_number(metrics.get('wer'))} | {_number(row['timings_ms']['total'], 2)} | "
            f"{_cell(message)} |"
        )
    lines += [
        "",
        "## Provenance",
        "",
        f"Started: {report['started_at']}",
        "",
        "```json",
        json.dumps(
            {
                "measurement": report.get("measurement", {}),
                "provenance": report.get("provenance", {}),
                "sources": report.get("sources", []),
            },
            indent=2,
            ensure_ascii=False,
        ),
        "```",
        "",
    ]
    if report.get("manifest"):
        lines += [
            f"Manifest: `{_cell(report['manifest'])}`",
            "",
            f"Manifest SHA256: `{report['manifest_sha256']}`",
            "",
        ]
    return "\n".join(lines)


def write_report(report: dict, output_dir: str | Path | None = None) -> tuple[Path, Path]:
    """Create a distinct run directory; never overwrite a previous run."""
    root = Path(output_dir) if output_dir is not None else default_report_dir()
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "-", report["name"]).strip("-")[:60] or "eval"
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    folder = root / f"{stamp}-{safe_name}-{uuid4().hex[:8]}"
    # Validate serialisability/nonfinite values before making any output directory.
    encoded = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    markdown = markdown_report(report)
    folder.mkdir(parents=True, exist_ok=False)
    json_path, md_path = folder / "report.json", folder / "report.md"
    for path, body in ((json_path, encoded), (md_path, markdown)):
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(body, encoding="utf-8")
        temporary.replace(path)
    return json_path, md_path


def aggregate_reports(
    paths: list[str | Path], *, name: str = "aggregate", pooling_policy: str = "repeated_runs"
) -> dict:
    """Pool row counts, never average already-averaged WER/TermAcc values.

    Pooling multiple runs intentionally counts repeated utterances. Compare runs
    independently for ablations; use pooling for disjoint dataset shards.
    """
    if not paths:
        raise ValueError("at least one report is required")
    if pooling_policy not in {"repeated_runs", "disjoint_shards"}:
        raise ValueError("pooling_policy must be repeated_runs or disjoint_shards")
    resolved = [Path(path).resolve() for path in paths]
    if len(set(resolved)) != len(resolved):
        raise ValueError("duplicate report paths would double-count a run")
    rows, sources = [], []
    policy = None
    run_ids, identities = set(), set()
    overlap_count = 0
    for path in resolved:
        report = strict_json(path.read_text(encoding="utf-8"))
        if (
            not isinstance(report, dict)
            or type(report.get("schema_version")) is not int
            or report.get("schema_version") != 1
            or report.get("kind") != "evaluation"
            or not isinstance(report.get("utterances"), list)
        ):
            raise ValueError(f"not a schema-version-1 evaluation report: {path}")
        if not isinstance(report.get("name"), str) or not isinstance(
            report.get("manifest_sha256"), str
        ):
            raise TypeError(f"missing report name/manifest_sha256: {path}")
        measurement = report.get("measurement")
        if not isinstance(measurement, dict):
            raise TypeError(f"missing measurement policy: {path}")
        if not isinstance(report.get("provenance", {}), dict):
            raise TypeError(f"provenance must be an object: {path}")
        current_policy = {
            "quality": measurement.get("quality"),
            "wer_normalization": measurement.get("wer_normalization"),
            "term_boundaries": measurement.get("term_boundaries"),
            "failure_policy": measurement.get(
                "failure_policy", "exclude_failed_quality_keep_attempts"
            ),
            "benchmark_eligibility": measurement.get("benchmark_eligibility", "legacy_unknown"),
            "reference_exposure": measurement.get(
                "reference_exposure",
                (
                    "withheld"
                    if measurement.get("input_mode") == "audio"
                    else "legacy_reference_exposed"
                ),
            ),
            "context_policy": measurement.get("context_policy", "legacy_diagnostic"),
            "experiment_label": measurement.get("experiment_label"),
        }
        supported = {
            "quality": "scored_successful_utterances_only",
            "wer_normalization": "NFKC_lowercase_remove_Unicode_punctuation",
            "term_boundaries": "Unicode_word_characters",
            "failure_policy": "exclude_failed_quality_keep_attempts",
        }
        for key, expected in supported.items():
            if current_policy[key] != expected:
                raise ValueError(f"unsupported/incompatible {key} policy: {path}")
        if policy is not None and current_policy != policy:
            raise ValueError(f"incompatible measurement policies: {path}")
        policy = current_policy
        run_id = report.get("run_id")
        if run_id is not None:
            if not isinstance(run_id, str) or not run_id:
                raise ValueError(f"invalid run_id: {path}")
            if run_id in run_ids:
                raise ValueError(f"duplicate run_id (copied run): {path}")
            run_ids.add(run_id)
        local_ids = set()
        for row in report["utterances"]:
            validated = validate_row(row, source=str(path))
            if validated["id"] in local_ids:
                raise ValueError(f"{path}: duplicate row ID {validated['id']!r}")
            local_ids.add(validated["id"])
            identity = (report["manifest_sha256"], validated["id"])
            if identity in identities:
                overlap_count += 1
            identities.add(identity)
            rows.append(
                {
                    **validated,
                    "report_source": str(path),
                    "run_name": report["name"],
                    "run_provenance": report.get("provenance", {}),
                }
            )
        sources.append(
            {
                **{k: v for k, v in report.items() if k not in {"utterances", "summary"}},
                "path": str(path),
                "name": report["name"],
                "manifest_sha256": report["manifest_sha256"],
            }
        )
    if overlap_count and pooling_policy == "disjoint_shards":
        raise ValueError(f"disjoint_shards contains {overlap_count} overlapping utterance rows")
    timestamp = datetime.now(UTC).isoformat()
    return {
        "schema_version": 1,
        "kind": "aggregate",
        "name": name,
        "started_at": timestamp,
        "finished_at": timestamp,
        "sources": sources,
        "measurement": {
            **policy,
            "quality": "pooled_successful_row_counts",
            "stages": "pipeline_reported_or_unmeasured",
            "pooling_policy": pooling_policy,
            "overlapping_rows": overlap_count,
            "latency": "wall_time_by_pipeline_configuration_cache_startup",
        },
        "summary": aggregate_results(rows),
        "utterances": rows,
    }
