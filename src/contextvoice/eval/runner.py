"""Evaluate synchronous pipeline callables, keeping every attempted row visible."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any
from uuid import uuid4

from .manifest import Dataset, load_context, load_manifest
from .metrics import score_text
from .validation import validate_row


@dataclass(frozen=True, slots=True)
class PipelineInput:
    """File-adapter request; scoring references remain private to the evaluator."""

    id: str
    audio_path: Path
    context_id: str | None
    source: str | None = None
    speaker: str | None = None
    split: str | None = None


@dataclass(frozen=True)
class PipelineOutput:
    """Optional wrapper for pipeline-reported stage durations in milliseconds.

    Timing these stages is the pipeline's responsibility. Omitted stages remain
    unmeasured; Transcript.latency_ms's default zero is never treated as evidence.
    """

    transcript: Any
    stage_latencies_ms: Mapping[str, float] = field(default_factory=dict)
    execution: Mapping[str, str] = field(default_factory=dict)


EXECUTION_CHOICES = {
    "cache_mode": {"unknown", "fresh", "cached", "mixed"},
    "startup_mode": {"unknown", "cold", "warm"},
    "execution_mode": {"unknown", "model", "scripted", "replay"},
}


def _execution(values: Mapping) -> dict:
    if not isinstance(values, Mapping) or values.keys() - EXECUTION_CHOICES.keys():
        raise ValueError("execution accepts only cache_mode, startup_mode, execution_mode")
    result = {}
    for key, choices in EXECUTION_CHOICES.items():
        value = values.get(key, "unknown")
        if not isinstance(value, str) or value not in choices:
            raise ValueError(f"{key} must be one of {sorted(choices)}")
        result[key] = value
    return result


def _file_hash(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError:
        return None


def _provenance(pipeline: Callable, supplied: Mapping | None) -> dict:
    if supplied is not None and not isinstance(supplied, Mapping):
        raise TypeError("provenance must be a mapping")
    # Round trip both rejects non-JSON/nonfinite declarations and isolates mutations.
    result = json.loads(json.dumps(dict(supplied or {}), allow_nan=False))
    result.update(_execution({k: result[k] for k in EXECUTION_CHOICES if k in result}))
    result.setdefault(
        "adapter",
        f"{getattr(pipeline, '__module__', 'unknown')}:"
        f"{getattr(pipeline, '__qualname__', type(pipeline).__qualname__)}",
    )
    result.setdefault("pipeline_id", result["adapter"])
    result.setdefault("model", "unknown")
    result.setdefault("checkpoint", "unknown")
    result.setdefault("configuration", {})
    result.setdefault("seed", None)
    result.setdefault("benchmark_eligibility", "unknown")
    if result["benchmark_eligibility"] not in {"unknown", "eligible", "fixture", "ineligible"}:
        raise ValueError("benchmark_eligibility must be unknown, eligible, fixture, or ineligible")
    root = Path(__file__).resolve().parents[3]

    def git(*args):
        try:
            response = subprocess.run(
                ["git", "-C", str(root), *args],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            return response.stdout.strip() if response.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            return None

    result.setdefault("code_revision", git("rev-parse", "HEAD"))
    result.setdefault("code_dirty", git("status", "--porcelain"))
    packages = {}
    for package in ("numpy", "soundfile", "librosa", "contextvoice"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    result.setdefault("environment", {"python": platform.python_version(), "packages": packages})
    result["evidence"] = "caller_declarations_not_independent_execution_proof"
    return result


def load_audio(path: Path):
    """Read soundfile-supported audio and return mono float32 at 16 kHz + duration."""
    import numpy as np
    import soundfile as sf

    from contextvoice.types import as_mono16k

    samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(samples) or sample_rate <= 0 or not np.isfinite(samples).all():
        raise ValueError("audio must be nonempty and finite with a positive sample rate")
    duration = len(samples) / sample_rate
    audio = as_mono16k(samples.mean(axis=1), sample_rate)
    return audio, duration


def _text(result: Any) -> tuple[str, dict[str, float]]:
    stages = {}
    if isinstance(result, PipelineOutput):
        for name, value in result.stage_latencies_ms.items():
            if not isinstance(name, str) or not name.strip():
                raise TypeError("stage name must be a nonempty string")
            if isinstance(value, bool) or not isinstance(value, (float, int)):
                raise TypeError(f"stage {name!r} latency must be a finite nonnegative number")
            value = float(value)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"stage {name!r} latency must be finite and nonnegative")
            stages[name] = value
        result = result.transcript
    if isinstance(result, str):
        return result, stages
    from contextvoice.types import RichTranscript, Transcript

    if isinstance(result, Transcript):
        if not isinstance(result.text, str):
            raise TypeError("Transcript.text must be a string")
        return result.text, stages
    if isinstance(result, RichTranscript):
        return result.plain(), stages
    raise TypeError("pipeline must return str, Transcript, RichTranscript, or PipelineOutput")


def _stats(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None}
    values = sorted(values)

    def percentile(p: float) -> float:
        index = (len(values) - 1) * p
        lower = int(index)
        upper = min(lower + 1, len(values) - 1)
        return values[lower] + (values[upper] - values[lower]) * (index - lower)

    return {
        "count": len(values),
        "mean": sum(values) / len(values),
        "p50": percentile(0.5),
        "p95": percentile(0.95),
    }


def aggregate_results(rows: list[dict]) -> dict:
    """Micro-average successful rows; expose failures and conservative target coverage."""
    rows = [validate_row(row) for row in rows]
    successful = [row for row in rows if row["status"] == "ok"]
    hits = sum(row["metrics"]["target_hits"] for row in successful)
    targets = sum(row["metrics"]["target_count"] for row in successful)
    attempted_targets = sum(len(row["target_terms"]) for row in rows)
    errors = sum(row["metrics"]["word_errors"] for row in successful)
    words = sum(row["metrics"]["reference_words"] for row in successful)
    fa = sum(row["metrics"]["term_fa"] for row in successful)
    timings = {}
    for key in ("prepare", "gpu_wait", "pipeline", "total"):
        timed = [row for row in rows if row["timings_ms"].get(key) is not None]
        eligible = [
            row
            for row in timed
            if row["audio_duration_s"] is not None and row["audio_duration_s"] > 0
        ]
        timings[key] = {
            **_stats([row["timings_ms"][key] for row in timed]),
            "source": "measured_perf_counter",
            "rtf_count": len(eligible),
            "rtf": (
                sum(row["timings_ms"][key] for row in eligible)
                / 1000
                / sum(row["audio_duration_s"] for row in eligible)
            )
            if eligible
            else None,
        }
    stages = {}
    stage_names = sorted({name for row in rows for name in row["stage_latencies_ms"]})
    for name in stage_names:
        timed = [row for row in rows if name in row["stage_latencies_ms"]]
        eligible = [
            row
            for row in timed
            if row["audio_duration_s"] is not None and row["audio_duration_s"] > 0
        ]
        stages[name] = {
            **_stats([row["stage_latencies_ms"][name] for row in timed]),
            "source": "pipeline_reported",
            "rtf_count": len(eligible),
            "rtf": (
                sum(row["stage_latencies_ms"][name] for row in eligible)
                / 1000
                / sum(row["audio_duration_s"] for row in eligible)
            )
            if eligible
            else None,
        }
    groups = {}
    for row in rows:
        provenance = row.get("run_provenance", {})
        execution = row.get("execution", {})
        identity = {
            key: provenance.get(key, "unknown")
            for key in ("pipeline_id", "model", "checkpoint", "configuration")
        }
        identity.update({key: execution.get(key, "unknown") for key in EXECUTION_CHOICES})
        key = json.dumps(identity, sort_keys=True, allow_nan=False)
        groups.setdefault(key, []).append(row)
    timing_groups = []
    for key, group in groups.items():
        stats = {}
        for timing in ("prepare", "gpu_wait", "pipeline", "total"):
            timed = [r for r in group if r["timings_ms"].get(timing) is not None]
            eligible = [r for r in timed if r["audio_duration_s"] is not None]
            stats[timing] = {
                **_stats([r["timings_ms"][timing] for r in timed]),
                "rtf_count": len(eligible),
                "rtf": sum(r["timings_ms"][timing] for r in eligible)
                / 1000
                / sum(r["audio_duration_s"] for r in eligible)
                if eligible
                else None,
            }
        grouped_stages = {}
        for stage_name in sorted({n for r in group for n in r["stage_latencies_ms"]}):
            timed = [r for r in group if stage_name in r["stage_latencies_ms"]]
            eligible = [r for r in timed if r["audio_duration_s"] is not None]
            grouped_stages[stage_name] = {
                **_stats([r["stage_latencies_ms"][stage_name] for r in timed]),
                "rtf_count": len(eligible),
                "rtf": sum(r["stage_latencies_ms"][stage_name] for r in eligible)
                / 1000
                / sum(r["audio_duration_s"] for r in eligible)
                if eligible
                else None,
            }
        timing_groups.append(
            {
                "classification": json.loads(key),
                "attempted": len(group),
                "timings_ms": stats,
                "stage_latencies_ms": grouped_stages,
            }
        )
    return {
        "attempted": len(rows),
        "succeeded": len(successful),
        "failed": len(rows) - len(successful),
        "coverage": len(successful) / len(rows) if rows else None,
        "failures_by_stage": dict(
            Counter(row["error"]["stage"] for row in rows if row["status"] == "error")
        ),
        "target_hits": hits,
        "target_count": targets,
        "attempted_target_count": attempted_targets,
        "term_acc": hits / targets if targets else None,
        "attempted_target_recall_lower_bound": hits / attempted_targets
        if attempted_targets
        else None,
        "term_fa_count": fa,
        "term_fa": fa / len(successful) if successful else None,
        "word_errors": errors,
        "reference_words": words,
        "wer": errors / max(1, words) if successful else None,
        "audio_duration_s": sum(row["audio_duration_s"] for row in successful),
        "timings_ms": timings,
        "stage_latencies_ms": stages,
        "timing_groups": timing_groups,
        "targets_absent_from_context": sum(
            len(row.get("targets_absent_from_context", [])) for row in rows
        ),
        "context_diagnostic_rows": sum("targets_absent_from_context" in row for row in rows),
        "metric_validation_counts": dict(Counter(r["metric_validation"] for r in successful)),
    }


def evaluate(
    dataset: Dataset | str | Path,
    pipeline: Callable,
    *,
    name: str = "pipeline",
    input_mode: str = "audio",
    audio_loader: Callable = load_audio,
    gpu: bool = False,
    clock: Callable[[], float] = time.perf_counter,
    provenance: Mapping | None = None,
    context_policy: str = "ordinary",
    experiment_label: str | None = None,
) -> dict:
    """Call ``pipeline(audio, context)`` once per row (no retries or model calls here).

    ``input_mode='utterance'`` instead passes ``pipeline(PipelineInput, context)``;
    audio is still loaded for validated duration and timing. For alternate engine
    signatures, pass a lambda/adapter. A raised Exception becomes an error row;
    Ctrl-C/SystemExit propagate so cancelled runs are never presented as complete.
    """
    if input_mode not in {"audio", "utterance"}:
        raise ValueError("input_mode must be 'audio' or 'utterance'")
    if not callable(pipeline):
        raise TypeError("pipeline must be callable")
    if context_policy not in {"ordinary", "strict", "diagnostic"}:
        raise ValueError("context_policy must be ordinary, strict, or diagnostic")
    if experiment_label is not None and (
        not isinstance(experiment_label, str) or not experiment_label.strip()
    ):
        raise ValueError("experiment_label must be a nonempty string")
    if context_policy == "diagnostic" and (
        not isinstance(experiment_label, str) or not experiment_label.strip()
    ):
        raise ValueError("diagnostic context policy requires an experiment_label")
    run_provenance = _provenance(pipeline, provenance)
    if not isinstance(dataset, Dataset):
        dataset = load_manifest(dataset)
    started = datetime.now(UTC).isoformat()
    rows = []
    for utterance in dataset:
        row = {
            "id": utterance.id,
            "audio": utterance.audio,
            "reference": utterance.text,
            "target_terms": list(utterance.target_terms),
            "context_id": utterance.context_id,
            "source": utterance.source,
            "speaker": utterance.speaker,
            "split": utterance.split,
            "status": "error",
            "hypothesis": None,
            "metrics": None,
            "error": None,
            "audio_duration_s": None,
            "duration_source": "unmeasured",
            "manifest_duration_s": utterance.duration_s,
            "timings_ms": {"prepare": None, "gpu_wait": None, "pipeline": None, "total": None},
            "stage_latencies_ms": {},
            "rtf": None,
            "execution": {k: run_provenance[k] for k in EXECUTION_CHOICES},
            "run_provenance": run_provenance,
            "audio_sha256": None,
            "context_sha256": None,
        }
        start = clock()
        stage = "prepare"
        prepare_start = clock()
        try:
            try:
                audio, duration = audio_loader(utterance.audio_path)
                if isinstance(duration, bool) or not isinstance(duration, (float, int)):
                    raise TypeError("audio loader duration must be a positive finite number")
                duration = float(duration)
                if not math.isfinite(duration) or duration <= 0:
                    raise ValueError("audio loader duration must be positive and finite")
                row["audio_duration_s"] = duration
                row["duration_source"] = "audio_loader"
                ctx = load_context(utterance.context_path) if utterance.context_path else None
                # Preserve original context terms if a pipeline mutates its input bundle.
                context_terms = list(dict.fromkeys(term.text for term in ctx.terms)) if ctx else []
                row["context_terms"] = context_terms
                row["audio_sha256"] = _file_hash(utterance.audio_path)
                row["context_sha256"] = _file_hash(utterance.context_path)
                absent = [t for t in utterance.target_terms if t not in context_terms]
                row["targets_absent_from_context"] = absent
                row["context_condition"] = experiment_label or (
                    "no_context_control"
                    if utterance.context_id is None and absent
                    else "ordinary_context"
                )
                if absent and (
                    context_policy == "strict"
                    or (context_policy == "ordinary" and utterance.context_id is not None)
                ):
                    raise ValueError(f"targets absent from supplied context: {absent!r}")
            finally:
                row["timings_ms"]["prepare"] = (clock() - prepare_start) * 1000
            stage = "pipeline"
            if gpu:
                from contextvoice.util import gpu_lock

                lock = gpu_lock()
            else:
                from contextlib import nullcontext

                lock = nullcontext()
            lock_start = clock()
            if gpu:
                stage = "gpu_wait"
            with lock:
                if gpu:
                    row["timings_ms"]["gpu_wait"] = (clock() - lock_start) * 1000
                stage = "pipeline"
                pipeline_start = clock()
                try:
                    request = (
                        PipelineInput(
                            utterance.id,
                            utterance.audio_path,
                            utterance.context_id,
                            utterance.source,
                            utterance.speaker,
                            utterance.split,
                        )
                        if input_mode == "utterance"
                        else audio
                    )
                    result = pipeline(request, ctx)
                finally:
                    row["timings_ms"]["pipeline"] = (clock() - pipeline_start) * 1000
            stage = "output"
            if isinstance(result, PipelineOutput):
                overrides = dict(row["execution"])
                overrides.update(result.execution)
                row["execution"] = _execution(overrides)
            hypothesis, reported_stages = _text(result)
            row["hypothesis"] = hypothesis
            row["stage_latencies_ms"] = reported_stages
            stage = "metrics"
            row["metrics"] = score_text(
                utterance.text, hypothesis, utterance.target_terms, context_terms
            ).to_dict()
            row["status"] = "ok"
        except Exception as exc:  # noqa: BLE001 - arbitrary pipeline errors must remain per-row.
            row["error"] = {"stage": stage, "type": type(exc).__name__, "message": str(exc)}
        finally:
            row["timings_ms"]["total"] = (clock() - start) * 1000
            if row["audio_duration_s"] is not None:
                row["rtf"] = row["timings_ms"]["total"] / 1000 / row["audio_duration_s"]
        rows.append(row)
    return {
        "schema_version": 1,
        "kind": "evaluation",
        "name": name,
        "run_id": uuid4().hex,
        "provenance": {**run_provenance, "selected_ids": [u.id for u in dataset]},
        "started_at": started,
        "finished_at": datetime.now(UTC).isoformat(),
        "manifest": str(dataset.manifest_path),
        "manifest_sha256": dataset.sha256,
        "measurement": {
            "quality": "scored_successful_utterances_only",
            "latency": "measured_perf_counter_wall_time",
            "stages": "pipeline_reported_or_unmeasured",
            "rtf": "duration_weighted_latency_seconds_over_audio_seconds",
            "gpu_lock": gpu,
            "input_mode": input_mode,
            "wer_normalization": "NFKC_lowercase_remove_Unicode_punctuation",
            "term_boundaries": "Unicode_word_characters",
            "failure_policy": "exclude_failed_quality_keep_attempts",
            "reference_exposure": "withheld",
            "benchmark_eligibility": run_provenance["benchmark_eligibility"],
            "context_policy": context_policy,
            "experiment_label": experiment_label,
        },
        "summary": aggregate_results(rows),
        "utterances": rows,
    }


run_evaluation = evaluate
