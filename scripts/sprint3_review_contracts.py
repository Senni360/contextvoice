"""Offline sprint-3 evidence checks; stdout/output contain fixed aggregate codes only.

Private inputs and outputs must be under D:/contextvoice-data. This tool never
opens installed app data, calls a provider, imports a model, or uses the GPU.
Missing provenance is reported as missing evidence, not proof of leakage.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

PRIVATE_ROOT = Path("D:/contextvoice-data")
TIERS = {"pending_silver", "silver", "gold"}
REVIEW_SOURCES = {"review_panel", "review_pack", "user_review_pack", "user_review_panel"}
LATENCY_SCOPES = {
    "batch_upload_to_text", "streaming_last_chunk_to_final", "stop_to_editable",
    "paced_replay_stop_to_editable", "resolver_client", "cpu_replay",
    "batch_validation_encoding_guard_upload_http_return", "local_asr_component",
}
LANGUAGES = {"en", "nl", "mixed", "undetermined", "unknown"}


class Findings:
    """No free-form text, exception messages, IDs, or transcript fragments."""

    def __init__(self):
        self.errors: Counter[str] = Counter()
        self.warnings: Counter[str] = Counter()
        self.counts: Counter[str] = Counter()

    def error(self, code: str):
        self.errors[code] += 1

    def warning(self, code: str):
        self.warnings[code] += 1

    def report(self) -> dict:
        return {
            "schema_version": 1,
            "status": "fail" if self.errors else "evidence_missing" if self.warnings else "pass",
            "errors": dict(sorted(self.errors.items())),
            "warnings": dict(sorted(self.warnings.items())),
            "counts": dict(sorted(self.counts.items())),
            "limitations": [
                "metadata_checks_do_not_establish_transcript_truth",
                "real_genuine_wrong_counts_require_explicit_user_gold",
                "private61_is_retrospective_synthetic_voice",
            ],
        }


def timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        result = datetime.fromisoformat(value)
    except ValueError:
        return None
    return result if result.tzinfo is not None else None


def tier(row: dict) -> str:
    return row.get("label_tier", row.get("label_kind", ""))


def reference(row: dict) -> str:
    return row.get("reference_text", row.get("reference", row.get("text", ""))) or ""


def provenance(row: dict) -> dict:
    result = row.get("reference_provenance", row.get("provenance", {}))
    return result if isinstance(result, dict) else {}


def source_engines(row: dict) -> set[str]:
    value = provenance(row).get("source_engines", row.get("source_engines", []))
    if not isinstance(value, list):
        return set()
    return {v for v in value if isinstance(v, str) and v}


def audit_label(row: dict, findings: Findings):
    label = tier(row)
    if label not in TIERS:
        findings.error("label_tier_invalid")
        return
    findings.counts["label_" + label] += 1
    prov = provenance(row)
    origin = prov.get("source", prov.get("kind", ""))
    if origin in {"t3", "t3_sent", "sent_message", "sent_diff", "near_gold", "app_transcript"} and label != "pending_silver":
        findings.error("unchecked_text_used_as_reference")
    if label == "pending_silver":
        if reference(row) or row.get("target_terms"):
            findings.error("pending_label_has_scoring_reference")
    elif label == "silver":
        if not reference(row):
            findings.error("silver_reference_empty")
        if len(source_engines(row)) < 2:
            findings.error("silver_requires_multiple_engines")
        # Two context/no-context arms of one engine do not establish independence.
        families = prov.get("engine_families", prov.get("agreeing_families"))
        if families is None:
            findings.warning("silver_engine_family_evidence_missing")
        elif not isinstance(families, list) or len(set(families)) < 2:
            findings.error("silver_engines_not_independent")
        if not prov.get("agreement_policy", prov.get("policy")):
            findings.warning("silver_agreement_policy_missing")
    else:
        completed_pack = origin == "explicit_completed_review_pack" and bool(prov.get("pack_id"))
        if not completed_pack and (origin not in REVIEW_SOURCES or prov.get("explicit_user_review") is not True):
            findings.error("gold_requires_explicit_user_review")
        if not reference(row):
            findings.error("gold_reference_empty")
        if not timestamp(prov.get("reviewed_at")):
            findings.warning("gold_review_timestamp_missing")


def audit_context(row: dict, context: dict | None, findings: Findings):
    prov = row.get("context_provenance", {})
    if not isinstance(prov, dict):
        findings.error("context_provenance_invalid")
        return
    context = context or {}
    cutoff = timestamp(row.get("recorded_at"))
    if cutoff is None:
        findings.error("recording_timestamp_invalid")
        return
    guarded_cutoff = timestamp(prov.get("cutoff_at"))
    if guarded_cutoff is not None:
        if guarded_cutoff >= cutoff:
            findings.error("context_cutoff_not_before_recording")
        cutoff = min(cutoff, guarded_cutoff)
    if prov.get("includes_current_or_future") is True:
        findings.error("context_current_or_future_leakage")
    values = []
    for obj in (prov, context.get("provenance", {}), context.get("context_provenance", {})):
        if not isinstance(obj, dict):
            continue
        for key in ("latest_message_at", "latest_included_at", "max_message_at"):
            if obj.get(key) is not None:
                values.append(obj[key])
        for message in obj.get("messages", []):
            if isinstance(message, dict):
                values.append(message.get("created_at", message.get("timestamp")))
    for message in context.get("messages", []):
        if isinstance(message, dict):
            values.append(message.get("created_at", message.get("timestamp")))
    has_context = bool(
        context.get("summary") or context.get("snippets") or context.get("terms")
        or prov.get("message_count", 0)
    )
    if has_context and not values:
        findings.warning("prior_context_timestamp_evidence_missing")
    for value in values:
        when = timestamp(value)
        if when is None:
            findings.error("context_timestamp_invalid")
        elif when >= cutoff:
            findings.error("context_not_strictly_prior")
    findings.counts["contexts_with_timestamp_evidence"] += bool(values)
    findings.counts["context_bearing_items" if has_context else "no_context_items"] += 1


def contained(root: Path, relative: Any) -> Path | None:
    if not isinstance(relative, str) or not relative:
        return None
    resolved = (root / relative).resolve()
    return resolved if resolved.is_relative_to(root.resolve()) else None


def audit_manifest(rows: list[dict], findings: Findings, *, root: Path | None = None,
                   contexts: dict[str, dict] | None = None):
    ids, audios = set(), set()
    dates: dict[str, set[str]] = defaultdict(set)
    contexts = contexts or {}
    for row in rows:
        findings.counts["manifest_rows"] += 1
        ident = row.get("id")
        if not isinstance(ident, str) or not ident:
            findings.error("manifest_id_invalid")
        elif ident in ids:
            findings.error("manifest_duplicate_id")
        else:
            ids.add(ident)
        audio = row.get("audio")
        if isinstance(audio, str) and audio:
            if audio in audios:
                findings.error("manifest_duplicate_audio")
            audios.add(audio)
        else:
            findings.error("manifest_audio_missing")
        if root is not None:
            target = contained(root, audio)
            if target is None:
                findings.error("manifest_audio_outside_corpus")
            elif not target.is_file():
                findings.error("manifest_audio_file_missing")
        if row.get("source") in {"synth-kokoro", "private61", "private-synthetic", "t3-synthetic"}:
            findings.error("synthetic_voice_in_real_corpus")
        language = row.get("language")
        if language not in LANGUAGES:
            findings.warning("clip_language_stratum_missing")
        else:
            findings.counts["language_" + language] += 1
        language_prov = row.get("language_heuristic", {})
        if language in {"nl", "mixed"} and language_prov.get("asr_language_hint") == "en":
            findings.error("dutch_or_mixed_clip_forced_english")
        if row.get("source") == "handy":
            if "transcription_text" not in row or "post_processed_text" not in row:
                findings.error("handy_raw_post_baselines_not_separate")
            elif row.get("original_text") != row.get("transcription_text"):
                findings.error("handy_original_baseline_is_not_raw")
            else:
                findings.counts["handy_separate_raw_post_items"] += 1
        split = row.get("split")
        date = row.get("date")
        recorded = timestamp(row.get("recorded_at"))
        if split not in {"dev", "test"}:
            findings.error("manifest_split_invalid")
        elif not isinstance(date, str) or recorded is None:
            findings.error("manifest_date_invalid")
        else:
            # Contract: UTC recording date, not local calendar date.
            from datetime import UTC
            if date != recorded.astimezone(UTC).date().isoformat():
                findings.error("manifest_date_not_utc_recording_date")
            dates[split].add(date)
        audit_label(row, findings)
        audit_context(row, contexts.get(row.get("context_id")), findings)
    if dates["dev"] & dates["test"]:
        findings.error("date_split_overlap")
    if dates["dev"] and dates["test"] and max(dates["dev"]) >= min(dates["test"]):
        findings.error("test_dates_not_later_than_dev")
    if not rows:
        findings.warning("corpus_empty")


def audit_records(rows: list[dict], findings: Findings, *, expected_ids: set[str] | None = None,
                  source_rows: list[dict] | None = None):
    sources = {(row.get("id"), row.get("arm")): row for row in source_rows or []}
    arm_ids: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if source_rows is not None:
            source = sources.get((row.get("id"), row.get("arm")))
            if source is None:
                findings.warning("scored_output_source_missing")
            else:
                row = {**source, **row}
        findings.counts["output_rows"] += 1
        ident, arm = row.get("id"), row.get("arm", row.get("engine"))
        if not isinstance(ident, str) or not isinstance(arm, str):
            findings.error("output_identity_invalid")
            continue
        if ident in arm_ids[arm]:
            findings.error("output_duplicate_arm_item")
        arm_ids[arm].add(ident)
        status = row.get("status")
        failed = status not in {"ok", "success", "skipped_no_uncertainty"}
        findings.counts["failed_output_rows" if failed else "successful_output_rows"] += 1
        metrics = row.get("metrics", row.get("counts", {}))
        if not isinstance(metrics, dict):
            findings.error("output_metrics_invalid")
            metrics = {}
        if row.get("output_kind") == "agent_identifiers":
            if any(metrics.get(key) is not None for key in ("reference_words", "word_errors", "wer")):
                findings.error("agent_intent_scored_as_transcript_wer")
            else:
                findings.warning("agent_intent_requires_separate_gold_rescore")
        if tier(row) != "gold" and any(
            metrics.get(key) is not None or row.get(key) is not None
            for key in ("genuine_wrong", "genuine_wrong_changes", "genuine_false_alarms")
        ):
            findings.error("genuine_wrong_claim_without_gold")
        if tier(row) == "silver":
            used = source_engines(row)
            # Scored model identity should be explicit when arms include settings.
            engine = row.get("engine_id", row.get("model", arm))
            prov = provenance(row)
            family = row.get("engine_family")
            used_families = set(prov.get("agreeing_families", prov.get("engine_families", [])))
            excluded_families = set(prov.get("excluded_families", []))
            dependencies = set(row.get("reference_exclude_families", []))
            if family:
                dependencies.add(family)
            if dependencies & used_families:
                findings.error("silver_reference_contains_scored_or_upstream_family")
            if dependencies and used_families and not dependencies <= excluded_families:
                findings.warning("leave_family_out_exclusion_evidence_missing")
            if not used:
                findings.warning("scored_silver_reference_engines_missing")
            elif engine in used:
                findings.error("silver_reference_contains_scored_engine")
            elif len(used) < 2:
                findings.error("leave_one_out_reference_insufficient_engines")
            excluded = provenance(row).get("excluded_engines", [])
            if used and engine not in excluded and not excluded_families:
                findings.warning("leave_one_out_exclusion_evidence_missing")
            if failed and metrics.get("reference_words") is None:
                findings.warning("failure_reference_denominator_missing")
        latency = row.get("client_latency_ms")
        if latency is not None:
            if (isinstance(latency, bool) or not isinstance(latency, (int, float))
                    or not math.isfinite(latency) or latency < 0):
                findings.error("latency_invalid")
            scope = row.get("latency_scope", row.get("latency_boundary", row.get("latency_kind")))
            if scope not in LATENCY_SCOPES:
                findings.warning("latency_boundary_evidence_missing")
            if scope == "stop_to_editable" and row.get("measurement_kind") != "end_to_end":
                findings.error("component_latency_claimed_as_stop_editable")
        metadata = row.get("metadata", {})
        language = row.get("language", metadata.get("language"))
        hint = metadata.get("language_hint", row.get("language_hint"))
        if language in {"nl", "mixed"} and hint == "en":
            findings.error("dutch_or_mixed_clip_forced_english")
            if metrics.get("target_count", 0):
                findings.error("english_forced_dutch_scored_as_term_miss")
        if row.get("evaluation_scope") == "contextual" and row.get("has_context") is False:
            findings.error("contextual_evaluation_without_prior_context")
    if expected_ids is not None:
        for found in arm_ids.values():
            findings.counts["missing_output_rows"] += len(expected_ids - found)
            findings.counts["unexpected_output_rows"] += len(found - expected_ids)
            if expected_ids - found:
                findings.error("output_cohort_denominator_dropped")
            if found - expected_ids:
                findings.error("output_outside_frozen_cohort")
    findings.counts["output_arms"] = len(arm_ids)


def audit_reviews(pack: dict, reviews: dict, findings: Findings):
    if pack.get("pack_id") != reviews.get("pack_id"):
        findings.error("review_pack_identity_mismatch")
    clips = pack.get("clips", [])
    findings.counts["review_pack_clips"] = len(clips)
    if len(clips) < 40:
        findings.warning("review_pack_below_forty_clips")
    clip_ids = {clip.get("id") for clip in clips}
    controls = sum("easy_control_provisional" in clip.get("selection_reasons", []) for clip in clips)
    findings.counts["review_pack_easy_controls"] = controls
    if len(clips) >= 35 and controls < 4:
        findings.warning("review_pack_about_five_controls_missing")
    selection = pack.get("selection_provenance", {})
    if selection.get("uses_silver_confidence") is True:
        findings.error("review_pack_selection_depends_on_silver_confidence")
    for ident, answer in reviews.get("reviews", {}).items():
        if ident not in clip_ids:
            findings.error("review_answer_unknown_clip")
        completed = answer.get("completed") is True
        nonempty = bool(str(answer.get("actual_said", "")).strip())
        if completed and nonempty:
            findings.counts["completed_user_gold_answers"] += 1
        elif completed:
            findings.warning("completed_review_answer_empty")
        elif nonempty:
            findings.counts["draft_answers_not_gold"] += 1
        for action in answer.get("decisions", {}).values():
            if action not in {"accept", "reject"}:
                findings.error("review_active_decision_invalid")
    if not findings.counts["completed_user_gold_answers"]:
        findings.warning("user_gold_pending")


def audit_memory(events: list[dict], findings: Findings):
    for event in events:
        findings.counts["memory_events"] += 1
        if event.get("source") not in REVIEW_SOURCES:
            findings.error("memory_non_user_review_source")
        if event.get("action") not in {"accept", "reject", "clear"}:
            findings.error("memory_implicit_or_unknown_action")
        if not timestamp(event.get("reviewed_at", event.get("at"))):
            findings.error("memory_review_timestamp_invalid")


def audit_timing(evidence: dict, findings: Findings):
    """Review aggregate measured boundaries, with optional actual call intervals."""
    maximum = evidence.get("max_concurrent_clips")
    if maximum is None:
        findings.warning("timed_clip_concurrency_evidence_missing")
    elif type(maximum) is not int or maximum < 1 or maximum > 3:
        findings.error("timed_clip_concurrency_above_three_or_invalid")
    intervals = evidence.get("intervals", [])
    events = []
    for interval in intervals:
        start, end = timestamp(interval.get("started_at")), timestamp(interval.get("finished_at"))
        if start is None or end is None or end < start:
            findings.error("timing_interval_invalid")
        elif end > start:
            events.extend(((start, 1), (end, -1)))
    active, observed = 0, 0
    # Ending calls release before simultaneous new starts.
    for _, delta in sorted(events):
        active += delta
        observed = max(observed, active)
    findings.counts["observed_timed_clip_concurrency"] = observed
    if observed > 3:
        findings.error("observed_timed_clip_concurrency_above_three")
    if evidence.get("cloud_asr_measured") is True:
        for component in ("encoding", "upload", "http", "return"):
            if evidence.get("wall_includes_" + component) is not True:
                findings.warning("asr_wall_" + component + "_evidence_missing")
    if evidence.get("completed_gold_items", 0) and evidence.get("silver_to_gold_agreement") is None:
        findings.warning("silver_to_gold_agreement_missing")


def private_path(value: str) -> Path:
    path = Path(value).resolve()
    if not path.is_relative_to(PRIVATE_ROOT.resolve()):
        raise ValueError("private_path_required")
    return path


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest")
    parser.add_argument("--records")
    parser.add_argument("--source-records", help="Join scored rows to saved engine/dependency identity")
    parser.add_argument("--frozen-ids", help="JSON list of selected item IDs; never printed")
    parser.add_argument("--pack")
    parser.add_argument("--reviews")
    parser.add_argument("--memory-events")
    parser.add_argument("--silver", help="U-eval silver.jsonl provenance contract")
    parser.add_argument("--timing-evidence", help="Aggregate timing/concurrency evidence JSON")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    findings = Findings()
    output = None
    try:
        output = private_path(args.output)
        if args.manifest:
            manifest = private_path(args.manifest)
            rows = read_rows(manifest)
            contexts = {}
            for row in rows:
                ident = row.get("context_id")
                if not isinstance(ident, str) or not ident:
                    continue
                path = contained(manifest.parent / "contexts", ident + ".json")
                if path is None:
                    findings.error("context_path_outside_corpus")
                elif path.is_file():
                    contexts[ident] = read_json(path)
                else:
                    findings.error("context_file_missing")
            audit_manifest(rows, findings, root=manifest.parent, contexts=contexts)
        if args.records:
            expected = set(read_json(private_path(args.frozen_ids))) if args.frozen_ids else None
            sources = read_rows(private_path(args.source_records)) if args.source_records else None
            audit_records(read_rows(private_path(args.records)), findings,
                          expected_ids=expected, source_rows=sources)
        if bool(args.pack) != bool(args.reviews):
            findings.error("review_pack_and_answers_required_together")
        elif args.pack:
            audit_reviews(read_json(private_path(args.pack)), read_json(private_path(args.reviews)),
                          findings)
        if args.memory_events:
            audit_memory(read_rows(private_path(args.memory_events)), findings)
        if args.silver:
            for row in read_rows(private_path(args.silver)):
                audit_label(row, findings)
        if args.timing_evidence:
            audit_timing(read_json(private_path(args.timing_evidence)), findings)
        if not any((args.manifest, args.records, args.pack, args.memory_events, args.silver, args.timing_evidence)):
            findings.warning("no_evidence_supplied")
    except (OSError, ValueError, TypeError, AttributeError, KeyError):
        # Provider/parse/filesystem exceptions can contain private inputs or paths.
        findings.error("private_evidence_read_or_write_failed")
    if output is not None:
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(findings.report(), indent=2) + "\n", encoding="utf-8")
        except OSError:
            findings.error("aggregate_report_write_failed")
    print(json.dumps(findings.report(), sort_keys=True))
    return 1 if findings.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
