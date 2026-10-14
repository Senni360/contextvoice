"""Leakage and evidence audit. Findings contain fixed codes and safe counts only."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from pathlib import Path

from .io import digest, file_sha, read_json, read_jsonl, utc_now, write_json
from .protocol import MAIN, PUBLIC_SOURCE, review_exclusions


def audit_run(run: dict, protocol: dict, *, private_root: Path, check_outputs: bool = True) -> dict:
    errors, warnings, counts = Counter(), Counter(), Counter()
    allowlist = read_json(Path(protocol["main"]["adaptation_allowlist"]["path"]))
    review_ids, _ = review_exclusions(private_root)
    manifest = read_jsonl(MAIN / "manifest.jsonl")
    by_id = {r["id"]: r for r in manifest}
    main_test = {r["id"] for r in manifest if r["split"] == "test"}
    # Protect the entire fresh held-out source pool, not just its selected errors.
    public_ids = {r["id"] for r in read_jsonl(PUBLIC_SOURCE / "manifest.jsonl")}
    excluded = main_test | review_ids | public_ids
    excluded_audio = {r["audio_sha256"] for r in manifest if r["id"] in main_test | review_ids}
    public_cases = read_jsonl(Path(protocol["public_fresh"]["cases"]["path"]))
    excluded_audio.update(r["audio_sha256"] for r in public_cases)
    for field in ["adaptation_ids", "tuning_ids", "lexicon_source_ids"]:
        values = run.get(field)
        if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
            errors[f"missing_or_invalid_{field}"] += 1
            continue
        counts[field] = len(values)
        counts[field + "_distinct"] = len(set(values))
        overlap = set(values) & excluded
        if overlap:
            errors[field + "_heldout_overlap"] += len(overlap)
        unknown = set(values) - set(by_id) - public_ids
        if unknown:
            errors[field + "_unregistered_source_ids"] += len(unknown)
        forbidden = set(values) - set(allowlist["ids"])
        if forbidden:
            errors[field + "_not_in_adaptation_allowlist"] += len(forbidden)
    audio_hashes = run.get("adaptation_audio_sha256")
    if not isinstance(audio_hashes, list):
        errors["missing_adaptation_audio_hashes"] += 1
    else:
        counts["adaptation_audio_hashes"] = len(set(audio_hashes))
        overlap = set(audio_hashes) & excluded_audio
        if overlap:
            errors["adaptation_audio_heldout_overlap"] += len(overlap)
        expected = {by_id[i]["audio_sha256"] for i in run.get("adaptation_ids", []) if i in by_id}
        if expected != set(audio_hashes):
            errors["adaptation_audio_hash_id_mismatch"] += 1
    current_protocol_sha = file_sha(private_root / "protocol.json")
    if run.get("protocol_sha256") != current_protocol_sha:
        errors["protocol_hash_mismatch"] += 1
    allowed_hashes = {r["sha256"] for r in protocol["lexicon"]["artifacts"]}
    if run.get("lexicon_artifact_sha256") not in allowed_hashes:
        errors["unregistered_or_missing_lexicon_hash"] += 1
    sources = run.get("lexicon_sources")
    if not isinstance(sources, list):
        errors["missing_lexicon_sources"] += 1
    elif any(not isinstance(s, str) for s in sources):
        errors["invalid_lexicon_sources"] += 1
    else:
        for source in sources:
            # These whole-corpus/current-checkout sources have no leakage-safe provenance.
            if any(
                token in source.lower()
                for token in ["/miner/", "user_vocab", "misrecognition", "project-context"]
            ):
                errors["unfiltered_lexicon_source"] += 1
            if any(
                token in source.lower()
                for token in ["reference", "caption", "fresh219", "s2-lecture-test"]
            ):
                errors["heldout_reference_lexicon_source"] += 1
    if not isinstance(run.get("settings"), dict) or not run["settings"]:
        errors["missing_settings"] += 1
    if not isinstance(run.get("engine_family"), str) or run["engine_family"] == "unknown":
        errors["missing_engine_family"] += 1
    if check_outputs:
        freeze = run.get("freeze")
        if not isinstance(freeze, dict):
            warnings["no_pretest_freeze_evidence"] += 1
        else:
            if freeze.get("run_settings_sha256") != digest(
                {
                    k: v
                    for k, v in run.items()
                    if k not in {"freeze", "test_outputs", "test_started_at_utc"}
                }
            ):
                errors["frozen_run_settings_changed"] += 1
            if run.get("test_started_at_utc"):
                try:
                    frozen_at = datetime.fromisoformat(freeze["frozen_at_utc"])
                    started_at = datetime.fromisoformat(run["test_started_at_utc"])
                    if (
                        frozen_at.tzinfo is None
                        or started_at.tzinfo is None
                        or frozen_at >= started_at
                    ):
                        errors["freeze_not_before_test"] += 1
                except (KeyError, TypeError, ValueError):
                    errors["invalid_freeze_or_test_timestamp"] += 1
            else:
                warnings["test_start_unrecorded"] += 1
    return {
        "schema_version": 1,
        "created_at_utc": utc_now(),
        "status": "fail" if errors else "evidence_missing" if warnings else "pass",
        "errors": dict(sorted(errors.items())),
        "warnings": dict(sorted(warnings.items())),
        "counts": dict(sorted(counts.items())),
        "review_exclusion_ids_now": len(review_ids),
        "limitations": [
            "metadata_checks_do_not_establish_transcript_truth",
            "no_user_gold_no_genuine_wrong_changes",
        ],
    }


def freeze_run(run: dict, protocol: dict, *, private_root: Path, target: Path) -> dict:
    if target.exists() or run.get("test_started_at_utc") or run.get("test_outputs"):
        raise ValueError("cannot_overwrite_freeze_or_freeze_after_test")
    audit = audit_run(run, protocol, private_root=private_root, check_outputs=False)
    if audit["status"] != "pass":
        raise ValueError("freeze_failed_leakage_or_provenance_audit")
    freeze = {
        "schema_version": 1,
        "frozen_at_utc": utc_now(),
        "run_settings_sha256": digest(run),
        "protocol_sha256": file_sha(private_root / "protocol.json"),
        "settings": run["settings"],
        "audit": audit,
        "policy": "dev_only_selection; tests_evaluation_only; no_subsequent_tuning",
    }
    write_json(target, freeze)
    return freeze
