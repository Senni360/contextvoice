"""Regression checks for the audit's independent arithmetic and provenance boundaries."""

import importlib.util
import json
from pathlib import Path

import pytest
from filelock import FileLock

SCRIPT = Path(__file__).parents[2] / "scripts/report_review_audit.py"
SPEC = importlib.util.spec_from_file_location("report_review_audit", SCRIPT)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_literal_targets_and_inherited_false_terms():
    result = audit.score(
        "rename useState",
        "rename useState Rich Rich richness",
        ["useState"],
        ["Rich", "Rich", "rich"],
    )
    assert result["target_hits"] == 1
    assert result["term_fa"] == 1
    assert result["false_terms"] == {"Rich"}
    assert not audit.contains("abuseState", "useState")
    assert audit.score("USESTATE", "useState", ["USESTATE"], [])["target_hits"] == 0
    assert audit.score("USESTATE", "useState", ["USESTATE"], [])["lexical_hits"] == 1


def test_unicode_punctuation_and_micro_wer():
    assert audit.words("CAN’T foo-bar Ａ，Ｂ C++") == ["cant", "foobar", "ab", "c++"]
    totals = audit.sum_scores(
        [
            audit.score("a", "x", [], []),
            audit.score("a b c d e f g h i", "a b c d e f g h i", [], []),
        ]
    )
    assert totals["word_errors"] / totals["reference_words"] == 0.1
    assert audit.samples([None, float("nan")])["p95"] is None


def test_error_classifier_separates_case_spacing_and_lexical_identity():
    assert audit.missing_target_kind("useState", "useState") == "exact"
    assert audit.missing_target_kind("usestate", "useState") == "case_only"
    assert audit.missing_target_kind("use state", "useState") == "orthography"
    assert audit.missing_target_kind("template filter", "template_filter") == "orthography"
    assert audit.missing_target_kind("abuse state", "useState") == "lexical_or_missing"
    assert audit.missing_target_kind("cloud", "Claude") == "lexical_or_missing"
    assert audit.missing_target_kind("c plus plus", "C++") == "lexical_or_missing"


def test_percentiles_use_measured_sample_count():
    assert audit.samples([10, 20, 30, 40]) == {"n": 4, "p50": 25, "p95": pytest.approx(38.5)}
    assert audit.samples([22088, 400, 420])["n"] == 3
    assert audit.samples([400, 420])["p95"] == 419
    # Pair measured precollection with its own request before taking percentiles.
    left, right = [0, 100, 101], [101, 100, 0]
    assert audit.samples([a + b for a, b in zip(left, right)])["p95"] == pytest.approx(190.1)
    assert audit.samples(left)["p95"] + audit.samples(right)["p95"] == pytest.approx(201.8)


def test_ledger_delta_and_unresolved_reservations_are_separate():
    rows = [
        {"request_id": "a", "tag": "resolver-models", "status": "reserved", "cost_usd": 0.8},
        {
            "request_id": "a",
            "tag": "resolver-models",
            "status": "settled",
            "cost_usd": -0.7,
            "actual_cost_usd": 0.1,
        },
        {"request_id": "b", "tag": "resolver-models", "status": "reserved", "cost_usd": 0.3},
        {"request_id": "c", "tag": "other", "status": "reserved", "cost_usd": 0.2},
        {"request_id": "c", "tag": "other", "status": "rejected", "cost_usd": -0.2},
    ]
    result = audit.ledger_account(rows)
    assert result["net_including_reservations_usd"] == pytest.approx(0.4)
    assert result["settled_actual_usd"] == 0.1
    assert result["unresolved_requests"] == 1
    assert result["unresolved_reserved_usd"] == 0.3
    with pytest.raises(ValueError, match="non-finite"):
        audit.ledger_account([{"cost_usd": float("nan")}])


def test_bounded_ledger_read_does_not_wait_for_active_clients(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    lock_path = tmp_path / "locks/spend.lock"
    lock_path.parent.mkdir()
    with FileLock(str(lock_path)):
        result = audit.audit_ledger(audit.Reader(), root, timeout=0.01)
    assert result == {"status": "lock_unavailable", "wait_bound_s": 0.01, "spend": None}


def test_failed_targets_and_unverified_inventory_are_retained(tmp_path):
    metric = {
        "target_hits": 0,
        "target_count": 1,
        "term_fa": 2,
        "word_errors": 0,
        "reference_words": 1,
    }
    rows = [
        {
            "id": "ok",
            "status": "ok",
            "reference": "TERM",
            "hypothesis": "term",
            "target_terms": ["TERM"],
            "metrics": metric,
            "split": "test",
            "fresh_end_to_end_ms": 100,
            "cache_replay": False,
        },
        {"id": "failed", "status": "error", "reference": "TERM", "target_terms": ["TERM"]},
    ]
    rows_path = tmp_path / "rows.jsonl"
    rows_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    report = tmp_path / "report.json"
    write_json(
        report,
        {
            "status": "complete_with_errors",
            "results": [
                {
                    "dataset": "fixture",
                    "variant": "plain",
                    "records": str(rows_path),
                    "summary": {
                        "target_hits": 0,
                        "target_count": 1,
                        "term_fa_count": 2,
                        "word_errors": 0,
                        "reference_words": 1,
                    },
                }
            ],
        },
    )
    result = audit.audit_baseline(audit.Reader(), report)[0]
    assert result["attempted"] == 2
    assert result["failed"] == 1
    assert result["attempted_targets"] == 2
    assert result["inventory_rows"] == 0
    assert result["term_fa"] == 2
    assert result["summary_mismatches"] == {}


def test_inventory_detects_changed_bytes_with_same_size(tmp_path):
    artifact = tmp_path / "artifact.json"
    artifact.write_text("{}", encoding="utf-8")
    evidence = f"| `{artifact}` | 2 | timestamp | `{'0' * 64}` |"
    findings = audit.audit_inventory(audit.Reader(), evidence, [])
    assert findings["hash_findings"] == [
        {"path": str(artifact), "status": "changed_since_inventory"}
    ]


def test_reader_preserves_first_hash_when_a_live_artifact_changes(tmp_path):
    path = tmp_path / "live.json"
    path.write_text("{}", encoding="utf-8")
    reader = audit.Reader()
    reader.read(path)
    initial = reader.fingerprints[str(path)]["sha256"]
    path.write_text("[]", encoding="utf-8")
    reader.read(path)
    fingerprint = reader.fingerprints[str(path)]
    assert fingerprint["first_sha256"] == initial
    assert fingerprint["sha256"] != initial
    assert not fingerprint["stable_across_reads"]


def test_missing_context_targets_remain_in_full_denominator():
    base = [
        {
            "id": "paired",
            "reference": "Alpha Beta",
            "target_terms": ["Alpha", "Beta"],
            "hypothesis": "alpha Beta",
            "context_terms": ["Alpha"],
            "audio_sha256": "audio",
            "context_sha256": "context",
        }
    ]
    final = [{**base[0], "hypothesis": "Alpha Beta"}]
    score = audit.score(
        final[0]["reference"],
        final[0]["hypothesis"],
        final[0]["target_terms"],
        final[0]["context_terms"],
    )
    paired = audit.compare_rows(base, final)
    assert score["target_hits"] == score["target_count"] == 2
    assert paired["available_targets"] == paired["conditional_hits"] == 1
    assert paired["paired_identities_match"]


def test_larger_inventory_can_raise_raw_fa_without_any_new_insertions():
    small = audit.score("ordinary text", "ordinary text Extra", [], [])
    large = audit.score("ordinary text", "ordinary text Extra", [], ["Extra"])
    assert small["term_fa"] == 0 and large["term_fa"] == 1
    row = {
        "id": "same",
        "reference": "ordinary text",
        "hypothesis": "ordinary text Extra",
        "target_terms": [],
        "context_terms": ["Extra"],
    }
    paired = audit.compare_rows([row], [row])
    assert paired["new_fa"] == 0
    assert paired["retained_fa"] == 1


def test_interrupted_raw_records_without_summary_are_visible(tmp_path):
    record = {
        "status": "ok",
        "reference": "a b",
        "hypothesis": "a",
        "target_terms": [],
        "context_terms": [],
        "fresh_end_to_end_ms": 100,
    }
    (tmp_path / "fixture--acoustics.jsonl").write_text(json.dumps(record), encoding="utf-8")
    report_path = tmp_path / "report.json"
    write_json(
        report_path,
        {
            "status": "interrupted",
            "results": [],
            "plan": {"datasets": [{"dataset": "fixture", "selected_count": 240}]},
        },
    )
    result = audit.audit_unlisted_partial(audit.Reader(), report_path)[0]
    assert result["planned_rows"] == 240
    assert result["successful"] == result["retained_rows"] == 1
    assert result["word_errors"] == 1
    assert result["reference_words"] == 2
    assert result["state"] == "interrupted"
    assert result["pending_rows"] == 239


def test_partial_tail_is_visible_and_interior_corruption_is_rejected(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"id": 1}\n{"id":', encoding="utf-8")
    reader = audit.Reader()
    assert reader.rows(path, allow_partial_tail=True) == [{"id": 1}]
    assert reader.fingerprints[str(path)]["truncated_tail_lines"] == 1
    with pytest.raises(json.JSONDecodeError):
        reader.rows(path)
    path.write_text('{"id":\n{"id": 2}\n', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        reader.rows(path, allow_partial_tail=True)


def test_missing_external_preparation_is_not_filled_with_zero(tmp_path):
    metric = {
        "target_hits": 0,
        "target_count": 0,
        "term_fa": 0,
        "word_errors": 0,
        "reference_words": 1,
    }
    rows = [
        {
            "phase": "first_request",
            "context_mode": "fresh",
            "wall_ms": 100,
            "context_preparation_ms": None,
            "quality": metric,
        },
        {
            "phase": "subsequent_request",
            "context_mode": "cached",
            "wall_ms": 10,
            "context_preparation_ms": 200,
            "quality": metric,
        },
    ]
    write_json(
        tmp_path / "performance-gpu/fixture-dev12.json", {"status": "partial", "records": rows}
    )
    result = audit.audit_performance(audit.Reader(), tmp_path)
    assert result[0]["request_ms"]["n"] == 1
    assert result[0]["request_with_preparation_ms"]["n"] == 0
    assert result[0]["request_with_preparation_ms"]["p95"] is None
    assert result[1]["request_with_preparation_ms"]["p95"] == 210
    assert result[1]["status"] == "partial"


def test_decoder_cached_replays_deduplicate_historical_network_calls(tmp_path):
    stage = {
        "text": "a",
        "latency_ms": 0.5,
        "chat_events": [{"key": "same-call", "historical_network_ms": 1000}],
    }
    rows = [{"reference": "a", "target_terms": [], "context_terms": [], "baseline": stage}] * 2
    summary = {
        "baseline": {
            "term_hits": 0,
            "term_targets": 0,
            "false_terms": 0,
            "word_errors": 0,
            "reference_words": 2,
        }
    }
    for name in [
        "pilot-phone-dev-final.json",
        "pilot-phone-test-final.json",
        "controls-context-test-final.json",
        "controls-phone-dev-canonical.json",
        "controls-phone-test-canonical.json",
        "trie-dev.json",
        "trie-test.json",
    ]:
        write_json(tmp_path / "decoder-real" / name, {"rows": rows, "summary": summary})
    for name in ["controls-dev-r8-r9-llm-app.json", "controls-test-r8-r9-llm-app.json"]:
        write_json(tmp_path / "decoder-controls" / name, {"rows": rows, "summary": summary})
    result = audit.audit_decoders(audit.Reader(), tmp_path)[0]
    assert result["stage_ms"] == {"n": 2, "p50": 0.5, "p95": 0.5}
    assert result["historical_network_ms"] == {"n": 1, "p50": 1000, "p95": 1000}
    assert result["summary_mismatches"] == {}
