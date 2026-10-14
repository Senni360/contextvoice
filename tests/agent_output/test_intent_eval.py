"""Synthetic provenance/leakage/failure tests, offline and GPU-free."""

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from intent_eval_common import (
    TAG,
    build_messages,
    english_forced,
    infer,
    language_group,
    private_path,
    reference_terms,
    score,
    validate_prior_context,
)
from intent_eval_prepare import select_cohort


def item():
    return {
        "id": "public-1", "split": "test", "raw": "rename you state", "corrected": "rename you state",
        "recorded_at": "2026-10-14T10:00:00+00:00", "duration_s": 5,
        "context_provenance": {"status": "inferred_prior_thread", "cutoff_at": "2026-10-14T09:59:50+00:00",
                               "message_count": 1, "messages": [{"created_at": "2026-10-14T09:58:00+00:00"}]},
        "context": {"summary": "React project", "snippets": ["The hook is useState."],
                    "terms": [{"text": "useState", "spoken_forms": ["use state"]}]},
        "gate_result": {"heard": "rename you state", "text": "rename you state", "decisions": [
            {"span": {"start": 7, "end": 16, "heard": "you state", "proposed": "useState"}, "accepted": False}]},
        "reference_exclude_families": ["app", "openai"], "term_inventory": ["useState", "useEffect"],
        "reference": {"label_tier": "silver", "text": "rename useState", "target_terms": ["useState"],
                      "provenance": {"agreeing_families": ["elevenlabs", "microsoft"],
                                     "app_text_used_as_label": False, "t3_sent_text_used_as_label": False}},
    }


@pytest.mark.parametrize("mode", ["raw", "corrected", "agent"])
def test_prompts_ignore_reference_and_future_answer_fields(mode):
    row = item()
    original = build_messages(row, mode)
    changed = copy.deepcopy(row)
    changed.update(reference={"text": "PRIVATE_ANSWER_SENTINEL"}, target_terms=["LEAK_SENTINEL"],
                   sent_text="FUTURE_ANSWER", gold="GOLD_ANSWER", post_processed_text="APP_ANSWER")
    changed["context"]["reference_text"] = "CONTEXT_LABEL_LEAK"
    assert build_messages(changed, mode) == original
    payload = json.loads(original[1]["content"])
    assert set(payload) == {"instruction", "prior_context"}
    assert "maybe" in payload["instruction"] if mode == "agent" else "maybe" not in payload["instruction"]


@pytest.mark.parametrize("mutation", [
    lambda r: r["context_provenance"].update(status="no_prior_association"),
    lambda r: r["context_provenance"].update(message_count=0),
    lambda r: r["context_provenance"].update(cutoff_at="2026-10-14T10:00:00+00:00"),
    lambda r: r["context_provenance"]["messages"][0].update(created_at="2026-10-14T10:00:00+00:00"),
    lambda r: r["context_provenance"]["messages"][0].update(updated_at="2026-10-14T10:00:00+00:00"),
    lambda r: r.update(recorded_at="2026-10-14T10:00:00"),
    lambda r: r.update(context={}),
])
def test_current_future_missing_context_is_rejected(mutation):
    row = item()
    mutation(row)
    with pytest.raises(ValueError):
        validate_prior_context(row)


def test_requests_stay_bounded():
    row = item()
    row["raw"] = "long " * 3000
    with pytest.raises(ValueError, match="byte budget"):
        build_messages(row, "raw")


def test_language_preserved_and_english_forced_errors_excluded():
    row = item()
    row["language"] = "nl"
    assert language_group(row) == "dutch"
    assert not english_forced(row)
    assert build_messages(row, "raw")
    row["language_forced"] = "en"
    assert reference_terms(row) is None
    with pytest.raises(ValueError, match="English-forced"):
        build_messages(row, "raw")
    assert language_group({"language": "undetermined", "raw": "this is English"}) == "unknown"
    assert language_group({"raw": "ik wil het met de code"}) == "dutch"
    assert language_group({"raw": "ik wil het with the code"}) == "mixed"


def test_live_wrapper_calls_shared_chat_with_tag_and_schema_only():
    captured = {}
    def chat(messages, model, **kwargs):
        captured.update(messages=messages, model=model, **kwargs)
        return SimpleNamespace(text='{"identifiers":["useState","useState"]}', cost_usd=.01,
                               request_latency_ms=20, provider="public-fixture")
    result = infer(item(), "agent", "openai/gpt-6.1-sol", chat_fn=chat)
    assert result["status"] == "ok" and result["identifiers"] == ["useState"]
    assert captured["tag"] == TAG and captured["budget_usd"] == 4
    assert captured["max_tokens"] == 512 and captured["response_schema"]["required"] == ["identifiers"]
    assert result["latency_kind"] == "text_agent_client_wall"


@pytest.mark.parametrize("output", ['{"identifiers":"x"}', '{"identifiers":[""]}',
                                   '{"identifiers":[],"explanation":"private"}', 'malformed private'])
def test_invalid_response_does_not_get_partial_success_or_logged_payload(output):
    result = infer(item(), "raw", "openai/gpt-6.1-sol", chat_fn=lambda *a, **k: SimpleNamespace(text=output, cost_usd=0))
    assert result["status"] == "failed" and result["identifiers"] == []
    assert "private" not in json.dumps(result)


def test_provider_error_echo_is_sanitized():
    def chat(*a, **k):
        raise RuntimeError("PRIVATE_TRANSCRIPT api_secret_in_provider_error")
    result = infer(item(), "raw", "openai/gpt-6.1-sol", chat_fn=chat)
    assert result["error_kind"] == "provider_failure"
    assert "PRIVATE_TRANSCRIPT" not in json.dumps(result)


@pytest.mark.parametrize("families", [["openai", "elevenlabs"], ["microsoft"], ["app", "microsoft"]])
def test_dependent_or_single_family_silver_cannot_score(families):
    row = item()
    row["reference"]["provenance"]["agreeing_families"] = families
    assert reference_terms(row) is None


def test_scored_agent_family_is_also_excluded_for_common_matched_cohort():
    row = item()
    row["reference"]["provenance"]["agreeing_families"] = ["anthropic", "microsoft"]
    result = score([row], [], models=["openai/test", "anthropic/test"])
    assert all(r["scored_n"] == 0 for r in result["results"])


def test_disagreeing_excluded_family_must_not_participate_in_silver_either():
    row = item()
    row["reference"]["provenance"]["available_families"] = ["openai", "elevenlabs", "microsoft"]
    assert reference_terms(row) is None


def test_missing_and_failed_calls_stay_in_denominator_even_controls():
    row = item()
    control = copy.deepcopy(row)
    control.update(id="public-control")
    control["reference"].update(text="continue", target_terms=[])
    records = [{"id": row["id"], "mode": "raw", "model": "openai/test", "status": "ok",
                "identifiers": ["useState", "unmatched"], "client_latency_ms": 10}]
    report = score([row, control], records, models=["openai/test"])
    raw = next(r for r in report["results"] if r["mode"] == "raw" and r["language_group"] == "all")
    assert raw["attempted_n"] == raw["scored_n"] == 2
    assert raw["failure_n"] == 1 and raw["target_hits"] == raw["target_count"] == 1
    assert raw["identifier_set_matches"] == 0
    assert raw["extra_identifier_disagreements"] == 1
    assert raw["zero_target_items_n"] == 1 and raw["zero_target_set_matches"] == 0
    assert raw["latency_success_n"] == 1
    missing = next(r for r in report["results"] if r["mode"] == "agent" and r["language_group"] == "all")
    assert missing["failure_n"] == 2 and missing["target_hits"] == 0
    assert report["genuine_wrong_changes"] is None


def test_gold_only_completed_nonempty_and_silver_gold_agreement():
    row = item()
    reviews = {"reviews": {row["id"]: {"completed": False, "actual_said": "rename useState"}}}
    assert reference_terms(row, gold_reviews=reviews) is None
    assert score([row], [], models=["openai/test"], gold_reviews=reviews)["label_tier"] == "pending_user_gold"
    reviews["reviews"][row["id"]]["completed"] = True
    records = [{"id": row["id"], "model": "openai/test", "mode": m, "status": "ok", "identifiers": ["useState"]}
               for m in ("raw", "corrected", "agent")]
    result = score([row], records, models=["openai/test"], gold_reviews=reviews)
    assert result["silver_to_gold"]["independent_silver_n"] == 1
    assert result["silver_to_gold"]["identifier_set_agreement"] == 1
    assert result["silver_to_gold"]["normalized_transcript_agreement"] == 1
    reviews["reviews"][row["id"]]["actual_said"] = "rename useEffect"
    result = score([row], records, models=["openai/test"], gold_reviews=reviews)
    assert result["silver_to_gold"]["identifier_set_agreement"] == 0


def test_selection_balances_available_languages_and_preserves_date_split():
    rows = []
    for split in ("dev", "test"):
        for language in ("en", "nl", "undetermined"):
            row = item()
            row.update(id=split+language, split=split, language=language, language_group=language_group({"language": language}))
            rows.append(row)
    selected = select_cohort(rows, 2, 3)
    assert len(selected) == 5
    assert sum(r["split"] == "test" for r in selected) == 3
    assert {r["language_group"] for r in selected if r["split"] == "dev"} == {"english", "dutch"}


def test_storage_rejects_repo_or_app_path():
    with pytest.raises(ValueError, match="D:/contextvoice-data"):
        private_path(Path(__file__))
