"""Scientific input isolation and local-ensemble safety contracts."""

import importlib.util
import json
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "scripts/wildcard_s2.py"
SPEC = importlib.util.spec_from_file_location("wildcard_s2", SOURCE)
wildcard = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(wildcard)


def test_request_excludes_labels_and_source_identity():
    row = {
        "heard_text": "raw words",
        "reference": "SECRET_REFERENCE",
        "target_terms": ["SECRET_TARGET"],
        "speaker": "SECRET_SPEAKER",
        "id": "SECRET_ID",
        "lexical_misses": ["SECRET_MISS"],
        "context": {
            "summary": "prior summary",
            "terms": [{"text": "Python", "weight": 1}],
            "snippets": ["past speech"],
        },
    }
    prompt = json.dumps(wildcard.messages(row))
    assert "SECRET" not in prompt
    assert json.loads(wildcard.messages(row)[1]["content"]) == {
        "whisper": "raw words",
        "context": {"summary": "prior summary", "terms": ["Python"], "prior_text": "past speech"},
    }


def test_multi_request_drops_acoustic_cache_metadata():
    raw = {"heard_text": "raw", "context": {"terms": []}}
    multi = {
        "id": "SECRET_ID",
        "reference": "SECRET_REFERENCE",
        "parakeet": {"text": "second"},
        "nbest": {"nbest": [["third", -0.1]]},
    }
    prompt = json.dumps(wildcard.messages(raw, multi))
    assert "SECRET" not in prompt
    assert "second" in prompt and "third" in prompt


def test_disagreement_ignores_punctuation_and_case():
    assert (
        wildcard.disagreement("Use PYTHON, please.", {"parakeet": {"text": "use Python please"}})
        == 0
    )
    assert wildcard.disagreement("", {"parakeet": {"text": ""}}) == 0


def test_vote_requires_independent_context_support_and_preserves_whitespace():
    assert (
        wildcard.context_vote("Use   age tea pea, please.", "Use HTTP, please.", ["HTTP"])
        == "Use   HTTP, please."
    )
    raw = "Use this useful thing, please."
    assert wildcard.context_vote(raw, "Use another useful thing please.", ["HTTP"]) == raw
    assert (
        wildcard.context_vote("Use HTTProxy please", "Use HTTP please", ["HTTP"])
        == "Use HTTP please"
    )


def test_vote_refuses_large_rewrites_insertions_and_case_only():
    raw = "one two three four five six seven eight nine"
    assert wildcard.context_vote(raw, "HTTP", ["HTTP"]) == raw
    assert wildcard.context_vote("Use please", "Use HTTP please", ["HTTP"]) == "Use please"
    assert (
        wildcard.context_vote("use http please", "use HTTP please", ["HTTP"]) == "use http please"
    )


def test_vote_empty_transcripts_and_term_boundaries():
    assert wildcard.context_vote("", "HTTP", ["HTTP"]) == ""
    assert wildcard.context_vote("x", "", ["HTTP"]) == "x"
    assert wildcard.context_vote("Use thing", "Use HTTPServer", ["HTTP"]) == "Use thing"
