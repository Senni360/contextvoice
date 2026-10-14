import json

import pytest

from contextvoice.oneshot import build_context, parse_response
from contextvoice.oneshot.structured import ResponseError


def example():
    return {"text": "Rename useState now.", "spans": [{
        "start": 7, "end": 15, "text": "useState", "heard": "you state",
        "candidates": ["useState", "use state"], "confidence": 0.6,
    }]}


def test_views():
    result = parse_response(json.dumps(example()))
    assert result.render("corrected") == "Rename useState now."
    assert result.render("plain") == "Rename you state now."
    assert result.render("annotated") == 'Rename you state [maybe:["useState", "use state"]] now.'


@pytest.mark.parametrize("change", [
    {"start": True}, {"end": 16}, {"start": -1}, {"end": 7},
    {"confidence": True}, {"confidence": float("nan")}, {"confidence": 1.1},
    {"text": "UseState"}, {"candidates": ["use state"]},
    {"candidates": ["useState", "useState"]}, {"heard": ""},
])
def test_malformed_span_rejected(change):
    obj = example()
    obj["spans"][0].update(change)
    with pytest.raises(ResponseError):
        parse_response(json.dumps(obj))


def test_duplicate_keys_and_fences_rejected():
    for raw in ['{"text":"a","text":"b","spans":[]}', '```json\n{}\n```']:
        with pytest.raises(ResponseError):
            parse_response(raw)


def test_overlap_and_wrong_duplicate_anchor_rejected():
    obj = example()
    obj["spans"] *= 2
    with pytest.raises(ResponseError):
        parse_response(json.dumps(obj))
    obj = example()
    obj["text"] = "useState useState"
    obj["spans"][0].update(start=1, end=9)
    with pytest.raises(ResponseError):
        parse_response(json.dumps(obj))
    obj["spans"][0].update(start=9,end=17)
    assert parse_response(json.dumps(obj)).render("plain") == "useState you state"


def test_unicode_offsets():
    obj = example()
    obj["text"] = "🙂 useState"
    obj["spans"][0].update(start=2, end=10)
    assert parse_response(json.dumps(obj)).render("plain") == "🙂 you state"


def test_identifier_slice_rejected():
    with pytest.raises(ResponseError):
        parse_response(json.dumps({"text":"abc", "spans":[{
            "start":1,"end":2,"text":"b","heard":"bee","candidates":["b"],"confidence":0.5,
        }]}))


def test_context_rank_limits_and_label_isolation():
    ctx = {"terms": [{"text":"low","weight":1}, {"text":"Top","weight":3,"spoken_forms":["top"]}],
           "snippets":["prior"], "reference":"SECRET_LABEL", "summary":"SECRET_SUMMARY"}
    assert build_context(ctx,"terms") == {"terms":["Top","low"]}
    assert build_context(ctx,"terms+spoken-forms")["terms"][0] == ["Top","top"]
    ctx["terms"] *= 500
    assert len(json.dumps(build_context(ctx,"terms+messages")).encode()) <= 2200
    assert "SECRET" not in json.dumps(build_context(ctx,"terms+messages"))


def test_strict_prior_timestamp():
    ctx = {"terms":[],"snippets":["prior"]}
    prov = {"cutoff_at":"2026-01-01T10:00:00Z", "sent_text_as_reference":False,
            "messages":[{"created_at":"2026-01-01T09:59:59Z"}]}
    assert build_context(ctx,"terms+messages",prov)["prior_messages"] == ["prior"]
    prov["messages"][0]["created_at"] = prov["cutoff_at"]
    with pytest.raises(ValueError):
        build_context(ctx,"terms+messages",prov)


def test_plain_does_not_change_confident_case():
    assert parse_response('{"text":"rust React","spans":[]}').render("plain") == "rust React"
