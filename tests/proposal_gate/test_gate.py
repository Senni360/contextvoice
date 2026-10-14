"""Public synthetic fixtures; no network, GPU, recordings or user references."""
import json

import pytest

import contextvoice.resolve.proposal_gate as pg
from contextvoice.types import ContextBundle, Term, Transcript


@pytest.fixture
def distance(monkeypatch):
    monkeypatch.setattr(pg, "_distance", lambda heard, forms, language: 0.15)


def test_mixed_accept_abstain_and_offsets(distance):
    raw = "rename use state and cloud tomorrow"
    proposed = "rename useState and Claude tomorrow"
    result = pg.gate(raw, proposed)
    assert result.text == "rename useState and cloud tomorrow"
    assert len(result.decisions) == 2
    decision = result.rejected[0]
    assert raw[decision.start:decision.end] == "cloud"
    assert decision.span.proposed == "Claude"
    assert decision.reason == "unknown_token_abstain"
    assert json.loads(json.dumps(result.to_dict()))["text"] == result.text


@pytest.mark.parametrize("heard,proposed", [
    ("use state", "useState"), ("Auth Provider", "AuthProvider"),
    ("user_name", "userName"), ("whisper", "Whisper"),
    ("hello", "Hello."), ("hello!", "Hello?"),
])
def test_case_identifier_and_sentence_format(heard, proposed):
    result = pg.gate(heard, proposed)
    assert result.text == proposed
    assert all(d.reason == "safe_case_format" for d in result.decisions)


@pytest.mark.parametrize("heard,proposed", [
    ("1.2", "12"), ("a-b", "ab"), ("foo/bar", "foobar"),
    ("../file", "file"), ("can't", "cant"), ("a+b", "ab"),
    ("a;b", "ab"), ("foo.ts", "foots"),
    ("1 2", "12"), ("call(a,b)", "call(a b)"),
    ("call(a b)", "call(a,b)"),
])
def test_code_structure_is_not_sound_support(monkeypatch, heard, proposed):
    monkeypatch.setattr(pg, "_distance", lambda *args: 0.0)
    assert pg.gate(heard, proposed).text == heard


def test_context_spelling_support_never_overrides_distance(monkeypatch):
    monkeypatch.setattr(pg, "_distance", lambda *args: 0.9)
    ctx = ContextBundle(terms=[Term("Claude", ["cloud"])])
    result = pg.gate("cloud", "Claude", ctx)
    assert result.text == "cloud"
    assert result.decisions[0].known_token


def test_known_and_unknown_thresholds(distance):
    assert pg.gate("cloud", "Claude").text == "cloud"
    for ctx in [ContextBundle(terms=[Term("Claude")]),
                {"snippets": ["Prior work uses Claude."]}]:
        result = pg.gate("cloud", "Claude", ctx)
        assert result.text == "Claude"
        assert result.decisions[0].phonetic_distance == 0.15


def test_unknown_high_sound_support(monkeypatch):
    monkeypatch.setattr(pg, "_distance", lambda *args: 0.10)
    assert pg.gate("cloud", "Claude").text == "Claude"


def test_missing_phonetics_abstains(monkeypatch):
    monkeypatch.setattr(pg, "_distance", lambda *args: None)
    result = pg.gate("cloud", "Claude")
    assert result.text == "cloud"
    assert result.rejected[0].reason == "phonetics_unavailable"


@pytest.mark.parametrize("callback,status,reason", [
    (lambda span: None, "unavailable", "acoustic_abstain"),
    (lambda span: pg.AcousticEvidence(True, False), "unmeasured", "acoustic_abstain"),
    (lambda span: pg.AcousticEvidence(False, True), "measured", "acoustic_veto"),
    (lambda span: {"accepted": "true", "measured": True}, "invalid", "acoustic_abstain"),
    (lambda span: {"accepted": True, "measured": True, "audio_mean_delta": float("nan")}, "invalid", "acoustic_abstain"),
])
def test_acoustic_fail_closed(distance, callback, status, reason):
    result = pg.gate("cloud", "Claude", acoustic=callback)
    assert result.text == "cloud"
    assert result.rejected[0].acoustic_status == status
    assert result.rejected[0].reason == reason


def test_callback_error_cannot_leak(distance):
    def callback(span):
        raise RuntimeError("PRIVATE_SENTINEL")
    result = pg.gate("cloud", "Claude", acoustic=callback)
    assert "PRIVATE_SENTINEL" not in json.dumps(result.to_dict())
    assert result.rejected[0].acoustic_status == "error"


def test_measured_acoustic_relaxes_distance(distance):
    calls = []
    def callback(span):
        calls.append(span)
        return {"accepted": True, "measured": True, "audio_mean_delta": 0.5,
                "debug_private": "PRIVATE_SENTINEL"}
    result = pg.gate("cloud", "Claude", acoustic=callback)
    assert result.text == "Claude"
    assert calls[0].heard == "cloud"
    assert "PRIVATE_SENTINEL" not in json.dumps(result.to_dict())


def test_safe_case_skips_acoustic_callback():
    def callback(span):
        raise AssertionError("unnecessary audio verification")
    assert pg.gate("whisper", "Whisper", acoustic=callback).text == "Whisper"


@pytest.mark.parametrize("raw,proposed", [("hello", "hello new"), ("hello new", "hello")])
def test_insert_delete_no_heard_support(raw, proposed):
    assert pg.gate(raw, proposed).text == raw
    assert pg.gate(raw, proposed, acoustic=lambda s: pg.AcousticEvidence(True, True)).text.strip() == proposed


def test_long_semantic_edit_abstains(monkeypatch):
    monkeypatch.setattr(pg, "_distance", lambda *args: 0.0)
    raw = " ".join(["heard"] * 13)
    result = pg.gate(raw, " ".join(["new"] * 13))
    assert result.text == raw
    assert result.rejected[0].reason == "span_too_long"


def test_repr_hides_private_fields(distance):
    result = pg.gate("PRIVATE_HEARD_SENTINEL", "PRIVATE_PROPOSED_SENTINEL")
    assert "PRIVATE_" not in repr(result)
    assert "PRIVATE_" not in repr(result.decisions)


def test_identity_transcript_and_whitespace():
    assert pg.gate(Transcript("same  words"), "same words").text == "same  words"
    assert pg.gate("", "").decisions == []


@pytest.mark.parametrize("kwargs", [
    {"unknown_max_distance": float("nan")}, {"known_max_distance": 2},
    {"max_span_tokens": 0}, {"max_span_tokens": True}, {"language": ""},
])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        pg.GateConfig(**kwargs)


def test_real_public_g2p_smoke():
    result = pg.gate("you state", "useState", ContextBundle(terms=[Term("useState", ["use state"])]))
    assert result.text == "useState"
    assert result.decisions[0].phonetic_distance is not None


@pytest.mark.parametrize("text,language", [
    ("please change the parser", "en"), ("ik wil dit met de parser", "nl"),
    ("ik wil the parser", "mixed"), ("JSONParser", "unknown"),
])
def test_language_heuristic(text, language):
    assert pg.detect_clip_language(text) == language


def test_dutch_auto_uses_dutch_g2p(monkeypatch):
    languages = []
    def distance(heard, forms, language):
        languages.append(language)
        return 0.05
    monkeypatch.setattr(pg, "_distance", distance)
    result = pg.gate("ik wil flauw", "ik wil Flow", config=pg.GateConfig(language="auto"))
    assert result.text == "ik wil Flow"
    assert languages == ["nl"]


def test_mixed_auto_abstains_on_semantic_edits():
    result = pg.gate("ik wil the cloud", "ik wil the Claude", config=pg.GateConfig(language="auto"))
    assert result.text == "ik wil the cloud"
    assert result.rejected[0].reason == "language_abstain"
