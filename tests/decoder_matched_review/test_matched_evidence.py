"""Offline evidence acceptance and adversarial phone-independence checks."""

import json
import socket
import sys
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from contextvoice.decoder.controls import conservative_config
from contextvoice.decoder.matched import common_candidates, select_common
from contextvoice.types import ContextBundle, Term, Transcript, WordHyp

from .audit import ARTIFACTS, contains, independent_score, prepared_rows, read, run


@pytest.mark.parametrize(
    "text,term,expected",
    [
        ("useStateExtra", "useState", False),
        ("_useState", "useState", False),
        ("éuseState", "useState", False),
        (" useState!", "useState", True),
        ("C++", "C++", True),
        ("foo.tsx", "foo.ts", False),
    ],
)
def test_independent_literal_metric_boundaries(text, term, expected):
    assert contains(text, term) is expected


def test_independent_wer_normalizes_unicode_without_stripping_symbols():
    row = {
        "reference": "ＦＯＯ can't C++",
        "target_terms": [],
        "context_terms": [],
        "output": {"text": "foo cant C"},
    }
    assert independent_score(row, "output")["word_errors"] == 1
    assert independent_score(row, "output")["reference_words"] == 3


class ForbiddenPhones:
    def __getattribute__(self, name):
        raise AssertionError("no-phone selection accessed acoustic evidence")


def choose_alternative(messages, **kwargs):
    payload = json.loads(messages[-1]["content"])
    assert set(payload) == {"context", "utterance", "spans"}
    return SimpleNamespace(
        text=json.dumps(
            {"choices": [{"span_id": s["span_id"], "candidate_id": 1} for s in payload["spans"]]}
        )
    )


def input_pair():
    return (
        Transcript(
            "  auth provide, please!\n",
            [
                WordHyp("auth", 0, 0.5, 0.2),
                WordHyp("provide,", 0.5, 1, 0.2),
                WordHyp("please!", 1, 1.5, 0.99),
            ],
        ),
        ContextBundle([Term("AuthProvider", ["auth provider"], ipa="a b")]),
    )


def test_no_phone_route_cannot_access_phones_or_pronunciation(monkeypatch):
    from contextvoice import phonetics

    monkeypatch.setattr(phonetics, "g2p", lambda *a: pytest.fail("invented phone proxy"))
    monkeypatch.setattr(phonetics, "phone_distance", lambda *a: pytest.fail("phone distance"))
    transcript, ctx = input_pair()
    config = conservative_config()
    common = common_candidates(transcript, ctx, config)
    saved = asdict(common)
    decoded, audit = select_common(
        common,
        ForbiddenPhones(),
        ctx,
        config,
        "fixture",
        phone_route=False,
        chat_fn=choose_alternative,
    )
    assert decoded.rich.plain() == "  AuthProvider, please!\n"
    assert audit == [] and asdict(common) == saved


def test_context_ipa_and_asr_text_cannot_substitute_for_missing_recognized_phones():
    transcript, ctx = input_pair()
    config = conservative_config(min_phone_coverage=0.05)
    common = common_candidates(transcript, ctx, config)
    assert any(s.ambiguous for s in common.spans)
    decoded, audit = select_common(
        common,
        None,
        ctx,
        config,
        "fixture",
        phone_route=True,
        chat_fn=lambda *a, **k: pytest.fail("missing phones must not query"),
    )
    assert decoded.rich.plain() == transcript.text
    assert audit and all(not row["local_phone_evidence"] for row in audit)
    assert decoded.decisions == []


def test_matched_protocol_rejects_test_tuning_before_loading_rows(tmp_path, monkeypatch):
    import decoder_matched_protocol as protocol

    arguments = ["protocol", "--stage", "tune", "--split", "test"]
    for name in ("manifest", "pairs", "frozen", "output"):
        arguments += ["--" + name, str(tmp_path / (name + ".json"))]
    monkeypatch.setattr(sys, "argv", arguments)
    monkeypatch.setattr(
        protocol, "load_pairs", lambda *a: pytest.fail("TEST cannot enter selection")
    )
    with pytest.raises(SystemExit) as error:
        protocol.main()
    assert error.value.code == 2


@pytest.mark.skipif(
    not ARTIFACTS.exists(), reason="external saved experiment artifacts unavailable"
)
def test_saved_report_labels_must_match_exact_manifest_rows():
    report = read(ARTIFACTS / "matched-controls69-llm-app.json")
    report["rows"][0]["reference"] += " forged reference"
    with pytest.raises(AssertionError):
        prepared_rows(report)


@pytest.mark.skipif(
    not ARTIFACTS.exists(), reason="external saved experiment artifacts unavailable"
)
def test_full_saved_evidence_reproduces_without_network_or_live_chat(monkeypatch):
    from contextvoice import llm

    def forbidden(*args, **kwargs):
        pytest.fail("review must never execute a network or fresh model call")

    monkeypatch.setattr(llm, "chat", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    result = run()
    assert result["fresh_calls"] == 0 and result["exact_request_keys_reconstructed"] == 91
    coding = result["reports"]["matched-heldout171-llm-app.json"]
    assert len(coding["differences"]["changed_rows"]) == 16
    assert coding["differences"]["phone_only_targets"] == []
    assert len(coding["differences"]["no_phone_only_targets"]) == 4
    scores = coding["independent_scores"]
    assert [
        scores[f]["term_hits"]
        for f in ("baseline", "aliases", "common_no_phone_llm", "common_phone_llm")
    ] == [22, 129, 140, 136]
    assert [
        scores[f]["false_terms"]
        for f in ("baseline", "aliases", "common_no_phone_llm", "common_phone_llm")
    ] == [8, 18, 32, 20]
    assert [
        scores[f]["word_errors"]
        for f in ("baseline", "aliases", "common_no_phone_llm", "common_phone_llm")
    ] == [815, 636, 602, 620]
    controls = read(ARTIFACTS / "matched-controls69-llm-app.json")
    negatives = [r for r in controls["rows"] if not r["target_terms"]]
    assert len(negatives) == 54
    for row in negatives:
        for field in ("common_no_phone_llm", "common_phone_llm"):
            assert row[field]["chat_events"] == []
            assert independent_score(row, field)["false_terms"] == 0
