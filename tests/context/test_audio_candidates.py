"""Offline span finding/proposal contracts; no model download or GPU."""

from dataclasses import asdict

import pytest

from contextvoice.context.audio_candidates import (
    AudioProposalConfig,
    gate_proposals,
    phone_proposals,
    uncertain_spans,
    union_proposals,
)
from contextvoice.types import ContextBundle, Term, Transcript, WordHyp


def transcript(text, probs=None):
    words = []
    cursor = 0
    for i, label in enumerate(text.split()):
        words.append(WordHyp(label, i * 0.5, (i + 1) * 0.5, (probs or [])[i] if probs else 0.9))
        cursor += len(label) + 1
    return Transcript(text, words)


def test_uncertainty_is_reference_free_and_prioritizes_low_confidence():
    tr = transcript("Try Pranilla and night objects.", [0.9, 0.2, 0.9, 0.6, 0.9])
    ctx = ContextBundle([Term("Pernilla"), Term("NITE")])
    before = asdict(tr)
    spans = uncertain_spans(tr, ctx, AudioProposalConfig())
    assert spans[0]["heard"] == "Pranilla"
    assert spans[0]["audio_start"] == pytest.approx(0.38)
    assert spans[0]["audio_end"] == pytest.approx(1.12)
    assert any(s["heard"] == "night" for s in spans)
    assert all(tr.text[s["start"] : s["end"]] == s["heard"] for s in spans)
    assert asdict(tr) == before


def test_confident_content_still_slides_but_known_terms_and_negation_are_protected():
    tr = transcript("Never change NITE or night objects.")
    spans = uncertain_spans(tr, ContextBundle([Term("NITE")]), AudioProposalConfig())
    assert any(s["heard"] == "night" for s in spans)
    assert all(
        "Never" not in s["heard"] and "NITE" not in s["heard"] and "or" not in s["heard"].split()
        for s in spans
    )


def test_missing_bad_or_unaligned_timestamps_fail_closed():
    ctx = ContextBundle([Term("NITE")])
    assert not uncertain_spans(Transcript("night"), ctx, AudioProposalConfig())
    assert not uncertain_spans(
        Transcript("night", [WordHyp("other", 0, 1, 0.2)]), ctx, AudioProposalConfig()
    )
    assert not uncertain_spans(
        Transcript("night", [WordHyp("night", 0, 0, 0.2)]), ctx, AudioProposalConfig()
    )


def test_phone_candidates_only_name_supplied_terms_without_selection():
    tr = transcript("Try knight objects.", [0.9, 0.2, 0.9])
    ctx = ContextBundle([Term("NITE"), Term("other")])
    spans = uncertain_spans(tr, ctx, AudioProposalConfig())
    proposals = phone_proposals(tr, ctx, spans, AudioProposalConfig())
    assert any(p["heard"] == "knight" and p["candidate"] == "NITE" for p in proposals)
    assert all(p["candidate"] in {"NITE", "other"} for p in proposals)
    assert tr.text == "Try knight objects."
    assert all("embedding_cosine" not in p for p in proposals)


def test_union_retains_baseline_feature_values_and_offsets():
    base = {
        "start": 0,
        "end": 5,
        "heard": "night",
        "candidate": "NITE",
        "similarity": 0.9,
        "generators": ["broad"],
    }
    added = {
        **base,
        "similarity": 0.1,
        "generators": ["broad", "audio-window"],
        "origin": "audio-window",
    }
    result = union_proposals([base], [added])
    assert len(result) == 1
    assert result[0]["similarity"] == 0.9
    assert "audio-window" in result[0]["generators"]
    assert "origin" not in result[0]


def test_frozen_proposal_gate_keeps_baseline_and_rejects_weak_new_sources():
    base = {"generators": ["broad"]}
    low = {
        "origin": "audio-window",
        "span_rank": 0,
        "source_rank": 1,
        "span_probability": 0.2,
        "embedding_cosine": 0.6,
    }
    good = {**low, "embedding_cosine": 0.8}
    assert gate_proposals([base, low, good]) == [base, good]
    assert gate_proposals([base, good], max_probability=0.1) == [base]


@pytest.mark.parametrize(
    "kwargs", [{"max_spans": 0}, {"batch_size": True}, {"low_probability": float("nan")}]
)
def test_invalid_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        AudioProposalConfig(**kwargs)
