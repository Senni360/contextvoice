"""Offline real multilingual BPE/engine/native prompt boundaries; no acoustic model."""

import json
import socket
from types import SimpleNamespace

import numpy as np
import pytest

from contextvoice.asr.whisper import WhisperEngine, context_hints
from contextvoice.types import ContextBundle, Term

from .test_context_ablation import ablation, fixture, freeze


@pytest.fixture(scope="module")
def tokenizer():
    if not ablation.TOKENIZER.is_file():
        pytest.skip("Cached multilingual tokenizer asset missing; never download")
    # Missing dependencies or malformed assets must fail, not silently skip.
    return ablation.cached_tokenizer()


@pytest.fixture(autouse=True)
def forbid_network_and_acoustic_models(monkeypatch):
    from faster_whisper import WhisperModel

    def forbidden(*args, **kwargs):
        pytest.fail("Transport audit attempted network or acoustic model construction")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(WhisperModel, "__init__", forbidden)


def count(tokenizer, text):
    return len(tokenizer.encode(" " + text.strip(), add_special_tokens=False).ids) if text else 0


@pytest.mark.parametrize("tokens", [192, 193])
@pytest.mark.parametrize("without_timestamps", [False, True])
def test_joint_cap_boundary_in_engine_and_native_prompt(tokenizer, tokens, without_timestamps):
    # Whole hotword phrase has 95 real tokens. Summary adds 2 or 3 tokens;
    # character-prefilter prompt duplicates hotwords, yielding exactly 192/193.
    term = " ".join(["x"] * 95)
    summary = "a b" if tokens == 192 else "a b c"
    ctx = ContextBundle([Term(term)], summary=summary)
    original_prompt, original_hotwords = context_hints(ctx, 16)
    assert count(tokenizer, original_prompt) + count(tokenizer, original_hotwords) == tokens
    before = ablation.to_dict(ctx)
    calls = []

    def capture(audio, **kwargs):
        calls.append(kwargs)
        return iter([]), SimpleNamespace()

    # Only a capture object exists: no model, inference, device discovery or GPU.
    backend = SimpleNamespace(hf_tokenizer=tokenizer, transcribe=capture)
    engine = WhisperEngine(
        device="cpu", max_context_terms=16, backend_factory=lambda *a, **k: backend
    )
    try:
        engine.transcribe(np.zeros(1600, np.float32), ctx)
        info = ablation.hint_transport({"repo": ctx}, tokenizer)["repo"]["top16"]
        assert calls[0]["initial_prompt"] == info["engine_diagnostics"]["initial_prompt"]
        assert calls[0]["hotwords"] == info["engine_diagnostics"]["hotwords"]
        assert engine.hint_diagnostics == info["engine_diagnostics"]
        assert calls[0]["condition_on_previous_text"] is False
        assert info["fully_transported_terms"] == [term]
        assert calls[0]["initial_prompt"] == (original_prompt if tokens == 192 else summary)
        native = ablation.native_hint_payload(
            calls[0]["initial_prompt"],
            calls[0]["hotwords"],
            tokenizer,
            without_timestamps=without_timestamps,
        )
        assert native["combined_hint_tokens"] <= 192
        assert native["native_prompt_tokens"] + 248 <= 448
        assert native["native_payload_preserved"]
        engine.transcribe(np.zeros(1600, np.float32), None)
        assert calls[1]["initial_prompt"] is calls[1]["hotwords"] is None
        assert engine.hint_diagnostics["effective_terms"] == []
        assert ablation.to_dict(ctx) == before
    finally:
        engine.close()


def test_unicode_overflow_skips_whole_terms_and_scores_exact_membership(tokenizer):
    oversized = "命名空间变量" * 80  # Within char cap, over token cap.
    ctx = ContextBundle(
        [
            Term(oversized, weight=10),
            Term("StateProvider", weight=9),
            Term("space, comma", weight=8),
            Term(" StateProvider ", weight=7),
        ],
        summary="a " * 100,
    )
    before = ablation.to_dict(ctx)
    info = ablation.hint_transport({"repo": ctx}, tokenizer)
    top = info["repo"]["top64"]
    assert not top["character_prefilter"]["character_limited"]
    assert oversized in top["character_prefilter"]["retained_terms"]
    assert oversized in top["omitted_terms"]
    assert top["fully_transported_terms"] == ["StateProvider", "space, comma"]
    assert top["engine_diagnostics"]["initial_prompt_tokens"] == 48
    assert top["native"]["native_payload_preserved"]
    rows = [
        {
            "context_id": "repo",
            "target_terms": [oversized, "State", "StateProvider", "space, comma", "stateProvider"],
        }
    ]
    score = ablation.transport_coverage(rows, info)["top64"]
    assert score["requested"]["covered_occurrences"] == 3
    assert score["character_prefilter"]["covered_occurrences"] == 3
    assert score["fully_transported"]["covered_occurrences"] == 2
    assert score["fully_transported"]["complete_utterances"] == 0
    assert ablation.to_dict(ctx) == before


@pytest.mark.parametrize("max_terms", [16, 64])
def test_summary_and_accumulated_hotwords_fill_joint_budget_without_splitting(tokenizer, max_terms):
    oversized = " ".join(["x"] * 145)
    fitting = " ".join(["y"] * 144)
    ctx = ContextBundle(
        [Term(oversized, weight=3), Term(fitting, weight=2), Term("TailAPI", weight=1)],
        summary="a " * 100,
    )
    calls = []

    def capture(audio, **kwargs):
        calls.append(kwargs)
        return iter([]), SimpleNamespace()

    backend = SimpleNamespace(hf_tokenizer=tokenizer, transcribe=capture)
    engine = WhisperEngine(
        device="cpu", max_context_terms=max_terms, backend_factory=lambda *a, **k: backend
    )
    try:
        engine.transcribe(np.zeros(1600, np.float32), ctx)
        top = ablation.hint_transport({"repo": ctx}, tokenizer)["repo"][f"top{max_terms}"]
        assert not top["character_prefilter"]["character_limited"]
        assert top["fully_transported_terms"] == [fitting]
        assert top["omitted_terms"] == [oversized, "TailAPI"]
        assert engine.hint_diagnostics == top["engine_diagnostics"]
        assert calls[0]["hotwords"] == fitting
        assert top["native"]["initial_prompt_tokens"] == 48
        assert top["native"]["hotword_tokens"] == 144
        assert top["native"]["combined_hint_tokens"] == 192
        assert top["native"]["native_prompt_tokens"] == 196
    finally:
        engine.close()


def test_native_prompt_truncation_is_rejected_instead_of_claiming_transport(tokenizer):
    hotwords = " ".join(["x"] * 224)
    assert count(tokenizer, hotwords) == 224
    with pytest.raises(ValueError, match="changed/truncated"):
        ablation.native_hint_payload(None, hotwords, tokenizer)


def test_missing_local_asset_never_falls_back_to_download(tmp_path):
    with pytest.raises(FileNotFoundError, match="never download"):
        ablation.cached_tokenizer(tmp_path / "missing.json")


def test_audit_is_separate_reproducible_and_preserves_frozen_inputs(tmp_path, tokenizer):
    source, snapshot = fixture(tmp_path)
    data = json.loads((snapshot / "snapshot.json").read_text())
    data["holdout_policy"] = {"selected_ids": ["one"]}
    ablation.write_json(snapshot / "snapshot.json", data)
    freeze(snapshot)
    view = tmp_path / "production-view"
    ablation.build_view(source, snapshot, view)
    roots = [source, snapshot, view]
    before = {str(p): ablation.sha(p) for root in roots for p in root.rglob("*") if p.is_file()}
    report = ablation.audit_transport(
        source, snapshot, tmp_path / "audit.json", production_view=view
    )
    assert report["term_counts"]["production"]["top16"]["fully_transported"] == 1
    assert (
        report["coverage"]["all"]["standin"]["top16"]["fully_transported"]["covered_occurrences"]
        == 1
    )
    assert (
        report["coverage"]["all"]["production"]["top16"]["fully_transported"]["covered_occurrences"]
        == 0
    )
    assert report["inputs"]["tokenizer_sha256"] == ablation.sha(ablation.TOKENIZER)
    assert report["implementation_hashes"][ablation.__file__] == ablation.sha(ablation.__file__)
    again = ablation.audit_transport(
        source, snapshot, tmp_path / "audit-again.json", production_view=view
    )
    assert report == again
    assert before == {
        str(p): ablation.sha(p) for root in roots for p in root.rglob("*") if p.is_file()
    }
    with pytest.raises(FileExistsError):
        ablation.audit_transport(source, snapshot, tmp_path / "audit.json")
    with pytest.raises(ValueError, match="outside every frozen"):
        ablation.audit_transport(source, snapshot, snapshot / "new-audit.json")
