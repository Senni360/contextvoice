"""Offline checks for leakage, selection, private API integration, and GPU gating."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SCRIPTS = Path(__file__).parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from trie_turbo_protocol import STRENGTHS, balanced, choose_strength, no_pilot
from trie_turbo_run import DeadlineFilter, authorized, run

from contextvoice.decoder.bias import PrefixTrieBias, TokenBiasFilter
from contextvoice.decoder.whisper_adapter import configure_task
from contextvoice.types import ContextBundle, Term


def row(identifier, predictions, cohort="coding_dev", text="use Foo"):
    return {
        "id": identifier,
        "cohort": cohort,
        "text": text,
        "target_terms": ["Foo"] if cohort == "coding_dev" else [],
        "context": {"terms": [{"text": "Foo"}, {"text": "Bar"}]},
        "arms": {str(s): {"text": predictions[i]} for i, s in enumerate(STRENGTHS)},
    }


def test_added_false_terms_penalized_per_row_not_net_count():
    # A recovered target cannot pay for one new hallucinated contextual term.
    rows = [
        row("a", ["use foo", "use Foo Bar", "use foo", "use foo"]),
        row("b", ["Bar", "plain", "Bar", "Bar"], "negative_dev", "plain"),
    ]
    winner, totals = choose_strength(rows)
    assert winner == 0
    assert totals["0.5"]["added_false_terms"] == 1
    assert totals["0.5"]["objective"] == -1


def test_wer_tiebreak_then_zero():
    winner, _ = choose_strength([row("a", ["use Foo extra", "use Foo", "use Foo", "use Foo"])])
    assert winner == 0.5
    winner, _ = choose_strength([row("a", ["use Foo"] * 4)])
    assert winner == 0


def test_test_rows_and_missing_arms_cannot_select():
    with pytest.raises(ValueError, match="DEV-only"):
        choose_strength([row("a", ["use Foo"] * 4, "diagnostic_test")])
    item = row("a", ["use Foo"] * 4)
    del item["arms"]["2.0"]
    with pytest.raises(KeyError):
        choose_strength([item])


def test_pilot_exclusion_cross_written_spoken_and_audio(tmp_path):
    pilot_base, base = tmp_path / "pilot", tmp_path / "new"
    pilot_base.mkdir()
    base.mkdir()
    (pilot_base / "p.wav").write_bytes(b"pilot")
    for name, content in [
        ("id", b"different"),
        ("text", b"text"),
        ("audio", b"pilot"),
        ("ok", b"safe"),
    ]:
        (base / f"{name}.wav").write_bytes(content)
    pilot = [{"id": "id", "text": "useState", "spoken": "use state", "audio": "p.wav"}]
    items = [
        {"id": name, "audio": f"{name}.wav", "text": text, "spoken": "other"}
        for name, text in [
            ("id", "different"),
            ("text", "Use state!"),
            ("audio", "different"),
            ("ok", "safe"),
        ]
    ]
    kept, excluded = no_pilot(items, base, pilot, pilot_base)
    assert [r["id"] for r in kept] == ["ok"]
    assert [r["reasons"] for r in excluded] == [["id"], ["written_or_spoken"], ["audio_sha256"]]


def test_balanced_selection_fixed_and_covers_strata():
    rows = [{"id": str(i), "context_id": str(i % 3), "speaker": str(i % 2)} for i in range(60)]
    selected = balanced(rows, 12)
    assert selected == balanced(list(reversed(rows)), 12)
    assert len({r["id"] for r in selected}) == 12
    assert len({(r["context_id"], r["speaker"]) for r in selected}) == 6


def test_authorization_requires_explicit_valid_grant(tmp_path):
    path = tmp_path / "grant.json"
    with pytest.raises(PermissionError):
        authorized(path)
    path.write_text(json.dumps({"authorized": False}))
    with pytest.raises(PermissionError):
        authorized(path)
    path.write_text(json.dumps({"authorized": True, "expires_at": "2020-01-01T00:00:00Z"}))
    with pytest.raises(PermissionError, match="expired"):
        authorized(path)
    path.write_text(json.dumps({"authorized": True}))
    assert authorized(path)["authorized"]


def test_decode_deadline_stops_inside_private_loop(monkeypatch):
    import trie_turbo_run as runner

    monkeypatch.setattr(runner.time, "monotonic", lambda: 95)
    with pytest.raises(TimeoutError, match="inside decode"):
        DeadlineFilter(100).apply(None, None)
    DeadlineFilter(120).apply(None, None)


def test_test_requires_frozen_winner_before_importing_model(monkeypatch, tmp_path):
    import trie_turbo_run as runner

    protocol = tmp_path / "protocol.json"
    protocol.write_text("{}")
    monkeypatch.setattr(runner, "PROTOCOL", protocol)
    monkeypatch.setattr(runner, "FROZEN", tmp_path / "missing-winner.json")
    with pytest.raises(FileNotFoundError):
        run("test")


def test_incomplete_negative_controls_prevent_freeze(monkeypatch, tmp_path):
    import trie_turbo_run as runner

    monkeypatch.setattr(runner, "RUN", tmp_path)
    monkeypatch.setattr(runner, "FROZEN", tmp_path / "winner.json")
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text("{}")
    monkeypatch.setattr(runner, "PROTOCOL", protocol_path)
    item = row("coding", ["use Foo"] * 4)
    item["duration_seconds"] = 1
    for arm in item["arms"].values():
        arm["latency_ms"] = 1
    summary = runner.summarize(
        "dev",
        {"dev": [{"id": "coding"}], "controls": [{"id": "negative"}]},
        [{"status": "ok", "result": item}],
    )
    assert not summary["complete"]
    assert not runner.FROZEN.exists()


def test_beam_histories_masks_and_completed_phrase_reward():
    trie = PrefixTrieBias([([1, 2, 3], 1)], strength=2)
    logits = np.zeros((2, 10))
    logits[0, 2] = -np.inf
    logits[:, 8:] = 9
    hook = TokenBiasFilter(trie, sample_begin=2, text_token_limit=8)
    hook.apply(logits, np.array([[1, 2, 1], [1, 2, 7]]))
    assert np.isneginf(logits[0, 2])
    assert logits[1, 1] > logits[1, 2]  # full beam history, no state from previous beam
    assert np.all(logits[:, 8:] == 9)
    assert trie.sequence_bonus([1, 2, 3]) == pytest.approx(2)
    assert trie.sequence_bonus([1, 2, 7]) == pytest.approx(0)


@pytest.mark.skipif(importlib.util.find_spec("whisper") is None, reason="optional whisper")
def test_installed_private_api_with_fake_model_no_inference():
    from whisper.decoding import DecodingOptions, DecodingTask

    model = SimpleNamespace(
        is_multilingual=True,
        num_languages=100,
        decoder=SimpleNamespace(blocks=[]),
        dims=SimpleNamespace(n_text_ctx=448),
    )
    options = DecodingOptions(
        language="en",
        task="transcribe",
        beam_size=5,
        without_timestamps=True,
        prompt=None,
        prefix=None,
    )
    task = DecodingTask(model, options)
    initial = task.initial_tokens
    ctx = ContextBundle(terms=[Term("completeIdentifier", weight=1)] * 70)
    configure_task(task, ctx, strength=2, max_terms=64)
    assert task.initial_tokens == initial
    assert options.prompt is None and options.prefix is None
    assert isinstance(task.logit_filters[-1], TokenBiasFilter)
    tokenizer = task.tokenizer
    encoded = tokenizer.encode(" completeIdentifier")
    assert tokenizer.decode(encoded) == " completeIdentifier"
    assert task.logit_filters[-1].trie.sequence_bonus(encoded) == pytest.approx(2)
    zero = DecodingTask(model, options)
    configure_task(zero, ctx, strength=0, max_terms=64)
    assert not any(isinstance(f, TokenBiasFilter) for f in zero.logit_filters)


def test_private_api_incompatibility_is_concrete():
    with pytest.raises(RuntimeError, match="unsupported OpenAI Whisper DecodingTask API"):
        configure_task(SimpleNamespace(), ContextBundle())


@pytest.mark.skipif(importlib.util.find_spec("whisper") is None, reason="optional whisper")
def test_memory_bounded_loader_preserves_fp16_weights_without_inference(monkeypatch, tmp_path):
    import torch
    import trie_turbo_run as runner
    from whisper.model import ModelDimensions, Whisper

    dims = ModelDimensions(
        n_mels=80,
        n_audio_ctx=8,
        n_audio_state=16,
        n_audio_head=2,
        n_audio_layer=1,
        n_vocab=64,
        n_text_ctx=8,
        n_text_state=16,
        n_text_head=2,
        n_text_layer=1,
    )
    original = Whisper(dims)
    checkpoint = tmp_path / "tiny-fake.pt"
    from dataclasses import asdict

    torch.save({"dims": asdict(dims), "model_state_dict": original.state_dict()}, checkpoint)
    monkeypatch.setattr(runner, "CHECKPOINT", checkpoint)
    previous_dtype = torch.get_default_dtype()
    loaded = runner.load_turbo_cpu().half()
    assert torch.get_default_dtype() == previous_dtype
    for name, value in original.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], value.half())
