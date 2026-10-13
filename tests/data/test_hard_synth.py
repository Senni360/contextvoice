from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import pytest

from contextvoice.data.hard_synth import (
    MODES,
    augment,
    build_dataset,
    context_definitions,
    recipe,
    requests,
    validate_dataset,
)
from contextvoice.data.synth_audio import VOICES
from contextvoice.data.synth_context import term_pattern
from contextvoice.eval.manifest import load_context, load_manifest


class FakeTTS:
    def __init__(self, fail_at=None):
        self.calls = 0
        self.fail_at = fail_at

    def create(self, text, voice, speed):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError("interrupted")
        assert text and voice in VOICES and .78 <= speed <= 1.32
        return (.2 * np.sin(np.arange(4800) * .08)).astype(np.float32), 24000


def test_new_requests_have_source_and_family_disjoint_splits():
    specs = requests()
    assert len(specs) == 96
    assert len({s.text.casefold() for s in specs}) == 96
    for attribute in ("source_id", "family", "text", "spoken"):
        dev = {getattr(s, attribute) for s in specs if s.split == "dev"}
        test = {getattr(s, attribute) for s in specs if s.split == "test"}
        assert not dev & test
    assert sum(s.category == "negative" for s in specs) == 24
    assert all(bool(s.target_terms) == (s.category == "positive") for s in specs)


def test_context_is_fixed_per_source_with_distractors_and_exact_references():
    contexts = context_definitions()
    for spec in requests():
        context = contexts[spec.source_id]
        assert len(context["terms"]) == 16
        assert {t["weight"] for t in context["terms"]} == {1.0}
        expected = tuple(t["text"] for t in context["terms"]
                         if term_pattern(t["text"]).search(spec.text))
        assert spec.target_terms == expected
        assert len(expected) <= 2
        assert all(t not in spec.spoken for t in expected)


def test_recipe_balances_voices_conditions_and_negative_speakers():
    modes = defaultdict(set)
    negative_voices = defaultdict(set)
    negative_modes = defaultdict(set)
    for index, spec in enumerate(requests()):
        settings = recipe(index)
        modes[spec.split, settings["voice"]].add(settings["mode"])
        if spec.category == "negative":
            negative_voices[spec.split].add(settings["voice"])
            negative_modes[spec.split].add(settings["mode"])
    assert len(modes) == 16
    assert all(value == set(MODES) for value in modes.values())
    assert all(value == set(VOICES) for value in negative_voices.values())
    assert all(value == set(MODES) for value in negative_modes.values())


@pytest.mark.parametrize("mode", MODES)
def test_audio_is_repeatable_resampled_finite_and_never_mutates_input(mode):
    original = (.3 * np.sin(np.arange(4800) * .08)).astype(np.float32)
    preserved = original.copy()
    settings = {**recipe(0), "mode": mode}
    output = augment(original, 24000, settings)
    assert output.dtype == np.float32
    assert output.size >= 3200
    assert (output.size > 3200) == ("reverb" in mode)
    assert np.isfinite(output).all() and np.max(np.abs(output)) <= .95001
    assert np.array_equal(original, preserved)
    assert np.array_equal(output, augment(original, 24000, settings))


def test_every_default_recipe_handles_jittered_reverb_tail():
    signal = (.2 * np.sin(np.arange(400) * .08)).astype(np.float32)
    for index in range(96):
        assert np.isfinite(augment(signal, 16000, recipe(index))).all()


@pytest.mark.parametrize("audio,rate", [(np.zeros(10), 16000),
                                      (np.ones((10, 2)), 16000),
                                      (np.array([np.nan]), 16000),
                                      (np.ones(10), 0)])
def test_invalid_tts_cannot_become_ready_audio(audio, rate):
    with pytest.raises(ValueError):
        augment(audio, rate, recipe(0))


def test_full_offline_build_eval_compatibility_and_no_call_resume(tmp_path):
    tts = FakeTTS()
    result = build_dataset(tmp_path / "dataset", tts=tts)
    assert result["ready"] is True and result["clips"] == 96
    assert result["splits"] == {"dev": 48, "test": 48}
    assert result["target_occurrences"] == 144
    assert tts.calls == 96
    root = tmp_path / "dataset"
    assert len(load_manifest(root / "manifest.jsonl", split="test")) == 48
    assert len(load_context(root / "contexts" / "trace-desk.json").terms) == 16
    resumed = build_dataset(root, tts=tts)
    assert resumed["generated_this_run"] == 0 and tts.calls == 96
    assert resumed["manifest_sha256"] == result["manifest_sha256"]
    with pytest.raises(ValueError, match="configuration changed"):
        build_dataset(root, seed=4, tts=tts)


def test_interrupted_build_is_not_ready_and_reuses_completed_audio(tmp_path, monkeypatch):
    monkeypatch.setattr("contextvoice.data.hard_synth.requests", lambda: requests()[:4])
    root = tmp_path / "dataset"
    tts = FakeTTS(fail_at=3)
    with pytest.raises(RuntimeError, match="interrupted"):
        build_dataset(root, tts=tts)
    assert json.loads((root / "READY.json").read_text())["ready"] is False
    assert len(load_manifest(root / "manifest.jsonl")) == 2
    recovery = FakeTTS()
    result = build_dataset(root, tts=recovery)
    assert result["ready"] and recovery.calls == 2


def test_changed_audio_or_context_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr("contextvoice.data.hard_synth.requests", lambda: requests()[:4])
    root = tmp_path / "dataset"
    build_dataset(root, tts=FakeTTS())
    wav = next((root / "audio").glob("*.wav"))
    original = wav.read_bytes()
    wav.write_bytes(original + b"changed")
    with pytest.raises(ValueError, match="Audio or recipe changed"):
        validate_dataset(root)
    with pytest.raises(ValueError, match="Existing audio changed"):
        build_dataset(root, tts=FakeTTS())
    wav.write_bytes(original)
    context = root / "contexts" / "trace-desk.json"
    context.write_text('{"summary":"changed","terms":[],"snippets":[]}')
    with pytest.raises(ValueError, match="Source context changed"):
        validate_dataset(root)
