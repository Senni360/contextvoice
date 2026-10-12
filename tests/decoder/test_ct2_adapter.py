"""True beam n-best wiring, with a CPU fake replacing all model libraries."""

from types import SimpleNamespace

import numpy as np
import pytest

from contextvoice.decoder.ct2_adapter import CTranslate2NBestAdapter


def fake_backend(no_speech=0.1):
    calls = []

    def generate(encoded, prompts, **kwargs):
        calls.append((prompts, kwargs))
        return [
            SimpleNamespace(
                sequences_ids=[[1, 2], [1, 3], [1, 2]],
                scores=[-0.2, -0.3, -0.4],
                no_speech_prob=no_speech,
            )
        ]

    def features(audio):
        return np.zeros((2, 3), dtype=np.float32)

    features.nb_max_frames = 10
    backend = SimpleNamespace(
        feature_extractor=features,
        encode=lambda f: f,
        model=SimpleNamespace(generate=generate, unload_model=lambda: calls.append("unloaded")),
        get_prompt=lambda *args, **kwargs: [9, 8],
        find_alignment=lambda *args: [
            [{"word": " word", "start": 0.1, "end": 0.4, "probability": 0.7}]
        ],
    )
    tokenizer = SimpleNamespace(
        non_speech_tokens=[7], transcribe=9, decode=lambda ids: " ".join(map(str, ids))
    )
    return backend, tokenizer, calls


def test_true_beam_parameters_scores_dedup_and_word_alignment():
    backend, tokenizer, calls = fake_backend()
    adapter = CTranslate2NBestAdapter(model=backend, tokenizer=tokenizer, num_hypotheses=3)
    result = adapter.transcribe(np.zeros(16000))
    assert result.text == "1 2"
    assert result.nbest == [("1 2", -0.2), ("1 3", -0.3)]
    assert result.words[0].text == "word"
    assert calls[0][1]["num_hypotheses"] == 3
    assert calls[0][1]["return_scores"] is True
    assert calls[0][1]["suppress_tokens"] == [7, 9]
    adapter.close()
    assert calls[-1] == "unloaded" and adapter._model is None


@pytest.mark.parametrize(
    "audio", [np.zeros((2, 2)), np.zeros(0), np.zeros(480001), np.array([float("nan")])]
)
def test_invalid_audio_never_runs_model(audio):
    backend, tokenizer, calls = fake_backend()
    with pytest.raises(ValueError):
        CTranslate2NBestAdapter(model=backend, tokenizer=tokenizer).transcribe(audio)
    assert not calls


def test_invalid_beam_limits():
    with pytest.raises(ValueError):
        CTranslate2NBestAdapter(beam_size=2, num_hypotheses=3)
