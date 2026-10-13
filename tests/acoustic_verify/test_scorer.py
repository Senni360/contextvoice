import math
from types import SimpleNamespace

import numpy as np
import pytest

from contextvoice.acoustic_verify import ForcedWhisperScorer, pair_evidence


def row(tokens, audio, silence):
    return {"tokens": tokens, "audio_logprobs": audio, "silence_logprobs": silence}


def test_common_prefix_and_bounded_continuation_cancel_language_prior():
    base = row([1, 2, 3, 4, 5], [-1, -4, -1, -2, -3], [-1, -6, -1, -2, -3])
    alt = row([1, 9, 3, 4, 5], [-1, -2, -1, -2, -30], [-1, -3, -1, -2, -30])
    evidence = pair_evidence(base, alt, following_tokens=1)
    assert evidence["common_prefix_tokens"] == 1
    assert evidence["changed_window_tokens"] == [2, 2]
    assert evidence["audio_local_delta"] == 2
    assert evidence["silence_local_delta"] == 3
    assert evidence["cancelled_local_delta"] == -1
    assert evidence["audio_full_delta"] == -25


def test_different_token_lengths_use_sequence_sums_and_expose_mean_ablation():
    base = row([1, 2, 3], [-1, -4, -1], [-1, -4, -1])
    alt = row([1, 8, 9, 3], [-1, -2, -3, -1], [-1, -2, -3, -1])
    e = pair_evidence(base, alt, following_tokens=0)
    assert e["audio_local_delta"] == -1
    assert e["audio_mean_delta"] == 1.5
    assert e["cancelled_local_delta"] == 0


def test_identical_spoken_text_cannot_supply_disambiguating_acoustic_evidence():
    heard = row([1, 2], [-3, -1], [-8, -2])
    e = pair_evidence(heard, heard)
    assert all(value == 0 for key, value in e.items() if key.endswith("delta"))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.1])
def test_nonfinite_or_positive_logprob_rejected(bad):
    with pytest.raises(ValueError, match="probabilities"):
        pair_evidence(row([1], [bad], [-2]), row([2], [-1], [-2]))


def test_wrong_token_count_rejected():
    with pytest.raises(ValueError, match="probabilities"):
        pair_evidence(row([1, 2], [-1], [-2]), row([3], [-1], [-2]))


def test_real_only_scoring_does_not_fabricate_silent_evidence():
    e = pair_evidence(
        {"tokens": [1], "audio_logprobs": [-2]}, {"tokens": [2], "audio_logprobs": [-1]}
    )
    assert e["audio_local_delta"] == 1
    assert not any(k.startswith(("silence_", "cancelled_")) for k in e)


@pytest.mark.parametrize(
    "audio",
    [np.zeros((2, 2)), np.zeros(0), np.ones(10, dtype=int), np.array([np.nan]), np.zeros(480001)],
)
def test_bad_audio_rejected_before_model_access(audio):
    with pytest.raises(ValueError, match="audio"):
        ForcedWhisperScorer(None).score(audio, ["foo"])


def test_forcing_batches_real_and_silent_audio_without_decoding(monkeypatch):
    import faster_whisper.tokenizer

    class Tokenizer:
        def __init__(self, *args, **kwargs):
            self.sot_sequence = [100, 101, 102]

        def encode(self, text):
            return list(text.strip().encode())

    class Model:
        def __init__(self):
            self.calls = []

        def encode(self, features, to_cpu):
            assert to_cpu
            return np.array(features).mean(axis=-1, keepdims=True)

        def align(self, encoded, prefix, group, frames):
            assert prefix == [100, 101, 102]  # align inserts notimestamps itself.
            assert np.array(encoded).shape[0] == len(group)
            assert 0 < frames <= 3000
            self.calls.append(len(group))
            p = 0.5 if np.array(encoded).max() > 0 else 0.25
            return [SimpleNamespace(text_token_probs=[p] * len(t)) for t in group]

    monkeypatch.setattr(faster_whisper.tokenizer, "Tokenizer", Tokenizer)
    model = Model()
    backend = SimpleNamespace(
        model=model, hf_tokenizer=None, feature_extractor=lambda a: np.full((80, 100), a.mean())
    )
    result = ForcedWhisperScorer(backend, batch_size=2).score(
        np.ones(1600, dtype=np.float32), ["foo", "bar", "baz", "foo"]
    )
    assert model.calls == [2, 1, 2, 1]
    assert len(result["scores"]) == 3
    for r in result["scores"]:
        assert r["audio_logprobs"] == [math.log(0.5)] * len(r["tokens"])
        assert r["silence_logprobs"] == [math.log(0.25)] * len(r["tokens"])
