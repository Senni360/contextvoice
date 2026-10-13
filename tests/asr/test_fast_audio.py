import base64
from types import SimpleNamespace

import numpy as np
import pytest

from contextvoice import llm
from contextvoice.asr.cloud import CloudASRDisabled, CloudASRError
from contextvoice.asr.fast_audio import (
    CropAlignmentError,
    FastAudioEngine,
    aligned_merge,
    timed_crop,
)
from contextvoice.types import ContextBundle, Term, Transcript, WordHyp


def transcript():
    text = "please use the cloud model for this request."
    return Transcript(
        text, [WordHyp(t, i * 0.3, (i + 1) * 0.3, 0.8) for i, t in enumerate(text.split())]
    )


def test_guarded_short_audio_payload():
    calls = []

    def chat(messages, model, **kwargs):
        calls.append((messages, model, kwargs))
        return SimpleNamespace(text="test", cost_usd=0.001, usage={}, finish_reason="stop")

    engine = FastAudioEngine(allow_cloud=True, chat_fn=chat)
    result = engine.transcribe(
        np.zeros(16000, dtype=np.float32),
        ContextBundle([Term("Claude")], snippets=["private"], summary="private"),
    )
    messages, _, options = calls[0]
    assert options["tag"] == "s2-fast-audio" and options["budget_usd"] == 2
    assert options["reasoning"] == {"enabled": False}
    assert "private" not in str(messages)
    assert base64.b64decode(messages[1]["content"][1]["input_audio"]["data"])[:4] == b"RIFF"
    assert result.words == []


def test_optin_budget_and_no_retry():
    with pytest.raises(CloudASRDisabled):
        FastAudioEngine()
    with pytest.raises(ValueError):
        FastAudioEngine(allow_cloud=True, budget_usd=2.01)
    calls = []

    def chat(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("secret body")

    with pytest.raises(CloudASRError, match="transport") as error:
        FastAudioEngine(allow_cloud=True, chat_fn=chat).transcribe(np.zeros(10, dtype=np.float32))
    assert len(calls) == 1 and "secret" not in str(error.value)

    def budget(*args, **kwargs):
        raise llm.BudgetExceeded("cap")

    with pytest.raises(llm.BudgetExceeded):
        FastAudioEngine(allow_cloud=True, chat_fn=budget).transcribe(np.zeros(10, dtype=np.float32))


def test_crop_preserves_exact_outer_text_and_requires_anchors():
    raw = transcript()
    crop = timed_crop(raw, 3, 3, 4)
    assert crop.start <= raw.words[3].start - 1 or crop.start == 0
    assert (
        aligned_merge(raw, crop, "please use the Claude model for this")
        == "please use the Claude model for this request."
    )
    assert aligned_merge(raw, crop, "use the Claude model with this") is None
    assert aligned_merge(raw, crop, "use the Claude model for use the Claude model for") is None
    assert aligned_merge(raw, crop, "model for Claude use the") is None
    assert aligned_merge(raw, crop, "use the model for") is None


def test_missing_or_misaligned_times_refused():
    with pytest.raises(CropAlignmentError):
        timed_crop(Transcript("no timing"), 3, 0, 1)
    raw = transcript()
    raw.words[3].text = "wrong"
    with pytest.raises(CropAlignmentError):
        timed_crop(raw, 3, 3, 4)
    raw = transcript()
    raw.words[3].start = float("nan")
    with pytest.raises(CropAlignmentError):
        timed_crop(raw, 3, 3, 4)
