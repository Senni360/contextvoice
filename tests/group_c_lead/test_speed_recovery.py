import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
spec = importlib.util.spec_from_file_location(
    "speed_recovery", Path(__file__).parents[2] / "scripts/group_c_speed_recovery.py")
speed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(speed)


def test_trim_keeps_quiet_audio_and_interior_pause():
    quiet = np.zeros(16000, dtype="float32")
    assert speed.trim(quiet)[1] == 0
    audio = np.concatenate([quiet, np.full(3200, .1), np.zeros(8000),
                            np.full(3200, .1), quiet]).astype("float32")
    cut, removed = speed.trim(audio)
    assert removed == 26240 and len(cut) == 20160
    assert np.array_equal(cut, audio[13120:-13120])


def test_guard_cap_and_validated_unique_response(monkeypatch):
    seen = {}
    def fake(payload, model, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(cost_usd=.001, provider="fixture", usage={}, request_latency_ms=5,
                               text='{"text":"rename useState","spans":[]}')
    monkeypatch.setattr(speed.llm, "chat", fake)
    result = speed.call("openai/gpt-audio-mini", [], None, {"sort": "latency"})
    assert seen["tag"] == "s3-gc-speed" and seen["budget_usd"] == 2
    assert seen["provider_preferences"] == {"sort": "latency"}
    assert result["status"] == "ok" and result["text"] == "rename useState"


def test_private_provider_error_is_categorical(monkeypatch):
    def fake(*args, **kwargs):
        raise RuntimeError("PRIVATE AUDIO OR PROVIDER PAYLOAD")
    monkeypatch.setattr(speed.llm, "chat", fake)
    result = speed.call("openai/gpt-audio-mini", [], None)
    assert result["status"] == "failure:RuntimeError"
    assert "PRIVATE" not in str(result)
