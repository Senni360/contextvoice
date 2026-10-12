"""Check real merged component APIs using only injected CPU backends."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from contextvoice.app.pipeline import Pipeline


def test_real_collector_and_whisper_contract_without_model_or_network(tmp_path, audio):
    asr = pytest.importorskip("contextvoice.asr")
    pytest.importorskip("contextvoice.context")
    (tmp_path / "AuthProvider.tsx").write_text(
        "export function AuthProvider() { const [user, setUser] = useState(null); }",
        encoding="utf-8",
    )
    calls = []

    class OfflineWhisperBackend:
        def transcribe(self, samples, **kwargs):
            calls.append(kwargs)
            words = [
                SimpleNamespace(word=" rename", start=0.0, end=0.03, probability=0.9),
                SimpleNamespace(word=" useState", start=0.03, end=0.1, probability=0.9),
            ]
            segments = [SimpleNamespace(text="rename useState", words=words)]
            return iter(segments), SimpleNamespace()

    engine = asr.WhisperEngine(
        device="cpu", backend_factory=lambda *args, **kwargs: OfflineWhisperBackend()
    )
    pipeline = Pipeline(engine, use_gpu_lock=False)
    try:
        result = pipeline.transcribe(audio, repo=tmp_path)
        assert result.text == "rename useState"
        assert "useState" in {term.text for term in result.context.terms}
        assert "useState" in calls[0]["hotwords"]
        assert result.rich.base.engine == "whisper"
    finally:
        engine.close()
