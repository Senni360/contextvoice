"""Offline pipeline -> HTTP -> mocked push-to-talk smoke test; no models or OS input."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from contextvoice.app.desktop import ClipboardPaster, FocusTarget, PushToTalk
from contextvoice.app.pipeline import Pipeline
from contextvoice.app.server import create_app
from contextvoice.config import RUNS_DIR
from contextvoice.types import Candidate, ContextBundle, RichTranscript, Span, Term, Transcript


class OfflineASR:
    def transcribe(self, audio, ctx):
        return Transcript("rename use state", engine="offline-smoke")


class OfflineRecorder:
    def start(self):
        pass

    def stop(self):
        return np.zeros(1600, dtype=np.float32), 16000

    def close(self):
        pass


def smoke(output: Path | None = None) -> dict:
    started = time.perf_counter()
    context = ContextBundle([Term("useState", ["use state"])])

    def fuse(transcript, phones, ctx):
        return RichTranscript(
            [
                Span(
                    transcript.text,
                    0,
                    0.1,
                    [
                        Candidate("rename useState", 0.9, "context"),
                        Candidate(transcript.text, 0.3),
                    ],
                )
            ],
            transcript,
            phones,
        )

    pipeline = Pipeline(OfflineASR(), fusion=fuse, use_gpu_lock=False, auto_context=False)
    result = pipeline.transcribe(np.zeros(1600, dtype=np.float32), ctx=context)
    assert result.text == "rename useState"
    body = io.BytesIO()
    sf.write(body, np.zeros(1600, dtype=np.float32), 16000, format="WAV")
    with TestClient(create_app(pipeline)) as client:
        response = client.post(
            "/transcribe", content=body.getvalue(), headers={"Content-Type": "audio/wav"}
        )
        assert response.status_code == 200
        assert response.json()["text"] == "rename useState"
    target = FocusTarget(1, 2)
    clipboard = []
    keys = []
    paster = ClipboardPaster(
        foreground=lambda: target,
        copy=clipboard.append,
        paste_keys=lambda: keys.append("mock-paste"),
    )
    controller = PushToTalk(
        OfflineRecorder(),
        pipeline.transcribe,
        foreground=lambda: target,
        paster=paster,
        on_result=lambda text: None,
        on_status=lambda text: None,
    )
    try:
        assert controller.press() and controller.release()
        controller.wait(5)
    finally:
        controller.close()
    assert clipboard == ["rename useState"] and keys == ["mock-paste"]
    report = {
        "status": "passed",
        "model_calls": 0,
        "real_os_pastes": 0,
        "checks": ["injected_pipeline", "http_audio", "mocked_desktop"],
        "pipeline_timings_ms": result.timings_ms,
        "smoke_total_ms": (time.perf_counter() - started) * 1000,
    }
    output = output or RUNS_DIR / "app" / "smoke.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(smoke(), indent=2))
