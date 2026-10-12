"""Offline reproduction: extension signature defaults reach the HTTP/UI error."""

import io

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from contextvoice.app.pipeline import Pipeline, PipelineOptions, _invoke
from contextvoice.app.server import create_app
from contextvoice.types import Transcript


@pytest.mark.xfail(strict=True, reason="P2: signature defaults echoed through PipelineError")
def test_extension_signature_default_is_not_echoed_to_http():
    sentinel = "ReleasePrivacy" + "SyntheticCredential"

    def extension(required_argument, api_key=sentinel):
        raise AssertionError("extension must never execute")

    class ASR:
        def transcribe(self, audio, ctx=None):
            return Transcript(text="synthetic speech", words=[])

    def fusion(transcript, phones, ctx):
        return _invoke(extension, {})

    pipeline = Pipeline(
        asr=ASR(), fusion=fusion, options=PipelineOptions(device="cpu"), use_gpu_lock=False
    )
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(1600, dtype=np.float32), 16000, format="WAV")
    try:
        with TestClient(create_app(pipeline=pipeline)) as client:
            response = client.post(
                "/transcribe", content=buffer.getvalue(), headers={"Content-Type": "audio/wav"}
            )
        assert response.status_code == 422
        # Assert a boolean to avoid pytest displaying a sensitive response body.
        absent = sentinel not in response.text
        assert absent, "signature default crossed the public error boundary (value withheld)"
    finally:
        pipeline.close()
