"""Desktop capture uploads PCM on a bounded queue; audio callback never waits on HTTP."""
from __future__ import annotations

import queue
import threading

from .pipeline import PipelineError


class StreamingMicrophone:
    def __init__(self, recorder, remote):
        self.recorder, self.remote = recorder, remote
        self.root = remote.url.rsplit("/", 1)[0]
        self.identifier = None
        self.result = None
        self.failure = None
        self.recorder.on_audio = self.enqueue

    def post(self, path, **kwargs):
        import httpx
        headers = kwargs.pop("headers", {})
        if self.remote.token:
            headers["Authorization"] = f"Bearer {self.remote.token}"
        response = httpx.post(self.root + path, headers=headers, timeout=35, follow_redirects=False, **kwargs)
        if not 200 <= response.status_code < 300:
            raise PipelineError("Incremental server rejected the recording; nothing pasted")
        return response.json()

    def start(self):
        params = dict(self.remote.params)
        payload = {key: value for key, value in params.items() if key in {"repo", "t3_thread"}}
        if params.get("follow_t3") == "true":
            payload["follow_t3"] = True
        self.identifier = self.post("/stream/start", json=payload)["stream_id"]
        self.result = self.failure = None
        self.queue = queue.Queue(maxsize=512)
        self.thread = threading.Thread(target=self.upload, name="contextvoice-desktop-audio", daemon=True)
        self.thread.start()
        try:
            self.recorder.start()
        except Exception:
            self.close()
            raise

    def enqueue(self, chunk):
        self.queue.put_nowait(chunk.copy())

    def upload(self):
        sequence = 0
        identifier = self.identifier
        pending = []
        frames = 0
        try:
            while True:
                chunk = self.queue.get()
                if chunk is not None:
                    pending.append(chunk)
                    frames += len(chunk)
                    if frames < 3200:
                        continue
                if self.identifier != identifier:
                    return
                if pending:
                    import numpy as np
                    batch = np.concatenate(pending).astype('<f4', copy=False)
                    self.post(f"/stream/{identifier}/audio?sequence={sequence}", content=batch.tobytes(),
                              headers={"Content-Type": "application/x-contextvoice-f32"})
                    sequence += 1
                    pending, frames = [], 0
                if chunk is None:
                    return
        except Exception:  # noqa: BLE001 - provider/native payloads may contain private inputs
            self.failure = "Incremental audio upload failed; nothing pasted"

    def stop(self):
        audio = self.recorder.stop()
        self.queue.put(None, timeout=1)
        self.thread.join(40)
        if self.thread.is_alive() or self.failure:
            self.close()
            raise PipelineError("Incremental upload failed or timed out; nothing pasted")
        payload = self.post(f"/stream/{self.identifier}/stop")
        self.identifier = None
        field = "text" if self.remote.output == "plain" else self.remote.output
        self.result = payload.get(field)
        if not isinstance(self.result, str):
            raise PipelineError("Incremental server omitted the selected output; nothing pasted")
        return audio

    def close(self):
        self.recorder.close()
        if self.identifier is not None:
            identifier, self.identifier = self.identifier, None
            try:
                self.queue.put_nowait(None)
            except (AttributeError, queue.Full):
                pass
            try:
                self.post(f"/stream/{identifier}/cancel")
            except Exception:  # noqa: BLE001, S110 - cleanup never logs private provider inputs
                pass
