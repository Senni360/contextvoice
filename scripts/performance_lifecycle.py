"""Native Tiny CPU cancellation drain and model release on the app worker."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time

from performance_protocol import OUTPUT, load_selection, output_path
from performance_run import TinyWhisper, rss


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    from contextvoice.app.pipeline import Pipeline, PipelineError, PipelineOptions
    from contextvoice.app.worker import PipelineWorker

    destination = output_path(OUTPUT / "tiny-native-lifecycle.json")
    if destination.exists():
        raise FileExistsError("Refuse replacing native lifecycle result")
    row = load_selection(OUTPUT / "dev-selection.json")["clips"][0]
    engine = TinyWhisper()
    entered = threading.Event()
    owner_threads = []
    native_transcribe = engine.transcribe

    def transcribe(audio, ctx):
        owner_threads.append(threading.get_ident())
        entered.set()
        return native_transcribe(audio, ctx)

    engine.transcribe = transcribe

    class OwnedPipeline(Pipeline):
        def close(self):
            owner_threads.append(threading.get_ident())
            engine.close()
            super().close()

    pipeline = OwnedPipeline(engine, options=PipelineOptions(device="cpu"), use_gpu_lock=False)
    worker = PipelineWorker(pipeline)
    report = {
        "engine": "real tiny.en CPU",
        "id": row["id"],
        "before": rss(),
        "cancellation": "caller cancellation drains active inference; no native preemption",
    }

    async def exercise():
        task = asyncio.create_task(worker.acall("transcribe_file", row["audio_path"]))
        if not await asyncio.to_thread(entered.wait, 10):
            raise TimeoutError("Native ASR did not start")
        start = time.perf_counter()
        task.cancel()
        await asyncio.sleep(0.02)
        report["still_draining_after_20ms"] = not task.done()
        try:
            await task
        except asyncio.CancelledError:
            report["cancelled_error_delivered"] = True
        report["cancel_to_drained_ms"] = (time.perf_counter() - start) * 1000
        report["loaded_before_close"] = engine.loaded

    try:
        asyncio.run(exercise())
    finally:
        start = time.perf_counter()
        worker.close()
        report["close_ms"] = (time.perf_counter() - start) * 1000
        report["loaded_after_close"] = engine.loaded
        report["context_entries_after_close"] = len(pipeline.context_cache.entries)
        report["same_worker_thread"] = len(set(owner_threads)) == 1
        report["after"] = rss()
        try:
            worker.call("prepare_context")
        except PipelineError:
            report["new_work_rejected"] = True
        destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(destination), "loaded_after_close": engine.loaded}))


if __name__ == "__main__":
    main()
