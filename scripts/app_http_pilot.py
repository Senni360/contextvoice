"""Real loopback HTTP and mocked PTT delivery using the existing five-second WAV."""

from __future__ import annotations

import argparse
import json
import os
import socket
import threading
import time

from app_pilot import OUTPUT, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asr-hints", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    import httpx
    import uvicorn

    from contextvoice.app import PipelineOptions
    from contextvoice.app.desktop import ClipboardPaster, FocusTarget, PushToTalk, RemoteTranscriber
    from contextvoice.app.pipeline import read_audio
    from contextvoice.app.server import create_app

    wav = ROOT / "datasets/synth-coding-pilot/audio/synth-pytest-0001.wav"
    repo = ROOT / "repos/pytest"
    api = create_app(
        options=PipelineOptions(asr="app_pilot:TinyWhisper", device="cpu", asr_hints=args.asr_hints)
    )
    server = uvicorn.Server(
        uvicorn.Config(api, host="127.0.0.1", log_level="error", access_log=False)
    )
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    records = []
    report = {
        "device": "cpu",
        "engine": "tiny.en",
        "asr_hints": args.asr_hints,
        "hint_terms": 16 if args.asr_hints else 0,
        "routes": records,
        "audio": str(wav),
        "paid_calls": 0,
        "os_paste_calls": 0,
        "mic_recordings": 0,
    }
    try:
        deadline = time.monotonic() + 10
        while not server.started:
            if not thread.is_alive() or time.monotonic() >= deadline:
                raise RuntimeError("Loopback server did not start")
            time.sleep(0.01)
        url = f"http://127.0.0.1:{port}"
        with httpx.Client(timeout=30, trust_env=False) as client:
            for i in range(3):
                start = time.perf_counter()
                response = client.post(
                    url + "/transcribe",
                    params={"repo": str(repo)},
                    content=wav.read_bytes(),
                    headers={"Content-Type": "audio/wav"},
                )
                response.raise_for_status()
                payload = response.json()
                entry = {
                    "label": "cold" if i == 0 else f"warm-{i}",
                    "wall_ms": (time.perf_counter() - start) * 1000,
                    "base": payload["rich"]["base"]["text"],
                    "rich": payload["annotated"],
                    "final": payload["text"],
                    "result": payload,
                }
                records.append(entry)
                print(json.dumps({k: entry[k] for k in ("label", "wall_ms", "final")}), flush=True)
            refresh = client.post(url + "/context/refresh", params={"repo": str(repo)})
            refresh.raise_for_status()
            report["explicit_refresh"] = refresh.json()
        samples, rate = read_audio(wav)

        class WavRecorder:
            def start(self):
                pass

            def stop(self):
                return samples, rate

            def close(self):
                pass

        target = FocusTarget(101, 202)
        clipboard, hotkeys, results = [], [], []
        controller = PushToTalk(
            WavRecorder(),
            RemoteTranscriber(url, repo=str(repo)),
            paster=ClipboardPaster(
                foreground=lambda: target,
                copy=clipboard.append,
                paste_keys=lambda: hotkeys.append("mock-Ctrl+V"),
                keys_released=lambda: True,
            ),
            foreground=lambda: target,
            on_result=results.append,
            on_status=lambda _: None,
        )
        try:
            start = time.perf_counter()
            assert controller.press()
            assert controller.release()
            controller.wait(30)
            assert len(results) == len(clipboard) == len(hotkeys) == 1
            report["mocked_ptt"] = {
                "wall_ms": (time.perf_counter() - start) * 1000,
                "text": results[0],
                "clipboard": clipboard,
                "hotkeys": hotkeys,
                "microphone": "existing WAV stub",
            }
        finally:
            controller.close()
    finally:
        server.should_exit = True
        thread.join(timeout=30)
        listener.close()
        report["shutdown_complete"] = not thread.is_alive() and api.state.worker._closed
        OUTPUT.mkdir(parents=True, exist_ok=True)
        (OUTPUT / "pilot-loopback-ptt.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
