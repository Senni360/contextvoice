"""Offline real-WAV CPU pilot; outputs stay on D:, never record or paste.

Factories are also CLI plugins (PYTHONPATH must include own src and scripts).
The optional bounded 16-term hint setting requires --asr-hints.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path("D:/contextvoice-data")
OUTPUT = ROOT / "runs/app-polish"


def TinyWhisper(device="cpu"):
    from contextvoice.asr import WhisperEngine

    if device != "cpu":
        raise ValueError("Pilot permits CPU only")
    snapshots = ROOT / "models/faster-whisper/models--Systran--faster-whisper-tiny.en/snapshots"
    model = next(p for p in snapshots.iterdir() if (p / "model.bin").is_file())
    return WhisperEngine(
        model=str(model), device="cpu", local_files_only=True, max_context_terms=16
    )


def TurboWhisper(device="cpu"):
    from contextvoice.asr import WhisperEngine

    if device != "cpu":
        raise ValueError("Pilot permits CPU only")
    return WhisperEngine(device="cpu", local_files_only=True, max_context_terms=16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["tiny", "turbo", "parakeet"], default="tiny")
    parser.add_argument("--warm", type=int, default=2)
    parser.add_argument("--skip-cli", action="store_true")
    parser.add_argument("--asr-hints", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()
    # Restrict all child inference and downloads; no Ollama/LLM stage is enabled.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(ROOT / "hf")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    worktree = Path(__file__).resolve().parents[1]
    os.environ["PYTHONPATH"] = os.pathsep.join([str(worktree / "src"), str(worktree / "scripts")])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = ROOT / "datasets/synth-coding-pilot/manifest.jsonl"
    row = next(
        r
        for r in map(json.loads, manifest.read_text(encoding="utf-8").splitlines())
        if r["id"] == "synth-pytest-0001"
    )
    wav = manifest.parent / row["audio"]
    repo = ROOT / "repos/pytest"
    engine = {
        "tiny": "app_pilot:TinyWhisper",
        "turbo": "app_pilot:TurboWhisper",
        "parakeet": "parakeet",
    }[args.engine]
    import soundfile as sf
    from fastapi.testclient import TestClient

    from contextvoice.app import PipelineOptions, create_pipeline
    from contextvoice.app.server import create_app
    from contextvoice.app.worker import PipelineWorker

    report = {
        "engine": args.engine,
        "device": "cpu",
        "asr_hints": args.asr_hints,
        "hint_terms": 16 if args.asr_hints and args.engine != "parakeet" else 0,
        "audio": str(wav),
        "duration_s": sf.info(wav).duration,
        "reference": row["text"],
        "source": row["source"],
        "target_terms": row["target_terms"],
        "routes": [],
        "network": "disabled; cached models only",
        "paid_calls": 0,
    }

    def save():
        (OUTPUT / f"pilot-{args.engine}.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )

    def result_record(route, label, started, result):
        payload = result.to_dict() if hasattr(result, "to_dict") else result
        entry = {
            "route": route,
            "label": label,
            "wall_ms": (time.perf_counter() - started) * 1000,
            "base": payload["rich"]["base"]["text"],
            "rich": payload["annotated"],
            "final": payload["text"],
            "target_hits": sum(t in payload["text"] for t in row["target_terms"]),
            "result": payload,
        }
        report["routes"].append(entry)
        save()
        print(
            json.dumps(
                {k: entry[k] for k in ("route", "label", "wall_ms", "base", "final", "target_hits")}
            ),
            flush=True,
        )

    options = PipelineOptions(
        asr=engine, device="cpu", context_max_age=300, asr_hints=args.asr_hints
    )
    p = create_pipeline(options)
    worker = PipelineWorker(p)
    try:
        for i in range(args.warm + 1):
            t = time.perf_counter()
            result = worker.call("transcribe_file", wav, repo=repo)
            result_record("pipeline", "cold" if i == 0 else f"warm-{i}", t, result)
    except Exception as exc:
        report["error"] = {
            "type": type(exc).__name__,
            "frames": [(f.name, f.lineno) for f in traceback.extract_tb(exc.__traceback__)],
        }
        # A fixed diagnostic label avoids echoing arbitrary provider payloads.
        if "prompt" in str(exc).lower() and (
            "length" in str(exc).lower() or "token" in str(exc).lower()
        ):
            report["error"]["category"] = "ASR prompt exceeds decoder token budget"
        save()
        raise
    finally:
        worker.close()

    # A new app gives independently cold model objects; OS disk caches are uncontrolled.
    with TestClient(create_app(options=options)) as client:
        for i in range(args.warm + 1):
            t = time.perf_counter()
            response = client.post(
                "/transcribe",
                params={"repo": str(repo)},
                content=wav.read_bytes(),
                headers={"Content-Type": "audio/wav"},
            )
            if response.status_code != 200:
                raise RuntimeError(f"API HTTP {response.status_code}")
            result_record("api-asgi", "cold" if i == 0 else f"warm-{i}", t, response.json())
    if not args.skip_cli:
        output = OUTPUT / f"cli-{args.engine}.json"
        t = time.perf_counter()
        child = subprocess.run(
            [
                sys.executable,
                "-m",
                "contextvoice.cli",
                "transcribe",
                str(wav),
                "--repo",
                str(repo),
                "--asr",
                engine,
                "--device",
                "cpu",
                "--asr-hints" if args.asr_hints else "--no-asr-hints",
                "--output",
                "json",
                "--output-file",
                str(output),
            ],
            check=False,
            capture_output=True,
            timeout=300,
            cwd=worktree,
        )
        if child.returncode:
            report["cli_exit_code"] = child.returncode
            save()
            raise RuntimeError(f"CLI exited {child.returncode}")
        result_record("cli-subprocess", "cold", t, json.loads(output.read_text(encoding="utf-8")))
    try:
        import sounddevice as sd

        report["devices_read_only"] = [dict(d) for d in sd.query_devices()]
    except Exception as exc:  # noqa: BLE001 - report only the exception type
        report["device_enumeration_error"] = type(exc).__name__
    save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
