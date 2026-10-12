"""Download on D:, then measure cold/warm ASR on a WAV without paid APIs."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from contextvoice.config import MODELS_DIR, RUNS_DIR


def download(engines: list[str]):
    """Downloads only; no GPU models are created and no GPU lock is needed."""
    from huggingface_hub import snapshot_download

    if "whisper" in engines:
        snapshot_download(
            "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
            local_dir=MODELS_DIR / "whisper" / "large-v3-turbo",
            allow_patterns=[
                "config.json",
                "preprocessor_config.json",
                "model.bin",
                "tokenizer.json",
                "vocabulary.*",
            ],
        )
    if "parakeet" in engines:
        snapshot_download(
            "istupakov/parakeet-tdt-0.6b-v3-onnx",
            local_dir=MODELS_DIR / "parakeet",
            allow_patterns=[
                "config.json",
                "vocab.txt",
                "encoder-model.onnx",
                "encoder-model.onnx.data",
                "encoder-model.onnx_data",
                "decoder_joint-model.onnx",
                "decoder_joint-model.onnx.data",
                "decoder_joint-model.onnx_data",
            ],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, default=RUNS_DIR / "asr" / "smoke-source.wav")
    parser.add_argument(
        "--engines", nargs="+", choices=["whisper", "parakeet"], default=["whisper", "parakeet"]
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--output", type=Path, default=RUNS_DIR / "asr" / "smoke.json")
    args = parser.parse_args()
    if args.download_only:
        download(args.engines)
        return
    if args.runs < 1:
        parser.error("--runs must be positive")

    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    from contextvoice.asr import ParakeetEngine, WhisperEngine
    from contextvoice.types import ContextBundle, Term

    waveform, sample_rate = sf.read(args.audio, dtype="float32", always_2d=True)
    waveform = waveform.mean(axis=1)
    if sample_rate != 16000:
        divisor = math.gcd(sample_rate, 16000)
        waveform = resample_poly(waveform, 16000 // divisor, sample_rate // divisor)
    waveform = np.ascontiguousarray(waveform, dtype=np.float32)
    clip_duration = len(waveform) / 16000
    ctx = ContextBundle(terms=[Term("useState"), Term("AuthProvider")], summary="React unit tests")
    report = {
        "audio": str(args.audio),
        "duration_s": clip_duration,
        "device": args.device,
        "versions": {
            pkg: version(pkg) for pkg in ["faster-whisper", "onnx-asr", "onnxruntime-gpu"]
        },
        "engines": {},
    }
    failed = False
    for name in args.engines:
        try:
            if name == "whisper":
                local_model = MODELS_DIR / "whisper" / "large-v3-turbo"
                engine = WhisperEngine(
                    model=str(local_model) if local_model.exists() else "large-v3-turbo",
                    device=args.device,
                    lock_timeout=120,
                )
            else:
                engine = ParakeetEngine(device=args.device, lock_timeout=120)
            started = time.perf_counter()
            cold = engine.transcribe(waveform)
            cold_wall_ms = (time.perf_counter() - started) * 1000
            warmed = []
            load_started = time.perf_counter()
            with engine.session():
                session_load_ms = (time.perf_counter() - load_started) * 1000
                providers = {}
                if name == "parakeet":
                    # Diagnostic introspection only: confirm actual ORT providers
                    # rather than calling CPU fallback a GPU measurement.
                    asr = getattr(engine._backend, "asr", None)
                    if asr is not None:
                        providers = {
                            key: value.get_providers()
                            for key, value in vars(asr).items()
                            if callable(getattr(value, "get_providers", None))
                        }
                engine.transcribe(waveform)  # warm-up before measured runs
                for _ in range(args.runs):
                    warmed.append(engine.transcribe(waveform))
                hinted = engine.transcribe(waveform, ctx)
            median_ms = statistics.median(t.latency_ms for t in warmed)
            report["engines"][name] = {
                "cold": asdict(cold),
                "cold_wall_ms": cold_wall_ms,
                "session_load_ms": session_load_ms,
                "warm_latency_ms": [t.latency_ms for t in warmed],
                "warm_median_ms": median_ms,
                "warm_rtf": median_ms / (clip_duration * 1000),
                "hinted": asdict(hinted),
                "loaded_after_session": engine.loaded,
                "actual_onnx_providers": providers,
            }
            print(
                f"{name}: {cold.text!r}; warm median {median_ms:.1f} ms; "
                f"RTF {median_ms / (clip_duration * 1000):.3f}",
                flush=True,
            )
        except Exception as error:  # noqa: BLE001 - record each engine's smoke failure
            failed = True
            report["engines"][name] = {"error_type": type(error).__name__, "error": str(error)}
            print(f"{name}: {type(error).__name__}: {error}", flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report: {args.output}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
