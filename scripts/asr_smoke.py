"""Download on D:, then measure cold/warm ASR on a WAV without paid APIs."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from contextvoice.config import MODELS_DIR, RUNS_DIR


def package_versions():
    result = {}
    for package in [
        "faster-whisper",
        "ctranslate2",
        "onnx-asr",
        "onnxruntime",
        "onnxruntime-gpu",
        "torch",
    ]:
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


def read_audio(path: Path, clip_seconds: float | None = None):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    waveform, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    waveform = waveform.mean(axis=1)
    if sample_rate != 16000:
        divisor = math.gcd(sample_rate, 16000)
        waveform = resample_poly(waveform, 16000 // divisor, sample_rate // divisor)
    if clip_seconds is not None:
        waveform = waveform[: int(clip_seconds * 16000)]
    if not waveform.size:
        raise ValueError("Smoke audio must be nonempty")
    return np.ascontiguousarray(waveform, dtype=np.float32)


def backend_diagnostics(engine):
    if engine.name == "whisper":
        model = engine._backend.model
        return {
            "device": model.device,
            "compute_type": model.compute_type,
            "device_index": model.device_index,
        }
    asr = getattr(engine._backend, "asr", None)
    return (
        {
            key: value.get_providers()
            for key, value in vars(asr).items()
            if callable(getattr(value, "get_providers", None))
        }
        if asr is not None
        else {}
    )


def make_engine(name: str, device: str, whisper_model: str = "large-v3-turbo"):
    from contextvoice.asr import ParakeetEngine, WhisperEngine

    if name == "whisper":
        return WhisperEngine(model=whisper_model, device=device, lock_timeout=120)
    return ParakeetEngine(device=device, lock_timeout=120, cpu_threads=2)


def write_gpu_completion(report: dict, path: Path):
    """Publish the shared gate only after both genuine five-second CUDA smokes."""
    if report.get("status") != "success" or report.get("device") != "cuda":
        raise ValueError("GPU completion requires a successful CUDA report")
    if report.get("duration_s") != 5.0 or set(report["engines"]) != {"whisper", "parakeet"}:
        raise ValueError("GPU completion requires both engines on five seconds of audio")
    preflight = report.get("cuda_preflight", {})
    if not preflight.get("torch_cuda_available") or "CUDAExecutionProvider" not in preflight.get(
        "ort_available_providers", []
    ):
        raise ValueError("GPU completion requires Torch CUDA and ORT CUDA preflight")
    for name, result in report["engines"].items():
        if result.get("effective_device") != "cuda" or result.get("loaded_after_session"):
            raise ValueError(f"{name} did not complete and release its CUDA session")
        if not result.get("cold", {}).get("text") or not result.get("warm_no_context", {}).get(
            "text"
        ):
            raise ValueError(f"{name} did not return real speech text")
        samples = result.get("warm_latency_ms", [])
        if not samples or not all(math.isfinite(sample) and sample > 0 for sample in samples):
            raise ValueError(f"{name} has no valid measured warm samples")
        diagnostics = result.get("backend_diagnostics", {})
        if name == "whisper":
            if diagnostics.get("device") != "cuda":
                raise ValueError("Whisper did not use CUDA")
        elif not diagnostics or any(
            not providers or providers[0] != "CUDAExecutionProvider"
            for providers in diagnostics.values()
        ):
            raise ValueError("Parakeet did not use CUDA as its primary model provider")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(path)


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
    parser.add_argument("--clip-seconds", type=float)
    parser.add_argument("--whisper-model", default="large-v3-turbo")
    parser.add_argument("--context", type=Path, help="ContextBundle JSON; default React terms")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--output", type=Path, default=RUNS_DIR / "asr" / "smoke.json")
    parser.add_argument(
        "--gpu-complete", type=Path, help="Publish shared GPU gate after both smokes"
    )
    args = parser.parse_args()
    if args.download_only:
        download(args.engines)
        return
    if args.runs < 1:
        parser.error("--runs must be positive")
    if args.clip_seconds is not None and args.clip_seconds <= 0:
        parser.error("--clip-seconds must be positive")
    if args.gpu_complete and (
        args.device != "cuda"
        or set(args.engines) != {"whisper", "parakeet"}
        or args.clip_seconds != 5
        or args.gpu_complete.resolve() == args.output.resolve()
    ):
        parser.error(
            "--gpu-complete needs CUDA, both engines, --clip-seconds 5 and a separate output"
        )
    from contextvoice.types import ContextBundle, Term

    waveform = read_audio(args.audio, args.clip_seconds)
    clip_duration = len(waveform) / 16000
    ctx = ContextBundle(terms=[Term("useState"), Term("AuthProvider")], summary="React unit tests")
    if args.context:
        data = json.loads(args.context.read_text(encoding="utf-8"))
        ctx = ContextBundle(
            terms=[Term(**t) for t in data.get("terms", [])],
            summary=data.get("summary", ""),
            snippets=data.get("snippets", []),
        )
    report = {
        "audio": str(args.audio),
        "duration_s": clip_duration,
        "device": args.device,
        "versions": package_versions(),
        "whisper_model": args.whisper_model,
        "context": asdict(ctx),
        "status": "running",
        "cpu_threads": 2,
        "engines": {},
    }
    if args.device == "cuda":
        import onnxruntime as ort
        import torch

        report["cuda_preflight"] = {
            "torch_version": torch.__version__,
            "torch_cuda_available": torch.cuda.is_available(),
            "ort_runtime_version": ort.__version__,
            "ort_available_providers": ort.get_available_providers(),
        }
        if not report["cuda_preflight"]["torch_cuda_available"] or (
            "CUDAExecutionProvider" not in report["cuda_preflight"]["ort_available_providers"]
        ):
            report["status"] = "preflight_failed"
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            raise SystemExit("CUDA preflight failed; no completion marker published")
    failed = False
    for name in args.engines:
        engine = None
        try:
            engine = make_engine(name, args.device, args.whisper_model)
            started = time.perf_counter()
            cold = engine.transcribe(waveform)
            cold_wall_ms = (time.perf_counter() - started) * 1000
            warmed = []
            warm_wall_ms = []
            load_started = time.perf_counter()
            with engine.session():
                session_load_ms = (time.perf_counter() - load_started) * 1000
                providers = backend_diagnostics(engine)
                if (
                    args.device == "cuda"
                    and name == "parakeet"
                    and (
                        not providers
                        or any("CUDAExecutionProvider" not in p for p in providers.values())
                    )
                ):
                    raise RuntimeError(f"Parakeet silently fell back from CUDA: {providers}")
                engine.transcribe(waveform)  # warm-up before measured runs
                for _ in range(args.runs):
                    started = time.perf_counter()
                    warmed.append(engine.transcribe(waveform))
                    warm_wall_ms.append((time.perf_counter() - started) * 1000)
                hinted = engine.transcribe(waveform, ctx)
            median_ms = statistics.median(t.latency_ms for t in warmed)
            report["engines"][name] = {
                "cold": asdict(cold),
                "cold_wall_ms": cold_wall_ms,
                "session_load_ms": session_load_ms,
                "warm_latency_ms": [t.latency_ms for t in warmed],
                "warm_wall_ms": warm_wall_ms,
                "warm_no_context": asdict(warmed[-1]),
                "warm_median_ms": median_ms,
                "warm_rtf": median_ms / (clip_duration * 1000),
                "hinted": asdict(hinted),
                "loaded_after_session": engine.loaded,
                "backend_diagnostics": providers,
                "effective_device": engine.effective_device,
                "hint_diagnostics": getattr(engine, "hint_diagnostics", None),
            }
            print(
                f"{name}: {cold.text!r}; warm median {median_ms:.1f} ms; "
                f"RTF {median_ms / (clip_duration * 1000):.3f}",
                flush=True,
            )
        except Exception as error:  # noqa: BLE001 - record each engine's smoke failure
            failed = True
            report["engines"][name] = {
                "error_type": type(error).__name__,
                "error": str(error),
                "stack_notes": getattr(error, "__notes__", []),
            }
            print(f"{name}: {type(error).__name__}: {error}", flush=True)
        finally:
            if engine is not None:
                engine.close()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["status"] = "failed" if failed else "success"
    report["completed_at"] = datetime.now(UTC).isoformat()
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report: {args.output}", flush=True)
    if failed:
        raise SystemExit(1)
    if args.gpu_complete:
        write_gpu_completion(report, args.gpu_complete)
        print(f"GPU completion: {args.gpu_complete}", flush=True)


if __name__ == "__main__":
    main()
