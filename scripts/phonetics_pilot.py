"""Offline acoustic pilot: save predictions first, then separate reference diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from contextvoice.config import DATASETS_DIR, MODELS_DIR, RUNS_DIR
from contextvoice.context import load_context
from contextvoice.phonetics import PhoneLexicon, PhonemeEngine, g2p, phone_distance
from contextvoice.phonetics.diagnostics import phone_error_counts, timing_sanity
from contextvoice.types import as_mono16k


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def distribution(values):
    return {
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": max(values),
    }


def package_versions(packages):
    result = {}
    for package in packages:
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            if package != "onnxruntime":
                raise
            result[package] = version("onnxruntime-gpu")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASETS_DIR / "synth-coding-pilot")
    parser.add_argument("--output", type=Path, default=RUNS_DIR / "phonetics-real")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--backend", choices=["torch", "onnx"], default="torch")
    parser.add_argument("--run-name", help="Separate artifact folder, e.g. controls-cpu-onnx")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--chunk-seconds", type=float, default=20)
    args = parser.parse_args()
    if args.limit < 1 or args.threads < 1:
        parser.error("limit and threads must be positive")
    if args.run_name and (
        Path(args.run_name).name != args.run_name or any(c in args.run_name for c in "/\\:")
    ):
        parser.error("run-name must be a single directory name")
    if args.backend == "onnx" and args.device != "cpu":
        parser.error("the diagnostic ONNX adapter supports CPU only")
    if args.device == "cuda" and args.limit < 5:
        parser.error("CUDA handoff requires at least five acoustic clips")
    if args.device == "cuda" and not (RUNS_DIR / "asr-gpu" / "gpu-complete.json").exists():
        parser.error("CUDA gate closed: asr-gpu/gpu-complete.json is absent")
    if args.model is None:
        download_name = "download-onnx.json" if args.backend == "onnx" else "download.json"
        download = json.loads((args.output / download_name).read_text(encoding="utf-8"))
        if download["status"] != "complete":
            parser.error("phoneme checkpoint download is incomplete")
        args.model = Path(download["snapshot_path"])
        model_id = download["model"]
    else:
        model_id = str(args.model)
    manifest = args.dataset / "manifest.jsonl"
    records = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    records = records[: args.limit]
    if not records:
        parser.error("manifest is empty")
    if args.device == "cuda" and len(records) < 5:
        parser.error("CUDA handoff requires at least five manifest clips")
    # All outputs and third-party cache setup precede imports that could download.
    import soundfile as sf

    if args.backend == "torch":
        import torch

        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        packages = ("torch", "transformers", "phonemizer")
        engine = PhonemeEngine(
            model_id=str(args.model),
            device=args.device,
            local_files_only=True,
            cache_dir=MODELS_DIR / "phonetics",
            chunk_seconds=args.chunk_seconds,
        )
        model_config_path = args.model / "config.json"
    else:
        from contextvoice.phonetics.onnx_engine import OnnxPhonemeEngine

        packages = ("onnxruntime", "phonemizer")
        engine = OnnxPhonemeEngine(
            args.model, threads=args.threads, chunk_seconds=args.chunk_seconds
        )
        model_config_path = args.model / "export_meta.json"
    run = args.output / (args.run_name or ("cpu-onnx" if args.backend == "onnx" else args.device))
    run.mkdir(parents=True, exist_ok=True)
    model_config = json.loads(model_config_path.read_text(encoding="utf-8"))
    inference_config = {
        "model": model_config,
        "device": args.device,
        "threads": args.threads,
        "chunk_seconds": args.chunk_seconds,
        "sample_rate": 16000,
        "local_files_only": True,
        "backend": args.backend,
        "normalization": "per chunk zero mean unit variance, epsilon 1e-7",
        "frame_stride_s": 0.02,
    }
    meta = {
        "model_id": model_id,
        "backend": args.backend,
        "model_path": str(args.model),
        "model_revision": args.model.name,
        "model_config_sha256": hashlib.sha256(model_config_path.read_bytes()).hexdigest(),
        "config": inference_config,
        "device": args.device,
        "threads": args.threads,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": package_versions(packages),
        "dataset": str(args.dataset),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "clips": len(records),
        "chunk_seconds": args.chunk_seconds,
        "reference_policy": "References used only after acoustic predictions and context matches are saved.",
    }
    write_json(run / "run.json", meta)
    diagnostics, lexicons = [], {}
    try:
        for index, record in enumerate(records):
            clip_id = record["id"]
            if Path(clip_id).name != clip_id or any(c in clip_id for c in "/\\:"):
                raise ValueError("manifest id must be a filename")
            audio_path = args.dataset / record["audio"]
            begun = time.perf_counter()
            audio_sha256 = hashlib.sha256(audio_path.read_bytes()).hexdigest()
            audio, sr = sf.read(audio_path, dtype="float32")
            audio = as_mono16k(audio, sr)
            audio_load_ms = (time.perf_counter() - begun) * 1000
            duration = len(audio) / 16000
            seq = engine.recognize(audio)
            # Prediction files deliberately contain no spoken/text/target reference.
            output = {
                "id": clip_id,
                "audio": str(audio_path),
                "audio_sha256": audio_sha256,
                "audio_sha256_format": "encoded WAV file bytes",
                "duration_s": duration,
                "device": args.device,
                "model_id": meta["model_id"],
                "model_revision": args.model.name,
                "model_config_sha256": meta["model_config_sha256"],
                "config": inference_config,
                "stage_latency_ms": {
                    "audio_load_and_hash": audio_load_ms,
                    "phonetics": seq.latency_ms,
                },
                "phones": asdict(seq),
            }
            write_json(run / "phones" / f"{clip_id}.json", output)
            if index == 0:
                meta["cold_first_ms"] = seq.latency_ms
                seq = engine.recognize(audio)
                output.update(phones=asdict(seq), cold_first_ms=meta["cold_first_ms"])
                output["stage_latency_ms"].update(
                    phonetics=seq.latency_ms, phonetics_cold=meta["cold_first_ms"]
                )
                write_json(run / "phones" / f"{clip_id}.json", output)
            context_id = record["context_id"]
            if context_id not in lexicons:
                context = load_context(args.dataset / "contexts" / f"{context_id}.json")
                lexicons[context_id] = PhoneLexicon(context)
            begun = time.perf_counter()
            matches = lexicons[context_id].search(seq, substring=True, top_k=20)
            search_ms = (time.perf_counter() - begun) * 1000
            write_json(
                run / "matches" / f"{clip_id}.json",
                {
                    "id": clip_id,
                    "context_id": context_id,
                    "search_ms": search_ms,
                    "matches": [asdict(m) for m in matches],
                },
            )
            # Only here consult reference text; it never enters recognition/search.
            reference_ipa = g2p(record["spoken"])
            target_terms = record.get("target_terms", [])
            entry = {
                "id": clip_id,
                "speaker": record.get("speaker"),
                "source": record.get("source"),
                "context_id": context_id,
                "duration_s": duration,
                "latency_ms": seq.latency_ms,
                "rtf": seq.latency_ms / 1000 / duration,
                "search_ms": search_ms,
                "reference_spoken": record["spoken"],
                "reference_ipa": reference_ipa,
                "per": phone_error_counts(reference_ipa, seq),
                "per_ignore_length": phone_error_counts(reference_ipa, seq, ignore_length=True),
                "weighted_distance": phone_distance(reference_ipa, seq),
                "timing": timing_sanity(seq, duration),
                "target_terms": target_terms,
                "target_hits_top20": [t for t in target_terms if t in {m.text for m in matches}],
            }
            diagnostics.append(entry)
            write_json(run / "diagnostics" / f"{clip_id}.json", entry)
            write_json(
                run / "progress.json", {"completed": len(diagnostics), "total": len(records)}
            )
            print(json.dumps({k: entry[k] for k in ("id", "latency_ms", "rtf")}), flush=True)
    finally:
        engine.close()
    result = {
        **meta,
        "completed": len(diagnostics),
        "audio_seconds": sum(d["duration_s"] for d in diagnostics),
        "acoustic_seconds": sum(d["latency_ms"] for d in diagnostics) / 1000,
        "warm_latency_ms": distribution([d["latency_ms"] for d in diagnostics]),
        "warm_rtf": distribution([d["rtf"] for d in diagnostics]),
        "search_ms": distribution([d["search_ms"] for d in diagnostics]),
        "timing_valid_clips": sum(d["timing"]["valid"] for d in diagnostics),
        "target_terms": sum(len(d["target_terms"]) for d in diagnostics),
        "target_hits_top20": sum(len(d["target_hits_top20"]) for d in diagnostics),
        "note": "PER against bundled eSpeak spoken reference is diagnostic, not human-labelled accuracy. "
        "Matches are phonetic candidates, not final TermAcc or false alarms. Cold time excludes download.",
    }
    for key in ("per", "per_ignore_length"):
        counts = {
            k: sum(d[key][k] for d in diagnostics)
            for k in (
                "reference_phones",
                "hypothesis_phones",
                "edits",
                "substitutions",
                "deletions",
                "insertions",
            )
        }
        counts["per"] = (
            counts["edits"] / counts["reference_phones"] if counts["reference_phones"] else None
        )
        result[key] = counts
    result["aggregate_rtf"] = result["acoustic_seconds"] / result["audio_seconds"]
    if args.device == "cuda":
        result["cuda_memory"] = {
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "allocated_after_close_bytes": torch.cuda.memory_allocated(),
            "reserved_after_close_bytes": torch.cuda.memory_reserved(),
        }
    write_json(run / "summary.json", result)
    if args.device == "cuda":
        if result["cuda_memory"]["allocated_after_close_bytes"]:
            raise RuntimeError("CUDA tensors remain allocated; refusing baseline handoff")
        # Engine.close and every recognize CUDA cleanup have finished before handoff.
        write_json(
            args.output / "gpu-complete.json",
            {
                "status": "complete",
                "completed_at": datetime.now(UTC).isoformat(),
                "clips": len(diagnostics),
                "utterance_ids": [d["id"] for d in diagnostics],
                "model_id": meta["model_id"],
                "model_revision": args.model.name,
                "summary": str(run / "summary.json"),
                "phone_outputs": str(run / "phones"),
                "cuda_memory_released": True,
                "cuda_memory": result["cuda_memory"],
            },
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
