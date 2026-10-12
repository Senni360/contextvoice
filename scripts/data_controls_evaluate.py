"""Measure complete control ablations with a strictly local two-thread Whisper CPU model."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from contextvoice.data.controls import (
    DEFAULT_ROOT,
    DEFAULT_RUN,
    atomic_text,
    jsonl,
    sha256,
    write_json,
)
from contextvoice.data.controls_corpus import ABLATIONS
from contextvoice.data.controls_score import score_predictions
from contextvoice.eval.manifest import load_context, load_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="complete local faster-whisper model directory; never a remote ID",
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RUN / "whisper-tiny-cpu")
    parser.add_argument("--split", choices=["dev", "test"])
    parser.add_argument("--condition", choices=["clean", "noise"])
    args = parser.parse_args()
    if not all(
        (args.model / name).is_file()
        for name in ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")
    ):
        raise ValueError("--model must contain complete local CTranslate2 Whisper assets")
    summary = json.loads((args.root / "summary.json").read_text(encoding="utf-8"))
    if summary["status"] != "complete":
        raise ValueError("finish controls generation before paired evaluation")
    import soundfile as sf
    from faster_whisper import WhisperModel

    from contextvoice.asr.whisper import context_hints

    dataset = load_manifest(args.root / "manifest.jsonl", split=args.split)
    metadata = {
        r["id"]: r
        for r in map(
            json.loads, (args.root / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
        )
    }
    utterances = [
        u
        for u in dataset
        if args.condition is None or metadata[u.id]["condition"] == args.condition
    ]
    contexts = {a: load_context(args.root / "contexts" / f"{a}.json") for a in ABLATIONS}
    model = WhisperModel(
        str(args.model),
        device="cpu",
        compute_type="int8",
        cpu_threads=2,
        num_workers=1,
        local_files_only=True,
    )
    rows, timing = [], []
    started = perf_counter()
    for utterance in utterances:
        audio, rate = sf.read(utterance.audio_path, dtype="float32")
        if rate != 16000 or audio.ndim != 1:
            raise ValueError("controls must be mono 16 kHz")
        for ablation in ABLATIONS:
            prompt, hotwords = context_hints(contexts[ablation])
            begin = perf_counter()
            segments, _ = model.transcribe(
                audio,
                language="en",
                beam_size=5,
                temperature=0.0,
                initial_prompt=prompt,
                hotwords=hotwords,
                vad_filter=False,
                condition_on_previous_text=False,
                word_timestamps=False,
            )
            hypothesis = " ".join(segment.text.strip() for segment in segments).strip()
            elapsed = perf_counter() - begin
            rows.append({"id": utterance.id, "ablation": ablation, "hypothesis": hypothesis})
            timing.append(
                {
                    "id": utterance.id,
                    "ablation": ablation,
                    "latency_s": elapsed,
                    "duration_s": len(audio) / rate,
                }
            )
        atomic_text(args.output_dir / "predictions.jsonl", jsonl(rows))
        write_json(
            args.output_dir / "progress.json",
            {
                "completed_pairs": len(rows),
                "planned_pairs": len(utterances) * 4,
                "elapsed_s": perf_counter() - started,
                "gpu_used": False,
                "spend_usd": 0,
            },
        )
        if len(rows) % 40 == 0:
            print(f"Decoded {len(rows)}/{len(utterances) * 4} paired outputs", flush=True)
    report = score_predictions(
        args.root, args.output_dir / "predictions.jsonl", split=args.split, condition=args.condition
    )
    report["baseline"] = {
        "model_directory": str(args.model),
        "model_sha256": sha256(args.model / "model.bin"),
        "faster_whisper": version("faster-whisper"),
        "ctranslate2": version("ctranslate2"),
        "device": "cpu",
        "compute_type": "int8",
        "cpu_threads": 2,
        "num_workers": 1,
        "beam_size": 5,
        "temperature": 0,
        "vad_filter": False,
        "condition_on_previous_text": False,
        "word_timestamps": False,
        "elapsed_s": perf_counter() - started,
        "spend_usd": 0,
        "decode_latency_s": sum(t["latency_s"] for t in timing),
        "decoded_audio_s": sum(t["duration_s"] for t in timing),
        "timings": timing,
    }
    write_json(args.output_dir / "paired-report.json", report)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
