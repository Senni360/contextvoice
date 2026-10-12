"""Offline paired no-context/hints pilot using a snapshot of a growing manifest."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path

from asr_smoke import backend_diagnostics, make_engine, package_versions, read_audio

from contextvoice.config import DATASETS_DIR, RUNS_DIR
from contextvoice.eval.metrics import score_text
from contextvoice.types import ContextBundle, Term


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=DATASETS_DIR / "synth-coding-pilot" / "manifest.jsonl"
    )
    parser.add_argument("--engine", choices=["whisper", "parakeet"], default="whisper")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--output", type=Path, default=RUNS_DIR / "asr-gpu" / "pilot.json")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    # Read once: later dataset growth cannot silently alter this run's cohort.
    records = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][: args.limit]
    if not records:
        parser.error("Manifest is empty")
    report = {
        "manifest": str(args.manifest),
        "engine": args.engine,
        "device": args.device,
        "versions": package_versions(),
        "records": [],
        "cohort": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    engine = make_engine(args.engine, args.device)
    started = time.perf_counter()
    try:
        with engine.session():
            report["load_ms"] = (time.perf_counter() - started) * 1000
            report["effective_device"] = engine.effective_device
            report["backend_diagnostics"] = backend_diagnostics(engine)
            engine.transcribe(read_audio(args.manifest.parent / records[0]["audio"]))
            for record in records:
                waveform = read_audio(args.manifest.parent / record["audio"])
                context_path = args.manifest.parent / "contexts" / f"{record['context_id']}.json"
                data = json.loads(context_path.read_text(encoding="utf-8"))
                ctx = ContextBundle(
                    terms=[Term(**t) for t in data.get("terms", [])],
                    summary=data.get("summary", ""),
                    snippets=data.get("snippets", []),
                )
                item = {
                    "id": record["id"],
                    "duration_s": len(waveform) / 16000,
                    "reference": record["text"],
                    "context": str(context_path),
                    "hint_terms": [t.text for t in ctx.top_terms(64)],
                }
                for condition, bundle in [("no_context", None), ("hints", ctx)]:
                    transcript = engine.transcribe(waveform, bundle)
                    item[condition] = {
                        "transcript": asdict(transcript),
                        "hint_diagnostics": getattr(engine, "hint_diagnostics", None),
                        "metrics": score_text(
                            record["text"],
                            transcript.text,
                            record.get("target_terms", []),
                            [t.text for t in ctx.terms],
                        ).to_dict(),
                    }
                report["records"].append(item)
                args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
                print(
                    f"{record['id']}: plain={item['no_context']['transcript']['text']!r}; hints={item['hints']['transcript']['text']!r}",
                    flush=True,
                )
    finally:
        engine.close()
    report["summary"] = {}
    for condition in ["no_context", "hints"]:
        metrics = [r[condition]["metrics"] for r in report["records"]]
        targets = sum(m["target_count"] for m in metrics)
        audio_s = sum(r["duration_s"] for r in report["records"])
        inference_ms = sum(r[condition]["transcript"]["latency_ms"] for r in report["records"])
        report["summary"][condition] = {
            "target_hits": sum(m["target_hits"] for m in metrics),
            "target_count": targets,
            "term_acc": sum(m["target_hits"] for m in metrics) / targets if targets else None,
            "wer": sum(m["word_errors"] for m in metrics)
            / max(1, sum(m["reference_words"] for m in metrics)),
            "term_fa_per_utterance": statistics.mean(m["term_fa"] for m in metrics),
            "audio_s": audio_s,
            "inference_s": inference_ms / 1000,
            "rtf": inference_ms / (audio_s * 1000),
        }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
