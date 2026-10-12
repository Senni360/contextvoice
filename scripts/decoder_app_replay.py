"""Run actual app contracts on real waveforms with cached independent ASR/phones.

This verifies integration and rendering, not fresh acoustic or end-to-end speed.
References enter scoring only after the app pipeline returns its prediction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from decoder_evaluate import load_context, read_jsonl
from decoder_round2 import CachedChat, phone_record

from contextvoice.app.pipeline import Pipeline, PipelineOptions
from contextvoice.decoder.experiment import parse_transcript
from contextvoice.decoder.metrics import summarize
from contextvoice.decoder.spans import ConstrainedSpanDecoder
from contextvoice.fusion import fuse
from contextvoice.types import as_mono16k


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--hypotheses", type=Path, required=True)
    parser.add_argument("--phones", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(Path("D:/contextvoice-data").resolve()):
        parser.error("output must live under D:/contextvoice-data")
    import soundfile as sf

    records = {r["id"]: r for r in read_jsonl(args.hypotheses)}
    chat = CachedChat(Path("D:/contextvoice-data/runs/decoder-real/chat-cache"))
    model = "openai/gpt-4.1-mini"
    engine = ConstrainedSpanDecoder(model, chat_fn=chat, tag="decoder-real", budget_usd=4)
    rows, failures = [], []
    for label in read_jsonl(args.manifest):
        if label.get("split") != args.split:
            continue
        try:
            source = records[label["id"]]
            path = args.manifest.parent / label["audio"]
            audio_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            if audio_hash != source["audio_sha256"]:
                raise ValueError("recorded ASR/audio hash mismatch")
            transcript = parse_transcript(source)
            phones, provenance = phone_record(args.phones, label["id"], audio_hash)
            if phones is None:
                raise ValueError("missing acoustic phone sidecar")
            context = load_context(args.manifest.parent, label.get("context_id", ""))
            waveform, rate = sf.read(path, dtype="float32")
            waveform = as_mono16k(waveform, rate)
            pipeline = Pipeline(
                SimpleNamespace(transcribe=lambda audio, ctx, cached=transcript: cached),
                phonetic=SimpleNamespace(recognize=lambda audio, cached=phones: cached),
                fusion=fuse,
                decoder=engine.decode,
                options=PipelineOptions(model=model, allow_cloud=True),
                use_gpu_lock=False,
                auto_context=False,
            )
            result = pipeline.transcribe(waveform, ctx=context)
            rows.append(
                {
                    "id": label["id"],
                    "reference": label["text"],
                    "target_terms": label.get("target_terms", []),
                    "context_terms": [t.text for t in context.terms],
                    "audio_sha256": audio_hash,
                    "phones": provenance,
                    "baseline": {"text": transcript.text, "latency_ms": transcript.latency_ms},
                    "app": {
                        "text": result.text,
                        "status": result.stage_status.get("decoder"),
                        "latency_ms": result.timings_ms.get("total", 0),
                        "annotated": result.rich.annotated(),
                    },
                    "pipeline": result.to_dict(),
                }
            )
        except Exception as exc:  # noqa: BLE001 -- safe error categories only.
            failures.append({"id": label["id"], "error": type(exc).__name__})
    report = {
        "label": "actual app pipeline; independent recorded acoustic-stage replay",
        "split": args.split,
        "model": model,
        "paid_tag": "decoder-real",
        "timing_note": "cached ASR/phone latencies are historical; app wall is replay only",
        "code_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path(__file__),
                Path(__file__).parents[1] / "src/contextvoice/decoder/spans.py",
                Path(__file__).parents[1] / "src/contextvoice/fusion/matcher.py",
                Path(__file__).parents[1] / "src/contextvoice/app/pipeline.py",
            )
        },
        "summary": {field: summarize(rows, field) for field in ("baseline", "app")},
        "rows": rows,
        "failures": failures,
        "chat_events": chat.events,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"summary": report["summary"], "failures": failures}, indent=2))
    return 1 if failures or not rows else 0


if __name__ == "__main__":
    raise SystemExit(main())
