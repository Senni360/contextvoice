"""Replay all four control context manifests on identical recorded real ASR.

No model/phone/LLM calls; reference labels enter shared metrics only after fusion.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

from decoder_evaluate import load_context, read_jsonl

from contextvoice.decoder.experiment import parse_transcript
from contextvoice.decoder.metrics import summarize
from contextvoice.fusion import fuse_no_phones


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--hypotheses", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(Path("D:/contextvoice-data").resolve()):
        parser.error("output must live under D:/contextvoice-data")
    source = {r["id"]: r for r in read_jsonl(args.hypotheses)}
    grouped, rows = {}, []
    for variant in ("project", "homophones", "unrelated", "none"):
        current = []
        for label in read_jsonl(args.dataset / f"manifest.{variant}.jsonl"):
            if label.get("split") != args.split:
                continue
            record = source[label["id"]]
            path = args.dataset / label["audio"]
            if record["audio_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError("ASR/audio hash mismatch")
            transcript = parse_transcript(record)
            ctx = load_context(args.dataset, label["context_id"])
            began = time.perf_counter()
            rich = fuse_no_phones(transcript, ctx)
            elapsed = (time.perf_counter() - began) * 1000
            row = {
                "id": label["id"],
                "variant": variant,
                "reference": label["text"],
                "target_terms": label["target_terms"],
                "context_terms": [t.text for t in ctx.terms],
                "baseline": {"text": transcript.text, "latency_ms": transcript.latency_ms},
                "context": {"text": rich.plain(), "latency_ms": elapsed},
                "annotated": rich.annotated(),
                "audio_sha256": record["audio_sha256"],
            }
            rows.append(row)
            current.append(row)
        grouped[variant] = {field: summarize(current, field) for field in ("baseline", "context")}
    report = {
        "label": "same real recorded ASR, four independent context manifests; no phones or LLM",
        "split": args.split,
        "source_records": len(source),
        "replay_rows": len(rows),
        "distinct_utterances": len({r["id"] for r in rows}),
        "code_sha256": hashlib.sha256(
            (Path(__file__).parents[1] / "src/contextvoice/fusion/matcher.py").read_bytes()
        ).hexdigest(),
        "summary": grouped,
        "rows": rows,
        "paid_spend_usd": 0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {"summary": grouped, "distinct_utterances": report["distinct_utterances"]}, indent=2
        )
    )


if __name__ == "__main__":
    main()
