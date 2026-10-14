"""One guarded batch call; private output is saved on D:, stdout is aggregate-only."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from contextvoice import llm
from contextvoice.asr.cloud import CloudASRError, CloudASRTimeout
from contextvoice.asr.openrouter_transcribe import OpenRouterTranscribeEngine, OpenRouterUnavailable
from contextvoice.types import as_mono16k


def data_path(value: str) -> Path:
    path = Path(value).resolve()
    root = Path("D:/contextvoice-data").resolve()
    if not path.is_relative_to(root):
        raise argparse.ArgumentTypeError("path must be under D:/contextvoice-data")
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--allow-cloud", action="store_true")
    parser.add_argument(
        "--audio",
        type=data_path,
        help="Copied/public audio on D:. Omit to send 0.5 seconds synthetic silence.",
    )
    parser.add_argument("--output", required=True, type=data_path)
    parser.add_argument(
        "--endpoint", default="auto", choices=["auto", "audio/transcriptions", "chat/completions"]
    )
    parser.add_argument("--tag", default="s3-u-direct")
    parser.add_argument(
        "--language",
        default=None,
        help="Omit for automatic language detection; use en only for known English.",
    )
    parser.add_argument("--budget-usd", type=float, default=1.0)
    args = parser.parse_args(argv)
    if not args.allow_cloud:
        parser.error("--allow-cloud is required")
    try:
        if args.audio:
            audio, rate = sf.read(args.audio, dtype="float32", always_2d=True)
            audio = as_mono16k(audio, rate, channel_axis=1)
        else:
            audio = np.zeros(8000, dtype=np.float32)
        adapter = OpenRouterTranscribeEngine(
            model=args.model,
            endpoint=args.endpoint,
            allow_cloud=True,
            tag=args.tag,
            budget_usd=args.budget_usd,
            hints=False,
            language=args.language,
        )
        transcript = adapter.transcribe(audio)
        record = {
            "status": "ok",
            "model": args.model,
            "text": transcript.text,
            "latency_ms": transcript.latency_ms,
            "metadata": transcript.metadata,
            "fixture": "copied_or_public_audio" if args.audio else "synthetic_silence",
            "accuracy_measured": False,
        }
        code = 0
    except OpenRouterUnavailable:
        record, code = {"status": "shared_transport_unavailable"}, 2
    except llm.BudgetExceeded:
        record, code = {"status": "budget_or_pricing_refused"}, 2
    except CloudASRTimeout:
        record, code = {"status": "timeout_possible_charge"}, 2
    except CloudASRError:
        record, code = {"status": "provider_failed"}, 2
    except Exception:  # noqa: BLE001 -- no private input or provider error on stdout.
        record, code = {"status": "invalid_input_or_output"}, 2
    # The CLI never displays provider errors, paths, audio, or transcript text.
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        print(json.dumps({"status": "output_write_failed"}))
        return 2
    aggregate = {
        key: record[key] for key in ("status", "latency_ms", "accuracy_measured") if key in record
    }
    if record.get("metadata"):
        aggregate["cost_usd"] = record["metadata"].get("cost_usd")
    print(json.dumps(aggregate))
    return code


if __name__ == "__main__":
    sys.exit(main())
