"""DEV-only localized candidate-prompt re-decoding ablation, no labels as inputs.

Each proposed span uses saved raw Whisper word timestamps and 0.6 s padding.
Only complete original-context candidates can be accepted. Full decoded crop
text never replaces the utterance, so neighboring speech remains heard-first.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import time
from pathlib import Path

from acoustic_verify_s2 import DATA, evaluate, rows, sha, write

from contextvoice.asr.whisper import WhisperEngine
from contextvoice.eval.runner import load_audio


def timed_words(heard, words):
    position = 0
    result = []
    for word in words:
        text = word["text"].strip()
        offset = heard.find(text, position)
        if offset < 0:
            raise ValueError("saved timestamp word does not map to heard text")
        result.append((offset, offset + len(text), word["start"], word["end"]))
        position = offset + len(text)
    return result


def decode(backend, audio, prompt):
    segments, _ = backend.transcribe(
        audio,
        language="en",
        beam_size=5,
        temperature=0,
        initial_prompt=prompt,
        condition_on_previous_text=False,
        word_timestamps=False,
        vad_filter=False,
    )
    try:
        return " ".join(s.text.strip() for s in segments)
    finally:
        segments.close()


def collect(evidence, output):
    records = rows(evidence / "evidence.jsonl")
    assert all(r["split"] == "dev" for r in records), "DEV-only ablation"
    saved = {r["id"]: r for r in rows(DATA / "hypotheses.jsonl")}
    if output.exists():
        raise ValueError("use a new output file")
    engine = WhisperEngine(local_files_only=True, lock_timeout=-1)
    import torch  # noqa: F401

    before = sha(Path(__file__))
    cursor = 0
    while cursor < len(records):
        with engine.session():
            start = time.perf_counter()
            while cursor < len(records) and time.perf_counter() - start < 60:
                record = records[cursor]
                if record["proposals"]:
                    audio, duration = load_audio(Path(record["audio"]))
                    assert (
                        hashlib.sha256(Path(record["audio"]).read_bytes()).hexdigest()
                        == record["audio_sha256"]
                    )
                    ticks = timed_words(record["heard"], saved[record["id"]]["transcript"]["words"])
                    spans = {}
                    for p in record["proposals"]:
                        spans.setdefault((p["start"], p["end"]), []).append(p)
                    for (first, end), group in spans.items():
                        words = [w for w in ticks if w[0] < end and first < w[1]]
                        if not words:
                            raise ValueError("no timing for proposed span")
                        low, high = max(0, words[0][2] - 0.6), min(duration, words[-1][3] + 0.6)
                        prompt = ", ".join(
                            [group[0]["heard"], *dict.fromkeys(p["candidate"] for p in group)]
                        )
                        started = time.perf_counter()
                        text = decode(
                            engine._ensure_backend(),
                            audio[int(low * 16000) : int(high * 16000)],
                            prompt,
                        )
                        for p in group:
                            p["crop_decode"] = {
                                "text": text,
                                "prompt": prompt,
                                "start_s": low,
                                "end_s": high,
                                "latency_ms": (time.perf_counter() - started) * 1000,
                            }
                            matched = bool(
                                re.search(
                                    r"(?<!\w)" + re.escape(p["candidate"]) + r"(?!\w)",
                                    text,
                                    re.IGNORECASE,
                                )
                            )
                            p["evidence"][0]["crop_match"] = 1.0 if matched else -1.0
                cursor += 1
        print(f"DEV cropped decode {cursor}/{len(records)}", flush=True)
    assert before == sha(Path(__file__))
    write(output, records)
    for generator in ("default", "broad"):
        policy = {
            "mode": "rescue",
            "generator": generator,
            "field": "crop_match",
            "forms": "written",
            "similarity_weight": 0,
            "context_weight": 0,
            "phone_weight": 0,
            "max_phone_distance": 0.42,
            "threshold": 0.5,
        }
        print(generator, evaluate(records, policy))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve().drive.upper() != "D:":
        parser.error("outputs must be on D:")
    collect(args.evidence, args.output)
