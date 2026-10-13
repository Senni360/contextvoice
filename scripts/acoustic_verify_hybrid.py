"""Fixed span-only Gemini experiment: DEV first, then fresh TEST, no tuning/retries."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from acoustic_verify_round2 import ROOT, RUN, aggregate, rows, sha, stats, write

from contextvoice import llm
from contextvoice.acoustic_verify.policy import AcousticResult, VerifiedSpan, decision_records
from contextvoice.acoustic_verify.uncertain import crop_spelling, uncertain_crops
from contextvoice.asr.cloud import GeminiAudioEngine
from contextvoice.eval.runner import load_audio
from contextvoice.types import ContextBundle, Term, Transcript, WordHyp

TAG = "s2-x-acoustic"


def dev_inputs():
    data = Path("D:/contextvoice-data/datasets/s2-hard-human-balanced-technical-v1")
    raw = {r["id"]: r for r in rows(data / "hypotheses.jsonl")}
    result = []
    for r in rows(RUN / "dev-final-v1/evidence.jsonl"):
        saved = raw[r["id"]]
        ps = r["proposals"]
        for p in ps:
            p["score"] = (
                p["evidence"][0]["audio_mean_delta"]
                + 4 * (p["similarity"] - 0.68)
                - 4 * p["phone_distance"]
            )
        verification = AcousticResult(r["heard"], ps, decision_records(r["heard"], ps))
        r.update(
            context=saved["context"],
            transcript=saved["transcript"],
            acoustic=verification.apply(),
            verified_spans=[asdict(s) for s in verification.verified_spans],
            saved_asr_ms=saved["transcript"]["latency_ms"],
        )
        result.append(r)
    return result


class TaggedChat:
    def __init__(self):
        self.last = {}

    def __call__(self, messages, model, **kwargs):
        kwargs.pop("tag", None)
        kwargs["budget_usd"] = 1.0
        self.last = {}
        result = llm.chat(messages, model, tag=TAG, **kwargs)
        self.last = {
            "request_latency_ms": result.request_latency_ms,
            "provider": result.provider,
            "service_tier": result.service_tier,
            "cost_usd": result.cost_usd,
        }
        return result


def tag_spend():
    with llm._LEDGER_LOCK:
        return llm._spent_unlocked(TAG)


def run(split, output, freeze=None):
    if output.exists():
        raise ValueError("preserve previous attempts; output directory already exists")
    source = {
        p: sha(ROOT / p)
        for p in (
            "src/contextvoice/acoustic_verify/uncertain.py",
            "scripts/acoustic_verify_hybrid.py",
            "src/contextvoice/asr/cloud.py",
            "src/contextvoice/llm.py",
        )
    }
    config = {
        "candidate_score": 0.75,
        "low_word_prob": 0.35,
        "padding_s": 0.12,
        "merge": "exact_context_spelling_only",
        "model": "google/gemini-3.8-flash",
        "max_tokens": 512,
        "max_context_terms": 48,
        "timeout": 30,
        "no_tuning": True,
        "tag": TAG,
        "cumulative_budget_usd": 1.0,
    }
    if split == "test":
        frozen = json.loads(freeze.read_text())
        assert frozen["config"] == config and frozen["source_sha256"] == source
        with freeze.with_suffix(".test-started.json").open("x") as file:
            json.dump({"output": str(output), "started_utc": datetime.now(UTC).isoformat()}, file)
        records = rows(RUN / "fresh-round2-v1/records.jsonl")
    else:
        records = dev_inputs()
    output.mkdir(parents=True)
    # Plan EVERY crop before any reference scoring or paid call; no GPU model is resident.
    for r in records:
        c, t = r["context"], r["transcript"]
        ctx = ContextBundle(
            [Term(**term) for term in c["terms"]], c.get("snippets", []), c.get("summary", "")
        )
        raw = Transcript(t["text"], [WordHyp(**w) for w in t["words"]])
        audio, duration = load_audio(Path(r["audio"]))
        r["crops"] = [
            asdict(s)
            for s in uncertain_crops(
                raw, ctx, [VerifiedSpan(**s) for s in r["verified_spans"]], duration
            )
        ]
        r["duration_s"] = duration
        del audio
    protocol = {
        "split": split,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "config": config,
        "source_sha256": source,
        "selected_ids": [r["id"] for r in records],
        "planned_cloud_clips": sum(bool(r["crops"]) for r in records),
        "planned_crops": sum(len(r["crops"]) for r in records),
        "note": "spans-only crop is distinct from whole-cloud hybrid; frozen acoustic thresholds reused",
    }
    write(output / "protocol.json", protocol)
    print(
        json.dumps(
            {
                "split": split,
                "clips": len(records),
                "planned_cloud_clips": protocol["planned_cloud_clips"],
                "planned_crops": protocol["planned_crops"],
                "tag_spend_before": tag_spend(),
            }
        ),
        flush=True,
    )
    tagged = TaggedChat()
    cloud = GeminiAudioEngine(
        allow_cloud=True,
        model=config["model"],
        timeout=config["timeout"],
        max_tokens=config["max_tokens"],
        budget_usd=1.0,
        chat_fn=tagged,
    )
    consecutive_failures, blocked = 0, False
    with (output / "records.jsonl").open("w", encoding="utf-8") as file:
        for index, r in enumerate(records):
            c = r["context"]
            ctx = ContextBundle(
                [Term(**term) for term in c["terms"]], c.get("snippets", []), c.get("summary", "")
            )
            audio, _ = load_audio(Path(r["audio"]))
            assert hashlib.sha256(Path(r["audio"]).read_bytes()).hexdigest() == r["audio_sha256"]
            accepted = [s for s in r["verified_spans"] if s["outcome"] == "candidate"]
            edits = [(s["start_char"], s["end_char"], s["selected_text"]) for s in accepted]
            r["cloud_ms"], r["cloud_dispatched"], r["cloud_failures"] = 0.0, 0, 0
            for crop in r["crops"]:
                if blocked:
                    crop["status"] = "skipped:budget_or_three_failures"
                    continue
                r["cloud_dispatched"] += 1
                started = time.perf_counter()
                try:
                    decoded = cloud.transcribe(
                        audio[int(crop["start_s"] * 16000) : int(crop["end_s"] * 16000)], ctx
                    )
                    crop["status"] = "ok"
                    crop["cloud_text"] = decoded.text
                    crop["provider_metadata"] = tagged.last
                    spelling = crop_spelling(decoded.text, ctx)
                    crop["accepted_spelling"] = spelling
                    if spelling is not None:
                        edits.append((crop["start_char"], crop["end_char"], spelling))
                    consecutive_failures = 0
                except llm.BudgetExceeded:
                    crop["status"] = "failed:budget"
                    blocked = True
                    r["cloud_failures"] += 1
                except Exception:  # noqa: BLE001 -- redact cloud/provider failures, retain local.
                    crop["status"] = "failed:cloud"
                    consecutive_failures += 1
                    r["cloud_failures"] += 1
                    blocked = consecutive_failures >= 3
                crop["cloud_ms"] = (time.perf_counter() - started) * 1000
                r["cloud_ms"] += crop["cloud_ms"]
            text = r["heard"]
            for low, high, replacement in sorted(edits, reverse=True):
                text = text[:low] + replacement + text[high:]
            r["span_hybrid"] = text
            r["stage_ms"] = r["proposal_ms"] + r["scoring_ms"] + r["cloud_ms"]
            r["composed_ms"] = r["saved_asr_ms"] + r["stage_ms"]
            file.write(json.dumps(r, allow_nan=False) + "\n")
            file.flush()
            if (index + 1) % 10 == 0 or index + 1 == len(records):
                print(
                    json.dumps(
                        {
                            "split": split,
                            "completed": index + 1,
                            "total": len(records),
                            "tag_spend_usd": tag_spend(),
                        }
                    ),
                    flush=True,
                )
    assert source == {p: sha(ROOT / p) for p in source}
    hard = [r for r in records if r["cohort"] == "lexical"]
    controls = [r for r in records if r["cohort"] == "negative_control"]
    summary = {
        "split": split,
        "hard": {k: aggregate(hard, k) for k in ("heard", "acoustic", "span_hybrid")},
        "controls": {k: aggregate(controls, k) for k in ("heard", "acoustic", "span_hybrid")},
        "routed_clips": sum(r["cloud_dispatched"] > 0 for r in hard),
        "routing_fraction": sum(r["cloud_dispatched"] > 0 for r in hard) / len(hard),
        "cloud_calls": sum(r["cloud_dispatched"] for r in hard),
        "cloud_failed_calls": sum(r["cloud_failures"] for r in hard),
        "composed_latency": stats([r["composed_ms"] for r in hard]),
        "added_latency": stats([r["stage_ms"] for r in hard]),
        "cloud_client_latency": stats(
            [s["cloud_ms"] for r in hard for s in r["crops"] if "cloud_ms" in s]
        ),
        "tag_cumulative_spend_usd": tag_spend(),
        "latency_scope": "measured new crop client + acoustic stages + saved warm ASR; excludes admission/model load; cloud-only is earlier saved client",
    }
    if split == "test":
        summary["cloud_only"] = aggregate(hard, "saved_cloud")
        summary["cloud_only_latency"] = stats(
            [r["saved_cloud_ms"] for r in hard if r["saved_cloud_ms"] is not None]
        )
    write(output / "summary.json", summary)
    if split == "dev":
        if freeze is None or freeze.exists():
            raise ValueError("DEV requires a new freeze output")
        write(
            freeze,
            {
                "config": config,
                "source_sha256": source,
                "frozen_at_utc": datetime.now(UTC).isoformat(),
                "dev_summary": str(output / "summary.json"),
            },
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve().drive.upper() != "D:":
        parser.error("outputs must be on D:")
    run(args.split, args.output, args.freeze)
