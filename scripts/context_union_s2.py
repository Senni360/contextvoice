"""Reference-free audio/phone proposal union, frozen acoustic selector, DEV then TEST."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import numpy as np
from context_theory_s2 import REPO, ROOT, RUN, digest, load, read, write

from contextvoice.acoustic_verify.policy import AcousticResult, decision_records, verify
from contextvoice.asr.whisper import WhisperEngine
from contextvoice.context.audio_candidates import (
    AudioProposalConfig,
    AudioTermRetriever,
    acoustic_proposals,
    phone_proposals,
    uncertain_spans,
    union_proposals,
)
from contextvoice.eval.metrics import contains_term, score_text
from contextvoice.eval.runner import load_audio

ROUND = RUN / "round2"
FILES = [
    "src/contextvoice/context/audio_candidates.py",
    "scripts/context_union_s2.py",
    "src/contextvoice/context/spoken_candidates.py",
    "src/contextvoice/acoustic_verify/policy.py",
    "src/contextvoice/acoustic_verify/scorer.py",
    "src/contextvoice/asr/whisper.py",
    "src/contextvoice/phonetics/g2p.py",
    "src/contextvoice/phonetics/phones.py",
    "src/contextvoice/eval/metrics.py",
    "scripts/context_theory_s2.py",
]


def identity():
    return {
        "sources": {p: digest(REPO / p, True) for p in FILES},
        "data": {
            p: digest(ROOT / p)
            for p in (
                "manifest.jsonl",
                "technical-lexical-manifest.jsonl",
                "hypotheses.jsonl",
                "fa-inventory.jsonl",
            )
        },
        "selector": digest(REPO / "docs/ideas/acoustic-verify-freeze.json"),
    }


def stats(values):
    return (
        {
            "n": len(values),
            "mean_ms": float(np.mean(values)),
            "p50_ms": float(np.percentile(values, 50)),
            "p95_ms": float(np.percentile(values, 95)),
            "max_ms": float(max(values)),
        }
        if values
        else {}
    )


def collect(split, output, config):
    output.mkdir(parents=True, exist_ok=False)
    cfg = AudioProposalConfig(**config)
    rows = load(split)
    saved = {r["id"]: r for r in read(ROOT / "hypotheses.jsonl")}
    local = {
        r["id"]: r["text"]
        for r in read(
            Path(
                f"D:/contextvoice-data/runs/s2-eval/balanced-tech-{split}-code-v3-luna-v1/paired.jsonl"
            )
        )
        if r["decision"] == "luna" and r["context"] == "production"
    }
    retriever = AudioTermRetriever(cfg)
    records, crops = [], []
    for item, tr, ctx, inventory, lexical in rows:
        tick = perf_counter()
        spans = uncertain_spans(tr, ctx, cfg)
        audio, _ = load_audio(ROOT / item["audio"])
        if (
            hashlib.sha256((ROOT / item["audio"]).read_bytes()).hexdigest()
            != saved[item["id"]]["audio_sha256"]
        ):
            raise ValueError("audio hash changed")
        spans = [
            s
            for s in spans
            if len(audio[int(s["audio_start"] * 16000) : int(s["audio_end"] * 16000)]) >= 320
        ]
        for rank, s in enumerate(spans):
            s["span_rank"] = rank
            s["job_index"] = len(crops)
            crops.append(audio[int(s["audio_start"] * 16000) : int(s["audio_end"] * 16000)])
        base = acoustic_proposals(tr, ctx)
        counts = Counter()
        for p in base:
            key = p["start"], p["end"]
            counts[key] += 1
            p["source_rank"] = counts[key]
        phone = phone_proposals(tr, ctx, spans, cfg)
        for p in phone:
            s = next(s for s in spans if (s["start"], s["end"]) == (p["start"], p["end"]))
            p["span_rank"] = s["span_rank"]
            p["span_probability"] = s["probability"]
            p["source_rank"] = (
                sum(
                    q["start"] == p["start"] and q["end"] == p["end"]
                    for q in phone[: phone.index(p)]
                )
                + 1
            )
        records.append(
            {
                "id": item["id"],
                "split": split,
                "lexical": lexical,
                "heard": tr.text,
                "reference": item["text"],
                "targets": item.get("target_terms", []),
                "inventory": inventory,
                "audio": str(ROOT / item["audio"]),
                "audio_sha256": saved[item["id"]]["audio_sha256"],
                "local_text": local[item["id"]],
                "spans": spans,
                "base_proposals": base,
                "phone_proposals": phone,
                "cpu_proposal_ms": (perf_counter() - tick) * 1000,
            }
        )
    write(
        output / "protocol.json",
        {
            "created_utc": datetime.now(UTC).isoformat(),
            "identity": identity(),
            "config": config,
            "split": split,
            "clips": len(rows),
            "spans": len(crops),
            "oracle_locations": False,
            "cloud_calls": 0,
            "selector_policy": "s2-acoustic-v1 unchanged",
        },
    )
    print(f"{split}: {len(crops)} reference-free windows over {len(rows)} clips", flush=True)
    retriever.prepare_terms([t.text for _, _, ctx, _, _ in rows for t in ctx.terms])
    vectors = retriever.encode_crops(crops) if crops else []
    np.save(output / "span-vectors.npy", np.stack(vectors) if vectors else np.zeros((0, 768)))
    if split == "dev" and crops:
        # True batch-one latency, separately from the batched proposal collection.
        old = retriever.config
        retriever.config = replace(old, batch_size=1)
        began = len(retriever.latencies)
        retriever.encode_crops(crops[:16])
        one = retriever.latencies[began:]
        retriever.config = old
    else:
        one = []
    for r, (_, tr, ctx, _, _) in zip(records, rows):
        indices = [s["job_index"] for s in r["spans"]]
        added = retriever.rank(tr, ctx, r["spans"], [vectors[i] for i in indices])
        for p in added:
            s = next(s for s in r["spans"] if (s["start"], s["end"]) == (p["start"], p["end"]))
            p["span_rank"] = s["span_rank"]
            p["span_probability"] = s["probability"]
            p["source_rank"] = (
                sum(
                    q["start"] == p["start"] and q["end"] == p["end"]
                    for q in added[: added.index(p)]
                )
                + 1
            )
        r["audio_proposals"] = added
        r["all_proposals"] = union_proposals(r["base_proposals"], r["phone_proposals"], added)
    latency = {
        "parameters": retriever.parameter_count,
        "variant": "text+audio; vision disabled; bf16",
        "batch_one": stats([s["batch_ms"] for s in one]),
        "batch_four_per_span": stats(
            [s["batch_ms"] / s["spans"] for s in retriever.latencies if s["spans"] > 1]
        ),
        "leases_seconds": retriever.lease_times,
        "peak_torch_allocated_bytes": retriever.peak_vram_bytes,
        "timing_scope": "warm feature extraction + tokenize + GPU forward + pooled vector to CPU; excludes weights/lock wait",
        "crop_seconds": stats([len(c) / 16 for c in crops]),
    }
    write(output / "embedding-latency.json", latency)
    retriever.close()
    print("Embedding GPU leases released; scoring with Whisper next", flush=True)
    # Preserve full candidate union for recall; only score candidates admitted by
    # the unchanged frozen phone gate. Impossible admissions require no GPU work.
    engine = WhisperEngine(local_files_only=True, lock_timeout=-1)
    cursor = 0
    with (output / "records.jsonl").open("x", encoding="utf-8") as handle:
        while cursor < len(rows):
            with engine.session():
                began = perf_counter()
                while cursor < len(rows) and perf_counter() - began < 45:
                    r = records[cursor]
                    _, tr, ctx, _, _ = rows[cursor]
                    eligible = [p for p in r["all_proposals"] if p["phone_distance"] <= 0.42]
                    audio, _ = load_audio(Path(r["audio"]))
                    tick = perf_counter()
                    result = verify(audio, tr, ctx, engine._ensure_backend(), proposed=eligible)
                    r["scoring_ms"] = (perf_counter() - tick) * 1000
                    score_index = {
                        (p["start"], p["end"], p["candidate"]): p for p in result.proposals
                    }
                    for group in (
                        "base_proposals",
                        "phone_proposals",
                        "audio_proposals",
                        "all_proposals",
                    ):
                        r[group] = [
                            {**p, **score_index.get((p["start"], p["end"], p["candidate"]), {})}
                            for p in r[group]
                        ]
                    handle.write(json.dumps(r, allow_nan=False) + "\n")
                    handle.flush()
                    cursor += 1
            print(f"{split}: acoustic scored {cursor}/{len(rows)}, GPU released", flush=True)
    return records


def selected_proposals(r, policy):
    groups = [r["base_proposals"]]
    for source in policy["sources"]:
        group = []
        for p in r[source + "_proposals"]:
            if (
                p.get("span_rank", 0) >= policy["max_spans"]
                or p.get("source_rank", 1) > policy["top_k"]
            ):
                continue
            if p.get("span_probability", 1) > policy["max_probability"]:
                continue
            if source == "audio" and p.get("embedding_cosine", -1) < policy["min_audio_cosine"]:
                continue
            group.append(p)
        groups.append(group)
    return union_proposals(*groups)


def evaluate(records, policy):
    metrics = defaultdict(Counter)
    outputs = []
    for r in records:
        proposals = selected_proposals(r, policy)
        scored = [p for p in proposals if "score" in p]
        acoustic = AcousticResult(r["heard"], proposals, decision_records(r["heard"], scored))
        text = acoustic.apply(r["local_text"])
        m = score_text(r["reference"], text, r["targets"], r["inventory"])
        raw = score_text(r["reference"], r["heard"], r["targets"], r["inventory"])
        recall = {
            str(k): sum(
                any(
                    contains_term(p["candidate"], t)
                    for p in proposals
                    if p.get("source_rank", 1) <= k
                )
                for t in r["targets"]
            )
            for k in (1, 3, 5)
        }
        counters = {
            "clips": 1,
            "hits": m.target_hits,
            "targets": m.target_count,
            "fa": m.term_fa,
            "new_fa": len(set(m.false_terms) - set(raw.false_terms)),
            "word_errors": m.word_errors,
            "reference_words": m.reference_words,
            "proposals": len(proposals),
            "scored_proposals": len(scored),
            **{"recall_at_" + k: v for k, v in recall.items()},
        }
        for key in ("all", "lexical" if r["lexical"] else "controls"):
            metrics[key].update(counters)
        outputs.append(
            {
                "id": r["id"],
                "text": text,
                "metrics": m.to_dict(),
                "recall": recall,
                "accepted": [
                    asdict(s) for s in acoustic.verified_spans if s.outcome == "candidate"
                ],
            }
        )
    return {
        key: {
            **dict(v),
            "term_acc": v["hits"] / v["targets"] if v["targets"] else None,
            "wer": v["word_errors"] / v["reference_words"],
        }
        for key, v in metrics.items()
    }, outputs


def tune(output):
    records = read(output / "records.jsonl")
    trials = []
    for sources in ([], ["phone"], ["audio"], ["phone", "audio"]):
        for spans in (12, 24):
            for probability in (0.35, 0.5, 0.7, 0.8, 1.0):
                for cosine in (0.0, 0.65, 0.75):
                    p = {
                        "sources": sources,
                        "max_spans": spans,
                        "top_k": 3,
                        "max_probability": probability,
                        "min_audio_cosine": cosine,
                    }
                    summary, _ = evaluate(records, p)
                    trials.append({"policy": p, "metrics": summary})
    candidates = [t for t in trials if t["policy"]["sources"] == ["phone", "audio"]]
    best = min(
        candidates,
        key=lambda t: (
            t["metrics"]["all"]["new_fa"],
            -t["metrics"]["lexical"]["hits"],
            t["metrics"]["all"]["word_errors"],
            t["metrics"]["all"]["proposals"],
        ),
    )
    primary = best["policy"]
    policies = {
        "acoustic_baseline": {**primary, "sources": []},
        "phone_plus_acoustic": {**primary, "sources": ["phone"]},
        "audio_plus_acoustic": {**primary, "sources": ["audio"]},
        "union_plus_acoustic": primary,
    }
    summary = {}
    for name, p in policies.items():
        summary[name], outputs = evaluate(records, p)
        write(output / (name + "-outputs.json"), outputs)
    write(output / "grid.json", trials)
    write(output / "summary.json", summary)
    write(
        output / "selected.json",
        {
            "policy": primary,
            "policies": policies,
            "selection_rule": "min new FA relative raw, max DEV lexical hits, min WER, min proposal exposure",
        },
    )
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["dev", "freeze", "test"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, default=ROUND / "frozen.json")
    args = parser.parse_args()
    if args.output.resolve().drive.upper() != "D:" or args.freeze.resolve().drive.upper() != "D:":
        parser.error("all artifacts stay on D:")
    ROUND.mkdir(parents=True, exist_ok=True)
    if args.command == "dev":
        collect("dev", args.output, asdict(AudioProposalConfig()))
        tune(args.output)
    elif args.command == "freeze":
        if args.freeze.exists():
            raise ValueError("freeze already exists")
        chosen = json.loads((args.output / "selected.json").read_text())
        protocol = json.loads((args.output / "protocol.json").read_text())
        if protocol["identity"] != identity():
            raise ValueError("DEV source changed")
        write(
            args.freeze,
            {
                **chosen,
                "config": protocol["config"],
                "identity": identity(),
                "frozen_utc": datetime.now(UTC).isoformat(),
                "dev_summary": json.loads((args.output / "summary.json").read_text()),
                "cloud_calls": 0,
                "test_once": True,
            },
        )
    else:
        frozen = json.loads(args.freeze.read_text())
        if frozen["identity"] != identity():
            raise ValueError("frozen source changed")
        with args.freeze.with_suffix(".test-started.json").open("x") as handle:
            json.dump(
                {
                    "freeze_sha256": digest(args.freeze),
                    "output": str(args.output),
                    "started_utc": datetime.now(UTC).isoformat(),
                },
                handle,
            )
        records = collect("test", args.output, frozen["config"])
        summary = {}
        for name, p in frozen["policies"].items():
            summary[name], outputs = evaluate(records, p)
            write(args.output / (name + "-outputs.json"), outputs)
        write(args.output / "summary.json", summary)
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
