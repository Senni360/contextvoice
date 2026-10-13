"""Frozen public hard-speech cloud run; no local inference or reference prompting."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soundfile as sf

from contextvoice import llm
from contextvoice.asr.cloud import (
    DEFAULT_GEMINI_MODEL,
    HARD_CLOUD_SPEND_TAG,
    CloudASRTimeout,
    GeminiAudioEngine,
)
from contextvoice.config import DATA_ROOT
from contextvoice.eval.manifest import load_context, load_manifest
from contextvoice.eval.metrics import score_text
from contextvoice.types import ContextBundle, as_mono16k


def read_jsonl(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def inventory_index(path):
    indexed = {}
    for row in read_jsonl(path):
        uid, terms = row["id"], row["context_terms"]
        if (
            uid in indexed
            or not isinstance(terms, list)
            or any(not isinstance(t, str) or not t.strip() for t in terms)
        ):
            raise ValueError("FA inventory needs unique IDs and complete string term lists")
        indexed[uid] = sorted(set(terms))
    return indexed


def spend_snapshot(tag=HARD_CLOUD_SPEND_TAG):
    """Read accounting fields only; unresolved request reservations remain charged."""
    with llm._LEDGER_LOCK:
        rows = read_jsonl(llm.LEDGER) if llm.LEDGER.exists() else []
    records, global_total = {}, 0.0
    for row in rows:
        cost = float(row.get("cost_usd", 0))
        global_total += cost
        if row.get("tag") == tag:
            records.setdefault(row.get("request_id"), []).append(row)
    settled, reserved, estimated, unresolved = 0.0, 0.0, 0.0, 0
    for events in records.values():
        total = sum(float(r.get("cost_usd", 0)) for r in events)
        last = events[-1]
        if last.get("status") == "settled":
            settled += total
            if last.get("estimated"):
                estimated += total
        elif last.get("status") != "rejected":
            reserved += total
            unresolved += 1
    return {
        "tag": tag,
        "settled_usd": settled,
        "unresolved_reserved_usd": reserved,
        "recorded_reserved_usd": settled + reserved,
        "estimated_within_settled_usd": estimated,
        "unresolved_requests": unresolved,
        "global_recorded_reserved_usd": global_total,
    }


def summarize(rows):
    ok = [r for r in rows if r["status"] == "ok"]
    times = [r["timings_ms"]["asr"] for r in ok]
    attempted_times = [r["timings_ms"]["asr"] for r in rows if r["engine_called"]]
    targets = sum(r["metrics"]["target_count"] for r in rows)
    hits = sum(r["metrics"]["target_hits"] for r in rows)
    errors = sum(r["metrics"]["word_errors"] for r in rows)
    words = sum(r["metrics"]["reference_words"] for r in rows)
    fa = sum(r["metrics"]["term_fa"] for r in ok)
    return {
        "rows": len(rows),
        "ok": len(ok),
        "failures": len(rows) - len(ok),
        "attempted": sum(r["engine_called"] for r in rows),
        "target_hits": hits,
        "target_count": targets,
        "term_acc": hits / targets if targets else None,
        "word_errors": errors,
        "reference_words": words,
        "wer": errors / max(1, words),
        "term_fa": fa if len(ok) == len(rows) else None,
        "term_fa_successful": fa,
        "term_fa_unknown_rows": len(rows) - len(ok),
        "latency_n": len(times),
        "p50_ms": float(np.percentile(times, 50)) if times else None,
        "p95_ms": float(np.percentile(times, 95)) if times else None,
        "attempted_latency_n": len(attempted_times),
        "attempted_p50_ms": float(np.percentile(attempted_times, 50)) if attempted_times else None,
        "attempted_p95_ms": float(np.percentile(attempted_times, 95)) if attempted_times else None,
    }


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    # Windows readers can briefly deny replacement. Retry only the local write;
    # never rerun inference. Persisted JSONL rows remain the recovery boundary.
    for attempt in range(20):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset", required=True, help="Exact paired evaluator dataset label")
    parser.add_argument(
        "--selection",
        type=Path,
        help="Frozen JSON {dataset,manifest_sha256,split,ids}; exact ID order",
    )
    parser.add_argument("--source-assignment", type=Path, required=True)
    parser.add_argument("--fa-inventory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--allow-cloud", action="store_true")
    parser.add_argument("--model", default=DEFAULT_GEMINI_MODEL)
    parser.add_argument("--budget-usd", type=float, default=2.0)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--max-runtime-seconds", type=float, default=1800)
    args = parser.parse_args(argv)
    if not args.allow_cloud:
        parser.error("explicit --allow-cloud is required")
    if not 1 <= args.limit <= 250 or args.offset < 0 or args.max_runtime_seconds <= 0:
        parser.error("limit must be 1..250; offset nonnegative; runtime positive")
    out = args.out.resolve()
    if not out.is_relative_to(DATA_ROOT.resolve()) or out.exists():
        parser.error("output must be a new directory under the data root")
    dataset = load_manifest(args.manifest, split=args.split)
    selection_bytes = None
    if args.selection:
        selection_bytes = args.selection.read_bytes()
        selection = json.loads(selection_bytes)
        if (
            not isinstance(selection, dict)
            or selection.get("dataset") != args.dataset
            or selection.get("manifest_sha256") != dataset.sha256
            or selection.get("split") != args.split
        ):
            parser.error("selection dataset, manifest hash and split must exactly match")
        ids = selection.get("ids")
        if (
            not isinstance(ids, list)
            or not ids
            or len(ids) > args.limit
            or any(not isinstance(uid, str) or not uid for uid in ids)
            or len(set(ids)) != len(ids)
            or args.offset != 0
        ):
            parser.error(
                "selection needs unique IDs within limit and offset=0; never silently truncate"
            )
        indexed = {u.id: u for u in dataset}
        if any(uid not in indexed for uid in ids):
            parser.error("selection contains IDs absent from the requested manifest split")
        selected = [indexed[uid] for uid in ids]
    else:
        selected = dataset.utterances[args.offset : args.offset + args.limit]
    if not selected:
        parser.error("selection is empty")
    inventory = inventory_index(args.fa_inventory)
    # Source policy is a required immutable artifact, recorded before inference.
    assignment_bytes = args.source_assignment.read_bytes()
    if not assignment_bytes.strip():
        parser.error("source assignment is empty")
    cloud = GeminiAudioEngine(
        args.model,
        allow_cloud=True,
        spend_tag=HARD_CLOUD_SPEND_TAG,
        budget_usd=args.budget_usd,
        timeout=args.timeout,
    )
    prepared = []
    for u in selected:
        if u.id not in inventory:
            parser.error("fixed FA inventory does not cover selection")
        ctx = load_context(u.context_path) if u.context_path else ContextBundle()
        start = time.perf_counter()
        audio, rate = sf.read(u.audio_path, dtype="float32")
        audio = as_mono16k(audio, rate)
        if not audio.size or len(audio) > cloud.max_audio_seconds * 16000:
            parser.error("audio must be nonempty and within the cloud duration limit")
        prepared.append(
            (
                u,
                ctx,
                audio,
                (time.perf_counter() - start) * 1000,
                hashlib.sha256(u.audio_path.read_bytes()).hexdigest(),
            )
        )
    out.mkdir(parents=True)
    before = spend_snapshot()
    metadata = {
        "manifest": str(dataset.manifest_path),
        "manifest_sha256": dataset.sha256,
        "dataset": args.dataset,
        "split": args.split,
        "selected": len(selected),
        "ids": [u.id for u in selected],
        "offset": args.offset,
        "selection": str(args.selection) if args.selection else None,
        "selection_sha256": hashlib.sha256(selection_bytes).hexdigest()
        if selection_bytes is not None
        else None,
        "model": args.model,
        "backend": args.model,
        "tag": HARD_CLOUD_SPEND_TAG,
        "budget_usd": args.budget_usd,
        "reasoning": "low",
        "timeout_s": args.timeout,
        "source_assignment": str(args.source_assignment),
        "source_assignment_sha256": hashlib.sha256(assignment_bytes).hexdigest(),
        "fa_inventory": str(args.fa_inventory),
        "fa_inventory_scope": "full fixed inventory",
        "context_policy": "frozen pre-clip source context; bounded summary/keywords only",
        "failure_policy": "zero target hits; empty-output WER; FA unknown; no retries",
        "latency_scope": "client ASR incl WAV encoding, spend-lock wait and network; not E2E",
        "spend_before": before,
        "status": "running",
    }
    write_json(out / "policy.json", metadata)
    records, consecutive, stop_error = [], 0, None
    run_start = time.perf_counter()
    for u, ctx, audio, load_ms, audio_sha in prepared:
        if stop_error is None and time.perf_counter() - run_start >= args.max_runtime_seconds:
            stop_error = {"type": "CloudDeadlineStopped"}
        result, error, elapsed = None, stop_error, None
        engine_called, dispatched = stop_error is None, False
        if engine_called:
            start = time.perf_counter()
            try:
                result = cloud.transcribe(audio, ctx)
                dispatched = True
                consecutive = 0
            except llm.BudgetExceeded:
                error = stop_error = {"type": "BudgetExceeded"}
            except Exception as exc:  # noqa: BLE001 -- retain safe failure types, never provider bodies.
                dispatched = True if isinstance(exc, CloudASRTimeout) else None
                error = {"type": type(exc).__name__}
                consecutive += 1
                if consecutive >= 3:
                    stop_error = {"type": "CloudBatchStopped"}
            elapsed = (time.perf_counter() - start) * 1000
        hypothesis = {
            "schema": "contextvoice.sprint2.hypothesis.v1",
            "dataset": args.dataset,
            "id": u.id,
            "backend": args.model,
            "status": "ok" if result else "error",
            "heard_text": result.text if result else None,
            "transcript": asdict(result) if result else None,
            "reference": u.text,
            "context_id": u.context_id,
            "target_terms": list(u.target_terms),
            "source": u.source,
            "speaker": u.speaker,
            "split": u.split,
            "cohort": "lexical",
            "audio_sha256": audio_sha,
            "audio_duration_s": len(audio) / 16000,
            "timings_ms": {"audio_load": load_ms, "asr": elapsed},
            "latency_scope": metadata["latency_scope"],
            "error": error,
            "engine_called": engine_called,
            "dispatched": dispatched,
        }
        metrics = score_text(
            u.text, result.text if result else "", u.target_terms, inventory[u.id]
        ).to_dict()
        if not result:
            metrics["term_fa"], metrics["false_terms"] = None, None
        scored = {
            **hypothesis,
            "metrics": metrics,
            "cost_usd": cloud.last_cost_usd if result else None,
        }
        records.append(scored)
        for filename, row in (("hypotheses.jsonl", hypothesis), ("scores.jsonl", scored)):
            with (out / filename).open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        metadata["spend_after"] = spend_snapshot()
        metadata["results"] = summarize(records)
        metadata["complete"] = len(records) == len(selected)
        metadata["status"] = "complete" if metadata["complete"] else "running"
        write_json(out / "summary.json", metadata)
        print(
            f"{len(records)}/{len(selected)} {u.id} {hypothesis['status']} {elapsed:.0f}ms"
            if elapsed is not None
            else f"{len(records)}/{len(selected)} {u.id} skipped",
            flush=True,
        )
    write_json(
        out / "READY.json",
        {
            "status": "ready",
            "manifest": str(dataset.manifest_path),
            "dataset": args.dataset,
            "hypotheses": str(out / "hypotheses.jsonl"),
            "summary": str(out / "summary.json"),
            "fa_inventory": str(args.fa_inventory),
            "source_assignment": str(args.source_assignment),
            "results": metadata["results"],
        },
    )
    print(json.dumps(metadata["results"], indent=2), flush=True)
    return int(any(r["status"] != "ok" for r in records))


if __name__ == "__main__":
    raise SystemExit(main())
