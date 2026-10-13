"""Fixed-ID public-speech fast-audio experiment; reuse Whisper, never re-run ASR."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from random import Random

import numpy as np
import soundfile as sf

from contextvoice import llm
from contextvoice.asr.fast_audio import MODELS, SPEND_TAG, FastAudioEngine, repair_crop
from contextvoice.config import DATA_ROOT
from contextvoice.eval.manifest import load_context, load_manifest
from contextvoice.eval.metrics import score_text
from contextvoice.types import Transcript, WordHyp, as_mono16k


def rows(path):
    return [
        json.loads(s) for s in Path(path).read_text(encoding="utf-8-sig").splitlines() if s.strip()
    ]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def spend():
    with llm._LEDGER_LOCK:
        records = rows(llm.LEDGER) if llm.LEDGER.exists() else []
    events = defaultdict(list)
    for r in records:
        if r.get("tag") == SPEND_TAG:
            events[r.get("request_id")].append(r)
    total = sum(float(r.get("cost_usd", 0)) for events_ in events.values() for r in events_)
    pending = sum(
        sum(float(r.get("cost_usd", 0)) for r in e)
        for e in events.values()
        if e[-1].get("status") not in {"settled", "rejected"}
    )
    return {
        "tag": SPEND_TAG,
        "recorded_reserved_usd": total,
        "unresolved_reserved_usd": pending,
        "requests": len(events),
    }


def summarize(records):
    ok = [r for r in records if r["status"] == "ok"]
    times = [r["timings_ms"]["asr"] for r in ok if r["timings_ms"].get("asr") is not None]
    calls = [r["timings_ms"]["asr"] for r in records if r.get("engine_called")]
    transport = [
        r["timings_ms"]["request"] for r in ok if r["timings_ms"].get("request") is not None
    ]
    targets = sum(r["metrics"]["target_count"] for r in records)
    hits = sum(r["metrics"]["target_hits"] for r in records)
    errors = sum(r["metrics"]["word_errors"] for r in records)
    words = sum(r["metrics"]["reference_words"] for r in records)
    fa = sum(r["metrics"]["term_fa"] for r in ok)
    return {
        "rows": len(records),
        "ok": len(ok),
        "failures": len(records) - len(ok),
        "target_hits": hits,
        "target_count": targets,
        "term_acc": hits / targets if targets else None,
        "word_errors": errors,
        "reference_words": words,
        "wer": errors / max(1, words),
        "term_fa": fa if len(ok) == len(records) else None,
        "term_fa_successful": fa,
        "term_fa_unknown_rows": len(records) - len(ok),
        "latency_n": len(times),
        "p50_ms": float(np.percentile(times, 50)) if times else None,
        "p95_ms": float(np.percentile(times, 95)) if times else None,
        "called": len(calls),
        "called_p50_ms": float(np.percentile(calls, 50)) if calls else None,
        "called_p95_ms": float(np.percentile(calls, 95)) if calls else None,
        "request_latency_n": len(transport),
        "request_p50_ms": float(np.percentile(transport, 50)) if transport else None,
        "request_p95_ms": float(np.percentile(transport, 95)) if transport else None,
    }


def raw_transcript(row):
    source = row["transcript"]
    return Transcript(
        text=source["text"],
        words=[WordHyp(**w) for w in source.get("words", [])],
        engine=source.get("engine", "whisper"),
        latency_ms=source.get("latency_ms", 0),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ready", type=Path, required=True)
    p.add_argument("--contexts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument(
        "--selection",
        type=Path,
        help="Existing exact IDs, or new deterministic DEV20+controls file",
    )
    p.add_argument(
        "--limit", type=int, default=20, help="Hard clips; controls additional; 0 means all"
    )
    p.add_argument("--controls", type=int, default=10)
    p.add_argument("--variant", choices=["full", "short", "crop"], default="short")
    p.add_argument("--model", choices=MODELS, default=MODELS[0])
    p.add_argument("--max-terms", type=int, choices=[16, 32, 48, 64])
    p.add_argument("--policy", type=Path, help="Frozen chosen DEV policy; mandatory for TEST")
    p.add_argument("--allow-cloud", action="store_true")
    p.add_argument("--timeout", type=float, default=25)
    p.add_argument("--max-runtime", type=float, default=1800)
    p.add_argument("--baseline", type=Path, action="append", default=[])
    args = p.parse_args(argv)
    if not args.allow_cloud:
        p.error("explicit --allow-cloud required")
    ready = json.loads(args.ready.read_text(encoding="utf-8-sig"))
    manifest = Path(ready["manifest"])
    dataset = load_manifest(manifest, split=args.split)
    raw = {r["id"]: r for r in rows(ready["hypotheses"])}
    inventory = {r["id"]: r for r in rows(ready["fa_inventory"])}
    params = {
        "model": args.model,
        "variant": args.variant,
        "max_terms": args.max_terms or (48 if args.variant == "full" else 16),
        "max_tokens": 1024 if args.variant == "full" else 512,
        "timeout": args.timeout,
    }
    source = digest(Path(__file__).resolve().parents[1] / "src/contextvoice/asr/fast_audio.py")
    if args.split == "test":
        frozen = json.loads(args.policy.read_text()) if args.policy else {}
        if (
            not frozen.get("frozen_before_test")
            or frozen.get("params") != params
            or frozen.get("source_sha256") != source
        ):
            p.error("TEST needs matching immutable DEV-frozen policy and implementation")
    if args.selection and args.selection.exists():
        selected = json.loads(args.selection.read_text())
        if selected["manifest_sha256"] != dataset.sha256 or selected["split"] != args.split:
            p.error("selection manifest/split mismatch")
        byid = {u.id: u for u in dataset}
        ids = selected["ids"]
        if len(ids) != len(set(ids)) or any(i not in byid for i in ids):
            p.error("selection needs unique valid IDs")
        utterances = [byid[i] for i in ids]
    else:
        # Balance source groups without looking at reference text/target spellings.
        hard = [u for u in dataset if inventory[u.id]["cohort"] == "lexical"]
        controls = [u for u in dataset if inventory[u.id]["cohort"] == "negative_control"]
        rng = Random(20261013)
        groups = defaultdict(list)
        for u in hard:
            groups[u.source].append(u)
        for group in groups.values():
            rng.shuffle(group)
        ordered = []
        while any(groups.values()):
            for key in sorted(groups):
                if groups[key]:
                    ordered.append(groups[key].pop())
        rng.shuffle(controls)
        utterances = (ordered[: args.limit] if args.limit else ordered) + controls[: args.controls]
        selected = {
            "manifest_sha256": dataset.sha256,
            "split": args.split,
            "ids": [u.id for u in utterances],
            "seed": 20261013,
            "selection": "source-balanced order; controls separate; no CV outcomes",
        }
        if args.selection:
            args.selection.parent.mkdir(parents=True, exist_ok=True)
            write(args.selection, selected)
    if not utterances or any(u.id not in raw or raw[u.id]["status"] != "ok" for u in utterances):
        p.error("selection must have complete saved successful raw hypotheses")
    out = args.out.resolve()
    if not out.is_relative_to(DATA_ROOT.resolve()) or out.exists():
        p.error("output needs a NEW directory on configured D data root")
    out.mkdir(parents=True)
    telemetry = {}

    def observed_chat(*chat_args, **chat_kwargs):
        result = llm.chat(*chat_args, **chat_kwargs)
        telemetry.update(
            request_latency_ms=getattr(result, "request_latency_ms", None),
            provider=getattr(result, "provider", None),
            service_tier=getattr(result, "service_tier", None),
        )
        return result

    engine = FastAudioEngine(
        args.model,
        allow_cloud=True,
        prompt="full" if args.variant == "full" else "short",
        max_context_terms=params["max_terms"],
        max_tokens=params["max_tokens"],
        timeout=args.timeout,
        chat_fn=observed_chat,
    )
    policy = {
        "params": params,
        "source_sha256": source,
        "selection": selected,
        "manifest": str(manifest),
        "guard_source_sha256": digest(llm.__file__),
        "guard_version": (
            "atomic-reservation+transport-4f67aee"
            if "request_latency_ms" in llm.ChatResult.__dataclass_fields__
            else "atomic-reservation-a23e177"
        ),
        "contexts": str(args.contexts),
        "fa_inventory": ready["fa_inventory"],
        "source_assignment": ready["source_assignment"],
        "frozen_policy": str(args.policy) if args.policy else None,
        "dataset": "hard-human",
        "split": args.split,
        "tag": SPEND_TAG,
        "budget_usd": 2,
        "failure_policy": "no retries; empty output WER/zero hits; FA unknown; selected denominator retained",
        "latency_scope": "client including lock wait/encode/request/crop CPU; crop excludes saved raw ASR latency",
        "spend_before": spend(),
    }
    write(out / "policy.json", policy)
    records, deadline, stopped, consecutive = [], time.monotonic() + args.max_runtime, None, 0
    for u in utterances:
        telemetry.clear()
        ctx = load_context(args.contexts / (u.context_id + ".json"))
        original = raw_transcript(raw[u.id])
        started = time.perf_counter()
        transcript, error, called, details = None, stopped, False, {}
        if time.monotonic() > deadline:
            stopped = error = "FastAudioDeadlineStopped"
        if not stopped:
            try:
                samples, rate = sf.read(u.audio_path, dtype="float32")
                samples = as_mono16k(samples, rate)
                called = True
                if args.variant == "crop":
                    transcript, details = repair_crop(engine, samples, original, ctx)
                    called = details["called"]
                else:
                    transcript = engine.transcribe(samples, ctx)
                consecutive = 0
            except llm.BudgetExceeded:
                stopped = error = "BudgetExceeded"
            except Exception as exc:  # noqa: BLE001 -- preserve safe types only; keep selected denominator.
                error = type(exc).__name__
                consecutive += 1
                if consecutive >= 3:
                    stopped = "FastAudioBatchStopped"
        elapsed = (time.perf_counter() - started) * 1000
        metrics = score_text(
            u.text,
            transcript.text if transcript else "",
            u.target_terms,
            inventory[u.id]["context_terms"],
        ).to_dict()
        if transcript is None:
            metrics["term_fa"], metrics["false_terms"] = None, None
        row = {
            "schema": "contextvoice.sprint2.hypothesis.v1",
            "dataset": "hard-human",
            "id": u.id,
            "backend": args.model + "/" + args.variant,
            "status": "ok" if transcript else "error",
            "heard_text": transcript.text if transcript else None,
            "transcript": asdict(transcript) if transcript else None,
            "reference": u.text,
            "target_terms": list(u.target_terms),
            "context_id": u.context_id,
            "source": u.source,
            "speaker": u.speaker,
            "split": u.split,
            "cohort": inventory[u.id]["cohort"],
            "timings_ms": {"asr": elapsed, "request": telemetry.get("request_latency_ms")},
            "raw_latency_ms": original.latency_ms,
            "engine_called": called,
            "crop": details,
            "error": {"type": error} if error else None,
            "metrics": metrics,
            "cost_usd": engine.last_cost_usd if transcript and called else None,
            "provider": telemetry.get("provider"),
            "service_tier": telemetry.get("service_tier"),
            "audio_sha256": raw[u.id]["audio_sha256"],
        }
        records.append(row)
        for name in ["scores.jsonl", "hypotheses.jsonl"]:
            with (out / name).open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary = {
            **policy,
            "complete": len(records) == len(utterances),
            "results": summarize(records),
            "hard": summarize([r for r in records if r["cohort"] == "lexical"]),
            "controls": summarize([r for r in records if r["cohort"] == "negative_control"]),
            "spend_after": spend(),
        }
        write(out / "summary.json", summary)
        print(
            f"{len(records)}/{len(utterances)} {row['status']} {elapsed:.0f}ms {details.get('crop_status', 'full')}",
            flush=True,
        )
    baselines = {"raw": raw}
    for path in args.baseline:
        candidates = rows(path)
        if any(r.get("decision") == "luna" for r in candidates):
            candidates = [
                r
                for r in candidates
                if r.get("decision") == "luna" and r.get("context") == "production"
            ]
        baselines[str(path)] = {r["id"]: r for r in candidates}
    comparison = {}
    for name, baseline in baselines.items():
        matched = []
        for u in utterances:
            r = baseline.get(u.id)
            text = r.get("text", r.get("heard_text")) if r else None
            if r and text is None and isinstance(r.get("transcript"), dict):
                text = r["transcript"].get("text")
            ok = r is not None and r.get("status", "ok") == "ok" and isinstance(text, str)
            m = score_text(
                u.text, text if ok else "", u.target_terms, inventory[u.id]["context_terms"]
            ).to_dict()
            if not ok:
                m["term_fa"] = None
            latency = (r.get("timings_ms") or {}).get("asr") if r else None
            if latency is None and r and isinstance(r.get("transcript"), dict):
                latency = r["transcript"].get("latency_ms")
            matched.append(
                {
                    "status": "ok" if ok else "error",
                    "metrics": m,
                    "engine_called": False,
                    "timings_ms": {"asr": latency},
                    "cohort": inventory[u.id]["cohort"],
                }
            )
        comparison[name] = {
            "all": summarize(matched),
            "hard": summarize([r for r in matched if r["cohort"] == "lexical"]),
            "controls": summarize([r for r in matched if r["cohort"] == "negative_control"]),
        }
    write(out / "matched-baselines.json", comparison)
    write(
        out / "READY.json",
        {
            "status": "ready",
            "hypotheses": str(out / "hypotheses.jsonl"),
            "summary": str(out / "summary.json"),
            "manifest": str(manifest),
            "fa_inventory": ready["fa_inventory"],
            "source_assignment": ready["source_assignment"],
        },
    )
    print(json.dumps(summary["results"]), flush=True)
    return int(any(r["status"] != "ok" for r in records))


if __name__ == "__main__":
    raise SystemExit(main())
