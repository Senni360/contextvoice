"""DEV-frozen hybrid evaluation. Cached old cloud inputs are diagnostic only."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from contextvoice.asr.hybrid import HybridConfig, HybridEngine, merge, route
from contextvoice.eval.manifest import load_context, load_manifest
from contextvoice.eval.metrics import score_text
from contextvoice.types import Transcript, WordHyp
from contextvoice import llm

GUARD_SHA256 = hashlib.sha256(Path(llm.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read_rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8-sig").splitlines() if s.strip()]


def transcript(row):
    value = row["transcript"]
    return Transcript(**{**value, "words": [WordHyp(**w) for w in value.get("words", [])]})


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def summary(rows):
    metrics = [r["metrics"] for r in rows]
    targets = sum(m["target_count"] for m in metrics)
    words = sum(m["reference_words"] for m in metrics)
    times = [r["latency_ms"] for r in rows if r["latency_ms"] is not None]
    routed = [r for r in rows if r["route"]["escalate"]]
    return dict(rows=len(rows), routed=len(routed), routing_rate=len(routed) / max(1, len(rows)),
                cloud_ok=sum(r["cloud_status"] == "ok" for r in routed),
                cloud_missing=sum(r["cloud_status"] == "missing" for r in routed),
                cloud_failed=sum(r["cloud_status"] == "failed" for r in routed),
                changed=sum(r["text"] != r["heard_text"] for r in rows),
                target_hits=sum(m["target_hits"] for m in metrics), target_count=targets,
                term_acc=sum(m["target_hits"] for m in metrics) / targets if targets else None,
                term_fa=sum(m["term_fa"] for m in metrics),
                word_errors=sum(m["word_errors"] for m in metrics), reference_words=words,
                wer=sum(m["word_errors"] for m in metrics) / max(1, words),
                latency_n=len(times), p50_ms=float(np.percentile(times, 50)) if times else None,
                p95_ms=float(np.percentile(times, 95)) if times else None,
                p99_ms=float(np.percentile(times, 99)) if times else None,
                route_p50_ms=float(np.percentile([r["route_ms"] for r in rows], 50)),
                route_p95_ms=float(np.percentile([r["route_ms"] for r in rows], 95)))


def evaluate(prepared, cfg, cached, *, cloud=None, e2e=False, out=None):
    rows = []
    engine = None
    if e2e:
        from contextvoice.asr.whisper import WhisperEngine
        local = WhisperEngine(device="cuda", local_files_only=True, lock_timeout=5, cpu_threads=2)
        engine = HybridEngine(local, cloud, allow_cloud=True, config=cfg)
    for u, saved, ctx, inventory, cohort, context_mode in prepared:
        heard = transcript(saved)
        started = time.perf_counter()
        decision = route(heard, ctx, cfg)
        route_ms = (time.perf_counter() - started) * 1000
        cloud_row = cached.get(u.id)
        status, cloud_transcript, cloud_ms = "not_routed", None, 0.0
        actual_ms = None
        if e2e or (cloud is not None and decision.escalate and cloud_row is None):
            import soundfile as sf
            from contextvoice.types import as_mono16k
            audio_started = time.perf_counter()
            samples, rate = sf.read(u.audio_path, dtype="float32")
            samples = as_mono16k(samples, rate)
            audio_load_ms = (time.perf_counter() - audio_started) * 1000
            started = time.perf_counter()
            if e2e:
                # One short GPU lease per clip. Release model before network call.
                with local.session():
                    fresh = local.transcribe(samples, None)
                class SavedLocal:
                    def transcribe(self, audio, context=None):
                        return fresh
                local_ms = (time.perf_counter() - started) * 1000
                engine.local_engine = SavedLocal()
                output = engine.transcribe(samples, ctx)
                actual_ms = (time.perf_counter() - audio_started) * 1000
                result = engine.last_result
                heard, decision, cloud_transcript = result.heard, result.route, result.cloud
                status, route_ms = result.cloud_status, result.timings_ms["route"]
                cloud_ms = result.timings_ms.get("cloud", 0)
            else:
                try:
                    cloud_transcript = cloud.transcribe(samples, ctx)
                    status = "ok" if cloud_transcript.text.strip() else "empty"
                except Exception:
                    status = "failed"
                cloud_ms = (time.perf_counter() - started) * 1000
                cloud_row = {"id": u.id, "status": status,
                             "transcript": asdict(cloud_transcript) if cloud_transcript else None,
                             "context_sha256": hashlib.sha256(json.dumps(asdict(ctx), sort_keys=True).encode()).hexdigest(),
                             "audio_sha256": hashlib.sha256(u.audio_path.read_bytes()).hexdigest(),
                             "latency_ms": cloud_ms, "input_context": context_mode,
                             "guard_source_sha256": GUARD_SHA256,
                             "cost_usd": cloud.last_cost_usd,
                             "requested_model": getattr(cloud, "model", None),
                             "request_latency_ms": getattr(cloud, "last_request_latency_ms", None) if status == "ok" else None,
                             "provider": getattr(cloud, "last_provider", None) if status == "ok" else None,
                             "service_tier": getattr(cloud, "last_service_tier", None) if status == "ok" else None}
            if e2e and decision.escalate:
                cloud_row = {"id": u.id, "status": status,
                             "transcript": asdict(cloud_transcript) if cloud_transcript else None,
                             "context_sha256": hashlib.sha256(json.dumps(asdict(ctx), sort_keys=True).encode()).hexdigest(),
                             "audio_sha256": hashlib.sha256(u.audio_path.read_bytes()).hexdigest(),
                             "latency_ms": cloud_ms, "input_context": context_mode,
                             "guard_source_sha256": GUARD_SHA256,
                             "cost_usd": cloud.last_cost_usd,
                             "requested_model": getattr(cloud, "model", None),
                             "request_latency_ms": getattr(cloud, "last_request_latency_ms", None) if status == "ok" else None,
                             "provider": getattr(cloud, "last_provider", None) if status == "ok" else None,
                             "service_tier": getattr(cloud, "last_service_tier", None) if status == "ok" else None}
        elif decision.escalate:
            status = "missing" if cloud_row is None else "failed"
            if cloud_row:
                if cloud_row.get("status") == "empty":
                    status = "empty"
                cloud_ms = cloud_row.get("timings_ms", {}).get("asr", cloud_row.get("latency_ms", 0))
                if cloud_row.get("status") == "ok" and cloud_row.get("transcript"):
                    cloud_transcript, status = transcript(cloud_row), "ok"
        started = time.perf_counter()
        output = merge(heard, cloud_transcript, ctx, cfg)
        merge_ms = (time.perf_counter() - started) * 1000
        estimated = heard.latency_ms + route_ms + cloud_ms + merge_ms
        row = dict(id=u.id, cohort=cohort, split=u.split, heard_text=heard.text, text=output.text,
                   guard_source_sha256=GUARD_SHA256,
                   context_mode=context_mode,
                   local_transcript=asdict(heard) if e2e else None,
                   route=asdict(decision), cloud_status=status,
                   metrics=score_text(u.text, output.text, u.target_terms, inventory).to_dict(),
                   raw_metrics=score_text(u.text, heard.text, u.target_terms, inventory).to_dict(),
                   route_ms=route_ms, merge_ms=merge_ms,
                   latency_ms=actual_ms if e2e else (None if status == "missing" else estimated),
                   latency_scope="actual serial audio load + GPU admission/model-load/release + routing/cloud/merge; ranking precomputed; cold per clip" if e2e
                   else "estimated serial replay: saved local ASR + cloud client duration + measured CPU route/merge; excludes ranking/audio load",
                   cloud=cloud_row)
        rows.append(row)
        if out:
            with out.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["tune", "replay", "cloud", "e2e"], required=True)
    p.add_argument("--ready", type=Path, required=True)
    p.add_argument("--contexts", type=Path, required=True)
    p.add_argument("--cached-cloud", type=Path)
    p.add_argument("--policy", type=Path)
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--allow-cloud", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--ids", type=Path, help="Optional explicit public IDs; selection never uses reference in routing")
    p.add_argument("--cohort", choices=["all", "lexical", "negative_control", "formatting"], default="all")
    p.add_argument("--cloud-source", choices=["old_unranked_diagnostic", "actual_ranked"], default="old_unranked_diagnostic")
    p.add_argument("--cloud-module", type=Path, help="Root-owned updated cloud.py before integration")
    p.add_argument("--ranking-label", default="actual-embedding-r3", help="Label the caller-prepared ranking method")
    p.add_argument("--dev-union", action="store_true", help="Collect the DEV-only union of gate variants")
    args = p.parse_args(argv)
    if args.out.resolve().drive.upper() != "D:" or args.out.exists():
        p.error("output must be a new D: directory")
    if args.mode == "tune" and args.split != "dev":
        p.error("tuning is DEV only")
    if args.mode != "tune" and not args.policy:
        p.error("freeze a DEV policy before evaluation")
    if args.mode in {"cloud", "e2e"} and not args.allow_cloud:
        p.error("actual audio transmission requires --allow-cloud")
    if args.dev_union and (args.mode != "cloud" or args.split != "dev"):
        p.error("gate union collection is DEV cloud only")
    ready = json.loads(args.ready.read_text(encoding="utf-8"))
    dataset = load_manifest(ready["manifest"], split=args.split)
    raw = {r["id"]: r for r in read_rows(ready["hypotheses"])}
    inventory = {r["id"]: r for r in read_rows(ready["fa_inventory"])}
    prepared = []
    for u in dataset:
        cohort = inventory[u.id].get("cohort", raw[u.id].get("cohort", "lexical"))
        if args.cohort != "all" and cohort != args.cohort:
            continue
        if raw[u.id]["status"] != "ok":
            p.error("selected local hypothesis failed; preserve denominator explicitly")
        context_path = args.contexts / (u.context_id + ".json")
        ctx = load_context(context_path) if context_path.exists() else load_context(u.context_path)
        if cohort == "lexical" and not context_path.exists():
            p.error("lexical cohort requires actual ranked context for every ID")
        prepared.append((u, raw[u.id], ctx, inventory[u.id]["context_terms"], cohort,
                         "actual_ranked" if context_path.exists() else "original_preclip_control_or_formatting"))
    if args.limit:
        prepared = prepared[:args.limit]
    if args.ids:
        ids = json.loads(args.ids.read_text(encoding="utf-8"))
        indexed = {u.id: item for item in prepared for u in [item[0]]}
        if not isinstance(ids, list) or len(set(ids)) != len(ids) or any(uid not in indexed for uid in ids):
            p.error("IDs must be unique and contained in the selected public manifest split/cohort")
        prepared = [indexed[uid] for uid in ids]
    if not prepared:
        p.error("empty cohort")
    cached = {r["id"]: r for r in read_rows(args.cached_cloud)} if args.cached_cloud else {}
    for u, saved, ctx, *_ in prepared:
        cached_row = cached.get(u.id)
        if cached_row and cached_row.get("audio_sha256") != saved.get("audio_sha256"):
            p.error("cached cloud audio hash does not match saved local input")
        if cached_row and args.cloud_source == "actual_ranked":
            expected = hashlib.sha256(json.dumps(asdict(ctx), sort_keys=True).encode()).hexdigest()
            if cached_row.get("context_sha256") != expected:
                p.error("actual-ranked cache context hash mismatch")
    if args.mode in {"cloud", "e2e"} and cached and args.cloud_source != "actual_ranked":
        p.error("actual runs may reuse only a verified actual-ranked cloud cache")
    args.out.mkdir(parents=True)
    cloud = None
    if args.mode in {"cloud", "e2e"}:
        if args.cloud_module:
            import importlib.util
            spec = importlib.util.spec_from_file_location("contextvoice.asr._hybrid_cloud_runtime", args.cloud_module)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            GeminiAudioEngine = module.GeminiAudioEngine
        else:
            from contextvoice.asr.cloud import GeminiAudioEngine
        cloud = GeminiAudioEngine(allow_cloud=True, spend_tag="s2-hybrid", budget_usd=1.5,
                                  max_context_terms=64, timeout=30, max_tokens=512)
    if args.mode == "tune":
        variants = []
        configs = [HybridConfig(low_word_prob=threshold, candidate_score=score, merge_mode=mode)
                   for mode in ("context", "cloud") for threshold in (0.35, 0.50, 0.65)
                   for score in (0.75, 0.85)]
        configs += [HybridConfig(candidate_score=score, route_uncertain=False, merge_mode=mode)
                    for mode in ("context", "cloud") for score in (0.75, 0.85)]
        configs += [HybridConfig(low_word_prob=threshold, route_candidates=False, merge_mode=mode)
                    for mode in ("context", "cloud") for threshold in (0.35, 0.50, 0.65)]
        for cfg in configs:
            rows = evaluate(prepared, cfg, cached)
            s = summary(rows)
            s.update(config=asdict(cfg),
                     zero_wer_control_changes=sum(r["cohort"] == "negative_control" and
                                                  r["raw_metrics"]["word_errors"] == 0 and
                                                  r["metrics"]["word_errors"] > 0 for r in rows))
            variants.append(s)
            print(json.dumps(s), flush=True)
        # Penalize each false term heavily, prefer fewer cloud requests on ties.
        eligible = [s for s in variants if s["routing_rate"] <= 0.60 and s["zero_wer_control_changes"] == 0]
        best = max(eligible, key=lambda s: (s["target_hits"] - 6*s["term_fa"],
                                            -s["word_errors"], -s["routed"]))
        write_json(args.out / "dev-variants.json", variants)
        policy = dict(config=best["config"], frozen_on_split="dev", frozen_at=time.time(),
                      selection="DEV routing <=60%, zero new word errors on zero-WER controls; maximize target_hits - 6*FA, then minimize word_errors and routed clips",
                      dev_result=best, cloud_inputs=args.cloud_source,
                      candidate_module_sha256=hashlib.sha256(Path(__import__("contextvoice.fusion.code_suggestions", fromlist=["suggest"]).__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                      manifest=ready["manifest"], ids=[u.id for u, *_ in prepared])
        write_json(args.out / "policy.json", policy)
        cfg = HybridConfig(**best["config"])
    else:
        policy = json.loads(args.policy.read_text(encoding="utf-8"))
        if policy.get("frozen_on_split") != "dev":
            p.error("policy must have frozen_on_split=dev")
        cfg = HybridConfig(**policy["config"])
    if args.dev_union:
        cfg = HybridConfig(low_word_prob=0.65, candidate_score=0.75, merge_mode="cloud")
    rows = evaluate(prepared, cfg, cached, cloud=cloud, e2e=args.mode == "e2e", out=args.out / "rows.jsonl")
    results = {cohort: summary([r for r in rows if r["cohort"] == cohort]) for cohort in sorted({r["cohort"] for r in rows})}
    results["all"] = summary(rows)
    results["mode"] = args.mode
    results["guard_source_sha256"] = GUARD_SHA256
    results["cloud_inputs"] = "actual ranked" if cloud else args.cloud_source
    results["policy"] = asdict(cfg)
    results["ranking_label"] = args.ranking_label
    results["context_modes"] = {mode: sum(r["context_mode"] == mode for r in rows)
                                for mode in sorted({r["context_mode"] for r in rows})}
    if cloud:
        with llm._LEDGER_LOCK:
            results["cumulative_tag_spend_usd"] = llm._spent_unlocked("s2-hybrid")
    results["raw"] = {cohort: summary([{**r, "metrics": r["raw_metrics"], "text": r["heard_text"],
                                        "route": {"escalate": False}, "cloud_status": "not_routed",
                                        "latency_ms": None} for r in rows if r["cohort"] == cohort])
                      for cohort in sorted({r["cohort"] for r in rows})}
    write_json(args.out / "summary.json", results)
    if cloud:
        with (args.out / "cloud-hypotheses.jsonl").open("w", encoding="utf-8") as handle:
            for r in rows:
                if r["cloud"]:
                    handle.write(json.dumps(r["cloud"], ensure_ascii=False) + "\n")
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
