"""DEV -> freeze -> held-out posthoc resolver experiment on saved ASR outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from contextvoice.data.controls import atomic_text, write_json
from contextvoice.eval.manifest import load_context, load_manifest
from contextvoice.eval.metrics import contains_term, score_text
from contextvoice.resolve.controls import CHOICE_NOTE, LexicalConfig, choice_messages, lexical_rich, resolve_choices
from contextvoice.resolve.resolver import Limits

REPO = Path(__file__).resolve().parents[1]
METHODS = ("base_unhinted", "biased_asr", "context_rich_resolver", "biased_rich_resolver")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes(root, predictions):
    files = [root / "manifest.jsonl", root / "metadata.jsonl", root / "contexts/project.json",
             root / "contexts/unrelated.json", root / "provenance.json", predictions,
             predictions.parent / "paired-report.json", REPO / "scripts/resolve_controls.py",
             *sorted((REPO / "src/contextvoice/resolve").glob("*.py")),
             REPO / "src/contextvoice/llm.py", REPO / "src/contextvoice/eval/metrics.py"]
    return {str(p): digest(p) for p in files}


def settings(config):
    return LexicalConfig(**config["lexical"]), Limits(**config["limits"])


def summary(rows):
    entries = {}
    for method in METHODS:
        group = [r for r in rows if r["method"] == method]
        negatives = [r for r in group if r["metrics"]["target_count"] == 0]
        metrics = [r["metrics"] for r in group]
        latency = [r["latency_ms"] for r in group if r.get("latency_ms") is not None]
        entries[method] = {
            "clips": len(group), "negative_clips": len(negatives),
            "negative_insertion_clips": sum(r["metrics"]["term_fa"] > 0 for r in negatives),
            "negative_insertion_rate": sum(r["metrics"]["term_fa"] > 0 for r in negatives) / len(negatives),
            "positive_hit_clips": sum(r["metrics"]["target_count"] > 0 and r["metrics"]["target_hits"] == r["metrics"]["target_count"] for r in group),
            "target_hits": sum(m["target_hits"] for m in metrics),
            "target_count": sum(m["target_count"] for m in metrics),
            "term_acc": sum(m["target_hits"] for m in metrics) / max(1, sum(m["target_count"] for m in metrics)),
            "term_fa_total": sum(m["term_fa"] for m in metrics),
            "term_fa_per_clip": sum(m["term_fa"] for m in metrics) / len(group),
            "wer": sum(m["word_errors"] for m in metrics) / max(1, sum(m["reference_words"] for m in metrics)),
            "false_terms": dict(Counter(t for m in metrics for t in m["false_terms"])),
            "returned_unexpected_terms": dict(Counter(t for r in group for t in r.get("unexpected_terms", []))),
            "statuses": dict(Counter(r.get("status", "saved_asr") for r in group)),
            "guarded_choices": sum(r.get("guarded_choices", 0) for r in group),
            "vetoed_terms": dict(Counter(t for r in group for t in r.get("vetoed_terms", []))),
            "paid_calls": len(latency), "cost_usd": sum(r.get("cost_usd", 0) for r in group),
            "recorded_original_client_latency_median_ms": statistics.median(latency) if latency else None,
            "recorded_original_client_latency_range_ms": [min(latency), max(latency)] if latency else None,
            "latency_scope": "fresh original resolver client calls, including ledger waits/HTTP; saved ASR decode timings excluded; NOT fresh end-to-end",
        }
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["dev", "freeze", "test"])
    parser.add_argument("--root", type=Path, default=Path("D:/contextvoice-data/datasets/coding-controls"))
    parser.add_argument("--predictions", type=Path, default=Path("D:/contextvoice-data/runs/data-controls/whisper-tiny-cpu/predictions.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("D:/contextvoice-data/runs/resolver-controls"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / "config.json"
    if not config_path.exists():
        write_json(config_path, {"model": "openai/gpt-4.1-mini", "lexical": asdict(LexicalConfig()),
                               "limits": asdict(Limits(tag="resolver-controls", budget_usd=2, output_tokens=256, timeout=60))})
    config = json.loads(config_path.read_text(encoding="utf-8"))
    lexical, limits = settings(config)
    if limits.tag != "resolver-controls" or limits.budget_usd != 2 or config["model"].startswith("ollama/"):
        raise ValueError("experiment requires shared resolver-controls $2 cloud cap")
    hashes = source_hashes(args.root, args.predictions)
    hashes[str(config_path)] = digest(config_path)
    freeze_path = args.output / "freeze.json"
    metadata = {r["id"]: r for r in map(json.loads, (args.root / "metadata.jsonl").read_text(encoding="utf-8").splitlines())}
    if args.stage == "freeze":
        if freeze_path.exists():
            raise ValueError("configuration is already frozen")
        dev_path = args.output / "dev-report.json"
        dev = json.loads(dev_path.read_text(encoding="utf-8"))
        if dev["source_hashes"] != hashes:
            raise ValueError("DEV report does not match current code/config")
        heldout = [u.id for u in load_manifest(args.root / "manifest.jsonl", split="test") if metadata[u.id]["condition"] == "clean"]
        write_json(freeze_path, {"frozen_at": datetime.now(timezone.utc).isoformat(), "config": config,
                               "source_hashes": hashes, "dev_report_sha256": digest(dev_path), "heldout_ids": heldout,
                               "system_prompt_sha256": hashlib.sha256(CHOICE_NOTE.encode()).hexdigest()})
        print("Frozen configuration and exact held-out IDs; no held-out hypotheses inspected.", flush=True)
        return
    if args.stage == "dev" and freeze_path.exists():
        raise ValueError("DEV tuning is forbidden after freeze")
    if args.stage == "test":
        frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
        if frozen["source_hashes"] != hashes or frozen["config"] != config:
            raise ValueError("code, config, or source data changed after freeze")
    split = args.stage
    dataset = load_manifest(args.root / "manifest.jsonl", split=split)
    selected = [u for u in dataset if metadata[u.id]["condition"] == "clean"]
    expected = (56, 46, 10) if split == "dev" else (69, 54, 15)
    if (len(selected), sum(not u.target_terms for u in selected), sum(bool(u.target_terms) for u in selected)) != expected:
        raise ValueError("unexpected controls selection")
    if split == "test" and [u.id for u in selected] != frozen["heldout_ids"]:
        raise ValueError("held-out IDs changed")
    predictions = {}
    for row in map(json.loads, args.predictions.read_text(encoding="utf-8").splitlines()):
        key = (row["id"], row["ablation"])
        if key in predictions:
            raise ValueError("duplicate source prediction")
        predictions[key] = row["hypothesis"]
    ctx = load_context(args.root / "contexts/project.json")
    unrelated = load_context(args.root / "contexts/unrelated.json")
    inventory = list(dict.fromkeys(t.text for t in [*ctx.terms, *unrelated.terms]))
    rows_path = args.output / f"{split}-rows.jsonl"
    existing = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()] if rows_path.exists() else []
    by_key = {(r["id"], r["method"]): r for r in existing}
    if len(by_key) != len(existing):
        raise ValueError("duplicate experiment row")
    rows = []
    started = perf_counter()
    for utterance in selected:
        base, biased = predictions[utterance.id, "none"], predictions[utterance.id, "project"]
        for method in METHODS:
            row = {"id": utterance.id, "method": method, "group_id": metadata[utterance.id]["group_id"],
                   "family": metadata[utterance.id]["family"], "split": split,
                   "audio_sha256": metadata[utterance.id]["sha256"] if "sha256" in metadata[utterance.id] else metadata[utterance.id].get("audio_sha256"),
                   "base": base, "biased": biased}
            if method in METHODS[:2]:
                output = base if method == "base_unhinted" else biased
            else:
                evidence = lexical_rich(base, ctx, biased=biased if method == "biased_rich_resolver" else None, config=lexical)
                messages = choice_messages(evidence, ctx, limits)
                request_hash = hashlib.sha256(json.dumps({"messages": messages, "config": config}, sort_keys=True).encode()).hexdigest()
                row.update(request_sha256=request_hash, prompt_data=json.loads(messages[1]["content"]))
                prior = by_key.get((utterance.id, method))
                if prior:
                    if prior["request_sha256"] != request_hash:
                        raise ValueError("resume request changed; use new output directory for DEV revision")
                    row.update({k: prior[k] for k in ("text", "status", "choices", "raw", "cost_usd", "latency_ms", "usage", "unexpected_terms", "readings", "guarded_choices", "vetoed_terms", "returned_model")})
                    row["reused_saved_call"] = True
                else:
                    result = resolve_choices(evidence, ctx, config["model"], limits=limits)
                    row.update(asdict(result), reused_saved_call=False)
                    offered = {c.text for s in evidence.rich.spans for c in s.candidates}
                    row["unexpected_terms"] = [t for t in inventory if contains_term(result.text, t)
                                               and not contains_term(base, t) and t not in offered]
                output = row["text"]
            row["hypothesis"] = output
            # References and labels enter scoring ONLY, after the candidate-only call.
            row["metrics"] = score_text(utterance.text, output, utterance.target_terms, inventory).to_dict()
            rows.append(row)
            atomic_text(rows_path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        atomic_text(args.output / "progress.md", f"# Resolver controls progress\n\nStage: {split}; completed {len(rows)}/{len(selected)*4} method outputs.\nElapsed current invocation: {perf_counter()-started:.1f}s.\nRecorded call cost this split: ${sum(r.get('cost_usd',0) for r in rows):.8f}.\nEvidence: saved real ASR on synthetic clean audio; lexical candidates only, no recognized phones/G2P/GPU.\nDEV-only tuning; heldout requires frozen hashes. References only in scoring.\n")
        if len(rows) % 20 == 0:
            print(f"{split}: {len(rows)}/{len(selected)*4}; ${sum(r.get('cost_usd',0) for r in rows):.6f}", flush=True)
    baseline = json.loads((args.predictions.parent / "paired-report.json").read_text(encoding="utf-8"))["baseline"]
    report = {"kind": "posthoc-real-asr-synthetic-audio-lexical-resolver", "split": split,
              "created_at": datetime.now(timezone.utc).isoformat(), "config": config, "source_hashes": hashes,
              "selected_ids": [u.id for u in selected], "term_inventory": inventory,
              "system_prompt_sha256": hashlib.sha256(CHOICE_NOTE.encode()).hexdigest(),
              "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
              "asr_model_sha256": baseline["model_sha256"], "summary": summary(rows),
              "current_invocation_wall_s": perf_counter()-started, "rows_sha256": digest(rows_path),
              "measurement": "Original fresh resolver calls only; saved ASR hypotheses, not fresh end-to-end; no audio phone recognizer and no G2P",
              "rows_path": str(rows_path), "freeze_sha256": digest(freeze_path) if freeze_path.exists() else None}
    write_json(args.output / f"{split}-report.json", report)
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
