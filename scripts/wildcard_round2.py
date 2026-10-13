"""Round 2 validation and DEV-selected speed/stack trials; same frozen full prompt."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from wildcard_s2 import RUN, digest, read, stats, summarize, write

from contextvoice.eval.metrics import score_text
from contextvoice.resolve.generative import GenerativeConfig, GenerativeResolver, build_messages
from contextvoice.types import ContextBundle, Term, Transcript, WordHyp

ROOT = RUN / "round2"
BALANCED = Path("D:/contextvoice-data/datasets/s2-hard-human-balanced-technical-v1")
FRESH = Path("D:/contextvoice-data/datasets/s2-hard-human-fresh-performance-v1")
ACOUSTIC = Path("D:/contextvoice-data/runs/s2-x-acoustic")


def sources(dataset, split):
    root = FRESH if dataset == "fresh" else BALANCED
    raw = {r["id"]: r for r in read(root / "hypotheses.jsonl")}
    technical = {r["id"] for r in read(root / "technical-lexical-manifest.jsonl")}
    inventory = {r["id"]: r["context_terms"] for r in read(root / "fa-inventory.jsonl")}
    selected = [
        (item, raw[item["id"]], inventory[item["id"]])
        for item in read(root / "manifest.jsonl")
        if item["split"] == split
        and (item["id"] in technical or raw[item["id"]]["cohort"] == "negative_control")
    ]
    return root, selected


def objects(raw):
    base = raw.get("transcript") or {"text": raw["heard_text"]}
    transcript = Transcript(base["text"], words=[WordHyp(**w) for w in base.get("words", [])])
    ctx = raw["context"]
    return transcript, ContextBundle(
        terms=[Term(**t) for t in ctx["terms"]],
        summary=ctx.get("summary", ""),
        snippets=ctx.get("snippets", []),
    )


def acoustic_rows(dataset, split):
    path = ACOUSTIC / (
        "fresh-round2-v1/records.jsonl"
        if dataset == "fresh"
        else f"{'dev-final-v1' if split == 'dev' else 'test-v1'}/evidence.jsonl"
    )
    return {r["id"]: r for r in read(path)}, path


def run(args):
    root, selected = sources(args.dataset, args.split)
    if args.limit:
        if args.split != "dev":
            raise ValueError("pilots are DEV only")
        selected = [selected[i] for i in np.linspace(0, len(selected) - 1, args.limit, dtype=int)]
    cfg = GenerativeConfig(model=args.model, mode=args.mode, tag="s2-x-wildcard", budget_usd=3.5)
    output = ROOT / args.name
    output.mkdir(parents=True, exist_ok=True)
    data_path = output / "rows.jsonl"
    done = {r["id"] for r in read(data_path)} if data_path.exists() else set()
    acoustic, acoustic_path = (
        acoustic_rows(args.dataset, args.split) if args.acoustic else ({}, None)
    )
    policy = {
        "config": asdict(cfg),
        "acoustic": args.acoustic,
        "dataset": args.dataset,
        "split": args.split,
        "manifest_sha256": digest(root / "manifest.jsonl"),
        "ids": [i["id"] for i, _, _ in selected],
        "resolver_source_sha256": digest(
            Path(__file__).resolve().parents[1] / "src/contextvoice/resolve/generative.py"
        ),
    }
    if args.freeze:
        frozen = json.loads(args.freeze.read_text())
        if (
            frozen["model"] != args.model
            or frozen["mode"] != args.mode
            or frozen["acoustic"] != args.acoustic
            or frozen["resolver_source_sha256"] != policy["resolver_source_sha256"]
        ):
            raise ValueError("settings differ from freeze")
    if (
        args.split == "test"
        and not (
            args.dataset == "fresh"
            and args.mode == "full"
            and args.model == "openai/gpt-6.1-sol"
            and not args.acoustic
        )
        and not args.freeze
    ):
        raise ValueError("new TEST theory requires DEV freeze")
    if (
        args.dataset == "fresh"
        and not args.acoustic
        and args.mode == "full"
        and args.model == "openai/gpt-6.1-sol"
    ):
        # Exact prompt validation against the immutable round-1 builder for EVERY row.
        from wildcard_s2 import SCHEMA, SYSTEM, messages

        from contextvoice.resolve.generative import SCHEMA as current_schema
        from contextvoice.resolve.generative import SYSTEM as current_system

        if SYSTEM != current_system or SCHEMA != current_schema:
            raise ValueError("round-1 schema/prompt changed")
        for _, raw, _ in selected:
            transcript, ctx = objects(raw)
            if build_messages(transcript, ctx, cfg)[0] != messages(raw):
                raise ValueError("fresh request differs from round-1 builder")
    if (output / "policy.json").exists() and json.loads(
        (output / "policy.json").read_text()
    ) != policy:
        raise ValueError("existing run differs; do not relabel outputs")
    write(output / "policy.json", policy)
    if args.acoustic and set(policy["ids"]) - set(acoustic):
        raise ValueError("acoustic cache incomplete")
    # Validate every request before any future can dispatch a paid call.
    prepared = {}
    for item, raw, _ in selected:
        transcript, ctx = objects(raw)
        proposals = acoustic[item["id"]]["proposals"] if args.acoustic else None
        if args.acoustic:
            cached = acoustic[item["id"]]
            if (
                cached["heard"] != raw["heard_text"]
                or cached["audio_sha256"] != raw["audio_sha256"]
            ):
                raise ValueError("acoustic audio/heard mismatch")
        prepared[item["id"]] = build_messages(transcript, ctx, cfg, proposals=proposals)
    reuse = {r["id"]: r for r in read(args.reuse_identical)} if args.reuse_identical else {}

    def infer(job):
        item, raw, inventory = job
        transcript, ctx = objects(raw)
        proposals = acoustic[item["id"]]["proposals"] if args.acoustic else None
        if args.acoustic:
            cached = acoustic[item["id"]]
            if (
                cached["heard"] != raw["heard_text"]
                or cached["audio_sha256"] != raw["audio_sha256"]
            ):
                raise ValueError("acoustic audio/heard mismatch")
        prompt, _ = prepared[item["id"]]
        if item["id"] in reuse and reuse[item["id"]]["prompt"] == prompt:
            saved = reuse[item["id"]]
            return {
                **saved,
                "imported_identical_prompt": True,
                "resolver_status": saved.get("resolver_status", saved["status"]),
                "request_latency_ms": None,
                "llm_calls": 0,
                "cost_usd": 0,
                "provider": saved.get("provider"),
                "service_tier": saved.get("service_tier"),
                "latency_ms": 0,
            }
        result = GenerativeResolver(allow_cloud=True, config=cfg).resolve(
            transcript, ctx, proposals=proposals
        )
        return {
            "id": item["id"],
            "cohort": raw["cohort"],
            "split": item["split"],
            "status": "ok" if result.status in {"ok", "skipped:no_uncertainty"} else result.status,
            "resolver_status": result.status,
            "text": result.text,
            "metrics": score_text(
                item["text"], result.text, item["target_terms"], inventory
            ).to_dict(),
            "latency_ms": result.latency_ms,
            "request_latency_ms": result.request_latency_ms,
            "cost_usd": result.cost_usd,
            "llm_calls": result.llm_calls,
            "provider": result.provider,
            "service_tier": result.service_tier,
            "output_model": result.model,
            "windows": result.windows,
            "prompt": prompt,
            "audio_sha256": raw["audio_sha256"],
        }

    with (
        ThreadPoolExecutor(max_workers=args.workers) as pool,
        data_path.open("a", encoding="utf-8") as handle,
    ):
        jobs = {
            pool.submit(infer, row): row[0]["id"] for row in selected if row[0]["id"] not in done
        }
        for future in as_completed(jobs):
            row = future.result()
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            print(
                json.dumps(
                    {
                        "id": row["id"],
                        "status": row.get("resolver_status", row["status"]),
                        "hits": row["metrics"]["target_hits"],
                        "fa": row["metrics"]["term_fa"],
                        "client_ms": row["latency_ms"],
                        "request_ms": row["request_latency_ms"],
                    }
                ),
                flush=True,
            )
    rows = read(data_path)
    summary = summarize(rows)
    for cohort, group in summary.items():
        selected_rows = [r for r in rows if cohort == "all" or r["cohort"] == cohort]
        group["request_latency"] = stats(
            [r["request_latency_ms"] for r in selected_rows if r["request_latency_ms"] is not None]
        )
        group["llm_calls"] = sum(r["llm_calls"] for r in selected_rows)
        group["cost_usd"] = sum(r["cost_usd"] for r in selected_rows)
    summary["latency_scope"] = (
        "fresh text client/request incl network, saved ASR/context excluded; four concurrent jobs max"
    )
    summary["policy"] = policy
    if acoustic_path:
        summary["acoustic_cache_sha256"] = digest(acoustic_path)
    write(output / "summary.json", summary)
    print(json.dumps(summary["lexical"]), flush=True)


def freeze(args):
    path = ROOT / args.name / "policy.json"
    policy = json.loads(path.read_text())
    summary = json.loads(path.with_name("summary.json").read_text())
    if policy["split"] != "dev":
        raise ValueError("freeze only from DEV")
    cfg = policy["config"]
    # Adopt final module source only after verifying complete DEV request identity.
    _, source = sources(policy["dataset"], "dev")
    raw_by_id = {item["id"]: raw for item, raw, _ in source}
    acoustic, _ = acoustic_rows(policy["dataset"], "dev") if policy["acoustic"] else ({}, None)
    for row in read(path.with_name("rows.jsonl")):
        transcript, ctx = objects(raw_by_id[row["id"]])
        proposals = acoustic[row["id"]]["proposals"] if policy["acoustic"] else None
        if (
            build_messages(transcript, ctx, GenerativeConfig(**cfg), proposals=proposals)[0]
            != row["prompt"]
        ):
            raise ValueError("DEV request differs from final builder")
    final_sha = digest(
        Path(__file__).resolve().parents[1] / "src/contextvoice/resolve/generative.py"
    )
    dest = ROOT / f"{args.name}-freeze.json"
    if dest.exists():
        raise ValueError("freeze already exists")
    write(
        dest,
        {
            "model": cfg["model"],
            "mode": cfg["mode"],
            "acoustic": policy["acoustic"],
            "resolver_source_sha256": final_sha,
            "dev_producer_source_sha256": policy["resolver_source_sha256"],
            "dev_summary": summary,
            "frozen_at_utc": datetime.now(UTC).isoformat(),
        },
    )
    print(str(dest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "freeze"])
    parser.add_argument("--name", required=True)
    parser.add_argument("--dataset", choices=["balanced", "fresh"], default="balanced")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--model", default="openai/gpt-6.1-sol")
    parser.add_argument("--mode", choices=["full", "spans"], default="full")
    parser.add_argument("--acoustic", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument(
        "--reuse-identical",
        type=Path,
        help="Reuse exactly identical saved prompts, never repeat interrupted calls",
    )
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error("workers must be 1..4")
    ROOT.mkdir(parents=True, exist_ok=True)
    globals()[args.action](args)


if __name__ == "__main__":
    main()
