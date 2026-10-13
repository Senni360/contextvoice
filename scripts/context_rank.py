"""Rank a bundle or compare widened repo ranking with sprint-1 production context.

Selection uses only repos/README or independently supplied prior-query JSON.
Manifest reference/targets are read solely by the coverage scoring pass AFTER
all context selections have been saved. No model downloads or acoustic inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def output_on_d(path: str) -> Path:
    result = Path(path).resolve()
    if result.drive.casefold() != "d:":
        raise ValueError("outputs must be on D:")
    return result


def readme_query(repo: Path) -> str:
    # Fixed policy, no scoring-derived file choice or utterance-specific query.
    for name in ("README.md", "README.rst", "README"):
        path = repo / name
        if path.is_file():
            text = path.read_bytes()[:16000].decode("utf-8", errors="replace")
            return f"Working on the {repo.name} repository.\n" + text[:6000]
    return f"Working on the {repo.name} repository."


def prepare(args, ranker):
    """Freeze selections from context files alone, without opening a manifest."""
    from contextvoice.context import load_context, save_context
    from contextvoice.context.ranking import MODEL_ID, MODEL_REVISION
    from contextvoice.types import ContextBundle

    source = Path(args.contexts).resolve()
    paths = sorted(source.glob("*.json"))
    if not source.is_dir() or not paths:
        raise ValueError("contexts must be a nonempty frozen context directory")
    output = output_on_d(args.output)
    if output.exists():
        raise FileExistsError("choose a fresh preparation output directory")
    output.mkdir(parents=True)
    details = {}
    for path in paths:
        ctx = load_context(path)
        prior = ctx.snippets[-8:]
        ranked = ranker.rank_context(ctx, query=ctx.summary, recent_messages=prior, top_k=64)
        first = asdict(ranker.last_stats)
        ranker.rank_context(ctx, query=ctx.summary, recent_messages=prior, top_k=64)
        for budget in (16, 64):
            selected = ContextBundle(ranked.top_terms(budget), list(ctx.snippets), ctx.summary)
            save_context(selected, output / f"ranked-{budget}" / "contexts" / path.name)
        details[path.stem] = {
            "source_context_sha256": sha(path),
            "query": ctx.summary,
            "prior_message_count": len(prior),
            "prior_sha256": hashlib.sha256(json.dumps(prior).encode()).hexdigest(),
            "candidate_count": len(ctx.terms),
            "first_rank": first,
            "repeat_rank": asdict(ranker.last_stats),
            "top16": [t.text for t in ranked.top_terms(16)],
            "top64": [t.text for t in ranked.top_terms(64)],
        }
        print(
            json.dumps({
                "context": path.stem,
                "backend": first["backend"],
                "fallback_reason": first["fallback_reason"],
                "encoded": first["encoded"],
                "rank_ms": round(first["elapsed_ms"], 1),
            }),
            flush=True,
        )
    evidence = {
        "source": str(source),
        "query_policy": "frozen summary as query; last8 complete prior snippets as recent_messages",
        "ranking_weights": "unchanged ranking-v1; no DEV/TEST tuning",
        "requested_backend": args.backend,
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "device": args.device,
        "cache_only": args.cache_only,
        "actual_backend_counts": dict(Counter(r["first_rank"]["backend"] for r in details.values())),
        "fallback_counts": dict(Counter(
            r["first_rank"]["fallback_reason"] for r in details.values()
            if r["first_rank"]["fallback_reason"]
        )),
        "encoded_vectors": sum(r["first_rank"]["encoded"] for r in details.values()),
        "contexts": details,
    }
    (output / "frozen-selection.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected_contexts": len(details), "output": str(output)}))


def compare(args, ranker):
    from contextvoice.context import CollectOptions, collect, load_context, save_context
    from contextvoice.context.ranking import MODEL_ID, MODEL_REVISION

    source = Path(args.source).resolve()
    output = output_on_d(args.output)
    if output.exists():
        raise FileExistsError("choose a fresh comparison output directory")
    snapshot = json.loads(Path(args.snapshot).read_text())
    manifest_hash = sha(source / "manifest.jsonl")
    if snapshot["source_manifest_sha256"] != manifest_hash:
        raise ValueError("production manifest differs from sprint-1 snapshot")
    queries = json.loads(Path(args.queries).read_text()) if args.queries else {}
    # Deliberately enumerate repo identities from snapshot, not manifest targets.
    selections = {}
    details = []
    output.mkdir(parents=True)
    tokenizer_path = Path(args.tokenizer)
    from tokenizers import Tokenizer

    from contextvoice.asr.whisper import budgeted_context_hints

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    for repo_info in snapshot["repos"]:
        name = repo_info["name"]
        repo = Path(args.repos) / name
        commit = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
        if commit != repo_info["commit"]:
            raise ValueError(f"repo pin mismatch: {name}")
        if subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"]):
            raise ValueError(f"repo is dirty: {name}")
        context_id = "repo-" + name
        baseline = load_context(source / "contexts" / f"{context_id}.json")
        query = queries.get(context_id, readme_query(repo))
        if not isinstance(query, str):
            raise TypeError("query mapping values must be strings")
        started = time.perf_counter()
        pool = (
            Path(args.candidate_pool) / "contexts" / f"{context_id}.json"
            if args.candidate_pool
            else None
        )
        widened = (
            load_context(pool)
            if pool and pool.is_file()
            else collect(repo=repo, options=CollectOptions(max_terms=args.max_candidates))
        )
        collect_ms = (time.perf_counter() - started) * 1000
        save_context(widened, output / "candidate-pool" / "contexts" / f"{context_id}.json")
        ranked = ranker.rank_context(widened, query, top_k=64)
        first_stats = asdict(ranker.last_stats)
        ranker.rank_context(widened, query, top_k=64)
        repeat_stats = asdict(ranker.last_stats)
        variants = {"sprint1_inventory": baseline, "widened_inventory": widened}
        for budget in (16, 64):
            for label, bundle in (("sprint1", baseline), ("ranked", ranked)):
                from contextvoice.types import ContextBundle

                selected = ContextBundle(
                    bundle.top_terms(budget), list(bundle.snippets), bundle.summary
                )
                variants[f"{label}_{budget}"] = selected
                _, _, transport = budgeted_context_hints(selected, budget, tokenizer)
                effective = set(transport["effective_terms"])
                variants[f"{label}_{budget}_transported"] = ContextBundle(
                    [t for t in selected.terms if t.text in effective]
                )
                if label == "ranked":
                    save_context(
                        selected, output / f"ranked-{budget}" / "contexts" / f"{context_id}.json"
                    )
        selections[context_id] = {
            label: {t.text for t in bundle.terms} for label, bundle in variants.items()
        }
        details.append(
            {
                "context_id": context_id,
                "repo_commit": commit,
                "query_sha256": hashlib.sha256(query.encode()).hexdigest(),
                "baseline_context_sha256": sha(source / "contexts" / f"{context_id}.json"),
                "term_counts": {
                    label: len(terms) for label, terms in selections[context_id].items()
                },
                "collect_ms": collect_ms,
                "reused_candidate_pool": bool(pool and pool.is_file()),
                "first_rank": first_stats,
                "repeat_rank": repeat_stats,
            }
        )
        print(
            json.dumps(
                {
                    "repo": name,
                    "pool": len(widened.terms),
                    "backend": first_stats["backend"],
                    "rank_ms": round(first_stats["elapsed_ms"], 1),
                    "warm_ms": round(repeat_stats["elapsed_ms"], 1),
                }
            ),
            flush=True,
        )
    # Selection is complete. Only now read target labels/references for scoring.
    rows = [
        json.loads(line)
        for line in (source / "manifest.jsonl").read_text().splitlines()
        if line.strip()
    ]
    policy = json.loads((source / "experiment-policy.json").read_text())
    eligible = set(policy["holdout_policy"]["selected_ids"])
    cohorts = {
        "all600": rows,
        "dev420": [r for r in rows if r["split"] == "dev"],
        "holdout171": [r for r in rows if r["id"] in eligible],
    }
    coverage = {}
    for cohort, items in cohorts.items():
        total = sum(len(r["target_terms"]) for r in items)
        coverage[cohort] = {"rows": len(items), "target_occurrences": total, "variants": {}}
        for variant in next(iter(selections.values())):
            hits = sum(
                t in selections[r["context_id"]][variant] for r in items for t in r["target_terms"]
            )
            complete = sum(
                all(t in selections[r["context_id"]][variant] for t in r["target_terms"])
                for r in items
            )
            coverage[cohort]["variants"][variant] = {
                "covered": hits,
                "total": total,
                "coverage": hits / total if total else None,
                "complete_rows": complete,
            }
    if sha(source / "manifest.jsonl") != manifest_hash:
        raise ValueError("source manifest changed during comparison")
    # Produce directly usable paired views; same manifest bytes, hardlinked WAVs.
    for budget in (16, 64):
        view = output / f"ranked-{budget}"
        shutil.copyfile(source / "manifest.jsonl", view / "manifest.jsonl")
        shutil.copyfile(source / "experiment-policy.json", view / "experiment-policy.json")
        for row in rows:
            audio = Path(row["audio"])
            if audio.is_absolute() or ".." in audio.parts:
                raise ValueError("unsafe relative audio path in manifest")
            destination = view / audio
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                destination.hardlink_to(source / audio)
    evidence = {
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "requested_backend": args.backend,
        "device": args.device,
        "cache_only": args.cache_only,
        "actual_backend_counts": dict(Counter(r["first_rank"]["backend"] for r in details)),
        "fallback_counts": dict(Counter(
            r["first_rank"]["fallback_reason"] for r in details
            if r["first_rank"]["fallback_reason"]
        )),
        "candidate_limit": args.max_candidates,
        "manifest_sha256": manifest_hash,
        "query_policy": "external prior-query JSON"
        if args.queries
        else "repo README first 6000 chars",
        "selection_policy": "independent widened repo collection; no references/targets read before ranking",
        "tokenizer_sha256": sha(tokenizer_path),
        "coverage": coverage,
        "repos": details,
        "TermAcc": "not measured",
        "TermFA": "not measured",
        "LLM_spend_usd": 0,
    }
    (output / "coverage.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(coverage, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    rank = sub.add_parser("rank")
    rank.add_argument("--context", required=True)
    rank.add_argument("--query", default="")
    rank.add_argument("--messages", help="JSON list of prior message strings")
    rank.add_argument("--files", nargs="*", default=[])
    rank.add_argument("--diff", help="path to a pre-dictation diff text file")
    rank.add_argument("--top-k", type=int, default=64)
    rank.add_argument("--output", required=True)
    comparison = sub.add_parser("compare")
    comparison.add_argument(
        "--source", default="D:/contextvoice-data/datasets/synth-coding-production"
    )
    comparison.add_argument(
        "--snapshot",
        default="D:/contextvoice-data/runs/context-ablation/production-snapshot/snapshot.json",
    )
    comparison.add_argument("--repos", default="D:/contextvoice-data/repos")
    comparison.add_argument(
        "--tokenizer", default="D:/contextvoice-data/models/whisper/large-v3-turbo/tokenizer.json"
    )
    comparison.add_argument("--queries", help="independent context_id -> prior-task query JSON")
    comparison.add_argument("--max-candidates", type=int, default=5000)
    comparison.add_argument(
        "--candidate-pool", help="reuse independently collected contexts; missing repos recollected"
    )
    comparison.add_argument("--output", required=True)
    preparation = sub.add_parser("prepare", help="freeze top16/64 from independent context files")
    preparation.add_argument("--contexts", required=True)
    preparation.add_argument("--output", required=True)
    for command in (rank, comparison, preparation):
        command.add_argument("--backend", choices=["auto", "embedding", "lexical"], default="auto")
        command.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        command.add_argument("--gpu-timeout", type=float, default=0)
        command.add_argument("--cpu-threads", type=int, default=2)
        command.add_argument(
            "--cache-only", action=argparse.BooleanOptionalAction, default=False,
            help="use prepared vectors only; lexical fallback on misses, never load a model",
        )
        command.add_argument("--model-path", default="D:/contextvoice-data/models/embeddinggemma-2")
        command.add_argument(
            "--cache", default="D:/contextvoice-data/runs/s2-ranking/embeddings.sqlite3"
        )
    # Frozen dataset preparation is safe alongside a GPU miner by default.
    preparation.set_defaults(backend="lexical", cache_only=True)
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("cpu-threads must be positive")
    # Set before importing NumPy/Torch so cached cosine scoring is bounded too.
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = str(args.cpu_threads)
    from contextvoice.context import collect, load_context, save_context
    from contextvoice.context.ranking import ContextRanker

    if args.device == "cpu" and args.backend != "lexical" and not args.cache_only:
        import torch

        torch.set_num_threads(args.cpu_threads)
    ranker = ContextRanker(
        backend=args.backend,
        model_path=args.model_path,
        device=args.device,
        gpu_timeout=args.gpu_timeout,
        cache_path=args.cache,
        cache_only=args.cache_only,
    )
    try:
        if args.command == "compare":
            compare(args, ranker)
        elif args.command == "prepare":
            prepare(args, ranker)
        else:
            messages = json.loads(Path(args.messages).read_text()) if args.messages else []
            live = collect(chat=messages) if messages else None
            ranked = ranker.rank_context(
                load_context(args.context),
                args.query,
                args.top_k,
                recent_messages=messages,
                recent_files=args.files,
                diff=Path(args.diff).read_text() if args.diff else "",
                live_context=live,
            )
            save_context(ranked, output_on_d(args.output))
            print(json.dumps(asdict(ranker.last_stats)))
    finally:
        ranker.close()


if __name__ == "__main__":
    main()
