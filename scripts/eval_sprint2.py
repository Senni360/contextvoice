"""Paired local ASR/context/decision measurements, or zero-cost saved-text replay."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

from contextvoice.eval.manifest import load_context, load_manifest, strict_json
from contextvoice.eval.sprint2 import (
    choice_resolver,
    context_views,
    evaluate_pair,
    failure,
    hypothesis_row,
    index_hypotheses,
    infer_hypotheses,
    read_jsonl,
    summarize,
    write_jsonl_row,
)


def adapter(spec):
    module, name = spec.rsplit(":", 1)
    value = getattr(importlib.import_module(module), name)
    if not callable(value):
        raise TypeError("adapter must be callable")
    return value


def named_path(value):
    name, path = value.split("=", 1)
    if not name.strip() or not path.strip():
        raise ValueError("expected NAME=PATH")
    return name, Path(path)


def ready_manifest(marker):
    """Resolve explicit READY pointers without scanning or inventing a cohort."""
    marker = Path(marker).resolve()
    data = strict_json(marker.read_text(encoding="utf-8-sig"))
    if data.get("ready") is False or data.get("status") in {"building", "failed"}:
        raise ValueError(f"not ready: {marker}")
    pointer = data.get("manifest") or data.get("manifest_path")
    if pointer is None and isinstance(data.get("dataset"), dict):
        pointer = data["dataset"].get("manifest")
    if pointer is None:
        directory = data.get("dataset_dir") or data.get("dataset_root")
        pointer = str(Path(directory) / "manifest.jsonl") if directory else "manifest.jsonl"
    path = Path(pointer)
    return path if path.is_absolute() else marker.parent / path


def make_engine(backend, device, lock_timeout, cpu_threads=2):
    """Prepare DLL discovery outside gpu_lock; model allocation stays in session()."""
    from contextvoice.asr import ParakeetEngine, WhisperEngine
    if backend == "whisper":
        return WhisperEngine(device=device, local_files_only=True, lock_timeout=lock_timeout,
                             cpu_threads=cpu_threads)
    if device == "cpu":
        return ParakeetEngine(device=device, cpu_threads=cpu_threads, lock_timeout=lock_timeout)
    import onnx_asr
    import onnxruntime as ort
    import torch
    # Default ORT preload scans every Torch wheel file on Windows even when Torch
    # already loaded compatible CUDA DLLs. An explicit lib directory avoids that
    # expensive filesystem discovery while holding the shared GPU lock.
    ort.preload_dlls(directory=str(Path(torch.__file__).resolve().parent / "lib"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = cpu_threads
    options.inter_op_num_threads = 1

    def factory(model, **kwargs):
        return onnx_asr.load_model(model, sess_options=options, **kwargs)

    return ParakeetEngine(device=device, lock_timeout=lock_timeout, backend_factory=factory)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--ready", action="append", default=[], metavar="NAME=READY.json")
    parser.add_argument("--output", type=Path, required=True, help="New output directory on D:")
    parser.add_argument("--backends", default="whisper,parakeet")
    parser.add_argument("--hypotheses", action="append", type=Path,
                        help="Saved rows: disables fresh inference, supports cloud backend names")
    parser.add_argument("--reuse-hypotheses", action="append", type=Path,
                        help="Reuse saved rows; infer only missing selected keys")
    parser.add_argument("--context", action="append", default=[], metavar="VIEW=DIRECTORY")
    parser.add_argument("--default-context-label", default="production",
                        help="Name for manifest contexts; use scenario for target-selected synth")
    parser.add_argument("--scope", default="caller-supplied manifest and contexts",
                        help="Short cohort/context interpretation saved in selection/summary")
    parser.add_argument("--ids", type=Path,
                        help="Frozen JSON list of eligible IDs (or {selected_ids:[...]})")
    parser.add_argument("--fa-context", type=Path,
                        help="Frozen context directory defining identical FA inventory for every view")
    parser.add_argument("--fa-inventory", type=Path,
                        help="JSONL {id,context_terms} frozen FA inventory, e.g. hard-human publisher")
    parser.add_argument("--decision-adapter", action="append", default=[],
                        help="Local [NAME=]module:function(rich, ctx), repeatable")
    parser.add_argument("--heard-first", action="store_true", help="Decision package heard_first")
    parser.add_argument("--decision-model", action="append", default=[], metavar="NAME=MODEL.json")
    parser.add_argument("--product-source", type=Path,
                        help="Read merged product adapters from another checkout's src directory")
    parser.add_argument("--proposal-adapter", help="Opt-in module:function(Transcript, ContextBundle)")
    parser.add_argument("--proposal-source", type=Path,
                        help="Read a proposal worker's src/contextvoice/fusion without bytecode writes")
    parser.add_argument("--proposal-sha256", help="Required frozen LF-normalized source hash")
    parser.add_argument("--resolver-model", action="append", default=[], metavar="NAME=MODEL",
                        help="Explicit opt-in: shared s2-hard-eval $2 cap; saved ASR only")
    parser.add_argument("--resolver-mode", choices=["fusion", "lexical"], default="fusion")
    parser.add_argument("--resolver-output-tokens", type=int, default=256,
                        help="Explicit resolver output/reasoning bound, 1–2048; cumulative tag cap unchanged")
    parser.add_argument("--resolver-seconds", type=float,
                        help="Soft paid-call admission deadline; one in-flight call may overrun")
    parser.add_argument("--retry-failures", action="store_true",
                        help="With --reuse-hypotheses, rerun error rows; preserve original run")
    parser.add_argument("--rank-adapter", help="Local module:rank_context(ctx, query, top_k=64)")
    parser.add_argument("--queries", type=Path,
                        help="JSONL {dataset,id,query} from previous chat/slides; never reference")
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--split")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--session-seconds", type=float, default=120)
    parser.add_argument("--lock-timeout", type=float, default=30)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=2,
                        help="Bound ASR host threads and local ranking CPU parallelism")
    args = parser.parse_args(argv)
    if args.hypotheses and args.reuse_hypotheses:
        parser.error("choose replay --hypotheses or fresh --reuse-hypotheses")
    if args.retry_failures and not args.reuse_hypotheses:
        parser.error("retry-failures requires reuse-hypotheses")
    if args.fa_context and args.fa_inventory:
        parser.error("choose fa-context directory or fa-inventory JSONL")
    allowed_resolvers = {"openai/gpt-6-luna", "deepseek/deepseek-v4.1-flash"}
    resolver_models = dict(value.split("=", 1) for value in args.resolver_model)
    if len(resolver_models) != len(args.resolver_model) or any(
            model not in allowed_resolvers for model in resolver_models.values()):
        parser.error("unique resolver names; approved models are GPT-6 Luna/DeepSeek v4.1 Flash")
    if resolver_models and (not args.hypotheses or not args.product_source):
        parser.error("paid resolver requires saved hypotheses and merged product-source")
    if not 1 <= args.resolver_output_tokens <= 2048:
        parser.error("resolver-output-tokens must be between 1 and 2048")
    if args.resolver_seconds is not None and not 0 < args.resolver_seconds <= 1800:
        parser.error("resolver-seconds must be between 0 and 1800")
    if resolver_models and args.resolver_mode == "fusion" and not args.proposal_adapter:
        parser.error("fusion resolver requires an explicit heard-first proposal adapter")
    if not args.manifest and not args.ready:
        parser.error("provide --manifest or --ready")
    if (args.top_k < 1 or args.batch_size < 1 or args.cpu_threads < 1
            or not 0 < args.session_seconds <= 300):
        parser.error("top-k/batch-size positive; session-seconds between 0 and 300")
    if args.output.resolve().drive.upper() != "D:":
        parser.error("all run outputs must be on D:")
    if args.output.exists():
        parser.error("output directory already exists; choose a new run name")
    # Offline by default; paid opt-in still uses one cumulative experiment tag cap.
    os.environ["OPENROUTER_BUDGET_USD"] = "20" if resolver_models else "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    manifests = [named_path(value) for value in args.manifest]
    manifests.extend((name, ready_manifest(marker)) for name, marker in
                     map(named_path, args.ready))
    if len({name for name, _ in manifests}) != len(manifests):
        parser.error("dataset names must be unique")
    datasets = {name: load_manifest(path, split=args.split, limit=None if args.ids else args.limit)
                for name, path in manifests}
    if args.ids:
        selected = strict_json(args.ids.read_text(encoding="utf-8-sig"))
        selected = selected.get("selected_ids") if isinstance(selected, dict) else selected
        if (not isinstance(selected, list) or not selected or
                any(not isinstance(value, str) for value in selected) or
                len(set(selected)) != len(selected)):
            parser.error("ids must be a nonempty unique string list")
        for name, dataset in datasets.items():
            if set(selected) - {row.id for row in dataset}:
                parser.error(f"selected IDs missing from {name}")
            filtered = tuple(row for row in dataset if row.id in set(selected))[:args.limit]
            datasets[name] = replace(dataset, utterances=filtered)
    backends = args.backends.split(",")
    if not all(backends) or len(set(backends)) != len(backends):
        parser.error("backend names must be unique and nonempty")
    if not args.hypotheses and set(backends) - {"whisper", "parakeet"}:
        parser.error("fresh backends are whisper/parakeet; cloud requires --hypotheses")
    if not args.default_context_label or args.default_context_label == "raw":
        parser.error("default context label must be nonempty and not raw")
    directories = {args.default_context_label: None}
    for name, path in map(named_path, args.context):
        if name in {"raw", "ranked"} and (name == "raw" or args.rank_adapter):
            parser.error("reserved context name")
        directories[name] = path
    if args.product_source:
        import contextvoice
        import contextvoice.context
        source = args.product_source.resolve() / "contextvoice"
        if not source.is_dir():
            parser.error("product-source must contain contextvoice")
        sys.dont_write_bytecode = True
        contextvoice.__path__.insert(0, str(source))
        contextvoice.context.__path__.insert(0, str(source / "context"))
    if args.proposal_source:
        import contextvoice.fusion
        proposal_source = args.proposal_source.resolve() / "contextvoice" / "fusion"
        if not proposal_source.is_dir():
            parser.error("proposal-source must contain contextvoice/fusion")
        sys.dont_write_bytecode = True
        contextvoice.fusion.__path__.insert(0, str(proposal_source))
    proposal = adapter(args.proposal_adapter) if args.proposal_adapter else None
    proposal_digest = None
    if proposal:
        source_file = Path(sys.modules[proposal.__module__].__file__)
        proposal_digest = hashlib.sha256(source_file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if args.proposal_sha256 and proposal_digest != args.proposal_sha256:
            parser.error("proposal source differs from frozen LF-normalized hash")
    if resolver_models and proposal and not args.proposal_sha256:
        parser.error("paid proposal resolver requires frozen proposal-sha256")
    decision = {}
    for value in args.decision_adapter:
        name, spec = value.split("=", 1) if "=" in value else ("on", value)
        if name in decision or name == "off":
            parser.error("decision variant names must be unique and not off")
        decision[name] = adapter(spec)
    if args.heard_first or args.decision_model:
        from contextvoice.decision import apply_decisions, heard_first, trained
        deciders = {"heard-first": heard_first()} if args.heard_first else {}
        for name, path in map(named_path, args.decision_model):
            if name in deciders or name in decision or name == "off":
                parser.error("decision variant names must be unique and not off")
            deciders[name] = trained(path)
        for name, decider in deciders.items():
            if name in decision:
                parser.error("duplicate decision variant name")
            decision[name] = lambda rich, ctx, decider=decider: apply_decisions(
                rich, ctx, decider=decider)
    tag_spend_before = None
    if resolver_models:
        from contextvoice import llm
        from contextvoice.resolve import Limits, controls
        limits = Limits(tag="s2-hard-eval", budget_usd=2.0,
                        output_tokens=args.resolver_output_tokens, timeout=60)
        with llm._LEDGER_LOCK:
            tag_spend_before = llm._spent_unlocked("s2-hard-eval")
        resolver_deadline = (time.monotonic() + args.resolver_seconds
                             if args.resolver_seconds is not None else None)
        for name, model in resolver_models.items():
            if name in decision or name == "off":
                parser.error("resolver variant names must be unique and not off")
            decision[name] = choice_resolver(model, limits=limits, controls=controls,
                                           mode=args.resolver_mode, deadline=resolver_deadline)
    ranker = adapter(args.rank_adapter) if args.rank_adapter else None
    if ranker:
        import torch
        torch.set_num_threads(args.cpu_threads)
    queries = {}
    if args.queries:
        for row in read_jsonl(args.queries):
            key = (row["dataset"], row["id"])
            if key in queries or not isinstance(row["query"], str) or not row["query"].strip():
                parser.error("queries must be unique nonempty strings")
            queries[key] = row["query"]
        expected = {(name, row.id) for name, dataset in datasets.items() for row in dataset}
        if expected - queries.keys():
            parser.error("explicit queries must cover every selected row")
    contexts = {(name, row.id): context_views(
        row, directories, ranker=ranker, query=queries.get((name, row.id)), top_k=args.top_k)
        for name, dataset in datasets.items() for row in dataset}
    fixed_fa = {}
    if args.fa_inventory:
        fa_records = {}
        for row in read_jsonl(args.fa_inventory):
            if row["id"] in fa_records or not isinstance(row["context_terms"], list):
                parser.error("FA inventory IDs must be unique and context_terms a list")
            fa_records[row["id"]] = row["context_terms"]
        for name, dataset in datasets.items():
            for row in dataset:
                fixed_fa[(name, row.id)] = ((fa_records[row.id], None) if row.id in fa_records
                    else ([], {"type": "MissingFAInventory"}))
    if args.fa_context:
        for name, dataset in datasets.items():
            for row in dataset:
                try:
                    terms = (load_context(args.fa_context / f"{row.context_id}.json").terms
                             if row.context_id is not None else [])
                    fixed_fa[(name, row.id)] = ([term.text for term in terms], None)
                except Exception as error:  # noqa: BLE001 - unknown FA inventory stays explicit
                    fixed_fa[(name, row.id)] = ([], failure(error))
    hypotheses = index_hypotheses([row for path in args.hypotheses or args.reuse_hypotheses or []
                                   for row in read_jsonl(path)])
    if args.retry_failures:
        hypotheses = {key: row for key, row in hypotheses.items() if row["status"] == "ok"}
    reused_keys = set(hypotheses)
    args.output.mkdir(parents=True)
    selections = {name: {"manifest": str(dataset.manifest_path),
                         "manifest_sha256": dataset.sha256,
                         "ids": [row.id for row in dataset], "scope": args.scope}
                  for name, dataset in datasets.items()}
    (args.output / "selection.json").write_text(
        json.dumps(selections, indent=2), encoding="utf-8")
    if not args.hypotheses:
        with (args.output / "hypotheses.jsonl").open("x", encoding="utf-8") as stream:
            def publish_hypothesis(row):
                views, errors = contexts[(row["dataset"], row["id"])]
                label = args.default_context_label
                row["context"] = asdict(views[label]) if label in views else None
                row["context_view"] = label
                row["context_error"] = errors.get(label)
                write_jsonl_row(stream, row)

            for backend in backends:
                missing = {name: [row for row in dataset
                                  if (name, row.id, backend) not in hypotheses]
                           for name, dataset in datasets.items()}
                for name, dataset in datasets.items():
                    for utterance in dataset:
                        key = (name, utterance.id, backend)
                        if key in reused_keys:
                            publish_hypothesis(hypotheses[key])
                if not any(missing.values()):
                    continue
                try:
                    engine = make_engine(backend, args.device, args.lock_timeout, args.cpu_threads)
                except Exception as error:  # noqa: BLE001 - keep initialization failures visible
                    for name, utterances in missing.items():
                        for utterance in utterances:
                            row = hypothesis_row(name, utterance, backend)
                            row["error"] = failure(error)
                            hypotheses[(name, utterance.id, backend)] = row
                            publish_hypothesis(row)
                    continue
                try:
                    for name, dataset in datasets.items():
                        print(f"{name}/{backend}: selected {len(dataset)} clips, "
                              f"{len(missing[name])} new; "
                              "preparing short locked ASR sessions", flush=True)
                        rows = infer_hypotheses(
                            name, missing[name], backend, engine, batch_size=args.batch_size,
                            session_seconds=args.session_seconds,
                            on_row=publish_hypothesis)
                        for row in rows:
                            hypotheses[(name, row["id"], backend)] = row
                            print(f"{name}/{backend}/{row['id']}: {row['status']}", flush=True)
                finally:
                    engine.close()
    results = []
    with (args.output / "paired.jsonl").open("x", encoding="utf-8") as stream:
        for name, dataset in datasets.items():
            for utterance in dataset:
                views, errors = contexts[(name, utterance.id)]
                fa_inventory, fa_error = fixed_fa.get((name, utterance.id), (None, None))
                for backend in backends:
                    for row in evaluate_pair(
                        name, utterance, backend,
                        hypotheses.get((name, utterance.id, backend)), views, errors,
                        decision=decision, replay=(name, utterance.id, backend) in reused_keys,
                        fa_inventory=fa_inventory, fa_inventory_error=fa_error, fusion=proposal):
                        write_jsonl_row(stream, row)
                        results.append(row)
    summary = summarize(results)
    summary["selection"] = selections
    summary["run_configuration"] = {
        "device": args.device if not args.hypotheses else "saved hypotheses",
        "batch_size": args.batch_size, "session_seconds": args.session_seconds,
        "lock_timeout": args.lock_timeout, "reused_hypotheses": len(reused_keys),
        "decision_variants": list(decision), "rank_adapter": args.rank_adapter,
        "product_source": str(args.product_source) if args.product_source else None,
        "cpu_threads": args.cpu_threads,
        "fa_context": str(args.fa_context or args.fa_inventory) if args.fa_context or args.fa_inventory
            else "union of compared views",
        "decision_model_paths": {name: str(path) for name, path in
                                 map(named_path, args.decision_model)},
        "proposal_adapter": args.proposal_adapter, "proposal_source": str(args.proposal_source),
        "resolver_models": resolver_models, "resolver_mode": args.resolver_mode,
        "resolver_output_tokens": args.resolver_output_tokens,
        "resolver_seconds": args.resolver_seconds,
        "proposal_sha256_lf": proposal_digest,
    }
    if resolver_models:
        with llm._LEDGER_LOCK:
            tag_spend_after = llm._spent_unlocked("s2-hard-eval")
        summary["spend_usd"] = tag_spend_after - tag_spend_before
        summary["spend_scope"] = "fixed-tag recorded/reserved increment during this replay"
        summary["resolver_budget"] = {"tag": "s2-hard-eval", "cumulative_cap_usd": 2.0,
                                      "before_usd": tag_spend_before,
                                      "after_usd": tag_spend_after}
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    for group in summary["groups"]:
        metric = group["full_denominator"]
        acoustic = group["successful_only"]
        acoustic_wer = (f"{acoustic['word_errors']}/{acoustic['reference_words']}"
                        if group["successful"] else "unmeasured")
        print(f"{group['dataset']}/{group['backend']}/{group['context']}/{group['decision']}/{group['split']}/{group['cohort']}: "
              f"ok={group['successful']}/{group['attempted']} "
              f"TermAcc={metric['target_hits']}/{metric['target_count']} "
              f"acoustic-WER={acoustic_wer} "
              f"failure-penalized-WER={metric['word_errors']}/{metric['reference_words']} "
              f"FA={metric['term_fa_total_observed']} "
              f"FA-unknown={metric['term_fa_unknown_rows']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

