"""Paired local ASR/context/decision measurements, or zero-cost saved-text replay."""

from __future__ import annotations

import argparse
import importlib
import json
import os
from dataclasses import asdict
from pathlib import Path

from contextvoice.eval.manifest import load_manifest, strict_json
from contextvoice.eval.sprint2 import (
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


def make_engine(backend, device, lock_timeout):
    """Prepare DLL discovery outside gpu_lock; model allocation stays in session()."""
    from contextvoice.asr import ParakeetEngine, WhisperEngine
    if backend == "whisper":
        return WhisperEngine(device=device, local_files_only=True, lock_timeout=lock_timeout)
    if device == "cpu":
        return ParakeetEngine(device=device, cpu_threads=2, lock_timeout=lock_timeout)
    import onnx_asr
    import onnxruntime as ort
    import torch
    # Default ORT preload scans every Torch wheel file on Windows even when Torch
    # already loaded compatible CUDA DLLs. An explicit lib directory avoids that
    # expensive filesystem discovery while holding the shared GPU lock.
    ort.preload_dlls(directory=str(Path(torch.__file__).resolve().parent / "lib"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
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
    parser.add_argument("--decision-adapter", help="Local callable module:function(rich, ctx)")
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
    args = parser.parse_args(argv)
    if args.hypotheses and args.reuse_hypotheses:
        parser.error("choose replay --hypotheses or fresh --reuse-hypotheses")
    if not args.manifest and not args.ready:
        parser.error("provide --manifest or --ready")
    if args.top_k < 1 or args.batch_size < 1 or not 0 < args.session_seconds <= 300:
        parser.error("top-k/batch-size positive; session-seconds between 0 and 300")
    if args.output.resolve().drive.upper() != "D:":
        parser.error("all run outputs must be on D:")
    if args.output.exists():
        parser.error("output directory already exists; choose a new run name")
    # No network/model download; adapters must obey this worker's zero-call budget.
    os.environ["OPENROUTER_BUDGET_USD"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    manifests = [named_path(value) for value in args.manifest]
    manifests.extend((name, ready_manifest(marker)) for name, marker in
                     map(named_path, args.ready))
    if len({name for name, _ in manifests}) != len(manifests):
        parser.error("dataset names must be unique")
    datasets = {name: load_manifest(path, split=args.split, limit=args.limit)
                for name, path in manifests}
    backends = args.backends.split(",")
    if not all(backends) or len(set(backends)) != len(backends):
        parser.error("backend names must be unique and nonempty")
    if not args.hypotheses and set(backends) - {"whisper", "parakeet"}:
        parser.error("fresh backends are whisper/parakeet; cloud requires --hypotheses")
    directories = {"production": None}
    for name, path in map(named_path, args.context):
        if name in {"raw", "ranked"} and (name == "raw" or args.rank_adapter):
            parser.error("reserved context name")
        directories[name] = path
    decision = adapter(args.decision_adapter) if args.decision_adapter else None
    ranker = adapter(args.rank_adapter) if args.rank_adapter else None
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
    hypotheses = index_hypotheses([row for path in args.hypotheses or args.reuse_hypotheses or []
                                   for row in read_jsonl(path)])
    reused_keys = set(hypotheses)
    args.output.mkdir(parents=True)
    selections = {name: {"manifest": str(dataset.manifest_path),
                         "manifest_sha256": dataset.sha256,
                         "ids": [row.id for row in dataset]}
                  for name, dataset in datasets.items()}
    (args.output / "selection.json").write_text(
        json.dumps(selections, indent=2), encoding="utf-8")
    if not args.hypotheses:
        with (args.output / "hypotheses.jsonl").open("x", encoding="utf-8") as stream:
            def publish_hypothesis(row):
                views, errors = contexts[(row["dataset"], row["id"])]
                row["context"] = asdict(views["production"]) if "production" in views else None
                row["context_error"] = errors.get("production")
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
                    engine = make_engine(backend, args.device, args.lock_timeout)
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
                for backend in backends:
                    for row in evaluate_pair(
                        name, utterance, backend,
                        hypotheses.get((name, utterance.id, backend)), views, errors,
                        decision=decision, replay=(name, utterance.id, backend) in reused_keys):
                        write_jsonl_row(stream, row)
                        results.append(row)
    summary = summarize(results)
    summary["selection"] = selections
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    for group in summary["groups"]:
        metric = group["full_denominator"]
        print(f"{group['dataset']}/{group['backend']}/{group['context']}/{group['decision']}: "
              f"ok={group['successful']}/{group['attempted']} "
              f"TermAcc={metric['target_hits']}/{metric['target_count']} "
              f"WER={metric['word_errors']}/{metric['reference_words']} "
              f"FA={metric['term_fa_total_observed']} "
              f"FA-unknown={metric['term_fa_unknown_rows']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

