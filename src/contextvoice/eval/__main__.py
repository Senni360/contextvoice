"""Offline-friendly command line: python -m contextvoice.eval --help."""

from __future__ import annotations

import argparse
import importlib
import json
import sys

from .manifest import load_manifest
from .report import aggregate_reports, write_report
from .runner import evaluate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="evaluate a module:callable pipeline")
    run.add_argument("manifest")
    run.add_argument("--pipeline", required=True, help="module:attribute; callable(audio, context)")
    run.add_argument("--name", default="pipeline")
    run.add_argument("--split")
    run.add_argument("--limit", type=int)
    run.add_argument("--input-mode", choices=["audio", "utterance"], default="audio")
    run.add_argument(
        "--context-policy", choices=["ordinary", "strict", "diagnostic"], default="ordinary"
    )
    run.add_argument("--experiment-label")
    run.add_argument(
        "--cache-mode", choices=["unknown", "fresh", "cached", "mixed"], default="unknown"
    )
    run.add_argument("--startup-mode", choices=["unknown", "cold", "warm"], default="unknown")
    run.add_argument(
        "--execution-mode", choices=["unknown", "model", "scripted", "replay"], default="unknown"
    )
    run.add_argument("--pipeline-id")
    run.add_argument(
        "--benchmark-eligibility",
        choices=["unknown", "eligible", "fixture", "ineligible"],
        default="unknown",
    )
    run.add_argument(
        "--gpu-lock", action="store_true", help="hold shared GPU lock during each call"
    )
    run.add_argument("--output-dir")
    run.add_argument(
        "--allow-errors", action="store_true", help="return zero even with failed rows"
    )
    check = commands.add_parser("validate", help="strictly validate manifest metadata and paths")
    check.add_argument("manifest")
    aggregate = commands.add_parser("aggregate", help="pool disjoint evaluation reports by counts")
    aggregate.add_argument("reports", nargs="+")
    aggregate.add_argument("--name", default="aggregate")
    aggregate.add_argument("--output-dir")
    aggregate.add_argument(
        "--pooling-policy", choices=["repeated_runs", "disjoint_shards"], default="repeated_runs"
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            dataset = load_manifest(args.manifest)
            print(json.dumps({"utterances": len(dataset), "manifest_sha256": dataset.sha256}))
            return 0
        if args.command == "run":
            dataset = load_manifest(args.manifest, split=args.split, limit=args.limit)
            module, separator, attribute = args.pipeline.partition(":")
            if not separator or not module or not attribute:
                raise ValueError("--pipeline must be module:attribute")
            pipeline = importlib.import_module(module)
            for part in attribute.split("."):
                pipeline = getattr(pipeline, part)
            report = evaluate(
                dataset,
                pipeline,
                name=args.name,
                input_mode=args.input_mode,
                gpu=args.gpu_lock,
                context_policy=args.context_policy,
                experiment_label=args.experiment_label,
                provenance={
                    "cache_mode": args.cache_mode,
                    "startup_mode": args.startup_mode,
                    "execution_mode": args.execution_mode,
                    "benchmark_eligibility": args.benchmark_eligibility,
                    **({"pipeline_id": args.pipeline_id} if args.pipeline_id else {}),
                },
            )
        else:
            report = aggregate_reports(
                args.reports, name=args.name, pooling_policy=args.pooling_policy
            )
        json_path, md_path = write_report(report, args.output_dir)
        print(
            json.dumps(
                {"json": str(json_path), "markdown": str(md_path), "summary": report["summary"]},
                ensure_ascii=False,
                allow_nan=False,
            )
        )
        return 1 if report["summary"]["failed"] and not getattr(args, "allow_errors", False) else 0
    except (ValueError, OSError, ImportError, AttributeError, TypeError) as exc:
        print(f"eval: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
