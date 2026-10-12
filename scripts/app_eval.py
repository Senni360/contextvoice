"""App/eval integration harness. Default CPU; schedule real model/GPU runs with the lead."""

from __future__ import annotations

import argparse
from dataclasses import asdict

from contextvoice.cli import _engines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--split")
    parser.add_argument("--run-name", default="app")
    parser.add_argument("--output-dir")
    _engines(parser)
    parser.set_defaults(device="cpu")
    args = parser.parse_args(argv)

    from contextvoice.app import PipelineOptions, create_pipeline
    from contextvoice.config import RUNS_DIR
    from contextvoice.eval import evaluate, load_manifest, write_report

    options = PipelineOptions(
        **{name: getattr(args, name) for name in PipelineOptions.__dataclass_fields__}
    )
    dataset = load_manifest(args.manifest, limit=args.limit, split=args.split)
    pipeline = create_pipeline(options)
    try:
        # Pipeline itself owns GPU locking; avoid an outer eval lock on a different thread.
        report = evaluate(dataset, pipeline.as_evaluator(), name=args.run_name, gpu=False)
        report["app_options"] = asdict(options)
        paths = write_report(report, args.output_dir or RUNS_DIR / "app" / args.run_name)
        for path in paths:
            print(path)
        return 0 if all(row["status"] == "ok" for row in report["utterances"]) else 1
    finally:
        pipeline.close()


if __name__ == "__main__":
    raise SystemExit(main())
