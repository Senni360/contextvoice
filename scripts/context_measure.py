"""Offline default collector timing/term retention on the ten local OSS clones."""

import argparse
import importlib
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

TARGETS = {
    "click": ["Command", "Group", "Context", "Option"],
    "express": ["Router", "application", "express"],
    "fastapi": ["FastAPI", "APIRouter", "Depends", "HTTPException"],
    "flask": ["Flask", "Blueprint", "jsonify", "render_template"],
    "pydantic": ["BaseModel", "Field", "ValidationError", "TypeAdapter", "SchemaValidator"],
    "pytest": ["fixture", "PytestPluginManager", "Config", "Mark"],
    "requests": ["Session", "Request", "Response", "HTTPAdapter"],
    "rich": ["Console", "Table", "Text", "Syntax"],
    "vite": ["defineConfig", "createServer", "resolveConfig", "Plugin"],
    "zod": ["ZodString", "ZodObject", "safeParse", "ZodError"],
}


def measured_collect(module, repo):
    original = module._Collector
    instances = []

    class MeasuredCollector(original):
        def __init__(self, options):
            super().__init__(options)
            instances.append(self)

    module._Collector = MeasuredCollector
    try:
        start = time.perf_counter()
        bundle = module.collect(repo=repo)
        milliseconds = (time.perf_counter() - start) * 1000
    finally:
        module._Collector = original
    measured = instances[0]
    return bundle, milliseconds, measured


def describe(bundle, timings, measured, targets):
    ranks = {t.text: i + 1 for i, t in enumerate(bundle.terms)}
    return {
        "median_ms": round(statistics.median(timings), 2),
        "runs_ms": [round(t, 2) for t in timings],
        "documents": measured.document_count,
        "bytes_read": measured.bytes_read,
        "candidates": len(measured.evidence),
        "target_ranks": {t: ranks.get(t) for t in targets},
        "retained_targets": sum(t in ranks for t in targets),
        "hint_targets": sum(ranks.get(t, 501) <= 64 for t in targets),
        "top64": [t.text for t in bundle.terms[:64]],
        "top64_kinds": {
            k: sum(t.kind == k for t in bundle.terms[:64])
            for k in ("identifier", "file", "proper_noun", "jargon")
        },
        "terms": [{"text": t.text, "kind": t.kind, "source": t.source} for t in bundle.terms],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repos", type=Path, default=Path("D:/contextvoice-data/repos"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument(
        "--baseline",
        type=Path,
        help="Original collector.py saved on D:; alternate baseline/current runs.",
    )
    args = parser.parse_args()
    modules = {"after": importlib.import_module("contextvoice.context.collector")}
    if args.baseline:
        spec = importlib.util.spec_from_file_location("context_measure_baseline", args.baseline)
        baseline = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = baseline
        spec.loader.exec_module(baseline)
        modules = {"before": baseline, **modules}
    rows = []
    for name, targets in TARGETS.items():
        timings = {label: [] for label in modules}
        latest = {}
        for iteration in range(args.warmup + args.runs):
            order = list(modules)
            if iteration % 2:
                order.reverse()
            for label in order:
                bundle, elapsed, measured = measured_collect(modules[label], args.repos / name)
                if iteration >= args.warmup:
                    timings[label].append(elapsed)
                latest[label] = (bundle, measured)
        row = {"repo": name}
        for label, (bundle, measured) in latest.items():
            row[label] = describe(bundle, timings[label], measured, targets)
        rows.append(row)
        print(
            json.dumps(
                {
                    "repo": name,
                    **{
                        label: {k: v for k, v in row[label].items() if k not in {"terms", "top64"}}
                        for label in modules
                    },
                }
            ),
            flush=True,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
