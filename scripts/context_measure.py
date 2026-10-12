"""Offline default collector timing/term retention on the ten local OSS clones."""

import argparse
import json
import statistics
import time
from pathlib import Path

from contextvoice.context import collect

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repos", type=Path, default=Path("D:/contextvoice-data/repos"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    rows = []
    for name, targets in TARGETS.items():
        timings = []
        for _ in range(args.runs):
            start = time.perf_counter()
            bundle = collect(repo=args.repos / name)
            timings.append((time.perf_counter() - start) * 1000)
        ranks = {t.text: i + 1 for i, t in enumerate(bundle.terms)}
        row = {
            "repo": name,
            "median_ms": round(statistics.median(timings), 2),
            "runs_ms": [round(t, 2) for t in timings],
            "target_ranks": {t: ranks.get(t) for t in targets},
            "retained_targets": sum(t in ranks for t in targets),
            "hint_targets": sum(ranks.get(t, 501) <= 64 for t in targets),
            "top64": [t.text for t in bundle.terms[:64]],
            "terms": [{"text": t.text, "kind": t.kind, "source": t.source} for t in bundle.terms],
        }
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k not in {"terms", "top64"}}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
