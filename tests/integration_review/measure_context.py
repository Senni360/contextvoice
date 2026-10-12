"""Bounded, offline ten-clone timings and ranking diagnostics (outputs on D:)."""

import importlib
import json
import re
import statistics
import time
import tracemalloc
from pathlib import Path

from contextvoice.asr.whisper import context_hints
from contextvoice.context import collect


def main():
    module = importlib.import_module("contextvoice.context.collector")
    base = module._Collector
    instances = []

    class MeasuredCollector(base):
        def __init__(self, options):
            super().__init__(options)
            instances.append(self)

    module._Collector = MeasuredCollector
    rows = []
    for repo in sorted(Path(r"D:\contextvoice-data\repos").iterdir()):
        if not repo.is_dir():
            continue
        timings = []
        for _ in range(3):
            start = time.perf_counter()
            bundle = collect(repo=repo)
            timings.append((time.perf_counter() - start) * 1000)
            measured = instances.pop()
        tracemalloc.start()
        collect(repo=repo)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        instances.pop()
        _, hints = context_hints(bundle)
        rows.append(
            {
                "repo": repo.name,
                "first_ms": round(timings[0], 2),
                "median_ms": round(statistics.median(timings), 2),
                "peak_python_mib": round(peak / 2**20, 2),
                "documents": measured.document_count,
                "bytes_read": measured.bytes_read,
                "unique_terms_before_cap": len(measured.evidence),
                "terms_retained": len(bundle.terms),
                "identifier_shaped_top64": sum(
                    bool(re.search(r"[a-z][A-Z]|_|[A-Z]{2}", t.text)) for t in bundle.top_terms(64)
                ),
                "hotword_characters": len(hints or ""),
                "top10": [
                    {"text": t.text, "weight": t.weight, "kind": t.kind}
                    for t in bundle.top_terms(10)
                ],
            }
        )
        print(json.dumps(rows[-1]))
    output = Path(r"D:\contextvoice-data\runs\review-asr-phones2\clone-measurements.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
