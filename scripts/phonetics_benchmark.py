"""Offline ranking/latency benchmark; all output goes to DATA_ROOT/runs/phonetics."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time

from contextvoice.config import RUNS_DIR
from contextvoice.phonetics import PhoneLexicon
from contextvoice.types import Term


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terms", type=int, default=1000)
    parser.add_argument("--queries", type=int, default=30)
    args = parser.parse_args()
    if args.terms < 1 or args.queries < 1:
        parser.error("terms and queries must be positive")
    rng = random.Random(42)
    alphabet = ["p", "b", "t", "d", "k", "ɡ", "s", "z", "m", "n", "ɑ", "i", "ɪ", "æ"]
    terms = [
        Term(f"term-{i:04}", ipa=" ".join(rng.choices(alphabet, k=10))) for i in range(args.terms)
    ]
    begun = time.perf_counter()
    lexicon = PhoneLexicon(terms)
    build_ms = (time.perf_counter() - begun) * 1000
    latencies = []
    correct = 0
    for term in rng.choices(terms, k=args.queries):
        query = term.ipa.split()
        # One voicing substitution in a ten-phone term.
        index = next((i for i, p in enumerate(query) if p in {"p", "b", "t", "d", "s", "z"}), None)
        if index is not None:
            query[index] = {"p": "b", "b": "p", "t": "d", "d": "t", "s": "z", "z": "s"}[
                query[index]
            ]
        begun = time.perf_counter()
        hits = lexicon.search(query)
        latencies.append((time.perf_counter() - begun) * 1000)
        correct += bool(hits and hits[0].text == term.text)
    result = {
        "terms": args.terms,
        "queries": args.queries,
        "top1_correct": correct,
        "top1_accuracy": correct / args.queries,
        "build_ms": build_ms,
        "median_search_ms": statistics.median(latencies),
        "max_search_ms": max(latencies),
        "seed": 42,
        "note": "Synthetic phone ranking; not measured acoustic recognition accuracy.",
    }
    destination = RUNS_DIR / "phonetics" / "benchmark.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
