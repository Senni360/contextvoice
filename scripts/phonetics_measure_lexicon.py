"""Measure actual bundled Windows G2P and search scaling on repository terms."""

from __future__ import annotations

import argparse
import json
import platform
import random
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from contextvoice.config import DATA_ROOT, RUNS_DIR
from contextvoice.context import CollectOptions, collect
from contextvoice.phonetics import PhoneLexicon, g2p
from contextvoice.types import Term


def summary(values):
    return {
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "max_ms": max(values),
        "total_ms": sum(values),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repos", type=Path, default=DATA_ROOT / "repos")
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 1000, 5000])
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--output", type=Path, default=RUNS_DIR / "phonetics-real")
    args = parser.parse_args()
    if min(args.sizes) < 1 or args.queries < 1:
        parser.error("sizes and queries must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    pool = {}
    for repo in sorted(args.repos.iterdir()):
        if not repo.is_dir():
            continue
        bundle = collect(repo=repo, options=CollectOptions(max_terms=2000, max_files=500))
        for term in bundle.terms:
            pool.setdefault(term.text, term)
    terms = sorted(pool.values(), key=lambda t: t.text)
    random.Random(42).shuffle(terms)
    if len(terms) < max(args.sizes):
        parser.error(f"only {len(terms)} distinct terms; reduce requested maximum size")
    terms = terms[: max(args.sizes)]
    # Preserve the collected pool before measuring; never seed from pilot references.
    (args.output / "lexicon-terms.json").write_text(
        json.dumps([asdict(t) for t in terms], ensure_ascii=False), encoding="utf-8"
    )
    g2p.cache_clear()
    cold, warm = [], []
    pronunciations = []
    for term in terms:
        form = term.spoken_forms[0] if term.spoken_forms else term.text
        begun = time.perf_counter()
        # Bypass the Python cache: distinct written terms can share spoken forms.
        ipa = g2p.__wrapped__(form)
        cold.append((time.perf_counter() - begun) * 1000)
        pronunciations.append(Term(term.text, ipa=ipa, weight=term.weight))
        g2p(form)  # Prefill outside the uncached timing for the cached pass below.
    for term in terms:
        form = term.spoken_forms[0] if term.spoken_forms else term.text
        begun = time.perf_counter()
        g2p(form)
        warm.append((time.perf_counter() - begun) * 1000)
    queries = random.Random(43).choices(pronunciations[: min(args.sizes)], k=args.queries)
    prefix, suffix = g2p("please rename"), g2p("in the provider")
    scaling = []
    for size in args.sizes:
        begun = time.perf_counter()
        lexicon = PhoneLexicon(pronunciations[:size])
        result = {
            "terms": size,
            "pronunciations": lexicon.pronunciation_count,
            "build_ms": (time.perf_counter() - begun) * 1000,
        }
        for substring in (False, True):
            latencies, correct, recalled = [], 0, 0
            for term in queries:
                query = f"{prefix} {term.ipa} {suffix}" if substring else term.ipa
                begun = time.perf_counter()
                hits = lexicon.search(query, substring=substring)
                latencies.append((time.perf_counter() - begun) * 1000)
                correct += bool(hits and hits[0].text == term.text)
                recalled += any(m.text == term.text for m in hits)
            result["substring" if substring else "whole"] = {
                **summary(latencies),
                "top1_correct": correct,
                "top5_recalled": recalled,
                "queries": len(queries),
            }
        scaling.append(result)
        print(json.dumps(result), flush=True)
    result = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": {p: version(p) for p in ("phonemizer", "espeakng-loader", "numpy")},
        "seed": 42,
        "terms": len(terms),
        "g2p_first_ms": cold[0],
        "g2p_uncached": summary(cold[1:]),
        "g2p_cached": summary(warm),
        "g2p_cache_info": g2p.cache_info()._asdict(),
        "scaling": scaling,
        "note": "Real repository G2P; search uses exact G2P queries, not acoustic predictions. "
        "Build uses primary precomputed IPA only. Homophones may tie.",
    }
    output = args.output / "lexicon-measurements.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
