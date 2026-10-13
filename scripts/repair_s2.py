"""CPU replay of portable ASR hypotheses; no audio, models, downloads or calls.

References are used ONLY after suggest() to measure candidate coverage/risk.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import numpy as np

import contextvoice.fusion.suggestions as suggestion_module
from contextvoice.eval.metrics import contains_term, score_text
from contextvoice.fusion.suggestions import SuggestionConfig, suggest
from contextvoice.types import ContextBundle, Term, Transcript, WordHyp


def read_rows(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--hypotheses", type=Path, required=True)
    parser.add_argument("--fa-inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--freeze-config", type=Path, help="Write frozen defaults before replay; DEV only"
    )
    args = parser.parse_args()
    if args.freeze_config and args.split != "dev":
        parser.error("freeze on DEV before any TEST replay")
    config_record = (
        json.loads(args.config.read_text(encoding="utf-8-sig"))
        if args.config
        else {"config": asdict(SuggestionConfig())}
    )
    if args.split == "test" and not config_record.get("frozen_before_test"):
        parser.error("TEST requires --config with frozen_before_test=true")
    cfg = SuggestionConfig(**config_record["config"])
    # Git may convert LF/CRLF when this worker's commit is cherry-picked.
    generator_hash = hashlib.sha256(
        Path(suggestion_module.__file__).read_text(encoding="utf-8").encode("utf-8")
    ).hexdigest()
    if args.split == "test" and config_record.get("generator_sha256") != generator_hash:
        parser.error("generator changed since DEV freeze; do not reuse frozen TEST config")
    if args.freeze_config:
        config_record = {
            "config": asdict(cfg),
            "frozen_before_test": True,
            "frozen_at_utc": datetime.now(UTC).isoformat(),
            "scope": "Experimental candidate-only defaults; no calibrated decider",
            "generator_sha256": generator_hash,
        }
        write_json(args.freeze_config, config_record)
    manifest = {r["id"]: r for r in read_rows(args.manifest)}
    inventory = {r["id"]: r["context_terms"] for r in read_rows(args.fa_inventory)}
    hypotheses = read_rows(args.hypotheses)
    groups = defaultdict(Counter)
    latencies, warm_latencies, rows, seen = [], [], [], set()
    for saved in hypotheses:
        item = manifest.get(saved["id"])
        if item is None or item.get("split") != args.split:
            continue
        if item["id"] in seen:
            raise ValueError(f"duplicate hypothesis: {item['id']}")
        seen.add(item["id"])
        if saved.get("status", "ok") != "ok":
            groups["all"]["asr_failures"] += 1
            continue
        context = saved.get("context")
        if context is None:
            context = json.loads(
                (args.manifest.parent / "contexts" / f"{item['context_id']}.json").read_text(
                    encoding="utf-8-sig"
                )
            )
        ctx = ContextBundle(
            terms=[Term(**t) for t in context["terms"]],
            summary=context.get("summary", ""),
            snippets=context.get("snippets", []),
        )
        fixed_inventory = inventory[item["id"]]
        if set(fixed_inventory) != {t.text for t in ctx.terms}:
            raise ValueError("context differs from ALL fixed FA inventory")
        base = saved.get("transcript") or saved.get("base_transcript")
        transcript = (
            Transcript(
                base["text"],
                [WordHyp(**w) for w in base.get("words", [])],
                engine=base.get("engine", "saved"),
            )
            if base
            else Transcript(saved["heard_text"], engine="saved")
        )
        start = perf_counter()
        rich = suggest(transcript, ctx, config=cfg)
        latency = (perf_counter() - start) * 1000
        latencies.append(latency)
        start = perf_counter()
        repeated = suggest(transcript, ctx, config=cfg)
        warm_latencies.append((perf_counter() - start) * 1000)
        if repeated != rich:
            raise AssertionError("nondeterministic suggestion output")
        lossless = rich.plain() == transcript.text == "".join(s.heard for s in rich.spans)
        if not lossless or rich.phones is not None:
            raise AssertionError("lossless/no-acoustic contract failed")
        # All reference/target use begins AFTER generator execution.
        metrics = score_text(
            item["text"], rich.plain(), item.get("target_terms", []), fixed_inventory
        )
        candidates, offset = [], 0
        for span in rich.spans:
            for candidate in span.candidates[1:]:
                if candidate.term not in ctx.terms or candidate.text != candidate.term.text:
                    raise AssertionError("candidate not an exact supplied context term")
                counterfactual = (
                    transcript.text[:offset]
                    + candidate.text
                    + transcript.text[offset + len(span.heard) :]
                )
                after = score_text(
                    item["text"], counterfactual, item.get("target_terms", []), fixed_inventory
                )
                decoy = not contains_term(item["text"], candidate.text)
                safe_metric = (
                    not decoy
                    and after.word_errors <= metrics.word_errors
                    and after.target_hits >= metrics.target_hits
                    and not (set(after.false_terms) - set(metrics.false_terms))
                )
                candidates.append(
                    {
                        "offset": offset,
                        "heard": span.heard,
                        "candidate": candidate.text,
                        "heuristic_score": candidate.score,
                        "absent_from_reference": decoy,
                        "safe_by_existing_metrics_only": safe_metric,
                        "counterfactual_added_fa": max(0, after.term_fa - metrics.term_fa),
                    }
                )
            offset += len(span.heard)
        offered = {c["candidate"] for c in candidates}
        lexical = saved.get("lexical_misses", [])
        formatting = saved.get("formatting_misses", [])
        cohort = saved.get("cohort", "unclassified")
        counts = Counter(
            {
                "clips": 1,
                "lossless_clips": int(lossless),
                "ambiguous_spans": sum(s.ambiguous for s in rich.spans),
                "candidate_alternatives": len(candidates),
                "clips_with_candidates": int(bool(candidates)),
                "reference_absent_alternatives": sum(
                    c["absent_from_reference"] for c in candidates
                ),
                "clips_with_reference_absent_alternatives": int(
                    any(c["absent_from_reference"] for c in candidates)
                ),
                "unsafe_by_existing_metrics": sum(
                    not c["safe_by_existing_metrics_only"] for c in candidates
                ),
                "lexical_missing_terms": len(lexical),
                "lexical_missing_terms_offered": sum(t in offered for t in lexical),
                "formatting_missing_terms": len(formatting),
                "formatting_missing_terms_offered": sum(t in offered for t in formatting),
                "unchanged_target_hits": metrics.target_hits,
                "unchanged_target_count": metrics.target_count,
                "unchanged_fa": metrics.term_fa,
                "unchanged_word_errors": metrics.word_errors,
                "reference_words": metrics.reference_words,
            }
        )
        groups["all"].update(counts)
        groups[cohort].update(counts)
        rows.append(
            {
                "id": item["id"],
                "split": args.split,
                "cohort": cohort,
                "heard": transcript.text,
                "plain": rich.plain(),
                "latency_ms": latency,
                "candidates": candidates,
            }
        )
    expected = {r["id"] for r in manifest.values() if r.get("split") == args.split}
    missing = sorted(expected - seen)
    if missing:
        raise ValueError(f"missing {len(missing)} fixed-split hypotheses")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "candidates.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )

    def timing(values: list[float]) -> dict:
        return (
            {
                "p50_ms": float(np.percentile(values, 50)),
                "p95_ms": float(np.percentile(values, 95)),
                "max_ms": max(values),
            }
            if values
            else {}
        )

    summary = {
        "scope": "Saved-ASR candidate coverage/risk; NOT a paired repair or human-win claim",
        "split": args.split,
        "expected_split_clips": len(expected),
        "config": config_record,
        "inputs_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in (
                ("manifest", args.manifest),
                ("hypotheses", args.hypotheses),
                ("fa_inventory", args.fa_inventory),
            )
        },
        "groups": {k: dict(v) for k, v in groups.items()},
        "latency_first_pass": timing(latencies),
        "latency_repeated_warm": timing(warm_latencies),
        "notes": [
            "Full fixed FA inventory supplied; references never enter generator",
            "Term-level coverage does not prove correct span localization",
            "Existing presence/WER metrics miss wrong repeated term occurrences",
            "Scores are text-derived G2P heuristics, not acoustic evidence or p",
        ],
    }
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
