"""CPU-only paired candidate replay; labels score outputs AFTER both generators.

Freeze v3 after successful DEV replay. TEST requires that immutable freeze.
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

import contextvoice.fusion.code_suggestions as code
import contextvoice.fusion.suggestions as v2
from contextvoice.eval.metrics import contains_term, score_text
from contextvoice.types import ContextBundle, Term, Transcript, WordHyp


def read_rows(path: Path) -> list[dict]:
    return [json.loads(s) for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]


def sha(path: Path, *, source: bool = False) -> str:
    data = path.read_bytes()
    return hashlib.sha256(data.replace(b"\r\n", b"\n") if source else data).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    return {
        name: sha(root / name, source=True)
        for name in (
            "src/contextvoice/fusion/code_suggestions.py",
            "src/contextvoice/fusion/suggestions.py",
            "src/contextvoice/fusion/result.py",
            "src/contextvoice/phonetics/g2p.py",
            "src/contextvoice/phonetics/phones.py",
            "src/contextvoice/types.py",
        )
    }


def inspect_candidates(rich, transcript, ctx, item, fixed_inventory):
    if rich.plain() != transcript.text or "".join(s.heard for s in rich.spans) != transcript.text:
        raise AssertionError("heard-first lossless contract failed")
    if rich.phones is not None:
        raise AssertionError("fabricated acoustic phones")
    metrics = score_text(
        item["text"], transcript.text, item.get("target_terms", []), fixed_inventory
    )
    candidates, offset = [], 0
    for span in rich.spans:
        if span.ambiguous and (span.candidates[0].text != span.heard or span.best != span.heard):
            raise AssertionError("heard is not FIRST")
        for candidate in span.candidates[1:]:
            if candidate.source != "context" or candidate.term not in ctx.terms:
                raise AssertionError("candidate not supplied context")
            if candidate.text != candidate.term.text:
                raise AssertionError("candidate not exact context spelling")
            counterfactual = (
                transcript.text[:offset]
                + candidate.text
                + transcript.text[offset + len(span.heard) :]
            )
            after = score_text(
                item["text"], counterfactual, item.get("target_terms", []), fixed_inventory
            )
            absent = not contains_term(item["text"], candidate.text)
            safe = (
                not absent
                and after.word_errors <= metrics.word_errors
                and after.target_hits >= metrics.target_hits
                and not (set(after.false_terms) - set(metrics.false_terms))
            )
            candidates.append(
                {
                    "offset": offset,
                    "end": offset + len(span.heard),
                    "heard": span.heard,
                    "candidate": candidate.text,
                    "heuristic_score": candidate.score,
                    "absent_from_reference": absent,
                    "safe_by_existing_metrics_only": safe,
                    "counterfactual_added_fa": max(0, after.term_fa - metrics.term_fa),
                    "counterfactual_word_errors_delta": after.word_errors - metrics.word_errors,
                }
            )
        offset += len(span.heard)
    return candidates, metrics


def timing(values):
    return (
        {
            "p50_ms": float(np.percentile(values, 50)),
            "p95_ms": float(np.percentile(values, 95)),
            "max_ms": max(values),
        }
        if values
        else {}
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready", type=Path, help="Immutable balanced miner publication marker")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--hypotheses", type=Path)
    parser.add_argument("--fa-inventory", type=Path)
    parser.add_argument("--technical-manifest", type=Path)
    parser.add_argument("--public-names-manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--freeze-config", type=Path, help="DEV only, written AFTER replay")
    parser.add_argument(
        "--evaluation-scope",
        required=True,
        help="E.g. balanced seen-source replay or fresh heldout; never implicit",
    )
    args = parser.parse_args()
    if args.freeze_config and (args.split != "dev" or args.freeze_config.exists()):
        parser.error("freeze must be a new file after DEV; never overwrite a TEST freeze")
    if args.ready:
        publication = json.loads(args.ready.read_text(encoding="utf-8-sig"))
        if publication.get("status") != "ready":
            parser.error("publication is not READY")
        for key, field in (
            ("manifest", "manifest"),
            ("hypotheses", "hypotheses"),
            ("fa_inventory", "fa_inventory"),
            ("technical_manifest", "technical_lexical_manifest"),
            ("public_names_manifest", "public_names_lexical_manifest"),
        ):
            if getattr(args, key) is None and publication.get(field):
                setattr(args, key, Path(publication[field]))
        if (
            publication.get("manifest_sha256")
            and sha(args.manifest) != publication["manifest_sha256"]
        ):
            parser.error("READY manifest changed")
    if not all((args.manifest, args.hypotheses, args.fa_inventory)):
        parser.error("supply --ready or --manifest/--hypotheses/--fa-inventory")
    hashes = source_hashes()
    record = json.loads(args.config.read_text(encoding="utf-8-sig")) if args.config else {}
    if args.split == "test" and (
        not record.get("frozen_before_test") or record.get("source_sha256") != hashes
    ):
        parser.error("TEST requires the exact source/defaults frozen after DEV")
    cfg = code.CodeSuggestionConfig(**record.get("config", {}))
    baseline_cfg = v2.SuggestionConfig(
        **{key: getattr(cfg, key) for key in asdict(v2.SuggestionConfig())}
    )
    if args.output.exists():
        parser.error("output already exists; preserve prior measurements")
    args.output.mkdir(parents=True)
    paths = {
        "manifest": args.manifest,
        "hypotheses": args.hypotheses,
        "fa_inventory": args.fa_inventory,
    }
    input_hashes = {name: sha(path) for name, path in paths.items()}
    for name, path in paths.items():
        if name != "hypotheses":
            (args.output / path.name).write_bytes(path.read_bytes())
    manifest = {r["id"]: r for r in read_rows(args.manifest) if r.get("split") == args.split}
    inventory = {
        r["id"]: r["context_terms"] for r in read_rows(args.fa_inventory) if r["id"] in manifest
    }
    domains = {}
    for domain, path in (
        ("technical", args.technical_manifest),
        ("public_names", args.public_names_manifest),
    ):
        if path:
            domains.update({r["id"]: domain for r in read_rows(path) if r["id"] in manifest})
    groups = {mode: defaultdict(Counter) for mode in ("v2", "v3")}
    latencies = {mode: {"first": [], "warm": []} for mode in groups}
    rows, seen, speaker_sources = [], set(), set()
    for saved in read_rows(args.hypotheses):
        item = manifest.get(saved["id"])
        if item is None:
            continue
        if item["id"] in seen:
            raise ValueError(f"duplicate hypothesis {item['id']}")
        seen.add(item["id"])
        if saved.get("status", "ok") != "ok":
            raise ValueError(f"ASR failure {item['id']}")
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
        fixed = inventory[item["id"]]
        if set(fixed) != {t.text for t in ctx.terms}:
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
        generated = {}
        # BOTH generators finish before any reference, target or miss label is scored.
        for mode, builder, config in (("v2", v2.suggest, baseline_cfg), ("v3", code.suggest, cfg)):
            started = perf_counter()
            rich = builder(transcript, ctx, config=config)
            latencies[mode]["first"].append((perf_counter() - started) * 1000)
            started = perf_counter()
            repeated = builder(transcript, ctx, config=config)
            latencies[mode]["warm"].append((perf_counter() - started) * 1000)
            if repeated != rich:
                raise AssertionError("nondeterministic suggestions")
            generated[mode] = rich
        lexical = saved.get("lexical_misses", [])
        formatting = saved.get("formatting_misses", [])
        cohort = saved.get("cohort", "unclassified")
        domain = domains.get(item["id"], "other")
        speaker_sources.add((item.get("source", ""), item.get("speaker", "")))
        row = {
            "id": item["id"],
            "split": args.split,
            "cohort": cohort,
            "domain": domain,
            "source": item.get("source"),
            "speaker": item.get("speaker"),
            "heard": transcript.text,
            "lexical_misses": lexical,
            "formatting_misses": formatting,
        }
        for mode, rich in generated.items():
            candidates, raw = inspect_candidates(rich, transcript, ctx, item, fixed)
            offered = {c["candidate"] for c in candidates}
            unsafe = sum(not c["safe_by_existing_metrics_only"] for c in candidates)
            counts = Counter(
                {
                    "clips": 1,
                    "lossless_clips": 1,
                    "candidate_alternatives": len(candidates),
                    "clips_with_candidates": int(bool(candidates)),
                    "reference_absent_alternatives": sum(
                        c["absent_from_reference"] for c in candidates
                    ),
                    "unsafe_by_existing_metrics": unsafe,
                    "clips_with_unsafe_alternatives": int(unsafe > 0),
                    "lexical_missing_terms": len(lexical),
                    "lexical_missing_terms_offered": sum(t in offered for t in lexical),
                    "lexical_clips_with_missing_term_offered": int(
                        any(t in offered for t in lexical)
                    ),
                    "formatting_missing_terms": len(formatting),
                    "formatting_missing_terms_offered": sum(t in offered for t in formatting),
                    "counterfactual_added_fa": sum(
                        c["counterfactual_added_fa"] for c in candidates
                    ),
                    "unchanged_target_hits": raw.target_hits,
                    "unchanged_target_count": raw.target_count,
                    "unchanged_fa": raw.term_fa,
                    "unchanged_word_errors": raw.word_errors,
                    "reference_words": raw.reference_words,
                }
            )
            for group in ("all", cohort, domain, f"{domain}/{cohort}"):
                groups[mode][group].update(counts)
            row[mode] = {
                "plain": rich.plain(),
                "candidates": candidates,
                "spans": [asdict(s) for s in rich.spans],
            }
        rows.append(row)
    if set(manifest) != seen:
        raise ValueError(f"missing {len(set(manifest) - seen)} fixed-split hypotheses")
    if any(sha(path) != input_hashes[name] for name, path in paths.items()):
        raise ValueError("input publication changed during replay")
    summary = {
        "scope": args.evaluation_scope,
        "claim": "Candidate coverage/risk only; plain equals raw; NOT an automatic recovery win",
        "split": args.split,
        "clips": len(rows),
        "source_speaker_pairs": len(speaker_sources),
        "config": asdict(cfg),
        "source_sha256": hashes,
        "inputs_sha256": input_hashes,
        "groups": {mode: {k: dict(v) for k, v in groups[mode].items()} for mode in groups},
        "latency": {
            mode: {k: timing(v) for k, v in values.items()} for mode, values in latencies.items()
        },
        "notes": [
            "ALL fixed FA terms checked; labels score after both generators",
            "Counterfactuals test single alternatives, not decider or joint behavior",
            "Presence/WER labels can miss incorrect repeated-term occurrences",
        ],
    }
    (args.output / "candidates.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    write_json(args.output / "summary.json", summary)
    if args.freeze_config:
        write_json(
            args.freeze_config,
            {
                "config": asdict(cfg),
                "frozen_before_test": True,
                "frozen_at_utc": datetime.now(UTC).isoformat(),
                "source_sha256": hashes,
                "generator_sha256": hashes["src/contextvoice/fusion/code_suggestions.py"],
                "dev_summary": str(args.output / "summary.json"),
                "dev_inputs_sha256": input_hashes,
                "dev_scope": args.evaluation_scope,
                "scope": "Heard-first candidate-only; scores uncalibrated; source hashes LF-normalized",
            },
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
