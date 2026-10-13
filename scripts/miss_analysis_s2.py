"""CPU-only target-level miss analysis of saved sprint-2 outputs.

No ASR, model calls, reference-derived candidates, or writes to input publications.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from contextvoice.eval.metrics import contains_term, score_text
from contextvoice.fusion.code_suggestions import suggest
from contextvoice.phonetics.g2p import spoken_text
from contextvoice.types import ContextBundle, Term, Transcript, WordHyp


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def write_rows(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n"
                            for r in rows), encoding="utf-8")


def source_hash() -> str:
    path = Path(__file__).resolve().parents[1] / "src/contextvoice/fusion/code_suggestions.py"
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_context(path: Path) -> ContextBundle:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    return ContextBundle([Term(**term) for term in value.get("terms", [])],
                         value.get("snippets", []), value.get("summary", ""))


def transcript_from_saved(saved: dict) -> Transcript:
    base = saved.get("transcript") or saved.get("base_transcript") or {}
    return Transcript(base.get("text", saved["heard_text"]),
                      [WordHyp(**word) for word in base.get("words", [])],
                      engine=base.get("engine", "saved-whisper"))


def offered_candidates(rich) -> list[dict]:
    result, offset, slot = [], 0, 0
    for span in rich.spans:
        for index, candidate in enumerate(span.candidates[1:], 1):
            result.append({"offset": offset, "end": offset + len(span.heard),
                           "heard": span.heard, "candidate": candidate.text,
                           "slot_index": slot, "choice_index": index, "score": candidate.score})
        slot += int(span.ambiguous)
        offset += len(span.heard)
    return result


def spelling_equivalent(text: str, term: str) -> bool:
    """Detect only case/separator/identifier-part differences, no phonetic aliases."""
    words = re.findall(r"[^\W_]+", spoken_text(text).casefold())
    target = "".join(re.findall(r"[^\W_]+", spoken_text(term).casefold()))
    return bool(target) and any("".join(words[i:j]) == target
                               for i in range(len(words))
                               for j in range(i + 1, min(len(words), i + 8) + 1))


def miss_category(term, row, offered) -> str:
    if term not in row["active_context_terms"]:
        return "absent_priorcontext"
    if spelling_equivalent(row["text"], term):
        return "spelling_rendering_mismatch"
    if not any(candidate["candidate"] == term for candidate in offered):
        return "absent_offeredcandidate"
    if row["status"] != "ok":
        return "candidate_present_decision_failed"
    return "candidate_present_decision_kept_or_rejected"


def analyze(args) -> dict:
    args.output.mkdir(parents=True, exist_ok=True)
    ready = json.loads(args.ready.read_text(encoding="utf-8-sig"))
    manifest_path = Path(ready["manifest"])
    manifest = {r["id"]: r for r in read_rows(manifest_path)}
    saved = {r["id"]: r for r in read_rows(Path(ready["hypotheses"]))}
    fixed = {r["id"]: r["context_terms"] for r in read_rows(Path(ready["fa_inventory"]))}
    local = {r["id"]: r for r in read_rows(args.local / "paired.jsonl")
             if r["context"] == "production" and r["decision"] == "luna"}
    cloud = {r["id"]: r for r in read_rows(args.cloud / "scores.jsonl")}
    run = json.loads((args.local / "summary.json").read_text(encoding="utf-8"))
    expected_hash = run["run_configuration"]["proposal_sha256_lf"]
    if source_hash() != expected_hash:
        raise ValueError("baseline code-v3 source differs from saved run")
    records, groups, unpaired = [], defaultdict(Counter), Counter()
    for ident, row in local.items():
        if ident not in cloud:
            if row["cohort"] == "lexical":
                raise ValueError(f"cloud lexical row missing: {ident}")
            unpaired[row["cohort"]] += 1
            continue
        item, raw = manifest[ident], transcript_from_saved(saved[ident])
        if item["text"] != row["reference"] or item["target_terms"] != row["target_terms"]:
            raise ValueError("saved local reference/targets differ from manifest")
        if (row["reference"] != cloud[ident]["reference"]
                or row["target_terms"] != cloud[ident]["target_terms"]
                or row["audio_sha256"] != cloud[ident]["audio_sha256"]):
            raise ValueError("cloud and local pairing mismatch")
        context = load_context(manifest_path.parent / "contexts" / f"{item['context_id']}.json")
        if [t.text for t in context.terms] != row["active_context_terms"]:
            raise ValueError("saved local active context is not the original context")
        if set(fixed[ident]) != set(row["context_terms"]):
            raise ValueError("fixed ALL FA inventory differs from local run")
        # Reference/target labels never enter generator.
        rich = suggest(raw, context)
        if rich.plain() != raw.text:
            raise AssertionError("baseline failed heard-first preservation")
        slots = [span for span in rich.spans if span.ambiguous]
        if len(slots) != row["proposed_spans"]:
            raise ValueError("replayed baseline candidate slots differ from saved run")
        choices = row.get("policy_metadata", {}).get("choices", [])
        status = row.get("policy_metadata", {}).get("resolver_status", "")
        if status == "selected":
            if len(choices) != len(slots):
                raise ValueError("saved resolver choices do not map to replayed slots")
            iterator = iter(choices)
            rendered = "".join(span.candidates[next(iterator)].text if span.ambiguous
                               else span.heard for span in rich.spans)
            if rendered != row["text"]:
                raise ValueError("replayed choices do not reproduce saved local output")
        offered = offered_candidates(rich)
        semantic = load_context(args.ranked_contexts / f"{item['context_id']}.json")
        semantic_terms = {t.text for t in semantic.terms}
        cohort = row["cohort"]
        tally = Counter(clips=1)
        local_metrics = score_text(item["text"], row["text"], item["target_terms"], fixed[ident])
        cloud_text = cloud[ident]["heard_text"] or ""
        tally["gemini_failed_clips"] = int(cloud[ident]["status"] != "ok")
        tally["local_failed_clips"] = int(row["status"] != "ok")
        cloud_metrics = score_text(item["text"], cloud_text, item["target_terms"], fixed[ident])
        for model, metric in (("local", local_metrics), ("gemini", cloud_metrics)):
            status_row = row if model == "local" else cloud[ident]
            for field in ("target_hits", "target_count", "word_errors", "reference_words"):
                if getattr(metric, field) != status_row["metrics"][field]:
                    raise ValueError(f"rescored {model} {field} differs from saved metrics")
            if status_row["status"] == "ok" and metric.term_fa != status_row["metrics"]["term_fa"]:
                raise ValueError(f"rescored {model} ALL FA differs from saved metrics")
            tally.update({f"{model}_fa": metric.term_fa if status_row["status"] == "ok" else 0,
                          f"{model}_word_errors": metric.word_errors})
        tally["reference_words"] = local_metrics.reference_words
        for term in dict.fromkeys(item["target_terms"]):
            prior_text_present = contains_term(context.summary + "\n" + "\n".join(context.snippets), term)
            left, right = contains_term(row["text"], term), contains_term(cloud_text, term)
            overlap = ("both" if left and right else "local_only" if left else
                       "gemini_only" if right else "neither")
            cause = miss_category(term, row, offered) if overlap == "gemini_only" else None
            tally["targets"] += 1
            tally[overlap] += 1
            tally["local_hits"] += left
            tally["gemini_hits"] += right
            tally["original_context_target_coverage"] += term in row["active_context_terms"]
            tally["actual_ranked64_target_coverage"] += term in semantic_terms
            if cause:
                tally[cause] += 1
                if cause == "absent_priorcontext":
                    tally["absent_term_inventory_but_present_in_prior_text"] += prior_text_present
            records.append({
                "id": ident, "target": term, "cohort": cohort, "source": item["source"],
                "overlap": overlap, "gemini_only_cause": cause,
                "priorcontext_present": term in row["active_context_terms"],
                "actual_ranked64_present": term in semantic_terms,
                "prior_text_present": prior_text_present,
                "context_absence_detail": ("not_collected_from_prior_text" if prior_text_present
                                           else "no_exact_spelling_in_prior_text_or_terms")
                                          if cause == "absent_priorcontext" else None,
                "offered": [c for c in offered if c["candidate"] == term],
                "spelling_equivalent_local_output": spelling_equivalent(row["text"], term),
                "resolver_status": status, "choices": choices,
                "gemini_status": cloud[ident]["status"],
                "local_status": row["status"], "local_error": row.get("error"),
                "reference": item["text"], "heard": raw.text,
                "local_text": row["text"], "gemini_text": cloud_text,
            })
        groups[cohort].update(tally)
    summary = {"scope": args.scope, "groups": {k: dict(v) for k, v in groups.items()},
               "unpaired_local_only_cohorts": dict(unpaired),
               "pair_key": "(clip id, distinct exact target spelling)",
               "causes": "exclusive: absent exact prior-context TERM inventory; spelling/rendering; absent offeredcandidate; offered but kept/rejected; provider failure reported separately",
               "context_note": "prior_text_present distinguishes extraction gaps from missing source-context spellings",
               "failed_output_policy": "failed outputs count as zero target hits and full deletion WER; FA totals cover successful outputs only",
               "baseline_context": "original production context, as actually used by saved Luna run",
               "ranked_context": "actual embedding ranked-64 coverage separately; NOT the saved Luna input",
               "generator_sha256_lf": source_hash(), "spend_usd": 0,
               "inputs": {"ready": str(args.ready), "local": str(args.local),
                          "cloud": str(args.cloud), "ranked_contexts": str(args.ranked_contexts)}}
    write_rows(args.output / "targets.jsonl", records)
    write_rows(args.output / "gemini-only.jsonl",
               [r for r in records if r["overlap"] == "gemini_only"])
    write_json(args.output / "summary.json", summary)
    return summary


def rule_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    return {name: hashlib.sha256((root / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for name in ("src/contextvoice/fusion/spoken_forms.py",
                         "src/contextvoice/fusion/code_suggestions.py",
                         "src/contextvoice/fusion/suggestions.py",
                         "src/contextvoice/phonetics/g2p.py",
                         "src/contextvoice/phonetics/phones.py")}


def replay(args) -> dict:
    from contextvoice.fusion import spoken_forms

    cfg = spoken_forms.SpokenFormConfig()
    hashes = rule_hashes()
    if args.split == "test":
        if not args.frozen:
            raise ValueError("TEST requires a rule frozen after DEV")
        freeze = json.loads(args.frozen.read_text(encoding="utf-8"))
        if freeze["source_hashes_lf"] != hashes or freeze["config"] != asdict(cfg):
            raise ValueError("rule changed after DEV freeze")
    if args.freeze and args.split != "dev":
        raise ValueError("freeze may only follow DEV")
    args.output.mkdir(parents=True, exist_ok=True)
    ready = json.loads(args.ready.read_text(encoding="utf-8-sig"))
    manifest_path = Path(ready["manifest"])
    manifest = [r for r in read_rows(manifest_path) if r["split"] == args.split]
    saved = {r["id"]: r for r in read_rows(Path(ready["hypotheses"]))}
    fixed = {r["id"]: r["context_terms"] for r in read_rows(Path(ready["fa_inventory"]))}
    rows, groups = [], defaultdict(Counter)
    latencies = []
    for item in manifest:
        ident = item["id"]
        raw = transcript_from_saved(saved[ident])
        original = load_context(manifest_path.parent / "contexts" / f"{item['context_id']}.json")
        if set(t.text for t in original.terms) != set(fixed[ident]):
            raise ValueError("original context differs from full fixed FA inventory")
        context = (load_context(args.ranked_contexts / f"{item['context_id']}.json")
                   if args.context == "ranked64" else original)
        if not {t.text for t in context.terms}.issubset(set(fixed[ident])):
            raise ValueError("ranked context introduced terms outside fixed inventory")
        baseline = suggest(raw, context)
        started = perf_counter()
        variant = spoken_forms.suggest(raw, context, config=cfg)
        latencies.append((perf_counter() - started) * 1000)
        for rich in (baseline, variant):
            if rich.plain() != raw.text or "".join(s.heard for s in rich.spans) != raw.text:
                raise AssertionError("heard-first rendering changed")
            if rich.phones is not None:
                raise AssertionError("fabricated acoustic evidence")
            for span in rich.spans:
                if span.ambiguous and span.candidates[0].text != span.heard:
                    raise AssertionError("heard is not FIRST")
                for c in span.candidates[1:]:
                    if c.term not in context.terms or c.text != c.term.text:
                        raise AssertionError("candidate spelling is not supplied context")
        before, after = offered_candidates(baseline), offered_candidates(variant)
        key = lambda c: (c["offset"], c["end"], c["candidate"])
        prior = {key(c) for c in before}
        current = {key(c) for c in after}
        if not prior.issubset(current):
            raise AssertionError("variant displaced frozen baseline proposals")
        new = [c for c in after if key(c) not in prior]
        # All labels and metrics enter only after both generators finish.
        metric = score_text(item["text"], raw.text, item["target_terms"], fixed[ident])
        for c in new:
            counterfactual = raw.text[:c["offset"]] + c["candidate"] + raw.text[c["end"]:]
            changed = score_text(item["text"], counterfactual, item["target_terms"], fixed[ident])
            c["reference_absent"] = not contains_term(item["text"], c["candidate"])
            c["counterfactual_word_errors_delta"] = changed.word_errors - metric.word_errors
            c["counterfactual_added_fa"] = len(set(changed.false_terms) - set(metric.false_terms))
            c["unsafe_by_existing_metrics_only"] = (
                c["reference_absent"] or changed.word_errors > metric.word_errors
                or changed.target_hits < metric.target_hits or c["counterfactual_added_fa"] > 0)
        old_offered, new_offered = {c["candidate"] for c in before}, {c["candidate"] for c in after}
        missing = [t for t in dict.fromkeys(item["target_terms"]) if not contains_term(raw.text, t)]
        gained = [t for t in missing if t not in old_offered and t in new_offered]
        cohort = saved[ident]["cohort"]
        counts = Counter({"clips": 1, "targets": metric.target_count,
                          "raw_hits": metric.target_hits, "raw_fa": metric.term_fa,
                          "raw_word_errors": metric.word_errors,
                          "reference_words": metric.reference_words,
                          "missing_targets": len(missing),
                          "baseline_missing_offered": sum(t in old_offered for t in missing),
                          "variant_missing_offered": sum(t in new_offered for t in missing),
                          "gained_missing_offered": len(gained),
                          "baseline_alternatives": len(before),
                          "variant_alternatives": len(after),
                          "new_alternatives": len(new), "new_candidate_clips": int(bool(new)),
                          "new_reference_absent": sum(c["reference_absent"] for c in new),
                          "new_unsafe_by_existing_metrics": sum(c["unsafe_by_existing_metrics_only"] for c in new),
                          "new_counterfactual_added_fa": sum(c["counterfactual_added_fa"] for c in new),
                          "unchanged_clips": 1})
        groups[cohort].update(counts)
        rows.append({"id": ident, "cohort": cohort, "heard": raw.text,
                     "reference": item["text"], "targets": item["target_terms"],
                     "gained_missing_offered": gained, "new_candidates": new,
                     "baseline_candidates": before, "variant_candidates": after,
                     "variant_spans": [asdict(s) for s in variant.spans]})
    if rule_hashes() != hashes:
        raise ValueError("generator changed during replay")
    summary = {"scope": args.scope, "split": args.split, "context": args.context,
               "claim": "Candidate coverage only; no automatic selection, paid resolver, ASR or GPU",
               "groups": {key: dict(value) for key, value in groups.items()},
               "config": asdict(cfg), "source_hashes_lf": hashes, "spend_usd": 0,
               "latency_scope": "CPU variant incl frozen baseline after baseline cache warming",
               "variant_ms": {"median": sorted(latencies)[len(latencies) // 2],
                              "max": max(latencies)},
               "frozen_rule": str(args.frozen) if args.frozen else None}
    write_rows(args.output / "candidates.jsonl", rows)
    write_json(args.output / "summary.json", summary)
    if args.freeze:
        if (groups["lexical"]["gained_missing_offered"] < 1
                or any(g["new_unsafe_by_existing_metrics"] for g in groups.values())
                or groups["negative_control"]["new_alternatives"]):
            raise ValueError("DEV did not show a safe coverage improvement; do not freeze")
        if not args.freeze.resolve().is_relative_to(Path("D:/contextvoice-data").resolve()):
            raise ValueError("freeze must be under D:/contextvoice-data")
        with args.freeze.open("x", encoding="utf-8") as stream:
            json.dump({"config": asdict(cfg), "source_hashes_lf": hashes,
                       "frozen_at_utc": datetime.now(UTC).isoformat(),
                       "dev_summary": str(args.output / "summary.json"),
                       "tuning_data": "balanced DEV only", "test_scope": "seen REPLAY / already-observed regression"},
                      stream, indent=2)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["analyze", "replay"], default="analyze")
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--cloud", type=Path)
    parser.add_argument("--ranked-contexts", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scope", required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--context", choices=["original", "ranked64"], default="original")
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--frozen", type=Path)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(Path("D:/contextvoice-data").resolve()):
        parser.error("results must be under D:/contextvoice-data")
    if args.mode == "analyze" and not all((args.local, args.cloud, args.ranked_contexts)):
        parser.error("analysis requires local, cloud and actual ranked-contexts")
    if args.mode == "replay" and args.context == "ranked64" and not args.ranked_contexts:
        parser.error("ranked64 replay requires actual ranked-contexts")
    print(json.dumps(analyze(args) if args.mode == "analyze" else replay(args),
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
