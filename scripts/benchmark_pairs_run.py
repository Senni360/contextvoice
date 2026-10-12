"""Offline companions over completed eval output; never runs inference or loads audio."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from datetime import UTC, datetime
from itertools import combinations, product
from pathlib import Path

from contextvoice.eval.metrics import contains_term, score_text
from contextvoice.eval.validation import validate_row

CONDITIONS = ("C0", "C1", "C3", "U")
CASE_POLICY = "Unicode casefold; literal Unicode word boundaries; punctuation/spaces preserved"
SCRIPTED = "SCRIPTED_TEST_ARTIFACT_NOT_ASR"


def fixture_declared(evidence):
    """Honor fixture declarations at either adapter boundary, including old markers."""
    if isinstance(evidence, str):
        return evidence == SCRIPTED
    if not isinstance(evidence, dict):
        return False
    if (evidence.get("execution_mode") == "scripted"
            or evidence.get("benchmark_eligibility") == "fixture"):
        return True
    return any(fixture_declared(evidence.get(key)) for key in (
        "measurement", "provenance", "run_provenance", "execution", "metadata",
        "result_metadata"))


def execution_classification(evidence, inherited=None):
    """Keep missing legacy declarations unknown; never infer a model run from scores."""
    result = dict.fromkeys(("execution_mode", "cache_mode", "startup_mode", "model",
                           "benchmark_eligibility", "reference_exposure"), "unknown")
    if inherited:
        result.update({k: inherited[k] for k in result if k in inherited})
    metadata = evidence.get("metadata", {})
    if isinstance(metadata, dict) and isinstance(metadata.get("config"), dict):
        result["model"] = metadata["config"].get("model", result["model"])
    for declarations in (evidence, evidence.get("provenance", {}),
                         evidence.get("run_provenance", {}), evidence.get("execution", {}),
                         evidence.get("measurement", {})):
        if isinstance(declarations, dict):
            result.update({k: declarations[k] for k in result if k in declarations})
    result["evidence"] = "caller_declarations_not_independent_execution_proof"
    return result


def strict_json(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def constant(value):
        raise ValueError(f"nonfinite JSON: {value}")

    def floating(value):
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValueError(f"nonfinite JSON: {value}")
        return parsed

    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant,
                      parse_float=floating)


def read_jsonl(path):
    return [strict_json(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def indexed(rows):
    result = {}
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("record must be an object")
        key = row.get("id")
        if not isinstance(key, str) or not key or key in result:
            raise ValueError("missing or duplicate record ID")
        result[key] = row
    return result


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lexical_contains(text, term):
    return contains_term(text.casefold(), term.casefold())


def load_dataset(path, benchmark):
    path = Path(path).resolve()
    manifest_path = path / "manifest.jsonl"
    sidecar_path = path / "records.jsonl"
    manifest = indexed(read_jsonl(manifest_path))
    sidecar = indexed(read_jsonl(sidecar_path))
    if not manifest or manifest.keys() != sidecar.keys():
        raise ValueError("manifest and scoring sidecar IDs must match exactly")
    rows = {}
    groups = defaultdict(list)
    vocabulary = set()
    for key, record in manifest.items():
        labels = sidecar[key]["upstream"]
        item = {"id": key, "reference": record["text"],
                "targets": list(dict.fromkeys(record["target_terms"])),
                "audio": record["audio"]}
        for target in item["targets"]:
            if not contains_term(item["reference"], target):
                raise ValueError("strict written target missing from source reference")
        if benchmark == "hearincontext":
            if labels.get("reference_text", item["reference"]) != item["reference"]:
                raise ValueError("sidecar reference differs from manifest")
            item.update(parent=labels["parent_id"], condition=labels["condition"],
                        branch=labels["branch_word"], voice=labels["tts_gender"],
                        candidates=labels["all_group_candidates"])
            if item["condition"] not in CONDITIONS:
                raise ValueError("unknown HearInContext condition")
            if len({c.casefold() for c in item["candidates"]}) != 2:
                raise ValueError("HearInContext requires two distinct lexical candidates")
            if item["branch"].casefold() not in {c.casefold() for c in item["candidates"]}:
                raise ValueError("branch missing from candidate set")
            if not lexical_contains(item["reference"], item["branch"]):
                raise ValueError("branch missing from reference under lexical case policy")
            groups[item["parent"]].append(item)
        else:
            if labels.get("text", item["reference"]) != item["reference"]:
                raise ValueError("AMI sidecar reference differs from manifest")
            item.update(meeting=labels["meeting_id"], speaker=labels["speaker_id"])
            context_id = record.get("context_id")
            if context_id:
                context = strict_json((path / "contexts" / f"{context_id}.json").read_text(
                    encoding="utf-8"))
                vocabulary.update(term["text"] for term in context["terms"])
        rows[key] = item
    if benchmark == "hearincontext":
        for parent, items in groups.items():
            branches = {r["branch"].casefold() for r in items}
            voices = {r["voice"] for r in items}
            cells = [(r["branch"].casefold(), r["voice"], r["condition"]) for r in items]
            expected = set(product(branches, voices, CONDITIONS))
            if len(branches) != 2 or len(voices) != 2 or len(cells) != 16 or set(cells) != expected:
                raise ValueError(f"unpaired source parent {parent}: require 2 branches x 2 voices x 4")
            if any({c.casefold() for c in r["candidates"]} != branches for r in items):
                raise ValueError(f"inconsistent candidates within parent {parent}")
            for branch, voice in product(branches, voices):
                matching = [r for r in items if r["branch"].casefold() == branch
                            and r["voice"] == voice]
                if len({r["audio"] for r in matching}) != 1:
                    raise ValueError(f"audio differs between conditions in parent {parent}")
            for voice in voices:
                if len({r["audio"] for r in items if r["voice"] == voice}) != 1:
                    raise ValueError(f"contradictory branches must share audio in parent {parent}")
    return rows, {"directory": str(path), "manifest_sha256": sha256(manifest_path),
                  "sidecar_sha256": sha256(sidecar_path), "records": len(rows),
                  "unique_audio": len({r["audio"] for r in rows.values()}),
                  "parent_groups": len(groups) if groups else None,
                  "fixed_vocabulary": sorted(vocabulary) if benchmark == "ami" else None}


def load_reports(paths, dataset):
    """Accept evaluation JSON, baseline_run JSON references, or per-variant JSONL."""
    reports = []
    for path in map(Path, paths):
        if path.suffix.lower() == ".jsonl":
            reports.append((str(path.resolve()), read_jsonl(path), {
                "kind": "output_jsonl", "completion": "unknown; coverage inferred from IDs"}))
            continue
        report = strict_json(path.read_text(encoding="utf-8"))
        if report.get("kind") == "evaluation":
            metadata = {k: v for k, v in report.items() if k != "utterances"}
            metadata["base_summary"] = report.get("summary")
            reports.append((str(path.resolve()), report["utterances"], metadata))
        elif report.get("kind") == "baseline_run":
            found = False
            for result in report["results"]:
                if result["dataset"] != Path(dataset).name:
                    continue
                found = True
                log = Path(result["records"])
                if not log.is_absolute():
                    log = path.parent / log
                metadata = {k: v for k, v in report.items() if k != "results"}
                metadata.update(variant=result["variant"], base_summary=result.get("summary"),
                                result_metadata=dict(result), records_path=str(log.resolve()),
                                records_sha256=sha256(log))
                reports.append((f"{path.resolve()}::{result['variant']}", read_jsonl(log), metadata))
            if not found:
                raise ValueError(f"no output records for dataset {Path(dataset).name} in {path}")
        else:
            raise ValueError("expected evaluation or baseline_run report JSON")
    if len({name for name, _, _ in reports}) != len(reports):
        raise ValueError("duplicate report inputs")
    return reports


def join_output(source, output, benchmark, *, report_source="paired scorer", declarations=None):
    output = indexed(output)
    if output.keys() - source.keys():
        raise ValueError("output IDs absent from dataset")
    joined = []
    for key, row in output.items():
        row = validate_row(row, source=report_source)
        item = dict(source[key])
        if row.get("reference") != item["reference"]:
            raise ValueError(f"report reference differs from frozen source: {key}")
        if list(dict.fromkeys(row.get("target_terms", []))) != item["targets"]:
            raise ValueError(f"report targets differ from frozen source: {key}")
        item.update(status=row["status"], error=row.get("error"),
                    base_metrics=row.get("metrics"), timings_ms=row.get("timings_ms", {}),
                    stage_latencies_ms=row.get("stage_latencies_ms", {}),
                    fresh_end_to_end_ms=row.get("fresh_end_to_end_ms"),
                    cache_replay=row.get("cache_replay"),
                    hypothesis=row["hypothesis"], output_metadata=row,
                    execution_classification=execution_classification(row, declarations))
        if item["cache_replay"] is not None and type(item["cache_replay"]) is not bool:
            raise ValueError(f"{report_source}: row {key!r}: cache_replay must be boolean")
        for value in item["stage_latencies_ms"].values():
            validate_latency(value)
        if item["fresh_end_to_end_ms"] is not None:
            validate_latency(item["fresh_end_to_end_ms"])
        item.update(branch_hit=None, competing_branch_error=None, exclusive_branch_correct=None,
                    lexical_target_hits=None, strict_metrics=None)
        if item["status"] == "ok":
            hypothesis = row.get("hypothesis")
            if not isinstance(hypothesis, str):
                raise ValueError("successful output requires a string hypothesis")
            item["strict_metrics"] = score_text(item["reference"], hypothesis,
                                                item["targets"]).to_dict()
            item["lexical_target_hits"] = sum(lexical_contains(hypothesis, t)
                                              for t in item["targets"])
            if benchmark == "hearincontext":
                item["branch_hit"] = int(lexical_contains(hypothesis, item["branch"]))
                competing = [c for c in item["candidates"]
                             if c.casefold() != item["branch"].casefold()]
                item["competing_branch_error"] = int(any(lexical_contains(hypothesis, c)
                                                        for c in competing))
                item["exclusive_branch_correct"] = int(item["branch_hit"]
                                                        and not item["competing_branch_error"])
        joined.append(item)
    return joined


def validate_latency(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("latency must be a finite nonnegative number")
    if not math.isfinite(value) or value < 0:
        raise ValueError("latency must be a finite nonnegative number")


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def stats(values):
    values = sorted(values)
    def quantile(q):
        index = (len(values) - 1) * q
        lower, upper = math.floor(index), math.ceil(index)
        return values[lower] + (values[upper] - values[lower]) * (index - lower)
    return {"count": len(values), "mean": ratio(sum(values), len(values)),
            "p50": quantile(.5) if values else None, "p95": quantile(.95) if values else None}


def summary(rows, benchmark):
    ok = [r for r in rows if r["status"] == "ok"]
    targets = sum(len(r["targets"]) for r in ok)
    attempted_targets = sum(len(r["targets"]) for r in rows)
    strict_hits = sum(r["strict_metrics"]["target_hits"] for r in ok)
    lexical_hits = sum(r["lexical_target_hits"] for r in ok)
    words = sum(r["strict_metrics"]["reference_words"] for r in ok)
    errors = sum(r["strict_metrics"]["word_errors"] for r in ok)
    stage_names = sorted({name for r in rows for name in r["stage_latencies_ms"]})
    result = {"attempted": len(rows), "succeeded": len(ok), "failed": len(rows) - len(ok),
              "coverage": ratio(len(ok), len(rows)),
              "failure_stages": dict(Counter((r["error"] or {}).get("stage", "unknown")
                                             for r in rows if r["status"] == "error")),
              "strict_written_term_acc": ratio(strict_hits, targets),
              "strict_target_hits": strict_hits, "successful_target_count": targets,
              "attempted_target_count": attempted_targets,
              "lexical_term_acc_case_insensitive": ratio(lexical_hits, targets),
              "lexical_target_hits": lexical_hits,
              "lexical_attempted_target_recall_lower_bound": ratio(lexical_hits, attempted_targets),
              "wer": ratio(errors, max(1, words)) if ok else None,
              "word_errors": errors, "reference_words": words,
              "stage_latencies_ms": {name: stats([r["stage_latencies_ms"][name]
                                                  for r in rows
                                                  if name in r["stage_latencies_ms"]])
                                     for name in stage_names},
              "fresh_end_to_end_ms": stats([r["fresh_end_to_end_ms"] for r in rows
                                             if r["fresh_end_to_end_ms"] is not None
                                             and r["cache_replay"] is False
                                             and r["execution_classification"]["cache_mode"]
                                             in {"unknown", "fresh"}]),
              "cache_replay_rows": sum(r["cache_replay"] is True for r in rows),
              "cache_replay_unknown_rows": sum(r["cache_replay"] is None for r in rows),
              "metric_validation_counts": dict(Counter(
                  r["output_metadata"].get("metric_validation", "failure_contract_validated")
                  for r in rows))}
    if benchmark == "hearincontext":
        hits = sum(r["branch_hit"] for r in ok)
        competing = sum(r["competing_branch_error"] for r in ok)
        exclusive = sum(r["exclusive_branch_correct"] for r in ok)
        result.update(branch_hits=hits, branch_recall=ratio(hits, len(ok)),
                      branch_attempted_recall_lower_bound=ratio(hits, len(rows)),
                      competing_branch_errors=competing,
                      competing_branch_error_rate=ratio(competing, len(ok)),
                      competing_branch_attempted_rate_bounds=[ratio(competing, len(rows)),
                          ratio(competing + len(rows) - len(ok), len(rows))],
                      exclusive_branch_accuracy=ratio(exclusive, len(ok)))
    return result


def cluster_estimate(values, *, seed, draws):
    """Each value is one WHOLE parent's mean (or paired difference)."""
    if draws <= 0:
        raise ValueError("bootstrap draws must be positive")
    if not values:
        return {"estimate": None, "ci95": None, "parent_groups": 0}
    rng = random.Random(seed)
    samples = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(draws))
    def quantile(q):
        index = (draws - 1) * q
        lo, hi = math.floor(index), math.ceil(index)
        return samples[lo] + (samples[hi] - samples[lo]) * (index - lo)
    return {"estimate": sum(values) / len(values),
            "ci95": [quantile(.025), quantile(.975)] if len(values) >= 2 else None,
            "parent_groups": len(values)}


def paired_parents(source, rows, *, allow_unpaired):
    expected = defaultdict(set)
    observed = defaultdict(set)
    failed = set()
    for key, row in source.items():
        expected[row["parent"]].add(key)
    for row in rows:
        observed[row["parent"]].add(row["id"])
        if row["status"] != "ok":
            failed.add(row["parent"])
    incomplete = sorted(parent for parent in observed if observed[parent] != expected[parent])
    if incomplete and not allow_unpaired:
        raise ValueError("unpaired output sampling: use whole parent groups or --allow-unpaired")
    complete = set(observed) - set(incomplete)
    return sorted(complete - failed), {
        "source_parents": len(expected), "attempted_parents": len(observed),
        "not_attempted_parent_ids": sorted(set(expected) - set(observed)),
        "incomplete_parent_ids": incomplete, "failed_parent_ids": sorted(failed),
        "complete_attempted_parents": len(complete),
        "complete_successful_parents": len(complete - failed),
        "sampling": "unpaired_descriptive_only" if incomplete else "whole_parent_groups",
        "inference_population": "complete successful parents only; whole-parent exclusions",
    }


def parent_values(rows, parents, condition, metric):
    grouped = defaultdict(list)
    for row in rows:
        if row["parent"] in parents and row["condition"] == condition:
            grouped[row["parent"]].append(row[metric])
    if any(len(grouped[p]) != 4 or any(v is None for v in grouped[p]) for p in parents):
        raise ValueError("paired inference requires all branches/voices successful")
    return [sum(grouped[p]) / 4 for p in parents]


def paired_metrics(rows, parents, seed, draws):
    output = {"parent_ids": parents, "conditions": {}, "condition_deltas_vs_C0": {}}
    for metric in ("branch_hit", "competing_branch_error", "exclusive_branch_correct"):
        values = {c: parent_values(rows, parents, c, metric) for c in CONDITIONS}
        output["conditions"][metric] = {c: cluster_estimate(v, seed=seed, draws=draws)
                                            for c, v in values.items()}
        output["condition_deltas_vs_C0"][metric] = {
            c: cluster_estimate([a - b for a, b in zip(values[c], values["C0"])],
                                seed=seed, draws=draws) for c in CONDITIONS if c != "C0"}
    return output


def build_report(dataset, reports, *, benchmark, allow_unpaired=False, seed=42, draws=5000,
                 scripted=False):
    if benchmark not in {"hearincontext", "ami"}:
        raise ValueError("unsupported benchmark")
    if draws <= 0:
        raise ValueError("bootstrap draws must be positive")
    source, inventory = load_dataset(dataset, benchmark)
    loaded = load_reports(reports, dataset)
    output = {"kind": "benchmark_pairs", "schema_version": 2,
              "created_at": datetime.now(UTC).isoformat(), "benchmark": benchmark,
              "scorer_sha256": sha256(__file__),
              "measurement": SCRIPTED if scripted else "scored_eval_outputs",
              "dataset": inventory, "case_policy": CASE_POLICY,
              "bootstrap": {"unit": "parent_group", "seed": seed, "draws": draws,
                            "interval": "percentile 95%; no CI for fewer than two parents"},
              "reports": [], "between_report_pairs": []}
    internals = []
    for name, raw, metadata in loaded:
        if not scripted and (fixture_declared(metadata) or any(fixture_declared(r) for r in raw)):
            raise ValueError("scripted/fixture output requires --scripted; cannot label it ASR")
        metadata["execution_classification"] = execution_classification(metadata)
        report_hash = metadata.get("manifest_sha256")
        metadata["manifest_hash_matches_scoring_source"] = (
            report_hash == inventory["manifest_sha256"] if report_hash else None)
        rows = join_output(source, raw, benchmark, report_source=name,
                           declarations=metadata["execution_classification"])
        entry = {"name": name, "source": metadata,
                 "input_sha256": sha256(name.split("::")[0]),
                 "dataset_missing_ids": sorted(source.keys() - {r["id"] for r in rows}),
                 "summary": summary(rows, benchmark), "rows": rows}
        execution_groups = defaultdict(list)
        for row in rows:
            classification = json.dumps(row["execution_classification"], sort_keys=True)
            execution_groups[classification].append(row)
        entry["execution_groups"] = [
            {"classification": strict_json(key), "summary": summary(group, benchmark)}
            for key, group in sorted(execution_groups.items())]
        if benchmark == "hearincontext":
            parents, coverage = paired_parents(source, rows, allow_unpaired=allow_unpaired)
            entry.update(pair_coverage=coverage,
                         conditions={c: summary([r for r in rows if r["condition"] == c], benchmark)
                                     for c in CONDITIONS},
                         condition_voice_strata={f"{c}/{voice}": summary(
                             [r for r in rows if r["condition"] == c and r["voice"] == voice],
                             benchmark) for c, voice in product(CONDITIONS,
                                 sorted({r["voice"] for r in source.values()}))},
                         paired=paired_metrics(rows, parents, seed, draws))
            internals.append((name, rows, parents))
        else:
            entry["strata"] = {field: {value: summary([r for r in rows if r[field] == value],
                                                     benchmark)
                                      for value in sorted({r[field] for r in source.values()})}
                               for field in ("meeting", "speaker")}
        output["reports"].append(entry)
    for (left, left_rows, left_parents), (right, right_rows, right_parents) in combinations(internals, 2):
        parents = sorted(set(left_parents) & set(right_parents))
        delta = {}
        for metric in ("branch_hit", "competing_branch_error", "exclusive_branch_correct"):
            delta[metric] = {}
            for condition in CONDITIONS:
                a = parent_values(left_rows, parents, condition, metric)
                b = parent_values(right_rows, parents, condition, metric)
                delta[metric][condition] = cluster_estimate([y - x for x, y in zip(a, b)],
                                                           seed=seed, draws=draws)
        output["between_report_pairs"].append({"left": left, "right": right,
            "direction": "right minus left", "matched_parent_ids": parents,
            "excluded_left_parent_ids": sorted(set(left_parents) - set(parents)),
            "excluded_right_parent_ids": sorted(set(right_parents) - set(parents)),
            "condition_deltas": delta})
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--reports", required=True, nargs="+", type=Path)
    parser.add_argument("--benchmark", required=True, choices=("hearincontext", "ami"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allow-unpaired", action="store_true")
    parser.add_argument("--scripted", action="store_true", help="label test artifacts, never ASR")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-draws", type=int, default=5000)
    args = parser.parse_args(argv)
    destination = args.output.resolve()
    if destination.drive.lower() != "d:":
        parser.error("all output artifacts must be on D:")
    try:
        report = build_report(args.dataset, args.reports, benchmark=args.benchmark,
                              allow_unpaired=args.allow_unpaired, seed=args.seed,
                              draws=args.bootstrap_draws, scripted=args.scripted)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        parser.error(str(exc))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"Scoring companion: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
