"""Independent, offline text/provenance audit; never runs a pipeline or model.

Reads frozen/cached artifacts and emits aggregates only. Ledger acquisition is
bounded; parsing happens after releasing the lock. All outputs must remain under
D:/contextvoice-data/runs/review-report. No TEST examples are emitted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import UTC, datetime
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

from filelock import FileLock, Timeout

OUTPUT_ROOT = Path("D:/contextvoice-data/runs/review-report")
COUNTS = ("target_hits", "target_count", "term_fa", "word_errors", "reference_words")


@lru_cache(maxsize=8192)
def term_pattern(term: str):
    return re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)")


def contains(text: str, term: str) -> bool:
    return bool(term_pattern(term).search(text))


def words(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).lower()
    return "".join(c for c in normalized if not unicodedata.category(c).startswith("P")).split()


def distance(left: list[str], right: list[str]) -> int:
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def score(reference: str, hypothesis: str, targets: list[str], inventory: list[str]) -> dict:
    targets = list(dict.fromkeys(targets))
    false = {t for t in inventory if not contains(reference, t) and contains(hypothesis, t)}
    return {
        "target_hits": sum(contains(hypothesis, t) for t in targets),
        "target_count": len(targets),
        "term_fa": len(false),
        "word_errors": distance(words(reference), words(hypothesis)),
        "reference_words": len(words(reference)),
        "lexical_hits": sum(contains(hypothesis.casefold(), t.casefold()) for t in targets),
        "false_terms": false,
    }


def missing_target_kind(text: str, target: str) -> str:
    """Case, then identifier token spacing/punctuation; otherwise lexical/missing."""
    if contains(text, target):
        return "exact"
    if contains(text.casefold(), target.casefold()):
        return "case_only"
    if any(unicodedata.category(c).startswith("S") for c in target):
        return "lexical_or_missing"
    # Split identifiers by transitions, independently of the source classifier.
    chunks = []
    for chunk in re.findall(r"[^\W_]+", target):
        boundaries = [0]
        for i in range(1, len(chunk)):
            left, current = chunk[i - 1], chunk[i]
            camel = (left.islower() or left.isdigit()) and current.isupper()
            acronym = (
                left.isupper()
                and current.isupper()
                and i + 1 < len(chunk)
                and chunk[i + 1].islower()
            )
            if camel or acronym:
                boundaries.append(i)
        boundaries.append(len(chunk))
        chunks.extend(chunk[a:b].casefold() for a, b in pairwise(boundaries))
    pattern = r"(?<!\w)" + r"[\W_]*".join(re.escape(c) for c in chunks) + r"(?!\w)"
    return "orthography" if chunks and re.search(pattern, text.casefold()) else "lexical_or_missing"


def samples(values) -> dict:
    values = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))

    def quantile(fraction):
        if not values:
            return None
        rank = (len(values) - 1) * fraction
        lo = math.floor(rank)
        hi = math.ceil(rank)
        return values[lo] * (hi - rank) + values[hi] * (rank - lo) if hi != lo else values[lo]

    return {"n": len(values), "p50": quantile(0.5), "p95": quantile(0.95)}


class Reader:
    def __init__(self):
        self.fingerprints = {}

    def read(self, path: Path) -> bytes:
        path = Path(path)
        before = path.stat()
        blob = path.read_bytes()
        after = path.stat()
        previous = self.fingerprints.get(str(path), {})
        current_hash = hashlib.sha256(blob).hexdigest()
        self.fingerprints[str(path)] = {
            "sha256": current_hash,
            "first_sha256": previous.get("first_sha256", current_hash),
            "stable_across_reads": previous.get("stable_across_reads", True)
            and current_hash == previous.get("sha256", current_hash),
            "bytes": len(blob),
            "mtime_ns": after.st_mtime_ns,
            "stable_during_read": (before.st_mtime_ns, before.st_size)
            == (after.st_mtime_ns, after.st_size),
        }
        return blob

    def json(self, path: Path):
        return json.loads(self.read(path).decode("utf-8-sig"))

    def rows(self, path: Path, *, allow_partial_tail: bool = False):
        content = self.read(path).decode("utf-8-sig")
        lines = content.splitlines()
        rows = []
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                if not allow_partial_tail or index != len(lines) - 1 or content.endswith("\n"):
                    raise
                self.fingerprints[str(Path(path))]["truncated_tail_lines"] = 1
        return rows


def sum_scores(scored: list[dict]) -> dict:
    return {k: sum(row[k] for row in scored) for k in (*COUNTS, "lexical_hits")}


def audit_baseline(reader: Reader, path: Path) -> list[dict]:
    data = reader.json(path)
    result = []
    for group in data["results"]:
        rows = reader.rows(Path(group["records"]))
        successful = [r for r in rows if r.get("status") == "ok"]
        scored, mismatches, inventories = [], Counter(), 0
        for row in successful:
            inventory = row.get("context_terms")
            current = score(
                row["reference"], row["hypothesis"], row["target_terms"], inventory or []
            )
            inventories += inventory is not None
            for key in COUNTS:
                if key == "term_fa" and inventory is None:
                    current[key] = row["metrics"][key]
                    continue
                if current[key] != row["metrics"][key]:
                    mismatches[key] += 1
            scored.append(current)
        totals = sum_scores(scored)
        summary = group["summary"]
        summary_mismatch = {}
        for actual, saved in {
            "term_fa": "term_fa_count",
            **{k: k for k in COUNTS if k != "term_fa"},
        }.items():
            if totals[actual] != summary[saved]:
                summary_mismatch[actual] = {"recomputed": totals[actual], "saved": summary[saved]}
        fresh = [r.get("fresh_end_to_end_ms") for r in successful]
        # R includes every current wall in a mixed run, including fresh rows.
        replay = [r.get("timings_ms", {}).get("pipeline_wall") for r in successful]
        if not any(r.get("cache_replay") for r in successful):
            replay = []
        result.append(
            {
                "run": path.parent.name,
                "dataset": group["dataset"],
                "variant": group["variant"],
                "state": data["status"],
                "attempted": len(rows),
                "successful": len(successful),
                "failed": len(rows) - len(successful),
                "attempted_targets": sum(len(set(r["target_terms"])) for r in rows),
                **totals,
                "inventory_rows": inventories,
                "saved_metric_mismatches": dict(mismatches),
                "summary_mismatches": summary_mismatch,
                "fresh_ms": samples(fresh),
                "replay_ms": samples(replay),
                "splits": dict(Counter(r.get("split") for r in rows)),
                "engines": dict(Counter(r.get("base_transcript", {}).get("engine") for r in rows)),
                "config": data.get("metadata", {}).get("config"),
                "git_commit": data.get("metadata", {}).get("git_commit"),
                "selection": [
                    {k: v for k, v in selection.items() if k != "selected_ids"}
                    for selection in data.get("plan", {}).get("datasets", [])
                ],
            }
        )
    return result


def audit_unlisted_partial(reader: Reader, path: Path) -> list[dict]:
    """Preserve raw rows omitted when a producer stops before summary publication."""
    data = reader.json(path)
    represented = {Path(g["records"]).resolve() for g in data["results"]}
    planned = {g["dataset"]: g["selected_count"] for g in data["plan"]["datasets"]}
    result = []
    for rows_path in sorted(path.parent.glob("*--*.jsonl")):
        if rows_path.resolve() in represented:
            continue
        rows = reader.rows(rows_path, allow_partial_tail=True)
        successful = [r for r in rows if r.get("status") == "ok"]
        scored = []
        for row in successful:
            metric = score(
                row["reference"],
                row["hypothesis"],
                row["target_terms"],
                row.get("context_terms", []),
            )
            if "context_terms" not in row:
                metric["term_fa"] = row["metrics"]["term_fa"]
            scored.append(metric)
        dataset, variant = rows_path.stem.split("--", 1)
        result.append(
            {
                "source": str(rows_path),
                "run": path.parent.name,
                "state": data["status"],
                "dataset": dataset,
                "variant": variant,
                "retained_rows": len(rows),
                "successful": len(successful),
                "failed": len(rows) - len(successful),
                "planned_rows": planned.get(dataset),
                "pending_rows": planned[dataset] - len(rows) if dataset in planned else None,
                "attempted_targets": sum(len(set(r["target_terms"])) for r in rows),
                "quality_measured": bool(successful),
                **sum_scores(scored),
                "fresh_ms": samples(r.get("fresh_end_to_end_ms") for r in successful),
                "inventory_rows": sum("context_terms" in r for r in successful),
                "scope": "Partial raw rows; absent cohort outcomes are unmeasured",
            }
        )
    return result


def audit_headline(reader: Reader, root: Path) -> dict:
    path = root / "fusion-acoustic/coding-heldout171-frozen-v2.json"
    data = reader.json(path)
    snapshot = Path(data["provenance"]["snapshot"])
    source = {r["id"]: r for r in reader.rows(snapshot / "source.jsonl")}
    manifests = {r["id"]: r for r in reader.rows(snapshot / "manifest.jsonl")}
    context_dir = Path(data["context_catalog"]["directory"])
    contexts = {
        cid: [t["text"] for t in reader.json(context_dir / f"{cid}.json")["terms"]]
        for cid in {r["context_id"] for r in manifests.values()}
    }
    aggregates, mismatches, maps = {}, Counter(), {}
    for method, rows in (
        ("asr", data["predictions"]),
        ("phones", data["predictions"]),
        ("no_phones", data["no_phone_predictions"]),
    ):
        scored = []
        maps[method] = {}
        for row in rows:
            manifest = manifests[row["id"]]
            hypothesis = source[row["id"]]["hypothesis"] if method == "asr" else row["text"]
            metric = score(
                manifest["text"],
                hypothesis,
                manifest["target_terms"],
                contexts[manifest["context_id"]],
            )
            scored.append(metric)
            maps[method][row["id"]] = (hypothesis, metric)
            saved = source[row["id"]]["metrics"] if method == "asr" else row["metrics"]
            for key in COUNTS:
                mismatches[key] += metric[key] != saved[key]
        aggregates[method] = {"n": len(rows), **sum_scores(scored)}
    new_fa = retained_fa = removed_fa = 0
    gains, lost_targets = Counter(), 0
    for identity, (_, final) in maps["phones"].items():
        base = maps["asr"][identity][1]
        new_fa += len(final["false_terms"] - base["false_terms"])
        retained_fa += len(final["false_terms"] & base["false_terms"])
        removed_fa += len(base["false_terms"] - final["false_terms"])
        original_text, final_text = maps["asr"][identity][0], maps["phones"][identity][0]
        for target in set(manifests[identity]["target_terms"]):
            if not contains(original_text, target) and contains(final_text, target):
                gains[missing_target_kind(original_text, target)] += 1
            lost_targets += contains(original_text, target) and not contains(final_text, target)
    hash_checks = {}
    for key, expected in data["context_catalog"]["context_sha256"].items():
        p = context_dir / f"{key}.json"
        reader.read(p)
        hash_checks[key] = reader.fingerprints[str(p)]["sha256"] == expected
    freeze_checks = {}
    for filename, key in (
        ("frozen-coding-dev-v1.json", "numeric_freeze_sha256"),
        ("frozen-coding-dev-v2.json", "frozen_sha256"),
    ):
        p = root / "fusion-acoustic" / filename
        reader.read(p)
        freeze_checks[key] = reader.fingerprints[str(p)]["sha256"] == data[key]
    return {
        "aggregates": aggregates,
        "metric_mismatches": dict(mismatches),
        "phone_dependent_rows": sum(
            maps["phones"][k][0] != maps["no_phones"][k][0] for k in maps["phones"]
        ),
        "acoustic_accepted_spans": sum(r["acoustic_accepted_spans"] for r in data["predictions"]),
        "new_fa": new_fa,
        "retained_fa": retained_fa,
        "removed_fa": removed_fa,
        "gained_target_types": dict(gains),
        "lost_targets": lost_targets,
        "context_hash_matches": hash_checks,
        "freeze_hash_matches": freeze_checks,
        "accepted_decision_sources": dict(
            Counter(
                d["source"] for r in data["predictions"] for d in r["decisions"] if d["accepted"]
            )
        ),
        "numeric_freeze": data["numeric_freeze_sha256"],
        "catalog_freeze": data["frozen_sha256"],
        "freeze_time": data["frozen_at_utc"],
        "catalog_release": data["release_at_utc"],
        "limits": "171 synthetic positives only; standin context; no negative insertion estimate",
    }


def audit_transport(reader: Reader, root: Path) -> dict:
    data = reader.json(root / "context-transport/transport-audit-final.json")
    manifest_path = Path(data["inputs"]["source"]) / "manifest.jsonl"
    rows = reader.rows(manifest_path)
    result = {}
    for view, contexts in data["hint_transport"].items():
        result[view] = {}
        for cap in ("top16", "top64"):
            counts = {}
            for scope, key in (
                ("requested", "requested_terms"),
                ("transported", "fully_transported_terms"),
            ):
                counts[scope] = sum(
                    t in contexts[r["context_id"]][cap][key]
                    for r in rows
                    for t in r["target_terms"]
                )
            counts["denominator"] = sum(len(r["target_terms"]) for r in rows)
            counts["payload_preserved_repos"] = sum(
                c[cap]["native"]["native_payload_preserved"] for c in contexts.values()
            )
            result[view][cap] = counts
    result["manifest_hash_match"] = (
        reader.fingerprints[str(manifest_path)]["sha256"] == data["inputs"]["manifest_sha256"]
    )
    coverage = {}
    for view, directory in (
        ("standin", data["inputs"]["source"]),
        ("production", data["inputs"]["production_view"]),
    ):
        inventories = {
            cid: {
                t["text"]
                for t in reader.json(Path(directory) / "contexts" / f"{cid}.json")["terms"]
            }
            for cid in {r["context_id"] for r in rows}
        }
        coverage[view] = {
            "inventory_counts": sorted({len(v) for v in inventories.values()}),
            "covered_targets": sum(
                t in inventories[r["context_id"]] for r in rows for t in r["target_terms"]
            ),
            "missing_target_rows": sum(
                any(t not in inventories[r["context_id"]] for t in r["target_terms"]) for r in rows
            ),
            "rows": len(rows),
            "targets": sum(len(r["target_terms"]) for r in rows),
        }
    result["collector_coverage"] = coverage
    return result


def audit_http(reader: Reader, root: Path) -> dict:
    result = {}
    for engine in ("whisper", "parakeet"):
        data = reader.json(root / f"warm-http/{engine}-warm.json")
        rows = data["records"]
        steady = [r for r in rows if not r["first_model_use"]]
        wall = lambda selected: samples(r["wall_ms"] for r in selected)
        complete = lambda selected: samples(r["wall_ms"] + r["precollect_ms"] for r in selected)
        totals = {k: sum(r["metrics"][k] for r in rows) for k in COUNTS}
        result[engine] = {
            "status": data["status"],
            "successful": len(rows),
            "quality_measured": bool(rows),
            "quality": totals,
            "all_http_ms": wall(rows),
            "steady_http_ms": wall(steady),
            "all_with_precollection_ms": complete(rows),
            "steady_with_precollection_ms": complete(steady),
            "first_model_ms": [r["wall_ms"] for r in rows if r["first_model_use"]],
            "steady_under_1500": sum(r["wall_ms"] < 1500 for r in steady),
            "fusion_changed_rows": sum(
                r["result"]["text"] != r["result"]["rich"]["base"]["text"] for r in rows
            ),
            "shutdown": data.get("shutdown"),
        }
    return result


def compare_rows(base: list[dict], final: list[dict]) -> dict:
    originals = {r["id"]: r for r in base}
    new = retained = removed = available = conditional = 0
    identities_match = True
    for row in final:
        original = originals[row["id"]]
        inventory = row["context_terms"]
        after = score(row["reference"], row["hypothesis"], row["target_terms"], inventory)
        before = score(
            original["reference"], original["hypothesis"], original["target_terms"], inventory
        )
        new += len(after["false_terms"] - before["false_terms"])
        retained += len(after["false_terms"] & before["false_terms"])
        removed += len(before["false_terms"] - after["false_terms"])
        available += sum(t in inventory for t in set(row["target_terms"]))
        conditional += sum(
            t in inventory and contains(row["hypothesis"], t) for t in set(row["target_terms"])
        )
        identities_match &= all(
            row.get(k) == original.get(k)
            for k in ("reference", "target_terms", "context_sha256", "audio_sha256")
        )
    return {
        "n": len(final),
        "unique_ids": len({r["id"] for r in final}),
        "full_id_set_matches_base": {r["id"] for r in final} == set(originals),
        "paired_identities_match": identities_match,
        "new_fa": new,
        "retained_fa": retained,
        "removed_fa": removed,
        "available_targets": available,
        "conditional_hits": conditional,
    }


def audit_pairs(reader: Reader, root: Path) -> dict:
    result = {"heldout": []}
    quality = root / "baselines-real/paired-heldout171-whisper-quality"
    for dataset in ("synth-coding", "synth-coding-production"):
        base = reader.rows(quality / f"{dataset}--plain.jsonl")
        for directory, methods in (
            (quality, ("aliases", "fusion")),
            (root / "baselines-real/paired-heldout171-whisper-hints", ("hints",)),
            (root / "baselines-real/paired-heldout171-whisper-cumulative", ("aliases", "fusion")),
        ):
            for method in methods:
                rows = reader.rows(directory / f"{dataset}--{method}.jsonl")
                result["heldout"].append(
                    {
                        "dataset": dataset,
                        "method": method,
                        "run": directory.name,
                        **compare_rows(base, rows),
                    }
                )
    original_run = root / "baselines-real/paired-dev-whisper-gpu-asr"
    completion = root / "baselines-real/production-dev-whisper-hints-completion"
    base = reader.rows(original_run / "synth-coding-production--plain.jsonl")
    first = reader.rows(original_run / "synth-coding-production--hints.jsonl")
    second = reader.rows(completion / "synth-coding-production--hints.jsonl")
    combined = first + second
    metadata = [reader.json(p / "report.json")["metadata"] for p in (original_run, completion)]
    asr_sources = [
        {k: v for k, v in m["component_source_sha256"].items() if "asr" in k} for m in metadata
    ]
    scored = [
        score(r["reference"], r["hypothesis"], r["target_terms"], r["context_terms"])
        for r in combined
    ]
    result["production_dev_hints"] = {
        **compare_rows(base, combined),
        **sum_scores(scored),
        "batch_rows": [len(first), len(second)],
        "full_config_matches": metadata[0]["config"] == metadata[1]["config"],
        "asr_config_matches": all(
            metadata[0]["config"].get(k) == metadata[1]["config"].get(k)
            for k in (
                "engine",
                "device",
                "model",
                "seed",
                "compute_type",
                "beam_size",
                "cpu_threads",
                "asr_options",
            )
        ),
        "inactive_config_differences": [
            k
            for k in metadata[0]["config"]
            if metadata[0]["config"][k] != metadata[1]["config"].get(k)
        ],
        "asr_source_matches": asr_sources[0] == asr_sources[1],
        "packages_match": metadata[0]["packages"] == metadata[1]["packages"],
        "fresh_ms": samples(r.get("fresh_end_to_end_ms") for r in combined),
    }
    return result


def audit_decoders(reader: Reader, root: Path) -> list[dict]:
    names = [
        "pilot-phone-dev-final.json",
        "pilot-phone-test-final.json",
        "controls-context-test-final.json",
        "controls-phone-dev-canonical.json",
        "controls-phone-test-canonical.json",
        "trie-dev.json",
        "trie-test.json",
    ]
    paths = [
        *(root / "decoder-real" / n for n in names),
        root / "decoder-controls/controls-dev-r8-r9-llm-app.json",
        root / "decoder-controls/controls-test-r8-r9-llm-app.json",
        root / "decoder-controls/matched-dev110-bounded-llm.json",
        root / "decoder-controls/matched-heldout171-llm-app.json",
        root / "decoder-controls/matched-controls69-llm-app.json",
    ]
    result = []
    for path in paths:
        if not path.exists():
            continue
        data = reader.json(path)
        summary = data["summary"].get("all", data["summary"])
        for method, saved in summary.items():
            if not isinstance(saved, dict) or "word_errors" not in saved:
                continue
            selected = [(r, r[method]) for r in data["rows"] if method in r]
            scored = [
                score(r["reference"], stage["text"], r["target_terms"], r["context_terms"])
                for r, stage in selected
            ]
            totals = sum_scores(scored)
            mismatches = {
                key: {"saved": saved[other], "recomputed": totals[key]}
                for key, other in (
                    ("target_hits", "term_hits"),
                    ("target_count", "term_targets"),
                    ("term_fa", "false_terms"),
                    ("word_errors", "word_errors"),
                    ("reference_words", "reference_words"),
                )
                if saved[other] != totals[key]
            }
            calls = {
                event["key"]: event.get("historical_network_ms", event.get("network_ms"))
                for _, stage in selected
                for event in stage.get("chat_events", [])
                if event.get("key")
                and event.get("historical_network_ms", event.get("network_ms")) is not None
            }
            result.append(
                {
                    "source": str(path),
                    "method": method,
                    "n": len(selected),
                    **totals,
                    "summary_mismatches": mismatches,
                    "stage_ms": samples(stage.get("latency_ms") for _, stage in selected),
                    "historical_network_ms": samples(calls.values()),
                    "split": data.get("split"),
                    "state": data.get("state"),
                    "model": data.get("model"),
                    "frozen_sha256": data.get("frozen_sha256"),
                    "limits": "Saved source outputs; legacy/exposed cohorts remain development diagnostics",
                }
            )
    return result


def canonical_hash(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def audit_matched(reader: Reader, root: Path) -> dict:
    directory = root / "decoder-controls"
    frozen_path = directory / "matched-frozen-dev110.json"
    frozen = reader.json(frozen_path)
    result = {"frozen_at": frozen["frozen_at_utc"], "config": frozen["config"], "cohorts": []}
    for name in (
        "matched-dev110-bounded-llm.json",
        "matched-heldout171-llm-app.json",
        "matched-controls69-llm-app.json",
    ):
        path = directory / name
        data = reader.json(path)
        inventory_matches = cache_matches = app_matches = 0
        changed = phone_extra_hits = no_phone_extra_hits = 0
        delta_sets = {"phone_vs_aliases": Counter(), "phone_vs_no_phone": Counter()}
        for row in data["rows"]:
            digest = canonical_hash(row["common_inventory"])
            inventory_matches += all(
                row[m]["common_inventory_sha256"] == digest
                for m in ("common_no_phone_llm", "common_phone_llm")
            )
            app_matches += all(
                row[m]["text"] == row["app_" + m]["text"]
                for m in ("common_no_phone_llm", "common_phone_llm")
            )
            for stage, provenance in row["input_provenance"].items():
                cache_path = Path(provenance["path"])
                cache = reader.json(cache_path)
                inputs = cache["key_inputs"]
                cache_matches += (
                    reader.fingerprints[str(cache_path)]["sha256"] == provenance["sha256"]
                    and canonical_hash(inputs) == cache_path.stem
                    and canonical_hash(cache["result"]) == cache["payload_sha256"]
                    and inputs["stage"] == stage
                    and inputs["context"] is None
                    and inputs["audio_sha256"] == row["audio_sha256"]
                )
            scores = {
                m: score(
                    row["reference"], row[m]["text"], row["target_terms"], row["context_terms"]
                )
                for m in ("aliases", "common_no_phone_llm", "common_phone_llm")
            }
            changed += row["common_no_phone_llm"]["text"] != row["common_phone_llm"]["text"]
            phone_extra_hits += max(
                0,
                scores["common_phone_llm"]["target_hits"]
                - scores["common_no_phone_llm"]["target_hits"],
            )
            no_phone_extra_hits += max(
                0,
                scores["common_no_phone_llm"]["target_hits"]
                - scores["common_phone_llm"]["target_hits"],
            )
            for label, before in (
                ("phone_vs_aliases", "aliases"),
                ("phone_vs_no_phone", "common_no_phone_llm"),
            ):
                left, right = (
                    scores[before]["false_terms"],
                    scores["common_phone_llm"]["false_terms"],
                )
                delta_sets[label].update(
                    {
                        "new": len(right - left),
                        "retained": len(right & left),
                        "removed": len(left - right),
                    }
                )
        replay_rows = replay_methods = None
        if "dev110" not in name:
            replay_path = directory / name.replace("-llm-app", "-offline-reproduction")
            replay = reader.json(replay_path)
            original = {r["id"]: r for r in data["rows"]}
            methods = (
                "baseline",
                "aliases",
                "common_no_phone_llm",
                "common_phone_llm",
                "app_common_no_phone_llm",
                "app_common_phone_llm",
            )
            replay_rows = sum(
                all(r[m]["text"] == original[r["id"]][m]["text"] for m in methods)
                for r in replay["rows"]
            )
            replay_methods = len(methods)
        result["cohorts"].append(
            {
                "source": str(path),
                "rows": len(data["rows"]),
                "common_inventory_matches": inventory_matches,
                "acoustic_cache_matches": cache_matches,
                "app_matches": app_matches,
                "route_changed_rows": changed,
                "phone_unique_extra_hits": phone_extra_hits,
                "no_phone_unique_extra_hits": no_phone_extra_hits,
                "false_term_sets": {k: dict(v) for k, v in delta_sets.items()},
                "replay_rows_exact": replay_rows,
                "replay_methods": replay_methods,
                "dev_id_overlap": len(set(frozen["dev_ids"]) & {r["id"] for r in data["rows"]})
                if data["split"] == "test"
                else None,
                "frozen_hash_matches": reader.fingerprints[str(frozen_path)]["sha256"]
                == data["frozen_sha256"],
                "state": data["state"],
                "failures": len(data["failures"]),
            }
        )
    return result


def audit_fusion(reader: Reader, root: Path) -> list[dict]:
    result = []
    for path in sorted((root / "fusion-acoustic").glob("*.json")):
        data = reader.json(path)
        if "predictions" not in data or "groups" not in data:
            continue
        references, source = {}, {}
        for key in ("provenance", "controls_provenance"):
            provenance = data.get(key) or {}
            if provenance.get("snapshot"):
                snapshot = Path(provenance["snapshot"])
                references.update({r["id"]: r for r in reader.rows(snapshot / "manifest.jsonl")})
                source.update({r["id"]: r for r in reader.rows(snapshot / "source.jsonl")})
        for method, rows in (
            ("asr", data["predictions"]),
            ("phones", data["predictions"]),
            ("no_phones", data["no_phone_predictions"]),
        ):
            scores, mismatch = [], 0
            for row in rows:
                reference, original = references[row["id"]], source[row["id"]]
                text = original["hypothesis"] if method == "asr" else row["text"]
                metric = score(
                    reference["text"], text, reference["target_terms"], original["context_terms"]
                )
                saved = original["metrics"] if method == "asr" else row["metrics"]
                mismatch += any(metric[k] != saved[k] for k in COUNTS)
                scores.append(metric)
            result.append(
                {
                    "source": str(path),
                    "method": method,
                    "n": len(scores),
                    **sum_scores(scores),
                    "metric_mismatches": mismatch,
                    "phase": data["phase"],
                    "protocol": data.get("protocol"),
                    "frozen_sha256": data.get("frozen_sha256"),
                    "timing": "Per-row timing absent; offline cached comparison only",
                }
            )
    return result


def audit_human(reader: Reader, root: Path) -> dict:
    directory = root / "public-human/full-cache-audit-v3"
    report = reader.json(directory / "report.json")
    plan = reader.json(directory / "plan.json")
    scored = reader.rows(directory / "scored.jsonl")
    planned = {(r["dataset"], r["id"]): r for r in plan["rows"]}
    grouped = defaultdict(list)
    mismatch = Counter()
    cache_hash_matches = 0
    payload_matches = key_matches = text_matches = 0
    for row in scored:
        selection = planned[row["dataset"], row["id"]]
        inventory = [t["text"] for t in selection["context"]["terms"]]
        cache_path = Path(row["cache_path"])
        cache = reader.json(cache_path)
        cache_hash_matches += (
            reader.fingerprints[str(cache_path)]["sha256"] == row["cache_file_sha256"]
        )
        canonical = lambda value: hashlib.sha256(
            json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
        ).hexdigest()
        payload_matches += (
            canonical(cache["result"]) == cache["payload_sha256"] == row["payload_sha256"]
        )
        key_matches += canonical(cache["key_inputs"]) == row["cache_key"]
        text_matches += (
            cache["result"]["text"] == row["source_text"] == row["variants"]["plain"]["text"]
        )
        for method, variant in row["variants"].items():
            strict = score(row["reference"], variant["text"], row["target_terms"], inventory)
            lexical = score(
                row["reference"].casefold(),
                variant["text"].casefold(),
                [t.casefold() for t in row["target_terms"]],
                [t.casefold() for t in inventory],
            )
            for style, current in (("strict", strict), ("lexical_casefold", lexical)):
                saved = variant["metrics"][style]
                mismatch[style] += any(current[k] != saved[k] for k in COUNTS)
            grouped[row["dataset"], method].append((strict, lexical, row))
    groups = []
    for (dataset, method), values in grouped.items():
        strict = sum_scores([v[0] for v in values])
        lexical = sum_scores([v[1] for v in values])
        groups.append(
            {
                "dataset": dataset,
                "method": method,
                "n": len(values),
                "strict": strict,
                "lexical": lexical,
                "historical_asr_ms": samples(v[2]["source_asr_s"] * 1000 for v in values),
                "paired_replay_ms": samples(v[2]["record_wall_s"] * 1000 for v in values),
            }
        )
    marker = reader.json(root / "public-human/READY_PUBLIC_HUMAN_FULL.json")
    return {
        "execution": report["execution"],
        "groups": groups,
        "metric_mismatches": dict(mismatch),
        "cache_hash_matches": cache_hash_matches,
        "cache_rows": len(scored),
        "payload_hash_matches": payload_matches,
        "key_hash_matches": key_matches,
        "cached_plain_text_matches": text_matches,
        "report_hash_matches_marker": reader.fingerprints[str(directory / "report.json")]["sha256"]
        == marker["report_sha256"],
        "plan_hash_matches_report": reader.fingerprints[str(directory / "plan.json")]["sha256"]
        == report["plan_sha256"],
        "scored_hash_matches_report": reader.fingerprints[str(directory / "scored.jsonl")]["sha256"]
        == report["scored_sha256"],
        "paired_text_changes": sum(
            r["variants"]["plain"]["text"] != r["variants"]["aliases"]["text"] for r in scored
        ),
        "settings_cache_mode": report["settings"]["cache_mode"],
        "limit": "Verified saved cache arithmetic/payload bytes, not fresh independent acoustic trials",
    }


def audit_performance(reader: Reader, root: Path) -> list[dict]:
    groups = []
    for path in sorted((root / "performance-gpu").glob("*-dev12.json")):
        data = reader.json(path)
        by_phase = defaultdict(list)
        for row in data.get("records", []):
            by_phase[row["phase"], row["context_mode"]].append(row)
        for (phase, context), rows in by_phase.items():
            totals = {k: sum(r["quality"][k] for r in rows) for k in COUNTS}
            groups.append(
                {
                    "source": path.name,
                    "status": data["status"],
                    "phase": phase,
                    "context": context,
                    "n": len(rows),
                    **totals,
                    "request_ms": samples(r["wall_ms"] for r in rows),
                    "request_with_preparation_ms": samples(
                        r["wall_ms"] + r["context_preparation_ms"]
                        for r in rows
                        if r.get("context_preparation_ms") is not None
                    ),
                    "under_1500": sum(r["wall_ms"] < 1500 for r in rows),
                    "session_load_ms": data.get("model_session_load_ms"),
                }
            )
    return groups


def audit_resolvers(reader: Reader, root: Path) -> list[dict]:
    manifests = reader.rows(root.parent / "datasets/coding-controls/manifest.jsonl")
    references = {r["id"]: r for r in manifests}
    groups = []
    paths = [
        *sorted((root / "resolver-models").glob("*-report.json")),
        *sorted((root / "resolver-controls/v3").glob("*-report.json")),
    ]
    for path in paths:
        data = reader.json(path)
        rows_path = Path(
            data.get(
                "rows_path", str(path.with_name(path.name.replace("-report.json", "-rows.jsonl")))
            )
        )
        rows = reader.rows(rows_path)
        by_method = defaultdict(list)
        for row in rows:
            by_method[row.get("model", "historical-model"), row["method"]].append(row)
        for (model, method), selected in by_method.items():
            scored, mismatch = [], 0
            offered_targets = candidate_targets = 0
            for row in selected:
                reference = references[row["id"]]
                metric = score(
                    reference["text"],
                    row["hypothesis"],
                    reference["target_terms"],
                    data["term_inventory"],
                )
                mismatch += any(metric[k] != row["metrics"][k] for k in COUNTS)
                scored.append(metric)
                if "prompt_data" in row:
                    options = [o for slot in row["prompt_data"]["slots"] for o in slot["options"]]
                    candidate_targets += len(set(reference["target_terms"]))
                    offered_targets += sum(
                        any(o["text"] == target for o in options)
                        for target in set(reference["target_terms"])
                    )
            # Older artifacts predate request IDs; retain their exact request hash.
            # A stage/client latency without a call identity is never imputed.
            identity_key = (
                "ledger_request_id" if path.parent.name == "resolver-models" else "request_sha256"
            )
            calls = {r[identity_key]: r.get("latency_ms") for r in selected if r.get(identity_key)}
            groups.append(
                {
                    "source": str(path),
                    "split": data["split"],
                    "model": model,
                    "method": method,
                    "n": len(selected),
                    **sum_scores(scored),
                    "metric_mismatches": mismatch,
                    "candidate_targets": candidate_targets,
                    "offered_targets": offered_targets,
                    "original_client_ms": samples(calls.values()),
                    "call_identity": identity_key,
                    "statuses": dict(Counter(r.get("status", "no_call") for r in selected)),
                    "rows_match_report_hash": reader.fingerprints[str(rows_path)]["sha256"]
                    == data["rows_sha256"],
                    "complete": data.get("complete"),
                    "limits": "Previously exposed controls TEST; saved ASR and candidate-only resolution",
                }
            )
    return groups


def audit_compat(reader: Reader, root: Path) -> list[dict]:
    directory = root / "resolver-compat"
    reference_rows = reader.rows(root.parent / "datasets/coding-controls/manifest.jsonl")
    references = {r["id"]: r for r in reference_rows}
    inventory = reader.json(root / "resolver-models/test-report.json")["term_inventory"]
    result = []
    for split in ("dev", "test"):
        report = reader.json(directory / f"{split}-compat-report.json")
        path = directory / f"{split}-compat-rows.jsonl"
        rows = reader.rows(path)
        reader.read(directory / f"{split}-frames.json")
        grouped = defaultdict(list)
        for row in rows:
            grouped[row["method"]].append(row)
        for method, selected in grouped.items():
            scored = [
                score(
                    references[r["id"]]["text"],
                    r["text"],
                    references[r["id"]]["target_terms"],
                    inventory,
                )
                for r in selected
            ]
            totals = sum_scores(scored)
            result.append(
                {
                    "split": split,
                    "method": method,
                    "n": len(selected),
                    **totals,
                    "metric_mismatches": sum(
                        any(s[k] != r["metrics"][k] for k in COUNTS)
                        for s, r in zip(scored, selected)
                    ),
                    "rows_hash_matches": reader.fingerprints[str(path)]["sha256"]
                    == report["rows_sha256"],
                    "frames_hash_matches": reader.fingerprints[
                        str(directory / f"{split}-frames.json")
                    ]["sha256"]
                    == report["frames_sha256"],
                    "new_cost_usd": sum(r["new_cost_usd"] for r in selected),
                    "new_calls": report["new_calls"],
                    "timing": "Current replay unmeasured; original paid-call timing is separate provenance",
                    "statuses": dict(Counter(r["status"] for r in selected)),
                    "limits": "DEV-derived framing repair on exposed TEST; original frozen schema failures retained",
                }
            )
    return result


def ledger_account(rows: list[dict]) -> dict:
    by_request, by_tag = defaultdict(list), defaultdict(float)
    total = 0.0
    for row in rows:
        value = float(row.get("cost_usd", 0))
        if not math.isfinite(value):
            raise ValueError("non-finite ledger delta")
        total += value
        by_tag[row.get("tag", "untagged")] += value
        by_request[row.get("request_id", "legacy")].append(row)
    unresolved = [
        events
        for identity, events in by_request.items()
        if identity != "legacy"
        and any(r.get("status") == "reserved" for r in events)
        and not any(r.get("status") in ("settled", "rejected") for r in events)
    ]
    return {
        "net_including_reservations_usd": max(0, total),
        "rows": len(rows),
        "settled_actual_usd": sum(
            float(r.get("actual_cost_usd", 0)) for r in rows if r.get("status") == "settled"
        ),
        "unresolved_requests": len(unresolved),
        "unresolved_reserved_usd": sum(float(r.get("cost_usd", 0)) for e in unresolved for r in e),
        "tag_net_usd": dict(by_tag),
        "status_counts": dict(Counter(r.get("status", "legacy") for r in rows)),
    }


def audit_ledger(reader: Reader, root: Path, timeout: float = 1) -> dict:
    try:
        with FileLock(str(root.parent / "locks/spend.lock"), timeout=timeout):
            blob = reader.read(root / "spend.jsonl")
    except Timeout:
        return {"status": "lock_unavailable", "wait_bound_s": timeout, "spend": None}
    return {
        "status": "locked_snapshot",
        "captured_at": datetime.now(UTC).isoformat(),
        **ledger_account(
            [json.loads(l) for l in blob.decode("utf-8-sig").splitlines() if l.strip()]
        ),
        "note": "Independent net-delta accounting; no import/call to llm.spent_usd",
    }


def audit_inventory(reader: Reader, evidence: str, baseline: list[dict]) -> dict:
    hash_results, baseline_results = [], []
    for path, size, expected in re.findall(
        r"\| `([^`]+)` \| (\d+) \| [^|]+ \| `([a-f0-9]{64})` \|", evidence
    ):
        p = Path(path)
        if not p.exists():
            hash_results.append({"path": path, "status": "missing"})
            continue
        if p.stat().st_size > 32_000_000:
            hash_results.append({"path": path, "status": "size_bound_skipped"})
            continue
        reader.read(p)
        fp = reader.fingerprints[str(p)]
        if fp["sha256"] != expected or fp["bytes"] != int(size):
            hash_results.append({"path": path, "status": "changed_since_inventory"})
    for group in baseline:
        key = f"| {group['run']} / {group['dataset']} / {group['variant']} |"
        line = next((line for line in evidence.splitlines() if line.startswith(key)), None)
        if line is None:
            baseline_results.append({"key": key, "status": "missing_row"})
            continue
        expected = [
            f"{group['successful']}/{group['attempted']}; {group['failed']}",
            f"{group['target_hits']}/{group['target_count']}; {group['attempted_targets']}",
            f"{group['word_errors']}/{group['reference_words']}",
        ]
        if any(value not in line for value in expected if not value.startswith("0/0;")):
            baseline_results.append(
                {"key": key, "status": "numerical_difference", "expected": expected}
            )
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        false_count = int(cells[4].split("/")[0])
        if false_count != group["term_fa"]:
            baseline_results.append({"key": key, "status": "false_term_difference"})
        for index, scope in ((6, "fresh_ms"), (7, "replay_ms")):
            match = re.fullmatch(r"([^/]+)/([^;]+); n=(\d+)", cells[index])
            metric = group[scope]
            if match is None:
                baseline_results.append({"key": key, "status": "unparsed_timing", "scope": scope})
                continue
            table_p50, table_p95, count = match.groups()
            differs = int(count) != metric["n"]
            for saved, field in ((table_p50, "p50"), (table_p95, "p95")):
                differs |= (metric[field] is None) != (saved == "unmeasured")
                if metric[field] is not None and saved != "unmeasured":
                    differs |= abs(float(saved) - metric[field]) > 0.015
            if differs:
                baseline_results.append(
                    {
                        "key": key,
                        "status": "timing_difference",
                        "scope": scope,
                        "recomputed": metric,
                        "saved": cells[index],
                    }
                )
    return {"hash_findings": hash_results, "baseline_table_findings": baseline_results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report-worktree", type=Path, default=Path("C:/Users/senni/contextvoice-wt/report-draft")
    )
    parser.add_argument("--root", type=Path, default=Path("D:/contextvoice-data/runs"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(OUTPUT_ROOT.resolve()):
        parser.error(f"output must be under {OUTPUT_ROOT}")
    reader = Reader()
    result = {
        "started_at": datetime.now(UTC).isoformat(),
        "scope": "offline aggregates, no inference",
    }
    report = reader.read(args.report_worktree / "docs/REPORT.md").decode("utf-8-sig")
    evidence = reader.read(args.report_worktree / "docs/results/REPORT_EVIDENCE.md").decode(
        "utf-8-sig"
    )
    result["report_status"] = report.splitlines()[2:5]
    result["baseline"] = []
    result["unlisted_partial"] = []
    for path in sorted((args.root / "baselines-real").glob("*/report.json")):
        if "pytest" in path.parent.name:
            continue
        data = reader.json(path)
        if data.get("kind") == "baseline_run":
            result["baseline"].extend(audit_baseline(reader, path))
            result["unlisted_partial"].extend(audit_unlisted_partial(reader, path))
    result["headline"] = audit_headline(reader, args.root)
    result["transport"] = audit_transport(reader, args.root)
    result["http"] = audit_http(reader, args.root)
    result["human"] = audit_human(reader, args.root)
    result["performance"] = audit_performance(reader, args.root)
    result["resolvers"] = audit_resolvers(reader, args.root)
    result["decoders"] = audit_decoders(reader, args.root)
    result["fusion"] = audit_fusion(reader, args.root)
    result["paired"] = audit_pairs(reader, args.root)
    result["matched"] = audit_matched(reader, args.root)
    result["compat"] = audit_compat(reader, args.root)
    result["ledger"] = audit_ledger(reader, args.root)
    result["inventory"] = audit_inventory(reader, evidence, result["baseline"])
    result["fingerprints"] = reader.fingerprints
    result["finished_at"] = datetime.now(UTC).isoformat()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "groups": len(result["baseline"]),
                "rows": sum(g["successful"] for g in result["baseline"]),
                "headline": result["headline"]["aggregates"],
                "inventory": result["inventory"],
                "ledger": result["ledger"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
