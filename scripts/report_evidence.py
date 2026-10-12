"""Read-only local report inventory. No model, audio, network or inference calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

RUN_NAMES = (
    "baselines-real",
    "fusion-acoustic",
    "fusion-calibration",
    "decoder-real",
    "decoder-controls",
    "resolver-controls",
    "resolver-models",
    "resolver-compat",
    "context-ablation",
    "runtime-install",
    "performance-gpu",
    "warm-http",
    "context-transport",
    "error-analysis",
    "public-human",
    "data-controls",
    "release-audit",
    "review-web-console",
    "web-console",
    "trie-turbo",
    "review-closure",
    "final-app-fixes",
    "review-matched-decoder",
    "provenance-portability",
    "config-portability",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fmt(value, digits: int = 2) -> str:
    return "unmeasured" if value is None else f"{value:.{digits}f}"


def timing(value: dict) -> str:
    return f"{fmt(value.get('p50'))}/{fmt(value.get('p95'))}; n={value.get('count', 0)}"


def samples(values) -> dict:
    ordered = sorted(float(x) for x in values if x is not None and math.isfinite(float(x)))

    def percentile(fraction):
        if not ordered:
            return None
        rank = (len(ordered) - 1) * fraction
        lo = int(rank)
        hi = min(lo + 1, len(ordered) - 1)
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)

    return {"count": len(ordered), "p50": percentile(0.5), "p95": percentile(0.95)}


def supplemental(root: Path, historical_root: Path | None = None) -> tuple[list[str], list[dict]]:
    """Use final source reports; preserve historical/replay scope and unique calls."""
    lines = [
        "",
        "## Decoder, resolver and performance measurements",
        "",
        "All rows below are local artifact extraction. Historical stage (H), replay stage (R), and original client call (C) scopes never imply fresh E2E. Linear-interpolated p50/p95 are calculated only from saved measured samples; no missing sample is filled. Decoder original calls are deduplicated by exact request key; pipeline-row n can differ from call n. Source metadata/configs and hashes are retained in the D: snapshot. Final acoustic grids can have no recorded per-row latency, explicitly unmeasured.",
        "",
        "| Source / pipeline | N | TermAcc | FA total/per utterance | Micro WER | Recorded/replay stage p50/p95; n | Original call p50/p95; n |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    sources = []
    union_paths = sorted((root / "report-draft").glob("paired-audit-*.json"))
    if union_paths:
        union_path = union_paths[-1]
        union_audit = read_json(union_path)
        union = union_audit.get("production_dev_hints", {})
        valid = all(
            union.get(key)
            for key in (
                "full_id_set_matches_plain",
                "context_matches_plain",
                "asr_config_same",
                "asr_source_same",
                "packages_same",
            )
        )
        valid = valid and all(
            Path(source["path"]).exists() and digest(Path(source["path"])) == source["sha256"]
            for source in union.get("sources", [])
        )
        if valid and union.get("fresh_pipeline_latency_ms"):
            total = union["totals"]
            sources.append(
                {
                    "path": union_path.as_posix(),
                    "sha256": digest(union_path),
                    "metadata": union_audit,
                }
            )
            lines.append(
                f"| Reconciled production DEV hints16 (128+292; exact config/source/dependency/context and full ID union audit) | {union['n']} | {total['target_hits']}/{total['target_count']} | {total['term_fa']}/{total['term_fa'] / union['n']:.4f} | {total['word_errors']}/{total['reference_words']} | F pooled individual requests {timing(union['fresh_pipeline_latency_ms'])} | no LLM |"
            )
    control_path = root / "data-controls/whisper-tiny-cpu/paired-report.json"
    if control_path.exists():
        control = read_json(control_path)
        sources.append(
            {
                "path": control_path.as_posix(),
                "sha256": digest(control_path),
                "metadata": {k: v for k, v in control.items() if k != "utterances"},
            }
        )
        for split in ("all", "dev", "test"):
            for variant in ("none", "unrelated", "project", "homophones"):
                selected = [
                    row
                    for row in control["utterances"]
                    if row["ablation"] == variant and (split == "all" or row["split"] == split)
                ]
                ids = {row["id"] for row in selected}
                metrics = [row["metrics"] for row in selected]
                errors = sum(metric["word_errors"] for metric in metrics)
                words = sum(metric["reference_words"] for metric in metrics)
                hits = sum(metric["target_hits"] for metric in metrics)
                targets = sum(metric["target_count"] for metric in metrics)
                fa = sum(metric["term_fa"] for metric in metrics)
                durations = samples(
                    row["latency_s"] * 1000
                    for row in control["baseline"]["timings"]
                    if row["ablation"] == variant and row["id"] in ids
                )
                if selected:
                    lines.append(
                        f"| tiny.en original controls clean {split} / {variant} | {len(selected)} | {hits}/{targets} | {fa}/{fa / len(selected):.4f} | {errors}/{words} | H ASR {timing(durations)} | E2E unmeasured |"
                    )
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
        *(root / "decoder-real" / name for name in names),
        root / "decoder-controls/controls-dev-r8-r9-llm-app.json",
        root / "decoder-controls/controls-test-r8-r9-llm-app.json",
        root / "decoder-controls/matched-dev110-bounded-llm.json",
        root / "decoder-controls/matched-heldout171-llm-app.json",
        root / "decoder-controls/matched-controls69-llm-app.json",
    ]
    for path in paths:
        if not path.exists():
            continue
        data = read_json(path)
        summary = data.get("summary", {})
        summary = summary.get("all", summary)
        rows = data.get("rows", [])
        sources.append(
            {
                "path": path.as_posix(),
                "sha256": digest(path),
                "metadata": {k: v for k, v in data.items() if k != "rows"},
            }
        )
        for method, metric in summary.items():
            if not isinstance(metric, dict) or "word_errors" not in metric:
                continue
            wall = []
            calls = {}
            for row in rows:
                stage = row.get(method, {})
                if not isinstance(stage, dict):
                    continue
                if stage.get("latency_ms") is not None:
                    wall.append(stage["latency_ms"])
                for event in stage.get("chat_events", []):
                    call_ms = event.get("historical_network_ms")
                    if call_ms is None:
                        call_ms = event.get("network_ms")
                    if call_ms is not None and event.get("key"):
                        calls[event["key"]] = call_ms
            stage_t = samples(wall)
            if stage_t["count"] == 0:
                stage_t["p50"] = metric.get("median_stage_latency_ms")
            scope = "H" if method == "baseline" or path.name.startswith("trie") else "R"
            if path.name.startswith("matched") and method.startswith("common_"):
                scope = "Recorded postprocess (saved acoustics; abstentions/calls included)"
            fa = metric.get("term_fa_per_utterance")
            lines.append(
                f"| {path.parent.name}/{path.name} / {method} | {metric.get('utterances')} | {metric.get('term_hits')}/{metric.get('term_targets')} | {metric.get('false_terms')}/{fmt(fa, 4)} | {metric.get('word_errors')}/{metric.get('reference_words')} | {scope} {timing(stage_t)} | H {timing(samples(calls.values()))} |"
            )
    for path in [
        root / "resolver-controls/v3/dev-report.json",
        root / "resolver-controls/v3/test-report.json",
    ]:
        if not path.exists():
            continue
        data = read_json(path)
        rows = [
            json.loads(line)
            for line in Path(data["rows_path"]).read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        sources.append({"path": path.as_posix(), "sha256": digest(path), "metadata": data})
        for method, metric in data["summary"].items():
            selected = [row for row in rows if row["method"] == method]
            errors = sum(row["metrics"]["word_errors"] for row in selected)
            words = sum(row["metrics"]["reference_words"] for row in selected)
            client = samples(row.get("latency_ms") for row in selected)
            lines.append(
                f"| resolver-controls/v3/{data['split']} / {method} | {len(selected)} | {metric['target_hits']}/{metric['target_count']} | {metric['term_fa_total']}/{metric['term_fa_per_clip']:.4f} | {errors}/{words} | saved ASR; E2E unmeasured | C {timing(client)} |"
            )
    lines.extend(
        [
            "",
            "### Acoustic policy reports",
            "",
            "| Source / cohort / pipeline | N | TermAcc | FA total/per utterance | Micro WER | Latency |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for path in sorted((root / "fusion-acoustic").glob("*.json")):
        data = read_json(path)
        if "groups" not in data:
            continue
        sources.append(
            {
                "path": path.as_posix(),
                "sha256": digest(path),
                "metadata": {
                    k: v
                    for k, v in data.items()
                    if k
                    not in (
                        "predictions",
                        "no_phone_predictions",
                        "trials_dev_only",
                        "record_eligibility",
                    )
                },
            }
        )
        cohorts = {"all": data["groups"]["all"]}
        for cohort in ("coding", "controls"):
            if cohort in data and isinstance(data[cohort], dict):
                group = data[cohort].get("groups", data[cohort])
                if "all" in group:
                    cohorts[cohort] = group["all"]
                elif "asr" in group:
                    cohorts[cohort] = group
        for cohort, methods in cohorts.items():
            for method, metric in methods.items():
                if not isinstance(metric, dict) or "word_errors" not in metric:
                    continue
                lines.append(
                    f"| fusion-acoustic/{path.name} / {cohort} / {method} | {metric['utterances']} | {metric['target_hits']}/{metric['target_count']} | {metric['false_terms']}/{fmt(metric['term_fa_per_utterance'], 4)} | {metric['word_errors']}/{metric['reference_words']} | cached postprocess; fresh E2E unmeasured; per-row timing absent |"
                )
    lines.extend(
        [
            "",
            "### Performance scope",
            "",
            "Cached context below still runs fresh ASR; external context preparation and startup are excluded from request wall unless explicitly stated. Phase names are copied from producer artifacts.",
            "",
            "| Source / phase | N | TermAcc | FA total/per request | Micro WER | Request p50/p95 ms; n | Including external preparation p95 ms |",
            "|---|---:|---:|---:|---:|---|---:|",
        ]
    )
    performance_paths = [
        *sorted((root / "performance-gpu").glob("*-dev12.json")),
        *(sorted(historical_root.glob("tiny*.json")) if historical_root else []),
    ]
    for path in performance_paths:
        data = read_json(path)
        if not data.get("summary"):
            continue
        sources.append(
            {
                "path": path.as_posix(),
                "sha256": digest(path),
                "metadata": {k: v for k, v in data.items() if k != "records"},
            }
        )
        for phase, metric in data["summary"].items():
            phase_name, context = phase.split("/")
            selected = [
                row
                for row in data["records"]
                if row["phase"] == phase_name and row["context_mode"] == context
            ]
            quality = [row["quality"] for row in selected]
            errors = sum(row["word_errors"] for row in quality)
            words = sum(row["reference_words"] for row in quality)
            fa = sum(row["term_fa"] for row in quality)
            lines.append(
                f"| {path.parent.name}/{path.name} / {phase} | {metric['requests']} | {metric['target_hits']}/{metric['target_count']} | {fa}/{metric['term_fa_per_request']:.4f} | {errors}/{words} | {metric['wall_p50_ms']:.2f}/{metric['wall_p95_ms']:.2f}; n={metric['requests']} | {fmt(metric.get('including_preparation_p95_ms'))} |"
            )
    lines.extend(
        [
            "",
            "### Full verified public-human cache audit",
            "",
            "Execution is verified_exact_cache_replay. H ASR is recorded producer time; R paired wall is current measured cache/audit/postprocess shared by plain and aliases. No fresh400 inference or warm startup classification is inferred. Strict and lexical FA are distinct.",
            "",
            "| Dataset / variant | Success/cohort | Strict targets | Lexical targets | Strict FA / lexical FA per row | Micro WER | H ASR p50/p95; n | R paired wall p50/p95; n |",
            "|---|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    human_path = root / "public-human/full-cache-audit-v3/report.json"
    if human_path.exists():
        human = read_json(human_path)
        rows = [
            json.loads(line)
            for line in human_path.with_name("outputs.jsonl")
            .read_text(encoding="utf-8-sig")
            .splitlines()
            if line.strip()
        ]
        sources.append(
            {"path": human_path.as_posix(), "sha256": digest(human_path), "metadata": human}
        )
        for dataset, methods in human["datasets"].items():
            selected = [row for row in rows if row["dataset"] == dataset]
            historical = samples(row["source_asr_s"] * 1000 for row in selected)
            replay = samples(row["record_wall_s"] * 1000 for row in selected)
            for method, metric in methods.items():
                strict, lexical = metric["strict"], metric["lexical_casefold"]
                targets = metric["target_denominator"]
                terms = f"{strict['target_hits']}/{targets}" if targets else "N/A (0 targets)"
                lexical_terms = (
                    f"{lexical['target_hits']}/{targets}" if targets else "N/A (0 targets)"
                )
                lines.append(
                    f"| {dataset} / {method} | {metric['successful']}/{metric['cohort_records']} | {terms} | {lexical_terms} | {strict['false_terms']} / {lexical['false_terms']}/{lexical['fa_per_successful_record']:.5f} | {strict['word_errors']}/{strict['reference_words_successful']} | {timing(historical)} | {timing(replay)} |"
                )
        analysis_path = human_path.with_name("analysis.json")
        if analysis_path.exists():
            analysis = read_json(analysis_path)
            warm = analysis["warm_asr"]
            lines.extend(
                [
                    "",
                    f"Stopped duplicate fresh diagnostic: {analysis['independent_fresh_subset_records']} successful source records (excluded from full audit timing); cold model load {analysis['cold_model_load_s'] * 1000:.2f} ms, n=1; first ASR {analysis['first_call_asr_s'][0] * 1000:.2f} ms, n=1; warm ASR {warm['p50_s'] * 1000:.2f}/{warm['p95_s'] * 1000:.2f} ms, n={warm['count']}; warm RTF {analysis['warm_asr_rtf']:.5f}. Shared CPU load; no full400 fresh latency inference.",
                ]
            )
    lines.extend(
        [
            "",
            "### Frozen exposed model comparison",
            "",
            "These providers see saved lexical candidates and a previously exposed TEST set. Invalid response fallback is preservation, not semantic success. C samples are original client calls with ledger IDs; no-call rows are excluded. Missing TEST reports remain absent, not zero.",
            "",
            "| Split / model / inventory | Rows | Terms | FA total/per row | Micro WER | C p50/p95; n | Statuses |",
            "|---|---:|---:|---:|---:|---|---|",
        ]
    )
    for path in (
        root / "resolver-models/dev-report.json",
        root / "resolver-models/test-report.json",
    ):
        if not path.exists():
            continue
        model_report = read_json(path)
        rows_path = path.with_name(path.name.replace("-report.json", "-rows.jsonl"))
        if not rows_path.exists():
            continue
        model_rows = [
            json.loads(line)
            for line in rows_path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        sources.append({"path": path.as_posix(), "sha256": digest(path), "metadata": model_report})
        for method_key, metric in model_report["summary"].items():
            model, method = method_key.split("|", 1)
            selected = [
                row for row in model_rows if row["model"] == model and row["method"] == method
            ]
            errors = sum(row["metrics"]["word_errors"] for row in selected)
            words = sum(row["metrics"]["reference_words"] for row in selected)
            calls = {
                row["ledger_request_id"]: row.get("latency_ms")
                for row in selected
                if row.get("ledger_request_id")
            }
            lines.append(
                f"| {model_report['split']} / {model} / {method} | {len(selected)} | {metric['target_hits']}/{metric['target_count']} | {metric['term_fa_total']}/{metric['term_fa_per_clip']:.4f} | {errors}/{words} | {timing(samples(calls.values()))} | {json.dumps(metric['statuses'], sort_keys=True)} |"
            )
    lines.extend(
        [
            "",
            "### Offline Sonnet framing compatibility replay",
            "",
            "DEV-derived framing repair reuses original responses on exposed TEST. New calls/spend are zero. Original paid-call latencies are provenance, not new latency; no current replay timing was recorded. Failed/no-call rows remain in denominators.",
            "",
            "| Split / inventory | Rows | Terms | FA total/per utterance | Micro WER | New latency |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for path in (
        root / "resolver-compat/dev-compat-report.json",
        root / "resolver-compat/test-compat-report.json",
    ):
        if not path.exists():
            continue
        data = read_json(path)
        sources.append({"path": path.as_posix(), "sha256": digest(path), "metadata": data})
        for method, metric in data["summary"].items():
            n = metric["clips"]
            lines.append(
                f"| {data['split']} / {method} | {n} | {metric['target_hits']}/{metric['target_count']} | {metric['term_fa_total']}/{metric['term_fa_total'] / n:.4f} | {metric['word_errors']}/{metric['reference_words']} | unmeasured |"
            )
    lines.extend(
        [
            "",
            "### Actual warm HTTP attempts",
            "",
            "Only retained measured requests contribute. A partial/failed run has no fabricated result for missing requests. First model use is included in all-request wall; steady excludes that first use. Context precollection is measured separately. Current status is copied, and all metadata are fingerprinted.",
            "",
            "| Source / status / context | Recorded success / expected | TermAcc | FA total/per utterance | Micro WER | All HTTP p50/p95; n | Steady HTTP p50/p95; n | Including precollection p95 |",
            "|---|---:|---:|---:|---:|---|---|---:|",
        ]
    )
    for path in sorted((root / "warm-http").glob("*.json")):
        data = read_json(path)
        if "records" not in data or "summary" not in data:
            continue
        sources.append(
            {
                "path": path.as_posix(),
                "sha256": digest(path),
                "metadata": {k: v for k, v in data.items() if k != "records"},
            }
        )
        for context, metric in data["summary"].items():
            selected = [
                row
                for row in data["records"]
                if row.get("context_mode") == context and row.get("status") == 200
            ]
            if not selected:
                lines.append(
                    f"| {path.name} / {data.get('status')} / {context} | 0/{metric.get('expected')} | unmeasured | unmeasured | unmeasured | unmeasured; n=0 | unmeasured; n=0 | unmeasured |"
                )
                continue
            quality = [row["metrics"] for row in selected]
            fa = sum(row["term_fa"] for row in quality)
            all_wall = samples(row.get("wall_ms") for row in selected)
            steady = samples(
                row.get("wall_ms") for row in selected if not row.get("first_model_use")
            )
            steady_prepared = samples(
                row["wall_ms"] + row["precollect_ms"]
                for row in selected
                if not row.get("first_model_use") and row.get("precollect_ms") is not None
            )
            lines.append(
                f"| {path.name} / {data.get('status')} / {context} | {len(selected)}/{metric.get('expected')} | {metric.get('target_hits')}/{metric.get('target_count')} | {fa}/{fa / len(selected):.4f} | {metric.get('word_errors')}/{metric.get('reference_words')} | {timing(all_wall)} | {timing(steady)} | {fmt(metric.get('http_plus_precollection', {}).get('p95_ms'))} |"
            )
            lines.append(
                f"\nSteady {path.name}/{context} including measured precollection: {timing(steady_prepared)}.\n"
            )
    return lines, sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()
    if args.output.drive.upper() != "D:":
        parser.error("inventory JSON output must be on D:")
    root = Path("D:/contextvoice-data/runs")
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    inventory = []
    for base in [*(root / name for name in RUN_NAMES), Path("D:/runs")]:
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            parts = path.relative_to(base).parts
            full_human_audit = (
                base.name == "public-human"
                and len(parts) == 2
                and parts[0] == "full-cache-audit-v3"
            )
            if len(parts) > 3 or (
                not full_human_audit
                and any(
                    any(
                        token in part.lower()
                        for token in ("pytest", "cache", "snapshot", ".phones", "test_", "contexts")
                    )
                    for part in parts[:-1]
                )
            ):
                continue
            if path.is_file() and path.suffix in (".json", ".jsonl", ".md", ".log", ".txt"):
                inventory.append(
                    {
                        "path": path.as_posix(),
                        "sha256": digest(path),
                        "bytes": path.stat().st_size,
                        "modified": datetime.fromtimestamp(path.stat().st_mtime)
                        .astimezone()
                        .isoformat(timespec="seconds"),
                    }
                )
    for path in sorted((root / "report-draft").glob("*audit*.json")):
        inventory.append(
            {
                "path": path.as_posix(),
                "sha256": digest(path),
                "bytes": path.stat().st_size,
                "modified": datetime.fromtimestamp(path.stat().st_mtime)
                .astimezone()
                .isoformat(timespec="seconds"),
            }
        )
    baseline_rows = []
    referenced_logs = set()
    for path in sorted((root / "baselines-real").glob("*/report.json")):
        data = read_json(path)
        if data.get("kind") != "baseline_run":
            continue
        for result in data.get("results", []):
            summary = result["summary"]
            if result.get("records"):
                referenced_logs.add(Path(result["records"]).resolve())
            baseline_rows.append(
                {
                    "run": path.parent.name,
                    "report": path.as_posix(),
                    "report_sha256": digest(path),
                    "status": data.get("status"),
                    "dataset": result["dataset"],
                    "variant": result["variant"],
                    "records": result.get("records"),
                    "summary": summary,
                    "config": data.get("metadata", {}).get("config", {}),
                    "metadata": data.get("metadata", {}),
                    "selection": data.get("plan", {}).get("datasets", []),
                }
            )
    orphan_rows = []
    orphan_lines = [
        "",
        "### Interrupted flushed logs without a checkpointed result",
        "",
        "Counts below come from retained output rows, not requested but unattempted IDs. Failed targets stay in attempted denominators; WER/FA use successful rows only. These are partial runs and cannot establish full-cohort accuracy.",
        "",
        "| Log | Success/logged; failed | Successful terms; attempted targets | FA total/per successful row | Micro WER | Fresh pipeline p50/p95; n |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for path in sorted((root / "baselines-real").glob("*/*.jsonl")):
        if path.resolve() in referenced_logs:
            continue
        raw_rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        if not raw_rows or not all(
            key in raw_rows[0]
            for key in ("reference", "hypothesis", "target_terms", "status", "metrics")
        ):
            continue
        good = [
            row for row in raw_rows if row.get("metrics") is not None and row.get("status") == "ok"
        ]
        metrics = [row["metrics"] for row in good]
        targets = sum(len(set(row["target_terms"])) for row in raw_rows)
        hits = sum(metric["target_hits"] for metric in metrics)
        successful_targets = sum(metric["target_count"] for metric in metrics)
        fa = sum(metric["term_fa"] for metric in metrics)
        words = sum(metric["reference_words"] for metric in metrics)
        errors = sum(metric["word_errors"] for metric in metrics)
        fresh = samples(
            row.get("fresh_end_to_end_ms") for row in good if row.get("cache_replay") is False
        )
        parent_path = path.parent / "report.json"
        parent_report = read_json(parent_path) if parent_path.exists() else {}
        orphan_rows.append(
            {
                "path": path.as_posix(),
                "sha256": digest(path),
                "status": parent_report.get("status"),
                "succeeded": len(good),
                "logged": len(raw_rows),
                "failed": len(raw_rows) - len(good),
                "target_hits": hits,
                "successful_targets": successful_targets,
                "attempted_targets": targets,
                "term_fa": fa,
                "word_errors": errors,
                "reference_words": words,
                "fresh_pipeline_ms": fresh,
                "metadata": parent_report.get("metadata", {}),
                "plan": parent_report.get("plan", {}),
                "owner_stop": parent_report.get("owner_stop"),
            }
        )
        terms = f"{hits}/{successful_targets}" if successful_targets else "N/A (0 targets)"
        orphan_lines.append(
            f"| {path.parent.name}/{path.name} ({parent_report.get('status', 'uncheckpointed')}) | {len(good)}/{len(raw_rows)}; {len(raw_rows) - len(good)} | {terms}; {targets} | {fa}/{fmt(fa / len(good), 4) if good else 'unmeasured'} | {f'{errors}/{words}' if words else 'unmeasured'} | {timing(fresh)} |"
        )
    from filelock import Timeout

    from contextvoice.llm import _LEDGER_LOCK, spent_usd

    try:
        with _LEDGER_LOCK.acquire(timeout=10):
            spend = spent_usd()
            spend_at = datetime.now().astimezone().isoformat(timespec="seconds")
    except Timeout:
        spend = None
        spend_at = None
    extra_lines, extra_sources = supplemental(root, Path("D:/runs/performance-release"))
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    payload = {
        "captured_at": now,
        "snapshot_started_at": started,
        "policy": "read-only local artifacts; $0; no inference/network",
        "authoritative_spent_usd": spend,
        "spend_measured_at": spend_at,
        "inventory": inventory,
        "baselines": baseline_rows,
        "interrupted_logs": orphan_rows,
        "supplemental_sources": extra_sources,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    lines = [
        "# Report evidence inventory",
        "",
        f"Captured **{started} → {now}**. Active sprint; snapshots can change. File reads are sequential, not an atomic multi-file snapshot.",
        "",
        (
            f"Authoritative shared `contextvoice.llm.spent_usd()` = **${spend:.8f}** at {spend_at} (charges plus unresolved reservations); report worker $0."
            if spend is not None
            else "Authoritative spend temporarily unmeasured: ledger lock was unavailable within ten seconds. No unlocked estimate substitutes for spent_usd(); retain the last timestamped authoritative result in REPORT.md. Report worker $0."
        ),
        "",
        f"Full configs, selections, model/dependency/source hashes and file inventory: `{args.output.as_posix()}`.",
        f"Snapshot SHA256: `{digest(args.output)}`. This is a local inventory, not independent execution certification.",
        "",
        "## Baseline measurements",
        "",
        "Every available measured dataset/variant is retained, including partial runs and failures. Rows from different revisions/backends must not be pooled. Hits/count uses successful target occurrences; attempted target count retains failed targets. WER is micro word errors/reference words. FA is total distinct false context terms per utterance, including inherited ASR terms; old rows without full context snapshots cannot prove FA completeness. F = fresh pipeline wall; R = current cached/mixed replay wall. Historical ASR/phone times stay in JSON and are not fresh latency. Milliseconds p50/p95 with actual sample count; no stage medians are summed.",
        "",
        "| Run / dataset / variant | State | Success/attempt; failed | Terms; attempted targets | FA count / per utterance | Micro WER | F p50/p95; n | R p50/p95; n |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for row in baseline_rows:
        s = row["summary"]
        fresh = s.get("fresh_end_to_end_ms", {})
        replay = s.get("pipeline_wall_ms", {}) if s.get("cache_replay_utterances", 0) else {}
        terms = (
            f"{s.get('target_hits')}/{s.get('target_count')}; {s.get('attempted_target_count')}"
            if s.get("target_count")
            else f"N/A (0 targets); {s.get('attempted_target_count')}"
        )
        fa = "unmeasured" if s.get("term_fa") is None else f"{s['term_fa']:.4f}"
        lines.append(
            f"| {row['run']} / {row['dataset']} / {row['variant']} | {row['status']} | {s.get('succeeded')}/{s.get('attempted')}; {s.get('failed')} | {terms} | {s.get('term_fa_count')} / {fa} | {s.get('word_errors')}/{s.get('reference_words')} | {timing(fresh)} | {timing(replay)} |"
        )
    lines.extend(orphan_lines)
    lines.extend(extra_lines)
    lines.extend(
        [
            "",
            "## Artifact fingerprints",
            "",
            "Missing result directories and empty directories establish no measurement. Cache/test artifacts are excluded from this compact index; producer reports preserve their original provenance. Historical `D:/runs` files remain separately named and are not promoted over newer source reports.",
            "",
            "| Artifact | Bytes | Modified | SHA256 |",
            "|---|---:|---|---|",
        ]
    )
    for item in inventory:
        lines.append(
            f"| `{item['path']}` | {item['bytes']} | {item['modified']} | `{item['sha256']}` |"
        )
    args.markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "captured_at": now,
                "files": len(inventory),
                "baseline_measurements": len(baseline_rows),
                "spent_usd": spend,
            }
        )
    )


if __name__ == "__main__":
    main()
