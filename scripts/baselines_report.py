"""Report real runs, separating Hear conditions and matched parent comparisons."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from baselines_harness import summarize, utc_now, write_json


def branch_hit(row: dict, upstream: dict) -> int:
    return int(
        row["status"] == "ok"
        and bool(
            re.search(
                r"(?<!\w)" + re.escape(upstream["branch_word"]) + r"(?!\w)",
                row["hypothesis"],
                re.IGNORECASE,
            )
        )
    )


def hear_summaries(rows: list[dict], sidecar: dict) -> dict:
    by_condition = defaultdict(list)
    paired = defaultdict(dict)
    hits = defaultdict(list)
    for row in rows:
        upstream = sidecar[row["id"]]["upstream"]
        condition = upstream["condition"]
        by_condition[condition].append(row)
        hit = branch_hit(row, upstream)
        hits[condition].append(hit)
        key = (upstream["parent_id"], upstream["case_id"], upstream["tts_gender"])
        if condition in paired[key]:
            raise ValueError(f"duplicate Hear branch/voice/condition: {key}, {condition}")
        paired[key][condition] = hit
    summaries = {
        condition: {
            "summary": summarize(items),
            "branch_hits": sum(hits[condition]),
            "branch_attempted": len(items),
            "branch_recall": sum(hits[condition]) / len(items),
        }
        for condition, items in sorted(by_condition.items())
    }
    differences = {}
    for condition in ("C1", "U", "C3"):
        parents = defaultdict(list)
        improved = regressed = equal = 0
        for key, scores in paired.items():
            if "C0" not in scores or condition not in scores:
                continue
            delta = scores[condition] - scores["C0"]
            parents[key[0]].append(delta)
            improved += delta > 0
            regressed += delta < 0
            equal += delta == 0
        differences[condition + "-C0"] = {
            "matched_branch_voice_pairs": improved + regressed + equal,
            "parent_groups": len(parents),
            "improved": improved,
            "regressed": regressed,
            "equal": equal,
            "mean_parent_branch_recall_delta": sum(sum(v) / len(v) for v in parents.values())
            / len(parents)
            if parents
            else None,
            "note": "paired descriptive comparison; parents are the independent groups",
        }
    return {"conditions": summaries, "paired_conditions": differences}


def report(root: Path, destination: Path):
    lines = [
        "# Real ContextVoice baseline measurements",
        f"\nUpdated UTC: {utc_now()}",
        "\nPaid calls: **0**; worker spend: **$0**. LLM decoding and resolver remain blocked.",
        "\n| Run / status | Dataset / split / condition | Variant | n | Errors | Written WER | TermAcc | Attempted term recall | TermFA/utt | Spoken WER | Absent ctx targets | Fresh E2E ms | Fresh n | RTF |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    evidence = []
    for path in sorted(root.glob("*/report.json")):
        original = json.loads(path.read_text(encoding="utf-8"))
        manifests = {d["dataset"]: Path(d["manifest"]) for d in original["plan"]["datasets"]}
        for log in sorted(path.parent.glob("*.jsonl")):
            rows = [
                json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line
            ]
            if not rows:
                continue
            dataset, variant = log.stem.split("--", 1)
            display_variant = variant
            if original["metadata"]["config"].get("downstream_hints") and variant in {
                "aliases",
                "fusion",
            }:
                display_variant += "+ASR hints"
            splits = sorted({row["split"] or "unspecified" for row in rows})
            item = {
                "run": path.parent.name,
                "dataset": dataset,
                "variant": variant,
                "downstream_hints": original["metadata"]["config"].get("downstream_hints", False),
                "status": original["status"],
                "records": str(log),
                "config": original["metadata"]["config"],
                "git_commit": original["metadata"].get("git_commit"),
                "component_source_sha256": original["metadata"].get("component_source_sha256"),
            }
            if dataset == "hearincontext-english":
                sidecar = {
                    r["id"]: r
                    for r in map(
                        json.loads,
                        (manifests[dataset].parent / "records.jsonl")
                        .read_text(encoding="utf-8")
                        .splitlines(),
                    )
                }
                item.update(hear_summaries(rows, sidecar))
                groups = [(c, value["summary"]) for c, value in item["conditions"].items()]
            else:
                item["summary"] = summarize(rows)
                groups = [("/".join(splits), item["summary"])]

            def fmt(value, percent=False):
                if value is None:
                    return "—"
                return f"{value * 100:.2f}%" if percent else f"{value:.3f}"

            for condition, s in groups:
                fresh = s["fresh_end_to_end_ms"]
                lines.append(
                    f"| {path.parent.name}/{original['status']} | {dataset}/{condition} | {display_variant} | "
                    f"{s['attempted']} | {s['failed']} | {fmt(s['wer'], True)} | "
                    f"{fmt(s['term_acc'], True)} | "
                    f"{fmt(s['attempted_target_recall_lower_bound'], True)} | {fmt(s['term_fa'])} | "
                    f"{fmt(s['spoken_wer']['wer'], True)} | {s['targets_absent_from_context']} | {fmt(fresh['mean'])} | "
                    f"{fresh['count']} | {fmt(fresh['rtf'])} |"
                )
            evidence.append(item)
    lines.extend(
        [
            "\nQuality uses canonical evaluator micro-aggregated metrics. Written and spoken references differ.",
            "Incomplete run rows are flushed partial measurements, not full dataset scores.",
            (
                "Historical pilot and early controls aliases/fusion used pre-guard source revisions; "
                "they are diagnostic measurements, not scores for the later conservative release policy. "
                "The JSON evidence retains each run's configuration and component source hashes. "
                "Acoustics rows retain plain ASR output while measuring independent phone production; "
                "they do not apply fusion."
            ),
            (
                "Paired coding context study: production_context_ablation keeps missing-context targets in all denominators. "
                "Full600 stand-in coverage is985/985 versus production558/985; top64 is757 versus184, "
                "while the actual fixed hint cap16 covers213 versus46 before tokenizer limits. "
                "The original stand-in context is target-selected; coverage is not an oracle-free accuracy claim."
            ),
            (
                "Fresh E2E covers only zero-cache rows. Cache-write overhead is included for readwrite runs; "
                "cache-off runs independently measure complete pipelines. Warm-session rows exclude startup/cleanup, "
                "which are separately recorded in each report's session_batches."
            ),
            (
                "CPU: faster-whisper large-v3-turbo, int8, beam 5, two threads, local prefetched model. "
                "Hardware contention and first cold load affect latency. GPU runs record their own model/settings."
            ),
            (
                "Pilot split labels are preserved, but ALL pilot rows are development/smoke because requests overlap full synth. "
                "Full held-out results require frozen overlap-excluded selection and dev-fixed settings. Public test remains evaluation-only. "
                "Held-out requests exclude pilot overlaps; test repository contexts were seen in pilot smoke. "
                "Synthetic speech does not establish human coding-dictation performance."
            ),
            (
                "ContextASR: all 120 clips are BANK-family publisher TTS with oracle entity lists. "
                "AMI: preserved uppercase references/terms impose a case penalty in strict TermAcc. "
                "Benchmark-specific paired/lexical companion metrics are separately owned by benchmark-pairs."
            ),
            (
                "Hear conditions are separate; branch recall and parent-paired deltas are in the JSON sidecar. "
                "Complete group/condition coverage is required before interpreting paired comparisons. "
                "Generic TermAcc applies primarily to C3; empty-target conditions have no TermAcc denominator."
            ),
            (
                f"\nDetailed evidence: `{root}`. Frozen selections and SHA256 are under `freeze-wave*/`. "
                "Per-row base_transcript retains acoustic hypotheses/timestamps/confidences for decoder round 2."
            ),
        ]
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(root / "results-summary.json", {"created_at": utc_now(), "results": evidence})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("D:/contextvoice-data/runs/baselines-real"))
    p.add_argument("--output", type=Path, default=Path("docs/results/BASELINES_REAL.md"))
    args = p.parse_args()
    report(args.root, args.output)
