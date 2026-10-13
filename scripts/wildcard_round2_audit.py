"""Independent saved-output re-score and prompt isolation audit; no calls/inference."""

from __future__ import annotations

import json
from pathlib import Path

from wildcard_round2 import ROOT, acoustic_rows, objects, sources
from wildcard_s2 import digest, read, summarize, write

from contextvoice.eval.metrics import score_text
from contextvoice.resolve.generative import GenerativeConfig, build_messages


def main():
    report = {"runs": {}, "baselines": {}, "prompt_mismatches": 0, "metric_mismatches": 0}
    for folder in sorted(ROOT.iterdir()):
        if (
            not folder.is_dir()
            or not (folder / "summary.json").exists()
            or not (folder / "policy.json").exists()
        ):
            continue
        policy = json.loads((folder / "policy.json").read_text())
        _, selected = sources(policy["dataset"], policy["split"])
        source = {item["id"]: (item, raw, inventory) for item, raw, inventory in selected}
        acoustic, _ = (
            acoustic_rows(policy["dataset"], policy["split"]) if policy["acoustic"] else ({}, None)
        )
        rows = read(folder / "rows.jsonl")
        assert {r["id"] for r in rows} == set(policy["ids"])
        for row in rows:
            item, raw, inventory = source[row["id"]]
            expected = score_text(
                item["text"], row["text"], item["target_terms"], inventory
            ).to_dict()
            if row["metrics"] != expected:
                report["metric_mismatches"] += 1
            transcript, ctx = objects(raw)
            proposed = acoustic[row["id"]]["proposals"] if policy["acoustic"] else None
            prompt = build_messages(
                transcript, ctx, GenerativeConfig(**policy["config"]), proposals=proposed
            )[0]
            if prompt != row["prompt"]:
                report["prompt_mismatches"] += 1
        summary = json.loads((folder / "summary.json").read_text())
        report["runs"][folder.name] = {
            "policy": policy,
            "summary": summary,
            "rows_sha256_lf_normalized": digest(folder / "rows.jsonl"),
        }
    _, fresh = sources("fresh", "test")
    acoustic, _ = acoustic_rows("fresh", "test")
    clouds = {
        r["id"]: r
        for r in read(
            Path(
                "D:/contextvoice-data/runs/s2-cloud/fresh-performance-v1-test-cloud-complete-v1/hypotheses.jsonl"
            )
        )
    }
    for name in ("raw", "acoustic", "gemini"):
        rows = []
        for item, raw, inventory in fresh:
            if name == "gemini" and item["id"] not in clouds:
                continue
            text = (
                raw["heard_text"]
                if name == "raw"
                else acoustic[item["id"]]["acoustic"]
                if name == "acoustic"
                else clouds[item["id"]]["heard_text"]
            )
            status = clouds[item["id"]]["status"] if name == "gemini" else "ok"
            if text is None and name == "gemini" and status != "ok":
                text = ""  # failure deletion WER; its FA remains explicitly unknown
            rows.append(
                {
                    "cohort": raw["cohort"],
                    "status": status,
                    "latency_ms": 0,
                    "metrics": score_text(
                        item["text"], text, item["target_terms"], inventory
                    ).to_dict(),
                }
            )
        report["baselines"][name] = summarize(rows)
    report["baselines"]["gemini"]["fa_scope"] = (
        "FA6 observed; overall FA unknown for one failed audio call; controls unmeasured"
    )
    post = ROOT / "fresh-sol-post-acoustic"
    if post.exists():
        post_rows = read(post / "rows.jsonl")
        source = {item["id"]: (item, raw, inventory) for item, raw, inventory in fresh}
        for row in post_rows:
            item, _, inventory = source[row["id"]]
            assert (
                row["metrics"]
                == score_text(item["text"], row["text"], item["target_terms"], inventory).to_dict()
            )
        report["post_generation_acoustic"] = json.loads((post / "summary.json").read_text())
    ledger = [
        r
        for r in read(Path("D:/contextvoice-data/runs/spend.jsonl"))
        if r.get("tag") == "s2-x-wildcard"
    ]
    report["tag_spend_usd"] = sum(r.get("cost_usd", 0) for r in ledger)
    settled = {r["request_id"] for r in ledger if r["status"] in {"settled", "rejected"}}
    unresolved = [r for r in ledger if r["status"] == "reserved" and r["request_id"] not in settled]
    report["unresolved_reservations"] = len(unresolved)
    report["interrupted_dev_runs"] = [
        str(folder)
        for folder in ROOT.iterdir()
        if folder.is_dir()
        and (folder / "policy.json").exists()
        and not (folder / "summary.json").exists()
    ]
    report["resolver_source_sha256_lf_normalized"] = digest(
        Path(__file__).resolve().parents[1] / "src/contextvoice/resolve/generative.py"
    )
    report["scope"] = (
        "new-source/speaker/family TEST, local-ASR-error-conditioned; publisher references not independent listening"
    )
    assert report["metric_mismatches"] == report["prompt_mismatches"] == 0
    write(ROOT / "audit.json", report)
    # Small portable report; no transcripts or context snippets committed.
    portable = {
        "scope": report["scope"],
        "tag_spend_usd": report["tag_spend_usd"],
        "unresolved_reservations": report["unresolved_reservations"],
        "metric_mismatches": 0,
        "prompt_mismatches": 0,
        "results": {
            name: {k: entry["summary"][k] for k in ("lexical", "negative_control")}
            for name, entry in report["runs"].items()
        },
        "post_generation_acoustic": report.get("post_generation_acoustic"),
        "audit_path": str(ROOT / "audit.json"),
        "audit_sha256_lf_normalized": digest(ROOT / "audit.json"),
    }
    write(Path(__file__).resolve().parents[1] / "docs/ideas/wildcard-round2.results.json", portable)
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "tag_spend_usd",
                    "unresolved_reservations",
                    "metric_mismatches",
                    "prompt_mismatches",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
