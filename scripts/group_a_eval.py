"""Offline Group A protocol, scoring, and leakage audit. Stdout is aggregate only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from contextvoice.group_a.eval.audit import audit_run, freeze_run
from contextvoice.group_a.eval.io import (
    PRIVATE_ROOT,
    file_sha,
    read_json,
    read_jsonl,
    require_output,
    utc_now,
    write_json,
    write_jsonl,
)
from contextvoice.group_a.eval.protocol import build_protocol, git
from contextvoice.group_a.eval.scoring import score_outputs

REPO = Path(__file__).resolve().parents[1]


def status(stage: str, *, artifacts=(), blockers=(), results=None):
    write_json(
        PRIVATE_ROOT / "status.json",
        {
            "worker": "eval",
            "branch": git(REPO, "branch", "--show-current").strip(),
            "branch_sha": git(REPO, "rev-parse", "HEAD").strip(),
            "updated_at_utc": utc_now(),
            "stage": stage,
            "gpu_used": False,
            "cloud_calls": 0,
            "new_dependencies": [],
            "artifacts": [str(p) for p in artifacts],
            "blockers": list(blockers),
            "results": results,
            "commands": [
                "scripts/group_a_eval.py build",
                "scripts/group_a_eval.py score",
                "scripts/group_a_eval.py audit",
            ],
        },
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "score", "baselines", "freeze", "audit"])
    parser.add_argument("--protocol", type=Path, default=PRIVATE_ROOT / "protocol.json")
    parser.add_argument("--outputs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--corpus", choices=["main", "fresh219"], default="main")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="all")
    parser.add_argument("--cohort", choices=["lexical", "negative_control", "all"], default="all")
    parser.add_argument("--arms", nargs="+")
    args = parser.parse_args(argv)
    if args.action == "build":
        # Protocol refresh is deliberately forbidden once published; mutable U
        # overlays cannot silently change a worker's chosen evaluation cohort.
        if args.protocol.exists():
            raise ValueError("protocol_already_published_preserve_frozen_snapshot")
        protocol = build_protocol(REPO, require_output(args.protocol).parent)
        results = {
            "main": protocol["main"]["splits"],
            "eligible_adaptation": protocol["main"]["adaptation_eligible_clips"],
            "silver_tiers": protocol["main"]["silver_tiers"],
            "silver_targets": protocol["main"]["silver_target_entries"],
            "public": protocol["public_fresh"]["cohorts"],
            "lexicon_terms": protocol["lexicon"]["terms"],
        }
        status("protocol_published", artifacts=[args.protocol], results=results)
        print(json.dumps(results))
        return 0
    protocol = read_json(args.protocol)
    if args.action in {"freeze", "audit"}:
        if args.run is None or args.output is None:
            parser.error("freeze/audit require --run and --output")
        run = read_json(args.run)
        output = require_output(args.output)
        if args.action == "freeze":
            result = freeze_run(run, protocol, private_root=args.protocol.parent, target=output)
            print(json.dumps({"status": "frozen", "freeze_sha256": file_sha(output)}))
        else:
            result = audit_run(run, protocol, private_root=args.protocol.parent)
            write_json(output, result)
            print(json.dumps(result))
        return int(result.get("status") == "fail")
    if args.output is None:
        parser.error("score/baselines require --output")
    case_artifact = protocol["main" if args.corpus == "main" else "public_fresh"]["cases"]
    if file_sha(Path(case_artifact["path"])) != case_artifact["sha256"]:
        raise ValueError("frozen_cases_changed")
    cases = read_jsonl(Path(case_artifact["path"]))
    cases = [
        c
        for c in cases
        if (args.split == "all" or c["split"] == args.split)
        and (args.cohort == "all" or c["cohort"] == args.cohort)
    ]
    if args.action == "baselines":
        keys = (
            ["baseline_raw", "baseline_app_output"] if args.corpus == "main" else ["baseline_raw"]
        )
        outputs = [
            {
                "id": case["id"],
                "arm": key,
                "status": "ok",
                "text": case.get(key, ""),
                "engine_family": "app" if args.corpus == "main" else "whisper",
                "reference_exclude_families": [],
            }
            for key in keys
            for case in cases
        ]
    else:
        if not args.outputs:
            parser.error("score requires --outputs")
        outputs = [r for path in args.outputs for r in read_jsonl(path)]
    summary, details = score_outputs(cases, outputs, arms=args.arms)
    summary.update(
        protocol_sha256=file_sha(args.protocol),
        created_at_utc=utc_now(),
        corpus=args.corpus,
        selected_split=args.split,
        selected_cohort=args.cohort,
        output_files=[{"path": str(p), "sha256": file_sha(p)} for p in args.outputs or []],
    )
    output = require_output(args.output)
    write_json(output, summary)
    write_jsonl(output.with_suffix(".scored.jsonl"), details)
    status(
        "saved_outputs_scored",
        artifacts=[args.protocol, output],
        results={"arms": len(summary["arms"]), "corpus": args.corpus},
    )
    print(
        json.dumps(
            {
                "arms": len(summary["arms"]),
                "scheduled_per_arm": len(cases),
                "scored_rows": sum(r["scored_clips"] for r in summary["arms"].values()),
            }
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:  # noqa: BLE001 -- input/native errors can contain private text.
        print(json.dumps({"status": "failed", "error_kind": type(error).__name__}))
        raise SystemExit(1) from None
