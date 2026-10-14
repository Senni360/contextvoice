"""Run one bounded matched Sol/Sonnet agent-intent cohort; aggregate stdout only."""

from __future__ import annotations

import argparse
import json

from intent_eval_common import (
    append_jsonl,
    digest,
    infer,
    private_path,
    read_json,
    read_jsonl,
    score,
    write_json,
)

from contextvoice.resolve.agent_output import FORMAT_VERSION, OUTPUT_MODES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--models", nargs="+", default=["openai/gpt-6.1-sol"])
    parser.add_argument("--allow-cloud", action="store_true")
    args = parser.parse_args()
    if not args.allow_cloud:
        raise ValueError("intent inference requires --allow-cloud")
    if len(args.models) > 2 or len(set(args.models)) != len(args.models):
        raise ValueError("use one or two distinct models")
    output = private_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows = [r for r in read_jsonl(args.prepared) if r["split"] == args.split]
    if len(rows) > 40 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("invalid bounded cohort")
    frozen = {"format": FORMAT_VERSION, "input_digest": digest(rows), "models": args.models,
              "ids": [r["id"] for r in rows], "modes": list(OUTPUT_MODES), "split": args.split,
              "max_tokens": 512, "temperature": 0, "concurrent_clips": 1}
    freeze = output / "frozen.json"
    if freeze.exists() and read_json(freeze) != frozen:
        raise ValueError("intent freeze mismatch; use a new run directory")
    write_json(freeze, frozen)
    records_path = output / "records.jsonl"
    records = read_jsonl(records_path) if records_path.exists() else []
    keys = {(r["id"], r["model"], r["mode"]) for r in records}
    if len(keys) != len(records):
        raise ValueError("duplicate saved intent outputs")
    # Serial calls keep timed clips under the <=3 global worker requirement.
    for row in rows:
        for model in args.models:
            for mode in OUTPUT_MODES:
                key = row["id"], model, mode
                if key not in keys:
                    record = infer(row, mode, model)
                    append_jsonl(records_path, record)
                    records.append(record)
                    keys.add(key)
    summary = score(rows, records, models=args.models)
    write_json(output / "summary.json", summary)
    print(json.dumps({"records_n": len(records), "success_n": sum(r["status"] == "ok" for r in records),
                      "split": args.split, "label_tier": summary["label_tier"],
                      "scored_clip_n_per_arm": sorted({r["scored_n"] for r in summary["results"] if r["language_group"] == "all"})}))


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001 - prevent private payloads in CLI tracebacks
        raise SystemExit("intent run failed; details suppressed to protect private inputs") from None
