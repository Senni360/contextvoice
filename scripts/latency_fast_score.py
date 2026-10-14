"""Offline source-independent silver scoring of saved correction outputs.

Uses U-eval's reviewed scorer after lead integration. No cloud/GPU work. All
references/outputs remain on D:. Future completed gold uses U's gold command.
"""
import argparse
import json

from latency_fast_benchmark import private_path, read_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", required=True, help="U-eval selected items.jsonl, including prior context_terms")
    parser.add_argument("--asr-records", required=True)
    parser.add_argument("--corrections", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        from contextvoice.eval.user_bakeoff import summarize
    except ImportError:
        raise SystemExit("Requires lead-reviewed contextvoice.eval.user_bakeoff on main; merge authorized main first") from None
    output = private_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "summary.json").exists():
        parser.error("choose a fresh output directory")
    items = read_jsonl(private_path(args.items))
    sources = read_jsonl(private_path(args.asr_records))
    corrections = [row for path in args.corrections for row in read_jsonl(private_path(path))]
    # Do not invent missing corrections for clips outside each saved cohort.
    scheduled = {}
    for row in sources + corrections:
        scheduled.setdefault(row["arm"], set()).add(str(row["id"]))
    summary, scored = summarize(items, sources + corrections, scheduled_ids=scheduled)
    arms = {row["arm"] for row in corrections}
    summary["arms"] = {arm: result for arm, result in summary["arms"].items() if arm in arms}
    summary["scope"] = "saved derived corrections; upstream and correction engine families excluded; strict independent silver, never gold"
    summary["source_record_count"] = len(sources)
    summary["correction_record_count"] = len(corrections)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (output / "scored.jsonl").open("w", encoding="utf-8") as handle:
        for row in scored:
            if row["arm"] in arms:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"saved_corrections": len(corrections), "scored_corrections": sum(row["arm"] in arms for row in scored),
                      "arms": len(arms), "genuine_wrong": "not measured; user gold pending"}))


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001 - reference/record errors must not echo private content
        raise SystemExit("offline scoring failed; verify saved contracts without printing private text") from None
