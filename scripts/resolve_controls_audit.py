"""Independently verify frozen predictions, candidate constraints and tag accounting."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from resolve_controls import METHODS, digest
from resolve_model_compare import ROOT, verify_frozen

from contextvoice import llm
from contextvoice.data.controls import write_json
from contextvoice.eval.metrics import contains_term, score_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("D:/contextvoice-data/runs/resolver-controls")
    )
    parser.add_argument(
        "--root", type=Path, default=Path("D:/contextvoice-data/datasets/coding-controls")
    )
    parser.add_argument(
        "--audit-path",
        type=Path,
        required=True,
        help="Fresh D: JSON destination, separate from producer artifacts",
    )
    args = parser.parse_args()
    final = args.output / "v3"
    if args.root.resolve() != ROOT.resolve():
        parser.error("audit must use the frozen controls dataset root")
    audit_path = args.audit_path.resolve()
    if (
        audit_path.drive.lower() != "d:"
        or audit_path.exists()
        or audit_path.is_relative_to(args.output.resolve())
    ):
        parser.error("audit-path must be a fresh D: file outside the producer output directory")
    freeze, _ = verify_frozen(final)
    manifest = {
        r["id"]: r
        for r in map(
            json.loads, (args.root / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        )
    }
    total_cost, total_calls, verified = 0.0, 0, {}
    for directory, splits in (
        (args.output, ["dev"]),
        (args.output / "v2", ["dev"]),
        (final, ["dev", "test"]),
    ):
        for split in splits:
            report = json.loads((directory / f"{split}-report.json").read_text(encoding="utf-8"))
            rows_path = directory / f"{split}-rows.jsonl"
            assert digest(rows_path) == report["rows_sha256"]
            rows = [json.loads(r) for r in rows_path.read_text(encoding="utf-8").splitlines()]
            pairs = Counter((r["id"], r["method"]) for r in rows)
            assert set(pairs) == {(id_, m) for id_ in report["selected_ids"] for m in METHODS}
            assert all(count == 1 for count in pairs.values())
            for row in rows:
                ref = manifest[row["id"]]
                assert (
                    row["metrics"]
                    == score_text(
                        ref["text"],
                        row["hypothesis"],
                        ref["target_terms"],
                        report["term_inventory"],
                    ).to_dict()
                )
                if row["method"].endswith("resolver"):
                    prompt = row["prompt_data"]
                    assert not (
                        {"reference", "text", "target_terms", "split", "id"} & prompt.keys()
                    )
                    if directory == final:
                        output = row["base"]
                        if row["status"] == "selected":
                            raw_choices = json.loads(row["raw"])["choices"]
                            assert len(raw_choices) == prompt["slot_count"]
                            guarded = []
                            for i, slot in enumerate(prompt["slots"]):
                                choice = raw_choices[i]
                                assert type(choice) is int and 0 <= choice < len(slot["options"])
                                option = slot["options"][choice]
                                pattern = freeze["config"]["lexical"]["literal_veto_patterns"].get(
                                    option["text"]
                                )
                                guarded.append(
                                    0
                                    if option["canonical_project_term"]
                                    and pattern
                                    and re.search(pattern, row["base"], re.IGNORECASE)
                                    else choice
                                )
                            assert guarded == row["choices"]
                            for slot, choice in reversed(list(zip(prompt["slots"], guarded))):
                                start, end = slot["range"]
                                output = (
                                    output[:start] + slot["options"][choice]["text"] + output[end:]
                                )
                        assert output == row["hypothesis"], "noncandidate edits detected"
                        offered = {
                            option["text"] for slot in prompt["slots"] for option in slot["options"]
                        }
                        unexpected = [
                            t
                            for t in report["term_inventory"]
                            if contains_term(output, t)
                            and not contains_term(row["base"], t)
                            and t not in offered
                        ]
                        assert unexpected == row["unexpected_terms"] == []
                total_cost += row.get("cost_usd", 0)
                total_calls += row.get("latency_ms") is not None
            verified[str(rows_path)] = {"rows": len(rows), "sha256": digest(rows_path)}
    ledger = [
        r
        for r in map(json.loads, llm.LEDGER.read_text(encoding="utf-8").splitlines())
        if r.get("tag") == "resolver-controls"
    ]
    by_request = defaultdict(list)
    for row in ledger:
        by_request[row["request_id"]].append(row["status"])
    assert all(
        status in (["reserved", "settled"], ["reserved", "rejected"])
        for status in by_request.values()
    )
    ledger_cost = sum(r["cost_usd"] for r in ledger)
    assert abs(ledger_cost - total_cost) < 1e-9 and ledger_cost < 2
    assert total_calls == sum(r["status"] == "settled" for r in ledger)
    result = {
        "verified_rows": verified,
        "selected_heldout_ids": freeze["heldout_ids"],
        "freeze_sha256": digest(final / "freeze.json"),
        "tag": "resolver-controls",
        "ledger_cost_usd": ledger_cost,
        "recorded_successful_calls": total_calls,
        "rejected_calls": sum(r["status"] == "rejected" for r in ledger),
        "unresolved_reservations": 0,
        "returned_unexpected_terms": 0,
        "measurement": "offline artifact audit; no inference and no fresh latency measurement",
    }
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(audit_path, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
