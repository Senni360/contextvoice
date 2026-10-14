"""Payload-free Group C budget audit. Never imports or uploads recordings."""

from __future__ import annotations

import argparse
import json
from decimal import Decimal
from pathlib import Path

from filelock import FileLock

CAPS = {"s3-gc-models": Decimal(3), "s3-gc-speed": Decimal(2),
        "s3-gc-safety": Decimal(1)}
ROOT = Path("D:/contextvoice-data/sprint3-groups/C")


def budget_report(rows: list[dict]) -> dict:
    totals = dict.fromkeys(CAPS, Decimal(0))
    reserved, terminal = set(), set()
    group_rows = 0
    for row in rows:
        tag = row.get("tag", "")
        if not isinstance(tag, str) or not tag.startswith("s3-gc-"):
            continue
        if tag not in CAPS:
            raise ValueError("Unallocated Group C spend tag")
        amount = Decimal(str(row.get("cost_usd", 0)))
        if not amount.is_finite():
            raise ValueError("Nonfinite ledger amount")
        totals[tag] += amount
        group_rows += 1
        request = (tag, row.get("request_id"))
        if row.get("status") == "reserved":
            reserved.add(request)
        elif row.get("status") in {"settled", "rejected"}:
            terminal.add(request)
    if any(v < 0 for v in totals.values()):
        raise ValueError("Negative tag ledger balance")
    spend = sum(totals.values())
    return {
        "cap_usd": 6.0,
        "accounted_usd_including_unresolved_reservations": float(spend),
        "unresolved_reservations": len(reserved - terminal),
        "ledger_rows": group_rows,
        "within_caps": spend <= 6 and all(totals[t] <= CAPS[t] for t in CAPS),
        "tags": {t: {"cap_usd": float(CAPS[t]), "accounted_usd": float(totals[t])}
                 for t in CAPS},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path,
                        default=Path("D:/contextvoice-data/runs/spend.jsonl"))
    parser.add_argument("--lock", type=Path,
                        default=Path("D:/contextvoice-data/locks/spend.lock"))
    parser.add_argument("--output", type=Path, default=ROOT / "budget-audit.json")
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(ROOT.resolve()):
        parser.error("Audit output must stay inside Group C data storage")
    try:
        with FileLock(str(args.lock)):
            rows = ([json.loads(line) for line in args.ledger.read_text(encoding="utf-8")
                     .splitlines() if line.strip()] if args.ledger.exists() else [])
        report = budget_report(rows)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError) as error:
        print(json.dumps({"audit_failed": type(error).__name__}))
        return 2
    print(json.dumps(report))
    return 0 if report["within_caps"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
