"""python -m contextvoice.bench — offline replay, registry, and run comparison."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .adapters import run_adapter
from .compare import compare_summaries, format_compare_table
from .io import DEFAULT_REGISTRY, append_run, config_hash, find_run, read_runs
from .registry import load_eval_sets, load_methods, resolve_eval_set, resolve_method


def _print_json(value) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def cmd_list_sets(_args: argparse.Namespace) -> int:
    sets = load_eval_sets(_args.registry_sets)
    _print_json(
        [
            {
                "name": s["name"],
                "label_type": s["label_type"],
                "language": s["language"],
                "private": s["private"],
            }
            for s in sets.values()
        ]
    )
    return 0


def cmd_list_methods(_args: argparse.Namespace) -> int:
    methods = load_methods(_args.registry_methods)
    _print_json(
        [
            {"id": m["id"], "adapter": m["adapter"], "mode": m["mode"], "description": m["description"]}
            for m in methods.values()
        ]
    )
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    method = resolve_method(args.method, registry_path=args.registry_methods)
    eval_set = resolve_eval_set(args.eval_set, registry_path=args.registry_sets) if args.eval_set else None
    if eval_set and eval_set.get("private") and not args.allow_private:
        raise ValueError("refusing private eval set without --allow-private")
    options = {
        "split": args.split,
        "cohort": args.cohort,
        "backend": args.backend,
        "context": args.context,
        "decision": args.decision,
        "mode": args.controls_mode,
    }
    artifacts = {}
    if args.predictions:
        artifacts["predictions"] = args.predictions
    if args.rows:
        artifacts["rows"] = args.rows
    if args.results:
        artifacts["results"] = args.results
    if args.report:
        artifacts["report"] = args.report
    rows, summary = run_adapter(method, eval_set, artifacts, options)
    config = {
        "eval_set": args.eval_set,
        "method": args.method,
        "artifacts": artifacts,
        "options": options,
    }
    out_dir = Path(args.output_dir).resolve() if args.output_dir else None
    if out_dir:
        if out_dir.drive.lower() != "d:":
            raise ValueError("bench output must be on D:")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "rows.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""),
            encoding="utf-8",
        )
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    record = {
        "eval_set": args.eval_set,
        "method": args.method,
        "method_label": args.label or args.method,
        "execution_mode": "replay",
        "config": config,
        "summary": summary,
        "artifact_dir": str(out_dir) if out_dir else None,
    }
    if args.register:
        record = append_run(record, registry=Path(args.registry))
    _print_json({"summary": summary, "registered": bool(args.register), "rows": len(rows)})
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    registry = Path(args.registry)

    def load_summary(ref: str) -> tuple[str, dict]:
        if Path(ref).exists():
            data = json.loads(Path(ref).read_text(encoding="utf-8-sig"))
            if "summary" in data:
                return ref, data["summary"]
            return ref, data
        row = find_run(ref, registry=registry)
        if row is None:
            raise ValueError(f"unknown run id or path: {ref}")
        return ref, row["summary"]

    left_label, left = load_summary(args.left)
    right_label, right = load_summary(args.right)
    report = compare_summaries(left, right, left_label="A", right_label="B")
    report["left"] = left_label
    report["right"] = right_label
    if args.table:
        print(format_compare_table(report))
    else:
        _print_json(report)
    return 0


def cmd_runs(args: argparse.Namespace) -> int:
    rows = read_runs(registry=Path(args.registry))
    if args.limit:
        rows = rows[-args.limit :]
    _print_json(
        [
            {
                "run_id": r["run_id"],
                "timestamp": r.get("timestamp"),
                "eval_set": r.get("eval_set"),
                "method_label": r.get("method_label"),
                "term_acc": (r.get("summary") or {}).get("term_acc"),
                "wer_micro": (r.get("summary") or {}).get("wer_micro"),
            }
            for r in rows
        ]
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registry-sets",
        default=None,
        help="Override eval set registry JSON (default: data/bench/eval_sets.json)",
    )
    parser.add_argument(
        "--registry-methods",
        default=None,
        help="Override method registry JSON (default: data/bench/methods.json)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    list_sets = sub.add_parser("list-sets", help="Show registered eval sets")
    list_sets.set_defaults(func=cmd_list_sets)

    list_methods = sub.add_parser("list-methods", help="Show registered replay methods")
    list_methods.set_defaults(func=cmd_list_methods)

    replay = sub.add_parser("replay", help="Re-score saved outputs (no ASR/LLM)")
    replay.add_argument("--eval-set", help="Eval set name from registry")
    replay.add_argument("--method", required=True, help="Method id from registry")
    replay.add_argument("--label", help="Human-readable method label stored in registry")
    replay.add_argument("--predictions", help="JSONL predictions (id, output_text)")
    replay.add_argument("--rows", help="wildcard rows.jsonl path")
    replay.add_argument("--results", help="sprint2 result JSONL path")
    replay.add_argument("--report", help="eval runner JSON report path")
    replay.add_argument("--split")
    replay.add_argument("--cohort", default="lexical")
    replay.add_argument("--backend")
    replay.add_argument("--context")
    replay.add_argument("--decision")
    replay.add_argument("--controls-mode", default="strict", choices=["strict", "lenient"])
    replay.add_argument("--output-dir", help="Write rows.jsonl + summary.json on D:")
    replay.add_argument("--register", action="store_true", help="Append to D: results registry")
    replay.add_argument(
        "--registry",
        default=str(DEFAULT_REGISTRY),
        help="JSONL run registry path (D: only)",
    )
    replay.add_argument(
        "--allow-private",
        action="store_true",
        help="Permit private eval sets (still no secrets in stdout)",
    )
    replay.set_defaults(func=cmd_replay)

    compare = sub.add_parser("compare", help="Compare two runs or summary.json files")
    compare.add_argument("left", help="run_id or summary.json path")
    compare.add_argument("right", help="run_id or summary.json path")
    compare.add_argument("--table", action="store_true")
    compare.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    compare.set_defaults(func=cmd_compare)

    runs = sub.add_parser("runs", help="List registered bench runs")
    runs.add_argument("--limit", type=int, default=20)
    runs.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    runs.set_defaults(func=cmd_runs)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        print(f"bench: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
