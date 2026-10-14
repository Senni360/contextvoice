"""Score a corrector's outputs against the false-insertion control set.

Input: a JSONL of ``{"id", "output_text"}`` produced by any corrector (Sol, a
local resolver, a rule-based normaliser, a hand edit). Nothing is normalised
silently: two word-based modes are reported side by side.

  strict   case sensitive (punctuation and whitespace are tokenisation, not
           content: word tokens only). A classic false insertion such as
           ``react`` -> ``React`` is caught here and only here.
  lenient  lowercased; a change is only counted when the word itself changed.

For every control item the report separates changes to marked trap spans,
changes to already-correct terms, and changes to everything else (non-trap
tokens). Trap spans are the whole point: a corrector that rewrites ``rust on the
bike`` into ``Rust`` is doing harm even though the word looks like a term.

Usage::

    python scripts/score_controls.py \
        --controls data/controls/dictation_controls.jsonl \
        --predictions path/to/corrector_output.jsonl \
        --mode both --out runs/d-controls/report.json
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

TOKEN_RE = re.compile(r"[A-Za-z0-9_']+")
MODES = ("strict", "lenient")
DEFAULT_CONTROLS = Path("data/controls/dictation_controls.jsonl")


def tokenize(text: str, mode: str) -> list[str]:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    toks = TOKEN_RE.findall(text)
    return [t.lower() for t in toks] if mode == "lenient" else toks


def align_changes(ref: list[str], out: list[str]) -> tuple[dict[int, str | None], list[str]]:
    """Map each changed reference index to its replacement (None = deleted).

    Returned insertions are output tokens with no reference counterpart, in
    output order. Uses difflib so a mid-sentence rewrite does not cascade.
    """
    matcher = difflib.SequenceMatcher(None, ref, out, autojunk=False)
    changed: dict[int, str | None] = {}
    inserted: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag == "replace":
            width = max(i2 - i1, j2 - j1)
            for k in range(width):
                ri, oj = i1 + k, j1 + k
                if ri < i2 and oj < j2:
                    changed[ri] = out[oj]
                elif ri < i2:
                    changed[ri] = None
                else:
                    inserted.append(out[oj])
        elif tag == "delete":
            for ri in range(i1, i2):
                changed[ri] = None
        else:  # insert
            inserted.extend(out[j1:j2])
    return changed, inserted


def _span_ranges(ref: list[str], span: str, mode: str) -> list[list[int]]:
    span_tokens = tokenize(span, mode)
    hits: list[list[int]] = []
    n = len(span_tokens)
    for i in range(len(ref) - n + 1):
        if ref[i : i + n] == span_tokens:
            hits.append(list(range(i, i + n)))
    return hits


def _classify(observed: str | None, trap: dict, mode: str) -> str:
    if observed is None:
        return "deleted"
    if observed.lower() == trap["span"].lower():
        return "case-only"
    if observed == trap["tempting"]:
        return "tempting"
    return "substituted"


def score_item(control: dict, output_text: str, mode: str) -> dict:
    ref = tokenize(control["text"], mode)
    out = tokenize(output_text, mode)
    changed, inserted = align_changes(ref, out)

    trap_ranges: dict[int, tuple[dict, list[int]]] = {}
    for trap in control["traps"]:
        hits = _span_ranges(ref, trap["span"], mode)
        if not hits:
            raise ValueError(f"{control['id']}: trap span {trap['span']!r} not found in reference")
        for h in hits:
            for idx in h:
                trap_ranges[idx] = (trap, h)

    term_ranges: dict[int, str] = {}
    for term in control["terms"]:
        for h in _span_ranges(ref, term, mode):
            for idx in h:
                term_ranges.setdefault(idx, term)

    trap_events = []
    for trap, span_range in trap_ranges.values():
        if not any(i in changed for i in span_range):
            continue
        if any(e["span"] == trap["span"] for e in trap_events):
            continue
        shown = []
        replaced = []
        for i in span_range:
            if i in changed:
                value = changed[i]
                shown.append(value if value is not None else "∅")
                if value is not None:
                    replaced.append(value)
            else:
                shown.append(ref[i])
        observed = " ".join(shown)
        replaced_join = " ".join(replaced)
        trap_events.append(
            {
                "span": trap["span"],
                "must_stay": trap["must_stay"],
                "tempting": trap["tempting"],
                "observed": observed,
                "type": _classify(replaced_join or None, trap, mode),
                "tempting_match": observed == trap["tempting"] or replaced_join == trap["tempting"],
            }
        )

    term_events = []
    seen_term_idx: set[int] = set()
    for idx in sorted(term_ranges):
        if idx not in changed:
            continue
        term = term_ranges[idx]
        term_events.append({"term": term, "observed": changed[idx] or "∅"})
        seen_term_idx.add(idx)

    other_changes = []
    for idx in sorted(changed):
        if idx in trap_ranges or idx in term_ranges:
            continue
        other_changes.append({"ref": ref[idx], "observed": changed[idx] or "∅"})

    tempting_forms = {
        tokenize(t["tempting"], mode)[0] if tokenize(t["tempting"], mode) else None
        for t in control["traps"]
    }
    tempting_insertions = [
        tok for tok in inserted if any(tok == form for form in tempting_forms if form)
    ]

    trap_token_count = len(trap_ranges)
    term_token_count = len(term_ranges)
    other_token_count = len(ref) - trap_token_count - term_token_count
    return {
        "id": control["id"],
        "kind": control["kind"],
        "mode": mode,
        "text": control["text"],
        "output_text": output_text,
        "ref_tokens": len(ref),
        "ref_changed": len(changed),
        "text_unchanged": ref == out,
        "trap_spans": len(control["traps"]),
        "trap_tokens": trap_token_count,
        "trap_changed": len(trap_events),
        "trap_events": trap_events,
        "term_tokens": term_token_count,
        "term_changed": len(term_events),
        "term_events": term_events,
        "other_tokens": other_token_count,
        "other_changed": len(other_changes),
        "other_events": other_changes,
        "inserted_tokens": len(inserted),
        "tempting_insertions": tempting_insertions,
    }


def load_controls(path: Path) -> list[dict]:
    controls = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if row.keys() != {"id", "text", "kind", "traps", "terms"}:
            raise ValueError(f"control row must have id/text/kind/traps/terms: {row.get('id')}")
        for trap in row["traps"]:
            if trap.keys() != {"span", "must_stay", "tempting"}:
                raise ValueError(f"{row['id']}: trap needs span/must_stay/tempting")
        controls.append(row)
    if not controls:
        raise ValueError("no control rows")
    if len({c["id"] for c in controls}) != len(controls):
        raise ValueError("duplicate control ids")
    return controls


def load_predictions(path: Path) -> dict[str, str]:
    predictions: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or "id" not in row or "output_text" not in row:
            raise ValueError("prediction row requires id and output_text")
        if not isinstance(row["id"], str) or not isinstance(row["output_text"], str):
            raise TypeError("prediction id/output_text must be strings")
        if row["id"] in predictions:
            raise ValueError(f"duplicate prediction id {row['id']}")
        predictions[row["id"]] = row["output_text"]
    if not predictions:
        raise ValueError("no predictions")
    return predictions


def _aggregate(items: list[dict]) -> dict:
    trap_spans = sum(i["trap_spans"] for i in items)
    trap_changed = sum(i["trap_changed"] for i in items)
    trap_tokens = sum(i["trap_tokens"] for i in items)
    term_tokens = sum(i["term_tokens"] for i in items)
    other_tokens = sum(i["other_tokens"] for i in items)
    return {
        "clips": len(items),
        "text_unchanged": sum(i["text_unchanged"] for i in items),
        "trap_spans": trap_spans,
        "trap_tokens": trap_tokens,
        "trap_changed": trap_changed,
        "trap_change_rate": (trap_changed / trap_spans) if trap_spans else None,
        "trap_case_only": sum(
            1 for i in items for e in i["trap_events"] if e["type"] == "case-only"
        ),
        "trap_tempting_match": sum(
            1 for i in items for e in i["trap_events"] if e["tempting_match"]
        ),
        "term_tokens": term_tokens,
        "term_changed": sum(i["term_changed"] for i in items),
        "other_tokens": other_tokens,
        "other_changed": sum(i["other_changed"] for i in items),
        "non_trap_tokens": term_tokens + other_tokens,
        "non_trap_changed": sum(i["term_changed"] + i["other_changed"] for i in items),
        "ref_tokens": sum(i["ref_tokens"] for i in items),
        "ref_changed": sum(i["ref_changed"] for i in items),
        "inserted_tokens": sum(i["inserted_tokens"] for i in items),
        "tempting_insertions": sum(len(i["tempting_insertions"]) for i in items),
    }


def score(
    controls: list[dict],
    predictions: dict[str, str],
    *,
    modes: tuple[str, ...] = MODES,
    require_complete: bool = True,
    include_items: bool = True,
) -> dict:
    known = {c["id"] for c in controls}
    unknown = sorted(set(predictions) - known)
    if unknown:
        raise ValueError(f"predictions for unknown ids: {unknown[:5]}")
    missing = sorted(known - set(predictions))
    if missing and require_complete:
        raise ValueError(f"incomplete predictions: {len(missing)} missing (first {missing[:5]})")

    report: dict = {"kind": "dictation-controls-score", "modes": {}}
    for mode in modes:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}")
        items = [
            score_item(c, predictions[c["id"]], mode) for c in controls if c["id"] in predictions
        ]
        by_kind: dict[str, list[dict]] = defaultdict(list)
        for it in items:
            by_kind[it["kind"]].append(it)
        mode_report = {
            "overall": _aggregate(items),
            "by_kind": {k: _aggregate(v) for k, v in sorted(by_kind.items())},
        }
        if include_items:
            mode_report["items"] = items
        report["modes"][mode] = mode_report
    report["controls"] = len(controls)
    report["scored"] = len(predictions)
    return report


def format_text(report: dict) -> str:
    lines = ["mode      kind          clips  trap_chg/spans  term_chg/toks  other_chg/toks"]
    for mode, mode_report in report["modes"].items():
        rows = [("ALL", mode_report["overall"])] + list(mode_report["by_kind"].items())
        for kind, agg in rows:
            lines.append(
                f"{mode:<9} {kind:<13} {agg['clips']:>5}  "
                f"{agg['trap_changed']:>4}/{agg['trap_spans']:<8} "
                f"{agg['term_changed']:>4}/{agg['term_tokens']:<8} "
                f"{agg['other_changed']:>5}/{agg['other_tokens']:<8}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--controls", type=Path, default=DEFAULT_CONTROLS)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--mode", choices=("strict", "lenient", "both"), default="both")
    parser.add_argument("--allow-partial", action="store_true", help="score a subset of ids")
    parser.add_argument("--out", type=Path, help="write the full JSON report here")
    parser.add_argument("--summary-only", action="store_true", help="omit per-item rows from JSON")
    args = parser.parse_args(argv)

    controls = load_controls(args.controls)
    predictions = load_predictions(args.predictions)
    modes = MODES if args.mode == "both" else (args.mode,)
    report = score(
        controls,
        predictions,
        modes=modes,
        require_complete=not args.allow_partial,
        include_items=not args.summary_only,
    )
    report["controls_sha256"] = hashlib.sha256(Path(args.controls).read_bytes()).hexdigest()
    report["predictions_sha256"] = hashlib.sha256(Path(args.predictions).read_bytes()).hexdigest()
    report["controls_path"] = str(args.controls)
    report["predictions_path"] = str(args.predictions)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(format_text(report))
    if args.out:
        print(f"\nfull report -> {args.out}")
    else:
        print("\n(full JSON report suppressed; pass --out to write it)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
