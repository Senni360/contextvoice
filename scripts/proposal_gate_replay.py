"""Offline saved-output replay. Private text never appears on stdout.

Inputs/outputs must be beneath D:/contextvoice-data. Reference labels are used
only AFTER gate execution for retrospective synthetic diagnostics. Normal saved
record replay reports changes/abstentions without making accuracy claims.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import median
from uuid import uuid4

from contextvoice.eval.metrics import contains_term, score_text
from contextvoice.resolve.proposal_gate import GateConfig, gate

ROOT = Path("D:/contextvoice-data")
PRIVATE61 = ROOT / "runs/s2-live-gen/t3-v7-private-v1"
DEFAULT_OUT = ROOT / "runs/s3-s-gate"
PROVENANCE = (
    "Engineering defaults inherited before replay: known=0.22, unknown=0.12, "
    "measured-acoustic=0.40; checked once on authored public synthetic fixtures. "
    "No threshold search or private-test review fitting."
)


def storage(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError("private artifacts require approved D storage")
    return path


def read(path):
    return json.loads(storage(path).read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in storage(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write(path, value, *, jsonl=False):
    path = storage(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    if jsonl:
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in value)
    else:
        text = json.dumps(value, ensure_ascii=False, indent=2)
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def latency(values):
    ordered = sorted(values)
    return {"n": len(values), "p50_ms": median(values) if values else None,
            "p95_ms": ordered[min(len(ordered)-1, int((len(ordered)-1)*0.95))] if values else None,
            "scope": "offline gate CPU only, excludes ASR/resolver/audio/UI; first call includes lazy G2P"}


def aggregate(results):
    return {"items": len(results), "changed_items": sum(r.text != r.heard for r in results),
            "accepted_spans": sum(d.accepted for r in results for d in r.decisions),
            "rejected_spans": sum(not d.accepted for r in results for d in r.decisions),
            "reasons": dict(Counter(d.reason for r in results for d in r.decisions)),
            "gate_latency": latency([r.latency_ms for r in results]),
            "genuine_wrong_changes": "not measured: user-gold review pending"}


def public_dev(output, config):
    fixture = Path(__file__).resolve().parents[1] / "tests/proposal_gate/public_dev.json"
    payload = json.loads(fixture.read_text(encoding="utf-8"))
    results = [gate(c["heard"], c["proposed"], {"terms": c.get("terms", [])}, config=config)
               for c in payload["cases"]]
    summary = aggregate(results)
    summary.update(exact_expected=sum(r.text == c["expected"] for c, r in zip(payload["cases"], results)),
                   provenance=payload["provenance"], fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
                   threshold_provenance=PROVENANCE, config=asdict(config))
    write(output / "public-dev.json", summary)
    return summary


def score_diagnostic(sources, texts):
    metrics = [score_text(sources[i]["item"]["text"], text,
                          sources[i]["item"]["target_terms"], sources[i]["item"]["fa_inventory"])
               for i, text in texts.items()]
    return {key: sum(getattr(m, key) for m in metrics) for key in
            ("target_hits", "target_count", "term_fa", "word_errors", "reference_words")}


def private61(output, config):
    frozen, generated = read(PRIVATE61 / "freeze.json"), rows(PRIVATE61 / "rows.jsonl")
    sources = {job["item"]["id"]: job for job in frozen["jobs"]}
    if len(sources) != 61 or sum(len(set(s["item"]["target_terms"])) for s in sources.values()) != 85:
        raise ValueError("frozen diagnostic denominators changed")
    # Prior-context eligibility is verified independently of output/reference scoring.
    for source in sources.values():
        item = source["item"]
        if item["message_id"] in item["prior_message_ids"]:
            raise ValueError("current message entered context")
    events = read(PRIVATE61 / "fa-events-private.json")
    output_rows, summaries = [], {}
    raw_texts = {i: s["raw"]["text"] for i, s in sources.items()}
    summaries["raw"] = {"retrospective_synthetic_metrics": score_diagnostic(sources, raw_texts)}
    for arm in sorted({r["arm"] for r in generated}):
        selected = [r for r in generated if r["arm"] == arm]
        if len(selected) != 61 or {r["id"] for r in selected} != set(sources):
            raise ValueError("saved arm coverage changed")
        gated, outputs, originals = [], {}, {}
        for row in selected:
            source = sources[row["id"]]
            proposed = row["result"]["text"]
            # Only raw text, proposed text and saved strictly prior context reach gate.
            result = gate(source["raw"]["text"], proposed, source["context"], config=config)
            gated.append(result)
            outputs[row["id"]], originals[row["id"]] = result.text, proposed
            output_rows.append({"id": row["id"], "arm": "gate-" + arm,
                                "text": result.text, "raw_text": result.heard,
                                "split": source["item"]["split"],
                                "label_tier": "retrospective_synthetic_diagnostic",
                                "status": "ok", "fallback": False,
                                "client_latency_ms": result.latency_ms, "gate": result.to_dict()})
        arm_events = [e for e in events if e["variant"] == arm and e["category"] == "real_wrong_term"]
        # This counts persistence of inherited sprint2 diagnoses. It is NOT user gold
        # and cannot classify newly introduced or differently spelled wrong edits.
        summary = aggregate(gated)
        summary.update(retrospective_synthetic_metrics=score_diagnostic(sources, outputs),
                       saved_ungated_metrics=score_diagnostic(sources, originals),
                       inherited_diagnosed_wrong_events=len(arm_events),
                       inherited_diagnosed_wrong_events_retained=sum(
                           contains_term(outputs[e["id"]], e["term"]) for e in arm_events),
                       inherited_event_count_scope="exact term survival only; synthetic retrospective, not user-voice gold")
        summaries[arm] = summary
    summary = {"scope": "61 distinct T3 messages rendered by synthetic voices, 85 written targets; sent text is not user-voice gold",
               "threshold_provenance": PROVENANCE, "config": asdict(config), "arms": summaries,
               "network_calls": 0, "gpu_used": False, "spent_usd": 0}
    write(output / "private61-records.jsonl", output_rows, jsonl=True)
    write(output / "private61-summary.json", summary)
    return summary


def saved_records(input_path, output, config):
    """Generic prepared records: id, raw_text, text, context? (strictly prior), arm?.

    No references/targets are consumed. The caller owns prior-context provenance.
    This output can be scored by the common future user-gold rescorer.
    """
    outputs, results = [], []
    for row in rows(input_path):
        if row.get("context_scope") != "strictly_prior":
            raise ValueError("prepared records require explicit strictly_prior context scope")
        result = gate(row["raw_text"], row["text"], row.get("context"), config=config)
        results.append(result)
        outputs.append({"id": row["id"], "arm": "gate-" + row.get("arm", "proposal"),
                        "text": result.text, "raw_text": result.heard, "split": row.get("split"),
                        "label_tier": row.get("label_tier", "unlabelled"), "status": "ok",
                        "fallback": False, "client_latency_ms": result.latency_ms,
                        "latency_kind": "offline_gate_cpu_component",
                        "engine_family": row.get("engine_family", "unknown"),
                        "reference_exclude_families": sorted(set(row.get("reference_exclude_families", [])) |
                                                             {row.get("engine_family", "unknown")} |
                                                             set(row.get("raw_engine_families", []))),
                        "reference_vote": False, "hints": True,
                        "gate": result.to_dict()})
    summary = aggregate(results)
    summary.update(config=asdict(config), threshold_provenance=PROVENANCE,
                   accuracy="not scored here; use independent silver or future user-gold scoring")
    write(output / "records.jsonl", outputs, jsonl=True)
    write(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["public-dev", "private61", "records"], required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    try:
        output, config = storage(args.output), GateConfig()
        if args.mode == "public-dev":
            summary = public_dev(output, config)
        elif args.mode == "private61":
            # Freeze engineering config on public fixtures before private input read.
            public_dev(output, config)
            summary = private61(output, config)
        else:
            if args.input is None:
                raise ValueError("records mode requires input")
            summary = saved_records(args.input, output, config)
        print(json.dumps(summary, ensure_ascii=True))
        return 0
    except Exception as exc:
        # Metrics/parser/backend errors may embed private input: do not print details.
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
