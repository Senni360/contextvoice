"""Replay saved proposals through phonetic/acoustic gates; private output on D:.

No cloud calls. Needs the separately owned contextvoice.resolve.proposal_gate.
References never enter inference. Saved records remain compatible with the
one-command future user-gold rescorer. Default limit is a bounded dev probe.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from contextvoice.acoustic_verify.proposal_bridge import (
    POLICY_ID, ProposalAcousticConfig, make_proposal_callback,
)
from contextvoice.types import ContextBundle, Term, Transcript

DATA_ROOT = Path("D:/contextvoice-data")


def private_path(value):
    path = Path(value).resolve()
    if not path.is_relative_to(DATA_ROOT.resolve()):
        raise ValueError("private input/output must be under D:/contextvoice-data")
    return path


def rows(path):
    with private_path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_json(path, value):
    private_path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n",
                                  encoding="utf-8")


def run(args):
    from contextvoice.asr.whisper import WhisperEngine
    from contextvoice.eval.runner import load_audio
    from contextvoice.resolve.proposal_gate import gate, proposal_spans

    corpus = private_path(args.corpus)
    output = private_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    records = list(rows(args.records))
    raw_index = {r["id"]: r for r in records if r.get("arm") == args.raw_arm}
    proposals = {r["id"]: r for r in records if r.get("arm") == args.arm}
    manifest = [r for r in rows(corpus / "manifest.jsonl") if r.get("split") == args.split]
    manifest = [r for r in manifest if r["id"] in proposals][:args.limit]
    cfg = ProposalAcousticConfig(lock_timeout=args.lock_timeout)
    engine = WhisperEngine(local_files_only=True)
    counts, statuses, latencies = Counter(), Counter(), []
    # A fresh run directory is required so duplicate arms never silently append.
    with (output / "records.jsonl").open("x", encoding="utf-8") as saved:
        for item in manifest:
            source = proposals[item["id"]]
            heard_record = raw_index.get(item["id"])
            heard = heard_record.get("text", "") if heard_record else item.get("original_text", "")
            base = {
                "id": item["id"], "split": item["split"],
                "engine_family": source.get("engine_family", "unknown"),
                "reference_exclude_families": sorted(set([
                    source.get("engine_family", "unknown"),
                    *source.get("reference_exclude_families", []),
                    *(heard_record.get("reference_exclude_families", []) if heard_record else []),
                    heard_record.get("engine_family", "unknown") if heard_record else item.get("source", "app"),
                ])),
            }
            tick = time.perf_counter()
            try:
                if source.get("status") != "ok" or (heard_record and heard_record.get("status") != "ok"):
                    raise ValueError("saved source unavailable")
                context_path = private_path(corpus / "contexts" / (item["context_id"] + ".json"))
                context = json.loads(context_path.read_text(encoding="utf-8-sig"))
                ctx = ContextBundle(terms=[Term(**t) for t in context.get("terms", [])],
                                    summary=context.get("summary", ""), snippets=context.get("snippets", []))
                proposed = source["text"]
                phonetic = gate(heard, proposed, ctx)
                audio = load_audio(private_path(corpus / item["audio"]))
                callback = make_proposal_callback(audio, Transcript(heard), engine,
                                                 spans=proposal_spans(heard, proposed), config=cfg)
                acoustic = gate(heard, proposed, ctx, acoustic=callback)
                summary = callback.summary()
                statuses.update(summary["statuses"])
                counts.update({"items": 1, "proposals": len(phonetic.decisions),
                               "phonetic_accepted": sum(d.accepted for d in phonetic.decisions),
                               "acoustic_accepted": sum(d.accepted for d in acoustic.decisions),
                               "acoustic_measured": summary["measured"],
                               "changed_phonetic_outputs": phonetic.text != heard,
                               "changed_acoustic_outputs": acoustic.text != heard,
                               "different_gate_outputs": phonetic.text != acoustic.text})
                latencies.append(summary["total_ms"])
                for mode, result in (("phonetic", phonetic), ("acoustic", acoustic)):
                    dependencies = base["reference_exclude_families"]
                    if mode == "acoustic":
                        dependencies = sorted(set([*dependencies, "whisper"]))
                    record = {**base, "arm": f"{args.arm}-gate-{mode}", "text": result.text,
                              "status": "ok", "reference_exclude_families": dependencies,
                              "client_latency_ms": result.latency_ms if mode == "phonetic" else summary["total_ms"] + result.latency_ms,
                              "latency_kind": "saved_text_gate_component_not_stop_editable",
                              "metadata": {"raw_source": "saved_engine" if heard_record else "unchecked_app_baseline",
                                           "policy_id": POLICY_ID, "decisions": result.to_dict()["decisions"],
                                           "acoustic": summary if mode == "acoustic" else None}}
                    saved.write(json.dumps(record, allow_nan=False) + "\n")
                saved.flush()
            except Exception:
                counts["failed_items"] += 1
                for mode in ("phonetic", "acoustic"):
                    saved.write(json.dumps({**base, "arm": f"{args.arm}-gate-{mode}",
                                            "status": "failed", "text": heard,
                                            "client_latency_ms": (time.perf_counter() - tick) * 1000,
                                            "latency_kind": "saved_text_gate_component_not_stop_editable",
                                            "metadata": {"error": "sanitized_replay_failure"}}) + "\n")
                saved.flush()
    summary = {
        "worker": "s3-acoustic", "updated_utc": datetime.now(UTC).isoformat(),
        "policy_id": POLICY_ID, "config": asdict(cfg), "counts": dict(counts),
        "statuses": dict(statuses), "acoustic_component_ms": {
            "n": len(latencies), "p50": float(np.percentile(latencies, 50)) if latencies else None,
            "p95": float(np.percentile(latencies, 95)) if latencies else None},
        "term_accuracy": None, "wer": None, "genuine_wrong_changes": None,
        "label_policy": "Coverage/new changes only. Accuracy deferred to independent silver or explicit user gold.",
        "stop_editable": "not measured", "cloud_calls": 0, "spend_usd": 0,
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, allow_nan=False))
    return 0 if not counts["failed_items"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="D:/contextvoice-data/datasets/user-dictation-s3")
    parser.add_argument("--records", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--raw-arm", default="raw-whisper")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--lock-timeout", type=float, default=0)
    parser.add_argument("--output", required=True, help="Fresh directory under D:/contextvoice-data")
    args = parser.parse_args()
    if not 1 <= args.limit <= 200:
        parser.error("limit must be in [1,200]")
    try:
        return run(args)
    except Exception:
        print("Replay unavailable; error sanitized. Check module dependencies and D: paths.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
