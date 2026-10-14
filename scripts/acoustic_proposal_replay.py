"""Replay saved proposals through phonetic/acoustic gates; private output on D:.

No cloud calls. Needs the separately owned contextvoice.resolve.proposal_gate.
References never enter inference. Saved records remain compatible with the
one-command future user-gold rescorer. Default limit is a bounded dev probe.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from contextvoice.acoustic_verify.proposal_bridge import (
    POLICY_ID,
    ProposalAcousticConfig,
    language_stratum,
    make_proposal_callback,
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
    private_path(path).write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def has_prior_context(item):
    provenance = item.get("context_provenance", {})
    return (
        provenance.get("status") == "inferred_prior_thread"
        and type(provenance.get("message_count")) is int
        and provenance["message_count"] > 0
        and provenance.get("sent_text_as_reference") is False
    )


def latency_stats(values):
    return {
        "n": len(values),
        "p50": float(np.percentile(values, 50)) if values else None,
        "p95": float(np.percentile(values, 95)) if values else None,
    }


@contextmanager
def replay_session(engine, output, *, warm=False):
    """Optional bounded cohort borrower; own process metadata contains no text."""
    state = {
        "worker": "s3-acoustic",
        "pid": os.getpid(),
        "status": "running",
        "retained_session": warm,
        "startup_ms": None,
    }
    write_json(output / "process.json", state)
    try:
        if warm:
            tick = time.perf_counter()
            # WhisperEngine.session() uses the mandatory shared gpu_lock().
            with engine.session():
                state["startup_ms"] = (time.perf_counter() - tick) * 1000
                write_json(output / "process.json", state)
                yield state
        else:
            yield state
    finally:
        state.update(status="closed", retained_session=False)
        write_json(output / "process.json", state)


def run(args):
    from contextvoice.asr.whisper import WhisperEngine
    from contextvoice.eval.runner import load_audio
    from contextvoice.resolve.proposal_gate import gate, proposal_spans

    corpus = private_path(args.corpus)
    output = private_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    all_manifest = list(rows(corpus / "manifest.jsonl"))
    if args.app_baselines:
        records = [
            record
            for item in all_manifest
            for record in (
                {
                    "id": item["id"],
                    "arm": "app-raw",
                    "engine_family": "app",
                    "status": "ok",
                    "text": item.get("transcription_text", item.get("original_text", "")),
                },
                {
                    "id": item["id"],
                    "arm": "app-post",
                    "engine_family": "app",
                    "status": "ok",
                    "text": item.get("post_processed_text", item.get("app_output_text", "")),
                },
            )
        ]
    else:
        records = list(rows(args.records))
    raw_index = {r["id"]: r for r in records if r.get("arm") == args.raw_arm}
    proposals = {r["id"]: r for r in records if r.get("arm") == args.arm}
    eligible_split = [r for r in all_manifest if r.get("split") == args.split]
    with_proposals = [r for r in eligible_split if r["id"] in proposals]
    with_context = [r for r in with_proposals if has_prior_context(r)]
    selected = with_context
    if args.language != "all":
        selected = [r for r in selected if r.get("language", "undetermined") == args.language]
    if args.changed_only:
        selected = [
            r
            for r in selected
            if proposals[r["id"]].get("text", "")
            != raw_index.get(r["id"], {}).get("text", r.get("original_text", ""))
        ]
    manifest = selected[: args.limit]
    cfg = ProposalAcousticConfig(lock_timeout=args.lock_timeout)
    engine = WhisperEngine(local_files_only=True, language=None, lock_timeout=args.lock_timeout)
    counts, statuses, latencies = Counter(), Counter(), []
    measured_latencies, scoring_latencies = [], []
    strata = {}
    write_json(
        output / "protocol.json",
        {
            "policy_id": POLICY_ID,
            "config": asdict(cfg),
            "manifest_sha256": hashlib.sha256((corpus / "manifest.jsonl").read_bytes()).hexdigest(),
            "selected_ids": [item["id"] for item in manifest],
            "split": args.split,
            "arm": args.arm,
            "raw_arm": args.raw_arm,
            "selection_used_labels": False,
            "cloud_calls": 0,
            "timing_concurrency": 1,
            "source_sha256": {
                relative: hashlib.sha256(
                    (Path(__file__).resolve().parents[1] / relative).read_bytes()
                ).hexdigest()
                for relative in (
                    "scripts/acoustic_proposal_replay.py",
                    "src/contextvoice/acoustic_verify/proposal_bridge.py",
                    "src/contextvoice/resolve/proposal_gate.py",
                )
            },
        },
    )
    # A fresh run directory is required so duplicate arms never silently append.
    cohort_tick = time.perf_counter()
    with (
        replay_session(engine, output, warm=args.warm_session) as session,
        (output / "records.jsonl").open("x", encoding="utf-8") as saved,
    ):
        for item in manifest:
            source = proposals[item["id"]]
            heard_record = raw_index.get(item["id"])
            heard = heard_record.get("text", "") if heard_record else item.get("original_text", "")
            language = language_stratum(
                item.get("transcription_text", item.get("original_text", heard)),
                item.get("language"),
            )
            stratum = strata.setdefault(language, Counter())
            stratum["items"] += 1
            base = {
                "id": item["id"],
                "split": item["split"],
                "language": language,
                "derived": True,
                "reference_vote": False,
                "hints": False,
                "engine_family": source.get("engine_family", "unknown"),
                "reference_exclude_families": sorted(
                    {
                        source.get("engine_family", "unknown"),
                        *source.get("reference_exclude_families", []),
                        *(
                            heard_record.get("reference_exclude_families", [])
                            if heard_record
                            else []
                        ),
                        heard_record.get("engine_family", "unknown")
                        if heard_record
                        else item.get("source", "app"),
                    }
                ),
            }
            tick = time.perf_counter()
            try:
                if time.perf_counter() - cohort_tick > args.max_wall_seconds:
                    raise ValueError("bounded cohort wall budget exhausted")
                if source.get("status") != "ok" or (
                    heard_record and heard_record.get("status") != "ok"
                ):
                    raise ValueError("saved source unavailable")
                context_path = private_path(corpus / "contexts" / (item["context_id"] + ".json"))
                context = json.loads(context_path.read_text(encoding="utf-8-sig"))
                ctx = ContextBundle(
                    terms=[Term(**t) for t in context.get("terms", [])],
                    summary=context.get("summary", ""),
                    snippets=context.get("snippets", []),
                )
                proposed = source["text"]
                from contextvoice.resolve.proposal_gate import GateConfig

                # Mixed/undetermined text is not passed to an English G2P gate.
                # It remains saved for later review without fabricated term misses.
                if language not in {"en", "nl"}:
                    for mode in ("phonetic", "acoustic"):
                        dependencies = base["reference_exclude_families"]
                        if mode == "acoustic":
                            dependencies = sorted({*dependencies, "whisper"})
                        saved.write(
                            json.dumps(
                                {
                                    **base,
                                    "arm": f"{args.arm}-gate-{mode}",
                                    "reference_exclude_families": dependencies,
                                    "text": heard,
                                    "status": "skipped",
                                    "metadata": {
                                        "reason": "unsupported_language",
                                        "neither_app_baseline_is_label": True,
                                    },
                                }
                            )
                            + "\n"
                        )
                    saved.flush()
                    stratum["language_skipped"] += 1
                    continue
                gate_config = GateConfig(language="nl" if language == "nl" else "en-us")
                phonetic = gate(heard, proposed, ctx, config=gate_config)
                audio, _duration = load_audio(private_path(corpus / item["audio"]))
                callback = make_proposal_callback(
                    audio,
                    Transcript(heard),
                    engine,
                    spans=proposal_spans(heard, proposed),
                    config=cfg,
                    language=language,
                )
                acoustic = gate(heard, proposed, ctx, acoustic=callback, config=gate_config)
                summary = callback.summary()
                statuses.update(summary["statuses"])
                counts.update(
                    {
                        "items": 1,
                        "proposals": len(phonetic.decisions),
                        "phonetic_accepted": sum(d.accepted for d in phonetic.decisions),
                        "acoustic_accepted": sum(d.accepted for d in acoustic.decisions),
                        "acoustic_measured": summary["measured"],
                        "changed_phonetic_outputs": phonetic.text != heard,
                        "changed_acoustic_outputs": acoustic.text != heard,
                        "different_gate_outputs": phonetic.text != acoustic.text,
                    }
                )
                latencies.append(summary["total_ms"])
                if summary["measured"]:
                    measured_latencies.append(summary["total_ms"])
                    scoring_latencies.append(summary["scoring_ms"])
                stratum.update(
                    {
                        "proposals": len(phonetic.decisions),
                        "acoustic_measured": summary["measured"],
                        "phonetic_accepted": sum(d.accepted for d in phonetic.decisions),
                        "acoustic_accepted": sum(d.accepted for d in acoustic.decisions),
                    }
                )
                for mode, result in (("phonetic", phonetic), ("acoustic", acoustic)):
                    dependencies = base["reference_exclude_families"]
                    if mode == "acoustic":
                        dependencies = sorted({*dependencies, "whisper"})
                    record = {
                        **base,
                        "arm": f"{args.arm}-gate-{mode}",
                        "text": result.text,
                        "status": "ok",
                        "reference_exclude_families": dependencies,
                        "client_latency_ms": result.latency_ms
                        if mode == "phonetic"
                        else summary["total_ms"] + result.latency_ms,
                        "latency_kind": "saved_text_gate_component_not_stop_editable",
                        "metadata": {
                            "raw_source": "saved_engine"
                            if heard_record
                            else "unchecked_app_baseline",
                            "transcription_text": item.get(
                                "transcription_text", item.get("original_text", "")
                            ),
                            "post_processed_text": item.get(
                                "post_processed_text", item.get("app_output_text", "")
                            ),
                            "neither_app_baseline_is_label": True,
                            "policy_id": POLICY_ID,
                            "gate_config": asdict(gate_config),
                            "decisions": result.to_dict()["decisions"],
                            "acoustic": summary if mode == "acoustic" else None,
                        },
                    }
                    saved.write(json.dumps(record, allow_nan=False) + "\n")
                saved.flush()
            except Exception:  # noqa: BLE001 -- native errors can echo private text.
                counts["failed_items"] += 1
                stratum["failed_items"] += 1
                for mode in ("phonetic", "acoustic"):
                    dependencies = base["reference_exclude_families"]
                    if mode == "acoustic":
                        dependencies = sorted({*dependencies, "whisper"})
                    saved.write(
                        json.dumps(
                            {
                                **base,
                                "arm": f"{args.arm}-gate-{mode}",
                                "reference_exclude_families": dependencies,
                                "status": "failed",
                                "text": heard,
                                "client_latency_ms": (time.perf_counter() - tick) * 1000,
                                "latency_kind": "saved_text_gate_component_not_stop_editable",
                                "metadata": {"error": "sanitized_replay_failure"},
                            }
                        )
                        + "\n"
                    )
                saved.flush()
    summary = {
        "worker": "s3-acoustic",
        "updated_utc": datetime.now(UTC).isoformat(),
        "policy_id": POLICY_ID,
        "config": asdict(cfg),
        "counts": dict(counts),
        "statuses": dict(statuses),
        "acoustic_component_ms": latency_stats(latencies),
        "measured_acoustic_component_ms": latency_stats(measured_latencies),
        "measured_forced_scoring_ms": latency_stats(scoring_latencies),
        "latency_scope": "All-clip distribution includes skips/abstentions; measured-only component includes model/session overhead; forced scoring excludes model/session overhead. None measures Stop -> editable.",
        "term_accuracy": None,
        "wer": None,
        "genuine_wrong_changes": None,
        "label_policy": "Coverage/new changes only. Accuracy deferred to independent silver or explicit user gold.",
        "stop_editable": "not measured",
        "cloud_calls": 0,
        "spend_usd": 0,
        "language_strata": {key: dict(value) for key, value in strata.items()},
        "context_coverage": {
            "split_items": len(eligible_split),
            "saved_proposal_items": len(with_proposals),
            "genuine_prior_context_items": len(with_context),
            "excluded_no_prior_context": len(with_proposals) - len(with_context),
        },
        "timing_concurrency": 1,
        "warm_session": args.warm_session,
        "session_startup_ms": session["startup_ms"],
        "cohort_wall_ms": (time.perf_counter() - cohort_tick) * 1000,
        "cohort_wall_budget_seconds": args.max_wall_seconds,
        "selection": {
            "policy": "manifest_order_date_split_prior_context_then_language_changed_filters",
            "changed_only": args.changed_only,
            "language": args.language,
            "available_after_filters": len(selected),
            "selected": len(manifest),
            "proposals_source": "unchecked_app_processed_baseline"
            if args.app_baselines
            else "saved_engine",
        },
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, allow_nan=False))
    return 0 if not counts["failed_items"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="D:/contextvoice-data/datasets/user-dictation-s3")
    parser.add_argument("--records")
    parser.add_argument("--arm", default="app-post")
    parser.add_argument("--raw-arm", default="raw-whisper")
    parser.add_argument(
        "--app-baselines",
        action="store_true",
        help="Compare unchecked app post-processing proposals against raw app text",
    )
    parser.add_argument("--changed-only", action="store_true")
    parser.add_argument(
        "--language", choices=["all", "en", "nl", "mixed", "undetermined"], default="all"
    )
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--lock-timeout", type=float, default=0)
    parser.add_argument(
        "--warm-session",
        action="store_true",
        help="Retain only this cohort's locked model; startup timed separately",
    )
    parser.add_argument("--max-wall-seconds", type=float, default=300)
    parser.add_argument(
        "--output", required=True, help="Fresh directory under D:/contextvoice-data"
    )
    args = parser.parse_args()
    if args.app_baselines:
        args.arm, args.raw_arm = "app-post", "app-raw"
    elif not args.records:
        parser.error("provide --records or --app-baselines")
    if not 1 <= args.limit <= 200:
        parser.error("limit must be in [1,200]")
    if not 1 <= args.max_wall_seconds <= 1800:
        parser.error("max wall seconds must be in [1,1800]")
    try:
        return run(args)
    except Exception:  # noqa: BLE001 -- keep private paths/text out of terminal errors.
        print("Replay unavailable; error sanitized. Check module dependencies and D: paths.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
