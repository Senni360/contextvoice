"""Tune on complete coding-control DEV pairs; score only a previously frozen policy."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from decoder_evaluate import load_context, read_jsonl

from contextvoice.decoder._chat import decoder_spent_usd
from contextvoice.decoder.controls import (
    BUDGET_USD,
    TAG,
    ControlsChat,
    conservative_config,
    matched_choice,
    matched_fusion,
)
from contextvoice.decoder.controls_cache import canonical_digest, file_digest, read_stage
from contextvoice.decoder.experiment import parse_acoustic_phones, parse_transcript
from contextvoice.decoder.metrics import summarize

ROOT = Path(__file__).resolve().parents[1]


def code_hashes():
    files = [Path(__file__)]
    for area in ("decoder", "fusion"):
        files.extend(sorted((ROOT / "src/contextvoice" / area).glob("*.py")))
    return {str(p.relative_to(ROOT)): file_digest(p) for p in files}


def context_hashes(contexts):
    return sorted({canonical_digest(asdict(ctx)) for ctx in contexts})


def policy_hashes(hashes):
    # Execution-wrapper fixes are auditable in each report. The exact frozen
    # decoder/fusion source and scalar policy still must match before scoring.
    normalized = {path.replace("\\", "/"): sha for path, sha in hashes.items()}
    return {path: sha for path, sha in normalized.items() if path.startswith("src/")}


def source_digest_variants(path):
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    # Git's Windows checkout may normalize line endings during rebase. Only
    # these equivalent byte encodings are permitted; any code edit fails closed.
    return {hashlib.sha256(value).hexdigest() for value in (raw, lf, lf.replace(b"\n", b"\r\n"))}


def policy_sources_match(frozen_hashes, *, reviewed_paths=()):
    frozen = policy_hashes(frozen_hashes)
    current = policy_hashes(code_hashes())
    return (
        bool(frozen)
        and frozen.keys() == current.keys()
        and all(
            path in reviewed_paths or expected in source_digest_variants(ROOT / path)
            for path, expected in frozen.items()
        )
    )


def rebind_reviewed_source(parent, prepared, args):
    """Reconfirm DEV after R8/R9; copy frozen scalars, never run a new grid."""
    records = [p[1] for p in prepared]
    contexts = [p[4] for p in prepared]
    if (
        args.split != "dev"
        or parent["tuning_split"] != "dev"
        or parent["model"] != args.model
        or parent["tag"] != TAG
        or parent["budget_usd"] != BUDGET_USD
        or parent["dev_ids"] != [p[0]["id"] for p in prepared]
        or parent["dev_audio_sha256"] != [p[1]["audio_sha256"] for p in prepared]
        or parent["manifest_sha256"] != file_digest(args.manifest)
        or parent["pairs_sha256"] != file_digest(args.pairs)
        or parent["identities"] != identities(records)
        or parent["context_sha256"] != context_hashes(contexts)
        or not policy_sources_match(
            parent["code_sha256"], reviewed_paths=("src/contextvoice/decoder/spans.py",)
        )
    ):
        raise ValueError("reviewed-source rebind requires unchanged complete DEV inputs and policy")
    restore_config(parent["config"])
    return {
        **parent,
        "code_sha256": code_hashes(),
        "parent_frozen": str(args.parent_frozen),
        "parent_frozen_sha256": file_digest(args.parent_frozen),
        "rebind_reason": "R8/R9 reviewed decoder boundary safety fix; every scalar threshold unchanged",
        "grid_inherited_from_parent": True,
    }


def identities(records):
    return {
        stage: sorted({canonical_digest(r["input_provenance"][stage]["identity"]) for r in records})
        for stage in ("asr", "phones")
    }


def load_pairs(manifest, pairs, split):
    labels = [r for r in read_jsonl(manifest) if r.get("split") == split]
    records = list(read_jsonl(pairs))
    by_id = {r["id"]: r for r in records}
    if not labels or len(by_id) != len(records):
        raise ValueError("empty manifest or duplicate acoustic IDs")
    if len({r["id"] for r in labels}) != len(labels) or set(by_id) != {r["id"] for r in labels}:
        raise ValueError("pairs must cover the complete selected manifest split exactly")
    prepared = []
    for label in labels:
        source = by_id[label["id"]]
        if source.get("split") != split or source.get("status") != "ok":
            raise ValueError("invalid acoustic split/status")
        path = manifest.parent / label["audio"]
        audio_sha = file_digest(path)
        if source["audio_sha256"] != audio_sha:
            raise ValueError("imported pair/audio identity mismatch")
        for stage, payload in (
            ("asr", source["transcript"]),
            ("phones", source["recognized_phones"]["phones"]),
        ):
            provenance = source["input_provenance"][stage]
            source_path = Path(provenance["path"])
            envelope = read_stage(source_path, stage, audio_sha)
            if (
                file_digest(source_path) != provenance["sha256"]
                or envelope["result"] != payload
                or envelope["key_inputs"]["identity"] != provenance["identity"]
            ):
                raise ValueError("imported pair differs from verified original acoustic cache")
        transcript = parse_transcript(source)
        phones = parse_acoustic_phones(source["recognized_phones"], audio_sha)
        ctx = load_context(manifest.parent, label.get("context_id", ""))
        prepared.append((label, source, transcript, phones, ctx))
    return prepared


def grid():
    # First-max tie behavior is deliberately stricter coverage, distance,
    # confidence and replacement threshold. No pilot TEST observation is input.
    return [
        conservative_config(
            min_phone_coverage=coverage,
            max_phone_distance=distance,
            max_asr_confidence=confidence,
            min_candidate_score=min(0.72, replacement),
            min_replace_score=replacement,
        )
        for coverage in (0.50, 0.15, 0.05)
        for distance in (0.20, 0.30, 0.40)
        for confidence in (0.65, 1.0)
        for replacement in (0.82, 0.72, 0.60)
    ]


def scored_row(label, source, ctx):
    return {
        "id": label["id"],
        "split": label["split"],
        "reference": label["text"],
        "target_terms": label.get("target_terms", []),
        "context_terms": [t.text for t in ctx.terms],
        "audio_sha256": source["audio_sha256"],
        "input_provenance": source["input_provenance"],
    }


def tune(prepared):
    if not any(p[0].get("target_terms") for p in prepared) or all(
        p[0].get("target_terms") for p in prepared
    ):
        raise ValueError("DEV calibration requires positive and negative real-phone clips")
    candidates = []
    for index, config in enumerate(grid()):
        rows = []
        for label, source, transcript, phones, ctx in prepared:
            rich, _, elapsed = matched_fusion(transcript, phones, ctx, config)
            row = scored_row(label, source, ctx)
            row["phone"] = {"text": rich.plain(), "latency_ms": elapsed}
            rows.append(row)
        summary = summarize(rows, "phone")
        objective = (summary["term_hits"] - 2 * summary["false_terms"], -summary["word_errors"])
        candidates.append({"config": asdict(config), "objective": objective, "summary": summary})
        print(json.dumps({"stage": "dev_grid", "index": index, "objective": objective}), flush=True)
    return max(candidates, key=lambda entry: tuple(entry["objective"])), candidates


def restore_config(raw):
    raw = {**raw, "ambiguous_spoken_forms": tuple(raw["ambiguous_spoken_forms"])}
    mode = raw.pop("mode")
    if mode != "conservative":
        raise ValueError("frozen semantic mode mismatch")
    return conservative_config(**raw)


def summarize_groups(rows, fields):
    return {
        group: {field: summarize(subset, field) for field in fields}
        for group, subset in (
            ("all", rows),
            ("positive", [r for r in rows if r["target_terms"]]),
            ("negative", [r for r in rows if not r["target_terms"]]),
        )
    }


def app_replay(path, transcript, phones, ctx, config, model, cached, *, phone_route, llm):
    """Actual app contract/waveform; injected recorded stages never load a model."""
    import soundfile as sf

    from contextvoice.app.pipeline import Pipeline, PipelineOptions
    from contextvoice.types import as_mono16k

    waveform, rate = sf.read(path, dtype="float32")
    waveform = as_mono16k(waveform, rate)

    def fusion(base, acoustic, context):
        return matched_fusion(base, acoustic, context, config)[0]

    def decoder(rich, ctx):
        return matched_choice(
            rich,
            ctx,
            model,
            config,
            phones=phone_route,
            chat_fn=cached,
            tag=TAG,
            budget_usd=BUDGET_USD,
        ).rich

    pipeline = Pipeline(
        SimpleNamespace(transcribe=lambda audio, context: transcript),
        phonetic=SimpleNamespace(recognize=lambda audio: phones) if phone_route else None,
        fusion=fusion,
        decoder=decoder if llm else None,
        options=PipelineOptions(model=model, allow_cloud=True),
        use_gpu_lock=False,
        auto_context=False,
    )
    began = time.perf_counter()
    result = pipeline.transcribe(waveform, 16000, ctx=ctx)
    return {
        "text": result.text,
        "latency_ms": (time.perf_counter() - began) * 1000,
        "status": "cached_app_replay",
        "result": result.to_dict(),
    }


def score(prepared, config, args, cached):
    rows, failures = [], []
    fields = ["baseline", "no_phone", "phone"]
    if args.llm:
        fields.extend(("no_phone_llm", "phone_llm"))
    if args.app:
        fields.extend(("app_no_phone", "app_phone"))
    for label, source, transcript, phones, ctx in prepared:
        row = scored_row(label, source, ctx)
        row["baseline"] = {
            "text": transcript.text,
            "latency_ms": transcript.latency_ms,
            "timing_source": "historical_asr",
        }
        for name, acoustic in (("no_phone", None), ("phone", phones)):
            rich, audit, elapsed = matched_fusion(transcript, acoustic, ctx, config)
            row[name] = {
                "text": rich.plain(),
                "latency_ms": elapsed,
                "status": "cached_postprocess",
            }
            row[name + "_semantic_audit"] = audit
            if args.llm:
                start = len(cached.events)
                result = matched_choice(
                    rich,
                    ctx,
                    args.model,
                    config,
                    phones=acoustic is not None,
                    chat_fn=cached,
                    tag=TAG,
                    budget_usd=BUDGET_USD,
                )
                row[name + "_llm"] = {
                    "text": result.rich.plain(),
                    "latency_ms": elapsed + result.latency_ms,
                    "status": result.status,
                    "decisions": result.decisions,
                    "chat_events": cached.events[start:],
                }
                if result.status.startswith("fallback:"):
                    failures.append(
                        {"id": label["id"], "method": name + "_llm", "status": result.status}
                    )
            if args.app:
                app = app_replay(
                    args.manifest.parent / label["audio"],
                    transcript,
                    phones,
                    ctx,
                    config,
                    args.model,
                    cached,
                    phone_route=acoustic is not None,
                    llm=args.llm,
                )
                expected = row[name + ("_llm" if args.llm else "")]["text"]
                if app["text"] != expected:
                    failures.append(
                        {"id": label["id"], "method": "app_" + name, "status": "output_mismatch"}
                    )
                row["app_" + name] = app
        rows.append(row)
        print(json.dumps({"id": row["id"], "stage": "scored"}), flush=True)
    return rows, fields, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("tune", "score", "rebind"), required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument(
        "--parent-frozen",
        type=Path,
        help="rebind reviewed R8/R9 source to unchanged DEV thresholds",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cache", type=Path, default=Path("D:/contextvoice-data/runs/decoder-controls/chat-cache")
    )
    parser.add_argument("--model", default="openai/gpt-4.1-mini")
    parser.add_argument("--llm", action="store_true")
    parser.add_argument(
        "--live", action="store_true", help="allow shared llm.chat cache misses, fixed $2 tag cap"
    )
    parser.add_argument("--app", action="store_true")
    parser.add_argument(
        "--context-transfer",
        action="store_true",
        help="DEV-only diagnostic in another corpus's independent contexts; keep every frozen scalar/identity",
    )
    args = parser.parse_args()
    for path in (args.frozen, args.output, args.cache):
        if not path.resolve().is_relative_to(Path("D:/contextvoice-data").resolve()):
            parser.error("all artifacts must live under D:/contextvoice-data")
    if args.output.exists() or (args.stage in ("tune", "rebind") and args.frozen.exists()):
        parser.error("refusing to overwrite frozen policies or measured reports")
    if args.stage in ("tune", "rebind") and args.split != "dev":
        parser.error("only DEV can tune")
    if args.model.startswith("ollama/"):
        parser.error("controls replay never authorizes GPU execution")
    if args.stage == "rebind" and args.parent_frozen is None:
        parser.error("reviewed-source rebind requires the original immutable frozen file")
    if args.context_transfer and (args.stage != "score" or args.split != "dev"):
        parser.error(
            "context transfer is a frozen DEV diagnostic only, never tuning or TEST selection"
        )
    prepared = load_pairs(args.manifest, args.pairs, args.split)
    records = [p[1] for p in prepared]
    contexts = [p[4] for p in prepared]
    if args.stage == "tune":
        selected, trials = tune(prepared)
        frozen = {
            "schema": 1,
            "tuning_split": "dev",
            "model": args.model,
            "tag": TAG,
            "budget_usd": BUDGET_USD,
            "dev_ids": [p[0]["id"] for p in prepared],
            "dev_audio_sha256": [p[1]["audio_sha256"] for p in prepared],
            "manifest_sha256": file_digest(args.manifest),
            "pairs_sha256": file_digest(args.pairs),
            "context_sha256": context_hashes(contexts),
            "identities": identities(records),
            "code_sha256": code_hashes(),
            "config": selected["config"],
            "grid": trials,
            "objective": "phone-only target hits - twice false terms; then fewer word errors; first strict grid tie",
            "selection": "complete DEV split, positive and negative; no TEST-driven policy selection",
            "semantic_policy": "shared orthographic-only allowlist; ambiguous spoken forms blocked; no semantic alias intent",
        }
        args.frozen.parent.mkdir(parents=True, exist_ok=True)
        args.frozen.write_text(json.dumps(frozen, indent=2, ensure_ascii=False), encoding="utf-8")
    elif args.stage == "rebind":
        parent = json.loads(args.parent_frozen.read_text(encoding="utf-8"))
        frozen = rebind_reviewed_source(parent, prepared, args)
        args.frozen.parent.mkdir(parents=True, exist_ok=True)
        args.frozen.write_text(json.dumps(frozen, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        frozen = json.loads(args.frozen.read_text(encoding="utf-8"))
        if (
            frozen["tuning_split"] != "dev"
            or frozen["model"] != args.model
            or frozen["tag"] != TAG
            or frozen["budget_usd"] != BUDGET_USD
            or not policy_sources_match(frozen["code_sha256"])
            or frozen["identities"] != identities(records)
            or (not args.context_transfer and frozen["context_sha256"] != context_hashes(contexts))
        ):
            parser.error(
                "frozen source/model/acoustic identity/context mismatch; do not retune on TEST"
            )
        if args.split == "test" and (
            set(frozen["dev_ids"]) & {p[0]["id"] for p in prepared}
            or set(frozen["dev_audio_sha256"]) & {p[1]["audio_sha256"] for p in prepared}
        ):
            parser.error("TEST overlaps DEV IDs or exact audio")
    config = restore_config(frozen["config"])
    cached = ControlsChat(args.cache, live=args.live)
    before = decoder_spent_usd(tag=TAG)
    rows, fields, failures = score(prepared, config, args, cached)
    report = {
        "schema": 1,
        "state": "incomplete" if failures else "complete",
        "stage": args.stage,
        "split": args.split,
        "model": args.model,
        "tag": TAG,
        "budget_usd": BUDGET_USD,
        "manifest": str(args.manifest),
        "manifest_sha256": file_digest(args.manifest),
        "pairs": str(args.pairs),
        "pairs_sha256": file_digest(args.pairs),
        "frozen": str(args.frozen),
        "frozen_sha256": file_digest(args.frozen),
        "attempted": len(prepared),
        "recognized_phone_rows": len(rows),
        "code_sha256": code_hashes(),
        "frozen_runner_matches": frozen["code_sha256"] == code_hashes(),
        "frozen_policy_source_matches": policy_sources_match(frozen["code_sha256"]),
        "config": asdict(config),
        "context_transfer": args.context_transfer,
        "context_sha256": context_hashes(contexts),
        "timing_note": "acoustic timings historical; postprocess/app timings replay; never fresh end-to-end latency",
        "summary": summarize_groups(rows, fields),
        "rows": rows,
        "failures": failures,
        "spend_delta_usd": decoder_spent_usd(tag=TAG) - before,
        "total_tag_spend_usd": decoder_spent_usd(tag=TAG),
        "chat_events": cached.events,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "summary": report["summary"],
                "failures": failures,
                "frozen_sha256": report["frozen_sha256"],
            },
            indent=2,
        )
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
