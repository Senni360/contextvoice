"""DEV110 calibration and frozen TEST scoring with a phone-independent common shortlist."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

from decoder_controls_protocol import (
    ROOT,
    code_hashes,
    context_hashes,
    identities,
    load_pairs,
    policy_sources_match,
    restore_config,
    scored_row,
    summarize_groups,
)
from decoder_evaluate import load_context

from contextvoice.decoder._chat import decoder_spent_usd
from contextvoice.decoder.controls import (
    BUDGET_USD,
    TAG,
    ControlsChat,
    conservative_config,
    matched_fusion,
)
from contextvoice.decoder.controls_cache import canonical_digest, file_digest
from contextvoice.decoder.matched import common_candidates, select_common

FIELDS = ("baseline", "aliases", "common_no_phone_llm", "common_phone_llm")


def fingerprint():
    return {**code_hashes(), str(Path(__file__).relative_to(ROOT)): file_digest(Path(__file__))}


def ensure_time(deadline):
    if datetime.now(UTC) >= datetime.fromisoformat(deadline):
        raise TimeoutError("sprint build stop reached")


def matched_grid():
    return [
        conservative_config(
            min_phone_coverage=coverage, max_phone_distance=distance, max_asr_confidence=confidence
        )
        for coverage in (0.50, 0.15, 0.05)
        for distance in (0.20, 0.30)
        for confidence in (0.65, 1.0)
    ]


def app_replay(path, transcript, phones, ctx, config, model, cached, phone_route):
    import soundfile as sf

    from contextvoice.app.pipeline import Pipeline, PipelineOptions
    from contextvoice.types import as_mono16k

    waveform, rate = sf.read(path, dtype="float32")

    def fusion(base, acoustic, context):
        return replace(common_candidates(base, context, config), phones=acoustic)

    def decoder(rich, ctx):
        return select_common(
            rich,
            rich.phones,
            ctx,
            config,
            model,
            phone_route=phone_route,
            chat_fn=cached,
            tag=TAG,
            budget_usd=BUDGET_USD,
        )[0].rich

    pipeline = Pipeline(
        SimpleNamespace(transcribe=lambda audio, context: transcript),
        phonetic=SimpleNamespace(recognize=lambda audio: phones) if phone_route else None,
        fusion=fusion,
        decoder=decoder,
        options=PipelineOptions(model=model, allow_cloud=True),
        use_gpu_lock=False,
        auto_context=False,
    )
    began = time.perf_counter()
    result = pipeline.transcribe(as_mono16k(waveform, rate), 16000, ctx=ctx)
    return {
        "text": result.text,
        "latency_ms": (time.perf_counter() - began) * 1000,
        "status": "cached_app_replay",
        "result": result.to_dict(),
    }


def evaluate(prepared, config, args, cached, *, with_app=False):
    rows, failures = [], []
    for label, source, transcript, phones, ctx in prepared:
        ensure_time(args.deadline_utc)
        began = time.perf_counter()
        common = common_candidates(transcript, ctx, config)
        common_ms = (time.perf_counter() - began) * 1000
        # No reference/target enters common_candidates, select_common or prompts.
        inventory = asdict(common)["spans"]
        predictions = {}
        predictions["baseline"] = {
            "text": transcript.text,
            "latency_ms": transcript.latency_ms,
            "timing_source": "historical_asr",
        }
        aliases, _, elapsed = matched_fusion(transcript, None, ctx, config)
        predictions["aliases"] = {"text": aliases.plain(), "latency_ms": elapsed}
        for name, route in (("common_no_phone_llm", False), ("common_phone_llm", True)):
            ensure_time(args.deadline_utc)
            start = len(cached.events)
            result, local_audit = select_common(
                common,
                phones,
                ctx,
                config,
                args.model,
                phone_route=route,
                chat_fn=cached,
                tag=TAG,
                budget_usd=BUDGET_USD,
            )
            predictions[name] = {
                "text": result.rich.plain(),
                "latency_ms": common_ms + result.latency_ms,
                "status": result.status,
                "decisions": result.decisions,
                "chat_events": cached.events[start:],
                "local_phone_audit": local_audit,
                "common_inventory_sha256": canonical_digest(inventory),
            }
            if result.status.startswith("fallback:"):
                failures.append({"id": label["id"], "method": name, "status": result.status})
            if with_app:
                start = len(cached.events)
                app = app_replay(
                    args.manifest.parent / label["audio"],
                    transcript,
                    phones,
                    ctx,
                    config,
                    args.model,
                    cached,
                    route,
                )
                app["chat_events"] = cached.events[start:]
                predictions["app_" + name] = app
                if app["text"] != result.rich.plain():
                    failures.append(
                        {"id": label["id"], "method": "app_" + name, "status": "output_mismatch"}
                    )
        row = scored_row(label, source, ctx)
        row.update(predictions)
        row["common_inventory"] = inventory
        row["common_generation_ms"] = common_ms
        rows.append(row)
        print(json.dumps({"id": label["id"], "stage": "matched_scored"}), flush=True)
    fields = (*FIELDS, "app_common_no_phone_llm", "app_common_phone_llm") if with_app else FIELDS
    return {
        "rows": rows,
        "failures": failures,
        "summary": summarize_groups(rows, fields),
        "state": "complete" if not failures else "incomplete",
    }


def admissible_trial(report):
    if report["state"] != "complete":
        return False
    negative = report["summary"]["negative"]
    return all(
        negative[method]["false_terms"]
        <= min(negative["baseline"]["false_terms"], negative["aliases"]["false_terms"])
        and negative[method]["word_errors"]
        <= min(negative["baseline"]["word_errors"], negative["aliases"]["word_errors"])
        for method in ("common_no_phone_llm", "common_phone_llm")
    )


def objective(report):
    summary = report["summary"]["all"]["common_phone_llm"]
    return summary["term_hits"] - 2 * summary["false_terms"], -summary["word_errors"]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("tune", "score"), required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    for name in ("manifest", "pairs", "frozen", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--cache", type=Path, default=Path("D:/contextvoice-data/runs/decoder-controls/chat-cache")
    )
    parser.add_argument("--model", default="openai/gpt-4.1-mini")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--app", action="store_true")
    parser.add_argument("--deadline-utc", default="2026-10-12T19:20:00Z")
    args = parser.parse_args()
    for path in (args.frozen, args.output, args.cache):
        if not path.resolve().is_relative_to(Path("D:/contextvoice-data").resolve()):
            parser.error("all artifacts must live under D:/contextvoice-data")
    if args.output.exists() or (args.stage == "tune" and args.frozen.exists()):
        parser.error("refusing to overwrite frozen policies or measured evidence")
    if args.stage == "tune" and args.split != "dev":
        parser.error("only DEV may tune")
    if args.model.startswith("ollama/"):
        parser.error("matched cached replay has no GPU authorization path")
    prepared = load_pairs(args.manifest, args.pairs, args.split)
    cached = ControlsChat(args.cache, live=args.live)
    before = decoder_spent_usd(tag=TAG)
    if args.stage == "tune":
        if len(prepared) != 110 or sum(not p[0].get("target_terms") for p in prepared) != 46:
            parser.error("calibration requires complete DEV64 plus all original 46 negatives")
        trials, best = [], None
        for index, config in enumerate(matched_grid()):
            report = evaluate(prepared, config, args, cached)
            write(args.output.with_name(args.output.stem + f".trial-{index}.json"), report)
            trial = {
                "config": asdict(config),
                "admissible": admissible_trial(report),
                "objective": objective(report),
                "summary": report["summary"],
                "failures": report["failures"],
            }
            trials.append(trial)
            if trial["admissible"] and (
                best is None or tuple(trial["objective"]) > tuple(best["objective"])
            ):
                best = trial
            print(
                json.dumps(
                    {
                        "stage": "trial_complete",
                        "index": index,
                        "admissible": trial["admissible"],
                        "objective": trial["objective"],
                        "tag_spend_usd": decoder_spent_usd(tag=TAG),
                    }
                ),
                flush=True,
            )
        if best is None:
            write(args.output, {"state": "no_admissible_DEV_policy", "trials": trials})
            return 1
        catalog = [
            load_context(args.manifest.parent, p.stem)
            for p in sorted((args.manifest.parent / "contexts").glob("*.json"))
        ]
        frozen = {
            "schema": 1,
            "tuning_split": "dev",
            "model": args.model,
            "tag": TAG,
            "budget_usd": BUDGET_USD,
            "protocol": "nonpilot-DEV64-plus-original-control46; common-independent-candidates",
            "config": best["config"],
            "dev_ids": [p[0]["id"] for p in prepared],
            "dev_audio_sha256": [p[1]["audio_sha256"] for p in prepared],
            "manifest_sha256": file_digest(args.manifest),
            "pairs_sha256": file_digest(args.pairs),
            "allowed_context_sha256": context_hashes(catalog),
            "identities": identities([p[1] for p in prepared]),
            "code_sha256": fingerprint(),
            "frozen_at_utc": datetime.now(UTC).isoformat(),
            "trials": trials,
            "objective": "require both routes' negative FA/WER no worse than ASR/aliases; maximize phone LLM hits-2*FA then fewer errors; strict first tie",
        }
        write(args.frozen, frozen)
    else:
        frozen = json.loads(args.frozen.read_text(encoding="utf-8"))
        if (
            frozen["tuning_split"] != "dev"
            or frozen["model"] != args.model
            or frozen["tag"] != TAG
            or frozen["budget_usd"] != BUDGET_USD
            or not policy_sources_match(frozen["code_sha256"])
            or frozen["identities"] != identities([p[1] for p in prepared])
            or not set(context_hashes([p[4] for p in prepared])).issubset(
                frozen["allowed_context_sha256"]
            )
        ):
            parser.error("frozen source/model/context/acoustic identities mismatch")
        if args.split == "test" and (
            set(frozen["dev_ids"]) & {p[0]["id"] for p in prepared}
            or set(frozen["dev_audio_sha256"]) & {p[1]["audio_sha256"] for p in prepared}
        ):
            parser.error("TEST overlaps DEV ID or exact audio")
    config = restore_config(frozen["config"])
    report = evaluate(prepared, config, args, cached, with_app=args.app)
    report.update(
        {
            "stage": args.stage,
            "split": args.split,
            "model": args.model,
            "tag": TAG,
            "budget_usd": BUDGET_USD,
            "config": asdict(config),
            "manifest": str(args.manifest),
            "manifest_sha256": file_digest(args.manifest),
            "pairs": str(args.pairs),
            "pairs_sha256": file_digest(args.pairs),
            "frozen": str(args.frozen),
            "frozen_sha256": file_digest(args.frozen),
            "code_sha256": fingerprint(),
            "spend_delta_usd": decoder_spent_usd(tag=TAG) - before,
            "total_tag_spend_usd": decoder_spent_usd(tag=TAG),
            "chat_events": cached.events,
            "timing_note": "recorded acoustics; LLM stage includes live/cache calls as labeled; app wall is cache replay, never fresh E2E",
        }
    )
    write(args.output, report)
    print(
        json.dumps(
            {
                "state": report["state"],
                "summary": report["summary"],
                "frozen_sha256": report["frozen_sha256"],
                "tag_spend_usd": report["total_tag_spend_usd"],
            },
            indent=2,
        )
    )
    return 0 if report["state"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
