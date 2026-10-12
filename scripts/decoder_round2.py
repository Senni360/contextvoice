"""Dev-only tuning then frozen held-out scoring with auditable real-phone ablations."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

from decoder_evaluate import load_context, read_jsonl

from contextvoice.decoder._chat import decoder_spent_usd
from contextvoice.decoder.experiment import (
    acoustic_candidates,
    candidate_audit,
    eligibility_audit,
    no_phone_candidates,
    no_phone_choice,
    parse_acoustic_phones,
    parse_transcript,
    phone_choice,
    policy,
)
from contextvoice.decoder.metrics import summarize
from contextvoice.decoder.rescore import NBestRescorer
from contextvoice.decoder.spans import ConstrainedSpanDecoder
from contextvoice.llm import ChatResult, chat
from contextvoice.types import ContextBundle, PhoneSeq, Term

TAG = "decoder-real"


class CachedChat:
    """Cache exact model requests; report replay separately from network latency."""

    def __init__(self, directory):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.events = []

    def __call__(self, messages, **kwargs):
        if kwargs["tag"] != TAG or kwargs["budget_usd"] != 4:
            raise ValueError("round-two requires its fixed shared-client budget")
        key = hashlib.sha256(
            json.dumps([messages, kwargs], sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        path = self.directory / f"{key}.json"
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
            self.events.append(
                {"key": key, "cache_hit": True, "historical_network_ms": record["latency_ms"]}
            )
            return ChatResult(**record)
        result = chat(messages, **kwargs)
        path.write_text(json.dumps(asdict(result), ensure_ascii=False), encoding="utf-8")
        self.events.append({"key": key, "cache_hit": False, "network_ms": result.latency_ms})
        return result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def phone_record(directory, utterance_id, audio_hash):
    if directory is None:
        return None, {"status": "missing:no_sidecar"}
    paths = list(directory.glob(f"**/phones/{utterance_id}.json"))
    if not paths:
        return None, {"status": "missing:no_utterance"}
    path = min(paths)
    raw = json.loads(path.read_text(encoding="utf-8"))
    phones = parse_acoustic_phones(raw, audio_hash)
    return phones, {
        "status": "recognized",
        "path": str(path),
        "sha256": digest(path),
        "model_id": raw["model_id"],
        "engine": phones.engine,
        "phone_count": len(phones.phones),
        "latency_ms": phones.latency_ms,
    }


def stage(text, latency=0, status="ok", **extra):
    return {"text": text, "latency_ms": latency, "status": status, **extra}


def measured_fusion(transcript, phones, ctx, config):
    began = time.perf_counter()
    rich = acoustic_candidates(transcript, phones, ctx, config)
    return rich, (time.perf_counter() - began) * 1000


def tuning_key(rows, field):
    summary = summarize(rows, field)
    # Predeclared loss: reward one target recovery, penalize a false term twice.
    return (
        summary["term_hits"] - 2 * summary["term_fa_per_utterance"] * len(rows),
        -summary["word_errors"],
    )


def select_nbest(result, weight):
    scores = result.scores
    if not scores:
        return result.transcript.text
    chosen = max(
        (r for r in scores if r["eligible"]),
        key=lambda r: (r["asr_score"] + weight * r["llm_score"], -r["id"]),
    )
    return chosen["text"]


def different_context(ctx, contexts):
    """Choose a different context independently of reference labels."""
    texts = {t.text for t in ctx.terms}
    return next(
        (c for c in contexts if {t.text for t in c.terms} != texts),
        ContextBundle(
            [Term("deleteDatabase", source="negative-control")],
            summary="Gardening: transplant tomatoes and prune shrubs.",
        ),
    )


def variant_summary(rows, field):
    # Wrong-context injections must count even if absent from the true context.
    adjusted = [
        {
            **r,
            "context_terms": sorted(
                set(r["context_terms"]) | set(r[field].get("supplied_context_terms", []))
            ),
        }
        for r in rows
        if field in r
    ]
    return summarize(adjusted, field)


def constraint_score(decisions):
    distances = [
        c["distance"]
        for d in decisions
        for c in d["admissible"]
        if c["id"] == d["candidate_id"] and c.get("distance") is not None
    ]
    return 1 - sum(distances) / len(distances) if distances else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--hypotheses", type=Path, required=True)
    parser.add_argument("--phones", type=Path)
    parser.add_argument("--stage", choices=["tune", "score"], required=True)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--model", default="openai/gpt-4.1-mini")
    parser.add_argument(
        "--cache", type=Path, default=Path("D:/contextvoice-data/runs/decoder-real/chat-cache")
    )
    args = parser.parse_args()
    for path in (args.output, args.frozen, args.cache):
        if not path.resolve().is_relative_to(Path("D:/contextvoice-data").resolve()):
            parser.error("all artifacts must live under D:/contextvoice-data")
    if args.stage == "tune" and args.split != "dev":
        parser.error("tuning may access dev only")
    if args.model.startswith("ollama/"):
        parser.error("local GPU LLM scheduling has not been authorized")
    frozen = None
    if args.stage == "score":
        frozen = json.loads(args.frozen.read_text(encoding="utf-8"))
        if frozen["model"] != args.model or frozen["tuning_split"] != "dev":
            parser.error("frozen model/dev provenance mismatch")
    cached = CachedChat(args.cache)
    options = {"chat_fn": cached, "tag": TAG, "budget_usd": 4}
    before = decoder_spent_usd(tag=TAG)
    records = {r["id"]: r for r in read_jsonl(args.hypotheses)}
    selected = [r for r in read_jsonl(args.manifest) if r.get("split") == args.split][: args.limit]
    if args.split == "test" and frozen and set(frozen["dev_ids"]) & {r["id"] for r in selected}:
        parser.error("test IDs overlap tuning IDs")
    if args.phones and frozen and frozen["recognized_phone_rows"] == 0:
        parser.error("phone scoring requires a policy tuned on recognized dev phones")
    contexts = [load_context(args.manifest.parent, r.get("context_id", "")) for r in selected]
    grid = (
        [
            (d, s, g, c)
            for c in (0.50, 0.15, 0.05)
            for d in (0.20, 0.30, 0.40)
            for s in (0.60, 0.72, 0.82)
            for g in (0.0, 0.04, 0.10)
        ]
        if args.stage == "tune"
        else []
    )
    rows, failures, prepared = [], [], []
    for index, label in enumerate(selected):
        try:
            record = records[label["id"]]
            transcript = parse_transcript(record)
            audio_path = args.manifest.parent / label["audio"]
            if record["audio_sha256"] != digest(audio_path):
                raise ValueError("ASR audio hash does not match manifest")
            phones, provenance = phone_record(args.phones, label["id"], record["audio_sha256"])
            if args.phones and phones is None:
                raise ValueError("requested recognized-phone experiment lacks this row")
            ctx = contexts[index]
            row = {
                "id": label["id"],
                "reference": label["text"],
                "target_terms": label.get("target_terms", []),
                "split": args.split,
                "context_terms": [t.text for t in ctx.terms],
                "context_sources": sorted({t.source for t in ctx.terms}),
                "baseline": stage(transcript.text, transcript.latency_ms),
                "audio_sha256": record["audio_sha256"],
                "phone_provenance": provenance,
                "asr_engine": transcript.engine,
                "nbest_count": len(transcript.nbest),
                "default_phone_eligibility": eligibility_audit(transcript, phones, 0.50),
            }
            event_start = len(cached.events)
            nbest = NBestRescorer(args.model, **options).rescore(transcript, ctx)
            row["prepare_llm_cache_events"] = cached.events[event_start:]
            weight = frozen["nbest_weight"] if frozen else 0.35
            row["nbest"] = stage(
                select_nbest(nbest, weight), nbest.latency_ms, nbest.status, scores=nbest.scores
            )
            row["nbest"]["chat_events"] = row["prepare_llm_cache_events"]
            for w in (0.0, 0.35, 0.75, 1.25, 2.0):
                row[f"weight_{w}"] = stage(select_nbest(nbest, w))
            for params in grid:
                rich, elapsed = measured_fusion(transcript, phones, ctx, policy(*params))
                row[f"policy_{params}"] = stage(rich.plain(), elapsed)
            rows.append(row)
            prepared.append((transcript, phones, ctx, different_context(ctx, contexts)))
            print(
                json.dumps(
                    {"id": label["id"], "stage": "prepared", "phones": provenance["status"]}
                ),
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 -- redact exception payloads.
            failures.append({"id": label["id"], "error": type(exc).__name__})
    if not rows:
        parser.error("no usable records")
    if args.stage == "tune":
        best_weight = max(
            (0.0, 0.35, 0.75, 1.25, 2.0), key=lambda w: tuning_key(rows, f"weight_{w}")
        )
        best_policy = max(grid, key=lambda p: tuning_key(rows, f"policy_{p}"))
        frozen = {
            "tuning_split": "dev",
            "model": args.model,
            "tag": TAG,
            "manifest_sha256": digest(args.manifest),
            "dev_ids": [r["id"] for r in rows],
            "recognized_phone_rows": sum(
                r["phone_provenance"]["status"] == "recognized" for r in rows
            ),
            "nbest_weight": best_weight,
            "phone_policy": best_policy,
            "objective": "term_hits - 2 * false_terms; then fewer word errors; conservative grid tie order",
            "grid": [{"params": p, "summary": summarize(rows, f"policy_{p}")} for p in grid],
            "nbest_grid": [
                {"weight": w, "summary": summarize(rows, f"weight_{w}")}
                for w in (0.0, 0.35, 0.75, 1.25, 2.0)
            ],
        }
        args.frozen.parent.mkdir(parents=True, exist_ok=True)
        args.frozen.write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    config = policy(*frozen["phone_policy"])
    variants = [
        "baseline",
        "nbest",
        "context_exact",
        "context_llm",
        "phone_only",
        "phone_default",
        "phone_llm",
        "phone_llm_terms",
        "phone_llm_summary",
        "phone_llm_no_selection_context",
        "nbest_no_context",
        "wrong_context",
        "reversed_phone_control",
    ]
    for row, (transcript, phones, ctx, wrong) in zip(rows, prepared, strict=True):
        row["nbest"]["text"] = select_nbest(
            type("Scores", (), {"scores": row["nbest"]["scores"], "transcript": transcript})(),
            frozen["nbest_weight"],
        )
        start_events = len(cached.events)
        began = time.perf_counter()
        lexical = no_phone_candidates(transcript, ctx)
        row["context_exact"] = stage(lexical.plain(), (time.perf_counter() - began) * 1000)
        event_start = len(cached.events)
        context_result = no_phone_choice(lexical, ctx, args.model, **options)
        row["context_llm"] = stage(
            context_result.rich.plain(),
            context_result.latency_ms,
            context_result.status,
            decisions=context_result.decisions,
            chat_events=cached.events[event_start:],
        )
        rich, elapsed = measured_fusion(transcript, phones, ctx, config)
        row["phone_only"] = stage(
            rich.plain(), elapsed, "recognized" if phones else "abstained:missing_phones"
        )
        row["phone_candidates"] = candidate_audit(rich)
        row["research_phone_eligibility"] = eligibility_audit(
            transcript, phones, config.min_phone_coverage
        )
        event_start = len(cached.events)
        default_result = ConstrainedSpanDecoder(args.model, **options).transcribe(
            transcript, phones, ctx
        )
        row["phone_default"] = stage(
            default_result.rich.plain(),
            default_result.latency_ms,
            default_result.status,
            decisions=default_result.decisions,
            chat_events=cached.events[event_start:],
        )
        for name, selection_ctx in (
            ("phone_llm", ctx),
            ("phone_llm_terms", ContextBundle(terms=ctx.terms)),
            ("phone_llm_summary", ContextBundle(snippets=ctx.snippets, summary=ctx.summary)),
            ("phone_llm_no_selection_context", ContextBundle()),
        ):
            event_start = len(cached.events)
            result = phone_choice(rich, selection_ctx, args.model, config, **options)
            row[name] = stage(
                result.rich.plain(),
                elapsed + result.latency_ms,
                result.status,
                decisions=result.decisions,
                phonetic_constraint_score=constraint_score(result.decisions),
                chat_events=cached.events[event_start:],
            )
        event_start = len(cached.events)
        result = NBestRescorer(args.model, llm_weight=frozen["nbest_weight"], **options).rescore(
            transcript, None
        )
        row["nbest_no_context"] = stage(result.transcript.text, result.latency_ms, result.status)
        row["nbest_no_context"]["chat_events"] = cached.events[event_start:]
        wrong_rich = no_phone_candidates(transcript, wrong)
        event_start = len(cached.events)
        result = no_phone_choice(wrong_rich, wrong, args.model, **options)
        row["wrong_context"] = stage(
            result.rich.plain(),
            result.latency_ms,
            result.status,
            supplied_context_terms=[t.text for t in wrong.terms],
            chat_events=cached.events[event_start:],
        )
        reversed_phones = (
            PhoneSeq(
                [
                    replace(p, symbol=q.symbol)
                    for p, q in zip(phones.phones, reversed(phones.phones), strict=True)
                ],
                engine="negative-control:reversed-recognized-symbols",
            )
            if phones
            else None
        )
        reversed_rich, reversed_ms = measured_fusion(transcript, reversed_phones, ctx, config)
        result = phone_choice(reversed_rich, ctx, args.model, config, **options)
        row["reversed_phone_control"] = stage(
            result.rich.plain(),
            reversed_ms + result.latency_ms,
            result.status,
            decisions=result.decisions,
        )
        row["llm_cache_events"] = cached.events[start_events:]
        for variant in variants:
            row[variant]["metrics"] = variant_summary([row], variant)
        for key in list(row):
            if key.startswith(("weight_", "policy_")):
                del row[key]
        print(json.dumps({"id": row["id"], "stage": "scored"}), flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "manifest": str(args.manifest),
            "manifest_sha256": digest(args.manifest),
            "split": args.split,
            "model": args.model,
            "tag": TAG,
            "selection": "first N split-filtered manifest rows, no label-based selection",
            "stage": args.stage,
            "frozen": str(args.frozen),
            "frozen_sha256": digest(args.frozen),
            "attempted": len(selected),
            "succeeded": len(rows),
            "completed_rows": sum(all(v in r for v in variants) for r in rows),
            "state": "complete" if all(all(v in r for v in variants) for r in rows) else "running",
            "coverage": len(rows) / len(selected),
            "phone_policy": asdict(config),
            "nbest_weight": frozen["nbest_weight"],
            "code_sha256": {
                str(p): digest(p)
                for p in (
                    Path(__file__),
                    Path(__file__).parents[1] / "src/contextvoice/decoder/spans.py",
                    Path(__file__).parents[1] / "src/contextvoice/decoder/experiment.py",
                    Path(__file__).parents[1] / "src/contextvoice/fusion/matcher.py",
                )
            },
            "metrics": "shared eval.metrics: word-bounded case-sensitive TermAcc/FA; NFKC/lowercase/Unicode-punctuation WER; stage timings, not fresh E2E",
            "recognized_phone_rows": sum(
                r["phone_provenance"]["status"] == "recognized" for r in rows
            ),
            "spend_delta_usd": decoder_spent_usd(tag=TAG) - before,
            "summary": {
                v: variant_summary([r for r in rows if all(k in r for k in variants)], v)
                for v in variants
            },
            "rows": rows,
            "failures": failures,
        }
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "summary": report["summary"],
                "recognized_phone_rows": report["recognized_phone_rows"],
                "spend_delta_usd": report["spend_delta_usd"],
                "failures": failures,
            },
            indent=2,
        )
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
