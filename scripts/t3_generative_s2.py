"""Frozen private T3 text-only evaluation; stdout contains aggregate numbers only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from filelock import FileLock

from contextvoice import llm
from contextvoice.eval.metrics import contains_term, false_context_terms, score_text
from contextvoice.resolve.generative import (
    SCHEMA,
    SYSTEM,
    GenerativeConfig,
    GenerativeResolver,
    build_messages,
)
from contextvoice.types import ContextBundle, Term, Transcript, WordHyp

DATA = Path("D:/contextvoice-data/runs/s2-t3/real-messages-synthetic-voices-v7")
CACHE = Path("D:/contextvoice-data/runs/s2-eval/t3-v7-private-v1")
OUT = Path("D:/contextvoice-data/runs/s2-live-gen/t3-v7-private-v1")
PUBLIC = Path("D:/contextvoice-data/runs/s2-x-wildcard")
TAG = "s2-live-gen"
PUBLIC_TERMS = {
    "users",
    "Users",
    "docs",
    "models",
    "T3",
    "t3",
    "Whisper",
    "Gemma",
    "EmbeddingGemma",
    "EmbeddingGemma 2",
    "claude",
    "Claude",
    "OpenAI",
    "CPU",
    "GPU",
    "ASR",
    "TTS",
    "API",
    "LLM",
    "JSON",
    "MCP",
    "WER",
    "whisper",
    "gemma",
    "model",
    "Model",
    "Gemini",
    "gemini",
    "Codex",
    "codex",
    "Sol",
    "sol",
    "Flash",
    "flash",
    "Lite",
    "lite",
    "Python",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def append(path, value):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def private_directory(path):
    resolved = path.resolve()
    if resolved.drive.lower() != "d:" or not resolved.is_relative_to(Path("D:/contextvoice-data")):
        raise ValueError("private artifacts require approved D storage")
    return resolved


def transcript(value):
    return Transcript(
        value["text"],
        words=[WordHyp(**w) for w in value.get("words", [])],
        engine=value.get("engine", ""),
        nbest=[],
        latency_ms=value.get("latency_ms", 0),
    )


def bundle(value):
    return ContextBundle(
        terms=[Term(**t) for t in value["terms"]],
        summary=value.get("summary", ""),
        snippets=value.get("snippets", []),
    )


def policies():
    full = read(PUBLIC / "freeze.json")["policies"]["single"]
    fast = read(PUBLIC / "round2/dev-flash-spans-freeze.json")
    full_cfg = read(PUBLIC / "round2/fresh-frozen-sol/policy.json")["config"]
    fast_cfg = fast["dev_summary"]["policy"]["config"]
    if (
        full["system"] != SYSTEM
        or full["model"] != full_cfg["model"]
        or full["max_tokens"] != full_cfg["output_tokens"]
        or full["reasoning"] != {"effort": "low"}
        or full["temperature"] != 0
        or full_cfg["mode"] != "full"
        or fast["acoustic"]
        or fast["model"] != fast_cfg["model"]
        or fast["mode"] != fast_cfg["mode"]
    ):
        raise ValueError("public frozen policy mismatch")
    # Verify current span builder against every saved public DEV request before private use.
    import wildcard_round2

    _, selected = wildcard_round2.sources("balanced", "dev")
    source = {item["id"]: raw for item, raw, _ in selected}
    for row in rows(PUBLIC / "round2/dev-flash-spans/rows.jsonl"):
        raw, ctx = wildcard_round2.objects(source[row["id"]])
        if build_messages(raw, ctx, GenerativeConfig(**fast_cfg))[0] != row["prompt"]:
            raise ValueError("public DEV span request changed")
    return {
        "sol-full": replace(GenerativeConfig(**full_cfg), tag=TAG, budget_usd=1),
        "flash-spans": replace(GenerativeConfig(**fast_cfg), tag=TAG, budget_usd=1),
    }


def load_inputs(input_view="raw"):
    manifest = rows(DATA / "manifest.jsonl")
    views, replay = {}, None
    for path in CACHE.glob("*.jsonl"):
        values = rows(path)
        if len(values) == 61 and values[0].get("asr_view"):
            view = values[0]["asr_view"]
            if view in views:
                raise ValueError("ambiguous saved view")
            views[view] = {r["id"]: r for r in values}
        elif values and values[0].get("variant"):
            replay = values
    ids = {r["id"] for r in manifest}
    if (
        len(manifest) != 61
        or len(ids) != 61
        or sum(len(set(r["target_terms"])) for r in manifest) != 85
        or sum(r["negative_control"] for r in manifest) != 25
        or set(views[input_view]) != ids
        or set(views["new-embedding64"]) != ids
    ):
        raise ValueError("frozen denominators changed")
    prepared = []
    for item in manifest:
        if item["message_id"] in item["prior_message_ids"] or item["prior_message_count"] > 20:
            raise ValueError("strict prior rule violated")
        cached = views[input_view][item["id"]]
        semantic = views["new-embedding64"][item["id"]]
        ctx = semantic["asr_context_bundle"]
        original = read(DATA / item["new_context"])
        saved_paths = [
            Path(semantic["asr_context"]),
            CACHE / semantic["asr_context"],
            CACHE / "contexts/new-embedding64" / f"{item['id']}.json",
        ]
        if not any(p.is_file() and read(p) == ctx for p in saved_paths):
            raise ValueError("semantic cache identity mismatch")
        if ctx["snippets"] != original["snippets"] or ctx["summary"] != original["summary"]:
            raise ValueError("semantic context changed prior text")
        if not {t["text"] for t in ctx["terms"]} <= {t["text"] for t in original["terms"]}:
            raise ValueError("semantic inventory gained terms")
        if cached["reference"] != item["text"] or cached["fa_inventory"] != item["fa_inventory"]:
            raise ValueError("saved input reference/inventory mismatch")
        raw = cached["transcript"]
        if raw["text"] != cached["heard_text"]:
            raise ValueError("saved raw mismatch")
        prepared.append(
            {"item": item, "raw": raw, "context": ctx, "audio_sha256": cached["audio_sha256"]}
        )
    pipeline = {
        r["id"]: r
        for r in replay or []
        if r["variant"] == "PIPE-new-embedding64__new-embedding64__none"
    }
    return prepared, pipeline


def freeze(output, input_view="raw"):
    output = private_directory(output)
    output.mkdir(parents=True, exist_ok=True)
    configs = policies()
    inputs, pipeline = load_inputs(input_view)
    jobs = []
    for arm, cfg in configs.items():
        for source in inputs:
            prompt, windows = build_messages(
                transcript(source["raw"]), bundle(source["context"]), cfg
            )
            key = digest({"config": asdict(cfg), "schema": SCHEMA, "messages": prompt})
            jobs.append(
                {
                    **source,
                    "arm": arm,
                    "config": asdict(cfg),
                    "prompt": prompt,
                    "windows": windows,
                    "call_key": key,
                }
            )
    snapshot = {
        "input_view": input_view,
        "jobs": jobs,
        "pipeline": pipeline,
        "manifest_sha256": hashlib.sha256((DATA / "manifest.jsonl").read_bytes()).hexdigest(),
        "fa_inventory_sha256": digest([s["item"]["fa_inventory"] for s in inputs]),
        "rule": "saved raw + saved NEW semantic64, own-thread prior20; frozen public policies",
    }
    path = output / "freeze.json"
    if path.exists() and read(path) != snapshot:
        raise ValueError("existing freeze differs")
    if not path.exists():
        write(path, snapshot)
    print(
        json.dumps(
            {
                "frozen": True,
                "messages": 61,
                "targets": 85,
                "controls": 25,
                "arms": list(configs),
                "input_view": input_view,
            }
        ),
        flush=True,
    )


def checked_chat(capture):
    def call(messages, model, **kwargs):
        # Root's client retains global $20 accounting. A conservative preflight also
        # respects the sprint target $15, with parallel reservations in that ledger.
        with llm._LEDGER_LOCK:
            prices = llm._pricing(model)
            bound = len(json.dumps([messages, kwargs], ensure_ascii=False).encode()) + 4096
            reserve = 2 * (
                bound * prices["prompt"]
                + kwargs["max_tokens"] * prices["completion"]
                + prices["request"]
            )
            if llm._spent_unlocked() + reserve > 15:
                raise llm.BudgetExceeded("sprint target reached")
        started = perf_counter()
        try:
            reply = llm.chat(messages, model, **kwargs)
            capture["reply"] = asdict(reply)
            return reply
        except Exception as exc:
            capture["exception_type"] = type(exc).__name__
            response = getattr(exc, "response", None)
            capture["http_status"] = getattr(response, "status_code", None)
            raise
        finally:
            capture["chat_client_ms"] = (perf_counter() - started) * 1000

    return call


def infer(job, chat_factory=checked_chat):
    cfg = GenerativeConfig(**job["config"])
    raw, ctx = transcript(job["raw"]), bundle(job["context"])
    if build_messages(raw, ctx, cfg)[0] != job["prompt"]:
        raise ValueError("frozen prompt changed")
    capture = {}
    result = GenerativeResolver(
        allow_cloud=True, config=cfg, chat_fn=chat_factory(capture)
    ).resolve(raw, ctx)
    item = job["item"]
    return {
        "id": item["id"],
        "arm": job["arm"],
        "call_key": job["call_key"],
        "negative_control": item["negative_control"],
        "result": asdict(result),
        "capture": capture,
        "metrics": score_text(
            item["text"], result.text, item["target_terms"], item["fa_inventory"]
        ).to_dict(),
        "provider_output_known": "reply" in capture,
        "kept_output_known": True,
        "audio_sha256": job["audio_sha256"],
    }


def stats(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return {"n": 0, "mean_ms": None, "p50_ms": None, "p95_ms": None}

    def percentile(p):
        index = (len(values) - 1) * p
        left = int(index)
        return values[left] + (values[min(left + 1, len(values) - 1)] - values[left]) * (
            index - left
        )

    return {
        "n": len(values),
        "mean_ms": sum(values) / len(values),
        "p50_ms": percentile(0.5),
        "p95_ms": percentile(0.95),
    }


def summarize(values):
    metrics = [r["metrics"] for r in values]
    total = {
        k: sum(m[k] for m in metrics)
        for k in ("target_hits", "target_count", "term_fa", "word_errors", "reference_words")
    }
    negatives = [r for r in values if r["negative_control"]]
    total.update(
        selected=len(values),
        controls=len(negatives),
        control_fa=sum(r["metrics"]["term_fa"] for r in negatives),
        control_word_errors=sum(r["metrics"]["word_errors"] for r in negatives),
        control_reference_words=sum(r["metrics"]["reference_words"] for r in negatives),
        statuses=dict(Counter(r["result"]["status"] for r in values)),
        kept_output_unknown=0,
        provider_output_unknown=sum(
            r["result"]["status"].startswith("fallback:") and not r["provider_output_known"]
            for r in values
        ),
        request=stats([r["result"]["request_latency_ms"] for r in values]),
        resolver_client=stats([r["result"]["latency_ms"] for r in values]),
        chat_client=stats([r["capture"].get("chat_client_ms") for r in values]),
        calls=sum(r["result"]["llm_calls"] for r in values),
        reported_cost_usd=sum(r["result"]["cost_usd"] for r in values),
    )
    return total


def run(output, workers=2):
    output = private_directory(output)
    with FileLock(str(output / "runner.lock"), timeout=0):
        frozen = read(output / "freeze.json")
        journal, dest = output / "calls.jsonl", output / "rows.jsonl"
        done = {r["call_key"]: r for r in rows(dest)} if dest.exists() else {}
        claimed = {r["call_key"] for r in rows(journal)} if journal.exists() else set()
        jobs = frozen["jobs"]
        # A dispatch lost to interruption is never retried: retained raw is known,
        # provider output is unknown. Journal reservations remain in shared ledger.
        for job in jobs:
            if job["call_key"] in claimed and job["call_key"] not in done:
                item = job["item"]
                row = {
                    "id": item["id"],
                    "arm": job["arm"],
                    "call_key": job["call_key"],
                    "negative_control": item["negative_control"],
                    "result": {
                        "text": job["raw"]["text"],
                        "status": "fallback:interrupted",
                        "latency_ms": None,
                        "request_latency_ms": None,
                        "llm_calls": 1,
                        "cost_usd": 0,
                    },
                    "capture": {},
                    "provider_output_known": False,
                    "kept_output_known": True,
                    "metrics": score_text(
                        item["text"], job["raw"]["text"], item["target_terms"], item["fa_inventory"]
                    ).to_dict(),
                }
                append(dest, row)
                done[job["call_key"]] = row
        with ThreadPoolExecutor(max_workers=workers) as pool:
            active = {}
            pending = iter(j for j in jobs if j["call_key"] not in done)

            def dispatch():
                try:
                    job = next(pending)
                except StopIteration:
                    return False
                append(
                    journal,
                    {
                        "call_key": job["call_key"],
                        "arm": job["arm"],
                        "claimed_utc": datetime.now(UTC).isoformat(),
                    },
                )
                active[pool.submit(infer, job)] = job
                return True

            for _ in range(workers):
                dispatch()
            while active:
                future = next(as_completed(active))
                row = future.result()
                active.pop(future)
                append(dest, row)
                done[row["call_key"]] = row
                summary = {
                    arm: summarize([r for r in done.values() if r["arm"] == arm])
                    for arm in {j["arm"] for j in jobs}
                }
                write(output / "summary.json", summary)
                if len(done) % 10 == 0 or len(done) == len(jobs):
                    print(json.dumps(summary), flush=True)
                dispatch()


def compact(text):
    return re.sub(r"[\W_]+", "", text.casefold())


def term_form_present(text, term):
    # Diagnostic only: no headline matching or inference uses this normalization.
    from contextvoice.context.collector import spoken_forms

    candidates = [term, *spoken_forms(term)]
    if any(
        re.search(r"(?<!\w)" + re.escape(c) + r"(?!\w)", text, re.IGNORECASE)
        for c in candidates
        if c
    ):
        return True
    tokens = list(re.finditer(r"\S+", text))
    needle = compact(term)
    return any(
        compact(text[tokens[i].start() : tokens[j].end()]) == needle
        for i in range(len(tokens))
        for j in range(i, min(i + 12, len(tokens)))
    )


def diagnose_event(item, heard, output, term):
    reference, spoken = item["text"], item["spoken"]
    case = bool(re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", reference, re.IGNORECASE))
    form = term_form_present(reference, term)
    spoken_present = term_form_present(spoken, term)
    category = (
        "case_only"
        if case
        else "written_format_or_spoken_form"
        if form
        else "already_in_frozen_spoken_input"
        if spoken_present
        else "real_wrong_term"
    )
    return {
        "term": term,
        "public_term": term if term in PUBLIC_TERMS else "private_identifier",
        "category": category,
        "written_case_insensitive": case,
        "written_form_normalized": form,
        "spoken_form_normalized": spoken_present,
        "already_in_heard_strict": contains_term(heard, term),
        "already_in_heard_normalized": term_form_present(heard, term),
        "generator_added_strict": not contains_term(heard, term),
        "reference": reference,
        "spoken": spoken,
        "heard": heard,
        "output": output,
    }


def analyze(output):
    output = private_directory(output)
    frozen, generated = read(output / "freeze.json"), rows(output / "rows.jsonl")
    sources = {j["item"]["id"]: j for j in frozen["jobs"]}
    variants = {
        "raw": {i: s["raw"]["text"] for i, s in sources.items()},
        "production": {i: r["output"] for i, r in frozen["pipeline"].items()},
    }
    for arm in {r["arm"] for r in generated}:
        variants[arm] = {r["id"]: r["result"]["text"] for r in generated if r["arm"] == arm}
    private_events, summary = [], {}
    for variant, texts in variants.items():
        events = []
        for identifier, text in texts.items():
            source = sources[identifier]
            item = source["item"]
            for term in false_context_terms(item["text"], text, item["fa_inventory"]):
                event = diagnose_event(item, source["raw"]["text"], text, term)
                event.update(
                    id=identifier, variant=variant, negative_control=item["negative_control"]
                )
                events.append(event)
        private_events.extend(events)
        summary[variant] = {
            "selected": len(texts),
            "strict_fa": len(events),
            "cause_counts": dict(Counter(e["category"] for e in events)),
            "public_term_counts": dict(Counter(e["public_term"] for e in events)),
            "real_wrong_already_in_raw": sum(
                e["category"] == "real_wrong_term" and e["already_in_heard_normalized"]
                for e in events
            ),
            "real_wrong_new_generation": sum(
                e["category"] == "real_wrong_term" and not e["already_in_heard_normalized"]
                for e in events
            ),
            "diagnostic_normalized_fa": sum(e["category"] == "real_wrong_term" for e in events),
            "control_strict_fa": sum(e["negative_control"] for e in events),
        }
    # All full private material stays on D; the public review exposes category evidence only.
    write(output / "fa-events-private.json", private_events)
    write(output / "fa-causes.json", summary)
    write(
        output / "fa-review-safe.json",
        [
            {
                "event": i + 1,
                **{
                    k: e[k]
                    for k in (
                        "variant",
                        "public_term",
                        "category",
                        "written_case_insensitive",
                        "written_form_normalized",
                        "spoken_form_normalized",
                        "already_in_heard_strict",
                        "already_in_heard_normalized",
                        "generator_added_strict",
                        "negative_control",
                    )
                },
            }
            for i, e in enumerate(private_events)
        ],
    )
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run", "analyze"])
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--input-view", choices=["raw", "new-embedding64"], default="raw")
    parser.add_argument("--workers", type=int, choices=[1, 2], default=2)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.output, args.input_view)
    elif args.action == "run":
        run(args.output, args.workers)
    else:
        analyze(args.output)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # noqa: BLE001 - never expose private traceback/payload
        # Exceptions/tracebacks can contain private paths/payloads; only safe type on stdout.
        print(json.dumps({"fatal_type": type(error).__name__}), flush=True)
        raise SystemExit(1) from None
