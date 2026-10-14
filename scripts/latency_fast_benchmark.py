"""Aggregate-only correction benchmark; all saved text stays under D:.

This measures synchronous text correction components, NOT Stop-to-editable E2E.
Incremental boundaries below are synthetic text boundaries, not ASR stability
measurements. Use the streaming/product worker for actual paced audio replay.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import re
import statistics
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import httpx

from contextvoice.eval.metrics import contains_term
from contextvoice.resolve.incremental import IncrementalConfig, IncrementalResolver
from contextvoice.types import ContextBundle, Term

DEFAULT_MODELS = ["google/gemini-3.1-flash-lite", "google/gemini-3.8-flash",
                  "openai/gpt-6-luna", "anthropic/claude-haiku-5.5", "openai/gpt-oss-120b"]


def private_path(value):
    path = Path(value).resolve()
    root = Path(r"D:\contextvoice-data").resolve()
    if not path.is_relative_to(root):
        raise ValueError("private inputs/outputs must be under D:\\contextvoice-data")
    return path


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def words(text):
    return re.findall(r"\w+", text.lower())


def word_errors(reference, hypothesis):
    ref, hyp = words(reference), words(hypothesis)
    row = list(range(len(hyp) + 1))
    for i, token in enumerate(ref, 1):
        nxt = [i]
        for j, other in enumerate(hyp, 1):
            nxt.append(min(row[j] + 1, nxt[-1] + 1, row[j - 1] + (token != other)))
        row = nxt
    return row[-1], len(ref)


def percentile(values, fraction):
    if not values:
        return None
    data = sorted(values)
    index = (len(data) - 1) * fraction
    low = int(index)
    return data[low] + (data[min(low + 1, len(data) - 1)] - data[low]) * (index - low)


def synthetic_cases():
    ctx = ContextBundle(terms=[Term(t) for t in ["useState", "AuthProvider", "OpenRouter", "Whisper", "ContextVoice"]],
                        snippets=["The React project uses useState and AuthProvider. The voice service uses OpenRouter and Whisper."])
    fixtures = [
        ("rename use state in off provider", "rename useState in AuthProvider", ["useState", "AuthProvider"]),
        ("send it through open router", "send it through OpenRouter", ["OpenRouter"]),
        ("keep whisper local for context voice", "keep Whisper local for ContextVoice", ["Whisper", "ContextVoice"]),
        ("please leave the door open", "please leave the door open", []),
        ("I think um we should wait", "I think um we should wait", []),
        ("when I say use state I mean the hook and then update off provider", "when I say useState I mean the hook and then update AuthProvider", ["useState", "AuthProvider"]),
        ("wil je use state aanpassen in off provider", "wil je useState aanpassen in AuthProvider", ["useState", "AuthProvider"]),
        ("ik denk dat we nog even moeten wachten", "ik denk dat we nog even moeten wachten", []),
    ]
    return [{"id": f"public-fixture-{i:02}", "raw": raw, "reference": ref, "target_terms": terms,
             "label_tier": "synthetic_fixture", "split": "dev", "ctx": ctx, "reference_provenance": {},
             "language": "mixed" if i == 6 else "nl" if i == 7 else "en", "context_group": "prior_context",
             "input_family": "synthetic_fixture", "input_arm": "public-fixture"}
            for i, (raw, ref, terms) in enumerate(fixtures)]


def load_cases(args):
    if args.synthetic:
        if args.split != "dev":
            raise ValueError("synthetic fixtures have dev split only")
        return synthetic_cases()[:args.limit]
    manifest = private_path(args.manifest)
    items = read_jsonl(manifest)
    saved = {}
    if args.asr_records:
        for row in read_jsonl(private_path(args.asr_records)):
            if row.get("arm") == args.input_arm:
                saved[row["id"]] = row
    references = {}
    if args.references:
        references = {row["id"]: row for row in read_jsonl(private_path(args.references))}
    result = []
    for item in sorted(items, key=lambda item: item["id"]):
        if item.get("split") != args.split:
            continue
        if args.asr_records and item["id"] not in saved:
            continue
        raw = (saved[item["id"]]["text"] if args.asr_records else
               item.get("post_processed_text", "") if args.baseline == "post" else
               item.get("transcription_text", item.get("original_text", "")))
        if not isinstance(raw, str) or not raw.strip():
            continue
        path = private_path(manifest.parent / "contexts" / (item["context_id"] + ".json"))
        context = json.loads(path.read_text(encoding="utf-8-sig"))
        ctx = ContextBundle(summary=context.get("summary", ""), snippets=context.get("snippets", []),
                            terms=[Term(**{k: v for k, v in t.items() if k in Term.__dataclass_fields__}) for t in context.get("terms", [])])
        has_context = item.get("context_provenance", {}).get("message_count", 0) > 0
        if args.require_context and not has_context:
            continue
        if not has_context:
            ctx = ContextBundle()  # No future/repo fallback for historical audio.
        reference = references.get(item["id"], item)
        tier = reference.get("label_tier", reference.get("label_kind", "pending_silver"))
        result.append({"id": item["id"], "raw": raw, "ctx": ctx, "split": args.split,
                       "reference": reference.get("reference_text") or reference.get("text", ""),
                       "target_terms": reference.get("target_terms", []), "label_tier": tier,
                       "reference_provenance": reference.get("reference_provenance", reference.get("provenance", {})),
                       "language": item.get("language", "undetermined"),
                       "context_group": "prior_context" if has_context else "no_prior_context",
                       "input_family": saved[item["id"]].get("engine_family", "unknown") if args.asr_records else "app",
                       "input_arm": args.input_arm if args.asr_records else "app-" + args.baseline,
                       "input_exclusions": saved[item["id"]].get("reference_exclude_families", []) if args.asr_records else []})
    if args.ids_file:
        selection = json.loads(private_path(args.ids_file).read_text(encoding="utf-8-sig"))
        ids = selection if isinstance(selection, list) else selection.get("ids", selection.get("selection_ids", selection.get(args.split + "_ids", [])))
        result = [case for case in result if case["id"] in set(ids)]
    # Deterministic round-robin strata: do not accidentally evaluate only English
    # or only clips with context because of manifest/id ordering.
    groups = defaultdict(list)
    for case in result:
        groups[(case["language"], case["context_group"])].append(case)
    balanced = []
    while groups and len(balanced) < args.limit:
        for key in sorted(groups):
            balanced.append(groups[key].pop(0))
            if not groups[key]:
                del groups[key]
            if len(balanced) >= args.limit:
                break
    return balanced


def boundaries(text, chunk_words):
    matches = list(re.finditer(r"\S+\s*", text))
    return [matches[i - 1].end() for i in range(chunk_words, len(matches), chunk_words)]


def model_family(model):
    # Match U-eval's conservative provider-family vocabulary (Google Chirp and
    # Gemini both google); a new alias must not evade source-family exclusion.
    return model.split("/")[0]


def run_case(case, config, mode, chunk_words, http_client=None):
    resolver = IncrementalResolver(case["ctx"], allow_cloud=True, config=config, http_client=http_client)
    calls = []
    # Artificial progressive reveal: each request sees only the prefix available
    # at that text boundary. Timing does not include speech or ASR scheduling.
    if mode == "incremental":
        for boundary in boundaries(case["raw"], chunk_words):
            calls.append(resolver.update(case["raw"][:boundary], stable_until=boundary))
    final = resolver.update(case["raw"], final=True)
    calls.append(final)
    resolver.close()
    provenance = case["reference_provenance"]
    # Caller-provided source-model names must be explicit for source exclusion.
    source_models = provenance.get("source_models", []) if isinstance(provenance, dict) else []
    family = model_family(config.model)
    exclusions = sorted(set([family, case.get("input_family", "unknown")] + case.get("input_exclusions", [])))
    agreeing = provenance.get("agreeing_families", []) if isinstance(provenance, dict) else []
    excluded = config.model in source_models or bool(set(agreeing) & set(exclusions))
    # A saved common silver reference is eligible only if its provenance proves
    # independent source families; otherwise U-eval must rescore from records.
    independent = len(set(agreeing) - set(exclusions)) >= 2
    scoreable = bool(case["reference"]) and (case["label_tier"] in {"gold", "synthetic_fixture"} or
                (case["label_tier"] == "silver" and independent)) and not excluded
    errors, denominator = word_errors(case["reference"], final.text) if scoreable else (None, None)
    terms = case["target_terms"] if scoreable else []
    suffix = (":" + config.provider if config.provider else "") + (":cache" if config.cache_prefix else "")
    return {"id": case["id"], "arm": f"fast:{config.model}{suffix}:{mode}:{case.get('input_arm', 'unknown')}", "split": case["split"],
            "engine_family": family, "reference_exclude_families": exclusions,
            "reference_vote": False, "derived": True, "hints": bool(case["ctx"].terms or case["ctx"].snippets),
            "language": case.get("language", "undetermined"), "context_group": case.get("context_group", "unknown"),
            "label_tier": case["label_tier"], "text": final.text,
            # The delivered text remains usable on a correction failure. Export
            # it as a successful delivery so gold rescore evaluates the actual
            # heard-text fallback rather than an invented empty output.
            "status": "ok" if final.text.strip() else "failed",
            "correction_status": "fallback" if any(c.status.startswith("fallback:") for c in calls) else "ok",
            "fallback": any(c.status.startswith("fallback:") for c in calls),
            "client_latency_ms": sum(c.latency_ms for c in calls),
            "latency_kind": "text_correction_component_artificial_chunks",
            "metadata": {"input_family": case.get("input_family"), "language_forced": False,
                         "includes_text_encoding_http_return": True, "includes_audio_encoding": False},
            "final_component_latency_ms": final.latency_ms,
            "request_latency_ms": sum(c.request_latency_ms or 0 for c in calls),
            "llm_calls": sum(c.llm_calls for c in calls), "cost_usd": sum(c.cost_usd for c in calls),
            "providers": sorted({c.provider for c in calls if c.provider}),
            "cached_tokens": sum(c.cached_tokens or 0 for c in calls),
            "cache_metadata_available": any(c.cached_tokens is not None for c in calls),
            "changed_from_input": final.text != case["raw"],
            "word_changes_from_input": word_errors(case["raw"], final.text)[0],
            "reference_source_excluded": excluded, "scoreable": scoreable,
            "metrics": {"word_errors": errors, "reference_words": denominator,
                        "term_hits": sum(contains_term(final.text, term) for term in terms), "term_total": len(terms)},
            "calls": [{"status": c.status, "latency_ms": c.latency_ms, "request_latency_ms": c.request_latency_ms,
                       "provider": c.provider, "model": c.model, "cached_tokens": c.cached_tokens} for c in calls]}


def summarize(records, *, strata=True):
    groups = defaultdict(list)
    for row in records:
        groups[row["arm"]].append(row)
    summary = {}
    for arm, rows in groups.items():
        errors = sum(row["metrics"]["word_errors"] or 0 for row in rows)
        refwords = sum(row["metrics"]["reference_words"] or 0 for row in rows)
        hits = sum(row["metrics"]["term_hits"] for row in rows)
        total = sum(row["metrics"]["term_total"] for row in rows)
        summary[arm] = {"n": len(rows), "failures": sum(r["fallback"] for r in rows),
                        "scoreable_n": sum(r["scoreable"] for r in rows), "term_hits": hits, "term_total": total,
                        "wer": errors / refwords if refwords else None,
                        "changed_n": sum(r["changed_from_input"] for r in rows),
                        "component_total_p50_ms": statistics.median([r["client_latency_ms"] for r in rows]),
                        "component_total_p95_ms": percentile([r["client_latency_ms"] for r in rows], .95),
                        "final_component_p50_ms": statistics.median([r["final_component_latency_ms"] for r in rows]),
                        "final_component_p95_ms": percentile([r["final_component_latency_ms"] for r in rows], .95),
                        "llm_calls": sum(r["llm_calls"] for r in rows), "cost_usd": sum(r["cost_usd"] for r in rows),
                        "cached_tokens": sum(r["cached_tokens"] for r in rows),
                        "cache_metadata_n": sum(r["cache_metadata_available"] for r in rows),
                        "providers": sorted({p for r in rows for p in r["providers"]})}
    result = {"arms": summary, "latency_scope": "text-correction component; artificial chunk boundaries; NOT Stop-editable E2E",
              "genuine_wrong": "not measured; user gold pending", "cache_hit_claim": "returned cached_tokens only",
              "failure_semantics": "failures count correction fallbacks; record status=ok means usable delivered text, including heard fallback"}
    if strata:
        result["language_strata"] = {language: summarize([r for r in records if r.get("language") == language], strata=False)["arms"]
                                     for language in sorted({r.get("language", "undetermined") for r in records})}
        result["context_strata"] = {group: summarize([r for r in records if r.get("context_group") == group], strata=False)["arms"]
                                    for group in sorted({r.get("context_group", "unknown") for r in records})}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--manifest")
    parser.add_argument("--asr-records")
    parser.add_argument("--input-arm", default="raw-local")
    parser.add_argument("--references")
    parser.add_argument("--ids-file", help="Saved selection list or {ids:[...]} to align engine cohorts")
    parser.add_argument("--baseline", choices=["raw", "post"], default="raw")
    parser.add_argument("--require-context", action="store_true")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--modes", nargs="+", choices=["batch", "incremental"], default=["batch", "incremental"])
    parser.add_argument("--chunk-words", type=int, default=12)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=12)
    parser.add_argument("--provider", help="Pin an OpenRouter provider tag; no fallback")
    parser.add_argument("--cache-prefix", action="store_true")
    parser.add_argument("--cold-connections", action="store_true", help="Use per-session clients instead of one warm benchmark client")
    parser.add_argument("--output", required=True)
    parser.add_argument("--policy", help="Frozen dev policy required for test")
    args = parser.parse_args()
    if args.limit < 1 or args.repeat < 1 or args.chunk_words < 1:
        parser.error("limit, repeat and chunk-words must be positive")
    if not args.synthetic and not args.manifest:
        parser.error("--manifest or --synthetic required")
    if args.split == "test" and not args.policy:
        parser.error("test requires --policy frozen on dev")
    output = private_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    records_path = output / "records.jsonl"
    if records_path.exists():
        parser.error("output already contains records; choose a new directory")
    policy = {"models": args.models, "modes": args.modes, "chunk_words": args.chunk_words,
              "timeout": args.timeout, "config": asdict(IncrementalConfig()), "input_arm": args.input_arm,
              "provider": args.provider, "cache_prefix": args.cache_prefix, "warm_connections": not args.cold_connections,
              "baseline": args.baseline, "require_context": args.require_context}
    if args.policy:
        frozen = json.loads(private_path(args.policy).read_text(encoding="utf-8-sig"))
        # This newly exposed knob has exactly the previous hardcoded default;
        # normalizing it preserves identical earlier dev probe requests.
        frozen["config"].setdefault("prior_text_bytes", 1200)
        for key, value in policy.items():
            if frozen[key] != value:
                parser.error("arguments differ from frozen dev policy")
    (output / "policy.json").write_text(json.dumps(policy, indent=2), encoding="utf-8")
    cases = load_cases(args)
    if not cases:
        parser.error("no eligible cases")
    digest = hashlib.sha256(json.dumps([{k: v for k, v in c.items() if k != "ctx"} for c in cases],
                                      ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    (output / "selection.json").write_text(json.dumps({"ids": [c["id"] for c in cases], "sha256": digest,
                                                       "split": args.split, "frozen_policy": bool(args.policy)}), encoding="utf-8")
    records = []
    with httpx.Client() if not args.cold_connections else contextlib.nullcontext(None) as client:
        for repeat in range(args.repeat):
            for case in cases:
                for model in args.models:
                    for mode in args.modes:
                        row = run_case(case, IncrementalConfig(model=model, timeout=args.timeout, provider=args.provider,
                                                              cache_prefix=args.cache_prefix), mode, args.chunk_words, client)
                        row["repeat"] = repeat
                        records.append(row)
                        with records_path.open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                        (output / "summary.json").write_text(json.dumps(summarize(records), indent=2), encoding="utf-8")
            print(json.dumps({"repeat_done": repeat + 1, "records": len(records),
                              "failures": sum(r["fallback"] for r in records),
                              "cost_usd": sum(r["cost_usd"] for r in records)}), flush=True)
    final_summary = summarize(records)
    print(json.dumps({k: v for k, v in final_summary.items() if not k.endswith("_strata")}))


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001 - never echo private provider/filesystem error text
        # Provider and filesystem exceptions can echo private content. Never
        # print exception messages/tracebacks. Saved aggregate state survives.
        raise SystemExit("benchmark failed; inspect aggregate saved status and input contracts") from None
