"""Public-fixture prompt cache probe through the shared guarded chat transport."""
import argparse
import json

import httpx
from latency_fast_benchmark import private_path

from contextvoice.resolve.incremental import IncrementalConfig, IncrementalResolver
from contextvoice.types import ContextBundle, Term


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--models", nargs="+", default=["google/gemini-3.1-flash-lite", "anthropic/claude-haiku-5.5"])
    args = parser.parse_args()
    output = private_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "records.jsonl").exists():
        parser.error("choose a fresh directory")
    # Deliberately long PUBLIC prior context tests actual minimum-size behavior.
    # It is a cache plumbing probe, not a representative accuracy/latency cohort.
    prior = " ".join(f"Module{i} imports Component{i} and exports useHook{i}." for i in range(90))
    ctx = ContextBundle(summary="Public fictional React fixture. " * 12, snippets=[prior],
                        terms=[Term(f"useHook{i}") for i in range(32)])
    rows = []
    with httpx.Client() as client:
        for model in args.models:
            for explicit in [False, True]:
                with IncrementalResolver(ctx, allow_cloud=True, http_client=client,
                        config=IncrementalConfig(model=model, cache_prefix=explicit, prior_text_bytes=3500)) as resolver:
                    raw = ""
                    for i in range(4):
                        raw += f" update use hook {i}."
                        result = resolver.update(raw, stable_until=len(raw), final=i == 3)
                        row = {"model": model, "explicit_cache": explicit, "request_index": i,
                               "status": result.status, "latency_ms": result.latency_ms,
                               "request_latency_ms": result.request_latency_ms,
                               "prompt_tokens": result.prompt_tokens, "cached_tokens": result.cached_tokens,
                               "provider": result.provider, "cost_usd": result.cost_usd}
                        rows.append(row)
                        with (output / "records.jsonl").open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps(row) + "\n")
    summary = {"n": len(rows), "failures": sum(r["status"].startswith("fallback") for r in rows),
               "cached_tokens": sum(r["cached_tokens"] or 0 for r in rows),
               "cache_hit_requests": sum(bool(r["cached_tokens"]) for r in rows),
               "cost_usd": sum(r["cost_usd"] for r in rows),
               "scope": "long public fixture; implicit caching may affect either arm; no causal speedup claim",
               "requests": rows}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001 - shared provider errors are never printed
        raise SystemExit("cache probe failed; no private error text emitted") from None
