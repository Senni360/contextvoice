"""Model watch: track OpenRouter audio/transcription and fast-LLM catalogue changes.

Fetches only the FREE public metadata endpoints (no API key, no paid calls):

- https://openrouter.ai/api/v1/models
- https://openrouter.ai/api/v1/models?output_modalities=transcription

Keeps a dated compact snapshot per run under ``data/model_watch/``,
diffs it against the previous snapshot (new / removed / price changes),
and writes a short markdown report of new candidates worth benchmarking.

Weekly usage (from the repo root)::

    D:\\contextvoice-data\\venv\\Scripts\\python.exe scripts/analytics/model_watch.py

Offline / test usage (no network)::

    .../python.exe scripts/analytics/model_watch.py --input cached_fetch.json
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
import sys
import urllib.request
from pathlib import Path

MODELS_URL = "https://openrouter.ai/api/v1/models"
STT_URL = "https://openrouter.ai/api/v1/models?output_modalities=transcription"
USER_AGENT = "contextvoice-modelwatch/1.0"

# Ids matching cheap/fast correction-step families (case-insensitive).
FAST_RE = re.compile(
    r"flash|lite|mini|micro|nano|haiku|fast|turbo|instant|3b|4b|7b|8b|1b|0\.6b|1\.7b|grok-code-fast|sonnet.*5\.5",
    re.IGNORECASE,
)
# Prompt-price ceiling (USD/token) for the cheap-correction bucket: $0.60/1M.
CHEAP_PROMPT_MAX = 0.0000006
# Completion-price ceiling: $2.40/1M.
CHEAP_COMPLETION_MAX = 0.0000024

_SKIP_SUFFIXES = (":batch", ":floor", ":nitro")
# Router ids and "~" aliases redirect elsewhere; not benchmarkable models.
_SKIP_PREFIXES = ("openrouter/", "~")


def _to_float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def fetch_json(url: str, timeout: int) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def compact(model: dict) -> dict:
    """Reduce one raw /models entry to the fields the watch cares about."""
    arch = model.get("architecture") or {}
    pricing = model.get("pricing") or {}
    params = model.get("supported_parameters") or []
    return {
        "id": model.get("id"),
        "name": model.get("name"),
        "created": model.get("created"),
        "context_length": model.get("context_length"),
        "input_modalities": list(arch.get("input_modalities") or []),
        "output_modalities": list(arch.get("output_modalities") or []),
        "modality": arch.get("modality"),
        "prompt": _to_float(pricing.get("prompt")),
        "completion": _to_float(pricing.get("completion")),
        "supports_response_format": "response_format" in params,
        "supports_tools": "tools" in params,
        "supports_reasoning": "reasoning" in params or "include_reasoning" in params,
        "n_params": len(params),
    }


def bucket(record: dict, stt_ids: set[str]) -> str | None:
    """Classify a compact record. Returns None when not watch-relevant."""
    mid = record["id"] or ""
    if any(mid.endswith(s) for s in _SKIP_SUFFIXES):
        return None
    if any(mid.startswith(p) for p in _SKIP_PREFIXES):
        return None
    if mid in stt_ids or "transcription" in record["output_modalities"]:
        return "transcription"
    if "audio" in record["input_modalities"]:
        return "audio_chat"
    if "text" in record["output_modalities"] and "text" in record["input_modalities"]:
        prompt, completion = record["prompt"], record["completion"]
        cheap = (
            prompt is not None
            and completion is not None
            and prompt <= CHEAP_PROMPT_MAX
            and completion <= CHEAP_COMPLETION_MAX
        )
        if cheap or FAST_RE.search(mid):
            return "correction_llm"
    return None


def build_snapshot(chat_models: list[dict], stt_models: list[dict], date: str) -> dict:
    stt_ids = {m.get("id") for m in stt_models if m.get("id")}
    records: dict[str, dict] = {}
    for model in chat_models + stt_models:
        if not model.get("id") or model["id"] in records:
            continue
        records[model["id"]] = compact(model)
    buckets: dict[str, list[str]] = {"transcription": [], "audio_chat": [], "correction_llm": []}
    for mid, record in records.items():
        slot = bucket(record, stt_ids)
        record["bucket"] = slot
        if slot:
            buckets[slot].append(mid)
    for ids in buckets.values():
        ids.sort()
    return {
        "date": date,
        "source": [MODELS_URL, STT_URL],
        "n_models_total": len(records),
        "buckets": {key: ids for key, ids in buckets.items()},
        "models": records,
    }


def previous_snapshot(data_dir: Path, date: str) -> tuple[Path | None, dict | None]:
    candidates = sorted(data_dir.glob("snapshot-*.json"))
    older = [p for p in candidates if p.stem[9:] < date]
    if not older:
        return None, None
    path = older[-1]
    return path, json.loads(path.read_text(encoding="utf-8"))


def diff_snapshots(old: dict | None, new: dict) -> dict:
    if old is None:
        ids = set(new["models"])
        return {
            "new": sorted(ids),
            "removed": [],
            "price_changes": [],
            "bucket_moves": [],
            "baseline": None,
        }
    old_models, new_models = old["models"], new["models"]
    old_ids, new_ids = set(old_models), set(new_models)
    price_changes = []
    for mid in sorted(old_ids & new_ids):
        before, after = old_models[mid], new_models[mid]
        changes = {}
        for field in ("prompt", "completion", "context_length"):
            if before.get(field) != after.get(field):
                changes[field] = {"before": before.get(field), "after": after.get(field)}
        if changes:
            price_changes.append({"id": mid, "changes": changes})
    bucket_moves = [
        {"id": mid, "before": old_models[mid].get("bucket"), "after": new_models[mid].get("bucket")}
        for mid in sorted(old_ids & new_ids)
        if old_models[mid].get("bucket") != new_models[mid].get("bucket")
    ]
    return {
        "new": sorted(new_ids - old_ids),
        "removed": sorted(old_ids - new_ids),
        "price_changes": price_changes,
        "bucket_moves": bucket_moves,
        "baseline": old.get("date"),
    }


def fmt_price(value: float | None) -> str:
    if value is None:
        return "n/a"
    if value == 0:
        return "$0"
    if value < 0:
        return "variable"
    per_m = value * 1_000_000
    if per_m >= 0.01:
        return f"${per_m:.2f}/1M"
    return f"${per_m:.4f}/1M"


def price_str(record: dict) -> str:
    # STT catalogue prices are USD per AUDIO SECOND, not per token.
    if record["bucket"] == "transcription":
        prompt = record["prompt"]
        per_sec = "n/a" if prompt is None else f"${prompt:.7f}/audio-s"
        return f"in={per_sec} out=$0"
    return f"in={fmt_price(record['prompt'])} out={fmt_price(record['completion'])}"


def candidate_lines(snapshot: dict, ids: list[str]) -> list[str]:
    lines = []
    for mid in ids:
        record = snapshot["models"][mid]
        flags = []
        if "audio" in record["input_modalities"]:
            flags.append("audio-in")
        if record["supports_response_format"]:
            flags.append("response_format")
        if record["supports_tools"]:
            flags.append("tools")
        if record["supports_reasoning"]:
            flags.append("reasoning")
        lines.append(
            f"- `{mid}` [{record['bucket']}] ctx={record['context_length']} "
            f"{price_str(record)} "
            f"params={', '.join(flags) if flags else 'none-notable'}"
        )
    return lines


def write_report(snapshot: dict, diff: dict, path: Path) -> None:
    date = snapshot["date"]
    buckets = snapshot["buckets"]
    watch_ids = buckets["transcription"] + buckets["audio_chat"]
    new_watch = [mid for mid in diff["new"] if (snapshot["models"][mid].get("bucket") in ("transcription", "audio_chat"))]
    new_correction = [mid for mid in diff["new"] if snapshot["models"][mid].get("bucket") == "correction_llm"]
    body = [
        f"# Model watch {date}",
        "",
        f"Source: FREE `GET /api/v1/models` (+ `?output_modalities=transcription`), no key. "
        f"Total catalogue: {snapshot['n_models_total']} models; "
        f"transcription={len(buckets['transcription'])}, "
        f"audio-chat={len(buckets['audio_chat'])}, "
        f"correction-llm={len(buckets['correction_llm'])}.",
        "Note: transcription-bucket prices are USD per audio second; "
        "chat-model prices are USD per token.",
        f"Baseline: {diff['baseline'] or 'none (first snapshot)'} — "
        f"new={len(diff['new'])}, removed={len(diff['removed'])}, "
        f"price/context changes={len(diff['price_changes'])}, bucket moves={len(diff['bucket_moves'])}.",
        "",
        "## New candidates worth benchmarking",
        "",
    ]
    if new_watch or new_correction:
        if new_watch:
            body.append("Audio/transcription arrivals (bake-off candidates):")
            body.extend(candidate_lines(snapshot, new_watch))
        if new_correction:
            if diff["baseline"] is None:
                body.append(
                    f"Fast/cheap correction-step bucket seeded with {len(new_correction)} models "
                    f"(first snapshot — full list in snapshot JSON, not repeated here)."
                )
            else:
                body.append("Fast/cheap correction-step arrivals (latency arm):")
                body.extend(candidate_lines(snapshot, new_correction))
    else:
        body.append("No new watch-relevant models since baseline.")
    body += ["", "## Price / context changes", ""]
    if diff["price_changes"]:
        for change in diff["price_changes"]:
            parts = ", ".join(
                f"{field} {item['before']} -> {item['after']}"
                for field, item in change["changes"].items()
            )
            body.append(f"- `{change['id']}`: {parts}")
    else:
        body.append("None.")
    if diff["removed"]:
        body += ["", "## Removed models", ""]
        body += [f"- `{mid}`" for mid in diff["removed"]]
    if diff["bucket_moves"]:
        body += ["", "## Bucket moves", ""]
        body += [f"- `{m['id']}`: {m['before']} -> {m['after']}" for m in diff["bucket_moves"]]
    body += [
        "",
        "## Current transcription bucket (for reference)",
        "",
    ]
    body.extend(candidate_lines(snapshot, buckets["transcription"]))
    body += ["", "## Current audio-chat bucket (for reference)", ""]
    body.extend(candidate_lines(snapshot, buckets["audio_chat"]))
    body.append("")
    path.write_text("\n".join(body), encoding="utf-8")


def repo_root(start: Path) -> Path:
    for parent in [start, *start.parents]:
        if (parent / "pyproject.toml").exists():
            return parent
    return start


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=None, help="Defaults to <repo>/data/model_watch")
    parser.add_argument("--date", default=None, help="Snapshot date YYYY-MM-DD (default: today UTC)")
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--input", default=None, help="Cached JSON {chat: [...], stt: [...]}; skips network")
    args = parser.parse_args(argv)

    date = args.date or _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d")
    root = repo_root(Path(__file__).resolve())
    data_dir = Path(args.data_dir) if args.data_dir else root / "data" / "model_watch"
    data_dir.mkdir(parents=True, exist_ok=True)

    if args.input:
        cached = json.loads(Path(args.input).read_text(encoding="utf-8"))
        chat_models, stt_models = cached["chat"], cached["stt"]
    else:
        chat_models = fetch_json(MODELS_URL, args.timeout)["data"]
        stt_models = fetch_json(STT_URL, args.timeout)["data"]

    snapshot = build_snapshot(chat_models, stt_models, date)
    _, old = previous_snapshot(data_dir, date)
    diff = diff_snapshots(old, snapshot)

    (data_dir / f"snapshot-{date}.json").write_text(json.dumps(snapshot, indent=1), encoding="utf-8")
    report_path = data_dir / f"report-{date}.md"
    write_report(snapshot, diff, report_path)

    print(
        json.dumps(
            {
                "date": date,
                "total": snapshot["n_models_total"],
                "buckets": {key: len(ids) for key, ids in snapshot["buckets"].items()},
                "baseline": diff["baseline"],
                "new": len(diff["new"]),
                "removed": len(diff["removed"]),
                "price_changes": len(diff["price_changes"]),
                "report": str(report_path),
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
