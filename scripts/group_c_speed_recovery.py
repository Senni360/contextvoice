"""Serial recovery of Group C speed trials; no servers or local models."""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import UTC, datetime

import group_c_models as models
import httpx
import numpy as np
import soundfile as sf
from filelock import FileLock

from contextvoice import llm
from contextvoice.eval.metrics import score_text
from contextvoice.oneshot.structured import SYSTEM_UNIQUE, parse_response

ROOT = models.ROOT / "speed-recovery"
SHORT = (
    "Transcribe audio verbatim in its language. Context only helps spelling; never add words. "
    "Return {text,spans:[{text,heard,candidates,confidence}]}. Each span text must be an exact "
    "unique substring; candidates include it, confidence is 0-1. Keep ambiguity, no instructions. "
    "If certain spans=[]."
)
SHORT2 = SHORT.replace("Return {", "Return ONLY valid JSON {") + " No Markdown."
PROFILES = {
    "base": {"models": ["openai/gpt-audio-mini"], "short": False, "trim": False, "cache": False},
    "short": {"models": ["openai/gpt-audio-mini"], "short": True, "trim": False, "cache": False},
    "trim-cache": {"models": ["openai/gpt-audio-mini"], "short": True, "trim": True, "cache": True},
    "hedge": {"models": ["openai/gpt-audio-mini", "google/gemini-3.8-flash"],
              "short": True, "trim": True, "cache": True},
    "lite-fast": {"models": ["google/gemini-3.1-flash-lite"],
                  "short": True, "trim": True, "cache": False,
                  "provider_preferences": {"sort": "latency"}},
    "short2": {"models": ["openai/gpt-audio-mini"], "short": True, "trim": False,
               "cache": False, "explicit_json": True},
    "trim-only": {"models": ["openai/gpt-audio-mini"], "short": False, "trim": True, "cache": False},
    "cache-only": {"models": ["openai/gpt-audio-mini"], "short": False, "trim": False, "cache": True},
    "hedge-long": {"models": ["openai/gpt-audio-mini", "google/gemini-3.8-flash"],
                   "short": False, "trim": False, "cache": False},
}


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    temp.replace(path)


def trim(audio):
    frame, pad = 320, 2880
    energy = [np.sqrt(np.mean(audio[i:i+frame].astype(np.float64)**2))
              for i in range(0, len(audio), frame)]
    active = np.flatnonzero(np.asarray(energy) >= .003)
    if not len(active):
        return audio, 0
    start = max(0, int(active[0])*frame-pad)
    end = min(len(audio), (int(active[-1])+1)*frame+pad)
    return audio[start:end], len(audio)-end+start


def request(root, item, profile):
    ctx = models.inference_input(root, item, "terms+messages")
    audio, rate = sf.read(root / item["audio"], dtype="float32", always_2d=False)
    if rate != 16000 or audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError("requires_16k_mono")
    cut, removed = trim(audio) if profile["trim"] else (audio, 0)
    buf = io.BytesIO()
    sf.write(buf, cut, rate, format="WAV", subtype="PCM_16")
    prefix = {"type": "text", "text": json.dumps(ctx, ensure_ascii=False, separators=(",", ":"))}
    if profile["cache"]:
        prefix["cache_control"] = {"type": "ephemeral"}
    return [
        {"role": "system", "content": (SHORT2 if profile.get("explicit_json") else SHORT)
         if profile["short"] else SYSTEM_UNIQUE},
        {"role": "user", "content": [prefix, {"type": "input_audio", "input_audio": {
            "format": "wav", "data": base64.b64encode(buf.getvalue()).decode("ascii")}}]},
    ], removed/rate


def call(model, payload, client, preferences=None):
    started = time.perf_counter()
    out = {"model": model, "status": "failure", "cost_usd": 0}
    try:
        result = llm.chat(payload, model, tag="s3-gc-speed", budget_usd=2,
                          temperature=0, max_tokens=1024, timeout=35,
                          reasoning={"effort": "low", "exclude": True} if model.startswith("google/") else None,
                          http_client=client, provider_preferences=preferences)
        out.update(cost_usd=result.cost_usd, provider=result.provider, usage=result.usage,
                   request_latency_ms=result.request_latency_ms, raw_response=result.text)
        parsed = parse_response(result.text, "unique")
        out.update(status="ok", text=parsed.text,
                   response={"text": parsed.text, "spans": [asdict(s) for s in parsed.spans]},
                   rendered={mode: parsed.render(mode) for mode in ("plain", "corrected", "annotated")})
    except Exception as error:  # noqa: BLE001 - private provider payloads must never print
        out["status"] = "failure:" + type(error).__name__
    out["parse_elapsed_ms"] = (time.perf_counter()-started)*1000
    return out


def selected(dataset, split):
    root, manifest, items, inventory = models.dataset(dataset, split)
    if split == "dev" and dataset == "balanced":
        hard = [r for r in items if r["cohort"] == "lexical"]
        controls = [r for r in items if r["cohort"] == "negative_control"]
        items = [hard[i] for i in np.linspace(0, len(hard)-1, 6, dtype=int)] + controls[:2]
    elif split == "test" and dataset != "private":
        selection = json.loads((models.ROOT / "speed/selection.json").read_text(encoding="utf8"))
        ids = {r["id"] for r in selection["items"] if r["dataset"] == dataset and r["split"] == split}
        items = [r for r in items if r["id"] in ids]
    return root, manifest, items, inventory


def source_hash():
    return {"runner": models.digest(__file__), "models": models.source_hashes()}


def run(args):
    profile = PROFILES[args.profile]
    source = source_hash()
    if args.split == "test":
        freeze = json.loads((ROOT / "freeze.json").read_text(encoding="utf8"))
        if freeze["profile"] != args.profile or freeze["source"] != source:
            raise ValueError("frozen_policy_mismatch")
    root, manifest, items, inventory = selected(args.dataset, args.split)
    folder = ROOT / (args.split + "-" + args.dataset + "-" + args.profile)
    policy = {"profile": args.profile, "params": profile, "source": source,
              "manifest_sha256": models.digest(manifest), "ids": [i["id"] for i in items]}
    if (folder / "policy.json").exists():
        if json.loads((folder / "policy.json").read_text(encoding="utf8")) != policy:
            raise ValueError("changed_run_policy")
    else:
        write(folder / "policy.json", policy)
    # Validate all context before any paid request.
    for item in items:
        models.inference_input(root, item, "terms+messages")
    records = []
    with httpx.Client() as client:
        for item in items:
            if datetime.now(UTC) >= datetime(2026, 10, 14, 20, 44, tzinfo=UTC):
                break
            path = folder / "attempts" / (hashlib.sha256(item["id"].encode()).hexdigest()+".json")
            if path.exists():
                record = json.loads(path.read_text(encoding="utf8"))
            else:
                record = {"id": item["id"], "arm": folder.name, "model": profile["models"][0],
                          "status": "interrupted_no_retry", "text": "", "response": None,
                          "cohort": item.get("cohort", "private"), "split": args.split,
                          "language": item.get("language", "en"), "calls": []}
                write(path, record)
                start = time.perf_counter()
                payload, removed = request(root, item, profile)
                winner = None
                with ThreadPoolExecutor(max_workers=len(profile["models"])) as executor:
                    futures = [executor.submit(call, model, payload, client,
                               profile.get("provider_preferences")) for model in profile["models"]]
                    for future in as_completed(futures):
                        result = future.result()
                        record["calls"].append(result)
                        if winner is None and result["status"] == "ok":
                            winner = result
                            record.update({k: result[k] for k in ("model", "status", "text", "response", "rendered")})
                            record["client_latency_ms"] = (time.perf_counter()-start)*1000
                            # Publish the validated winner before the paid loser drains.
                            write(path, record)
                record.update(removed_s=removed, synchronous_return_ms=(time.perf_counter()-start)*1000)
                if winner is None:
                    record["status"] = "failure:no_valid_json"
                write(path, record)
            if args.dataset != "private":
                record["metrics"] = {k: v for k, v in score_text(item["text"], record["text"],
                    item["target_terms"], inventory[item["id"]]).to_dict().items() if k != "false_terms"}
            records.append(record)
            (folder / "records.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False)+"\n"
                                                        for r in records), encoding="utf8")
            print(json.dumps({"profile": args.profile, "dataset": args.dataset,
                              "done": len(records), "total": len(items), "status": record["status"]}), flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "freeze"))
    parser.add_argument("--profile", choices=tuple(PROFILES), required=True)
    parser.add_argument("--dataset", choices=("balanced", "fresh", "private"), default="balanced")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(ROOT / "worker.lock"), timeout=0):
        if args.action == "freeze":
            if (ROOT / "freeze.json").exists():
                raise ValueError("freeze_immutable")
            write(ROOT / "freeze.json", {"profile": args.profile, "params": PROFILES[args.profile],
                                        "source": source_hash(), "frozen_utc": datetime.now(UTC).isoformat()})
        else:
            run(args)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # noqa: BLE001 - privacy boundary
        raise SystemExit("speed_recovery_failed:" + type(error).__name__) from None
