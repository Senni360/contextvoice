"""Group C: one guarded audio chat, frozen DEV policy, failure-inclusive scoring.

Private inputs/results never print. All generated artifacts stay under Group C.
Sequential loop + process lock means at most one clip for this worker.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import time
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import soundfile as sf
from filelock import FileLock

from contextvoice import llm
from contextvoice.eval.manifest import safe_relative_path
from contextvoice.eval.metrics import score_text
from contextvoice.oneshot import SCHEMA, SYSTEM, build_context, parse_response
from contextvoice.oneshot.structured import SCHEMA_UNIQUE, SYSTEM_UNIQUE, ResponseError

ROOT = Path("D:/contextvoice-data/sprint3-groups/C")
RUN = ROOT / "models"
TAG = "s3-gc-models"
BUDGET = 3.0
DATA = Path("D:/contextvoice-data/datasets")
MODELS = (
    "google/gemini-3.1-flash-lite", "google/gemini-2.5-flash-lite",
    "google/gemini-3.8-flash", "google/gemini-3.1-pro-preview",
    "openai/gpt-audio-mini", "openai/gpt-audio",
    "mistralai/voxtral-small-24b-2507", "qwen/qwen3.8-omni-flash",
    "xiaomi/mimo-v2.6-flash", "thinkingmachines/inkling-small",
    "meta/muse-wonder", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "perceptron/perceptron-mk1.5", "google/gemini-3.5-flash", "google/gemini-4-argon",
)


def rows(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8-sig").splitlines() if x.strip()]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write(path, value):
    path = Path(path).resolve()
    path.relative_to(ROOT.resolve())
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    temporary.replace(path)


def source_hashes():
    repo = Path(__file__).resolve().parents[1]
    return {str(p.relative_to(repo)): digest(p) for p in [
        Path(__file__), repo / "src/contextvoice/oneshot/structured.py",
        repo / "src/contextvoice/llm.py",
    ]}


def spend():
    with llm._LEDGER_LOCK:
        ledger = [r for r in rows(llm.LEDGER) if r.get("tag") == TAG] if llm.LEDGER.exists() else []
    byid = {}
    for row in ledger:
        byid.setdefault(row["request_id"], []).append(row)
    return {
        "tag": TAG, "cap_usd": BUDGET,
        "recorded_including_reservations_usd": sum(r.get("cost_usd", 0) for r in ledger),
        "settled_usd": sum(r.get("actual_cost_usd", 0) for r in ledger),
        "unresolved_usd": sum(sum(r.get("cost_usd", 0) for r in rr)
                              for rr in byid.values() if rr[-1]["status"] not in {"settled", "rejected"}),
        "ledger_requests": len(byid),
    }


def dataset(name, split):
    """Join metadata offline; references are never returned to request builder."""
    if name == "private":
        path = Path("D:/contextvoice-data/runs/s3-u-eval/items.jsonl")
        root = DATA / "user-dictation-s3"
        rr = [r for r in rows(path) if r["split"] == split and r["has_prior_context"]]
        return root, path, rr, {}
    root = DATA / {"balanced": "s2-hard-human-balanced-technical-v1",
                   "fresh": "s2-hard-human-fresh-performance-v1"}[name]
    manifest = root / "manifest.jsonl"
    lexical = {r["id"] for r in rows(root / "technical-lexical-manifest.jsonl")}
    saved = {r["id"]: r for r in rows(root / "hypotheses.jsonl")}
    inventory = {r["id"]: r["context_terms"] for r in rows(root / "fa-inventory.jsonl")}
    rr = []
    for row in rows(manifest):
        raw = saved[row["id"]]
        if row["split"] == split and (row["id"] in lexical or raw["cohort"] == "negative_control"):
            rr.append({**row, "cohort": raw["cohort"], "record": raw["record"],
                       "source_context_policy": raw.get("provenance", {}).get("context_policy", "")})
    return root, manifest, rr, inventory


def inference_input(root, item, variant):
    ctx = json.loads(safe_relative_path(root, f"contexts/{item['context_id']}.json").read_text(encoding="utf8"))
    provenance = item.get("context_provenance")
    if provenance is not None:
        recorded = datetime.fromisoformat(item["recorded_at"])
        cutoff = datetime.fromisoformat(provenance["cutoff_at"])
        if (recorded-cutoff).total_seconds() + 0.001 < item["duration_s"] + 5:
            raise ValueError("unsafe_private_cutoff")
    if provenance is None:
        record = item["record"]
        if "context_prior_end_s" in record and "start_s" in record:
            if record["context_prior_end_s"] > record["start_s"]:
                raise ValueError("public_context_overlap")
        elif not item["source_context_policy"].startswith(
            "Fixed task abstract/vocabulary plus ALL completed manually verified same-meeting turns ending <= clip start - 0.05s"
        ):
            raise ValueError("public_context_provenance_missing")
    # Only prior spelling context. Audio/ID/reference/baselines cannot enter text payload.
    return build_context(ctx, variant, provenance)


def wav_part(path):
    audio, rate = sf.read(path, dtype="int16", always_2d=True)
    if rate != 16000 or audio.shape[1] != 1:
        raise ValueError("requires_mono_16k_pcm")
    buffer = io.BytesIO()
    sf.write(buffer, audio, rate, format="WAV", subtype="PCM_16")
    return {"type": "input_audio", "input_audio": {
        "data": base64.b64encode(buffer.getvalue()).decode("ascii"), "format": "wav"
    }}, len(audio) / rate


def params(args):
    return {"model": args.model, "variant": args.variant, "max_tokens": 1024,
            "timeout": 35, "response_mode": args.response_mode, "temperature": 0,
            "anchor_mode": args.anchor_mode}


def call_one(root, item, settings):
    start = time.perf_counter()
    result = {"id": item["id"], "model": settings["model"], "status": "preparation_failure",
              "text": "", "response": None, "cohort": item.get("cohort", "private"),
              "split": item["split"], "language": item.get("language", "en"),
              "control_candidate": item.get("control_candidate"),
              "timings_ms": {}, "called": False, "cost_usd": None}
    try:
        context = inference_input(root, item, settings["variant"])
        prep_context = time.perf_counter()
        part, seconds = wav_part(safe_relative_path(root, item["audio"]))
        payload = json.dumps(context, ensure_ascii=False, separators=(",", ":"))
        result.update(audio_seconds=seconds, audio_sha256=digest(safe_relative_path(root, item["audio"])),
                      context=context, context_utf8_bytes=len(payload.encode("utf8")))
        result["timings_ms"].update(context=(prep_context-start)*1000,
                                    encoding=(time.perf_counter()-prep_context)*1000)
        result["called"] = True
        response = llm.chat([
            {"role": "system", "content": SYSTEM_UNIQUE if settings["anchor_mode"] == "unique" else SYSTEM},
            {"role": "user", "content": [{"type": "text", "text": payload}, part]},
        ], settings["model"], tag=TAG, budget_usd=3.0, max_tokens=settings["max_tokens"],
            temperature=settings["temperature"], timeout=settings["timeout"],
            response_schema=(SCHEMA_UNIQUE if settings["anchor_mode"] == "unique" else SCHEMA)
                if settings["response_mode"] == "schema" else None,
            reasoning={"effort": "low", "exclude": True} if settings["model"].startswith("google/") else None)
        result.update(raw_response=response.text, model=response.model, cost_usd=response.cost_usd,
                      usage=response.usage, provider=response.provider, service_tier=response.service_tier,
                      finish_reason=response.finish_reason, request_latency_ms=response.request_latency_ms)
        result["timings_ms"]["client"] = response.latency_ms
        parsed = parse_response(response.text, settings["anchor_mode"])
        result.update(status="ok", text=parsed.text, response={"text": parsed.text,
                      "spans": [asdict(x) for x in parsed.spans]},
                      rendered={mode: parsed.render(mode) for mode in ("plain", "corrected", "annotated")})
    except ResponseError as exc:
        result["status"] = "invalid:" + str(exc)
    except llm.BudgetExceeded as exc:
        # Guard errors contain fixed model/pricing/budget descriptions, never input text.
        result.update(status="blocked_guard", guard_reason=str(exc))
    except Exception as exc:  # noqa: BLE001 - preserve every attempt without private exception text
        # Never serialize provider exception strings (may contain private input).
        result["status"] = "failure:" + type(exc).__name__
    result["timings_ms"]["stop_to_parsed"] = (time.perf_counter()-start)*1000
    return result


def summarize(records):
    summary = {}
    for cohort in sorted({r["cohort"] for r in records} | {"all"}):
        group = [r for r in records if cohort == "all" or r["cohort"] == cohort]
        times = [r["timings_ms"]["stop_to_parsed"] for r in group if r["status"] == "ok"
                 and r["timings_ms"].get("stop_to_parsed") is not None]
        http = [r["request_latency_ms"] for r in group if r.get("request_latency_ms") is not None]
        totals = Counter()
        for r in group:
            totals.update({k:v for k,v in r.get("metrics", {}).items()
                           if k in {"target_hits", "target_count", "term_fa", "word_errors", "reference_words"}})
        summary[cohort] = {
            "clips": len(group), "ok": sum(r["status"] == "ok" for r in group),
            "statuses": dict(Counter(r["status"] for r in group)), **totals,
            "term_acc": totals["target_hits"] / totals["target_count"] if totals["target_count"] else None,
            "wer": totals["word_errors"] / totals["reference_words"] if totals["reference_words"] else None,
            "term_fa": totals["term_fa"] if all(r["status"] == "ok" for r in group) else None,
            "observed_term_fa": totals["term_fa"],
            "latency_success_n": len(times),
            "stop_to_parsed_p50_ms": float(np.percentile(times,50)) if times else None,
            "stop_to_parsed_p95_ms": float(np.percentile(times,95)) if times else None,
            "http_p50_ms": float(np.percentile(http,50)) if http else None,
            "http_p95_ms": float(np.percentile(http,95)) if http else None,
            "uncertain_spans": sum(len((r.get("response") or {}).get("spans", [])) for r in group),
        }
    return summary


def run(args):
    if not args.allow_cloud:
        raise ValueError("explicit_cloud_opt_in_required")
    folder = RUN / args.run
    folder.resolve().relative_to(RUN.resolve())
    settings = params(args)
    if args.split == "test":
        policy = json.loads((RUN / "freeze.json").read_text(encoding="utf8"))
        if policy["params"] != settings or policy["source_hashes"] != source_hashes():
            raise ValueError("test_requires_exact_frozen_policy")
        registry = RUN / f"test-{args.dataset}-registry.json"
        binding = {"run": args.run, "freeze_sha256": digest(RUN / "freeze.json")}
        if registry.exists() and json.loads(registry.read_text()) != binding:
            raise ValueError("test_already_registered")
        write(registry, binding)
    root, manifest, selected, inventory = dataset(args.dataset, args.split)
    if args.limit:
        # Evenly spaced metadata-only selection; controls are separately included.
        hard = [r for r in selected if r.get("cohort") != "negative_control"]
        controls = [r for r in selected if r.get("cohort") == "negative_control"]
        selected = [hard[i] for i in np.linspace(0,len(hard)-1,min(args.limit,len(hard)),dtype=int)]
        selected += controls[:2]
    policy = {"params": settings, "source_hashes": source_hashes(), "manifest_sha256": digest(manifest),
              "ids": [r["id"] for r in selected], "dataset": args.dataset, "split": args.split}
    if (folder / "policy.json").exists():
        if json.loads((folder / "policy.json").read_text(encoding="utf8")) != policy:
            raise ValueError("immutable_run_mismatch")
    else:
        write(folder / "policy.json", policy)
    saved = []
    for index, item in enumerate(selected):
        if datetime.now(UTC) >= datetime(2026, 10, 14, 20, 44, tzinfo=UTC):
            break
        file = folder / "attempts" / (hashlib.sha256(item["id"].encode()).hexdigest() + ".json")
        if file.exists():
            result = json.loads(file.read_text(encoding="utf8"))
        else:
            # Durable marker before dispatch; interrupted attempts cannot be paid again.
            write(file, {"id": item["id"], "status": "interrupted_no_retry", "text": "",
                         "cohort": item.get("cohort", "private"), "timings_ms": {}, "called": False})
            result = call_one(root, item, settings)
            if args.dataset != "private":
                metrics = score_text(item["text"], result["text"], item["target_terms"], inventory[item["id"]])
                result["metrics"] = {k:v for k,v in metrics.to_dict().items() if k != "false_terms"}
                result["render_metrics"] = {
                    mode: {k:v for k,v in score_text(item["text"], text, item["target_terms"],
                                  inventory[item["id"]]).to_dict().items() if k != "false_terms"}
                    for mode,text in result.get("rendered", {}).items() if mode != "annotated"
                }
            write(file, result)
        # Interrupted marker also retains all reference/target denominators.
        if args.dataset != "private" and "metrics" not in result:
            result["metrics"] = {k:v for k,v in score_text(item["text"], "", item["target_terms"],
                                  inventory[item["id"]]).to_dict().items() if k != "false_terms"}
        result["arm"] = args.run
        saved.append(result)
        (folder / "records.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in saved), encoding="utf8")
        summary = {"quality": summarize(saved), "spend": spend(), "planned_clips": len(selected)}
        write(folder / "summary.json", summary)
        write(ROOT / "coordination/models-progress.json", {
            "updated_utc": datetime.now(UTC).isoformat(), "branch": "w/s3-gc-models",
            "status": "running", "run": args.run, "done": len(saved), "planned": len(selected),
            "outputs": str(folder / "records.jsonl"), "summary": str(folder / "summary.json"),
            "schema": "response={text,spans:[start,end,text,heard,candidates,confidence]}; final-text anchors",
            "no_valid_output": "text empty on failures; never credits saved ASR", "spend": summary["spend"],
        })
        if (index+1) % 10 == 0 or index == len(selected)-1:
            print(json.dumps({"run": args.run, "done": len(saved), "planned":len(selected),
                              "statuses":dict(Counter(r["status"] for r in saved))}), flush=True)


def freeze(args):
    if (RUN / "freeze.json").exists():
        raise ValueError("freeze_already_exists")
    p = json.loads((RUN / args.run / "policy.json").read_text(encoding="utf8"))
    if p["split"] != "dev" or p["source_hashes"] != source_hashes():
        raise ValueError("freeze_requires_current_dev_run")
    write(RUN / "freeze.json", {**p, "frozen_utc": datetime.now(UTC).isoformat(),
          "frozen_before_test": True, "dev_run": args.run,
          "selection_rule": "DEV valid-output rate, hits-2*strictFA, WER, then Stop-to-parsed latency; no TEST tuning",
          "decision_reason": args.reason})


def replay(args):
    """Current parser applied to archived DEV responses, without new inference.

    Producer hashes/status/timings remain explicitly separate. The prompt and
    context must still match before this evidence can select a deployment policy.
    """
    original = RUN / args.run
    policy = json.loads((original / "policy.json").read_text(encoding="utf8"))
    if policy["split"] != "dev":
        raise ValueError("replay_selection_is_dev_only")
    root, manifest, items, inventory = dataset(policy["dataset"], "dev")
    if digest(manifest) != policy["manifest_sha256"]:
        raise ValueError("replay_source_changed")
    byid = {i["id"]: i for i in items}
    folder = RUN / (args.run + "-dedup-replay")
    if (folder / "records.jsonl").exists():
        raise ValueError("replay_already_exists")
    output = []
    for source in rows(original / "records.jsonl"):
        item = byid[source["id"]]
        if source.get("context") != inference_input(root, item, policy["params"]["variant"]):
            raise ValueError("replay_context_mismatch")
        result = {**source, "producer_status": source["status"], "inference_reused": True,
                  "new_llm_calls": 0, "arm": folder.name,
                  "timings_ms": {**source["timings_ms"],
                                 "historical_stop_to_parsed": source["timings_ms"].get("stop_to_parsed"),
                                 "stop_to_parsed": None}}
        try:
            parsed = parse_response(source["raw_response"], policy["params"]["anchor_mode"])
            result.update(status="ok", text=parsed.text, response={"text": parsed.text,
                          "spans": [asdict(s) for s in parsed.spans]},
                          rendered={mode: parsed.render(mode) for mode in ("plain", "corrected", "annotated")})
        except (KeyError, ResponseError):
            result.update(text="", response=None, rendered={})
        if policy["dataset"] != "private":
            result["metrics"] = {k: v for k, v in score_text(item["text"], result["text"],
                item["target_terms"], inventory[item["id"]]).to_dict().items() if k != "false_terms"}
        output.append(result)
    write(folder / "policy.json", {**policy, "source_hashes": source_hashes(),
          "producer_source_hashes": policy["source_hashes"], "producer_run": args.run,
          "offline_parser_change": "exact_candidate_dedup_only; unchanged_prompt_context_audio",
          "latency_scope": "no_new_inference_or_EndToEnd_timing"})
    (folder / "records.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in output), encoding="utf8")
    write(folder / "summary.json", {"quality": summarize(output), "spend": spend(),
                                   "planned_clips": len(output), "new_llm_calls": 0})
    print(json.dumps({"replay": folder.name, "clips": len(output),
                      "statuses": dict(Counter(r["status"] for r in output)), "new_llm_calls": 0}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "freeze", "spend", "preflight", "replay"])
    parser.add_argument("--dataset", choices=["balanced", "fresh", "private"], default="balanced")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--run", default="pilot-lite-terms")
    parser.add_argument("--model", choices=MODELS, default=MODELS[0])
    parser.add_argument("--variant", choices=["terms", "terms+messages", "terms+spoken-forms"], default="terms")
    parser.add_argument("--response-mode", choices=["schema", "prompt"], default="schema")
    parser.add_argument("--anchor-mode", choices=["offsets", "unique"], default="offsets")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--allow-cloud", action="store_true")
    parser.add_argument("--reason", default="DEV selection")
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    with FileLock(str(RUN / "worker.lock"), timeout=0):
        if args.action == "spend":
            print(json.dumps(spend()))
        elif args.action == "freeze":
            freeze(args)
        elif args.action == "replay":
            replay(args)
        elif args.action == "preflight":
            root, _, selected, _ = dataset(args.dataset, args.split)
            errors = Counter()
            for item in selected:
                try:
                    inference_input(root, item, args.variant)
                except KeyError as error:
                    key = error.args[0]
                    allowed = {"audio", "context_id", "record", "context_prior_end_s", "start_s",
                               "cutoff_at", "created_at", "recorded_at", "duration_s"}
                    errors["KeyError:" + (key if key in allowed else "other_field")] += 1
                except (OSError, ValueError, TypeError) as error:
                    code = error.args[0] if error.args else ""
                    known = {"unsafe_private_cutoff", "prior_context_provenance", "timestamp_timezone",
                             "public_context_overlap"}
                    errors[type(error).__name__] += 1
                    if code in known:
                        errors["safe_reason:" + code] += 1
            print(json.dumps({"dataset": args.dataset, "split": args.split,
                              "clips": len(selected), "preflight_errors": dict(errors)}))
        else:
            run(args)


if __name__ == "__main__":
    # Exception messages may hold paths/private data. Only categorical CLI failure prints.
    try:
        main()
    except Exception as error:  # noqa: BLE001 - privacy-safe CLI boundary
        print("group_c_models_failed:" + type(error).__name__)
        raise SystemExit(1) from None
