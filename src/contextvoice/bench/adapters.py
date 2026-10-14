"""Replay adapters wrapping existing sprint 1–3 scoring pipelines (no ASR/LLM)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from contextvoice.eval.manifest import load_manifest, strict_json
from contextvoice.eval.metrics import score_text

from .aggregate import summarize_rows

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "scripts"


def read_jsonl(path: Path) -> list[dict]:
    return [strict_json(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def _score_controls_module():
    spec = importlib.util.spec_from_file_location("score_controls", SCRIPTS / "score_controls.py")
    if spec is None or spec.loader is None:
        raise ImportError("score_controls.py not found")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def replay_predictions_jsonl(
    eval_set: dict,
    predictions_path: Path,
    *,
    split: str | None = None,
) -> tuple[list[dict], dict]:
    manifest = eval_set.get("manifest")
    if not manifest:
        raise ValueError("eval set has no manifest")
    manifest_path = Path(manifest)
    if not manifest_path.is_absolute():
        manifest_path = (ROOT / manifest_path).resolve()
    dataset = load_manifest(manifest_path, split=split)
    predictions = {
        row["id"]: row["output_text"]
        for row in read_jsonl(predictions_path)
        if "id" in row and "output_text" in row
    }
    rows = []
    for utterance in dataset:
        text = predictions.get(utterance.id)
        status = "ok" if text is not None else "error"
        metrics = None
        error = None
        if status == "ok":
            metrics = score_text(utterance.text, text, utterance.target_terms, ()).to_dict()
        else:
            error = {"type": "MissingPrediction"}
            metrics = {
                "target_hits": 0,
                "target_count": len(utterance.target_terms),
                "term_acc": None,
                "term_fa": None,
                "false_terms": None,
                "word_errors": 0,
                "reference_words": 0,
                "wer": None,
            }
        rows.append(
            {
                "id": utterance.id,
                "status": status,
                "reference": utterance.text,
                "text": text,
                "metrics": metrics,
                "error": error,
                "split": utterance.split,
            }
        )
    return rows, summarize_rows([r for r in rows if r["status"] == "ok"])


def replay_wildcard_rows(
    eval_set: dict,
    rows_path: Path,
    *,
    cohort: str | None = "lexical",
    split: str | None = "test",
) -> tuple[list[dict], dict]:
    manifest = eval_set.get("manifest")
    if not manifest:
        raise ValueError("eval set has no manifest")
    root = Path(manifest).resolve() if Path(manifest).is_absolute() else (ROOT / manifest).resolve()
    dataset_root = root.parent
    inventory_path = dataset_root / "fa-inventory.jsonl"
    inventory = {}
    if inventory_path.exists():
        inventory = {r["id"]: r["context_terms"] for r in read_jsonl(inventory_path)}
    by_id = {u.id: u for u in load_manifest(root)}
    saved = read_jsonl(rows_path)
    rows = []
    for row in saved:
        if cohort and row.get("cohort") != cohort:
            continue
        if split and row.get("split") != split:
            continue
        utterance = by_id.get(row["id"])
        if utterance is None:
            continue
        context_terms = inventory.get(row["id"], [])
        text = row.get("text") or ""
        status = row.get("status", "ok")
        metrics = None
        if status == "ok":
            metrics = score_text(
                utterance.text, text, utterance.target_terms, context_terms
            ).to_dict()
        else:
            metrics = {
                "target_hits": 0,
                "target_count": len(utterance.target_terms),
                "term_acc": None,
                "term_fa": None,
                "false_terms": None,
                "word_errors": 0,
                "reference_words": 0,
                "wer": None,
            }
        latency = row.get("request_latency_ms") or row.get("latency_ms")
        rows.append(
            {
                "id": row["id"],
                "status": status,
                "cohort": row.get("cohort"),
                "reference": utterance.text,
                "text": text,
                "metrics": metrics,
                "latency_ms": latency,
                "split": row.get("split"),
            }
        )
    latency_key = "latency_ms"
    summary = summarize_rows(rows, latency_key=latency_key)
    return rows, summary


def replay_sprint2_results(
    path: Path,
    *,
    backend: str | None = None,
    context: str | None = None,
    decision: str | None = None,
) -> tuple[list[dict], dict]:
    rows = []
    for row in read_jsonl(path):
        if row.get("schema") != "contextvoice.sprint2.result.v1":
            continue
        if backend and row.get("backend") != backend:
            continue
        if context and row.get("context") != context:
            continue
        if decision and row.get("decision") != decision:
            continue
        timing = row.get("timings_ms") or {}
        latency = timing.get("fresh_composed") or timing.get("processing")
        rows.append(
            {
                "id": row["id"],
                "status": row.get("status", "ok"),
                "metrics": row["metrics"],
                "latency_ms": latency,
                "backend": row.get("backend"),
                "context": row.get("context"),
                "decision": row.get("decision"),
            }
        )
    return rows, summarize_rows(rows)


def replay_dictation_controls(
    eval_set: dict,
    predictions_path: Path,
    *,
    mode: str = "strict",
) -> tuple[list[dict], dict]:
    controls_path = eval_set.get("controls") or "data/controls/dictation_controls.jsonl"
    controls_file = Path(controls_path)
    if not controls_file.is_absolute():
        controls_file = (ROOT / controls_file).resolve()
    mod = _score_controls_module()
    controls = mod.load_controls(controls_file)
    predictions = mod.load_predictions(predictions_path)
    report = mod.score(controls, predictions, modes=(mode,), require_complete=True, include_items=True)
    items = report["modes"][mode]["items"]
    summary = {
        "controls": report["controls"],
        "scored": report["scored"],
        "mode": mode,
        "trap_change_rate": report["modes"][mode]["overall"]["trap_change_rate"],
        "trap_changed": report["modes"][mode]["overall"]["trap_changed"],
        "trap_spans": report["modes"][mode]["overall"]["trap_spans"],
        "tempting_insertions": report["modes"][mode]["overall"]["tempting_insertions"],
    }
    rows = [{"id": it["id"], "status": "ok", "metrics": it, "mode": mode} for it in items]
    return rows, summary


def replay_eval_runner_report(path: Path) -> tuple[list[dict], dict]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    summary = data.get("summary") or data
    rows = data.get("rows") or []
    if rows:
        normalized = []
        for row in rows:
            normalized.append(
                {
                    "id": row["id"],
                    "status": row.get("status", "ok"),
                    "metrics": row["metrics"],
                    "latency_ms": (row.get("timings_ms") or {}).get("total"),
                }
            )
        return normalized, summarize_rows(normalized)
    return [], {
        "term_acc": summary.get("term_acc"),
        "wer_micro": summary.get("wer"),
        "term_fa_total": summary.get("term_fa_count"),
        "target_hits": summary.get("target_hits"),
        "target_count": summary.get("target_count"),
        "successful": summary.get("succeeded"),
        "failed": summary.get("failed"),
        "latency_ms": (summary.get("timings_ms") or {}).get("total"),
    }


ADAPTERS = {
    "predictions_jsonl": replay_predictions_jsonl,
    "wildcard_rows": replay_wildcard_rows,
    "sprint2_results": replay_sprint2_results,
    "dictation_controls": replay_dictation_controls,
    "eval_runner_report": replay_eval_runner_report,
}


def run_adapter(method: dict, eval_set: dict | None, artifacts: dict, options: dict) -> tuple[list[dict], dict]:
    adapter_name = method["adapter"]
    if adapter_name not in ADAPTERS:
        raise ValueError(f"unknown adapter {adapter_name!r}")
    fn = ADAPTERS[adapter_name]
    if adapter_name == "predictions_jsonl":
        return fn(eval_set, Path(artifacts["predictions"]), split=options.get("split"))
    if adapter_name == "wildcard_rows":
        return fn(
            eval_set,
            Path(artifacts["rows"]),
            cohort=options.get("cohort", "lexical"),
            split=options.get("split", "test"),
        )
    if adapter_name == "sprint2_results":
        return fn(
            Path(artifacts["results"]),
            backend=options.get("backend"),
            context=options.get("context"),
            decision=options.get("decision"),
        )
    if adapter_name == "dictation_controls":
        return fn(eval_set, Path(artifacts["predictions"]), mode=options.get("mode", "strict"))
    if adapter_name == "eval_runner_report":
        return fn(Path(artifacts["report"]))
    raise ValueError(f"adapter {adapter_name!r} is not wired")
