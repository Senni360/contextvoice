"""Private, resumable matched HF Whisper trie experiment; no cloud calls.

Prepare -> bounded DEV chunks -> freeze -> bounded TEST chunks -> summarize.
All references are used exclusively by scoring. Candidate contexts are frozen
prior-context copies, never populated from target/reference text.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import time
import traceback
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("D:/contextvoice-data")
RUN = DATA / "sprint3-groups/A/trie"
CHECKPOINT = DATA / "models/whisper-torch/large-v3-turbo.pt"
PRIORITY = DATA / "sprint3-coordination/gpu-priority.md"
PUBLIC_DEV = DATA / "datasets/s2-hard-human-balanced-technical-v1"
PUBLIC_TEST = DATA / "datasets/s2-hard-human-fresh-performance-v1"
USER = DATA / "datasets/user-dictation-s3"
GRID = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (2.0, 0.0), (2.0, 1.0), (4.0, 0.0), (4.0, 1.0)]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def rows(path):
    return [
        json.loads(s) for s in Path(path).read_text(encoding="utf-8-sig").splitlines() if s.strip()
    ]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(4 * 1024**2):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    temporary.replace(path)


def emit(value):
    print(json.dumps(value, allow_nan=False), flush=True)


def status(phase, **extra):
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    branch = subprocess.run(
        ["git", "branch", "--show-current"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    write(
        RUN / "status.json",
        {
            "track": "trie",
            "branch": branch,
            "branch_sha": commit,
            "updated_at": datetime.now(UTC).isoformat(),
            "phase": phase,
            "spend_usd": 0,
            "artifact_root": str(RUN),
            "commands": [
                "python scripts/group_a_trie_run.py prepare",
                "python scripts/group_a_trie_run.py run dev",
                "python scripts/group_a_trie_run.py freeze",
                "python scripts/group_a_trie_run.py run test",
                "python scripts/group_a_trie_run.py summarize",
            ],
            **extra,
        },
    )


def review_ids():
    path = DATA / "user-review/pack.json"
    return {r["id"] for r in read(path).get("clips", [])} if path.exists() else set()


def guarded_priority(seconds, now=None):
    """Read before admission AND after lock wait; no overlapping posted windows."""
    now = now or datetime.now(ZoneInfo("Europe/Amsterdam"))
    text = PRIORITY.read_text(encoding="utf-8-sig") if PRIORITY.exists() else ""
    # Posted local wall-clock windows, optionally labelled CEST/CET. Header's
    # update time is not a reservation. Conservative admission uses whole chunk.
    for left, right in re.findall(
        r"\b(\d{1,2}:\d{2})\s*(?:[–—-]|to|until)\s*(\d{1,2}:\d{2})\b", text
    ):
        lh, lm = map(int, left.split(":"))
        rh, rm = map(int, right.split(":"))
        start = now.replace(hour=lh, minute=lm, second=0, microsecond=0)
        end = now.replace(hour=rh, minute=rm, second=0, microsecond=0)
        if end <= start:
            end += timedelta(days=1)
        if now < end and now + timedelta(seconds=seconds) >= start:
            raise TimeoutError("posted GPU priority window")
    for left, right in re.findall(
        r"(\d{4}-\d\d-\d\dT[^\s]+)\s+(?:to|until|–)\s+(\d{4}-\d\d-\d\dT[^\s]+)", text
    ):
        start, end = datetime.fromisoformat(left), datetime.fromisoformat(right)
        if now < end and now + timedelta(seconds=seconds) >= start:
            raise TimeoutError("posted GPU priority window")
    if now + timedelta(seconds=seconds) >= now.replace(hour=22, minute=45, second=0, microsecond=0):
        raise TimeoutError("build deadline")


def memory_admission():
    """Check Windows commit headroom before heavy imports, under the GPU lease."""
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
            (name, ctypes.c_uint64)
            for name in ("total_phys", "available_phys", "total_commit", "available_commit",
                         "total_virtual", "available_virtual", "available_extended_virtual")
        ]

    value = MemoryStatus()
    value.length = ctypes.sizeof(value)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value)):
        raise OSError("memory admission unavailable")
    if value.available_commit < 8 * 1024**3 or value.available_phys < 4 * 1024**3:
        raise MemoryError("insufficient model admission headroom")
    return {"commit_free_bytes": value.available_commit, "physical_free_bytes": value.available_phys}


def sources():
    files = [
        ROOT / "scripts/group_a_trie_run.py",
        *sorted((ROOT / "src/contextvoice/group_a/trie").glob("*.py")),
    ]
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def public_inputs(base, split, label):
    manifest = {r["id"]: r for r in rows(base / "manifest.jsonl") if r["split"] == split}
    inventory = {r["id"]: r["context_terms"] for r in rows(base / "fa-inventory.jsonl")}
    out = []
    for saved in rows(base / "hypotheses.jsonl"):
        if saved["id"] not in manifest or saved["cohort"] not in ("lexical", "negative_control"):
            continue
        r = manifest[saved["id"]]
        context = saved["context"]
        if set(inventory[r["id"]]) != {t["text"] for t in context["terms"]}:
            raise ValueError("public FA inventory mismatch")
        path = (base / r["audio"]).resolve()
        out.append(
            {
                "id": r["id"],
                "cohort": label
                + ("_control" if saved["cohort"] == "negative_control" else "_lexical"),
                "split": split,
                "audio": str(path),
                "audio_sha256": sha(path),
                "reference": r["text"],
                "target_terms": r["target_terms"],
                "inventory": inventory[r["id"]],
                "context": context,
                "language": "en",
                "label_provenance": "publisher captions, ASR-error-conditioned public replay",
                "source": r.get("source", "unknown"),
            }
        )
    return out


def user_inputs(excluded):
    # High-support multi-engine silver; app baselines/current T3 messages never labels.
    silver_path = DATA / "runs/s3-u-eval/silver.jsonl"
    item_path = DATA / "runs/s3-u-eval/items.jsonl"
    silver = (
        {r["id"]: r for r in rows(silver_path) if r["label_tier"] == "silver"}
        if silver_path.exists()
        else {}
    )
    main = rows(USER / "manifest.jsonl")
    dev_items = [r for r in rows(item_path) if r["split"] == "dev"] if item_path.exists() else []
    items = dev_items + [r for r in main if r["split"] == "test"]
    app_path = DATA / "sprint3-c/appdicts/user_app_lexicon.json"
    static = (
        [
            {
                "text": r["term"],
                "weight": 1.0,
                "spoken_forms": [],
                "source": "copied_current_app_dictionary",
            }
            for r in read(app_path)
        ]
        if app_path.exists()
        else []
    )
    out, rejected = [], Counter()
    for r in items:
        if r["split"] == "dev" and r["id"] not in silver:
            rejected["no_silver"] += 1
            continue
        if not 0 < r.get("duration_s", 0) <= 30:
            rejected[r["split"] + "_duration_over30_or_invalid"] += 1
            continue
        label = silver.get(r["id"], {})
        p = label.get("provenance", {})
        if p.get("app_text_used_as_label") or p.get("t3_sent_text_used_as_label"):
            rejected["circular_label"] += 1
            continue
        engines = json.dumps(p.get("source_engines", [])).lower()
        if "whisper" in engines or "openai/" in engines:
            rejected["scored_engine_in_silver"] += 1
            if r["split"] == "dev":
                continue
            label, p = {}, {}
        if r["split"] == "dev" and r["id"] in excluded:
            rejected["dev_review_or_test_excluded"] += 1
            continue
        cp = USER / "contexts" / (r["context_id"] + ".json")
        context = read(cp) if cp.exists() else {"terms": []}
        # Item context_terms can be a list of strings, carrying prior bundle terms.
        # Never mine original_text, app_output_text, reference, target_terms.
        merged = {t["text"]: t for t in context.get("terms", [])}
        for t in static:
            merged.setdefault(t["text"], t)
        context = {"terms": list(merged.values())}
        audio = Path(r["audio"])
        if not audio.is_absolute():
            audio = USER / audio
        out.append(
            {
                "id": r["id"],
                "cohort": "user_" + r["split"],
                "split": r["split"],
                "audio": str(audio),
                "audio_sha256": sha(audio),
                "context": context,
                "inventory": list(merged),
                "reference": label.get("text"),
                "target_terms": label.get("target_terms", []),
                "language": r["language"],
                "label_provenance": p,
                "raw_app_baseline": r.get("transcription_text", r.get("original_text", "")),
                "processed_app_baseline": r.get("app_output_text", ""),
                "source": r.get("source", "unknown"),
            }
        )
    return out, {
        "silver_snapshot_sha256": sha(silver_path) if silver_path.exists() else None,
        "items_snapshot_sha256": sha(item_path) if item_path.exists() else None,
        "planned_test_universe": 77,
        "selected_test": sum(r["split"] == "test" for r in out),
        "test_selection": "ALL main date-heldout test clips with duration in (0,30]s; independent of label agreement; pending labels retained",
        "eligible": len(out),
        "rejected": dict(rejected),
        "context_caveat": "strictly prior bundle plus copied current app dictionary; static dictionary is hindsight vocabulary, not proven clip-time live context",
    }


def prepare():
    target = RUN / "protocol.json"
    if target.exists():
        raise ValueError("protocol already exists; preserve it")
    main = rows(USER / "manifest.jsonl")
    excluded = review_ids() | {r["id"] for r in main if r["split"] == "test"}
    public_dev = public_inputs(PUBLIC_DEV, "dev", "public_dev")
    public_test = public_inputs(PUBLIC_TEST, "test", "fresh")
    users, provenance = user_inputs(excluded)
    dev = public_dev + [r for r in users if r["split"] == "dev"]
    test = public_test + [r for r in users if r["split"] == "test"]
    if any(r["id"] in excluded for r in dev):
        raise ValueError("adaptation exclusion failed")
    # References do not contribute to any lexical candidate construction.
    protocol = {
        "created_at": datetime.now(UTC).isoformat(),
        "grid": GRID,
        "selection": "maximize lexical hits - 2*paired added FA across lexical + controls; then minimize word errors; tie prefer zero/weaker; public DEV and eligible silver DEV only",
        "dev": dev,
        "test": test,
        "user_provenance": provenance,
        "source_sha256": sources(),
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": sha(CHECKPOINT),
        "excluded_adaptation_ids": sorted(excluded),
        "dependencies": {
            x: importlib.metadata.version(x)
            for x in ["torch", "transformers", "openai-whisper", "numpy", "soundfile"]
        },
        "backend": "HF GenerationMixin beam search, mapped official large-v3-turbo; beam5 FP16 SDPA; post-log-softmax fusion without renormalization",
        "settings": {
            "beam_size": 5,
            "max_terms": 64,
            "unit_term_weight": True,
            "language": "public=en; user=auto detect per clip, common to all arms",
            "prompt": None,
        },
        "test_arm_rule": "matched zero, selected best nonzero, and prespecified high bias (4,1); primary selected zero permitted",
        "datasets": {
            str(p): sha(p)
            for p in [
                PUBLIC_DEV / "manifest.jsonl",
                PUBLIC_DEV / "hypotheses.jsonl",
                PUBLIC_DEV / "fa-inventory.jsonl",
                PUBLIC_TEST / "manifest.jsonl",
                PUBLIC_TEST / "hypotheses.jsonl",
                PUBLIC_TEST / "fa-inventory.jsonl",
                DATA / "datasets/s2-lecture-test-expansion-v1/provenance.json",
            ]
        },
        "paid_spend_usd": 0,
        "group_a_eval_protocol_sha256": sha(DATA / "sprint3-groups/A/eval/protocol.json"),
    }
    write(target, protocol)
    status("prepared", planned_dev=len(dev), planned_test=len(test), blockers=[])
    emit(
        {
            "dev": len(dev),
            "test": len(test),
            "user_eligible": len(users),
            "cohorts": dict(Counter(r["cohort"] for r in dev + test)),
        }
    )


def arm_key(arm):
    return f"c{arm[0]:g}-p{arm[1]:g}"


def extend_review_evaluation(protocol):
    """Evaluate labeled review-dev clips only AFTER public DEV policy selection.

    They never enter tuning. Publish this cohort before freeze or test inference,
    preserving the preceding protocol revision and its unchanged DEV cases.
    """
    if (RUN / "freeze.json").exists() or (RUN / "test.jsonl").exists():
        raise ValueError("review evaluation cohort must be declared before freeze/test")
    if protocol.get("review_evaluation_extension"):
        raise ValueError("review evaluation cohort already declared")
    silver_path = DATA / "runs/s3-u-eval/silver.jsonl"
    if sha(silver_path) != protocol["user_provenance"]["silver_snapshot_sha256"]:
        raise ValueError("silver changed; preserve original protocol snapshot")
    users, _ = user_inputs(set())
    review = review_ids()
    extra = [r for r in users if r["split"] == "dev" and r["id"] in review]
    for row in extra:
        row["cohort"] = "user_dev_review_eval"
    previous = sha(RUN / "protocol.json")
    write(RUN / f"protocol-before-review-eval-{previous[:12]}.json", protocol)
    protocol["test"] += extra
    protocol["review_evaluation_extension"] = {
        "declared_at": datetime.now(UTC).isoformat(), "previous_protocol_sha256": previous,
        "added_clips": len(extra), "role": "evaluation_only_after_public_dev_freeze",
        "dev_cases_unchanged": True, "references_never_decoder_inputs": True,
    }
    protocol["source_sha256"] = sources()
    write(RUN / "protocol.json", protocol)
    emit({"evaluation_only_user_dev_clips": len(extra), "planned_test_stage": len(protocol["test"])})


def metrics(records, arm, expected):
    import numpy as np

    from contextvoice.eval.metrics import score_text

    table = {r["id"]: r for r in records}
    result = {
        "planned": len(expected),
        "succeeded": 0,
        "failed": 0,
        "partial": 0,
        "unattempted": 0,
        "hits": 0,
        "targets": 0,
        "fa": 0,
        "word_errors": 0,
        "reference_words": 0,
        "added_fa_vs_zero": 0,
        "fa_unknown_rows": 0,
        "labeled_clips": 0,
        "unlabeled_clips": 0,
        "timing_successes_ms": [],
    }
    for item in expected:
        record = table.get(item["id"], {})
        value = record.get("arms", {}).get(arm, {})
        text = value.get("text", "")
        ok = value.get("status") == "ok"
        result[
            "succeeded"
            if ok
            else "partial"
            if value.get("status") == "partial"
            else "failed"
            if value
            else "unattempted"
        ] += 1
        if not ok:
            result["fa_unknown_rows"] += 1
        if ok:
            result["timing_successes_ms"].append(value["latency_ms"])
        if item["reference"] is None:
            result["unlabeled_clips"] += 1
            continue
        result["labeled_clips"] += 1
        score = score_text(item["reference"], text, item["target_terms"], item["inventory"])
        for key, value_ in [
            ("hits", score.target_hits),
            ("targets", score.target_count),
            ("fa", score.term_fa),
            ("word_errors", score.word_errors),
            ("reference_words", score.reference_words),
        ]:
            result[key] += value_
        base = record.get("arms", {}).get("c0-p0", {}).get("text", "")
        base_score = score_text(item["reference"], base, item["target_terms"], item["inventory"])
        result["added_fa_vs_zero"] += len(set(score.false_terms) - set(base_score.false_terms))
    timings = result.pop("timing_successes_ms")
    result.update(
        term_acc=result["hits"] / result["targets"] if result["targets"] else None,
        wer=result["word_errors"] / max(1, result["reference_words"]),
        warm_latency_p50_ms=float(np.percentile(timings, 50)) if timings else None,
        warm_latency_p95_ms=float(np.percentile(timings, 95)) if timings else None,
        latency_denominator=len(timings),
    )
    return result


def summarize_stage(stage, protocol):
    path = RUN / (stage + ".jsonl")
    records = rows(path) if path.exists() else []
    arms = GRID if stage == "dev" else read(RUN / "freeze.json")["test_arms"]
    selected = protocol[stage]
    groups = {"all": selected}
    for cohort in sorted({r["cohort"] for r in selected}):
        groups[cohort] = [r for r in selected if r["cohort"] == cohort]
    for language in sorted({r["language"] for r in selected if r["cohort"].startswith("user")}):
        groups["user_language_" + language] = [
            r for r in selected if r["cohort"].startswith("user") and r["language"] == language
        ]
    report = {
        "stage": stage,
        "protocol_sha256": sha(RUN / "protocol.json"),
        "complete": len(records) == len(selected) and all(r.get("status") == "ok" for r in records),
        "groups": {
            g: {arm_key(a): metrics(records, arm_key(a), items) for a in arms}
            for g, items in groups.items()
        },
        "timing": "warm audio load/resampling/mel/encoder + generation per clip; common frontend charged in full to each arm, cold load/admission and first warmup excluded; no Stop-to-composer measurement",
        "failure_policy": "all planned reference/target denominators retained; absent outputs counted empty for WER/TermAcc; FA unknown for failed/partial/unattempted rows",
        "spend_usd": 0,
    }
    write(RUN / (stage + "-summary.json"), report)
    return report


def freeze(protocol):
    if (RUN / "freeze.json").exists() or (RUN / "test.jsonl").exists():
        raise ValueError("freeze/test already exists")
    summary = summarize_stage("dev", protocol)
    if not summary["complete"]:
        raise ValueError("DEV incomplete; no freeze or TEST allowed")
    totals = summary["groups"]["all"]

    def objective(a):
        value = totals[arm_key(a)]
        return (value["hits"] - 2 * value["added_fa_vs_zero"], -value["word_errors"], -a[0], -a[1])

    winner = max(GRID, key=objective)
    nonzero = max(GRID[1:], key=objective)
    arms = sorted({tuple(GRID[0]), tuple(nonzero), (4.0, 1.0)})
    write(
        RUN / "freeze.json",
        {
            "created_at": datetime.now(UTC).isoformat(),
            "winner": winner,
            "best_nonzero": nonzero,
            "test_arms": arms,
            "protocol_sha256": sha(RUN / "protocol.json"),
            "dev_sha256": sha(RUN / "dev.jsonl"),
            "source_sha256": sources(),
            "selection_totals": totals,
            "no_test_before_freeze": True,
        },
    )
    status("frozen", winner=winner, best_nonzero=nonzero, blockers=[])
    emit({"winner": winner, "best_nonzero": nonzero, "test_arms": arms})


def run(stage, protocol, seconds, max_rows):
    from filelock import FileLock

    from contextvoice.util import gpu_lock

    if not 30 <= seconds <= 480:
        raise ValueError("chunk seconds must be in [30,480]")
    os.environ["TIKTOKEN_CACHE_DIR"] = str(RUN / "tokenizer-cache")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(RUN / "hf-cache")
    arms = GRID if stage == "dev" else read(RUN / "freeze.json")["test_arms"]
    if stage == "test" and read(RUN / "freeze.json")["source_sha256"] != sources():
        raise ValueError("source changed after freeze")
    if stage == "dev" and (RUN / "freeze.json").exists():
        raise ValueError("DEV already frozen")
    if any(r["id"] in review_ids() for r in protocol["dev"]):
        raise ValueError("rebuilt review pack overlaps DEV; do not tune")
    path = RUN / (stage + ".jsonl")
    records = rows(path) if path.exists() else []
    done = {r["id"] for r in records}
    remaining = [r for r in protocol[stage] if r["id"] not in done][:max_rows]
    if not remaining:
        emit({"remaining": 0})
        return
    status("awaiting_gpu", stage=stage, done=len(done), planned=len(protocol[stage]), blockers=[])
    guarded_priority(seconds)
    with FileLock(str(RUN / "runner.lock"), timeout=0):  # noqa: SIM117 -- admission checks separate leases
        with gpu_lock(timeout=8):
            guarded_priority(seconds)
            memory_before_import = memory_admission()
            deadline = time.monotonic() + seconds
            model = decoder = features = None
            import torch
            from whisper.tokenizer import get_tokenizer

            from contextvoice.eval.runner import load_audio
            from contextvoice.group_a.trie.hf_decoder import HFTrieDecoder, load_model

            torch.set_num_threads(2)
            torch.manual_seed(20261014)
            batch = {"stage": stage, "start": datetime.now(UTC).isoformat(), "rows": 0,
                     "memory_before_import": memory_before_import}
            try:
                emit({"phase": "loading", "stage": stage})
                load_start = time.perf_counter()
                model, dims = load_model(str(CHECKPOINT))
                tokenizer = get_tokenizer(
                    True, num_languages=dims["n_vocab"] - 51766, language="en", task="transcribe"
                )
                decoder = HFTrieDecoder(model, dims, tokenizer)
                batch["cold_load_ms"] = (time.perf_counter() - load_start) * 1000
                # Deterministic non-scored warmup before paired timings.
                import numpy as np

                with torch.inference_mode():
                    features = decoder.encode(np.zeros(1600, dtype=np.float32))
                    decoder.decode(features, {"terms": []}, deadline=deadline - 15)
                features = None
                torch.cuda.reset_peak_memory_stats()
                status(
                    "gpu_measurements",
                    stage=stage,
                    done=len(done),
                    planned=len(protocol[stage]),
                    blockers=[],
                )
                with torch.inference_mode():
                    for item in remaining:
                        if time.monotonic() >= deadline - 25:
                            break
                        if sha(item["audio"]) != item["audio_sha256"]:
                            raise ValueError("audio identity changed")
                        record = {
                            "id": item["id"],
                            "arms": {},
                            "status": "ok",
                            "protocol_sha256": sha(RUN / "protocol.json"),
                        }
                        try:
                            frontend_start = time.perf_counter()
                            audio, duration = load_audio(Path(item["audio"]))
                            record["duration_s"] = duration
                            features = decoder.encode(audio)
                            language = (
                                "en"
                                if not item["cohort"].startswith("user")
                                else decoder.language(features)
                            )
                            torch.cuda.synchronize()
                            frontend = (time.perf_counter() - frontend_start) * 1000
                            record["frontend_ms"] = frontend
                            order = arms if len(done) % 2 == 0 else list(reversed(arms))
                            for completion, prefix in order:
                                value = decoder.decode(
                                    features,
                                    item["context"],
                                    completion=completion,
                                    prefix=prefix,
                                    language=language,
                                    deadline=deadline - 15,
                                )
                                value["latency_ms"] = frontend + value["decode_ms"]
                                record["arms"][arm_key((completion, prefix))] = value
                                if value["status"] != "ok":
                                    record["status"] = "partial"
                            features = None
                        except Exception as exc:  # noqa: BLE001 -- redact backend errors
                            # No exception text/traceback: backend messages may contain private text.
                            record["status"] = "error"
                            record["error_type"] = type(exc).__name__
                            record["error_location"] = [
                                {
                                    "file": Path(f.filename).name,
                                    "line": f.lineno,
                                    "function": f.name,
                                }
                                for f in traceback.extract_tb(exc.__traceback__)[-5:]
                            ]
                            features = None
                        with path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                        records.append(record)
                        done.add(item["id"])
                        batch["rows"] += 1
                        emit(
                            {
                                "stage": stage,
                                "done": len(done),
                                "planned": len(protocol[stage]),
                                "status": record["status"],
                                "error_type": record.get("error_type"),
                            }
                        )
                        status(
                            "gpu_measurements",
                            stage=stage,
                            done=len(done),
                            planned=len(protocol[stage]),
                            blockers=[record["error_type"]] if record["status"] == "error" else [],
                        )
                        if record["status"] != "ok":
                            break
            finally:
                features = decoder = model = None
                gc.collect()
                torch.cuda.synchronize()
                batch["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                torch.cuda.empty_cache()
                batch["allocated_after_cleanup"] = torch.cuda.memory_allocated()
                batch["reserved_after_cleanup"] = torch.cuda.memory_reserved()
                batch["end"] = datetime.now(UTC).isoformat()
                batch["hold_seconds"] = seconds - (deadline - time.monotonic())
                with (RUN / "batches.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(batch) + "\n")
                emit({"released_gpu": True, **batch})
    summary = summarize_stage(stage, protocol)
    status(
        "chunk_complete",
        stage=stage,
        done=len(done),
        planned=len(protocol[stage]),
        aggregates=summary["groups"],
        blockers=[] if summary["complete"] else ["measurements incomplete"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "freeze", "summarize", "extend-review-eval"])
    parser.add_argument("stage", nargs="?", choices=["dev", "test"])
    parser.add_argument("--seconds", type=int, default=180)
    parser.add_argument("--max-rows", type=int, default=12)
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    if args.action == "prepare":
        prepare()
        return
    protocol = read(RUN / "protocol.json")
    if args.action == "extend-review-eval":
        extend_review_evaluation(protocol)
    elif args.action == "run":
        run(args.stage, protocol, args.seconds, args.max_rows)
    elif args.action == "freeze":
        freeze(protocol)
    else:
        for stage in ["dev", "test"]:
            if (RUN / (stage + ".jsonl")).exists():
                report = summarize_stage(stage, protocol)
                emit({"stage": stage, "complete": report["complete"], "groups": report["groups"]})


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001 -- redact all private input failures
        location = [
            {"file": Path(f.filename).name, "line": f.lineno, "function": f.name}
            for f in traceback.extract_tb(exc.__traceback__)[-5:]
        ]
        status("blocked_or_waiting", blockers=[type(exc).__name__], error_location=location)
        emit(
            {
                "error_type": type(exc).__name__,
                "error_location": location,
                "error_message": "redacted: inspect safe status and code location",
            }
        )
        raise SystemExit(2) from None
