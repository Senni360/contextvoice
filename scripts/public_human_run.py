"""Full frozen human cohorts, fresh CPU Parakeet and paired conservative aliases.

No labels cross the PipelineInput/context inference boundary. All bulky artifacts
live on D:. A supervisor bounds the native model episode and fills missing rows.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import signal
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from contextvoice.eval.manifest import load_context, load_manifest
from contextvoice.eval.metrics import score_text
from contextvoice.eval.runner import PipelineInput, load_audio
from contextvoice.types import ContextBundle, Term

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = Path("D:/contextvoice-data/runs/public-human/full-cpu2")
COHORTS = {"librispeech-test-clean": 240, "ami-technical-test": 160}
STOP = False


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def append_json(path, value):
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def utc_now():
    return datetime.now(UTC).isoformat()


def packages():
    result = {}
    for name in ("numpy", "onnx-asr", "onnxruntime", "onnxruntime-gpu", "soundfile", "psutil"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def load_snapshot():
    """Names/PIDs/CPU counters only: never inspect command lines or environment."""
    try:
        import psutil
    except ImportError:
        return {
            "observed_at": utc_now(),
            "available": False,
            "note": "Other workers share CPU; utilization instrumentation unavailable.",
        }
    processes = []
    for process in psutil.process_iter(["pid", "name", "cpu_times"]):
        try:
            if "python" in (process.info["name"] or "").lower():
                cpu = process.info["cpu_times"]
                processes.append(
                    {
                        "pid": process.pid,
                        "name": process.info["name"],
                        "cpu_seconds": cpu.user + cpu.system,
                    }
                )
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return {
        "observed_at": utc_now(),
        "available": True,
        "system_cpu_percent_since_previous_sample": psutil.cpu_percent(),
        "logical_cpus": psutil.cpu_count(),
        "python_processes": processes,
    }


def prepare(run, data_root, model_dir, episode_seconds):
    if run.drive.lower() != "d:":
        raise ValueError("Run artifacts must live on D:")
    run.mkdir(parents=True, exist_ok=False)
    model_names = (
        "config.json",
        "decoder_joint-model.onnx",
        "encoder-model.onnx",
        "encoder-model.onnx.data",
        "vocab.txt",
        "contextvoice-download.json",
    )
    model_hashes = {name: file_hash(model_dir / name) for name in model_names}
    download = json.loads((model_dir / "contextvoice-download.json").read_text())
    for item in download["files"]:
        if item.get("lfs") and model_hashes[item["rfilename"]] != item["lfs"]["sha256"]:
            raise ValueError("Resident model does not match pinned download SHA256")
    paths = {
        ROOT / "scripts/public_human_run.py",
        ROOT / "src/contextvoice/types.py",
        ROOT / "src/contextvoice/config.py",
        ROOT / "src/contextvoice/util.py",
    }
    for package in ("asr", "fusion", "eval"):
        paths.update((ROOT / "src/contextvoice" / package).rglob("*.py"))
    source_hashes = {str(path.relative_to(ROOT)): file_hash(path) for path in sorted(paths)}
    from contextvoice.fusion.config import FusionConfig

    settings = {
        "engine": "parakeet",
        "model": "nemo-parakeet-tdt-0.6b-v3",
        "device": "cpu",
        "providers": ["CPUExecutionProvider"],
        "cpu_threads": 2,
        "inter_op_threads": 1,
        "chunk_seconds": 20.0,
        "quantization": None,
        "asr_hints": False,
        "seed": 42,
        "fusion": asdict(FusionConfig(mode="conservative")),
        "cache_mode": "fresh_cpu_inference",
        "resident": True,
        "dependencies": packages(),
    }
    rows, datasets = [], {}
    for name, expected in COHORTS.items():
        root = data_root / name
        dataset = load_manifest(root / "manifest.jsonl")
        if len(dataset) != expected:
            raise ValueError(f"Frozen cohort {name} expected {expected}, got {len(dataset)}")
        provenance = json.loads((root / "provenance.json").read_text())
        if provenance["manifest_sha256"] != dataset.sha256:
            raise ValueError("Frozen manifest hash differs from dataset provenance")
        sidecars = {
            row["id"]: row
            for row in map(json.loads, (root / "records.jsonl").read_text().splitlines())
        }
        datasets[name] = {
            "manifest_sha256": dataset.sha256,
            "provenance_sha256": file_hash(root / "provenance.json"),
            "records_sha256": file_hash(root / "records.jsonl"),
            "provenance": provenance,
        }
        for record in dataset:
            context = load_context(record.context_path) if record.context_path else ContextBundle()
            audio_hash = file_hash(record.audio_path)
            source = sidecars[record.id]
            if source.get("output_audio_sha256") != audio_hash:
                raise ValueError(f"Frozen audio hash differs from source sidecar: {record.id}")
            # Keep source annotation exclusively on the scoring/provenance side.
            rows.append(
                {
                    "dataset": name,
                    "id": record.id,
                    "audio_path": str(record.audio_path),
                    "context_id": record.context_id,
                    "context": asdict(context),
                    "context_sha256": file_hash(record.context_path)
                    if record.context_path
                    else digest(asdict(context)),
                    "audio_sha256": audio_hash,
                    "source_provenance": source,
                    "reference": record.text,
                    "target_terms": list(record.target_terms),
                }
            )
    # Interleave cohorts so a partial episode does not silently omit AMI.
    ordered = []
    groups = [[r for r in rows if r["dataset"] == name] for name in COHORTS]
    for index in range(max(map(len, groups))):
        ordered.extend(group[index] for group in groups if index < len(group))
    plan = {
        "schema_version": 1,
        "started_at": utc_now(),
        "rows": ordered,
        "datasets": datasets,
        "model_dir": str(model_dir),
        "model_revision": download["revision"],
        "model_hashes": model_hashes,
        "source_hashes": source_hashes,
        "settings": settings,
        "settings_sha256": digest(settings),
        "model_sha256": digest(model_hashes),
        "source_sha256": digest(source_hashes),
        "episode_seconds": episode_seconds,
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "packages": packages(),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "cpu_processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "concurrent_load_start": load_snapshot(),
        "spend_usd": 0,
        "external_cache_reused": False,
        "cache_reuse_note": "Fresh CPU inference; legacy cache source/dependency identity differs.",
    }
    write_json(run / "plan.json", plan)
    return plan


def scoring(reference, text, targets, context):
    strict = score_text(reference, text, targets, context).to_dict()
    lexical = score_text(
        reference.casefold(),
        text.casefold(),
        [t.casefold() for t in targets],
        [t.casefold() for t in context],
    ).to_dict()
    return {"strict": strict, "lexical_casefold": lexical}


def validate_words(transcript, duration):
    previous = 0.0
    for word in transcript.words:
        if (
            not all(math.isfinite(x) for x in (word.start, word.end, word.prob))
            or not 0 <= word.start <= word.end <= duration + 1e-5
            or word.start < previous
            or not 0 <= word.prob <= 1
        ):
            raise ValueError("Invalid ASR word timestamps/probabilities")
        previous = word.start
    return {
        "word_count": len(transcript.words),
        "validation": "passed" if transcript.words else "unavailable",
        "timings": "token onsets; word ends inferred from next onset/clip end",
        "probabilities": "geometric token logprob aggregation; 1.0 if absent",
        "not_independent_alignment": True,
    }


def infer(request: PipelineInput, context: ContextBundle, engine):
    """Only safe file metadata, audio and supplied context enter model stages."""
    started = time.perf_counter()
    audio, duration = load_audio(request.audio_path)
    prepare_s = time.perf_counter() - started
    started = time.perf_counter()
    transcript = engine.transcribe(audio, None)  # backend supports no ASR hints
    asr_s = time.perf_counter() - started
    metadata = validate_words(transcript, duration)
    # The caller applies aliases separately so an alias failure preserves plain.
    return transcript, duration, prepare_s, asr_s, metadata


def stop_requested(_signum, _frame):
    global STOP
    STOP = True


def worker(run):
    import numpy as np

    from contextvoice.asr.parakeet import ParakeetEngine
    from contextvoice.fusion import fuse_no_phones
    from contextvoice.fusion.config import FusionConfig

    plan = json.loads((run / "plan.json").read_text())
    np.random.seed(42)
    signal.signal(signal.SIGINT, stop_requested)
    signal.signal(signal.SIGTERM, stop_requested)
    engine = ParakeetEngine(device="cpu", model_dir=plan["model_dir"], cpu_threads=2)
    episode_start = time.perf_counter()
    try:
        cold_start = time.perf_counter()
        with engine.session():
            cold_load_s = time.perf_counter() - cold_start
            write_json(
                run / "startup.json",
                {
                    "cold_model_load_s": cold_load_s,
                    "model_loaded": engine.loaded,
                    "device": engine.effective_device,
                    "started_at": utc_now(),
                },
            )
            for index, row in enumerate(plan["rows"]):
                if STOP or time.perf_counter() - episode_start >= plan["episode_seconds"]:
                    break
                started = time.perf_counter()
                context = ContextBundle(
                    [Term(**t) for t in row["context"]["terms"]],
                    row["context"]["snippets"],
                    row["context"]["summary"],
                )
                request = PipelineInput(row["id"], Path(row["audio_path"]), row["context_id"])
                result = {
                    "id": row["id"],
                    "dataset": row["dataset"],
                    "audio_sha256": row["audio_sha256"],
                    "context_sha256": row["context_sha256"],
                    "model_sha256": plan["model_sha256"],
                    "settings_sha256": plan["settings_sha256"],
                    "source_sha256": plan["source_sha256"],
                    "cache_key": digest(
                        [
                            row["audio_sha256"],
                            row["context_sha256"],
                            plan["model_sha256"],
                            plan["settings_sha256"],
                            plan["source_sha256"],
                        ]
                    ),
                    "execution": "fresh_cpu_inference",
                    "variants": {},
                    "startup": "first_call_after_cold_load" if index == 0 else "warm",
                    "observed_at": utc_now(),
                }
                try:
                    if file_hash(request.audio_path) != row["audio_sha256"]:
                        raise ValueError("Audio changed after cohort freeze")
                    transcript, duration, prepare_s, asr_s, metadata = infer(
                        request, context, engine
                    )
                    result.update(
                        audio_duration_s=duration,
                        prepare_s=prepare_s,
                        asr_s=asr_s,
                        source_words=asdict(transcript)["words"],
                        word_metadata=metadata,
                        source_text=transcript.text,
                    )
                    result["variants"]["plain"] = {
                        "status": "ok",
                        "text": transcript.text,
                        "postprocess_s": 0.0,
                    }
                    alias_start = time.perf_counter()
                    try:
                        aliased = fuse_no_phones(
                            copy.deepcopy(transcript),
                            copy.deepcopy(context),
                            config=FusionConfig(mode="conservative"),
                        )
                        result["variants"]["aliases"] = {
                            "status": "ok",
                            "text": aliased.plain(),
                            "postprocess_s": time.perf_counter() - alias_start,
                            "rich": asdict(aliased),
                        }
                    except Exception as exc:  # noqa: BLE001 - preserve every variant failure
                        result["variants"]["aliases"] = {
                            "status": "failed",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                except Exception as exc:  # noqa: BLE001 - preserve every source failure
                    result["variants"] = {
                        variant: {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                        for variant in ("plain", "aliases")
                    }
                result["record_wall_s"] = time.perf_counter() - started
                result["load"] = load_snapshot()
                append_json(run / "outputs.jsonl", result)
                if (index + 1) % 20 == 0:
                    print(
                        f"{index + 1}/400 flushed; {time.perf_counter() - episode_start:.1f}s",
                        flush=True,
                    )
    finally:
        engine.close()
        write_json(
            run / "episode.json",
            {
                "elapsed_s": time.perf_counter() - episode_start,
                "stopped": STOP,
                "finished_at": utc_now(),
                "concurrent_load_end": load_snapshot(),
            },
        )


def summarize(rows, dataset, variant):
    cohort = [r for r in rows if r["dataset"] == dataset]
    successful = [r for r in cohort if r["variants"][variant]["status"] == "ok"]
    target_total = sum(len(r["target_terms"]) for r in cohort)
    summary = {
        "cohort_records": len(cohort),
        "successful": len(successful),
        "failed": len(cohort) - len(successful),
        "target_denominator": target_total,
    }
    for label in ("strict", "lexical_casefold"):
        metrics = [r["variants"][variant]["metrics"][label] for r in successful]
        hits = sum(m["target_hits"] for m in metrics)
        errors = sum(m["word_errors"] for m in metrics)
        words = sum(m["reference_words"] for m in metrics)
        summary[label] = {
            "target_hits": hits,
            "term_acc_full_cohort": hits / target_total if target_total else None,
            "term_acc_successful": hits / sum(m["target_count"] for m in metrics)
            if sum(m["target_count"] for m in metrics)
            else None,
            "word_errors": errors,
            "reference_words_successful": words,
            "wer_successful": errors / words if words else None,
            "false_terms": sum(m["term_fa"] for m in metrics),
            "fa_per_successful_record": sum(m["term_fa"] for m in metrics) / len(successful)
            if successful
            else None,
        }
    duration = sum(r["audio_duration_s"] for r in successful)
    asr_s = sum(r["asr_s"] for r in successful)
    post_s = sum(r["variants"][variant]["postprocess_s"] for r in successful)
    summary["timing"] = {
        "audio_s": duration,
        "asr_s": asr_s,
        "postprocess_s": post_s,
        "asr_rtf": asr_s / duration if duration else None,
        "stage_rtf": (asr_s + post_s) / duration if duration else None,
        "record_wall_rtf": sum(r["record_wall_s"] for r in successful) / duration
        if duration
        else None,
        "note": "Paired variants share one ASR call; record wall includes both.",
    }
    return summary


def paired(rows, dataset):
    cohort = [r for r in rows if r["dataset"] == dataset]
    pairs = [r for r in cohort if all(v["status"] == "ok" for v in r["variants"].values())]
    result = {
        "cohort_records": len(cohort),
        "paired_records": len(pairs),
        "text_changed": 0,
        "casefold_text_changed": 0,
        "case_only_changed": 0,
        "strict_target_hits_delta": 0,
        "lexical_target_hits_delta": 0,
        "word_errors_delta": 0,
        "strict_new_false_insertions": 0,
        "lexical_new_false_insertions": 0,
        "changes": [],
    }
    for row in pairs:
        plain, aliases = (row["variants"][v] for v in ("plain", "aliases"))
        changed = plain["text"] != aliases["text"]
        lexical_change = plain["text"].casefold() != aliases["text"].casefold()
        result["text_changed"] += changed
        result["casefold_text_changed"] += lexical_change
        result["case_only_changed"] += changed and not lexical_change
        for label, delta_key, false_key in (
            ("strict", "strict_target_hits_delta", "strict_new_false_insertions"),
            ("lexical_casefold", "lexical_target_hits_delta", "lexical_new_false_insertions"),
        ):
            before, after = plain["metrics"][label], aliases["metrics"][label]
            result[delta_key] += after["target_hits"] - before["target_hits"]
            result[false_key] += len(set(after["false_terms"]) - set(before["false_terms"]))
        result["word_errors_delta"] += (
            aliases["metrics"]["strict"]["word_errors"] - plain["metrics"]["strict"]["word_errors"]
        )
        if changed:
            result["changes"].append(
                {
                    "id": row["id"],
                    "reference": row["reference"],
                    "plain": plain["text"],
                    "aliases": aliases["text"],
                    "casefold_changed": lexical_change,
                    "false_insertions": aliases["metrics"],
                }
            )
    return result


def finalize(run, supervisor):
    plan = json.loads((run / "plan.json").read_text())
    outputs = {}
    truncated_tail = None
    if (run / "outputs.jsonl").exists():
        lines = (run / "outputs.jsonl").read_text().splitlines()
        for index, line in enumerate(lines):
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                if index != len(lines) - 1:
                    raise
                truncated_tail = line
                continue
            if value["id"] in outputs:
                raise ValueError("Duplicate output record")
            outputs[value["id"]] = value
    rows = []
    for record in plan["rows"]:
        result = outputs.get(
            record["id"],
            {
                "id": record["id"],
                "dataset": record["dataset"],
                "audio_sha256": record["audio_sha256"],
                "context_sha256": record["context_sha256"],
                "variants": {
                    v: {"status": "failed", "error": "not completed within CPU episode"}
                    for v in ("plain", "aliases")
                },
            },
        )
        result.update(reference=record["reference"], target_terms=record["target_terms"])
        context_terms = [term["text"] for term in record["context"]["terms"]]
        for value in result["variants"].values():
            if value["status"] == "ok":
                value["metrics"] = scoring(
                    record["reference"], value["text"], record["target_terms"], context_terms
                )
        rows.append(result)
    # Fresh final file: always exactly 400 records / 800 variant outcomes.
    with (run / "scored.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    report = {
        "schema_version": 1,
        "finished_at": utc_now(),
        "supervisor": supervisor,
        "cohort_records": len(rows),
        "source_outputs": len(outputs),
        "truncated_tail": truncated_tail,
        "fresh_cpu_inference": True,
        "datasets": {
            name: {v: summarize(rows, name, v) for v in ("plain", "aliases")} for name in COHORTS
        },
        "paired": {name: paired(rows, name) for name in COHORTS},
        "plan_sha256": file_hash(run / "plan.json"),
        "scored_sha256": file_hash(run / "scored.jsonl"),
        "model_revision": plan["model_revision"],
        "packages": plan["packages"],
        "source_hashes": plan["source_hashes"],
        "settings": plan["settings"],
        "notes": [
            "LibriSpeech has no targets: TermAcc is null, never zero.",
            "AMI 201 overlapping uppercase targets are not independent mentions.",
            "WER and FA use successful rows; failures are visible. TermAcc includes cohort.",
            "No ASR hints, phoneme recognition, LLM, microphone, paste or GPU.",
            "Shared host with other GPU jobs consuming CPU; not an isolated latency test.",
        ],
    }
    for filename in ("startup.json", "episode.json"):
        if (run / filename).exists():
            report[filename[:-5]] = json.loads((run / filename).read_text())
    duration = sum(r.get("audio_duration_s", 0) for r in rows)
    report["supervisor_wall_rtf"] = supervisor["wall_s"] / duration if duration else None
    write_json(run / "report.json", report)
    write_json(
        run / "READY.json",
        {
            "ready": True,
            "records": len(rows),
            "successful_source_outputs": sum(
                r["variants"]["plain"]["status"] == "ok" for r in rows
            ),
            "report_sha256": file_hash(run / "report.json"),
            "finished_at": utc_now(),
        },
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--data-root", type=Path, default=Path("D:/contextvoice-data/datasets"))
    parser.add_argument(
        "--model-dir", type=Path, default=Path("D:/contextvoice-data/models/parakeet")
    )
    parser.add_argument("--episode-seconds", type=float, default=1440)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if not 0 < args.episode_seconds <= 1440:
        parser.error("CPU episode must be in (0, 1440] seconds")
    expected_src = str(ROOT / "src")
    import contextvoice

    if Path(contextvoice.__file__).resolve().parent != ROOT / "src/contextvoice":
        parser.error(f"PYTHONPATH must be {expected_src}")
    if args.worker:
        worker(args.run_dir)
        return
    plan = prepare(args.run_dir, args.data_root, args.model_dir, args.episode_seconds)
    env = dict(os.environ)
    env.update(
        {
            "PYTHONPATH": expected_src,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "NUMEXPR_NUM_THREADS": "2",
            "TEMP": str(args.run_dir),
            "TMP": str(args.run_dir),
            "CUDA_VISIBLE_DEVICES": "-1",
        }
    )
    started = time.perf_counter()
    supervisor = {"timeout": False}
    with (args.run_dir / "worker.log").open("w", encoding="utf-8") as log:
        try:
            response = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    "--run-dir",
                    str(args.run_dir),
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=plan["episode_seconds"] + 30,
                check=False,
            )
            supervisor["returncode"] = response.returncode
        except subprocess.TimeoutExpired:
            supervisor["timeout"] = True
            supervisor["returncode"] = None
    supervisor["wall_s"] = time.perf_counter() - started
    report = finalize(args.run_dir, supervisor)
    print(
        json.dumps(
            {
                "cohort_records": report["cohort_records"],
                "source_outputs": report["source_outputs"],
                "report": str(args.run_dir / "report.json"),
            }
        )
    )


if __name__ == "__main__":
    main()
