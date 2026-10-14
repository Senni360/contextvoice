"""Local raw Whisper validation. Private inputs/results stay outside git.

Run with PYTHONPATH=<this worktree>/src. ``run`` processes one bounded GPU
chunk; repeat after yielding to other workers. ``aggregate`` never needs GPU.
Real app output is an unchecked comparison baseline, NOT gold or consensus.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from contextvoice.eval.metrics import contains_term, normalize_words

ROOT = Path(r"D:\contextvoice-data\sprint3-groups\B")
PRIORITY = Path(r"D:\contextvoice-data\sprint3-coordination\gpu-priority.md")
CEST = timezone(timedelta(hours=2))
DEFAULT_STOP = "2026-10-14T22:45:00+02:00"
PARAMS = dict(beam_size=5, temperature=0.0, word_timestamps=True,
              vad_filter=True, condition_on_previous_text=False,
              initial_prompt=None, hotwords=None)


def read_jsonl(path):
    if not Path(path).exists():
        return []
    with Path(path).open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def append_jsonl(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def first(row, *keys, default=None):
    return next((row[k] for k in keys if row.get(k) is not None), default)


def strings(values):
    if isinstance(values, str):
        return [values] if values.strip() else []
    return list(dict.fromkeys(str(v) for v in (values or []) if str(v).strip()))


def compact_contains(text, term):
    """Recognize identifier spacing/punctuation across a bounded word span."""
    words = normalize_words(text)
    needle = "".join(normalize_words(term))
    return bool(needle) and any("".join(words[i:j]) == needle
                                for i in range(len(words))
                                for j in range(i+1, min(len(words), i+12)+1))


def load_items(real_manifest, clone_manifest=None, texts_manifest=None):
    """Tolerant standalone loader; joins source text metadata without mutations."""
    pool = {str(r["id"]): r for r in read_jsonl(texts_manifest)} if texts_manifest else {}
    items = []
    for kind, manifest in (("real", real_manifest), ("cloned", clone_manifest)):
        if not manifest:
            continue
        for raw in read_jsonl(manifest):
            source_id = str(first(raw, "text_id", "source_text_id", default=""))
            row = {**pool.get(source_id, {}), **raw}
            item_id = str(first(raw, "id", "clip_id", default=""))
            if not item_id:
                raise ValueError("manifest row has no id")
            audio = first(row, "audio", "audio_path", "path", "wav_path")
            if not audio:
                raise ValueError(f"manifest row {item_id} has no audio path")
            audio = Path(audio)
            if not audio.is_absolute():
                audio = Path(manifest).parent / audio
            labels = {}
            if kind == "real":
                app_raw = first(row, "app_raw", "transcription_text", "raw_text", "text")
                app_post = first(row, "app_post", "post_processed_text", "post_text")
                if isinstance(app_raw, str):
                    labels["app_raw_unchecked"] = app_raw
                if isinstance(app_post, str) and app_post.strip():
                    labels["app_post_unchecked"] = app_post
            else:
                written = first(row, "text", "intended_text", "reference_text", "app_raw")
                spoken = first(row, "spoken", "spoken_text", "tts_text", default=written)
                if isinstance(written, str):
                    labels["synthetic_intended_written"] = written
                if isinstance(spoken, str):
                    labels["synthetic_intended_spoken"] = spoken
            items.append(dict(
                id=f"{kind}:{item_id}", source_id=item_id, kind=kind,
                audio=str(audio.resolve()), labels=labels,
                paired_real_id=first(row, "paired_real_id", "reference_id", "real_id"),
                condition=str(first(row, "condition", "variant", "voice_condition", default=kind)),
                language=str(first(row, "language", "language_group", "language_hint", default="unknown")),
                split=str(row.get("split", "unknown")),
                family_id=first(row, "family_id", "text_family_id", default=source_id or item_id),
                targets=strings(first(row, "target_terms", "terms", default=[])),
                traps=strings(first(row, "false_insertion_traps", "trap_terms", default=[])),
                spoken_forms=row.get("spoken_forms", {}),
                label_provenance="unchecked_app_output" if kind == "real" else "intended_text_not_audio_verified",
            ))
    ids = [r["id"] for r in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate kind/id in manifests")
    return items


def align(reference, hypothesis):
    """Deterministic word alignment, preferring substitution in ties."""
    ref, hyp = normalize_words(reference), normalize_words(hypothesis)
    costs = [list(range(len(hyp) + 1))]
    for i, word in enumerate(ref, 1):
        cur = [i]
        for j, other in enumerate(hyp, 1):
            cur.append(min(costs[i-1][j-1] + (word != other), costs[i-1][j] + 1, cur[-1] + 1))
        costs.append(cur)
    i, j, edits = len(ref), len(hyp), []
    while i or j:
        if i and j and costs[i][j] == costs[i-1][j-1] + (ref[i-1] != hyp[j-1]):
            edits.append(("equal" if ref[i-1] == hyp[j-1] else "substitution", ref[i-1], hyp[j-1]))
            i, j = i-1, j-1
        elif i and costs[i][j] == costs[i-1][j] + 1:
            edits.append(("deletion", ref[i-1], "")); i -= 1
        else:
            edits.append(("insertion", "", hyp[j-1])); j -= 1
    return list(reversed(edits))


def score(reference, hypothesis, targets=(), traps=(), spoken_forms=None):
    edits = align(reference, hypothesis)
    counts = Counter(op for op, _, _ in edits if op != "equal")
    eligible = [t for t in targets if contains_term(reference, t)]
    excluded = [t for t in targets if t not in eligible]
    categories = Counter()
    for term in eligible:
        if contains_term(hypothesis, term):
            category = "exact_written_hit"
        elif contains_term(hypothesis.lower(), term.lower()):
            category = "case_only"
        elif compact_contains(hypothesis, term):
            category = "format_only"
        else:
            forms = strings((spoken_forms or {}).get(term, [])) if isinstance(spoken_forms, dict) else []
            category = "spoken_form" if any(contains_term(hypothesis.lower(), f.lower()) for f in forms) else "unresolved_miss"
        categories[category] += 1
    insertion_traps = [t for t in traps if not contains_term(reference, t)]
    false = [t for t in insertion_traps if contains_term(hypothesis.lower(), t.lower())]
    words = len(normalize_words(reference))
    errors = sum(counts.values())
    return dict(reference_words=words, word_errors=errors, wer=errors/max(1, words),
                substitutions=counts["substitution"], deletions=counts["deletion"], insertions=counts["insertion"],
                target_count=len(eligible), target_hits=categories["exact_written_hit"],
                excluded_target_count=len(excluded), term_categories=dict(categories),
                trap_count=len(insertion_traps), false_trap_count=len(false), false_traps=false,
                # These private confusion pairs belong only in D: output.
                confusion_pairs=[dict(kind=op, reference=a, hypothesis=b) for op,a,b in edits if op != "equal"])


def fingerprint(item, engine):
    path = Path(item["audio"])
    stat = path.stat() if path.exists() else None
    value = {"item": item, "engine": engine,
             "audio_size": stat.st_size if stat else None,
             "audio_mtime_ns": stat.st_mtime_ns if stat else None}
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def priority_allows(path, now=None, horizon_seconds=0):
    """Fail closed on unknown reservations; allow explicit no-reservation notice.

    Structured optional blocks: {"windows":[{"start":"...+02:00","end":"...+02:00"}]}.
    Markdown clock intervals are conservative daily CEST windows. A reservation
    with no parseable interval blocks work until the lead clarifies the file.
    """
    now = now or datetime.now(CEST)
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        return False
    windows = []
    for block in re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S):
        try:
            data = json.loads(block)
            windows.extend((datetime.fromisoformat(w["start"]), datetime.fromisoformat(w["end"])) for w in data.get("windows", []))
        except (ValueError, KeyError, TypeError):
            return False
    for a, b in re.findall(r"\b([0-2]?\d:[0-5]\d)\s*(?:[-–—]|to)\s*([0-2]?\d:[0-5]\d)\b", text):
        try:
            start = datetime.combine(now.astimezone(CEST).date(), datetime.strptime(a, "%H:%M").time(), CEST)
            end = datetime.combine(start.date(), datetime.strptime(b, "%H:%M").time(), CEST)
        except ValueError:
            return False
        if end <= start:
            end += timedelta(days=1)
        windows.append((start, end))
    finish = now + timedelta(seconds=horizon_seconds)
    if windows:
        try:
            return not any(now < end and finish >= start for start,end in windows)
        except TypeError:
            return False
    return bool(re.search(r"no (?:lead )?priority window.*(?:reserved|scheduled)|no.*priority.*reservation", text, re.I))


def model_identity(model_path, model_name, language, compute_type):
    path = Path(model_path)
    pin = model_metadata(path)
    sha = hashlib.sha256()
    with (path / "model.bin").open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b""):
            sha.update(block)
    return dict(backend="faster-whisper", model_name=model_name,
                model_path=str(path.resolve()), model_pin=pin, model_sha256=sha.hexdigest(),
                faster_whisper_version=importlib.metadata.version("faster-whisper"),
                ctranslate2_version=importlib.metadata.version("ctranslate2"),
                device="cuda", compute_type=compute_type,
                params={**PARAMS, "language": None if language == "auto" else language})


def model_metadata(path):
    for name in ("baseline-model.json", "contextvoice-download.json"):
        candidate = Path(path)/name
        if candidate.exists():
            return json.loads(candidate.read_text(encoding="utf-8"))
    return {}


def validate_model(model_path, name):
    # CTranslate2 config does not expose decoder layer counts; pinned repository
    # metadata plus a recorded binary SHA identifies the actual engine instead.
    metadata = model_metadata(model_path)
    repo = first(metadata, "repo_id", "repo")
    expected = {"large-v3": "Systran/faster-whisper-large-v3",
                "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo"}[name]
    if repo != expected or not metadata.get("revision"):
        raise ValueError(f"{name} cache requires pinned metadata for {expected}")
    if not (Path(model_path) / "model.bin").is_file():
        raise ValueError("model.bin missing: download before acquiring GPU")


def run_chunk(job):
    """Child owns GPU lock; no downloads or waiting for new input in lock."""
    from contextvoice.util import gpu_lock
    stop = datetime.fromisoformat(job["stop_at"])
    seconds = job["chunk_seconds"]
    priority = job["priority"]
    if datetime.now(CEST) + timedelta(seconds=seconds) >= stop or not priority_allows(priority, horizon_seconds=seconds):
        return {"state": "priority_or_deadline_yield", "completed": 0}
    engine = job["engine"]
    validate_model(engine["model_path"], engine["model_name"])
    completed = 0
    with gpu_lock(timeout=job.get("lock_timeout", 1)):
        started = time.monotonic()
        if not priority_allows(priority, horizon_seconds=seconds) or datetime.now(CEST) + timedelta(seconds=seconds) >= stop:
            return {"state": "priority_or_deadline_yield", "completed": 0}
        import torch  # Loads Windows CUDA DLLs only after acquiring lock.
        from faster_whisper import WhisperModel
        from faster_whisper.audio import decode_audio
        backend = segments = info = segment = None
        try:
            backend = WhisperModel(engine["model_path"], device="cuda",
                                   compute_type=engine["compute_type"], local_files_only=True,
                                   cpu_threads=2)
            for item in job["items"]:
                elapsed = time.monotonic() - started
                if elapsed >= seconds - 90 or not priority_allows(priority, horizon_seconds=90):
                    break
                t0 = time.perf_counter()
                record = {**item, "engine": engine, "fingerprint": fingerprint(item, engine)}
                try:
                    audio = decode_audio(item["audio"], sampling_rate=16000)
                    duration = len(audio)/16000
                    if duration > 120:
                        record.update(status="excluded_duration", duration_seconds=duration)
                    else:
                        segments, info = backend.transcribe(audio, **engine["params"])
                        parts = []
                        for segment in segments:
                            parts.append(segment.text.strip())
                        hypothesis = " ".join(parts)
                        record.update(status="ok", hypothesis=hypothesis, duration_seconds=duration,
                                      detected_language=info.language,
                                      language_probability=info.language_probability,
                                      latency_ms=(time.perf_counter()-t0)*1000,
                                      scores={label: score(ref, hypothesis, item["targets"], item["traps"], item["spoken_forms"])
                                              for label,ref in item["labels"].items()})
                except Exception as error:
                    # Exception strings may contain private paths/text; record type only.
                    record.update(status="error", error_type=type(error).__name__)
                finally:
                    if segments is not None:
                        segments.close()
                    segments = info = segment = None
                append_jsonl(job["results"], record)
                completed += 1
        finally:
            segments = info = segment = None
            if backend is not None:
                backend.model.unload_model()
            backend = None
            gc.collect()
            torch.cuda.empty_cache()
    return {"state": "chunk_complete", "completed": completed, "lock_seconds": time.monotonic()-started}


def aggregate(items, records):
    item_by_id = {i["id"]:i for i in items}
    latest = {r["id"]: r for r in records
              if r["id"] in item_by_id and r["fingerprint"] == fingerprint(item_by_id[r["id"]],r["engine"])}
    buckets = defaultdict(list)
    for item in items:
        record = latest.get(item["id"])
        for label in item["labels"]:
            dims = (item["kind"], item["condition"], item["language"], item["split"], label)
            buckets[dims].append((item, record))
    output = []
    for dims, rows in sorted(buckets.items()):
        counts = Counter()
        categories, confusions, detected, latencies = Counter(), Counter(), Counter(), []
        for item, record in rows:
            counts["eligible_clips"] += 1
            ref = item["labels"][dims[-1]]
            counts["eligible_reference_words"] += len(normalize_words(ref))
            counts["eligible_targets"] += sum(contains_term(ref,t) for t in item["targets"])
            if not record or record["status"] != "ok":
                counts["missing_or_failed_clips"] += 1
                continue
            metrics = record["scores"][dims[-1]]
            counts["scored_clips"] += 1
            for key in ("reference_words", "word_errors", "substitutions", "deletions", "insertions",
                        "target_count", "target_hits", "excluded_target_count", "trap_count", "false_trap_count"):
                counts[key] += metrics[key]
            categories.update(metrics["term_categories"])
            confusions.update((p["kind"],p["reference"],p["hypothesis"]) for p in metrics["confusion_pairs"])
            latencies.append(record["latency_ms"])
            detected[record.get("detected_language", "unknown")] += 1
        def quantile(p):
            values = sorted(latencies)
            return values[min(len(values)-1, int((len(values)-1)*p))] if values else None
        output.append(dict(zip(("kind", "condition", "language", "split", "label"), dims)) |
                      dict(counts) | dict(wer=counts["word_errors"]/counts["reference_words"] if counts["reference_words"] else None,
                                         term_accuracy=counts["target_hits"]/counts["target_count"] if counts["target_count"] else None,
                                         term_categories=dict(categories), detected_languages=dict(detected), latency_p50_ms=quantile(.5), latency_p95_ms=quantile(.95),
                                         confusion_pairs=[dict(kind=k[0], reference=k[1], hypothesis=k[2], count=n) for k,n in confusions.most_common(50)]))
    reals = {i["source_id"]: i for i in items if i["kind"] == "real"}
    paired = []
    for clone in (i for i in items if i["kind"] == "cloned" and i["paired_real_id"]):
        real = reals.get(str(clone["paired_real_id"]))
        a, b = latest.get(real["id"]) if real else None, latest.get(clone["id"])
        if not a or not b or a["status"] != "ok" or b["status"] != "ok":
            continue
        ref = real["labels"].get("app_raw_unchecked")
        intended = clone["labels"].get("synthetic_intended_written")
        if ref is None or intended is None:
            continue
        # Compare both outputs to the identical real unchecked app label.
        ar, br = score(ref,a["hypothesis"]), score(ref,b["hypothesis"])
        aset = {(p["kind"],p["reference"],p["hypothesis"]) for p in ar["confusion_pairs"]}
        bset = {(p["kind"],p["reference"],p["hypothesis"]) for p in br["confusion_pairs"]}
        paired.append(dict(real_id=real["source_id"], clone_id=clone["source_id"], condition=clone["condition"],
                           normalized_text_matches=normalize_words(ref)==normalize_words(intended),
                           reference_words=ar["reference_words"], real_errors=ar["word_errors"], clone_errors=br["word_errors"],
                           shared_confusion_types=len(aset & bset), real_confusion_types=len(aset), clone_confusion_types=len(bset)))
    engines = {json.dumps(r["engine"], sort_keys=True):r["engine"] for r in latest.values()}
    return dict(engines=list(engines.values()), groups=output, paired=paired,
                limitations=["Real WER is a proxy against unchecked app output; not user-gold or independent multi-engine silver.",
                             "Synthetic written/spoken text is intended, not audio-verified; tech-name renderings may be ambiguous.",
                             "WER and term accuracy use successful outputs only; eligible/failure denominators are reported separately.",
                             "Paired realism compares identical unchecked references and flags differing intended texts; exploratory, not accent validation.",
                             "Trap hits are label disagreements, not confirmed genuine errors. Only explicit trap lists are scored.",
                             "Per-clip latency excludes model loading, GPU lock wait and composer delivery; not end-to-end Stop latency."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "aggregate", "inspect", "_chunk"])
    parser.add_argument("--real-manifest", type=Path, default=ROOT/"references"/"heldout.jsonl")
    parser.add_argument("--clone-manifest", type=Path, default=ROOT/"uservoice_v1"/"manifest.jsonl")
    parser.add_argument("--texts-manifest", type=Path, default=ROOT/"texts"/"texts.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT/"validation"/"large-v3-auto")
    parser.add_argument("--model-name", choices=["large-v3", "large-v3-turbo"], default="large-v3")
    parser.add_argument("--model-path", type=Path, default=ROOT/"models"/"large-v3")
    parser.add_argument("--language", default="auto")
    parser.add_argument("--compute-type", default="float16")
    parser.add_argument("--max-clips", type=int, default=40)
    parser.add_argument("--chunk-seconds", type=int, default=450)
    parser.add_argument("--priority", type=Path, default=PRIORITY)
    parser.add_argument("--stop-at", default=DEFAULT_STOP)
    parser.add_argument("--job", type=Path)
    parser.add_argument("--retry-errors", action="store_true")
    args = parser.parse_args()
    if args.action == "_chunk":
        try:
            status = run_chunk(json.loads(args.job.read_text(encoding="utf-8")))
        except Exception as error:
            status = {"state": "chunk_error", "error_type": type(error).__name__}
        write_json(args.job.with_suffix(".status.json"), status)
        print(json.dumps(status))
        return
    if not 100 <= args.chunk_seconds <= 480 or not 1 <= args.max_clips <= 40:
        parser.error("chunk seconds must be 100..480; max clips 1..40")
    if not args.real_manifest.exists() and not args.clone_manifest.exists():
        parser.error("no input manifests available")
    args.output.mkdir(parents=True, exist_ok=True)
    items = load_items(args.real_manifest, args.clone_manifest, args.texts_manifest)
    if args.action == "inspect":
        print(json.dumps(dict(clips=len(items), kinds=dict(Counter(i["kind"] for i in items)),
                              languages=dict(Counter(i["language"] for i in items)),
                              paired_clones=sum(bool(i["paired_real_id"]) for i in items),
                              missing_audio=sum(not Path(i["audio"]).exists() for i in items))))
        return
    results = args.output/"asr.jsonl"
    if args.action == "run":
        validate_model(args.model_path, args.model_name)
        engine = model_identity(args.model_path, args.model_name, args.language, args.compute_type)
        existing = {r["id"]:r for r in read_jsonl(results)}
        for record in existing.values():
            if record["engine"] != engine:
                parser.error("output directory contains different engine parameters")
        pending = [i for i in items if i["id"] not in existing
                   or fingerprint(i,engine) != existing[i["id"]]["fingerprint"]
                   or (args.retry_errors and existing[i["id"]]["status"] == "error")]
        # Alternate real/cloned so partial runs are useful, paired clones first.
        pending.sort(key=lambda i:(i["kind"] == "cloned" and not i["paired_real_id"], i["source_id"]))
        real = [i for i in pending if i["kind"] == "real"]
        clones = [i for i in pending if i["kind"] == "cloned"]
        pending = [x for pair in __import__("itertools").zip_longest(real,clones) for x in pair if x is not None]
        if pending:
            job = dict(items=pending[:args.max_clips], engine=engine, results=str(results),
                       priority=str(args.priority), chunk_seconds=args.chunk_seconds, stop_at=args.stop_at)
            job_path = args.output/"chunk-job.json"
            write_json(job_path,job)
            # Own-child watchdog, including import/loading/unloading. Never touches other processes.
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_chunk", "--job", str(job_path)])
            try:
                child.wait(timeout=570)
            except subprocess.TimeoutExpired:
                child.terminate(); child.wait(timeout=20)
                write_json(job_path.with_suffix(".status.json"), dict(state="own_child_watchdog_stop"))
        print(json.dumps(dict(pending_before=len(pending))))
    report = aggregate(items,read_jsonl(results))
    write_json(args.output/"aggregate.json",report)
    print(json.dumps(dict(groups=len(report["groups"]), paired_comparisons=len(report["paired"]))))


if __name__ == "__main__":
    main()
