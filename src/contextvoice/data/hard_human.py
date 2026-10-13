"""Raw-ASR-conditioned real speech stress set; never a population benchmark."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
import uuid
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from contextvoice.data.public import atomic_build, file_hash, write_json, write_jsonl
from contextvoice.data.tech_human import SOURCES, TECH_TERMS, parse_vtt, sentence_clips
from contextvoice.eval.manifest import load_manifest
from contextvoice.eval.metrics import contains_term, score_text

SCHEMA = "contextvoice.sprint2.hypothesis.v1"
# Fixed before ASR; proper nouns supplement the existing computing vocabulary.
VOCAB = (*TECH_TERMS, "MIT", "OCW", "Ana Bell", "Srini Devadas", "Eric Grimson",
         "John Guttag", "psets", "Piazza", "EdX", "edX", "CPython", "Linux",
         "Windows", "Macintosh", "Unix", "Guido", "Van Rossum", "Turing",
         "Dijkstra", "AVL", "BST", "DFS", "BFS", "RAM", "CPU", "API",
         "Intel", "Microsoft", "Google", "Apple", "Anaconda", "GitHub",
         "Javascript", "JavaScript", "Scheme", "Lisp", "Fortran", "Pascal",
         "sqrt", "len", "print", "type", "None", "True", "False")
TERM_RE = re.compile(r"(?<!\w)(?:" + "|".join(
    re.escape(t) for t in sorted(set(VOCAB), key=len, reverse=True)) + r")(?!\w)", re.I)
NAMED_RE = re.compile(r"\b(?:[A-Z]{2,8}|[a-z]+[A-Z][A-Za-z0-9_]*|[A-Za-z]+_[A-Za-z0-9_]+)\b")
NON_TERMS = {"OK", "OKAY", "SPEAKER", "STUDENT", "PROFESSOR", "THE", "AND"}
NAME_STOP = {"mr", "mrs", "madam", "president", "his", "her", "both", "how", "we", "the",
             "this", "it", "first", "thank", "i", "they", "my", "our", "you", "as", "in",
             "on", "of", "a", "to", "so", "but", "and", "therefore", "yes", "no", "let",
             "with", "these", "that", "there", "all", "also", "finally", "what", "when"}


def terms(text: str) -> list[str]:
    return [t for t in dict.fromkeys([m.group() for m in TERM_RE.finditer(text)] +
                                    [m.group() for m in NAMED_RE.finditer(text)])
            if t.upper() not in NON_TERMS]


def frozen_context(abstract: str, cues: list, start: float, source: str) -> dict:
    previous = [c for c in cues if c.end <= start]
    history = " ".join(c.text for c in previous)
    # All preceding history supplies terms; recent text is merely bounded display context.
    return {"summary": abstract, "snippets": [history[-12000:]] if history else [],
            "terms": [{"text": t, "spoken_forms": [], "weight": 1,
                       "kind": "jargon", "source": source + "#abstract-or-all-prior"}
                      for t in terms(abstract + " " + history)]}


def digest(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_jsonl(path: Path, *, live: bool = False) -> list[dict]:
    raw = path.read_bytes()
    # A concurrently appended checkpoint can end midway through one UTF-8 row.
    # Only newline-terminated rows have been flushed by the miner.
    if live and raw and not raw.endswith(b"\n"):
        raw = raw[:raw.rfind(b"\n") + 1]
    return [json.loads(s) for s in raw.decode("utf-8-sig").split("\n") if s.strip()]


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    write_json(part, value)
    part.replace(path)


@atomic_build
def build_mit_pool(root: Path, sources_dir: Path) -> dict:
    """All usable sentence groups, fixed source split, no ASR-dependent context."""
    import soundfile as sf
    import av
    import numpy as np
    root.mkdir(parents=True)
    rows, records = [], []
    for lecture in SOURCES:
        cues = parse_vtt((sources_dir / (lecture.id + ".vtt")).read_text(encoding="utf-8-sig"))
        chunks = []
        with av.open(str(sources_dir / (lecture.id + ".mp4"))) as container:
            resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
            for frame in container.decode(audio=0):
                chunks.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(frame))
            chunks.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(None))
        audio = np.concatenate(chunks)
        del chunks
        for clip in sentence_clips(cues):
            uid = f"{lecture.id}-{round(clip.start * 1000):07d}"
            ctx = frozen_context(lecture.abstract, cues, clip.start, lecture.page)
            known = {t["text"].casefold() for t in ctx["terms"]}
            targets = [t for t in terms(clip.text) if t.casefold() in known]
            rel = f"audio/{uid}.wav"
            (root / "audio").mkdir(exist_ok=True)
            samples = audio[round(clip.start * 16000):round(clip.end * 16000)]
            sf.write(root / rel, samples, 16000, subtype="PCM_16")
            write_json(root / "contexts" / (uid + ".json"), ctx)
            rows.append({"id": uid, "audio": rel, "text": clip.text, "spoken": "",
                         "context_id": uid, "target_terms": targets, "source": lecture.id,
                         "speaker": lecture.speaker, "split": lecture.split})
            records.append({"id": uid, "start_s": clip.start, "end_s": clip.end,
                            "context_prior_end_s": max((c.end for c in cues if c.end <= clip.start), default=None),
                            "context_sha256": digest(ctx), "page": lecture.page,
                            "license": "CC-BY-NC-SA-4.0", "reference_status": "publisher-caption"})
        del audio
    write_jsonl(root / "manifest.jsonl", rows)
    write_jsonl(root / "records.jsonl", records)
    info = {"clips": len(rows), "splits": dict(Counter(r["split"] for r in rows)),
            "license": "CC-BY-NC-SA-4.0", "real_human_audio": True,
            "selection": "all 4-20s unlabelled sentence groups after 120s, before ASR",
            "context_policy": "abstract plus ALL complete prior captions; frozen before ASR",
            "split_policy": "Python/Ana Bell DEV; algorithms/Srini Devadas TEST, predefined",
            "sources": [asdict(s) for s in SOURCES]}
    write_json(root / "provenance.json", info)
    return info


def compact(text: str) -> str:
    return "".join(c for c in text.casefold() if c.isalnum())


def selected_targets(targets: list[str], ctx: dict, dataset: str) -> list[str]:
    selected = [t for t in targets if t.upper() not in NON_TERMS]
    if "talk-pool" in dataset:
        named = {t["text"] for t in ctx["terms"] if t.get("kind") == "proper_noun"
                 and t["text"].casefold().strip(".,:;!?") not in NAME_STOP}
        selected = [t for t in selected if t in named]
    # Do not count Camp, Ashraf and Camp Ashraf as three independent targets.
    return [t for t in selected if not any(len(other) > len(t) and contains_term(other, t)
                                          for other in selected)]


def seed_cache(run: Path, caches: list[Path]) -> int:
    """Carry identical audio hypotheses into an expanded frozen pool, no re-ASR.

    Context/targets always come from the new pre-ASR freeze. Raw predictions
    may be reused across reference annotation variants, never corrected text.
    """
    pool = read_jsonl(run / "pool.jsonl")
    path = run / "pool-heard.jsonl"
    done_rows = read_jsonl(path) if path.exists() else []
    done = {(r["dataset"], r["id"]) for r in done_rows}
    saved = {}
    for cache in caches:
        for row in read_jsonl(cache, live=True):
            if row.get("status") == "ok" and row.get("backend") == "whisper" and row.get("audio_sha256"):
                saved.setdefault(row["audio_sha256"], row)
    additions = []
    for base in pool:
        if (base["dataset"], base["id"]) in done or base["audio_sha256"] not in saved:
            continue
        raw = saved[base["audio_sha256"]]
        row = {**base, "schema": SCHEMA, "backend": "whisper", "status": "ok",
               "heard_text": raw["heard_text"], "transcript": raw.get("transcript"),
               "error": None, "timings_ms": raw.get("timings_ms", {}),
               "session": raw.get("session"), "reused_raw_audio_sha256": base["audio_sha256"]}
        row.update(difficulty(base["reference"], row["heard_text"], base["target_terms"]))
        if score_text(base["reference"], row["heard_text"], base["target_terms"]).wer > .55:
            row["reference_flag"] = row["reference_flag"] or "high-wer-needs-caption-timing-review"
        additions.append(row)
    with path.open("a", encoding="utf-8") as out:
        for row in additions:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(additions)


def brief_record(record: dict) -> dict:
    """Keep publication and timing evidence, not every preceding turn object."""
    keys = ("id", "family", "source_id", "start_s", "end_s", "context_prior_end_s",
            "license", "license_url", "page", "reference_status", "rare_target_terms",
            "prior_name_evidence", "source_split", "xml_member", "upstream", "annotation",
            "components", "anchor_audio_id", "group_kind", "caption_reference")
    return {k: record[k] for k in keys if k in record}


def difficulty(reference: str, heard: str, targets: list[str]) -> dict:
    """Ignore case/spacing/punctuation-only matches for lexical headline."""
    lexical, formatting, inflection, correct = [], [], [], []
    words = re.findall(r"[\w+#]+", heard)
    written_aliases = {"C++": ("c plus plus",), "C#": ("c sharp",),
                       "F#": ("f sharp",), ".NET": ("dot net",)}
    for target in targets:
        # A target that is a punctuation-delimited part of a compound (chip in
        # chip-set) must not become a lexical win when ASR joins the compound.
        ref_words = reference.split()
        ref_tokens = [" ".join(ref_words[i:j]) for i in range(len(ref_words))
                      for j in range(i+1, min(len(ref_words), i+3)+1)
                      if contains_term(" ".join(ref_words[i:j]), target)]
        compound_format = any(compact(t) != compact(target) and compact(t) == compact(w)
                              for t in ref_tokens for w in words)
        if contains_term(heard, target):
            correct.append(target)
        elif any(compact(" ".join(words[i:j])) in {compact(target) + "s", compact(target)[:-1]}
                 and (compact(target).endswith("s") or compact(" ".join(words[i:j])).endswith("s"))
                 for i in range(len(words)) for j in range(i + 1, min(len(words), i + 8) + 1)):
            inflection.append(target)
        elif compound_format or any(contains_term(heard.casefold(), alias)
                                   for alias in written_aliases.get(target, ())) or any(compact(" ".join(words[i:j])) == compact(target)
                 for i in range(len(words)) for j in range(i + 1, min(len(words), i + 8) + 1)):
            formatting.append(target)
        else:
            lexical.append(target)
    return {"lexical_misses": lexical, "formatting_misses": formatting,
            "minor_inflection_misses": inflection, "raw_correct": correct,
            "cohort": "lexical" if lexical else "formatting" if formatting else
                      "minor_inflection" if inflection else "negative_control"}


def reclassify(run: Path) -> dict:
    """Annotation fix only: preserve every immutable raw hypothesis and context."""
    rows = read_jsonl(run / "pool-heard.jsonl", live=True)
    for row in rows:
        row["target_terms"] = selected_targets(row["target_terms"], row["context"], row["dataset"])
        if row["status"] == "ok":
            row.update(difficulty(row["reference"], row["heard_text"], row["target_terms"]))
    write_jsonl(run / "classified-heard.jsonl", rows)
    summary = summarize(rows, len(read_jsonl(run / "pool.jsonl")))
    atomic_json(run / "CLASSIFIED_PROGRESS.json", summary)
    return summary


def freeze_pool(manifests: list[Path], run: Path) -> list[dict]:
    """Snapshot all context/reference metadata before the first ASR selection."""
    run.mkdir(parents=True, exist_ok=True)
    frozen = run / "pool.jsonl"
    if frozen.exists():
        return read_jsonl(frozen)
    rows, seen, split_groups, seen_audio = [], set(), {}, set()
    for manifest in manifests:
        dataset = load_manifest(manifest)
        label = manifest.parent.name
        records = {r["id"]: r for r in read_jsonl(manifest.parent / "records.jsonl")} if (manifest.parent / "records.jsonl").exists() else {}
        provenance = json.loads((manifest.parent / "provenance.json").read_text(encoding="utf-8")) if (manifest.parent / "provenance.json").exists() else {}
        for row in dataset:
            record = records.get(row.id, {})
            key = (row.source, row.id)
            if record.get("annotation", {}).get("id_"):
                key = (row.speaker, record["annotation"]["id_"])
            if key in seen:
                continue
            seen.add(key)
            # AMI's manifest source is a corpus label; meeting family is the
            # predefined independent source (from the data worker's records).
            source = row.source + ":" + record["family"] if record.get("family") else row.source
            if row.split not in {"dev", "test"} or not row.source or not row.speaker:
                raise ValueError("Pool requires predefined dev/test/source/speaker")
            for kind, group in (("source", source), ("speaker", row.speaker)):
                k = (kind, group)
                if k in split_groups and split_groups[k] != row.split:
                    raise ValueError("Source/speaker overlaps DEV and TEST")
                split_groups[k] = row.split
            ctx = json.loads(row.context_path.read_text(encoding="utf-8"))
            targets = selected_targets(list(row.target_terms), ctx, label)
            # Labelled captions and stage/slide directives are never admitted as hard wins.
            bad_ref = bool(re.search(r"\[[^]]*\]|\b[A-Z][A-Z .-]{2,}:|<[^>]+>", row.text))
            audio_hash = file_hash(row.audio_path)
            if audio_hash in seen_audio:
                continue
            seen_audio.add(audio_hash)
            rows.append({"dataset": label, "id": row.id, "audio": str(row.audio_path),
                         "audio_sha256": audio_hash, "reference": row.text,
                         "context_id": row.context_id, "target_terms": targets, "context": ctx,
                         "context_sha256": digest(ctx), "source": source, "speaker": row.speaker,
                         "split": row.split, "record": brief_record(record),
                         "pool_records_path": str(manifest.parent / "records.jsonl"), "provenance": provenance,
                         "reference_flag": "speaker-label-or-stage-direction" if bad_ref else None})
    write_jsonl(frozen, rows)
    atomic_json(run / "POOL_FROZEN.json", {"pool_sha256": file_hash(frozen), "clips": len(rows),
                "manifests": [str(p) for p in manifests], "frozen_before_asr": True})
    return rows


def summarize(rows: list[dict], pool_n: int) -> dict:
    ok = [r for r in rows if r["status"] == "ok"]
    scores = [score_text(r["reference"], r["heard_text"], r["target_terms"],
                         [t["text"] for t in r["context"]["terms"]]).to_dict() for r in ok]
    return {"pool_denominator": pool_n, "attempted": len(rows), "successful": len(ok),
            "failures": len(rows)-len(ok), "cohorts": dict(Counter(r.get("cohort", "error") for r in rows)),
            "eligible_lexical": sum(r.get("cohort") == "lexical" and not r.get("reference_flag") for r in rows),
            "flagged_reference": sum(bool(r.get("reference_flag")) for r in rows),
            "raw_target_hits": sum(s["target_hits"] for s in scores),
            "raw_target_count_successful": sum(s["target_count"] for s in scores),
            "raw_fa_successful": sum(s["term_fa"] for s in scores),
            "raw_word_errors": sum(s["word_errors"] for s in scores),
            "raw_reference_words_successful": sum(s["reference_words"] for s in scores),
            "scope": "ASR-error-conditioned stress set; not population-representative accuracy"}


def mine(run: Path, *, session_seconds: float = 100, batch_size: int = 128,
         max_batches: int = 0, device: str = "cuda", engine=None,
         all_clips: bool = False) -> dict:
    """Resume only the frozen pool; flush each row and release GPU every batch."""
    import soundfile as sf
    from contextvoice.asr.whisper import WhisperEngine
    if not 1 <= session_seconds <= 120 or batch_size < 1 or max_batches < 0:
        raise ValueError("Sessions must be 1-120s with positive batch size")
    pool = read_jsonl(run / "pool.jsonl")
    cache = run / "pool-heard.jsonl"
    completed = read_jsonl(cache) if cache.exists() else []
    done = {(r["dataset"], r["id"]) for r in completed}
    pending = [r for r in pool if (r["dataset"], r["id"]) not in done
               and (all_clips or r["target_terms"])]
    # Pre-ASR target-bearing rows first; round-robin splits feeds DEV immediately.
    pending.sort(key=lambda r: (not bool(r["target_terms"]),
                               0 if "lecture-pool" in r["dataset"] else 1,
                               not bool(r["record"].get("rare_target_terms")), r["id"]))
    groups = {s: [r for r in pending if r["split"] == s] for s in ("dev", "test")}
    pending = [groups[s][i] for i in range(max(map(len, groups.values()), default=0))
               for s in ("dev", "test") if i < len(groups[s])]
    engine = engine or WhisperEngine(device=device, local_files_only=True, lock_timeout=30)
    batches = 0
    while pending and (not max_batches or batches < max_batches):
        session = {"id": uuid.uuid4().hex, "scope": "retained raw-ASR mining batch"}
        start = time.perf_counter()
        count = 0
        try:
            with engine.session():
                session["admission_and_model_load_ms"] = (time.perf_counter()-start)*1000
                inference_start = time.perf_counter()
                with cache.open("a", encoding="utf-8") as out:
                    while pending and count < batch_size and (count == 0 or time.perf_counter()-inference_start < session_seconds):
                        row = dict(pending.pop(0))
                        row.update(schema=SCHEMA, backend="whisper", status="error", heard_text=None,
                                   transcript=None, error=None, session=session, timings_ms={})
                        try:
                            t = time.perf_counter()
                            audio, rate = sf.read(row["audio"], dtype="float32")
                            if rate != 16000 or audio.ndim != 1:
                                raise ValueError("Expected mono 16k real audio")
                            row["duration_s"] = row["audio_duration_s"] = len(audio)/rate
                            row["latency_scope"] = "fresh retained-session raw ASR; excludes GPU admission/model initialization"
                            row["timings_ms"]["audio_load"] = (time.perf_counter()-t)*1000
                            result = engine.transcribe(audio, ctx=None)
                            row.update(status="ok", heard_text=result.text, transcript=asdict(result))
                            row["timings_ms"]["asr"] = result.latency_ms
                            row.update(difficulty(row["reference"], result.text, row["target_terms"]))
                            metrics = score_text(row["reference"], result.text, row["target_terms"])
                            if metrics.wer > .55:
                                row["reference_flag"] = row["reference_flag"] or "high-wer-needs-caption-timing-review"
                            row["raw_metrics"] = metrics.to_dict()
                        except Exception as error:
                            row["error"] = {"type": type(error).__name__}
                        out.write(json.dumps(row, ensure_ascii=False) + "\n")
                        out.flush()
                        completed.append(row)
                        count += 1
        except Exception as error:
            atomic_json(run / "ADMISSION_ERROR.json", {"type": type(error).__name__, "remaining": len(pending)})
            raise
        batches += 1
        progress = summarize(completed, len(pool))
        progress["target_bearing_pool"] = sum(bool(r["target_terms"]) for r in pool)
        progress["remaining_candidates"] = len(pending)
        atomic_json(run / "PROGRESS.json", progress)
        atomic_json(run / "RAW_READY.json", {"status": "partial" if pending else "complete",
                    "hypotheses": str(cache), "schema": SCHEMA,
                    "pool": str(run / "pool.jsonl"),
                    "manifests": json.loads((run / "POOL_FROZEN.json").read_text())["manifests"],
                    **progress})
        print(json.dumps(progress), flush=True)
        time.sleep(1)  # GPU has been released, including native model allocations.
    return summarize(completed, len(pool))


@atomic_build
def publish(root: Path, run: Path, *, hard_limit: int = 150, controls: int = 20,
            formatting_limit: int = 30, review_path: Path | None = None) -> dict:
    """Immutable provisional increment; never pad hard count with other cohorts."""
    all_rows = read_jsonl(run / "pool-heard.jsonl", live=True)
    for row in all_rows:
        row["target_terms"] = selected_targets(row["target_terms"], row["context"], row["dataset"])
        if row["status"] == "ok":
            row.update(difficulty(row["reference"], row["heard_text"], row["target_terms"]))
    # Deduplicate the same manual public-talk segment recorded under alternate
    # session IDs, as well as byte-identical audio. This is ASR-independent.
    unique, seen_events, seen_audio, source_records = [], set(), set(), {}
    for row in all_rows:
        record = row["record"]
        if "talk-pool" in row["dataset"] and "annotation" not in record:
            path = row.get("pool_records_path")
            if path and Path(path).exists():
                if path not in source_records:
                    source_records[path] = {r["id"]: r for r in read_jsonl(Path(path))}
                record = source_records[path].get(row["id"], record)
        event = (row["speaker"], record.get("annotation", {}).get("id_", row["id"]))
        if event in seen_events or row["audio_sha256"] in seen_audio:
            continue
        seen_events.add(event)
        seen_audio.add(row["audio_sha256"])
        unique.append(row)
    duplicate_count = len(all_rows) - len(unique)
    review = {(r["dataset"], r["id"]): r for r in read_jsonl(review_path)} if review_path else {}
    good = [r for r in unique if r["status"] == "ok" and not r.get("reference_flag")
            and review.get((r["dataset"], r["id"]), {}).get("status") != "exclude"]
    hard, source_spans_seen, overlapping_rows, unmatched_rows = [], set(), 0, 0
    for row in (r for r in good if r["cohort"] == "lexical"):
        if len(hard) >= hard_limit:
            break
        if "ami" in row["dataset"]:
            record = row["record"]
            if "caption_reference" not in record:
                path = row.get("pool_records_path")
                if path and Path(path).exists():
                    if path not in source_records:
                        source_records[path] = {r["id"]: r for r in read_jsonl(Path(path))}
                    record = source_records[path].get(row["id"], record)
            words = record.get("caption_reference", {}).get("words", [])
            upstream = record.get("upstream", {})
            kept, spans, matched_any = [], [], False
            for target in row["lexical_misses"]:
                found = []
                for i in range(len(words)):
                    for j in range(i+1, min(len(words), i+8)+1):
                        if compact(" ".join(w["text"] for w in words[i:j])) == compact(target):
                            matched_any = True
                            indices = tuple(w.get("word_index", round(w["start"]*1000)) for w in words[i:j])
                            keys = [(upstream.get("meeting_id"), row["speaker"], index) for index in indices]
                            if not any(key in source_spans_seen for key in keys):
                                found.append((keys, {"target": target, "meeting": upstream.get("meeting_id"),
                                    "speaker": row["speaker"], "word_indices": list(indices),
                                    "start_s": words[i]["start"], "end_s": words[j-1]["end"]}))
                if found:
                    kept.append(target)
                    for keys, span in found:
                        source_spans_seen.update(keys)
                        spans.append(span)
            if not kept:
                if matched_any:
                    overlapping_rows += 1
                else:
                    unmatched_rows += 1
                continue
            row = {**row, "lexical_misses": kept, "source_error_spans": spans,
                   "record": brief_record(record)}
        hard.append(row)
    negatives = {s: [r for r in good if r["cohort"] == "negative_control" and r["split"] == s]
                 for s in ("dev", "test")}
    negative = [negatives[s][i] for i in range(max(map(len, negatives.values()), default=0))
                for s in ("dev", "test") if i < len(negatives[s])][:controls]
    formatting = [r for r in good if r["cohort"] in {"formatting", "minor_inflection"}][:formatting_limit]
    if not hard:
        raise ValueError("No eligible lexical errors; cannot publish a hard increment")
    selected = hard + negative + formatting
    root.mkdir(parents=True)
    manifests, records, hypotheses, fa = [], [], [], []
    technical, public_names = [], []
    for row in selected:
        uid = row["dataset"] + "--" + row["id"]
        audio_rel = "audio/" + uid + ".wav"
        (root / "audio").mkdir(exist_ok=True)
        shutil.copyfile(row["audio"], root / audio_rel)
        write_json(root / "contexts" / (uid + ".json"), row["context"])
        scored_targets = row["lexical_misses"] if row["cohort"] == "lexical" else row["target_terms"]
        manifests.append({"id": uid, "audio": audio_rel, "text": row["reference"], "spoken": "",
                          "context_id": uid, "target_terms": scored_targets,
                          "source": row["source"], "speaker": row["speaker"], "split": row["split"]})
        stratum = "public_names" if "talk-pool" in row["dataset"] else "technical"
        if row["cohort"] == "lexical":
            (public_names if stratum == "public_names" else technical).append(manifests[-1])
        records.append({"id": uid, "pool_id": row["id"], "pool_dataset": row["dataset"],
                        "cohort": row["cohort"], "stratum": stratum, "lexical_misses": row["lexical_misses"],
                        "formatting_misses": row["formatting_misses"], "pool_target_terms": row["target_terms"],
                        "minor_inflection_misses": row["minor_inflection_misses"],
                        "context_sha256": row["context_sha256"],
                        "reference_status": "publisher-transcript-not-independently-listened",
                        "reference_review": review.get((row["dataset"], row["id"])),
                        "source_error_spans": row.get("source_error_spans", []),
                        "record": row["record"], "provenance": row["provenance"]})
        hypotheses.append({**row, "dataset": "hard-human", "id": uid, "context_id": uid,
                           "audio": audio_rel, "target_terms": scored_targets})
        fa.append({"id": uid, "cohort": row["cohort"], "split": row["split"],
                   "context_terms": [t["text"] for t in row["context"]["terms"]]})
    write_jsonl(root / "manifest.jsonl", manifests)
    write_jsonl(root / "records.jsonl", records)
    write_jsonl(root / "hypotheses.jsonl", hypotheses)
    write_jsonl(root / "fa-inventory.jsonl", fa)
    write_jsonl(root / "lexical-manifest.jsonl", manifests[:len(hard)])
    write_jsonl(root / "technical-lexical-manifest.jsonl", technical)
    write_jsonl(root / "public-names-lexical-manifest.jsonl", public_names)
    summary = {**summarize(all_rows, len(read_jsonl(run / "pool.jsonl"))),
               "hard_clips": len(hard), "negative_controls": len(negative),
               "hard_technical_clips": len(technical), "hard_public_name_clips": len(public_names),
               "technical_lexical_splits": dict(Counter(r["split"] for r in technical)),
               "public_names_lexical_splits": dict(Counter(r["split"] for r in public_names)),
               "formatting_clips": len(formatting), "clips": len(selected),
               "splits": dict(Counter(r["split"] for r in selected)),
               "lexical_splits": dict(Counter(r["split"] for r in hard)),
               "manual_reference_exclusions": sum(r.get("status") == "exclude" for r in review.values()),
               "duplicate_speech_events_excluded": duplicate_count,
               "overlapping_ami_error_rows_excluded": overlapping_rows,
               "unmatched_ami_source_word_rows_excluded": unmatched_rows,
               "lexical_target_entries": sum(len(r["lexical_misses"]) for r in hard),
               "lexical_distinct_terms": sorted({t for r in hard for t in r["lexical_misses"]}),
               "lexical_source_counts": dict(Counter(r["source"] for r in hard)),
               "lexical_speaker_counts": dict(Counter(r["speaker"] for r in hard)),
               "real_human_audio": True, "provisional": True,
               "selection": "raw lexical target error, fixed context and split before ASR; caption flags excluded",
               "contextvoice_results": "not measured", "llm_spend_usd": 0}
    write_json(root / "provenance.json", summary)
    if review_path:
        shutil.copyfile(review_path, root / "reference-review.jsonl")
    load_manifest(root / "manifest.jsonl")
    return summary


def write_ready(root: Path, marker: Path, summary: dict) -> None:
    atomic_json(marker, {"status": "ready", "manifest": str(root / "manifest.jsonl"),
                         "manifest_path": str(root / "manifest.jsonl"),
                         "lexical_manifest": str(root / "lexical-manifest.jsonl"),
                         "technical_lexical_manifest": str(root / "technical-lexical-manifest.jsonl"),
                         "public_names_lexical_manifest": str(root / "public-names-lexical-manifest.jsonl"),
                         "hypotheses": str(root / "hypotheses.jsonl"), "dataset": "hard-human",
                         "fa_inventory": str(root / "fa-inventory.jsonl"),
                         "manifest_sha256": file_hash(root / "manifest.jsonl"), **summary})
