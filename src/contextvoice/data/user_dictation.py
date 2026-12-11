"""Private real recordings: copied inputs only, conservative labels, date freeze."""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import sqlite3
from bisect import bisect_left
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from contextvoice.config_paths import default_data_root
from contextvoice.context.t3 import _sanitize
from contextvoice.context.t3_terms import collect_t3_messages

COPY_ROOT = default_data_root() / "user-dictation"


def private_path(path: Path) -> Path:
    path = path.resolve()
    if not path.is_relative_to(default_data_root().resolve()):
        raise ValueError("private_artifacts_require_data_root")
    return path


def copied_db(path: Path) -> sqlite3.Connection:
    path = private_path(path)
    if not path.is_relative_to(COPY_ROOT.resolve()):
        raise ValueError("database_must_be_in_copied_source_root")
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA query_only=ON")
    return db


def write_json(path: Path, value):
    private_path(path).parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    part.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    part.replace(path)


def snapshot_t3(source: Path, root: Path) -> dict:
    """Byte-copy first; original state is never opened through SQLite or parsed.

    Reject changes observed in base/WAL metadata while copying. SQLite integrity
    is inspected only on the private copy. No original SHM is copied.
    """
    root = private_path(root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / "statev2.snapshot.sqlite"
    if target.exists():
        if not (root / "snapshot-provenance.json").exists():
            raise ValueError("snapshot_requires_integrity_provenance")
        return {"status": "snapshot_exists", "bytes": target.stat().st_size}
    source = source.resolve()
    if root.is_relative_to(source.parent):
        raise ValueError("copy_destination_must_be_separate")
    wal = Path(str(source) + "-wal")
    temporary = root / "snapshot-copy.sqlite"
    copied_wal = Path(str(temporary) + "-wal")
    def signature(path):
        try:
            info = path.stat()
            return (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        except FileNotFoundError:
            return None
    for attempt in range(3):
        before, wal_before = signature(source), signature(wal)
        shutil.copyfile(source, temporary)
        if wal_before:
            shutil.copyfile(wal, copied_wal)
        else:
            copied_wal.unlink(missing_ok=True)
        if before == signature(source) and wal_before == signature(wal):
            with closing(sqlite3.connect(temporary.as_uri() + "?mode=ro", uri=True)) as db:
                ok = db.execute("PRAGMA quick_check").fetchone()[0] == "ok"
            if ok:
                result = {"status": "snapshot_ready", "bytes": temporary.stat().st_size,
                    "source_file": source.name, "attempts": attempt + 1,
                    "integrity": "quick_check_ok", "original_content_inspected": False}
                if copied_wal.exists():
                    copied_wal.replace(Path(str(target) + "-wal"))
                Path(str(temporary) + "-shm").unlink(missing_ok=True)
                write_json(root / "snapshot-provenance.json", result)
                temporary.replace(target)  # Publish only an integrity-checked copy.
                return result
        temporary.unlink(missing_ok=True)
        copied_wal.unlink(missing_ok=True)
        Path(str(temporary) + "-shm").unlink(missing_ok=True)
    result = {"status": "snapshot_busy", "attempts": 3, "original_content_inspected": False}
    write_json(root / "snapshot-provenance.json", result)
    return result


def inventory(copies: Path) -> dict:
    private_path(copies)
    result = {}
    for name, filename in [("handy", "history.db"), ("wispr", "flow.sqlite")]:
        with closing(copied_db(copies / name / filename)) as db:
            tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            result[name] = {}
            for table in tables:
                safe = '"' + table.replace('"', '""') + '"'
                result[name][table] = {
                    "count": db.execute(f"SELECT count(*) FROM {safe}").fetchone()[0],
                    "columns": [[r[1], r[2]] for r in db.execute(f"PRAGMA table_info({safe})")],
                }
    for name in ["handy", "spokenly"]:
        directory = copies / name / ("recordings" if name == "handy" else "History")
        result[name + "_extensions"] = dict(Counter(p.suffix for p in directory.rglob("*") if p.is_file()))
    write_json(copies / "inventory-schema.json", result)
    return result


def build(copies: Path, root: Path) -> dict:
    """Publish unchecked baselines with empty references; never manufacture labels."""
    copies, root = private_path(copies), private_path(root)
    if not copies.is_relative_to(COPY_ROOT.resolve()):
        raise ValueError("inputs_must_be_copied")
    root.mkdir(parents=True, exist_ok=True)
    # A published corpus is frozen. Consumers can add labels to separate files.
    if (root / "manifest.jsonl").exists():
        validate(root)
        return json.loads((root / "inventory.json").read_text(encoding="utf-8"))
    import soundfile as sf

    sources, source_counts = read_sources(copies)
    rows, excluded = [], Counter()
    t3 = PriorContext(copies / "t3/statev2.snapshot.sqlite")
    for source in sources:
        try:
            info = sf.info(source["path"])
            if not info.frames or info.duration <= 0:
                raise ValueError("empty_audio")
        except Exception:
            excluded["unreadable_or_empty_audio"] += 1
            continue
        when = source["timestamp"]
        if when is None:
            excluded["missing_timestamp"] += 1
            continue
        item_id = source["id"]
        audio = root / "audio" / (item_id + ".wav")
        audio.parent.mkdir(exist_ok=True)
        shutil.copyfile(source["path"], audio)
        # Metadata may describe start OR completion: subtract duration plus a
        # guard to exclude the whole utterance under either interpretation.
        cutoff = when - info.duration - 5.0
        context, provenance = t3.context(cutoff)
        context_id = item_id
        write_json(root / "contexts" / (context_id + ".json"), context)
        raw = source["original_text"]
        language = detect_language(raw)
        rows.append({
            "id": item_id, "audio": "audio/" + audio.name,
            "original_text": raw, "app_output_text": source["app_output_text"],
            "transcription_text": raw, "post_processed_text": source["app_output_text"],
            "baseline_provenance": {"raw": "unchecked_app_asr", "post_processed": "unchecked_app_rewrite", "neither_is_label": True},
            "language": language["language"], "language_heuristic": language,
            "text": "", "reference_text": "", "spoken": "",
            "label_tier": "pending_silver", "label_kind": "pending_silver",
            "reference_provenance": {"status": "pending_independent_asr_agreement",
                "engines": [], "gold": False, "app_baseline_is_label": False,
                "t3_sent_is_label": False},
            "source": source["source"], "source_id": source["source_id"],
            "speaker": "user", "recorded_at": iso_time(when),
            "date": iso_time(when)[:10], "timestamp_provenance": source["timestamp_provenance"],
            "duration_s": info.duration, "sample_rate": info.samplerate,
            "channels": info.channels, "audio_sha256": sha256(audio),
            "context_id": context_id, "context_provenance": provenance,
            "target_terms": [], "control_candidate": provisional_control(raw),
            "control_provenance": "unchecked_baseline_no_technical_markers_provisional",
        })
    t3.close()
    rows.sort(key=lambda r: (r["date"], r["recorded_at"], r["id"]))
    freeze_path = root / "split-freeze.json"
    freeze = freeze_splits(rows, freeze_path)
    for row in rows:
        row["split"] = freeze["date_to_split"][row["date"]]
    write_jsonl(root / "manifest.jsonl", rows)
    counts = Counter(r["source"] for r in rows)
    summary = {
        "schema_version": 1, "status": "ready_pending_silver", "items": len(rows),
        "sources": dict(counts), "source_inventory": source_counts,
        "audio_hours": round(sum(r["duration_s"] for r in rows) / 3600, 6),
        "split_counts": dict(Counter(r["split"] for r in rows)),
        "split_hours": {s: round(sum(r["duration_s"] for r in rows if r["split"] == s) / 3600, 6)
                        for s in ("dev", "test")},
        "dates": len(freeze["date_to_split"]),
        "context_associations": sum(r["context_provenance"]["status"] == "inferred_prior_thread" for r in rows),
        "nonempty_contexts": sum(r["context_provenance"]["message_count"] > 0 for r in rows),
        "provisional_control_candidates": sum(r["control_candidate"] for r in rows),
        "baseline_nonempty": sum(bool(r["original_text"].strip()) for r in rows),
        "post_processed_nonempty": sum(bool(r["post_processed_text"].strip()) for r in rows),
        "language_counts": dict(Counter(r["language"] for r in rows)),
        "language_by_source": {s: dict(Counter(r["language"] for r in rows if r["source"] == s)) for s in counts},
        "context_by_source": {s: sum(r["context_provenance"]["message_count"] > 0 for r in rows if r["source"] == s) for s in counts},
        "context_by_date": {date: {"items": sum(r["date"] == date for r in rows), "with_context": sum(r["date"] == date and r["context_provenance"]["message_count"] > 0 for r in rows)} for date in freeze["date_to_split"]},
        "excluded": dict(excluded), "silver_labels": 0, "gold_labels": 0,
        "manifest_sha256": sha256(root / "manifest.jsonl"), "spend_usd": 0,
    }
    write_json(root / "inventory.json", summary)
    validate(root)
    return summary


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def iso_time(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_time(value) -> float | None:
    try:
        if isinstance(value, (int, float)) or (isinstance(value, str) and re.fullmatch(r"\d+(?:\.\d+)?", value)):
            seconds = float(value)
            if seconds > 1e11:
                seconds /= 1000
        elif isinstance(value, str):
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                return None  # No guessed timezone for temporal leakage checks.
            seconds = parsed.timestamp()
        else:
            return None
        return seconds if math.isfinite(seconds) and 1e9 < seconds < 3e9 else None
    except (ValueError, OverflowError, OSError):
        return None


def read_sources(copies: Path) -> tuple[list[dict], dict]:
    sources, used = [], set()
    with closing(copied_db(copies / "handy/history.db")) as db:
        handy_rows = list(db.execute("SELECT id,file_name,timestamp,transcription_text,post_processed_text FROM transcription_history"))
    for row in handy_rows:
        path = (copies / "handy/recordings" / row["file_name"]).resolve()
        if not path.is_relative_to((copies / "handy/recordings").resolve()):
            raise ValueError("unsafe_audio_path")
        used.add(path)
        sources.append({"id": "handy-" + str(row["id"]), "source": "handy", "source_id": str(row["id"]),
            "path": path, "timestamp": parse_time(row["timestamp"]),
            "timestamp_provenance": "copied_history_epoch_seconds_start_or_end_unknown",
            "original_text": _sanitize(row["transcription_text"]),
            "app_output_text": _sanitize(row["post_processed_text"])})
    orphan_count = 0
    for path in sorted((copies / "handy/recordings").glob("*.wav")):
        if path.resolve() in used:
            continue
        match = re.fullmatch(r"handy-(\d+)\.wav", path.name)
        orphan_count += 1
        sources.append({"id": "handy-orphan-" + hashlib.sha256(path.name.encode()).hexdigest()[:16],
            "source": "handy", "source_id": "orphan", "path": path,
            "timestamp": parse_time(match[1]) if match else None,
            "timestamp_provenance": "copied_audio_filename_epoch_seconds_start_or_end_unknown",
            "original_text": "", "app_output_text": ""})
    spokenly_count = 0
    for metadata in sorted((copies / "spokenly/History").rglob("*.json")):
        doc = json.loads(metadata.read_text(encoding="utf-8-sig"))
        success = doc.get("content", {}).get("dictation", {}).get("success")
        if not isinstance(success, dict):
            continue
        spokenly_count += 1
        sources.append({"id": "spokenly-" + hashlib.sha256(str(doc["id"]).encode()).hexdigest()[:16],
            "source": "spokenly", "source_id": str(doc["id"]), "path": metadata.with_suffix(".wav"),
            "timestamp": parse_time(doc["creation_date"]),
            "timestamp_provenance": "copied_json_creation_date_epoch_ms_start_or_end_unknown",
            "original_text": _sanitize(success.get("transcription_text")),
            "app_output_text": _sanitize(success.get("ai_result_text"))})
    wispr = {}
    with closing(copied_db(copies / "wispr/flow.sqlite")) as db:
        for table in ("History", "Transcripts", "Polish"):
            if db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone():
                wispr[table] = db.execute('SELECT count(*) FROM "' + table + '"').fetchone()[0]
    return sources, {"handy_database_rows": len(handy_rows), "handy_orphan_audio": orphan_count,
        "spokenly_metadata_pairs": spokenly_count, "wispr_table_counts": wispr}


def provisional_control(text: str) -> bool:
    """Heuristic candidate only; absence of markers is not user-confirmed truth."""
    if not text.strip():
        return False
    bundle = collect_t3_messages([{"role": "user", "text": text}], max_terms=64)
    markers = re.search(r"(?i)\b(?:code|coding|python|javascript|typescript|git|repo|repository|model|models|agent|agents|api|sdk|llm|asr|whisper|claude|gemini|chatgpt|openrouter|t3|terminal|server|database|function|variable|debug|software|prompt|token|gpu|sprint|worktree|branch|commit|test|tests|compile|install|transcri\w*)\b", text)
    return not bundle.terms and not markers and len(text.split()) >= 4


def detect_language(text: str) -> dict:
    """Function-word heuristic on unchecked RAW baseline, not listened language gold.

    Shared English/Dutch words (is, in, we, it, was) are deliberately excluded.
    Consumers should use ASR autodetection, especially for nl/mixed/undetermined.
    """
    words = re.findall(r"[a-z]+", text.casefold())
    nl = set("de het een ik jij je hij zij wij jullie niet wel maar ook nog naar van voor dat dit deze die zijn hebben heeft heb wordt worden als om met mijn jouw onze graag kunnen kun kan moet doen dus even alleen helemaal eigenlijk gewoon iets niets wat hoe waar wanneer waarom welke bijvoorbeeld volgende zouden zullen omdat dan laten zelf meer minder alles altijd nooit hier daar nu geen goed nieuwe veel tegen over door weer uit aan bij tot zo ze vind weten weet misschien al eens onzin bedankt alsjeblieft".split())
    en = set("the a an i you he she they their your my our and or but not please would should could can will do does don't doesn't this these those that with from for what how why when which want need let's make change update use then now just about also only have has had been some all every more most very".split())
    # 'dat/that', not code identifiers, are language evidence; no LLM call.
    dutch = sum(w in nl for w in words)
    english = sum(w in en for w in words)
    if dutch >= 2 and english >= 2 and min(dutch, english) / max(dutch, english) >= 0.35:
        language = "mixed"
    elif dutch >= 2 and dutch > english:
        language = "nl"
    elif english >= 2 and english > dutch:
        language = "en"
    else:
        language = "undetermined"
    return {"language": language, "source": "raw_app_transcript_functionword_heuristic_v1",
        "dutch_markers": dutch, "english_markers": english, "human_verified": False,
        "asr_language_hint": None, "policy": "autodetect_preserve_original_language"}


def freeze_splits(rows: list[dict], path: Path) -> dict:
    dates = sorted({r["date"] for r in rows})
    if len(dates) < 2:
        raise ValueError("date_holdout_requires_two_dates")
    test_count = max(1, math.ceil(len(dates) * 0.2))
    value = {"schema_version": 1, "policy": "UTC_recording_date_latest_20_percent_dates_test",
        "date_to_split": {date: "test" if date in dates[-test_count:] else "dev" for date in dates},
        "ids": sorted(r["id"] for r in rows), "label_selection_used": False}
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old != value:
            raise ValueError("frozen_split_conflict")
        return old
    write_json(path, value)
    return value


def write_jsonl(path: Path, rows: list[dict]):
    private_path(path).parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    with part.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    part.replace(path)


class PriorContext:
    """Infer a thread solely from PRIOR timestamps, never target transcript similarity."""
    def __init__(self, path: Path):
        self.db = copied_db(path) if path.exists() else None
        self.messages, self.times, self.by_thread = [], [], {}
        if self.db is None:
            return
        names = {r[0] for r in self.db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        table = next((n for n in ("orchestration_v2_projection_messages", "projection_thread_messages") if n in names), None)
        if not table:
            return
        columns = {r[1] for r in self.db.execute('PRAGMA table_info("' + table + '")')}
        self.edit_history_available = "updated_at" in columns
        text = "CASE WHEN json_valid(payload_json) THEN json_extract(payload_json,'$.text') END" if "payload_json" in columns else "text"
        updated = "updated_at" if self.edit_history_available else "NULL"
        query = f'SELECT message_id,thread_id,role,created_at,{updated} AS updated_at,substr({text},1,64000) AS text FROM "{table}" WHERE role IN (\'user\',\'assistant\')'
        for row in self.db.execute(query):
            stamp = parse_time(row["created_at"])
            if stamp is None:
                continue
            updated_stamp = parse_time(row["updated_at"])
            message = {"message_id": row["message_id"], "thread_id": row["thread_id"],
                "role": row["role"], "created_at": iso_time(stamp), "timestamp": stamp,
                "updated_timestamp": updated_stamp, "text": _sanitize(row["text"])}
            self.by_thread.setdefault(row["thread_id"], []).append(message)
            if row["role"] == "user":
                self.messages.append(message)
        self.messages.sort(key=lambda m: (m["timestamp"], m["message_id"]))
        self.times = [m["timestamp"] for m in self.messages]
        for messages in self.by_thread.values():
            messages.sort(key=lambda m: (m["timestamp"], m["message_id"]))

    def context(self, cutoff: float) -> tuple[dict, dict]:
        empty = {"summary": "", "snippets": [], "terms": []}
        provenance = {"status": "no_prior_association", "cutoff_at": iso_time(cutoff),
            "policy": "latest_prior_user_within_30min_cutoff_timestamp_minus_duration_minus_5s",
            "association_verified": False, "message_count": 0, "messages": [],
            "source": "copied_t3_snapshot", "sent_text_as_reference": False,
            "edit_history_available": getattr(self, "edit_history_available", False)}
        index = bisect_left(self.times, cutoff) - 1
        if index < 0 or cutoff - self.times[index] > 1800:
            return empty, provenance
        latest = self.messages[index]
        messages = [m for m in self.by_thread[latest["thread_id"]] if m["timestamp"] < cutoff
            and (m["updated_timestamp"] is None or m["updated_timestamp"] < cutoff)][-8:]
        bundle = collect_t3_messages(messages, max_messages=8, max_message_chars=1500,
            max_total_message_chars=6000, max_terms=64)
        provenance.update(status="inferred_prior_thread", thread_id=latest["thread_id"],
            prior_gap_s=round(cutoff - latest["timestamp"], 3), message_count=len(messages),
            messages=[{"id": m["message_id"], "created_at": m["created_at"]} for m in messages])
        return asdict(bundle), provenance

    def close(self):
        if self.db is not None:
            self.db.close()


def validate(root: Path, *, verify_audio: bool = False) -> dict:
    root = private_path(root)
    rows = [json.loads(line) for line in (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line]
    freeze = json.loads((root / "split-freeze.json").read_text(encoding="utf-8"))
    if len({r["id"] for r in rows}) != len(rows) or sorted(r["id"] for r in rows) != freeze["ids"]:
        raise ValueError("manifest_id_integrity")
    for row in rows:
        if row["split"] != freeze["date_to_split"][row["date"]]:
            raise ValueError("date_split_changed")
        if row["text"] or row["reference_text"] or row["target_terms"] or row["label_tier"] != "pending_silver":
            raise ValueError("unchecked_baseline_cannot_be_reference")
        audio = (root / row["audio"]).resolve()
        if not audio.is_relative_to(root) or not audio.is_file():
            raise ValueError("audio_integrity")
        if verify_audio and sha256(audio) != row["audio_sha256"]:
            raise ValueError("audio_digest_changed")
        context_path = root / "contexts" / (row["context_id"] + ".json")
        if not context_path.is_file():
            raise ValueError("context_missing")
        provenance = row["context_provenance"]
        cutoff = parse_time(provenance["cutoff_at"])
        for message in provenance["messages"]:
            if parse_time(message["created_at"]) >= cutoff:
                raise ValueError("future_context")
    inventory_path = root / "inventory.json"
    if inventory_path.exists():
        expected = json.loads(inventory_path.read_text(encoding="utf-8"))["manifest_sha256"]
        if sha256(root / "manifest.jsonl") != expected:
            raise ValueError("immutable_manifest_digest_changed")
    return {"status": "valid", "items": len(rows), "gold_labels": 0, "silver_labels": 0,
        "audio_hashes_verified": verify_audio}
