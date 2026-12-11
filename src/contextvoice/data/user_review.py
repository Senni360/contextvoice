"""Offline user-gold collection. Private pack/audio/reviews stay under the data root.

App and engine text are proposals, never implicit gold. No cloud dependencies.
"""
from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import re
import shutil
import threading
import uuid
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from contextvoice.config_paths import default_data_root

DATA_ROOT = default_data_root()
DEFAULT_PACK = DATA_ROOT / "user-review"
SCHEMA_VERSION = 1


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _private_path(path: str | Path) -> Path:
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(DATA_ROOT.resolve()):
        raise ValueError(f"Private artifacts must be under {DATA_ROOT}")
    return resolved


def _read(path: Path) -> Any:
    with path.open(encoding="utf-8-sig") as handle:
        return json.load(handle)


def _atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def _baseline(row: dict[str, Any]) -> str:
    # Deliberately never use text/reference/gold/sent-message fields.
    for key in ("transcription_text", "app_text", "original_text", "app_transcript", "raw_app_text", "transcript"):
        if isinstance(row.get(key), str):
            return row[key]
    raise ValueError("Corpus requires an explicit original app transcript field")


def _language(row: dict[str, Any], raw: str) -> tuple[str, str]:
    supplied = row.get("language", row.get("language_hint", row.get("language_group")))
    heuristic = row.get("language_heuristic", {})
    provenance = str(row.get("language_source", heuristic.get("source", "corpus_heuristic"))) if isinstance(heuristic, dict) else "corpus_heuristic"
    if supplied in ("en", "english", "English"):
        return "en", provenance
    if supplied in ("nl", "dutch", "Dutch"):
        return "nl", provenance
    if supplied in ("mixed", "nl_mixed", "nl-mixed", "Dutch/mixed"):
        return "mixed", provenance
    if supplied in ("unknown", "undetermined", "und"):
        return "unknown", provenance
    words = set(_normalize(raw).split())
    dutch = len(words & {"het", "een", "dat", "dit", "niet", "voor", "maar", "ook", "zijn", "ik", "je", "we", "moet", "heb", "dus", "van", "met"})
    english = len(words & {"the", "this", "that", "with", "and", "please", "should", "want", "is", "to", "you", "it", "but", "can"})
    if dutch >= 2:
        return ("mixed" if english >= 2 else "nl"), "review_functionword_heuristic_not_gold"
    return ("en" if english >= 2 else "unknown"), "review_functionword_heuristic_not_gold"


def _term_density(raw: str, row: dict[str, Any]) -> float:
    identifiers = re.findall(r"\b(?:[a-z]+[A-Z]\w*|[A-Z][a-z]+[A-Z]\w*|[A-Z]{2,}|\w+\.\w{1,5})\b", raw)
    technical = set(_normalize(raw).split()) & {"whisper", "gemini", "openrouter", "typescript", "python", "react", "api", "llm", "asr", "codex", "claude", "git", "embedding", "transcript", "model", "models"}
    return (len(identifiers) + len(technical) + len(row.get("target_terms", []))) / max(1, len(raw.split()))


def _acquire_pack_lock(root: Path):
    lock_file = (root / ".server.lock").open("a+b")
    try:
        lock_file.seek(0)
        if not lock_file.read(1):
            lock_file.write(b"0")
            lock_file.flush()
        lock_file.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock_file.close()
        raise ValueError("Another review server or builder already owns this pack") from None
    return lock_file


def build_pack(manifest: str | Path, *, outputs: list[str | Path] | None = None,
               output_dir: str | Path = DEFAULT_PACK, count: int = 40) -> dict[str, Any]:
    root = _private_path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    with _acquire_pack_lock(root):
        return _build_pack(manifest, outputs=outputs, output_dir=root, count=count)


def _build_pack(manifest: str | Path, *, outputs: list[str | Path] | None = None,
               output_dir: str | Path = DEFAULT_PACK, count: int = 40) -> dict[str, Any]:
    """Select unique real recordings by disagreement/changes/hardness, copy audio.

    Saved-output JSONL: id, arm (or engine/path), text, status. No inference.
    Returns only aggregate counts; private strings live in pack.json.
    """
    manifest = _private_path(manifest)
    output_dir = _private_path(output_dir)
    if not 1 <= count <= 200:
        raise ValueError("Review count must be between 1 and 200")
    reviews_path = output_dir / "reviews.json"
    if reviews_path.exists() and _read(reviews_path).get("events"):
        raise ValueError("Reviewed packs are frozen; choose a new output directory")
    variants: dict[str, dict[str, dict[str, str]]] = {}
    for output in outputs or []:
        output_path = _private_path(output)
        for record in _rows(output_path):
            if record.get("arm") in ("app-original", "app-post-processed"):
                continue  # Corpus already supplies both distinct unchecked app baselines.
            if record.get("output_kind") == "agent_identifiers":
                continue  # Predicted intent is not a saved transcript alternative.
            item_id = str(record.get("id", ""))
            text = record.get("text", record.get("output"))
            if not item_id or not isinstance(text, str) or not text.strip():
                continue
            if record.get("status", "ok") not in ("ok", "success", "successful", "complete", "completed"):
                continue
            arm = str(record.get("arm", record.get("engine", record.get("path", output_path.stem))))
            variant_id = "v-" + hashlib.sha256(arm.encode()).hexdigest()[:16]
            derived = bool(record.get("derived") or "gate" in record or arm.startswith("gate-"))
            variant = {"id": variant_id, "label": arm, "text": text, "source": arm,
                       "kind": "correction_path" if derived else "asr_output",
                       "engine_family": record.get("engine_family", "unknown")}
            existing = variants.setdefault(item_id, {}).get(variant_id)
            if existing and existing != variant:
                raise ValueError("Conflicting saved outputs for one clip/arm")
            variants[item_id][variant_id] = variant
    candidates = []
    seen_ids: set[str] = set()
    seen_audio: set[Path] = set()
    unavailable = 0
    for row in _rows(manifest):
        item_id = str(row.get("id", ""))
        audio_name = row.get("audio", row.get("audio_path"))
        if not item_id or not audio_name:
            unavailable += 1
            continue
        audio = _private_path(manifest.parent / audio_name)
        if not audio.is_file():
            unavailable += 1
            continue
        if item_id in seen_ids or audio in seen_audio:
            continue
        baseline = _baseline(row)
        seen_ids.add(item_id)
        seen_audio.add(audio)
        choices = sorted(variants.get(item_id, {}).values(), key=lambda value: value["label"])
        normalized = {_normalize(choice["text"]) for choice in choices}
        disagreement = len(normalized) > 1
        changed = any(choice["text"] != baseline for choice in choices)
        density = _term_density(baseline, row)
        hard = bool(row.get("hard") or row.get("hard_case") or density)
        language, language_source = _language(row, baseline)
        supplied_scope = row.get("memory_context", {})
        memory_context = {key: value for key, value in supplied_scope.items()
                          if key in ("project", "repo", "thread") and isinstance(value, str) and value.strip()} if isinstance(supplied_scope, dict) else {}
        for key in ("project", "repo", "thread"):
            if key not in memory_context and isinstance(row.get(key), str) and row[key].strip():
                memory_context[key] = row[key]
        context_provenance = row.get("context_provenance", {})
        has_context = bool(row.get("context_id") and isinstance(context_provenance, dict)
                           and context_provenance.get("message_count", 0))
        engine_count = len(choices)
        app_source = str(row.get("source", "unknown"))
        choices.append({"id": "v-app-raw", "label": "Original app · raw", "text": baseline,
                        "source": app_source, "kind": "app_baseline"})
        post = row.get("post_processed_text", row.get("app_post_processed_text"))
        if isinstance(post, str) and post.strip():
            choices.append({"id": "v-app-post", "label": "Current app · post-processed", "text": post,
                            "source": app_source, "kind": "app_baseline"})
        duration = float(row.get("duration_s", row.get("duration", 0)) or 0)
        reasons = (["engine_disagreement"] if disagreement else [])
        reasons += ["changed_from_app"] if changed else []
        reasons += ["hard_case_provisional"] if hard else []
        reasons += ["long_recording"] if duration >= 30 else []
        if not reasons:
            reasons = ["coverage_pending_outputs"]
        score = 100 * disagreement + 40 * changed + 30 * min(density, 1) + 10 * hard + min(duration, 60) / 60
        candidates.append((score, item_id, audio, {
            "id": item_id, "original_text": baseline, "post_processed_text": post,
            "variants": choices,
            "selection_reasons": reasons,
            "metadata": {"source": row.get("source", "unknown"), "split": row.get("split", "unknown"),
                         "label_kind": "app_baseline_unreviewed", "duration_s": duration,
                         "language": language, "language_source": language_source,
                         "memory_context": memory_context, "memory_scope": "scoped" if memory_context else "global",
                         "has_prior_context": has_context,
                         "term_density_provisional": density, "engine_output_count": engine_count,
                         "asr_output_count": sum(choice.get("kind") == "asr_output" for choice in choices),
                         "control_candidate": bool(row.get("control_candidate")) or density == 0},
        }))
    candidates.sort(key=lambda candidate: (-candidate[0], candidate[1]))
    control_count = min(5, count // 8)
    controls = sorted((candidate for candidate in candidates if candidate[3]["metadata"]["control_candidate"]
                       and not candidate[3]["metadata"]["term_density_provisional"]
                       and len(candidate[3]["original_text"].split()) >= 3
                       and candidate[3]["metadata"]["duration_s"] >= 2),
                      key=lambda candidate: (not bool(candidate[3]["metadata"]["engine_output_count"]),
                                             "engine_disagreement" in candidate[3]["selection_reasons"],
                                             "changed_from_app" in candidate[3]["selection_reasons"],
                                             candidate[3]["metadata"]["duration_s"], candidate[1]))[:control_count]
    control_ids = {candidate[1] for candidate in controls}
    selected = [candidate for candidate in candidates if candidate[1] not in control_ids][:count - len(controls)]
    # Keep minority-language review coverage without consulting silver confidence.
    dutch_pool = [candidate for candidate in candidates if candidate[1] not in control_ids
                  and candidate[3]["metadata"]["language"] in ("nl", "mixed")]
    minimum_dutch = min(4, len(dutch_pool), max(0, (count - len(controls)) // 8))
    selected_ids = {candidate[1] for candidate in selected}
    for candidate in dutch_pool:
        if sum(value[3]["metadata"]["language"] in ("nl", "mixed") for value in selected) >= minimum_dutch:
            break
        if candidate[1] in selected_ids:
            continue
        replace = next((i for i in range(len(selected) - 1, -1, -1)
                        if selected[i][3]["metadata"]["language"] not in ("nl", "mixed")), None)
        if replace is None:
            break
        selected_ids.discard(selected[replace][1])
        candidate[3]["selection_reasons"].append("language_coverage_provisional")
        selected[replace] = candidate
        selected_ids.add(candidate[1])
    for candidate in controls:
        candidate[3]["selection_reasons"].append("easy_control_provisional")
    selected += controls
    if len(selected) < count:
        raise ValueError("Not enough unique playable corpus clips for requested review count")
    output_dir.mkdir(parents=True, exist_ok=True)
    media_dir = output_dir / "media"
    media_dir.mkdir(exist_ok=True)
    clips = []
    for _, item_id, audio, clip in selected:
        name = hashlib.sha256(item_id.encode()).hexdigest()[:20] + audio.suffix.lower()
        destination = media_dir / name
        if audio != destination:
            shutil.copyfile(audio, destination)
        clip["audio"] = "media/" + name
        clips.append(clip)
    # Pack identity includes variant contents; rebuilding a reviewed pack is refused above.
    pack_id = "review-" + hashlib.sha256(json.dumps(clips, sort_keys=True).encode()).hexdigest()[:20]
    pack = {"schema_version": SCHEMA_VERSION, "pack_id": pack_id, "created_at": _now(), "clips": clips}
    _atomic(output_dir / "pack.json", pack)
    _atomic(reviews_path, empty_reviews(pack_id))
    (output_dir / "index.html").write_text(REVIEW_HTML, encoding="utf-8")
    languages = {language: sum(clip["metadata"]["language"] == language for clip in clips)
                 for language in ("en", "nl", "mixed", "unknown")}
    return {"clips": len(clips), "clips_with_outputs": sum(bool(clip["metadata"]["engine_output_count"]) for clip in clips),
            "clips_with_asr_outputs": sum(bool(clip["metadata"]["asr_output_count"]) for clip in clips),
            "disagreement_clips": sum("engine_disagreement" in clip["selection_reasons"] for clip in clips),
            "changed_clips": sum("changed_from_app" in clip["selection_reasons"] for clip in clips),
            "unavailable_rows": unavailable, "pack_id": pack_id, "output_dir": str(output_dir),
            "gold_answers": 0, "language_strata": languages, "easy_controls_provisional": len(controls),
            "clips_with_post_processed_baseline": sum(bool(clip.get("post_processed_text")) for clip in clips),
            "clips_with_prior_context": sum(clip["metadata"]["has_prior_context"] for clip in clips),
            "duration_s_total": round(sum(clip["metadata"]["duration_s"] for clip in clips), 3),
            "split_counts": {split: sum(clip["metadata"]["split"] == split for clip in clips)
                             for split in sorted({clip["metadata"]["split"] for clip in clips})},
            "source_counts": {source: sum(clip["metadata"]["source"] == source for clip in clips)
                              for source in sorted({clip["metadata"]["source"] for clip in clips})}}


def empty_reviews(pack_id: str) -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "pack_id": pack_id, "revision": 0,
            "updated_at": _now(), "reviews": {}, "events": []}


class RevisionConflict(Exception):
    """The browser must reload the latest saved revision before retrying."""


class ReviewStore:
    """One server owns a pack. Saves are atomic, serialized, and revision checked."""

    def __init__(self, output_dir: str | Path = DEFAULT_PACK):
        self.root = _private_path(output_dir)
        self.pack = _read(self.root / "pack.json")
        self.clips = {clip["id"]: clip for clip in self.pack["clips"]}
        self.path = self.root / "reviews.json"
        self.lock = threading.RLock()
        if not self.path.exists():
            _atomic(self.path, empty_reviews(self.pack["pack_id"]))
        if self.read().get("pack_id") != self.pack["pack_id"]:
            raise ValueError("Review file belongs to a different pack")

    def read(self) -> dict[str, Any]:
        with self.lock:
            return _read(self.path)

    def update(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise TypeError("Expected a review object")
        if set(payload) - {"base_revision", "clip_id", "actual_said", "completed", "notes", "variant_id", "decision"}:
            raise ValueError("Unknown review fields")
        clip_id = payload.get("clip_id")
        if not isinstance(clip_id, str) or clip_id not in self.clips:
            raise ValueError("Unknown clip")
        for field in ("actual_said", "notes"):
            if field in payload and (not isinstance(payload[field], str) or len(payload[field]) > 30000):
                raise ValueError("Invalid review text")
        if "completed" in payload and not isinstance(payload["completed"], bool):
            raise ValueError("Completed must be a boolean")
        if type(payload.get("base_revision")) is not int:
            raise ValueError("A base revision is required")
        decision = payload.get("decision")
        variant = None
        if decision is not None:
            if decision not in ("accept", "reject", "clear"):
                raise ValueError("Invalid decision")
            variant = next((value for value in self.clips[clip_id]["variants"]
                            if value["id"] == payload.get("variant_id")), None)
            if not variant:
                raise ValueError("Unknown variant")
        elif "variant_id" in payload:
            raise ValueError("A variant needs a decision")
        with self.lock:
            state = self.read()
            if state["revision"] != payload["base_revision"]:
                raise RevisionConflict()
            review = state["reviews"].setdefault(clip_id, {
                "actual_said": "", "completed": False, "completed_at": None,
                "notes": "", "decisions": {}})
            new_text = payload.get("actual_said", review["actual_said"])
            text_changed = new_text != review["actual_said"]
            completed = payload.get("completed", review["completed"])
            if completed and not new_text.strip():
                raise ValueError("A reviewed answer cannot be blank")
            # Changing an answer without explicitly completing invalidates old gold.
            if new_text != review["actual_said"] and "completed" not in payload:
                completed = False
            events = []
            for field, action in (("actual_said", "actual_said"), ("notes", "note")):
                if field in payload and payload[field] != review[field]:
                    review[field] = payload[field]
                    events.append({"action": action, "value": payload[field]})
            if completed != review["completed"] or completed and text_changed:
                review["completed"] = completed
                review["completed_at"] = _now() if completed else None
                events.append({"action": "complete", "value": completed})
            if variant is not None:
                previous = review["decisions"].get(variant["id"])
                if decision == "clear":
                    review["decisions"].pop(variant["id"], None)
                else:
                    review["decisions"][variant["id"]] = decision
                if previous != (None if decision == "clear" else decision):
                    events.append({"action": decision, "variant_id": variant["id"],
                                   "heard": self.clips[clip_id]["original_text"], "intended": variant["text"]})
            for event in events:
                state["events"].append({"event_id": uuid.uuid4().hex, "clip_id": clip_id, "at": _now(), **event})
            if events:
                review["updated_at"] = _now()
                state["revision"] += 1
                state["updated_at"] = _now()
                _atomic(self.path, state)
            return state


def make_server(output_dir: str | Path = DEFAULT_PACK, *, port: int = 8773) -> ThreadingHTTPServer:
    """Bind IPv4 loopback only; same-origin writes with a per-server CSRF token."""
    store = ReviewStore(output_dir)
    token = uuid.uuid4().hex

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:
            pass  # Never log URLs, request bodies, or private/provider errors.

        def _valid_host(self) -> bool:
            actual_port = self.server.server_address[1]
            return self.headers.get("Host") in (f"127.0.0.1:{actual_port}", f"localhost:{actual_port}")

        def _respond(self, status: int, body: bytes, content_type: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; media-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, value: Any) -> None:
            self._respond(status, json.dumps(value, ensure_ascii=False).encode("utf-8"))

        def do_GET(self) -> None:
            if not self._valid_host():
                return self._json(403, {"error": "Invalid local host"})
            route = urlsplit(self.path).path
            try:
                if route in ("/", "/index.html"):
                    self._respond(200, REVIEW_HTML.encode(), "text/html; charset=utf-8")
                elif route == "/api/pack":
                    self._json(200, {**store.pack, "csrf_token": token})
                elif route in ("/api/reviews", "/api/export"):
                    self._json(200, store.read())
                elif route == "/favicon.ico":
                    self._respond(204, b"")
                elif route.startswith("/media/"):
                    allowed = {"/" + clip["audio"] for clip in store.pack["clips"]}
                    if route not in allowed:
                        return self._json(404, {"error": "Unknown audio"})
                    self._audio(store.root / route.lstrip("/"))
                else:
                    self._json(404, {"error": "Not found"})
            except (OSError, ValueError, KeyError):
                self._json(500, {"error": "Local artifact could not be read"})

        def _audio(self, path: Path) -> None:
            # Browsers seek audio via Range; serve selected media only.
            size = path.stat().st_size
            start, end, status = 0, size - 1, 200
            range_header = self.headers.get("Range")
            if range_header:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header)
                if not match or not any(match.groups()):
                    return self._respond(416, b"")
                first, last = match.groups()
                if first:
                    start = int(first)
                    end = min(int(last), size - 1) if last else size - 1
                else:
                    start = max(0, size - int(last))
                if start >= size or start > end:
                    return self._respond(416, b"")
                status = 206
            self.send_response(status)
            self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with path.open("rb") as handle:
                handle.seek(start)
                remaining = end - start + 1
                while remaining:
                    chunk = handle.read(min(remaining, 65536))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def do_POST(self) -> None:
            origin = self.headers.get("Origin")
            expected = "http://" + self.headers.get("Host", "")
            if (not self._valid_host() or origin != expected
                    or self.headers.get("X-Review-Token") != token):
                return self._json(403, {"error": "Same-origin local review required"})
            if urlsplit(self.path).path != "/api/reviews":
                return self._json(404, {"error": "Not found"})
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                return self._json(415, {"error": "JSON required"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 250000:
                    return self._json(413, {"error": "Invalid request size"})
                payload = json.loads(self.rfile.read(length))
                self._json(200, store.update(payload))
            except RevisionConflict:
                self._json(409, {"error": "Review changed in another tab. Reload before saving."})
            except (ValueError, TypeError, KeyError):
                self._json(400, {"error": "Invalid review. Check clip, variant, revision and nonblank completed answer."})
            except OSError:
                self._json(500, {"error": "Save failed. Your changes have not been confirmed."})

    # A second process serving the same pack could bypass the in-process save lock.
    # Hold an OS lock for the entire server lifetime, even on a different port.
    lock_file = _acquire_pack_lock(store.root)

    class LocalServer(ThreadingHTTPServer):
        def handle_error(self, _request: Any, _client_address: Any) -> None:
            pass  # Disconnects/errors must not print private context or tracebacks.

        def server_close(self) -> None:
            super().server_close()
            lock_file.close()

    try:
        server = LocalServer(("127.0.0.1", port), Handler)
    except Exception:
        lock_file.close()
        raise
    server.daemon_threads = True
    return server


def serve_pack(output_dir: str | Path = DEFAULT_PACK, *, port: int = 8773) -> None:
    server = make_server(output_dir, port=port)
    try:
        print(f"Local review: http://127.0.0.1:{server.server_address[1]}/ (Ctrl+C to stop)")
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


REVIEW_HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ContextVoice · Listening review</title><style>
:root{color-scheme:light;--paper:#f5f2e9;--ink:#24302b;--muted:#59665f;--line:#cdd1c7;--green:#175c49;--accent:#dfb957;--red:#8a3434;font-family:"Segoe UI",sans-serif;color:var(--ink);background:var(--paper)}
*{box-sizing:border-box}body{margin:0}button,input,textarea,select{font:inherit}button,a{touch-action:manipulation}button{cursor:pointer;background:transparent;border:1px solid var(--line);border-radius:6px;padding:9px 14px;color:var(--ink)}button:hover{border-color:var(--green);background:#e6eadf}button:disabled{opacity:.4;cursor:default}button.primary{background:var(--green);color:white;border-color:var(--green)}button:focus-visible,a:focus-visible,textarea:focus-visible,select:focus-visible{outline:3px solid var(--accent);outline-offset:3px}
header{max-width:1280px;margin:auto;padding:32px 36px 25px;display:flex;gap:24px;justify-content:space-between;border-bottom:1px solid var(--line)}.brand{font-size:12px;letter-spacing:.16em;text-transform:uppercase;font-weight:700}h1{font:normal 36px/1.1 Georgia,serif;margin:12px 0}p{line-height:1.55}header p{margin:0;max-width:600px;color:var(--muted)}.progress{min-width:175px;align-self:center}.progress strong{display:block;font:26px Georgia,serif}.progress progress{width:100%;accent-color:var(--green);height:8px}.small{font-size:12px;color:var(--muted)}main{max-width:1280px;margin:auto;display:grid;grid-template-columns:220px 1fr;min-height:650px}aside{padding:26px 20px 30px 36px;border-right:1px solid var(--line)}select{width:100%;padding:8px;border:1px solid var(--line);border-radius:5px;background:var(--paper)}nav{display:flex;flex-wrap:wrap;gap:7px;margin:18px 0}nav button{padding:0;width:34px;height:34px;font-size:12px}nav button.current{background:var(--ink);color:white}nav button.done::after{content:'✓';font-size:9px;padding-left:2px}article{padding:28px 36px 60px}.cliphead{display:flex;align-items:center;justify-content:space-between;gap:16px}h2{font:normal 29px Georgia,serif;margin:0}.pill{font-size:11px;text-transform:uppercase;letter-spacing:.07em;border:1px solid var(--line);padding:5px 8px;border-radius:4px}.reasons{font-size:12px;color:var(--muted);margin:12px 0 18px}audio{display:block;width:100%;margin:18px 0 24px}.columns{display:grid;grid-template-columns:1fr 1.25fr;gap:25px}.label{font-size:11px;letter-spacing:.12em;text-transform:uppercase;color:var(--muted);font-weight:700}.transcript{white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.65;font-size:15px;margin:10px 0}.baseline{padding-right:20px;border-right:1px solid var(--line)}.variant{padding:0 0 18px;margin-bottom:18px;border-bottom:1px solid var(--line)}.variant h3{font-size:13px;margin:9px 0;overflow-wrap:anywhere}.actions{display:flex;gap:8px;flex-wrap:wrap}.actions button{font-size:12px;padding:6px 9px}.actions button[aria-pressed=true]{background:var(--green);color:white;border-color:var(--green)}.actions button.reject[aria-pressed=true]{background:var(--red);border-color:var(--red)}.answer{margin-top:24px;border-top:2px solid var(--ink);padding-top:23px}.answer label{display:block;font:23px Georgia,serif;margin-bottom:10px}textarea{display:block;resize:vertical;width:100%;min-height:125px;border:1px solid #909b8d;background:#fffdf7;border-radius:6px;padding:14px;line-height:1.6;color:var(--ink)}#notes{min-height:64px}details{margin:17px 0;color:var(--muted)}summary{cursor:pointer;font-size:13px}.savebar{display:flex;align-items:center;flex-wrap:wrap;gap:10px;margin-top:16px}.status{font-size:13px;margin:12px 0;min-height:20px}.status.error{color:var(--red);font-weight:600}footer{display:flex;justify-content:space-between;gap:15px;margin-top:28px;padding-top:20px;border-top:1px solid var(--line)}a{color:var(--green)}[hidden]{display:none!important}
@media(max-width:760px){header{padding:24px;display:block}h1{font-size:30px}.progress{margin-top:20px;max-width:260px}main{display:block}aside{padding:18px 24px;border-right:0;border-bottom:1px solid var(--line)}aside .small{display:none}nav{margin-bottom:0}article{padding:24px}.columns{display:block}.baseline{border-right:0;border-bottom:1px solid var(--line);padding:0 0 20px;margin-bottom:20px}.cliphead{align-items:flex-start}.savebar button{flex-grow:1}}
</style></head><body>
<header><div><div class="brand">ContextVoice / Your voice, your reference</div><h1>A listening review</h1><p>Listen, compare, and write what you actually said. App transcripts and engine outputs are unreviewed suggestions. Only your explicit answers and choices become review evidence.</p></div><div class="progress"><strong id="progress-text">Loading…</strong><progress id="progress" value="0" max="40" aria-label="Reviewed answers"></progress><span class="small">Answers saved on this computer</span></div></header>
<main><aside><label class="small" for="filter">Show clips</label><select id="filter"><option value="all">All clips</option><option value="pending">Needs an answer</option><option value="done">Reviewed answers</option><option value="disagreement">Engine disagreements</option></select><nav id="clip-nav" aria-label="Review clips"></nav><p class="small">You can leave a clip unfinished. Nothing is prefilled or sent to the cloud.</p><a href="/api/export" download="reviews.json">Download saved JSON</a></aside>
<article id="review" hidden><div class="cliphead"><h2 id="clip-title"></h2><span class="pill" id="review-state">Awaiting your review</span></div><div class="reasons" id="reasons"></div><audio id="audio" controls preload="metadata"></audio><div class="columns"><section class="baseline"><div class="label">Original app transcript · unreviewed</div><p class="transcript" id="original"></p></section><section><div class="label">Saved outputs / app baselines</div><div id="variants"></div></section></div>
<section class="answer"><label for="actual-said">What I actually said</label><p class="small">Enter the words you hear, including the intended spelling of identifiers. Save a reviewed answer only after listening. A draft stays outside gold scoring.</p><textarea id="actual-said" autocomplete="off" spellcheck="false" aria-describedby="answer-help"></textarea><span id="answer-help" class="small">This field starts blank. Accept/reject choices are stored separately from your answer.</span><details><summary>Optional review notes</summary><textarea id="notes" aria-label="Review notes"></textarea></details><div class="savebar"><button class="primary" id="save-answer">Save reviewed answer</button><button id="save-draft">Save draft</button><span class="small" id="dirty"></span></div></section><footer><button id="previous">← Previous clip</button><button id="next">Next clip →</button></footer></article>
</main><div id="status" class="status" role="status" aria-live="polite" style="max-width:1208px;margin:12px auto;padding:0 24px">Starting local review…</div>
<script>
'use strict';
let pack, state, index=0, dirty=false, busy=false;
const $=id=>document.getElementById(id);
const current=()=>pack.clips[index];
const reviewed=id=>Boolean(state.reviews[id]?.completed && state.reviews[id]?.actual_said?.trim());
function status(message,error=false){$('status').textContent=message;$('status').classList.toggle('error',error)}
function setDirty(value){dirty=value;$('dirty').textContent=value?'Unsaved changes':''}
function selected(clip){const f=$('filter').value;return f==='all'||f==='pending'&&!reviewed(clip.id)||f==='done'&&reviewed(clip.id)||f==='disagreement'&&clip.selection_reasons.includes('engine_disagreement')}
function navigation(){const total=pack.clips.filter(c=>reviewed(c.id)).length;$('progress-text').textContent=`${total} / ${pack.clips.length} reviewed`;$('progress').max=pack.clips.length;$('progress').value=total;const nav=$('clip-nav');nav.replaceChildren();pack.clips.forEach((clip,i)=>{if(!selected(clip))return;const b=document.createElement('button');b.textContent=String(i+1).padStart(2,'0');b.className=(i===index?'current ':'')+(reviewed(clip.id)?'done':'');b.setAttribute('aria-label',`Clip ${i+1}${reviewed(clip.id)?', reviewed':''}`);if(i===index)b.setAttribute('aria-current','step');b.onclick=()=>go(i);nav.append(b)});$('previous').disabled=index===0||busy;$('next').disabled=index===pack.clips.length-1||busy}
function render(){const clip=current(),r=state.reviews[clip.id]||{};$('review').hidden=false;$('clip-title').textContent=`Clip ${String(index+1).padStart(2,'0')}`;$('review-state').textContent=reviewed(clip.id)?'Answer reviewed':'Awaiting your review';$('reasons').textContent=[clip.metadata.source,clip.metadata.split,`${clip.metadata.language} (heuristic)`,...clip.selection_reasons.map(s=>s.replaceAll('_',' '))].join(' · ');$('audio').src='/'+clip.audio;$('original').textContent=clip.original_text;$('actual-said').value=r.actual_said||'';$('notes').value=r.notes||'';renderVariants();setDirty(false);navigation()}
function renderVariants(){
 const clip=current(),r=state.reviews[clip.id]||{},container=$('variants');
 const expanded=container.querySelector('details')?.open||false;container.replaceChildren();
 const engines=clip.variants.filter(v=>v.kind!=='app_baseline'),apps=clip.variants.filter(v=>v.kind==='app_baseline');
 if(!engines.length){const p=document.createElement('p');p.className='small';p.textContent='No saved engine output is available for this clip yet.';container.append(p)}
 function variant(v,target){
  const section=document.createElement('section');section.className='variant';const h=document.createElement('h3');h.textContent=v.label;
  const p=document.createElement('p');p.className='transcript';p.textContent=v.text;const actions=document.createElement('div');actions.className='actions';
  for(const [decision,label] of [['accept','Accept this output'],['reject','Reject this output'],['clear','Clear choice']]){
   const b=document.createElement('button');b.textContent=label;b.className=decision;b.disabled=busy;b.setAttribute('aria-label',`${label}: ${v.label}`);
   if(decision!=='clear')b.setAttribute('aria-pressed',String(r.decisions?.[v.id]===decision));b.onclick=()=>choose(v.id,decision);actions.append(b)
  }
  section.append(h,p,actions);target.append(section)
 }
 for(const v of engines.slice(0,3))variant(v,container);
 if(engines.length>3){const more=document.createElement('details');more.open=expanded;const summary=document.createElement('summary');summary.textContent=`Show ${engines.length-3} more saved engine outputs`;more.append(summary);for(const v of engines.slice(3))variant(v,more);container.append(more)}
 for(const v of apps)variant(v,container)
}
async function request(payload){const response=await fetch('/api/reviews',{method:'POST',headers:{'Content-Type':'application/json','X-Review-Token':pack.csrf_token},body:JSON.stringify({base_revision:state.revision,clip_id:current().id,...payload})});if(!response.ok){if(response.status===409)throw Error('Another tab saved a newer review. Reload this page after copying your unsaved answer.');throw Error('Save failed. Your changes are still here; retry before leaving.')}state=await response.json();status('Saved to local reviews.json.');navigation();renderVariants();$('review-state').textContent=reviewed(current().id)?'Answer reviewed':'Awaiting your review'}
async function perform(fn){if(busy)return false;busy=true;$('save-answer').disabled=true;$('save-draft').disabled=true;renderVariants();navigation();try{await fn();return true}catch(error){status(error.message,true);return false}finally{busy=false;$('save-answer').disabled=false;$('save-draft').disabled=false;renderVariants();navigation()}}
async function save(completed){if(completed&&!$('actual-said').value.trim()){status('Listen and enter an answer before marking it reviewed.',true);$('actual-said').focus();return false}return perform(async()=>{await request({actual_said:$('actual-said').value,notes:$('notes').value,completed});setDirty(false)})}
async function choose(variant_id,decision){await perform(async()=>request({variant_id,decision}))}
async function go(i){if(busy||i===index)return;if(dirty&&!await save(false))return;$('audio').pause();index=i;render();status('Local review ready.')}
$('save-answer').onclick=()=>save(true);$('save-draft').onclick=()=>save(false);$('previous').onclick=()=>go(index-1);$('next').onclick=()=>go(index+1);$('filter').onchange=navigation;for(const field of ['actual-said','notes'])$(field).oninput=()=>setDirty(true);window.addEventListener('beforeunload',event=>{if(dirty||busy){event.preventDefault();event.returnValue=''}});
(async()=>{try{if(location.protocol==='file:')throw Error('Start the local review server and open http://127.0.0.1:8773/ to save answers.');const responses=await Promise.all([fetch('/api/pack'),fetch('/api/reviews')]);if(responses.some(r=>!r.ok))throw Error('Cannot load the local review pack.');[pack,state]=await Promise.all(responses.map(r=>r.json()));if(!pack.clips.length)throw Error('No review clips are available.');render();status('Local review ready. No cloud connection.')}catch(error){status(error.message,true);$('progress-text').textContent='Not connected'}})();
</script></body></html>'''
