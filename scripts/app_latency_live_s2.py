"""CPU-only original-T3/background/RAM/session latency; persist counts only.

Never call a model, copy a DB, or print exception/payload contents. The injected
empty ASR measures HTTP overhead on generated silence, not speech recognition.
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import os
import socket
import threading
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from contextvoice.app.context_session import ContextSessionStore
from contextvoice.app.pipeline import ComponentUnavailable, Pipeline, PipelineOptions
from contextvoice.app.server import LiveT3Context, PreparedT3Context, create_app
from contextvoice.app.worker import PipelineWorker
from contextvoice.context.t3 import T3ContextProvider
from contextvoice.types import Transcript


def distribution(values):
    return {
        "n": len(values),
        **(
            {
                "p50_ms": round(float(np.percentile(values, 50)), 4),
                "p95_ms": round(float(np.percentile(values, 95)), 4),
                "max_ms": round(max(values), 4),
                "under_50ms_count": sum(value < 50 for value in values),
            }
            if values
            else {}
        ),
    }


def wait_for(predicate, timeout=20):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.002)
    raise RuntimeError("Benchmark readiness deadline exceeded")


class EmptyASR:
    name = "synthetic-empty-no-model"

    def __init__(self):
        self.calls = 0

    def transcribe(self, audio, ctx=None):
        self.calls += 1
        return Transcript("", engine=self.name)


def make_pipeline(*, repo_context=True):
    return Pipeline(
        EmptyASR(),
        options=PipelineOptions(device="cpu", fusion="none"),
        use_gpu_lock=False,
        auto_context=repo_context,
    )


class Audit:
    """Record numbers, never SQL, source paths, selected IDs or content."""

    def __init__(self):
        self.lock = threading.Lock()
        self.rows = []
        self.connects = 0
        self.foreground_connects = 0
        self.copy_attempts = 0
        self.last = None  # Private snapshot retained in RAM only.
        self.hold = threading.Event()
        self.entered = threading.Event()
        self.release = threading.Event()

    def factory(self, *, root=None, thread_id=None):
        audit = self

        class MeasuredProvider(T3ContextProvider):
            def _copy(self, source):
                with audit.lock:
                    audit.copy_attempts += 1
                raise AssertionError("DB copies prohibited in live benchmark")

            def _connect(self, target):
                with audit.lock:
                    audit.connects += 1
                    audit.foreground_connects += (
                        threading.current_thread().name != "contextvoice-context"
                    )
                db = super()._connect(target)
                self.select_count = 0

                def trace(statement):
                    # Do not retain statement: expanded SQL can contain private IDs.
                    self.select_count += statement.lstrip().upper().startswith("SELECT ")

                db.set_trace_callback(trace)
                return db

            def snapshot(self, **kwargs):
                started = time.perf_counter()
                result = super().snapshot(**kwargs)
                row = {
                    "wall_ms": (time.perf_counter() - started) * 1000,
                    **result.timings,
                    "ready": result.thread_id is not None,
                    "select_count": getattr(self, "select_count", 0),
                    "term_count": len(result.context.terms),
                    "message_count": len(result.messages),
                    "message_chars": sum(len(message.text) for message in result.messages),
                    "touched_file_count": len(result.touched_files),
                    "background": threading.current_thread().name == "contextvoice-context",
                    "warnings": list(result.warnings),
                }
                with audit.lock:
                    audit.rows.append(row)
                    if result.thread_id is not None:
                        audit.last = result
                if audit.hold.is_set():
                    audit.entered.set()
                    audit.release.wait(20)
                return result

        return MeasuredProvider(
            root=root, thread_id=thread_id, source_mode="readonly", busy_timeout_ms=25
        )


def timed_fetch(fetch, samples):
    values = []
    failures = 0
    for _ in range(samples):
        started = time.perf_counter()
        try:
            fetch()
        except ComponentUnavailable:
            failures += 1
        values.append((time.perf_counter() - started) * 1000)
    return {**distribution(values), "unavailable_count": failures}


def payload(snapshot, *, updated=False):
    messages = [{"role": message.role, "text": message.text} for message in snapshot.messages]
    if updated:
        # A bounded real-chat update, without inventing a speech or UI-selection claim.
        messages = messages[-1:]
    return {
        "thread_id": snapshot.thread_id,
        "project_path": snapshot.project_path,
        "messages": messages,
        "touched_files": snapshot.touched_files,
    }


def session_measure(first, second, samples):
    clock_offset = [0.0]
    store = ContextSessionStore(clock=lambda: time.monotonic() + clock_offset[0])
    try:
        one, two = payload(first), payload(second)
        values = []
        for _ in range(samples):
            started = time.perf_counter()
            selected = store.register(one)
            values.append((time.perf_counter() - started) * 1000)
        a = selected["context_session_id"]
        b = store.register(two)["context_session_id"]
        expected_a, _ = store.get(a)
        expected_b, _ = store.get(b)
        updated = store.register(payload(first, updated=True))["context_session_id"]
        got_a, meta_a = store.get(a)
        got_b, meta_b = store.get(b)
        updated_bundle, updated_meta = store.get(updated)
        detached, _ = store.get(a)
        detached.terms.clear()
        detached.snippets.clear()
        detached.summary = ""
        after, _ = store.get(a)
        result = {
            "register": distribution(values),
            "get": timed_fetch(lambda: store.get(a), samples),
            "missing_get": timed_fetch(lambda: store.get("missing"), samples),
            "detached": after == expected_a,
            "selection_update_isolated": (
                first.thread_id != second.thread_id
                and got_a == expected_a
                and got_b == expected_b
                and meta_a["thread_id"] == first.thread_id
                and meta_b["thread_id"] == second.thread_id
                and updated_meta["thread_id"] == first.thread_id
            ),
            "original_term_count": len(expected_a.terms),
            "second_term_count": len(expected_b.terms),
            "updated_term_count": len(updated_bundle.terms),
            "original_message_count": selected["message_count"],
            "updated_message_count": updated_meta["message_count"],
            "selected_ui_verified": False,
        }
        clock_offset[0] = 61
        result["expired_get"] = timed_fetch(lambda: store.get(a), samples)
        return result
    finally:
        store.close()


def second_snapshot(root, first):
    """Bounded selection-metadata read only; no messages/terms printed or saved."""
    provider = T3ContextProvider(root=root)
    try:
        for source in provider._databases():
            db = provider._connect(source.resolve())
            try:
                tables = {
                    row[0]
                    for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
                }
                table = (
                    "orchestration_v2_projection_threads"
                    if "orchestration_v2_projection_threads" in tables
                    else "projection_threads"
                )
                rows = db.execute(
                    f"SELECT thread_id FROM {table} WHERE deleted_at IS NULL "
                    "ORDER BY updated_at DESC LIMIT 32"
                ).fetchall()
            finally:
                db.close()
            for row in rows:
                if row[0] == first.thread_id:
                    continue
                other = T3ContextProvider(root=root, thread_id=row[0])
                try:
                    snapshot = other.snapshot()
                    if snapshot.thread_id and snapshot.messages:
                        return snapshot
                finally:
                    other.close()
        raise RuntimeError("No second populated thread available")
    finally:
        provider.close()


@contextmanager
def loopback(app):
    import uvicorn

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="critical", access_log=False))
    thread = threading.Thread(target=lambda: server.run(sockets=[sock]), daemon=True)
    thread.start()
    try:
        wait_for(lambda: server.started)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(25)
        sock.close()
        if thread.is_alive():
            raise RuntimeError("Benchmark server did not close")


def http_measure(root, first, samples, repo=None):
    import httpx
    import soundfile as sf

    audit = Audit()
    pipeline = make_pipeline()
    app = create_app(
        pipeline,
        t3_thread=first.thread_id,
        t3_provider_factory=lambda **kw: audit.factory(root=root, **kw),
        t3_context_refresh_interval=60,
    )
    audio = io.BytesIO()
    sf.write(audio, np.zeros(1600, dtype=np.float32), 16000, format="WAV")
    body = audio.getvalue()
    try:
        with (
            loopback(app) as url,
            httpx.Client(base_url=url, timeout=20, trust_env=False) as client,
        ):
            wait_for(lambda: client.get("/health").json()["context_metadata"]["prepared"])
            if repo:
                app.state.prepared_t3_context.request(app.state.prepared_t3_context.key(repo=repo))
                wait_for(
                    lambda: app.state.prepared_t3_context.status(
                        app.state.prepared_t3_context.key(repo=repo)
                    )["prepared"]
                )
            groups = {}
            for mode in ("prepared", "session"):
                walls, contexts, registrations, statuses = [], [], [], {}
                for _ in range(samples):
                    query = ""
                    if mode == "prepared" and repo:
                        from urllib.parse import urlencode

                        query = "?" + urlencode({"repo": str(repo)})
                    if mode == "session":
                        started = time.perf_counter()
                        registered = client.post("/context/session", json=payload(first))
                        registrations.append((time.perf_counter() - started) * 1000)
                        if registered.status_code != 201:
                            raise RuntimeError("Session registration unavailable")
                        query = "?context_session=" + registered.json()["context_session_id"]
                    started = time.perf_counter()
                    response = client.post(
                        "/transcribe" + query, content=body, headers={"Content-Type": "audio/wav"}
                    )
                    walls.append((time.perf_counter() - started) * 1000)
                    statuses[str(response.status_code)] = (
                        statuses.get(str(response.status_code), 0) + 1
                    )
                    if response.status_code == 200:
                        result = response.json()
                        contexts.append(result["context_metadata"]["consume_ms"])
                        if result["context"] != {"terms": [], "snippets": [], "summary": ""}:
                            raise RuntimeError("Response exposes context")
                groups[mode] = {
                    "request": distribution(walls),
                    "consume": distribution(contexts),
                    "register_http": distribution(registrations),
                    "statuses": statuses,
                }
            cache = app.state.prepared_t3_context
            audit.hold.set()
            cache.request(cache.key(), refresh=True)
            wait_for(audit.entered.is_set)
            cache.max_age = 0.001
            time.sleep(0.02)
            for state, query in (
                ("missing_session", "?context_session=missing"),
                ("stale_prepared", ""),
                ("missing_prepared", "?t3_thread=latency-missing-selection"),
            ):
                before = pipeline.asr.calls
                walls, statuses = [], {}
                for _ in range(samples):
                    started = time.perf_counter()
                    response = client.post(
                        "/transcribe" + query,
                        content=body,
                        headers={"Content-Type": "audio/wav"},
                    )
                    walls.append((time.perf_counter() - started) * 1000)
                    code = str(response.status_code)
                    statuses[code] = statuses.get(code, 0) + 1
                groups[state] = {
                    "request": distribution(walls),
                    "statuses": statuses,
                    "asr_calls": pipeline.asr.calls - before,
                }
            audit.release.set()
        groups["foreground_db_connects"] = audit.foreground_connects
        groups["db_copy_attempts"] = audit.copy_attempts
        groups["closed"] = not app.state.prepared_t3_context._thread.is_alive()
        groups["audio_scope"] = (
            "100ms generated silence; empty injected ASR; no speech/model latency"
        )
        return groups
    finally:
        audit.release.set()
        pipeline.close()


def measure(args):
    audit = Audit()
    pipeline = make_pipeline()
    worker = PipelineWorker(pipeline)
    live = LiveT3Context(follow_t3=True, thread_id=args.thread)
    prepared = PreparedT3Context(
        pipeline,
        worker,
        live=live,
        refresh_interval=60,
        provider_factory=lambda **kw: audit.factory(root=args.root, **kw),
    )
    started = time.perf_counter()
    key = prepared.key(repo=args.repo)
    result = {
        "schema_version": 1,
        "measured_utc": datetime.now(UTC).isoformat(),
        "source_mode": "readonly",
        "busy_timeout_ms": 25,
        "immutable": False,
        "ranking": "none",
        "gpu_calls": 0,
        "spend_usd": 0,
        "repo_context": "builtin bounded collection on model-owner CPU worker",
        "explicit_repo_override": args.repo is not None,
    }
    try:
        prepared.start(key)
        wait_for(lambda: prepared.status(key)["prepared"])
        result["initial_ready_ms"] = (time.perf_counter() - started) * 1000
        first = copy.deepcopy(audit.last)
        # Pin subsequent measurements to exactly the selected real thread.
        key = prepared.key(thread=first.thread_id, repo=args.repo)
        prepared.request(key)
        wait_for(lambda: prepared.status(key)["prepared"])
        preparation_values = [prepared.status(key)["refresh_ms"]]
        for _ in range(args.refreshes):
            with audit.lock:
                count = len(audit.rows)
            prepared.request(key, refresh=True)
            wait_for(
                lambda count=count: (
                    len(audit.rows) > count and not prepared.status(key)["preparing"]
                )
            )
            preparation_values.append(prepared.status(key)["refresh_ms"])
        result["forced_full_background_preparation"] = distribution(preparation_values)
        result["hotkey_fetch"] = timed_fetch(lambda: prepared.consume(key), args.samples)
        count = len(audit.rows)
        prepared.request(key, refresh=True)
        result["fetch_overlapping_refresh"] = timed_fetch(
            lambda: prepared.consume(key), args.samples
        )
        result["overlapping_refresh_completions"] = len(audit.rows) - count
        expected, _ = prepared.consume(key)
        detached, _ = prepared.consume(key)
        detached.terms.clear()
        detached.snippets.clear()
        detached.summary = ""
        after, _ = prepared.consume(key)
        result["detached"] = after == expected
        result["prepared_term_count"] = len(expected.terms)
        result["prepared_snippet_count"] = len(expected.snippets)
        # Hold publication AFTER an actual readonly refresh to emulate a stalled job.
        audit.hold.set()
        prepared.request(key, refresh=True)
        wait_for(audit.entered.is_set)
        result["fetch_during_held_refresh"] = timed_fetch(
            lambda: prepared.consume(key), args.samples
        )
        # Expire an actual captured bundle by its configured age; no fake payload.
        prepared.max_age = 0.001
        time.sleep(0.005)
        result["stale_fetch"] = timed_fetch(lambda: prepared.consume(key), args.samples)
        result["stale_status"] = prepared.status(key)["status"]
        missing = prepared.key(thread="latency-missing-selection")
        result["missing_fetch"] = timed_fetch(lambda: prepared.consume(missing), args.samples)
        result["missing_status"] = prepared.status(missing)["status"]
        audit.release.set()
    finally:
        audit.release.set()
        prepared.close()
        worker.close()
        live.close()
    result["background_snapshots"] = audit.rows
    result["background_wall"] = distribution([row["wall_ms"] for row in audit.rows if row["ready"]])
    result["background_read"] = distribution([row["read_ms"] for row in audit.rows if row["ready"]])
    result["foreground_db_connects"] = audit.foreground_connects
    result["db_copy_attempts"] = audit.copy_attempts
    result["closed"] = not prepared._thread.is_alive()
    second = second_snapshot(args.root, first)
    result["sessions"] = session_measure(first, second, args.samples)
    result["http"] = http_measure(args.root, first, args.http_samples, repo=args.repo)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / ".t3")
    parser.add_argument("--thread")
    parser.add_argument("--repo", type=Path, help="Explicit bounded repository context override")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--refreshes", type=int, default=40)
    parser.add_argument("--http-samples", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = Path(os.environ.get("CONTEXTVOICE_DATA", r"D:\contextvoice-data")).resolve()
    if not args.output.resolve().is_relative_to(data):
        parser.error("Output must be under the data root")
    if any(value <= 0 for value in (args.samples, args.refreshes, args.http_samples)):
        parser.error("Sample counts must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = measure(args)
    except Exception as exc:  # noqa: BLE001 - suppress potentially private exceptions
        # Never emit exceptions that might embed private text or credentials.
        result = {"outcome": "failed", "exception_type": type(exc).__name__}
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps({key: value for key, value in result.items() if key != "background_snapshots"})
    )
    return 1 if result.get("outcome") == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
