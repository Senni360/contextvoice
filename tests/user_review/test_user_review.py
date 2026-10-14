import http.client
import json
import threading
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from contextvoice.data.user_review import (
    ReviewStore,
    RevisionConflict,
    build_pack,
    make_server,
)


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")


@pytest.fixture
def corpus(tmp_path):
    rows = []
    for i in range(4):
        audio = tmp_path / f"clip-{i}.wav"
        with wave.open(str(audio), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(16000)
            handle.writeframes(b"\0\0" * 1600)
        rows.append({"id": f"c{i}", "audio": audio.name, "app_text": "rename use state",
                     "text": "DO NOT USE CURRENT T3 MESSAGE", "source": "synthetic-test",
                     "split": "test", "duration_s": .1})
    manifest = tmp_path / "manifest.jsonl"
    write_jsonl(manifest, rows)
    outputs = tmp_path / "records.jsonl"
    write_jsonl(outputs, [
        {"id": "c2", "arm": "engine-a", "text": "rename useState", "status": "ok"},
        {"id": "c2", "arm": "engine-b", "text": "rename use state", "status": "ok"},
        {"id": "c1", "arm": "engine-a", "text": "rename useState", "status": "ok"},
        {"id": "c0", "arm": "failed", "text": "raw provider error", "status": "error"},
    ])
    return manifest, outputs


@pytest.fixture
def pack(tmp_path, corpus):
    manifest, outputs = corpus
    output = tmp_path / "pack"
    build_pack(manifest, outputs=[outputs], output_dir=output, count=4)
    return output


def test_selection_copies_audio_uses_baseline_and_blank_answers(pack):
    data = json.loads((pack / "pack.json").read_text())
    assert data["clips"][0]["id"] == "c2"
    assert data["clips"][1]["id"] == "c1"
    assert data["clips"][0]["selection_reasons"][:2] == ["engine_disagreement", "changed_from_app"]
    assert all(clip["original_text"] == "rename use state" for clip in data["clips"])
    assert all((pack / clip["audio"]).is_file() for clip in data["clips"])
    assert all(clip["metadata"]["label_kind"] == "app_baseline_unreviewed" for clip in data["clips"])
    assert data["clips"][-2]["metadata"]["engine_output_count"] == 0
    store = ReviewStore(pack)
    assert store.read()["reviews"] == {}
    assert store.read()["events"] == []


def test_durable_drafts_completion_invalidation_and_revision_conflict(pack):
    store = ReviewStore(pack)
    draft = store.update({"clip_id": "c2", "base_revision": 0, "actual_said": "rename useState"})
    assert draft["reviews"]["c2"]["completed"] is False
    assert not any(event["action"] == "complete" for event in draft["events"])
    with pytest.raises(RevisionConflict):
        store.update({"clip_id": "c2", "base_revision": 0, "completed": True})
    done = store.update({"clip_id": "c2", "base_revision": 1, "completed": True})
    assert done["reviews"]["c2"]["completed"]
    assert ReviewStore(pack).read() == done
    edited = store.update({"clip_id": "c2", "base_revision": 2, "actual_said": "new answer"})
    assert edited["reviews"]["c2"]["completed"] is False
    assert edited["events"][-1]["action"] == "complete"
    assert edited["events"][-1]["value"] is False


def test_explicit_decision_events_and_clear(pack):
    store = ReviewStore(pack)
    variant = store.clips["c2"]["variants"][0]
    accepted = store.update({"clip_id": "c2", "base_revision": 0, "variant_id": variant["id"], "decision": "accept"})
    event = accepted["events"][-1]
    assert event["action"] == "accept"
    assert event["heard"] == "rename use state"
    assert event["intended"] == variant["text"]
    assert accepted["reviews"]["c2"]["actual_said"] == ""
    assert not accepted["reviews"]["c2"]["completed"]
    repeated = store.update({"clip_id": "c2", "base_revision": 1, "variant_id": variant["id"], "decision": "accept"})
    assert repeated == accepted  # idempotent re-click
    rejected = store.update({"clip_id": "c2", "base_revision": 1, "variant_id": variant["id"], "decision": "reject"})
    assert rejected["reviews"]["c2"]["decisions"][variant["id"]] == "reject"
    cleared = store.update({"clip_id": "c2", "base_revision": 2, "variant_id": variant["id"], "decision": "clear"})
    assert cleared["reviews"]["c2"]["decisions"] == {}
    assert [e["action"] for e in cleared["events"]] == ["accept", "reject", "clear"]


def test_completion_timestamp_is_explicit_and_changes_with_answer(pack):
    store = ReviewStore(pack)
    done = store.update({"clip_id": "c2", "base_revision": 0, "actual_said": "answer", "completed": True})
    timestamp = done["reviews"]["c2"]["completed_at"]
    assert timestamp
    new = store.update({"clip_id": "c2", "base_revision": 1, "actual_said": "new answer", "completed": True})
    assert new["reviews"]["c2"]["completed_at"] >= timestamp
    assert new["events"][-1]["action"] == "complete"


def test_language_raw_post_and_five_provisional_controls(tmp_path, corpus):
    template = json.loads(corpus[0].read_text().splitlines()[0])
    rows = []
    for i in range(45):
        audio = tmp_path / f"unique-{i}.wav"
        audio.write_bytes((tmp_path / template["audio"]).read_bytes())
        raw = "rename useState in React API" if i < 35 else "the sun is warm and it is nice"
        if i == 0:
            raw = "ik wil dit niet maar het moet met Python"
        rows.append({**template, "id": f"item-{i:02}", "audio": audio.name, "app_text": "ignored",
                     "transcription_text": raw, "post_processed_text": "Current app output",
                     "duration_s": 10,
                     "label_kind": "silver" if i % 2 else "pending_silver"})
    write_jsonl(corpus[0], rows)
    result = build_pack(corpus[0], output_dir=tmp_path / "forty", count=40)
    pack = json.loads((tmp_path / "forty" / "pack.json").read_text())
    assert result["easy_controls_provisional"] == 5
    assert result["clips_with_post_processed_baseline"] == 40
    dutch = next(clip for clip in pack["clips"] if clip["id"] == "item-00")
    assert dutch["metadata"]["language"] == "nl"
    assert dutch["original_text"] == rows[0]["transcription_text"]
    assert dutch["variants"][-1]["id"] == "v-app-post"
    assert sum("easy_control_provisional" in clip["selection_reasons"] for clip in pack["clips"]) == 5


def test_memory_context_only_explicit_known_scope(tmp_path, corpus):
    rows = [json.loads(line) for line in corpus[0].read_text().splitlines()]
    rows[0]["memory_context"] = {"project": "project-a", "thread": "thread-a", "untrusted": "ignore"}
    rows[1]["repo"] = "D:/synthetic/repo"
    write_jsonl(corpus[0], rows)
    build_pack(corpus[0], output_dir=tmp_path / "scoped", count=4)
    clips = {clip["id"]: clip for clip in ReviewStore(tmp_path / "scoped").pack["clips"]}
    assert clips["c0"]["metadata"]["memory_context"] == {"project": "project-a", "thread": "thread-a"}
    assert clips["c1"]["metadata"]["memory_context"] == {"repo": "D:/synthetic/repo"}
    assert clips["c2"]["metadata"]["memory_context"] == {}
    assert clips["c2"]["metadata"]["memory_scope"] == "global"


def test_app_records_do_not_count_as_engine_disagreement(tmp_path, corpus):
    rows = [json.loads(line) for line in corpus[1].read_text().splitlines()]
    rows.extend([{"id": "c0", "arm": "app-original", "engine_family": "app", "text": "raw app"},
                 {"id": "c0", "arm": "app-post-processed", "engine_family": "app", "text": "changed app"}])
    write_jsonl(corpus[1], rows)
    result = build_pack(corpus[0], outputs=[corpus[1]], output_dir=tmp_path / "app-records", count=4)
    assert result["disagreement_clips"] == 1
    c0 = next(c for c in ReviewStore(tmp_path / "app-records").pack["clips"] if c["id"] == "c0")
    assert c0["metadata"]["engine_output_count"] == 0
    assert len(c0["variants"]) == 1


def test_app_derived_correction_path_included_but_not_intent_predictions(tmp_path, corpus):
    rows = [{"id": "c0", "arm": "gate-app", "engine_family": "app", "text": "rename useState", "gate": {}},
            {"id": "c0", "arm": "agent-intent", "text": "useState", "output_kind": "agent_identifiers"}]
    write_jsonl(corpus[1], rows)
    result = build_pack(corpus[0], outputs=[corpus[1]], output_dir=tmp_path / "derived", count=4)
    assert result["clips_with_outputs"] == 1
    assert result["clips_with_asr_outputs"] == 0
    c0 = next(c for c in ReviewStore(tmp_path / "derived").pack["clips"] if c["id"] == "c0")
    assert c0["variants"][0]["kind"] == "correction_path"
    assert len(c0["variants"]) == 2


def test_selection_independent_of_silver_confidence(tmp_path, corpus):
    before = build_pack(corpus[0], outputs=[corpus[1]], output_dir=tmp_path / "before", count=4)
    rows = [json.loads(line) for line in corpus[0].read_text().splitlines()]
    for i, row in enumerate(rows):
        row.update({"silver_confidence": 1 if i % 2 else 0, "label_tier": "silver", "reference_text": "do not use"})
    write_jsonl(corpus[0], rows)
    after = build_pack(corpus[0], outputs=[corpus[1]], output_dir=tmp_path / "after", count=4)
    assert before["pack_id"] == after["pack_id"]


def test_builder_refused_while_pack_is_served(server, pack, corpus):
    with pytest.raises(ValueError, match="already owns"):
        build_pack(corpus[0], output_dir=pack, count=4)


@pytest.mark.parametrize("changes", [
    {"completed": True}, {"completed": "true"}, {"actual_said": 3},
    {"decision": "accept", "variant_id": "unknown"}, {"clip_id": "unknown"},
    {"base_revision": True}, {"variant_id": "alone"}, {"secret": "unexpected"},
])
def test_invalid_updates_do_not_modify_disk(pack, changes):
    store = ReviewStore(pack)
    before = store.path.read_bytes()
    with pytest.raises(ValueError):
        store.update({"clip_id": "c2", "base_revision": 0, **changes})
    assert store.path.read_bytes() == before


def test_concurrent_revision_prevents_lost_updates(pack):
    store = ReviewStore(pack)
    def update(i):
        try:
            store.update({"clip_id": "c2", "base_revision": 0, "actual_said": f"answer {i}"})
            return True
        except RevisionConflict:
            return False
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(update, range(4))) == 1
    assert store.read()["revision"] == 1


def test_reviewed_pack_cannot_be_regenerated(pack, corpus):
    ReviewStore(pack).update({"clip_id": "c2", "base_revision": 0, "actual_said": "answer", "completed": True})
    before = (pack / "pack.json").read_bytes()
    with pytest.raises(ValueError, match="frozen"):
        build_pack(corpus[0], outputs=[corpus[1]], output_dir=pack, count=4)
    assert (pack / "pack.json").read_bytes() == before


def test_private_path_boundary(tmp_path, corpus):
    with pytest.raises(ValueError, match="D:/contextvoice-data"):
        build_pack(corpus[0], output_dir=Path("C:/unapproved-review"), count=4)


def test_reference_only_corpus_refused(tmp_path, corpus):
    rows = [json.loads(line) for line in corpus[0].read_text().splitlines()]
    for row in rows:
        del row["app_text"]
    write_jsonl(corpus[0], rows)
    with pytest.raises(ValueError, match="explicit original"):
        build_pack(corpus[0], output_dir=tmp_path / "pack", count=4)


@pytest.fixture
def server(pack):
    server = make_server(pack, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join(timeout=2)


def request(server, method, route, value=None, headers=None):
    connection = http.client.HTTPConnection(*server.server_address)
    connection.request(method, route, body=json.dumps(value) if value is not None else None, headers=headers or {})
    response = connection.getresponse()
    body = response.read()
    result = (response.status, dict(response.getheaders()), body)
    connection.close()
    return result


def test_loopback_host_origin_token_and_persistence(server, pack):
    assert server.server_address[0] == "127.0.0.1"
    status, headers, body = request(server, "GET", "/api/pack")
    assert status == 200 and headers["Cache-Control"] == "no-store"
    payload = json.loads(body)
    assert request(server, "GET", "/api/pack", headers={"Host": "evil.example"})[0] == 403
    value = {"clip_id": "c2", "base_revision": 0, "actual_said": "rename useState", "completed": True}
    host = f"127.0.0.1:{server.server_address[1]}"
    secure = {"Content-Type": "application/json", "Origin": "http://" + host, "X-Review-Token": payload["csrf_token"]}
    assert request(server, "POST", "/api/reviews", value)[0] == 403
    assert request(server, "POST", "/api/reviews", value, {**secure, "Origin": "https://evil.example"})[0] == 403
    assert request(server, "POST", "/api/reviews", value, {**secure, "X-Review-Token": "wrong"})[0] == 403
    assert request(server, "POST", "/api/reviews", value, secure)[0] == 200
    assert request(server, "POST", "/api/reviews", value, secure)[0] == 409
    state = json.loads(request(server, "GET", "/api/export")[2])
    assert state == ReviewStore(pack).read()
    assert state["reviews"]["c2"]["completed"]


def test_audio_allowlist_ranges_no_filesystem_exposure(server, pack):
    audio = ReviewStore(pack).pack["clips"][0]["audio"]
    content = (pack / audio).read_bytes()
    status, headers, body = request(server, "GET", "/" + audio, headers={"Range": "bytes=5-20"})
    assert status == 206 and body == content[5:21]
    assert headers["Content-Range"] == f"bytes 5-20/{len(content)}"
    assert request(server, "GET", "/" + audio, headers={"Range": "bytes=-12"})[2] == content[-12:]
    assert request(server, "GET", "/" + audio, headers={"Range": "bytes=999999-"})[0] == 416
    for path in ("/reviews.json", "/pack.json", "/media/../reviews.json", "/media/%2e%2e/reviews.json", "/.env"):
        assert request(server, "GET", path)[0] == 404


def test_second_server_for_same_pack_refused(server, pack):
    with pytest.raises(ValueError, match="already owns"):
        make_server(pack, port=0)


def test_html_renders_text_as_text_and_no_external_calls(server):
    status, headers, body = request(server, "GET", "/")
    html = body.decode()
    assert status == 200
    assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
    assert ".innerHTML" not in html
    assert "textContent=v.text" in html
    assert "fetch('/api/reviews'" in html
    assert 'autocomplete="off"' in html
    assert '<textarea id="actual-said"' in html
    assert 'cdn.' not in html
