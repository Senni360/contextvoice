import importlib.util
import json
from datetime import datetime
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("uservoice_validate", Path(__file__).parents[2]/"scripts"/"uservoice_validate.py")
v = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(v)


def jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


def test_app_raw_and_post_are_separate_unchecked_labels(tmp_path):
    manifest = jsonl(tmp_path/"real.jsonl", [dict(id="a", audio="clip.wav", app_raw="raw", app_post="post")])
    item = v.load_items(manifest)[0]
    assert item["labels"] == {"app_raw_unchecked":"raw", "app_post_unchecked":"post"}
    assert item["audio"] == str((tmp_path/"clip.wav").resolve())
    assert item["label_provenance"] == "unchecked_app_output"


def test_clone_pool_join_and_pair_id(tmp_path):
    pool = jsonl(tmp_path/"texts.jsonl", [dict(id="t", text="useState", spoken="use state", target_terms=["useState"], split="test")])
    clones = jsonl(tmp_path/"clones.jsonl", [dict(id="c", text_id="t", paired_real_id="r", audio="c.wav", condition="xtts")])
    item = v.load_items(tmp_path/"none", clones, pool)[0]
    assert item["labels"] == {"synthetic_intended_written":"useState", "synthetic_intended_spoken":"use state"}
    assert item["paired_real_id"] == "r"
    assert item["targets"] == ["useState"]
    assert item["split"] == "test"


def test_duplicate_ids_fail(tmp_path):
    row = dict(id="a", audio="a.wav", text="hello")
    with pytest.raises(ValueError, match="duplicate"):
        v.load_items(jsonl(tmp_path/"a.jsonl", [row,row]))


def test_word_alignment_counts_and_empty_reference():
    score = v.score("one two three", "one too four extra")
    assert score["word_errors"] == 3
    assert score["substitutions"] == 2
    assert score["insertions"] == 1
    assert v.score("", "inserted words")["word_errors"] == 2
    assert v.score("hello world", "hello")["deletions"] == 1


def test_terms_form_categories_and_explicit_traps():
    score = v.score("change useState and Claude", "change use state and cloud then Gemini", ["useState","Claude","absent"], ["Gemini","Claude"], {"Claude":["cloud"]})
    assert score["target_count"] == 2
    assert score["excluded_target_count"] == 1
    assert score["term_categories"] == {"format_only":1,"spoken_form":1}
    assert score["trap_count"] == 1
    assert score["false_trap_count"] == 1
    assert v.score("useState", "usestate", ["useState"])["term_categories"] == {"case_only":1}
    assert not v.compact_contains("reuse stateful", "useState")


def test_priority_fails_closed_and_horizon_overlap(tmp_path):
    p = tmp_path/"priority.md"
    now = datetime.fromisoformat("2026-10-14T19:00:00+02:00")
    assert not v.priority_allows(p,now)
    p.write_text("No lead priority window is currently reserved.")
    assert v.priority_allows(p,now,450)
    p.write_text("Reserved 19:05–19:15 CEST", encoding="utf-8")
    assert v.priority_allows(p,now,60)
    assert not v.priority_allows(p,now,450)
    assert not v.priority_allows(p,now.replace(minute=10))
    p.write_text("Lead priority is reserved soon; details pending")
    assert not v.priority_allows(p,now)


def test_structured_priority_window(tmp_path):
    p = tmp_path/"priority.md"
    p.write_text('```json\n{"windows":[{"start":"2026-10-15T19:00:00+02:00","end":"2026-10-15T19:10:00+02:00"}]}\n```')
    assert v.priority_allows(p,datetime.fromisoformat("2026-10-14T19:05:00+02:00"))
    assert not v.priority_allows(p,datetime.fromisoformat("2026-10-15T19:05:00+02:00"))


def test_turbo_cannot_be_claimed_as_full_v3(tmp_path):
    (tmp_path/"model.bin").write_bytes(b"fixture")
    v.write_json(tmp_path/"baseline-model.json",dict(repo_id="mobiuslabsgmbh/faster-whisper-large-v3-turbo",revision="pinned"))
    v.validate_model(tmp_path,"large-v3-turbo")
    with pytest.raises(ValueError, match="large-v3 cache"):
        v.validate_model(tmp_path,"large-v3")


def test_aggregate_failure_denominators_pairs_and_stale_invalidation(tmp_path):
    real = jsonl(tmp_path/"real.jsonl", [dict(id="r", audio="r.wav", app_raw="hello world"),dict(id="failed",audio="f.wav",app_raw="three more words")])
    clones = jsonl(tmp_path/"clone.jsonl", [dict(id="c",audio="c.wav",paired_real_id="r",text="hello world")])
    items = v.load_items(real,clones)
    records = []
    for item in items:
        hyp = "hello world" if item["kind"] == "cloned" else "hello"
        record = {**item,"engine":{},"fingerprint":v.fingerprint(item,{}),"status":"ok","hypothesis":hyp,"latency_ms":10,
                  "scores":{label:v.score(ref,hyp) for label,ref in item["labels"].items()}}
        if item["source_id"] == "failed":
            record["status"] = "error"
        records.append(record)
    report = v.aggregate(items,records)
    group = next(g for g in report["groups"] if g["kind"] == "real")
    assert group["eligible_reference_words"] == 5
    assert group["reference_words"] == 2
    assert group["missing_or_failed_clips"] == 1
    assert report["paired"][0]["real_errors"] == 1
    assert report["paired"][0]["clone_errors"] == 0
    assert report["paired"][0]["normalized_text_matches"]
    items[0]["labels"]["app_raw_unchecked"] = "changed reference"
    assert not v.aggregate(items,records)["paired"]


def test_recheck_priority_after_acquiring_lock(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from contextvoice import util
    p = tmp_path/"priority.md"
    p.write_text("No lead priority window is currently reserved.")
    @contextmanager
    def lock(timeout):
        p.write_text("Priority reserved; details pending")
        yield
    monkeypatch.setattr(util,"gpu_lock",lock)
    monkeypatch.setattr(v,"validate_model",lambda *args: None)
    result = v.run_chunk(dict(stop_at="2099-01-01T00:00:00+02:00",chunk_seconds=450,
                              priority=str(p),engine={"model_path":"fixture","model_name":"large-v3"}))
    assert result == {"state":"priority_or_deadline_yield","completed":0}


def test_chunk_unloads_model_before_lock_release_and_records_auto_language(tmp_path, monkeypatch):
    from contextlib import contextmanager
    import sys
    from types import SimpleNamespace
    from contextvoice import util
    p = tmp_path/"priority.md"
    p.write_text("No lead priority window is currently reserved.")
    held = False
    events = []
    @contextmanager
    def lock(timeout):
        nonlocal held
        held = True
        events.append("acquire")
        try:
            yield
        finally:
            events.append("release")
            held = False
    def unload():
        assert held
        events.append("unload")
    class Backend:
        def __init__(self,*args,**kwargs):
            assert held
            self.model = SimpleNamespace(unload_model=unload)
        def transcribe(self,audio,**params):
            assert held and params["language"] is None
            return iter_segments(), SimpleNamespace(language="nl",language_probability=.9)
    def iter_segments():
        yield SimpleNamespace(text="hello world")
    monkeypatch.setattr(util,"gpu_lock",lock)
    monkeypatch.setattr(v,"validate_model",lambda *args: None)
    monkeypatch.setitem(sys.modules,"torch",SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda:events.append("free"))))
    monkeypatch.setitem(sys.modules,"faster_whisper",SimpleNamespace(WhisperModel=Backend))
    monkeypatch.setitem(sys.modules,"faster_whisper.audio",SimpleNamespace(decode_audio=lambda *args,**kw:[0]*16000))
    manifest = jsonl(tmp_path/"real.jsonl",[dict(id="r",audio="r.wav",app_raw="hello world")])
    item = v.load_items(manifest)[0]
    engine = dict(model_path="fixture",model_name="large-v3",compute_type="float16",params={**v.PARAMS,"language":None})
    result = v.run_chunk(dict(stop_at="2099-01-01T00:00:00+02:00",chunk_seconds=450,
                              priority=str(p),engine=engine,items=[item],results=str(tmp_path/"results.jsonl")))
    assert result["completed"] == 1
    assert events == ["acquire","unload","free","release"]
    record = v.read_jsonl(tmp_path/"results.jsonl")[0]
    assert record["detected_language"] == "nl"
    assert record["scores"]["app_raw_unchecked"]["word_errors"] == 0
