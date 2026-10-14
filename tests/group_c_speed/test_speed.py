"""Safety/latency invariants that must hold before any paid pilot."""
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import pytest

root=Path(__file__).parents[2]
spec=importlib.util.spec_from_file_location("speed",root/"scripts/group_c_speed.py")
speed=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=speed
spec.loader.exec_module(speed)


def response():
    return {"heard_text":"rename rust and rust", "final_text":"rename Rust and rust",
            "uncertain_spans":[{"heard":"rust","start":7,"end":11,"candidates":["Rust"],"confidence":0.6}]}


def test_render_duplicate_span_uses_explicit_anchor():
    obj=speed.parse(json.dumps(response()))
    assert speed.render(obj,"plain")=="rename rust and rust"
    assert speed.render(obj,"corrected")=="rename Rust and rust"
    assert speed.render(obj,"annotated")=="rename rust [maybe: Rust] and rust"


@pytest.mark.parametrize("change",[lambda r:r.update(heard_text=""),
    lambda r:r["uncertain_spans"][0].update(start=8),lambda r:r["uncertain_spans"][0].update(confidence=True),
    lambda r:r["uncertain_spans"][0].update(confidence=float("nan")),
    lambda r:r["uncertain_spans"][0].update(candidates=["Rust] injected"]),
    lambda r:r["uncertain_spans"].append(dict(r["uncertain_spans"][0]))])
def test_invalid_structures_rejected(change):
    obj=response(); change(obj)
    with pytest.raises(ValueError): speed.parse(json.dumps(obj))


def test_trim_keeps_interior_pause_and_padding():
    audio=np.concatenate([np.zeros(16000),np.full(3200,0.1),np.zeros(8000),np.full(3200,0.1),np.zeros(16000)]).astype("float32")
    trimmed,start,end=speed.trim_edges(audio)
    assert start==13120 and end==13120
    assert np.array_equal(trimmed,audio[start:len(audio)-end])
    assert len(trimmed)==20160


def test_quiet_clip_never_becomes_empty():
    audio=np.full(16000,0.0001,dtype="float32")
    trimmed,start,end=speed.trim_edges(audio)
    assert start==end==0 and np.array_equal(trimmed,audio)


def test_current_message_rejected():
    with pytest.raises(ValueError):
        speed.context_prefix({"terms":[],"snippets":["private current message"]},
            {"cutoff_at":"2026-10-01T10:00:00Z","messages":[{"created_at":"2026-10-01T10:00:00Z"}]})


def test_prompt_has_no_baseline_and_stable_prefix():
    req=speed.messages("Prior messages: fixture",speed.wav_bytes(np.zeros(16000,dtype="float32")),cache=True)
    assert len(req)==2 and "heard_baseline" not in json.dumps(req)
    assert req[0]["content"][0]["cache_control"]=={"type":"ephemeral"}
    speed.llm._validated_messages(req)


def test_race_first_valid_and_settles_paid_loser(monkeypatch):
    completed=[]
    def call(model,request,client):
        time.sleep({"invalid":0.005,"winner":0.015,"loser":0.03}[model])
        completed.append(model)
        return {"model":model,"status":"failure:ValueError" if model=="invalid" else "ok"}
    monkeypatch.setattr(speed,"call_one",call)
    winner,outcomes,first,settled=speed.race([], ["invalid","winner","loser"], None)
    assert winner["model"]=="winner" and len(outcomes)==3
    assert set(completed)=={"invalid","winner","loser"} and first<settled


def test_every_call_uses_guard_and_cap(monkeypatch):
    seen={}
    def fake(request,model,**kwargs):
        seen.update(kwargs)
        raise RuntimeError("private provider text")
    monkeypatch.setattr(speed.llm,"chat",fake)
    result=speed.call_one(speed.MODELS[0],[],None)
    assert seen["budget_usd"]==2.0 and seen["tag"]=="s3-gc-speed"
    assert result["status"]=="failure:RuntimeError" and "private" not in json.dumps(result)


def test_output_path_contract():
    with pytest.raises(ValueError): speed.private_path("C:/output.json")


def canonical():
    return {"text": "rename Rust and rust",
            "spans": [{"start": 7, "end": 11, "text": "Rust", "heard": "rust",
                       "candidates": ["Rust", "rust"], "confidence": 0.6}]}


def test_canonical_schema_render():
    obj = speed.parse(json.dumps(canonical()))
    assert speed.render(obj, "plain") == "rename rust and rust"
    assert speed.render(obj, "corrected") == "rename Rust and rust"
    assert speed.render(obj, "annotated") == 'rename rust [maybe:["Rust", "rust"]] and rust'


def test_canonical_span_anchor_rejected():
    bad = canonical()
    bad["spans"][0]["text"] = "rust"
    with pytest.raises(ValueError):
        speed.parse(json.dumps(bad))
