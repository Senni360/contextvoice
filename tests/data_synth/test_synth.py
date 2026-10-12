from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from contextvoice.data.synth import build_dataset, generate_requests, validate_dataset
from contextvoice.data.synth_assets import json_write
from contextvoice.data.synth_audio import augment, recipe
from contextvoice.data.synth_context import collect_standin, context_dict, normalize_request, spoken_form


@pytest.mark.parametrize("written,spoken", [
    ("useState", "use state"), ("AuthProvider.tsx", "auth provider dot t s x"),
    ("HTTPServer", "h t t p server"), ("get_user_id", "get user id"),
    ("BaseModel", "base model"), ("model2Config", "model2 config"),
])
def test_spoken_forms(written, spoken):
    assert spoken_form(written) == spoken


@pytest.fixture
def context():
    return {"summary": "Example", "snippets": [], "terms": [
        {"text": "useState", "spoken_forms": ["use state"], "weight": 1,
         "kind": "identifier", "source": "repo:state.ts"},
        {"text": "AuthProvider.tsx", "spoken_forms": ["auth provider dot t s x"], "weight": 1,
         "kind": "file", "source": "repo:AuthProvider.tsx"}]}


def test_normalization_requires_targets_and_verbalizes(context):
    row = normalize_request({"text": "Please update useState inside AuthProvider.tsx for login.",
                             "target_terms": ["useState"]}, context)
    assert row["target_terms"] == ["AuthProvider.tsx", "useState"]
    assert row["spoken"] == "Please update use state inside auth provider dot t s x for login."


def test_inferred_targets_remain_valid_when_more_than_requested():
    names = ["FirstType", "SecondType", "ThirdType", "FourthType", "FifthType"]
    context = {"terms": [{"text": name, "spoken_forms": [spoken_form(name)]} for name in names]}
    row = normalize_request({"text": "Please compare " + " and ".join(names) + " carefully.",
                             "target_terms": names[:1]}, context)
    assert len(row["target_terms"]) == 5
    assert normalize_request(row, context) == row


@pytest.mark.parametrize("target,text", [
    ("invented", "Please update invented with new tests today."),
    ("useState", "Please update useStates with new tests today."),
    ("useState", "Please update Usestate with new tests today."),
])
def test_absent_or_inexact_target_rejected(context, target, text):
    with pytest.raises(ValueError):
        normalize_request({"text": text, "target_terms": [target]}, context)


def test_collector_uses_source_and_ignores_dependencies(tmp_path):
    (tmp_path / "core.py").write_text("class BaseModel:\n    def get_value(self): pass\n")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "bad.py").write_text("class LeakedTerm: pass")
    bundle = context_dict(collect_standin(tmp_path))
    assert {t["text"] for t in bundle["terms"]} == {"core.py", "BaseModel", "get_value"}
    assert all(t["source"] == "repo:core.py" for t in bundle["terms"])
    assert set(bundle) == {"summary", "snippets", "terms"}
    assert all(set(t) == {"text", "spoken_forms", "weight", "kind", "source"}
               for t in bundle["terms"])


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_audio_seeded_mono16k_and_no_clipping(index):
    original = np.sin(np.arange(24000) * .05).astype(np.float32)
    settings = recipe(index, 4)
    result = augment(original, 24000, settings)
    assert result.dtype == np.float32 and result.shape == (16000,)
    assert np.max(np.abs(result)) <= .95001
    assert np.array_equal(result, augment(original, 24000, settings))
    assert np.array_equal(original, np.sin(np.arange(24000) * .05).astype(np.float32))


def test_each_voice_gets_every_condition():
    from collections import defaultdict
    conditions = defaultdict(set)
    for index in range(32):
        settings = recipe(index, 4)
        conditions[settings["voice"]].add(settings["mode"])
    assert len(conditions) == 8
    assert all(len(modes) == 4 for modes in conditions.values())


def test_llm_adapter_rejects_bad_rows_and_uses_tag(monkeypatch, context):
    import contextvoice.llm as llm
    calls = []
    def chat(messages, model, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(model=model, text=json.dumps({"requests": [
            {"text": "Please update invented with new tests today.", "target_terms": ["invented"]},
            {"text": "Please update useState with new tests today.", "target_terms": ["useState"]}]}))
    monkeypatch.setattr(llm, "chat", chat)
    monkeypatch.setattr("contextvoice.data.synth.tagged_spend", lambda: 0)
    result = generate_requests(context, 1)
    assert len(result) == 1 and result[0]["target_terms"] == ["useState"]
    assert calls[0]["tag"] == "data-synth"
    assert calls[0]["budget_usd"] == 5


def test_worker_budget_stops_before_call(monkeypatch, context):
    monkeypatch.setattr("contextvoice.data.synth.tagged_spend", lambda: 4.96)
    monkeypatch.setattr("contextvoice.llm.chat", lambda *a, **kw: pytest.fail("budget bypass"))
    with pytest.raises(RuntimeError, match="budget"):
        generate_requests(context, 1)


def test_builder_and_resume_adapter(tmp_path):
    repos = []
    for name, split in [("alpha", "dev"), ("beta", "test")]:
        repo = tmp_path / "repos" / name
        repo.mkdir(parents=True)
        (repo / "model.py").write_text("class BaseModel: pass")
        repos.append({"name": name, "path": str(repo), "commit": name, "split": split})
    json_write(tmp_path / "runs/data-synth/assets.json", {"repos": repos, "tts": {}})
    class TTS:
        calls = 0
        def create(self, text, voice, speed):
            self.calls += 1
            return np.sin(np.arange(2400) * .05).astype(np.float32), 24000
    def requests(context, count, *, existing, model):
        return [{"text": f"Please update BaseModel to handle case {i} correctly.",
                 "target_terms": ["BaseModel"]} for i in range(count)]
    engine = TTS()
    output = tmp_path / "dataset"
    report = build_dataset(tmp_path, output, per_repo=2, tts=engine, request_generator=requests)
    assert report["utterances"] == 4 and report["splits"] == {"dev": 2, "test": 2}
    assert engine.calls == 4
    assert build_dataset(tmp_path, output, per_repo=2, tts=engine, request_generator=requests) == report
    assert engine.calls == 4
    rows = [json.loads(line) for line in (output / "manifest.jsonl").read_text().splitlines()]
    assert set(rows[0]) == {"id", "audio", "text", "spoken", "context_id", "target_terms",
                           "source", "speaker", "split"}
    rows[1]["split"] = "test"
    (output / "fingerprints.json").unlink()  # Test semantic leakage independently of immutable bindings.
    (output / "manifest.jsonl").write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="multiple splits"):
        validate_dataset(output)


def test_cpu_provider_is_explicit(monkeypatch, tmp_path):
    import kokoro_onnx
    import onnxruntime
    from contextvoice.data.synth_audio import KokoroCPU
    captures = {}
    class Session:
        def __init__(self, path, **kwargs):
            captures.update(kwargs)
        def get_providers(self):
            return ["CPUExecutionProvider"]
    monkeypatch.setattr(onnxruntime, "InferenceSession", Session)
    monkeypatch.setattr(kokoro_onnx.Kokoro, "from_session", lambda *args: None)
    assert KokoroCPU(tmp_path).providers == ["CPUExecutionProvider"]
    assert captures["providers"] == ["CPUExecutionProvider"]


def test_resume_after_tts_failure_preserves_completed_clip(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "model.py").write_text("class BaseModel: pass")
    json_write(tmp_path / "runs/data-synth/assets.json", {
        "repos": [{"name": "alpha", "path": str(repo), "commit": "abc", "split": "dev"}],
        "tts": {}})
    class TTS:
        calls = 0
        def create(self, text, voice, speed):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("simulated interruption")
            return np.sin(np.arange(2400) * .05).astype(np.float32), 24000
    def requests(context, count, **kwargs):
        return [{"text": f"Please update BaseModel to handle case {i} correctly.",
                 "target_terms": ["BaseModel"]} for i in range(count)]
    engine = TTS()
    dataset = tmp_path / "dataset"
    with pytest.raises(RuntimeError, match="simulated interruption"):
        build_dataset(tmp_path, dataset, per_repo=2, tts=engine, request_generator=requests)
    first_clip = (dataset / "audio/synth-alpha-0000.wav").read_bytes()
    assert len((dataset / "manifest.jsonl").read_text().splitlines()) == 1
    assert build_dataset(tmp_path, dataset, per_repo=2, tts=engine,
                         request_generator=requests)["utterances"] == 2
    assert engine.calls == 3
    assert (dataset / "audio/synth-alpha-0000.wav").read_bytes() == first_clip
    assert (dataset / "fingerprints.json").is_file()
    assert len((dataset / "bindings.jsonl").read_text().splitlines()) == 2
    (dataset / "contexts/repo-alpha.json").write_text('{}')
    with pytest.raises(ValueError, match="fingerprint changed"):
        validate_dataset(dataset)
