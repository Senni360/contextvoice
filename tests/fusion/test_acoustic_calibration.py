"""Fail-closed cached acoustic selection and reproducible guarded replay."""

import json
import runpy
import wave
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from contextvoice.fusion import FusionConfig
from contextvoice.fusion.calibration import (
    ACOUSTIC_FIELDS,
    acoustic_grid,
    byte_digest,
    load_stage,
    locked_config,
    object_digest,
    require_complete_dev,
    select_trial,
    strict_json,
    timing_eligibility,
)
from contextvoice.types import ContextBundle, Phone, PhoneSeq, Term, Transcript, WordHyp

API = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/fusion_acoustic.py"))


def write_stage(root, stage, audio_sha, result, *, context=None):
    identity = {
        "model": "fixture/snapshots/" + "a" * 40,
        "backend": "torch",
        "implementation": "unit fixture",
        "dependencies": {"fixture": "1"},
    }
    inputs = {
        "schema": 1,
        "stage": stage,
        "identity": identity,
        "audio_sha256": audio_sha,
        "audio_contract": "mono_float32_16000",
        "context": context,
    }
    key = object_digest(inputs)
    path = root / stage / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema": 1,
                "key_inputs": inputs,
                "result": asdict(result),
                "payload_sha256": object_digest(asdict(result)),
            }
        )
    )
    return key, path


def test_only_five_acoustic_knobs_vary_and_defaults_win_ties():
    defaults = asdict(FusionConfig())
    grid = acoustic_grid()
    assert len(grid) == 80
    assert grid[0] == FusionConfig()
    for config in grid:
        assert locked_config(asdict(config)) == config
        assert all(
            asdict(config)[key] == val
            for key, val in defaults.items()
            if key not in ACOUSTIC_FIELDS
        )
    score = {
        "target_hits": 1,
        "negative_false_terms": 0,
        "false_terms": 0,
        "word_errors": 0,
        "negative_inserted_utterances": 0,
    }
    assert {c.min_phone_coverage for c in grid} == {0.5, 0.75, 0.05, 0.15, 0.3}
    assert select_trial([{"summary": score}] * 80, score) == 0


@pytest.mark.parametrize(
    "changes",
    [
        {"mode": "identifier_dictation"},
        {"ambiguous_spoken_forms": ()},
        {"ambiguous_spoken_forms": ("use state",)},
        {"exact_mappings": False},
        {"max_terms": 2},
        {"min_lexical_similarity": 0},
    ],
)
def test_semantic_and_search_policy_cannot_be_unlocked_by_freeze(changes):
    with pytest.raises(ValueError, match="cannot change semantic or search"):
        locked_config(asdict(replace(FusionConfig(), **changes)))


def test_acoustic_objective_penalizes_false_terms_then_wer_and_has_no_phone_fallback():
    base = {
        "target_hits": 1,
        "negative_false_terms": 0,
        "false_terms": 0,
        "word_errors": 3,
        "negative_inserted_utterances": 0,
    }
    risky = dict(base, target_hits=2, false_terms=1)
    assert select_trial([{"summary": risky}], base) is None
    assert select_trial([{"summary": dict(base, word_errors=4)}], base) is None
    safe_gain = dict(base, target_hits=2, word_errors=2)
    risky_gain = dict(base, target_hits=3, false_terms=1)
    assert select_trial([{"summary": risky_gain}, {"summary": safe_gain}], base) == 1
    same_net_gain = dict(base, target_hits=4, false_terms=1, word_errors=1)
    assert select_trial([{"summary": same_net_gain}, {"summary": safe_gain}], base) == 0


@pytest.mark.parametrize("raw", [b'{"a":1,"a":2}', b'{"a":NaN}', b'{"a":Infinity}'])
def test_wire_json_rejects_duplicates_and_nonfinite_values(raw):
    with pytest.raises(ValueError):
        strict_json(raw)


def test_stagecache_checks_payload_identity_audio_context_and_pinned_model(tmp_path):
    phones = PhoneSeq([Phone("k", 0, 0.1, 0.8)], "recorded fixture")
    key, path = write_stage(tmp_path, "phones", "audio", phones)
    result, _, _ = load_stage(tmp_path, "phones", key, "audio")
    assert result == phones
    with pytest.raises(ValueError, match="invalid StageCache"):
        load_stage(tmp_path, "phones", key, "other audio")
    item = json.loads(path.read_text())
    item["result"]["phones"][0]["symbol"] = "g"
    path.write_text(json.dumps(item))
    with pytest.raises(ValueError, match="payload digest"):
        load_stage(tmp_path, "phones", key, "audio")
    key, _ = write_stage(tmp_path, "phones", "audio", phones, context={"truth": "cloud"})
    with pytest.raises(ValueError, match="context"):
        load_stage(tmp_path, "phones", key, "audio")
    key, path = write_stage(tmp_path, "phones", "audio", phones)
    item = json.loads(path.read_text())
    item["key_inputs"]["identity"]["model"] = "unversioned model"
    new_key = object_digest(item["key_inputs"])
    (path.parent / f"{new_key}.json").write_text(json.dumps(item))
    with pytest.raises(ValueError, match="pinned acoustic"):
        load_stage(tmp_path, "phones", new_key, "audio")
    with pytest.raises(ValueError, match="invalid cache key"):
        load_stage(tmp_path, "phones", "../escape", "audio")


def test_native_sparse_ctc_timing_is_not_stretched_to_appear_eligible():
    source = Transcript(
        "auth provider", [WordHyp("auth", 0, 0.5, 0.3), WordHyp("provider", 0.5, 1, 0.3)]
    )
    phones = PhoneSeq([Phone("a", 0.1, 0.12, 0.9), Phone("p", 0.6, 0.62, 0.9)])
    stats = timing_eligibility(source, phones, 1)
    assert stats["valid_word_timing"] and stats["tokens_aligned"] and stats["valid_phone_timing"]
    assert stats["low_confidence_windows"] == 3
    assert stats["phone_supported_windows"] == 0
    bad = timing_eligibility(replace(source, text="different transcript"), phones, 1)
    assert not bad["tokens_aligned"] and bad["timed_windows"] == 0
    assert not timing_eligibility(source, phones, 0.4)["valid_word_timing"]


def test_expanded_coverage_can_recover_nonexact_identifier_without_weakening_alias_guard():
    from contextvoice.fusion.adapters import PhoneticsAdapter

    source = Transcript(
        "off provider", [WordHyp("off", 0, 0.5, 0.3), WordHyp("provider", 0.5, 1, 0.3)], "fixture"
    )
    phones = PhoneSeq(
        [
            Phone("a", 0.1, 0.12, 0.9),
            Phone("b", 0.2, 0.23, 0.9),
            Phone("c", 0.6, 0.62, 0.9),
            Phone("d", 0.7, 0.73, 0.9),
        ],
        "fixture",
    )
    original = asdict(phones)
    config = replace(FusionConfig(), min_phone_coverage=0.05)
    assert timing_eligibility(source, phones, 1)["phone_supported_windows"] == 0
    assert timing_eligibility(source, phones, 1, config)["phone_supported_windows"] > 0
    record = {
        "id": "fixture-positive",
        "transcript": source,
        "phones": phones,
        "condition": "clean",
        "manifest": {"context_id": "p", "text": "AuthProvider", "target_terms": ["AuthProvider"]},
    }
    ctx = {"p": ContextBundle([Term("AuthProvider", ["auth provider"])])}
    adapter = PhoneticsAdapter(
        lambda text: text, lambda observed, target: 0 if target == "auth provider" else 0.4
    )
    full = API["replay"]([record], ctx, config, True, adapter)
    no_phone = API["replay"]([record], ctx, config, False, adapter)
    assert full[0]["text"] == "AuthProvider" and full[0]["acoustic_accepted_spans"] == 1
    assert no_phone[0]["text"] == "off provider"
    assert (
        API["comparisons"]({"phones": full, "no_phones": no_phone})["acoustic_positive_changes"]
        == 1
    )
    assert asdict(phones) == original
    # The same excellent acoustic scores cannot authorize a semantic alias.
    source = replace(source, text="clod", words=[WordHyp("clod", 0, 1, 0.3)])
    record = dict(
        record,
        transcript=source,
        manifest={"context_id": "p", "text": "Claude", "target_terms": ["Claude"]},
    )
    ctx = {"p": ContextBundle([Term("Claude", ["cloud"])])}
    adapter = PhoneticsAdapter(
        lambda text: text, lambda observed, target: 0 if target == "cloud" else 0.4
    )
    full = API["replay"]([record], ctx, config, True, adapter)
    assert full[0]["text"] == "clod" and full[0]["acoustic_accepted_spans"] == 0
    assert full[0]["decisions"][0]["alternatives"][0]["source"] == "asr"


def dev_record(identifier, positive, eligible=True):
    return {
        "id": identifier,
        "manifest": {"split": "dev", "target_terms": ["AuthProvider"] if positive else []},
        "eligibility": {
            "valid_word_timing": eligible,
            "valid_phone_timing": eligible,
            "tokens_aligned": eligible,
            "phone_supported_windows": 0,
        },
    }


def test_dev_needs_complete_genuine_positive_and_negative_recordings():
    records = [dev_record("p", True), dev_record("n", False)]
    assert require_complete_dev(records, {"p", "n"})["positive_utterances"] == 1
    with pytest.raises(ValueError, match="coverage"):
        require_complete_dev(records[:1], {"p", "n"})
    with pytest.raises(ValueError, match="positive and negative"):
        require_complete_dev(records[:1], {"p"})
    records[0] = dev_record("p", True, eligible=False)
    with pytest.raises(ValueError, match="both positive and negative DEV"):
        require_complete_dev(records, {"p", "n"})
    records[0] = dev_record("p", True)
    records[0]["manifest"]["split"] = "test"
    with pytest.raises(ValueError, match="DEV records only"):
        require_complete_dev(records, {"p", "n"})


def test_test_rejects_id_audio_and_normalized_request_overlap():
    record = {
        "id": "new",
        "audio_sha256": "new audio",
        "manifest": {"text": "  New REQUEST ", "spoken": "new request"},
    }
    freeze = {
        "development_ids": [],
        "development_audio_sha256": [],
        "development_request_sha256": [],
    }
    API["reject_overlap"]([record], freeze)
    for field, value in [
        ("development_ids", "new"),
        ("development_audio_sha256", "new audio"),
        ("development_request_sha256", byte_digest(b"new request")),
    ]:
        with pytest.raises(ValueError, match="overlaps DEV"):
            API["reject_overlap"]([record], dict(freeze, **{field: [value]}))


def test_implementation_fingerprint_survives_windows_line_endings(tmp_path, monkeypatch):
    script = tmp_path / "scripts/fusion_acoustic.py"
    files = [
        script,
        tmp_path / "src/contextvoice/fusion/policy.py",
        tmp_path / "src/contextvoice/phonetics/g2p.py",
        tmp_path / "src/contextvoice/phonetics/phones.py",
    ]
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"# fixture\npass\n")
    monkeypatch.setitem(API["implementation_hashes"].__globals__, "__file__", str(script))
    before = API["implementation_hashes"]()
    for path in files:
        path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    assert API["implementation_hashes"]() == before
    assert all("\\" not in key for key in before)
    files[1].write_bytes(b"# real policy change\npass\n")
    assert API["implementation_hashes"]() != before


def make_bundle(tmp_path):
    dataset, cache = tmp_path / "dataset", tmp_path / "cache"
    (dataset / "contexts").mkdir(parents=True)
    ctx = ContextBundle([Term("useState", ["use state"])])
    (dataset / "contexts/project.json").write_text(json.dumps(asdict(ctx)))
    audio = dataset / "test.wav"
    with wave.open(str(audio), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\0\0" * 16000)
    sha = byte_digest(audio.read_bytes())
    transcript = Transcript(
        "use state", [WordHyp("use", 0, 0.5, 0.3), WordHyp("state", 0.5, 1, 0.3)], "fixture"
    )
    phones = PhoneSeq([Phone("u", 0, 0.5, 0.9), Phone("s", 0.5, 1, 0.9)], "fixture")
    keys = {
        stage: write_stage(cache, stage, sha, result)[0]
        for stage, result in [("asr", transcript), ("phones", phones)]
    }
    item = {
        "id": "test",
        "audio": audio.name,
        "split": "test",
        "context_id": "project",
        "text": "use state",
        "spoken": "use state",
        "target_terms": [],
    }
    (dataset / "manifest.jsonl").write_text(json.dumps(item))
    row = {
        "id": "test",
        "split": "test",
        "status": "ok",
        "variant": "fusion",
        "audio_sha256": sha,
        "context_sha256": object_digest(asdict(ctx)),
        "asr_context_applied": False,
        "hypothesis": "unsafe old useState",
        "stages": {stage: {"key": key} for stage, key in keys.items()},
    }
    source = tmp_path / "fusion.jsonl"
    source.write_text(json.dumps(row))
    marker = {
        "status": "complete",
        "split": "test",
        "clips": 1,
        "manifest": str(dataset / "manifest.jsonl"),
        "records": {"project--fusion": str(source)},
    }
    ready = tmp_path / "ready.json"
    ready.write_text(json.dumps(marker))
    return ready, cache, row, source


def test_replay_uses_base_asr_not_old_fusion_hypothesis_and_abstains(tmp_path):
    ready, cache, _, _ = make_bundle(tmp_path)
    records, contexts, provenance = API["source_bundle"](
        ready, cache, "test-diagnostic", tmp_path / "snapshot"
    )
    assert records[0]["transcript"].text == "use state"
    assert provenance["identities"]["phones"]
    from contextvoice.fusion.adapters import PhoneticsAdapter

    rows = API["replay"](
        records,
        contexts,
        FusionConfig(),
        True,
        PhoneticsAdapter(lambda text: "u s", lambda a, b: 0),
    )
    assert rows[0]["text"] == "use state"
    assert rows[0]["decisions"][0]["alternatives"][0]["source"] == "asr"
    assert not rows[0]["decisions"][0]["accepted"]
    assert API["summary"](rows)["negative_inserted_utterances"] == 0


def test_partial_marker_and_mixed_hint_sources_cannot_calibrate(tmp_path):
    ready, cache, row, source = make_bundle(tmp_path)
    marker = json.loads(ready.read_text())
    marker["status"] = "running"
    ready.write_text(json.dumps(marker))
    with pytest.raises(ValueError, match="complete readiness"):
        API["source_bundle"](ready, cache, "test-diagnostic", tmp_path / "snapshot")
    marker["status"] = "complete"
    ready.write_text(json.dumps(marker))
    row["asr_context_applied"] = True
    source.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="unhinted ASR"):
        API["source_bundle"](ready, cache, "test-diagnostic", tmp_path / "snapshot")
