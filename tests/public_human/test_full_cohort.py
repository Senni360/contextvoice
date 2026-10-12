"""Offline guards for withholding truth and honest full-cohort denominators."""

import importlib.util
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

from contextvoice.eval.runner import PipelineInput
from contextvoice.types import ContextBundle, Transcript, WordHyp

spec = importlib.util.spec_from_file_location(
    "public_human_run", Path(__file__).resolve().parents[2] / "scripts/public_human_run.py"
)
harness = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = harness
spec.loader.exec_module(harness)

audit_spec = importlib.util.spec_from_file_location(
    "public_human_audit", Path(__file__).resolve().parents[2] / "scripts/public_human_audit.py"
)
audit = importlib.util.module_from_spec(audit_spec)
audit_spec.loader.exec_module(audit)


def test_reference_withheld_from_asr(monkeypatch):
    assert not {"reference", "text", "target_terms", "spoken"} & {
        f.name for f in fields(PipelineInput)
    }
    monkeypatch.setattr(harness, "load_audio", lambda path: (np.zeros(16000, np.float32), 1.0))

    class Spy:
        def transcribe(self, audio, ctx):
            assert isinstance(audio, np.ndarray)
            assert ctx is None  # Parakeet cannot take hints, even supplied context.
            return Transcript("recognized")

    result = harness.infer(
        PipelineInput("safe", Path("clip.wav"), "context"),
        ContextBundle(summary="supplied context"),
        Spy(),
    )
    assert result[0].text == "recognized"


def scored_row(uid, text=None):
    variants = {
        name: {"status": "failed", "error": "episode deadline"} for name in ("plain", "aliases")
    }
    if text is not None:
        for value in variants.values():
            value.update(
                status="ok",
                text=text,
                postprocess_s=0,
                metrics=harness.scoring("LCD", text, ["LCD"], ["LCD", "REMOTE"]),
            )
    return {
        "id": uid,
        "dataset": "ami",
        "reference": "LCD",
        "target_terms": ["LCD"],
        "variants": variants,
        "audio_duration_s": 1,
        "asr_s": 0.1,
        "record_wall_s": 0.1,
    }


def test_failure_keeps_full_cohort_target_denominator():
    summary = harness.summarize([scored_row("ok", "LCD"), scored_row("failed")], "ami", "plain")
    assert summary["cohort_records"] == 2
    assert summary["successful"] == summary["failed"] == 1
    assert summary["strict"]["term_acc_full_cohort"] == 0.5
    assert summary["strict"]["term_acc_successful"] == 1.0


def test_casefold_is_separate_and_boundary_aware():
    metric = harness.scoring("LCD REMOTE", "lcd remotely", ["LCD", "REMOTE"], ["LCD", "REMOTE"])
    assert metric["strict"]["target_hits"] == 0
    assert metric["lexical_casefold"]["target_hits"] == 1
    assert metric["lexical_casefold"]["false_terms"] == []


def test_paired_case_only_changes_and_lexical_false_insertions():
    row = scored_row("case", "lcd")
    row["variants"]["aliases"].update(
        text="LCD", metrics=harness.scoring("LCD", "LCD", ["LCD"], [])
    )
    pair = harness.paired([row], "ami")
    assert pair["case_only_changed"] == 1
    assert pair["casefold_text_changed"] == 0
    assert pair["strict_target_hits_delta"] == 1
    assert pair["lexical_target_hits_delta"] == 0
    row["variants"]["aliases"].update(
        text="LCD remote", metrics=harness.scoring("LCD", "LCD remote", ["LCD"], ["REMOTE"])
    )
    pair = harness.paired([row], "ami")
    assert pair["lexical_new_false_insertions"] == 1


def test_librispeech_term_accuracy_remains_absent():
    row = scored_row("libri", "LCD")
    row["target_terms"] = []
    for value in row["variants"].values():
        value["metrics"] = harness.scoring("LCD", "LCD", [], [])
    summary = harness.summarize([row], "ami", "plain")
    assert summary["strict"]["term_acc_full_cohort"] is None


@pytest.mark.parametrize(
    "word",
    [WordHyp("bad", 0, 2, 0.5), WordHyp("bad", 0, 1, 1.1), WordHyp("bad", 0, 1, float("nan"))],
)
def test_invalid_source_word_metadata_rejected(word):
    with pytest.raises(ValueError):
        harness.validate_words(Transcript("bad", [word]), 1)


def test_supervisor_finalizer_preserves_all_400_outcomes(tmp_path):
    import json

    rows = []
    for dataset, count in harness.COHORTS.items():
        for index in range(count):
            rows.append(
                {
                    "id": f"{dataset}-{index}",
                    "dataset": dataset,
                    "reference": "LCD",
                    "target_terms": ["LCD"] if dataset == "ami-technical-test" else [],
                    "context": {"terms": []},
                    "audio_sha256": "audio",
                    "context_sha256": "context",
                }
            )
    plan = {
        "rows": rows,
        "model_revision": "test-only",
        "packages": {},
        "source_hashes": {},
        "settings": {},
    }
    harness.write_json(tmp_path / "plan.json", plan)
    # No model outputs: every record remains visible, every target stays counted.
    report = harness.finalize(tmp_path, {"wall_s": 1, "timeout": True})
    scored = [json.loads(line) for line in (tmp_path / "scored.jsonl").read_text().splitlines()]
    assert len(scored) == 400
    assert sum(len(row["variants"]) for row in scored) == 800
    assert report["datasets"]["ami-technical-test"]["plain"]["target_denominator"] == 160
    assert report["datasets"]["ami-technical-test"]["plain"]["strict"]["term_acc_full_cohort"] == 0
    assert (
        report["datasets"]["librispeech-test-clean"]["plain"]["strict"]["term_acc_full_cohort"]
        is None
    )


def cache_fixture():
    from dataclasses import asdict

    identity = {"device": "cpu", "cpu_threads": 2}
    payload = asdict(Transcript("pègre", [WordHyp("pègre", 0, 1, 0.9)]))
    key_inputs = {
        "schema": 1,
        "stage": "asr",
        "identity": identity,
        "audio_sha256": "audio",
        "audio_contract": "mono_float32_16000",
        "context": None,
    }
    entry = {"key": audit.producer_digest(key_inputs), "audio_sha256": "audio"}
    cache = {
        "schema": 1,
        "key_inputs": key_inputs,
        "result": payload,
        "payload_sha256": audit.producer_digest(payload),
    }
    return entry, cache, identity


def test_utf8_payload_accepted_without_normalizing_source(tmp_path):
    import json

    entry, cache, identity = cache_fixture()
    path = tmp_path / "cache.json"
    path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    parsed = json.loads(path.read_text(encoding="utf-8"))
    assert audit.verify_payload(entry, parsed, identity, "audio").text == "pègre"


@pytest.mark.parametrize("tamper", ["payload", "audio", "context", "identity"])
def test_cache_replay_rejects_mismatched_identity_or_payload(tamper):
    entry, cache, identity = cache_fixture()
    if tamper == "payload":
        cache["result"]["text"] = "a different prediction"
    elif tamper == "audio":
        entry["audio_sha256"] = "another clip"
    elif tamper == "context":
        cache["key_inputs"]["context"] = {"summary": "unapproved hint"}
    else:
        cache["key_inputs"]["identity"] = {"device": "cuda", "cpu_threads": 2}
    with pytest.raises(ValueError):
        audit.verify_payload(entry, cache, identity, "audio")
