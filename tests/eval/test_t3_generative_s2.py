import importlib.util
import json
from pathlib import Path

import pytest

from contextvoice.llm import ChatResult
from contextvoice.resolve.generative import GenerativeConfig, build_messages


@pytest.fixture
def worker():
    path = Path(__file__).resolve().parents[2] / "scripts/t3_generative_s2.py"
    spec = importlib.util.spec_from_file_location("t3_gen_worker", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def job(worker, identifier="a"):
    from dataclasses import asdict

    source = {
        "item": {
            "id": identifier,
            "text": "Use OpenAI",
            "spoken": "Use open a i",
            "target_terms": ["OpenAI"],
            "fa_inventory": ["OpenAI", "Claude"],
            "negative_control": False,
        },
        "raw": {"text": "Use open a eye", "words": [], "engine": "saved"},
        "context": {
            "terms": [{"text": "OpenAI"}],
            "summary": "strict prior",
            "snippets": ["earlier OpenAI"],
        },
        "audio_sha256": "opaque",
    }
    cfg = GenerativeConfig(tag="s2-live-gen", budget_usd=1)
    messages, windows = build_messages(
        worker.transcript(source["raw"]), worker.bundle(source["context"]), cfg
    )
    return {
        **source,
        "arm": "sol-full",
        "config": asdict(cfg),
        "prompt": messages,
        "windows": windows,
        "call_key": worker.digest(messages),
    }


def test_failure_retains_heard_and_all_metrics(worker):
    def factory(capture):
        def fail(*args, **kwargs):
            assert kwargs["tag"] == "s2-live-gen" and kwargs["budget_usd"] == 1
            assert kwargs["max_tokens"] == 2048
            raise TimeoutError("do not expose private payload")

        return fail

    row = worker.infer(job(worker), factory)
    summary = worker.summarize([row])
    assert row["result"]["text"] == "Use open a eye"
    assert row["result"]["status"] == "fallback:TimeoutError"
    assert summary["target_count"] == 1 and summary["reference_words"] == 2
    assert summary["provider_output_unknown"] == 1 and summary["kept_output_unknown"] == 0


def test_valid_response_metadata_and_reference_not_in_request(worker):
    source = job(worker)
    source["item"]["text"] = "OpenAI REFERENCE_SENTINEL"
    source["item"]["spoken"] = "SPOKEN_SENTINEL"

    def factory(capture):
        def reply(messages, model, **kwargs):
            assert "SENTINEL" not in json.dumps(messages)
            result = ChatResult(
                '{"transcript":"OpenAI"}',
                model,
                0.01,
                30,
                {},
                request_latency_ms=20,
                provider="test",
                service_tier="test",
            )
            from dataclasses import asdict

            capture["reply"] = asdict(result)
            return result

        return reply

    row = worker.infer(source, factory)
    assert row["metrics"]["target_hits"] == 1
    assert row["result"]["request_latency_ms"] == 20
    assert row["result"]["provider"] == "test"
    assert row["provider_output_known"]


def test_interrupted_claim_cannot_dispatch_again(worker, tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "private_directory", lambda p: p)
    source = job(worker)
    worker.write(tmp_path / "freeze.json", {"jobs": [source]})
    worker.append(tmp_path / "calls.jsonl", {"call_key": source["call_key"]})
    monkeypatch.setattr(worker, "infer", lambda j: pytest.fail("duplicate dispatch"))
    worker.run(tmp_path, workers=1)
    saved = worker.rows(tmp_path / "rows.jsonl")
    assert len(saved) == 1 and saved[0]["result"]["status"] == "fallback:interrupted"
    assert saved[0]["metrics"]["target_count"] == 1
    worker.run(tmp_path, workers=1)
    assert len(worker.rows(tmp_path / "rows.jsonl")) == 1


@pytest.mark.parametrize(
    ("reference", "spoken", "term", "category"),
    [
        ("ask users", "ask users", "Users", "case_only"),
        ("use foo_bar", "use foo bar", "foo/bar", "written_format_or_spoken_form"),
        ("use engine", "use Whisper", "Whisper", "already_in_frozen_spoken_input"),
        ("use public input", "use public input", "Claude", "real_wrong_term"),
    ],
)
def test_normalization_is_separate_from_strict_fa(worker, reference, spoken, term, category):
    item = {"text": reference, "spoken": spoken}
    event = worker.diagnose_event(item, "heard", term, term)
    assert event["category"] == category
    assert worker.false_context_terms(reference, term, [term]) == [term]


def test_private_storage_refuses_workspace(worker, tmp_path):
    with pytest.raises(ValueError):
        worker.private_directory(Path("C:/private-results"))


def test_full_filename_required_for_diagnostic(worker):
    assert not worker.term_form_present("change module", "module.py")


def test_boundary_format_is_not_new_spoken_word(worker):
    event = worker.diagnose_event(
        {"text": "pre_models", "spoken": "pre_models"}, "pre-models", "pre-models", "models"
    )
    assert event["category"] == "embedded_word_boundary_format"
    assert worker.false_context_terms("pre_models", "pre-models", ["models"]) == ["models"]


def test_identical_skipped_request_keeps_both_native_messages(worker, tmp_path, monkeypatch):
    from dataclasses import asdict

    monkeypatch.setattr(worker, "private_directory", lambda p: p)
    first, second = job(worker, "a"), job(worker, "b")
    cfg = GenerativeConfig(mode="spans", tag="s2-live-gen", budget_usd=1)
    for source in (first, second):
        source["raw"] = {"text": "hello ordinary world", "words": []}
        source["context"] = {"terms": [], "summary": "", "snippets": []}
        source["config"] = asdict(cfg)
        source["prompt"], source["windows"] = build_messages(
            worker.transcript(source["raw"]), worker.bundle(source["context"]), cfg
        )
        source["call_key"] = worker.digest(source["prompt"])
        source["item"].update(
            text="hello ordinary world",
            spoken="hello ordinary world",
            target_terms=[],
            negative_control=True,
        )
    worker.write(tmp_path / "freeze.json", {"jobs": [first, second]})
    worker.run(tmp_path, workers=2)
    summary = worker.read(tmp_path / "summary.json")["sol-full"]
    assert summary["selected"] == 2 and summary["controls"] == 2
    assert summary["calls"] == 0
    assert len(worker.rows(tmp_path / "calls.jsonl")) == 1
    worker.run(tmp_path, workers=2)
    assert len(worker.rows(tmp_path / "rows.jsonl")) == 2


def test_secondary_reuses_exact_paid_receipt_without_dispatch(worker, tmp_path, monkeypatch):
    from dataclasses import asdict

    monkeypatch.setattr(worker, "private_directory", lambda p: p)
    primary, secondary = tmp_path / "primary", tmp_path / "secondary"
    primary.mkdir()
    secondary.mkdir()
    source = job(worker)
    reply = ChatResult('{"transcript":"Use OpenAI"}', "test", 0.01, 10, {}, request_latency_ms=8)

    def factory(capture):
        capture["reply"] = asdict(reply)
        return lambda *a, **kw: reply

    saved = worker.infer(source, factory)
    worker.append(primary / "rows.jsonl", saved)
    source["arm"] = "sol-full-hinted"
    worker.write(secondary / "freeze.json", {"jobs": [source]})
    worker.run(secondary, workers=2, reuse=primary)
    row = worker.rows(secondary / "rows.jsonl")[0]
    assert row["result"]["text"] == "Use OpenAI"
    assert row["result"]["llm_calls"] == 0 and row["result"]["request_latency_ms"] is None
    assert row["result"]["cost_usd"] == 0 and row["metrics"]["target_hits"] == 1
    assert not (secondary / "calls.jsonl").exists()
