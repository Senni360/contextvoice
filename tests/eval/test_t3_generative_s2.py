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
