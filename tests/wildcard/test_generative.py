import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from contextvoice.llm import ChatResult
from contextvoice.resolve.generative import (
    ASRAlternative,
    GenerativeConfig,
    GenerativeResolver,
    acoustic_evidence,
    build_messages,
    make_resolver,
    resolve_generative,
)
from contextvoice.types import ContextBundle, Term, Transcript, WordHyp


def reply(text):
    return ChatResult(
        json.dumps({"transcript": text}),
        "model",
        0.01,
        20,
        {},
        request_latency_ms=12,
        provider="test",
    )


def test_requires_opt_in_and_empty_has_no_call():
    with pytest.raises(ValueError, match="allow_cloud"):
        make_resolver()
    resolver = GenerativeResolver(allow_cloud=True, chat_fn=lambda *a, **k: pytest.fail("called"))
    result = resolver.resolve(Transcript(" "))
    assert result.llm_calls == 0 and result.text == " "


def test_full_prompt_matches_round_one():
    # Import the immutable research builder used for the first heldout run.
    source = Path(__file__).resolve().parents[2] / "scripts/wildcard_s2.py"
    spec = importlib.util.spec_from_file_location("round_one", source)
    wildcard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wildcard)

    raw = {
        "heard_text": "Use age tea pea",
        "context": {
            "summary": "past",
            "snippets": ["earlier"],
            "terms": [{"text": "HTTP", "weight": 1}],
        },
    }
    ctx = ContextBundle(terms=[Term("HTTP")], summary="past", snippets=["earlier"])
    assert build_messages(Transcript(raw["heard_text"]), ctx)[0] == wildcard.messages(raw)


def test_invalid_response_and_transport_keep_exact_raw():
    raw = Transcript("  Heard, exactly.  ")
    bad = GenerativeResolver(
        allow_cloud=True, chat_fn=lambda *a, **k: replace(reply("x"), text='{"wrong":"x"}')
    )
    assert bad.resolve(raw).text == raw.text

    def error(*a, **k):
        raise RuntimeError("SECRET")

    result = GenerativeResolver(allow_cloud=True, chat_fn=error).resolve(raw)
    assert result.text == raw.text and result.status == "fallback:RuntimeError"
    assert "SECRET" not in repr(result)


def test_no_uncertainty_skips_call():
    cfg = GenerativeConfig(mode="spans")
    r = GenerativeResolver(
        allow_cloud=True, config=cfg, chat_fn=lambda *a, **k: pytest.fail("called")
    )
    assert (
        r.resolve(Transcript("already correct"), ContextBundle()).status == "skipped:no_uncertainty"
    )


def test_spans_preserve_outside_window_and_require_line_count():
    raw = Transcript("Keep   silk here. untouched", words=[WordHyp("silk", 0, 1, 0.1)])
    cfg = GenerativeConfig(mode="spans", window_padding=0)
    r = GenerativeResolver(allow_cloud=True, config=cfg, chat_fn=lambda *a, **k: reply("Cilk"))
    result = r.resolve(raw)
    assert result.text == "Keep   Cilk here. untouched" and result.windows == ((7, 11),)
    r._chat = lambda *a, **k: reply("x\ny")
    assert r.resolve(raw).text == raw.text


def test_acoustic_list_schema_and_label_isolation():
    proposed = {
        "start": 0,
        "end": 4,
        "heard": "silk",
        "candidate": "Cilk",
        "similarity": 0.8,
        "phone_distance": 0.1,
        "reference": "SECRET",
        "target_terms": ["SECRET"],
        "evidence": [
            {"audio_mean_delta": -1, "audio_full_delta": -12, "reference_score": "SECRET"},
            {"audio_mean_delta": 9},
        ],
    }
    result = acoustic_evidence("silk", [proposed])
    assert result[0]["audio_mean_delta"] == -1
    assert result[0]["compatibility"] == pytest.approx(-0.92)
    assert "SECRET" not in json.dumps(result) and "audio_full_delta" not in result[0]
    assert acoustic_evidence("other", [proposed]) == []


def test_metadata_and_config_validation():
    result = GenerativeResolver(allow_cloud=True, chat_fn=lambda *a, **k: reply("correct")).resolve(
        Transcript("raw")
    )
    assert (
        result.text == "correct" and result.provider == "test" and result.request_latency_ms == 12
    )
    for kwargs in ({"mode": "bogus"}, {"low_word_prob": float("nan")}, {"budget_usd": -1}):
        with pytest.raises(ValueError):
            GenerativeConfig(**kwargs)


def test_offline_collector_reuses_old_row_without_new_call(tmp_path, monkeypatch):
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("round_two", scripts / "wildcard_round2.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.jsonl").write_text("{}\n")
    item = {"id": "fixture", "split": "dev", "text": "raw", "target_terms": []}
    raw = {
        "heard_text": "raw",
        "cohort": "lexical",
        "context": {"terms": []},
        "audio_sha256": "hash",
    }
    prompt = build_messages(Transcript("raw"), ContextBundle())[0]
    cache = tmp_path / "old.jsonl"
    cache.write_text(
        json.dumps(
            {
                "id": "fixture",
                "split": "dev",
                "cohort": "lexical",
                "status": "ok",
                "text": "raw",
                "prompt": prompt,
                "metrics": {
                    "target_hits": 0,
                    "target_count": 0,
                    "term_fa": 0,
                    "word_errors": 0,
                    "reference_words": 1,
                },
                "latency_ms": 99,
            }
        )
        + "\n"
    )
    monkeypatch.setattr(module, "ROOT", tmp_path / "run")
    monkeypatch.setattr(module, "sources", lambda *a: (data, [(item, raw, [])]))
    monkeypatch.setattr("contextvoice.llm.chat", lambda *a, **k: pytest.fail("paid call"))
    args = SimpleNamespace(
        dataset="balanced",
        split="dev",
        limit=None,
        model="openai/gpt-6.1-sol",
        mode="full",
        name="offline",
        acoustic=False,
        freeze=None,
        workers=1,
        reuse_identical=cache,
    )
    module.run(args)
    row = module.read(module.ROOT / "offline/rows.jsonl")[0]
    assert row["imported_identical_prompt"] and row["llm_calls"] == 0
    assert row["resolver_status"] == "ok"


def test_public_api_requires_opt_in_and_does_not_load_owner(monkeypatch):
    import numpy as np

    raw = Transcript("raw", engine="whisper")
    with pytest.raises(ValueError, match="allow_cloud"):
        resolve_generative(np.zeros(10, dtype=np.float32), raw, None, "model")
    monkeypatch.setattr("contextvoice.llm.chat", lambda *a, **k: reply("fixed"))
    result = resolve_generative(
        np.zeros(10, dtype=np.float32), raw, None, "model", allow_cloud=True
    )
    assert result.text == "fixed" and result.audio_supplied and result.asr_engine == "whisper"
    assert result.alternative_count == 0


def test_public_api_uses_only_genuine_supplied_alternatives(monkeypatch):
    import numpy as np

    captured = []

    def chat(messages, *a, **k):
        captured.append(json.loads(messages[1]["content"]))
        return reply("fixed")

    monkeypatch.setattr("contextvoice.llm.chat", chat)
    raw = Transcript("raw", engine="whisper", nbest=[("raw", -0.1), ("beam", -0.2)])
    result = resolve_generative(
        np.zeros(10, dtype=np.float32), raw, None, "model", allow_cloud=True
    )
    assert result.alternative_count == 1
    assert captured[0]["asr_alternatives"] == [{"text": "beam", "engine": "whisper", "score": -0.2}]
    result = resolve_generative(
        None,
        raw,
        None,
        "model",
        allow_cloud=True,
        alternatives=(Transcript("other", engine="parakeet"),),
    )
    assert (
        result.alternative_count == 1 and captured[1]["asr_alternatives"][0]["engine"] == "parakeet"
    )
    assert "score" not in captured[1]["asr_alternatives"][0]


def test_public_api_blocks_active_cuda_and_invalid_data(monkeypatch):
    import numpy as np

    monkeypatch.setattr("contextvoice.llm.chat", lambda *a, **k: pytest.fail("called"))
    raw = Transcript("raw")
    owner = SimpleNamespace(device="cuda", _session_depth=1)
    assert (
        resolve_generative(
            np.zeros(10, dtype=np.float32), raw, None, "model", allow_cloud=True, asr_owner=owner
        ).status
        == "fallback:gpu_session_active"
    )
    assert (
        resolve_generative(np.array([float("nan")]), raw, None, "model", allow_cloud=True).status
        == "fallback:invalid_audio"
    )
    assert (
        resolve_generative(
            None, raw, None, "model", allow_cloud=True, alternatives=["invented"]
        ).status
        == "fallback:invalid_alternatives"
    )
    with pytest.raises(TypeError):
        ASRAlternative(None, "engine")


def test_existing_three_argument_callback_and_iterator_metadata():
    captured = []

    def chat(messages, model, **kwargs):
        captured.append(model)
        return reply("fixed")

    raw = Transcript("raw")
    resolver = GenerativeResolver(allow_cloud=True, chat_fn=chat)
    assert resolver(SimpleNamespace(base=raw), None, "override") == "fixed"
    assert captured == ["override"] and resolver.last_result.text == "fixed"
    result = resolver.resolve(raw, alternatives=iter([ASRAlternative("other", "parakeet")]))
    assert result.alternative_count == 1
