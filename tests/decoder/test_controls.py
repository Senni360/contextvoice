"""Controls provenance and semantic restrictions must survive both selectors."""

import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from contextvoice.decoder.controls import (
    BUDGET_USD,
    TAG,
    ControlsChat,
    conservative_config,
    guarded_candidates,
    matched_choice,
    matched_fusion,
)
from contextvoice.decoder.controls_cache import canonical_digest, import_pair, read_stage
from contextvoice.fusion.result import FusedTranscript
from contextvoice.types import (
    Candidate,
    ContextBundle,
    Phone,
    PhoneSeq,
    Span,
    Term,
    Transcript,
    WordHyp,
)


def envelope(tmp_path, stage="asr", *, context=None, audio_sha="same"):
    result = (
        asdict(Transcript("heard", [WordHyp("heard", 0, 1, 0.5)], engine="whisper"))
        if stage == "asr"
        else asdict(PhoneSeq([Phone("h", 0, 0.2, 0.9)], engine="wav2vec2-espeak"))
    )
    inputs = {
        "schema": 1,
        "stage": stage,
        "audio_sha256": audio_sha,
        "audio_contract": "mono_float32_16000",
        "context": context,
        "identity": {
            "model": "whisper" if stage == "asr" else "facebook/wav2vec2-espeak",
            "implementation": "pinned",
            "options": {},
            "device": "cuda",
        },
    }
    raw = {
        "schema": 1,
        "key_inputs": inputs,
        "result": result,
        "payload_sha256": canonical_digest(result),
        "observed_stage_wall_ms": 12,
        "created_at": "2026-10-12T00:00:00Z",
    }
    directory = tmp_path / stage
    directory.mkdir(exist_ok=True)
    path = directory / f"{canonical_digest(inputs)}.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path, raw


def test_import_uses_base_payload_not_unsafe_fusion_or_reference(tmp_path):
    import hashlib

    audio = tmp_path / "encoded.wav"
    audio.write_bytes(b"actual recording identity")
    sha = hashlib.sha256(audio.read_bytes()).hexdigest()
    asr, _ = envelope(tmp_path, "asr", audio_sha=sha)
    phones, _ = envelope(tmp_path, "phones", audio_sha=sha)
    row = {
        "id": "dev",
        "status": "ok",
        "audio_sha256": sha,
        "asr_context_applied": False,
        "hypothesis": "unsafe Claude",
        "reference": "hidden labels",
        "target_terms": ["secret"],
        "stages": {"asr": {"key": asr.stem}, "phones": {"key": phones.stem}},
    }
    imported = import_pair(row, audio, tmp_path)
    assert imported["transcript"]["text"] == "heard"
    assert "reference" not in imported and "target_terms" not in imported
    assert imported["recognized_phones"]["phones"]["phones"][0]["prob"] == 0.9
    assert imported["input_provenance"]["phones"]["historical_stage_wall_ms"] == 12


@pytest.mark.parametrize(
    "mutation", ["payload", "key", "context", "schema", "latency", "model", "untimed"]
)
def test_corrupt_or_context_conditioned_cache_rejected(tmp_path, mutation):
    path, raw = envelope(tmp_path)
    if mutation == "payload":
        raw["result"]["text"] = "tampered"
    elif mutation == "key":
        raw["key_inputs"]["identity"]["options"] = {"changed": True}
    elif mutation == "context":
        path, raw = envelope(tmp_path, context={"terms": ["Claude"]})
    elif mutation == "schema":
        raw["schema"] = True
    elif mutation == "latency":
        raw["observed_stage_wall_ms"] = -1
    elif mutation == "model":
        del raw["key_inputs"]["identity"]["model"]
        path = path.with_name(canonical_digest(raw["key_inputs"]) + ".json")
    else:
        raw["result"]["words"] = []
        raw["payload_sha256"] = canonical_digest(raw["result"])
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        read_stage(path, "asr", "same")


def test_unrecognized_phone_provenance_rejected_even_with_valid_integrity(tmp_path):
    path, raw = envelope(tmp_path, "phones")
    raw["key_inputs"]["identity"]["model"] = "reference-g2p"
    path = path.with_name(canonical_digest(raw["key_inputs"]) + ".json")
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="provenance"):
        read_stage(path, "phones", "same")


def choices(heard, term):
    base = Transcript(heard, [WordHyp(heard, 0, 1, 0.5)])
    return FusedTranscript(
        [Span(heard, 0, 1, [Candidate(heard, 0.5), Candidate(term.text, 0.8, "context", term)])],
        base=base,
        phones=PhoneSeq([Phone("k", 0, 0.5, 1), Phone("l", 0.5, 1, 1)]),
    )


@pytest.mark.parametrize(
    "term",
    [
        Term("Claude", ["cloud"]),
        Term("Rich", ["rich"]),
        Term("useState", ["use state"]),
        Term("ClickHouse", ["click house"]),
    ],
)
@pytest.mark.parametrize("phone_route", [False, True])
def test_both_llm_routes_block_semantic_aliases_before_model(term, phone_route):
    rich = choices(term.spoken_forms[0], term)
    safe, audit = guarded_candidates(rich, conservative_config())
    assert not safe.spans[0].ambiguous and audit[0]["authorized"] is False
    result = matched_choice(
        rich,
        ContextBundle([term]),
        "mock",
        conservative_config(),
        phones=phone_route,
        chat_fn=lambda *a, **k: pytest.fail("semantic alias must not reach model"),
    )
    assert result.rich.plain() == rich.base.text
    assert rich.spans[0].ambiguous  # inputs are untouched


@pytest.mark.parametrize("phone_route", [False, True])
def test_accepted_orthographic_restoration_survives_without_model(phone_route):
    base = Transcript("Edit auth provider.")
    ctx = ContextBundle([Term("AuthProvider", ["auth provider"])])
    rich, _, _ = matched_fusion(base, None, ctx, conservative_config())
    assert rich.plain() == "Edit AuthProvider."
    result = matched_choice(
        rich,
        ctx,
        "mock",
        conservative_config(),
        phones=phone_route,
        chat_fn=lambda *a, **k: pytest.fail("accepted conservative format needs no LLM"),
    )
    assert isinstance(result.rich, FusedTranscript)
    assert result.rich.plain() == "Edit AuthProvider."


def test_selector_has_identical_semantic_allowlist_and_no_reference_in_prompt():
    term = Term("AuthProvider", ["auth provider"])
    rich = choices("auth provide", term)

    def chat(messages, **kwargs):
        assert (
            "reference" not in messages[1]["content"]
            and "target_terms" not in messages[1]["content"]
        )
        payload = json.loads(messages[1]["content"])
        assert [c["text"] for c in payload["spans"][0]["candidates"]] == [
            "auth provide",
            "AuthProvider",
        ]
        return SimpleNamespace(text='{"choices":[{"span_id":0,"candidate_id":1}]}')

    result = matched_choice(
        rich, ContextBundle([term]), "mock", conservative_config(), phones=False, chat_fn=chat
    )
    assert result.rich.plain() == "AuthProvider"


def test_fixed_controls_budget_reaches_shared_client_and_cache_has_integrity(tmp_path, monkeypatch):
    from contextvoice import llm
    from contextvoice.decoder._chat import DecoderChat

    seen = []

    def shared(messages, **kwargs):
        seen.append(kwargs)
        return llm.ChatResult(
            text='{"choices":[]}', model=kwargs["model"], usage={}, cost_usd=0, latency_ms=15
        )

    monkeypatch.setattr(llm, "chat", shared)
    cache = ControlsChat(tmp_path, live=True)
    client = DecoderChat("openai/gpt-4.1-mini", chat_fn=cache, tag=TAG, budget_usd=BUDGET_USD)
    messages = [{"role": "user", "content": "data"}]
    assert client(messages).latency_ms == 15
    assert seen[0]["tag"] == "decoder-controls" and seen[0]["budget_usd"] == 2
    assert client(messages).latency_ms == 15 and len(seen) == 1
    assert cache.events[-1]["cache_hit"] is True
    path = next(tmp_path.glob("*.json"))
    raw = json.loads(path.read_text())
    raw["response"]["text"] = "changed"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="response mismatch"):
        client(messages)
    with pytest.raises(FileNotFoundError):
        ControlsChat(tmp_path)([{"role": "user", "content": "uncached"}], **seen[0])


def test_guard_fails_closed_when_candidate_term_text_differs():
    rich = choices("auth provide", Term("AuthProvider", ["auth provider"]))
    rich.spans[0].candidates[1] = replace(rich.spans[0].candidates[1], text="Injected")
    safe, _ = guarded_candidates(rich, conservative_config())
    assert safe.plain() == rich.base.text and not safe.spans[0].ambiguous


def load_protocol():
    import importlib.util
    import sys
    from pathlib import Path

    scripts = Path(__file__).resolve().parents[2] / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        spec = importlib.util.spec_from_file_location(
            "decoder_controls_protocol", scripts / "decoder_controls_protocol.py"
        )
        protocol = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(protocol)
    finally:
        sys.path.remove(str(scripts))
    return protocol


def test_protocol_loads_complete_pairs_and_rechecks_original_cache(tmp_path):
    import hashlib

    protocol = load_protocol()
    audio = tmp_path / "dev.wav"
    audio.write_bytes(b"test-only recorded identity")
    sha = hashlib.sha256(audio.read_bytes()).hexdigest()
    asr, _ = envelope(tmp_path, "asr", audio_sha=sha)
    phones, _ = envelope(tmp_path, "phones", audio_sha=sha)
    source = {
        "id": "dev",
        "status": "ok",
        "audio_sha256": sha,
        "asr_context_applied": False,
        "stages": {"asr": {"key": asr.stem}, "phones": {"key": phones.stem}},
    }
    imported = {**import_pair(source, audio, tmp_path), "split": "dev"}
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text(json.dumps(imported) + "\n", encoding="utf-8")
    manifest = tmp_path / "manifest.jsonl"
    label = {
        "id": "dev",
        "audio": "dev.wav",
        "text": "held labels",
        "target_terms": [],
        "split": "dev",
    }
    manifest.write_text(json.dumps(label) + "\n", encoding="utf-8")
    prepared = protocol.load_pairs(manifest, pairs, "dev")
    assert len(prepared) == 1 and prepared[0][2].text == "heard"
    imported["recognized_phones"]["phones"]["phones"][0]["prob"] = 0.1
    pairs.write_text(json.dumps(imported) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="differs from verified"):
        protocol.load_pairs(manifest, pairs, "dev")
    with pytest.raises(ValueError, match="positive and negative"):
        protocol.tune(prepared)


@pytest.mark.parametrize("phone_route", [False, True])
def test_actual_app_llm_wrapper_uses_supported_signature(tmp_path, phone_route):
    import numpy as np
    import soundfile as sf

    protocol = load_protocol()
    audio = tmp_path / "fixture-only.wav"
    sf.write(audio, np.zeros(1600, dtype=np.float32), 16000)
    base = Transcript("The cloud moved.")
    ctx = ContextBundle([Term("Claude", ["cloud"])])
    cached = ControlsChat(tmp_path / "chat")
    result = protocol.app_replay(
        audio,
        base,
        None,
        ctx,
        conservative_config(),
        "openai/gpt-4.1-mini",
        cached,
        phone_route=phone_route,
        llm=True,
    )
    assert result["text"] == base.text
    assert not cached.events


def test_freeze_checks_policy_sources_while_recording_runner_revision():
    protocol = load_protocol()
    first = {
        "src/contextvoice/fusion/policy.py": "frozen",
        "scripts/decoder_controls_protocol.py": "runner-v1",
    }
    changed_runner = {**first, "scripts/decoder_controls_protocol.py": "runner-v2"}
    changed_policy = {**first, "src/contextvoice/fusion/policy.py": "changed"}
    assert protocol.policy_hashes(first) == protocol.policy_hashes(changed_runner)
    assert protocol.policy_hashes(first) != protocol.policy_hashes(changed_policy)
