import importlib.util
from pathlib import Path

import httpx
import pytest

from contextvoice.asr.audio_catalog import (
    CatalogError, build_catalog, fetch_catalog, pricing_basis, save_catalog,
    select_hint_policy,
)


def model(name, inputs=("audio",), outputs=("text",), **kwargs):
    return {"id": name, "architecture": {"input_modalities": list(inputs),
            "output_modalities": list(outputs)}, "pricing": {"prompt": "0.1"}, **kwargs}


def test_both_catalogs_and_endpoint_selection():
    chat = model("google/gemini-fixture")
    stt = model("microsoft/mai-transcribe-2", outputs=("transcription",))
    rows = build_catalog({"data": [chat, model("test/text", inputs=("text",))]},
                         {"data": [stt]}, {stt["id"]: {"endpoints": [{"tag": "azure", "secret": "drop"}]}})
    assert len(rows) == 2
    assert rows[0].endpoint == "chat/completions"
    assert rows[1].endpoint == "audio/transcriptions"
    assert rows[1].hints.mechanism == "provider.options.azure.phraseList.phrases"
    assert "secret" not in rows[1].to_dict()["provider_endpoints"][0]


def test_stt_duplicate_overrides_default():
    rows = build_catalog([model("test/audio")], [model("test/audio", outputs=("transcription",))])
    assert len(rows) == 1
    assert rows[0].endpoint == "audio/transcriptions"
    assert rows[0].pricing_basis == "unknown"


@pytest.mark.parametrize("name", ["elevenlabs/scribe-v2", "deepgram/nova-3"])
def test_dropped_native_hints_are_unsupported(name):
    assert select_hint_policy(name).status == "unsupported"
    assert select_hint_policy(name).mechanism is None


def test_hint_effectiveness_never_inferred_from_provider_feature():
    assert select_hint_policy("openai/gpt-transcribe", ["openai"]).status == "unverified"
    policy = select_hint_policy("openai/whisper-large-v3", ["groq", "together"])
    assert policy.status == "conditional"
    assert policy.provider_tags == ("groq",)
    assert select_hint_policy("microsoft/mai-transcribe-2").status == "unverified"
    assembly = select_hint_policy("assemblyai/universal-3-5-pro", ["assemblyai"])
    assert assembly.mechanism == "provider.options.assemblyai.keyterms_prompt"
    assert len(assembly.additional_mechanisms) == 2


def test_assembly_english_default_conflict_is_explicit():
    row = build_catalog([], [model("assemblyai/universal-3-5-pro", outputs=("transcription",))])[0]
    assert row.language_support["autodetect"] == "conflicting_documentation"
    assert "English" in row.language_support["provider_default"]


def test_microsoft_hourly_and_openai_token_units():
    assert pricing_basis("microsoft/mai-transcribe-2", "audio/transcriptions")[0] == "per_audio_hour"
    assert pricing_basis("microsoft/mai-transcribe-1.5", "audio/transcriptions")[0] == "per_audio_hour"
    assert pricing_basis("openai/gpt-4o-transcribe", "audio/transcriptions")[0] == "per_token"
    assert pricing_basis("openai/gpt-transcribe", "audio/transcriptions")[0] == "per_audio_second"


def test_public_gets_and_endpoint_failure_are_explicit():
    urls = []
    def get(url, **kwargs):
        urls.append(url)
        assert "headers" not in kwargs
        if url.endswith("/endpoints"):
            raise RuntimeError("SECRET private echoed payload")
        row = model("test/audio", outputs=("transcription",))
        return httpx.Response(200, json={"data": [row]}, request=httpx.Request("GET", url))
    catalog = fetch_catalog(get=get)
    assert urls[1].endswith("?output_modalities=transcription")
    assert catalog["reachability"] == "not_probed"
    assert catalog["metadata_errors"] == [{"id": "test/audio", "status": "endpoint_metadata_unavailable"}]
    assert "SECRET" not in str(catalog)


def test_catalog_failure_does_not_echo_exception():
    def get(*args, **kwargs):
        raise RuntimeError("SECRET private transcript")
    with pytest.raises(CatalogError) as error:
        fetch_catalog(get=get)
    assert "SECRET" not in str(error.value)
    assert error.value.__suppress_context__


def test_catalog_rejects_non_d_output():
    with pytest.raises(ValueError, match="D:"):
        save_catalog({}, Path(r"C:\temp\catalog.json"))


def test_catalog_checkpoint_replaces_atomically(tmp_path):
    path = tmp_path / "catalog.json"
    save_catalog({"public": 1}, path)
    save_catalog({"public": 2}, path)
    import json
    assert json.loads(path.read_text()) == {"public": 2}
    assert not path.with_name(path.name + ".tmp").exists()


def test_streaming_model_name_does_not_establish_openrouter_input_streaming():
    row = build_catalog([], [model("nvidia/streaming-fixture", outputs=("transcription",))])[0]
    assert row.streaming_audio_input == "not_documented_on_openrouter"


def test_language_autodetect_separate_from_codeswitch_and_dutch_accuracy():
    rows = build_catalog([], [model("microsoft/mai-transcribe-2", outputs=("transcription",)),
                              model("elevenlabs/scribe-v2", outputs=("transcription",))])
    assert all(row.language_support["autodetect"] == "documented_interface" for row in rows)
    assert rows[0].language_support["code_switching"] == "not_verified"
    assert rows[1].language_support["code_switching"] == "documented"
    assert all(row.language_support["dutch_accuracy"] == "not_measured" for row in rows)


def test_probe_sanitizes_failures_and_drops_response_text():
    path = Path(__file__).parents[2] / "scripts" / "asr_cloud_reachability.py"
    spec = importlib.util.spec_from_file_location("reachability_test", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    catalog = {"models": [build_catalog([], [model("test/audio", outputs=("transcription",))])[0].to_dict()]}
    class Failing:
        def __init__(self, **kwargs):
            assert kwargs["budget_usd"] == 1.0
            assert kwargs["tag"] == "s3-u-azure"
            assert kwargs["language"] is None
        def transcribe(self, audio):
            raise RuntimeError("SECRET echoed transcript")
    rows = script.probe_models(catalog, [0], engine_class=Failing)
    assert rows[0]["status"] == "failed"
    assert "SECRET" not in str(rows)
    class Success(Failing):
        def transcribe(self, audio):
            from types import SimpleNamespace
            return SimpleNamespace(text="PRIVATE", metadata={"text": "PRIVATE", "cost_usd": 0.1})
    rows = script.probe_models(catalog, [0], engine_class=Success)
    assert rows[0]["status"] == "reachable"
    assert rows[0]["cost_usd"] == 0.1
    assert "PRIVATE" not in str(rows)
    def should_not_repeat(**kwargs):
        pytest.fail("resumed probe repeated paid request")
    assert script.probe_models(catalog, [0], engine_class=should_not_repeat, prior_results=rows) == rows


def test_resume_fixture_mismatch_refuses_before_transport(tmp_path, monkeypatch, capsys):
    import json
    import numpy as np
    import soundfile as sf
    path = Path(__file__).parents[2] / "scripts" / "asr_cloud_reachability.py"
    spec = importlib.util.spec_from_file_location("reachability_resume_test", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    audio = tmp_path / "fixture.wav"
    output = tmp_path / "catalog.json"
    sf.write(audio, np.zeros(160, dtype=np.float32), 16000, subtype="PCM_16")
    output.write_text(json.dumps({"models": [], "probes": [], "reachability": {"fixture_sha256": "different"}}))
    monkeypatch.setattr(script, "transport_class", lambda *_: pytest.fail("mismatched fixture dispatched"))
    monkeypatch.setattr(script.sys, "argv", ["probe", "--resume", "--probe", "--audio", str(audio), "--output", str(output)])
    assert script.main() == 1
    assert "details suppressed" in capsys.readouterr().err
