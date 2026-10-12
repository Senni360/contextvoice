"""Offline review regressions; strict xfails are actionable component-owner fixes.

Only synthetic secret sentinels are used. GPU lifetime checks use fake backends
and an in-memory guard, never CUDA or the shared GPU lock.
"""

import builtins
import importlib.util
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from contextvoice.asr import ParakeetEngine, WhisperEngine
from contextvoice.asr.parakeet import timestamped_words
from contextvoice.asr.whisper import context_hints
from contextvoice.context import CollectOptions, collect, spoken_forms, to_dict


@pytest.mark.xfail(strict=True, reason="R1: Windows junctions escape repository bounds")
@pytest.mark.skipif(os.name != "nt", reason="Windows junction reproduction")
def test_repo_rejects_directory_junction(tmp_path):
    root = tmp_path / "repo"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (outside / "external.py").write_text("OutsideReviewSentinel = 1", encoding="utf-8")
    link = root / "linked"
    result = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(outside)],
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, "Cannot create synthetic directory junction"
    try:
        assert link.is_junction() and not link.is_symlink()
        assert "OutsideReviewSentinel" not in json.dumps(to_dict(collect(repo=root)))
    finally:
        # Unlink only the junction itself; never recurse into the external target.
        os.rmdir(link)


@pytest.mark.xfail(strict=True, reason="R2: multiline secret values survive line redaction")
@pytest.mark.parametrize(
    "payload",
    [
        '{"api_key":\n "SyntheticReviewSecretValue",\n "visible": "SafeReviewThing"}',
        "password: |\n  SyntheticReviewSecretValue\nvisible: SafeReviewThing",
    ],
)
def test_multiline_secret_values_are_redacted(payload):
    bundle = collect(markdown=payload)
    assert "SafeReviewThing" in {term.text for term in bundle.terms}
    assert "SyntheticReviewSecretValue" not in json.dumps(to_dict(bundle))


@pytest.mark.xfail(strict=True, reason="R3: auto CPU imports torch before selecting device")
@pytest.mark.parametrize("engine_cls", [WhisperEngine, ParakeetEngine])
def test_auto_cpu_does_not_require_torch(monkeypatch, engine_cls):
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "torch":
            raise ModuleNotFoundError("Synthetic CPU-only environment has no torch")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setitem(sys.modules, "faster_whisper", NS(WhisperModel=lambda *a, **k: NS()))
    monkeypatch.setitem(
        sys.modules, "onnxruntime", NS(get_available_providers=lambda: ["CPUExecutionProvider"])
    )
    monkeypatch.setitem(
        sys.modules, "onnx_asr", NS(load_model=lambda *a, **k: NS(with_timestamps=lambda: NS()))
    )
    engine_cls(device="auto")._load_backend()


@pytest.mark.xfail(strict=True, reason="R3: auto defaults to CPU-incompatible float16")
def test_auto_whisper_uses_cpu_compatible_compute(monkeypatch):
    @contextmanager
    def guard(**kwargs):
        yield

    monkeypatch.setattr("contextvoice.util.gpu_lock", guard)

    def cpu_factory(*args, **kwargs):
        assert kwargs["compute_type"] in {"default", "auto", "int8", "float32"}
        return NS(transcribe=lambda *a, **k: (iter([]), NS()))

    WhisperEngine(device="auto", backend_factory=cpu_factory).transcribe(np.zeros(16, np.float32))


@pytest.mark.xfail(
    strict=True, reason="R4: conversion failure retains suspended generator past GPU unlock"
)
def test_word_conversion_failure_releases_backend_inside_lock(monkeypatch):
    state = {"depth": 0, "destroyed_under_lock": None}

    @contextmanager
    def guard(**kwargs):
        state["depth"] += 1
        try:
            yield
        finally:
            state["depth"] -= 1

    class Backend:
        def transcribe(self, *args, **kwargs):
            def segments():
                # Keep a backend reference in this suspended generator, as a native
                # streaming backend does; conversion fails before exhaustion.
                assert self is not None
                yield NS(
                    text="hello", words=[NS(word="hello", start=0, end=0.1, probability="invalid")]
                )

            return segments(), NS()

        def __del__(self):
            state["destroyed_under_lock"] = state["depth"] > 0

    monkeypatch.setattr("contextvoice.util.gpu_lock", guard)
    engine = WhisperEngine(device="cuda", backend_factory=lambda *a, **k: Backend())
    with pytest.raises(ValueError):
        engine.transcribe(np.zeros(1600, np.float32))
    assert not engine.loaded
    assert state["destroyed_under_lock"] is True


@pytest.mark.xfail(
    strict=True, reason="R5: frequent prose eliminates coding names from bounded hints"
)
def test_frequent_prose_does_not_remove_identifier_from_hints():
    bundle = collect(
        markdown="documentation " * 50 + "useState", options=CollectOptions(max_terms=1)
    )
    _, hints = context_hints(bundle)
    assert hints == "useState"


@pytest.mark.xfail(strict=True, reason="R6: generated/minified files need default exclusion")
def test_generated_assets_do_not_supply_terms(tmp_path):
    (tmp_path / "bundle.min.js").write_text("GeneratedReviewNoise " * 20, encoding="utf-8")
    (tmp_path / "api.generated.ts").write_text("GeneratedReviewNoise " * 20, encoding="utf-8")
    (tmp_path / "app.ts").write_text("SafeReviewIdentifier = 1", encoding="utf-8")
    result = json.dumps(to_dict(collect(repo=tmp_path)))
    assert "SafeReviewIdentifier" in result
    assert "GeneratedReviewNoise" not in result


@pytest.mark.xfail(strict=True, reason="R8: alphabetic traversal spends file cap before source")
def test_bounded_repo_collection_prioritizes_source_over_docs(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "src").mkdir()
    (tmp_path / "docs/a.md").write_text("ProseReviewThing", encoding="utf-8")
    (tmp_path / "docs/b.md").write_text("ProseReviewThing", encoding="utf-8")
    (tmp_path / "src/core.py").write_text("CriticalReviewIdentifier = 1", encoding="utf-8")
    bundle = collect(repo=tmp_path, options=CollectOptions(max_files=2))
    assert "CriticalReviewIdentifier" in {term.text for term in bundle.terms}


def test_context_collection_imports_no_models_or_config(tmp_path):
    code = """
import sys
from contextvoice.context import collect
collect(markdown="useState in AuthProvider.tsx")
assert not ({"torch", "onnxruntime", "faster_whisper", "contextvoice.config", "contextvoice.llm"} & set(sys.modules))
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)


def test_explicit_cpu_does_not_take_gpu_lock(monkeypatch):
    monkeypatch.setattr(
        "contextvoice.util.gpu_lock", lambda **k: pytest.fail("CPU acquired GPU lock")
    )
    engine = WhisperEngine(
        device="cpu",
        backend_factory=lambda *a, **k: NS(transcribe=lambda *a, **k: (iter([]), NS())),
    )
    engine.transcribe(np.zeros(1600, np.float32))
    assert engine.loaded
    engine.close()
    engine.close()
    assert not engine.loaded


def test_collected_acronym_and_filename_forms_reach_hint_boundary():
    bundle = collect(markdown="HTTPClient AuthProvider.tsx API")
    found = {term.text: term for term in bundle.terms}
    assert "h t t p client" in found["HTTPClient"].spoken_forms
    assert "auth provider dot t s x" in found["AuthProvider.tsx"].spoken_forms
    assert "a p i" in spoken_forms("API")
    _, hints = context_hints(bundle)
    assert all(name in hints for name in found)


def test_parakeet_missing_confidence_and_inferred_end_are_contract_sentinels():
    words = timestamped_words(
        NS(tokens=[" hello", " world"], timestamps=[0.1, 0.2], logprobs=None), 20
    )
    assert words[0].end == 0.2 and words[1].end == 20
    assert all(word.prob == 1 for word in words)
    assert timestamped_words(NS(text="unaligned"), 20) == []


@pytest.mark.parametrize(
    "spoken,expected",
    [
        ("h t t p client", "HTTPClient"),
        ("auth provider dot t s x", "AuthProvider.tsx"),
        ("a p i", "API"),
        ("read me dot m d", "README.md"),
        ("parse u r l 2 value", "parseURL2Value"),
        ("sequel client", "SQLClient"),
        ("xml parser", "XMLParser"),
    ],
)
def test_collected_forms_match_with_real_offline_g2p(spoken, expected):
    pytest.importorskip("phonemizer")
    pytest.importorskip("espeakng_loader")
    from contextvoice.phonetics import PhoneLexicon, g2p

    bundle = collect(
        markdown="HTTPClient HTTPServer AuthProvider.tsx AuthProvider API APIClient SQLClient XMLParser README.md parseURL2Value"
    )
    found = PhoneLexicon(bundle).search(g2p(spoken))
    assert found and found[0].text == expected


@pytest.mark.xfail(strict=True, reason="R7: app drops auto and instantiates CUDA-default engines")
def test_app_lazy_adapter_preserves_auto_device(monkeypatch):
    own_root = Path(__file__).resolve().parents[2]
    source = own_root / "src/contextvoice/app/pipeline.py"
    if not source.is_file():
        source = own_root.parent / "app/src/contextvoice/app/pipeline.py"
    if not source.is_file():
        pytest.skip("App source not merged or available in sibling worktree")
    spec = importlib.util.spec_from_file_location("review_app_pipeline", source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_symbol", lambda targets: lambda device="cuda": NS(device=device))
    assert module._LazyEngine(["contextvoice.asr:WhisperEngine"], "auto")._get().device == "auto"
