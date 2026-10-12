from types import SimpleNamespace

import pytest

from contextvoice.fusion.adapters import PhoneticsAdapter, fallback_phone_distance


def test_strict_fallback_normalizes_spaces_stress_and_g():
    assert fallback_phone_distance("/ˈg ɔ d/", "ɡɔd") == 0
    assert fallback_phone_distance("", "") == 0
    assert fallback_phone_distance("k ɔ d", "k a d") == pytest.approx(1 / 3)


def test_default_adapter_discovers_worker_exports_and_caches_g2p(monkeypatch):
    calls = []

    def g2p(text):
        calls.append(text)
        return "k ɔ d"

    module = SimpleNamespace(g2p=g2p, phone_distance=lambda _a, _b: 0.123)
    monkeypatch.setattr("contextvoice.fusion.adapters.import_module", lambda _: module)
    adapter = PhoneticsAdapter()
    assert adapter.ipa("Claude") == "k ɔ d"
    assert adapter.ipa("Claude") == "k ɔ d" and calls == ["Claude"]
    assert adapter.distance("a", "b") == 0.123


def test_missing_worker_module_fails_closed(monkeypatch):
    def absent(_name):
        raise ModuleNotFoundError("not merged")

    monkeypatch.setattr("contextvoice.fusion.adapters.import_module", absent)
    adapter = PhoneticsAdapter()
    assert adapter.ipa("Claude") is None
    assert adapter.distance("a", "b") == 1


def test_unavailable_default_backend_fails_closed(monkeypatch):
    def missing(_text):
        raise RuntimeError("missing local eSpeak")

    monkeypatch.setattr(
        "contextvoice.fusion.adapters.import_module", lambda _: SimpleNamespace(g2p=missing)
    )
    adapter = PhoneticsAdapter()
    assert adapter.ipa("Claude") is None
    assert adapter.ipa("cloud") is None


def test_injected_backend_errors_are_not_silently_hidden():
    def broken(_text):
        raise RuntimeError("injected implementation failed")

    with pytest.raises(RuntimeError, match="injected"):
        PhoneticsAdapter(broken).ipa("Claude")


def test_injected_g2p_requires_a_string():
    with pytest.raises(TypeError, match="IPA string"):
        PhoneticsAdapter(lambda _: ["k"]).ipa("Claude")
