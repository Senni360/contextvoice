from contextlib import contextmanager
from threading import RLock
from types import SimpleNamespace

import numpy as np
import pytest
from filelock import Timeout

from contextvoice.acoustic_verify import proposal_bridge as bridge
from contextvoice.types import Transcript

RAW = "rename cloud now"
SPAN = {"start": 7, "end": 12, "heard": "cloud", "proposed": "Claude"}


class FakeEngine:
    effective_device = "cuda"
    model = "turbo"
    language = "en"

    def __init__(self):
        self._mutex = RLock()
        self.active = False
        self.sessions = 0

    @contextmanager
    def session(self):
        self.active = True
        self.sessions += 1
        try:
            yield self
        finally:
            self.active = False

    def _ensure_backend(self):
        assert self.active
        return SimpleNamespace(model=SimpleNamespace(compute_type="float16"))


@pytest.fixture
def setup(monkeypatch):
    events = []

    @contextmanager
    def lock(*, timeout):
        events.append("locked")
        try:
            yield
        finally:
            events.append("released")

    class Scorer:
        def __init__(self, backend, batch_size):
            assert events[-1] == "locked"

        def score(self, audio, texts, *, include_silence):
            assert include_silence is False
            events.append(tuple(texts))
            rows = []
            for i, text in enumerate(dict.fromkeys(texts)):
                rows.append(
                    {
                        "text": text,
                        "tokens": [1, i + 2, 9],
                        "audio_logprobs": [-0.1, -2.0 if i == 0 else -0.2, -0.1],
                    }
                )
            return {"scores": rows, "latency_ms": 3.0}

    monkeypatch.setattr(bridge, "gpu_lock", lock)
    monkeypatch.setattr(bridge, "ForcedWhisperScorer", Scorer)
    return FakeEngine(), events


def test_lazy_guarded_exact_rewrite_and_cached_evidence(setup):
    engine, events = setup
    callback = bridge.make_proposal_callback(np.zeros(16000, np.float32), Transcript(RAW), engine)
    assert not events and engine.sessions == 0
    first = callback(SPAN)
    assert first["measured"] and first["accepted"]
    assert events == ["locked", (RAW, "rename Claude now"), "released"]
    assert not engine.active and engine.sessions == 1
    first["accepted"] = False
    assert callback(SPAN)["accepted"] is True
    assert callback.summary()["scoring_ms"] == 3
    assert "cloud" not in repr(callback) and "Claude" not in repr(callback)


def test_batch_two_disjoint_proposals_one_session(setup):
    engine, events = setup
    other = {"start": 13, "end": 16, "heard": "now", "proposed": "later"}
    callback = bridge.make_proposal_callback(
        np.zeros(100, np.float32), RAW, engine, spans=[SPAN, other, SPAN]
    )
    assert engine.sessions == 1
    assert callback.summary()["measured"] == 2
    assert events[1] == (RAW, "rename Claude now", "rename cloud later")


@pytest.mark.parametrize(
    "span",
    [
        {**SPAN, "start": 8},
        {**SPAN, "heard": "wrong"},
        {**SPAN, "end": True},
        {**SPAN, "end": 100},
        {**SPAN, "proposed": None},
    ],
)
def test_stale_or_malformed_span_never_scores(setup, span):
    engine, events = setup
    result = bridge.make_proposal_callback(np.zeros(10, np.float32), RAW, engine)(span)
    assert not result["measured"] and not events


@pytest.mark.parametrize(
    "audio,status",
    [
        (np.zeros(480001, np.float32), "unsupported:audio_over_30s"),
        (np.zeros((2, 2), np.float32), "unsupported:invalid_audio"),
        (np.array([np.nan]), "unsupported:invalid_audio"),
        (np.array([1]), "unsupported:invalid_audio"),
        (np.zeros(0, np.float32), "unsupported:invalid_audio"),
    ],
)
def test_audio_bounds_abstain_without_model(setup, audio, status):
    engine, events = setup
    result = bridge.make_proposal_callback(audio, RAW, engine)(SPAN)
    assert result["status"] == status and not result["measured"] and not events


@pytest.mark.parametrize(
    "span",
    [
        {"start": 7, "end": 7, "heard": "", "proposed": "extra"},
        {**SPAN, "proposed": ""},
    ],
)
def test_insert_delete_do_not_treat_token_likelihood_as_audio_support(setup, span):
    engine, events = setup
    result = bridge.make_proposal_callback(np.zeros(10, np.float32), RAW, engine)(span)
    assert result["status"] == "unsupported:insertion_or_deletion" and not events


def test_negative_evidence_is_measured_veto(setup):
    engine, _ = setup
    callback = bridge.make_proposal_callback(
        np.zeros(10, np.float32),
        RAW,
        engine,
        config=bridge.ProposalAcousticConfig(min_mean_delta=10),
    )
    result = callback(SPAN)
    assert result["measured"] is True and result["accepted"] is False


def test_gpu_busy_abstains_sanitized(setup, monkeypatch):
    engine, _ = setup

    @contextmanager
    def busy(**kwargs):
        raise Timeout("private-transcript-sentinel")
        yield

    monkeypatch.setattr(bridge, "gpu_lock", busy)
    result = bridge.make_proposal_callback(np.zeros(10, np.float32), RAW, engine)(SPAN)
    assert result["status"] == "unavailable:gpu_busy"
    assert "private-transcript-sentinel" not in str(result)
    assert engine.sessions == 0


def test_model_error_abstains_and_releases_session(setup, monkeypatch):
    engine, events = setup

    def fail(*args, **kwargs):
        raise RuntimeError("private-transcript-sentinel")

    monkeypatch.setattr(bridge.ForcedWhisperScorer, "score", fail)
    callback = bridge.make_proposal_callback(np.zeros(10, np.float32), RAW, engine)
    result = callback(SPAN)
    assert result["status"] == "fallback:acoustic_error" and not engine.active
    assert events[-1] == "released"
    assert "private-transcript-sentinel" not in repr(callback)


def test_cpu_unsupported_and_proposal_limit(setup):
    engine, events = setup
    engine.effective_device = "cpu"
    callback = bridge.make_proposal_callback(
        np.zeros(10, np.float32), RAW, engine, config=bridge.ProposalAcousticConfig(max_proposals=1)
    )
    assert callback(SPAN)["status"].startswith("unsupported:")
    assert not events
    assert callback({**SPAN, "proposed": "other"})["status"] == "unsupported:proposal_limit"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_proposals": 0},
        {"batch_size": 9},
        {"min_mean_delta": float("nan")},
        {"max_text_chars": True},
        {"lock_timeout": -1},
        {"following_tokens": 17},
    ],
)
def test_config_rejects_unbounded_or_nonfinite(kwargs):
    with pytest.raises(ValueError):
        bridge.ProposalAcousticConfig(**kwargs)


@pytest.mark.parametrize(
    "text,hint,expected",
    [
        ("please change the code now", None, "en"),
        ("ik wil de functie aanpassen", None, "nl"),
        ("ik wil de code change the function now", None, "mixed"),
        ("useState AuthProvider", None, "undetermined"),
        (RAW, "nl", "nl"),
        (RAW, "mixed", "mixed"),
        (RAW, "undetermined", "undetermined"),
    ],
)
def test_language_strata(text, hint, expected):
    assert bridge.language_stratum(text, hint) == expected


@pytest.mark.parametrize("language", ["nl", "mixed", "undetermined"])
def test_nonenglish_clip_abstains_before_english_teacher_forcing(setup, language):
    engine, events = setup
    callback = bridge.make_proposal_callback(
        np.zeros(10, np.float32), RAW, engine, language=language
    )
    result = callback(SPAN)
    assert result["status"] == "unsupported:language_" + language
    assert result["measured"] is False and not events
    assert callback.summary()["language"] == language


def test_actual_gate_consumes_callback_mapping(setup):
    from contextvoice.resolve.proposal_gate import gate, proposal_spans

    engine, _ = setup
    proposed = "rename Claude now"
    callback = bridge.make_proposal_callback(
        np.zeros(10, np.float32), RAW, engine, spans=proposal_spans(RAW, proposed)
    )
    result = gate(RAW, proposed, {"terms": [{"text": "Claude"}]}, acoustic=callback)
    decision = result.decisions[0]
    assert decision.acoustic.measured is True and decision.acoustic.accepted is True
    assert decision.acoustic.audio_mean_delta == callback(SPAN)["audio_mean_delta"]


def test_invalid_span_iterator_is_bounded(setup):
    engine, events = setup
    callback = bridge.make_proposal_callback(
        np.zeros(10, np.float32), RAW, engine, config=bridge.ProposalAcousticConfig(max_proposals=2)
    )

    def invalid():
        yield {"bad": "span"}
        yield {"bad": "span"}
        raise AssertionError("must not consume unbounded invalid spans")

    callback.prepare(invalid())
    assert not events


def test_case_only_proposal_needs_no_teacher_forcing(setup):
    engine, events = setup
    callback = bridge.make_proposal_callback(np.zeros(10, np.float32), RAW, engine)
    result = callback({**SPAN, "proposed": "CLOUD"})
    assert result["status"] == "skipped:case_only" and result["measured"] is False
    assert not events
