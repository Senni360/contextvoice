import numpy as np
import pytest

from contextvoice.asr.hybrid import HybridConfig, HybridEngine, merge, route
from contextvoice.types import ContextBundle, Term, Transcript, WordHyp


class Stub:
    def __init__(self, value):
        self.value, self.calls = value, []

    def transcribe(self, audio, ctx=None):
        self.calls.append(ctx)
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


def uncertain(text="use clank here"):
    return Transcript(text, [WordHyp("clank", 0, 1, 0.1)], engine="whisper")


def test_opt_in_and_failure_keep_heard():
    local, cloud = Stub(uncertain()), Stub(RuntimeError("private provider details"))
    ctx = ContextBundle(terms=[Term("Clang")])
    engine = HybridEngine(local, cloud)
    assert engine.transcribe(np.zeros(160), ctx).text == local.value.text
    assert cloud.calls == [] and local.calls == [None]
    assert engine.last_result.cloud_status == "disabled"
    engine.allow_cloud = True
    assert engine.transcribe(np.zeros(160), ctx).text == local.value.text
    assert engine.last_result.cloud_status == "failed"
    assert engine.last_result.heard is local.value


def test_ranked_context_and_no_fabricated_timings():
    ctx = ContextBundle(terms=[Term("Clang")])
    local, cloud = Stub(uncertain()), Stub(Transcript("use Clang here"))
    engine = HybridEngine(local, cloud, allow_cloud=True)
    output = engine.transcribe(np.zeros(160), ctx)
    assert output.text == "use Clang here"
    assert output.words == [] and output.nbest == []
    assert cloud.calls == [ctx]
    assert engine.last_result.timings_ms["total"] > 0


def test_confident_no_candidate_and_missing_confidence_stay_local():
    cfg = HybridConfig(route_candidates=False)
    assert not route(Transcript("ordinary sentence"), None, cfg).escalate
    assert route(uncertain(), None, cfg).escalate
    assert not route(Transcript("", [WordHyp("", 0, 1, 0.1)]), None).escalate


@pytest.mark.parametrize("cloud", [None, Transcript("")])
def test_empty_cloud_keeps_original(cloud):
    local = uncertain()
    assert merge(local, cloud, ContextBundle(terms=[Term("Clang")])) is local


def test_scoped_merge_preserves_prose_negation_and_rejects_insertions():
    ctx = ContextBundle(terms=[Term("Clang"), Term("XML")])
    local = Transcript("please use clank,  not xml today.")
    cfg = HybridConfig(merge_mode="context")
    assert merge(local, Transcript("Please use Clang, not XML tomorrow."), ctx, cfg).text == "please use Clang,  not XML today."
    assert merge(Transcript("use clank"), Transcript("not Clang"), ctx, cfg).text == "use clank"
    assert merge(Transcript("use this"), Transcript("use Clang this"), ctx, cfg).text == "use this"


def test_factory_is_lazy_and_warmup_never_dispatches_cloud(monkeypatch):
    from contextvoice.asr.hybrid import WhisperHybridEngine
    factory = WhisperHybridEngine(device="cpu")
    assert factory.cloud_engine is None and not factory.local_engine.loaded
    assert factory.needs_context_for_routing and not hasattr(factory, "session")
    factory.local_engine = Stub(uncertain())
    factory.cloud_engine = Stub(Transcript("changed"))
    factory.allow_cloud = True
    assert factory.warmup(np.zeros(160)).text == "use clank here"
    assert factory.cloud_engine.calls == []


def test_real_frozen_candidate_routes_without_word_probabilities():
    decision = route(Transcript("rename auth provider"), ContextBundle(terms=[Term("AuthProvider")]))
    assert decision.escalate and "AuthProvider" in decision.candidates


def test_invalid_config():
    with pytest.raises(ValueError):
        HybridConfig(low_word_prob=float("nan"))


def test_optional_verified_span_only_vetoes_matching_uncertainty():
    from contextvoice.asr.hybrid import VerifiedSpan, Verification
    ctx = ContextBundle(terms=[Term("Clang")])
    local = uncertain()
    span = VerifiedSpan(4, 9, "clank", "Clang")
    assert not route(local, ctx, verified_spans=(span,)).escalate
    punctuated = Transcript("use clank, here", [WordHyp("clank,", 0, 1, .1)])
    assert not route(punctuated, ctx, verified_spans=(span,)).escalate
    assert route(local, ctx, verified_spans=(VerifiedSpan(0, 5, "wrong"),)).escalate
    more = Transcript("use clank oddity", [WordHyp("clank", 0, 1, .1), WordHyp("oddity", 1, 2, .1)])
    assert route(more, ctx, verified_spans=(span,)).escalate
    cloud = Stub(Transcript("unused"))
    engine = HybridEngine(Stub(local), cloud, allow_cloud=True)
    assert engine.transcribe(np.zeros(160), ctx, verification=Verification((span,), "frozen-research-opt-in")).text == "use Clang here"
    assert engine.last_result.heard is local and cloud.calls == []
    assert engine.last_result.verification_policy == "frozen-research-opt-in"


def test_factory_verifier_releases_session_before_cloud(monkeypatch):
    from contextlib import contextmanager
    from contextvoice.asr.hybrid import WhisperHybridEngine, Verification
    active = []
    class Local(Stub):
        @contextmanager
        def session(self):
            active.append(True)
            try:
                yield self
            finally:
                active.clear()
    class Cloud(Stub):
        def transcribe(self, audio, ctx=None):
            assert not active
            return super().transcribe(audio, ctx)
    def verify(audio, heard, ctx, local):
        assert active
        return Verification((), "frozen")
    engine = WhisperHybridEngine(device="cpu", verifier=verify, acoustic_policy="frozen")
    engine.local_engine = Local(uncertain())
    engine.cloud_engine = Cloud(Transcript("use Clang here"))
    engine.allow_cloud = True
    assert engine.transcribe(np.zeros(160), ContextBundle(terms=[Term("Clang")])).text == "use Clang here"
    assert not active
