import json

import httpx
import pytest

from contextvoice.decision import Decider, DecisionContext, EmpiricalCalibration
from contextvoice.decision.policy import offered
from contextvoice.decision.typesafe import (
    ENDPOINT,
    MODEL,
    TypeSafeBackend,
    TypeSafeBudget,
    TypeSafeLimits,
    build_request,
    parse_response,
)
from contextvoice.types import Span


def reply(*, action="substitute", index=1, score=0.99):
    return {"model": MODEL, "answers": {
        "selection": {"type": "choice", "choice": f"o{index}",
                      "probabilities": {"o0": 1-score, "o1": score}, "confidence": 0.98},
        "action": {"type": "choice", "choice": action,
                   "probabilities": {k: float(k == action) for k in ("keep", "ask", "substitute")},
                   "confidence": 1}}, "usage": {"input_tokens": 500}}


@pytest.fixture
def span():
    return Span("use state", 0, 1)


@pytest.fixture
def budget(tmp_path):
    return TypeSafeBudget(ledger=tmp_path / "spend.jsonl", lock=tmp_path / "spend.lock")


def backend(budget, monkeypatch, data=None, *, status=200):
    monkeypatch.setenv("TYPESAFE_KEY", "synthetic-test-secret")

    def handler(request):
        assert str(request.url) == ENDPOINT
        assert request.headers["authorization"] == "Bearer synthetic-test-secret"
        return httpx.Response(status, json=reply() if data is None else data)

    return TypeSafeBackend(client=httpx.Client(transport=httpx.MockTransport(handler)), budget=budget)


def test_provider_score_cannot_autosubstitute(span, budget, monkeypatch):
    api = backend(budget, monkeypatch)
    result = Decider(api).decide(span, ["useState"])
    assert result.action == "ask" and result.choice == span.heard
    assert result.p is None and result.raw_score == 0.99 and not result.calibrated
    assert api.last_observation["requested_action"] == "substitute"


@pytest.mark.parametrize("action", ["keep", "ask", "substitute"])
def test_action_mapping(span, budget, monkeypatch, action):
    api = backend(budget, monkeypatch, reply(action=action))
    proposal = api.propose(span, offered(span, ["useState"]), DecisionContext())
    assert proposal.index == (0 if action == "keep" else 1)
    assert proposal.abstain == (action == "ask")
    assert proposal.probability is None and proposal.calibration_id is None


def test_empirical_calibration_only_and_ask_veto(span, budget, monkeypatch):
    api = backend(budget, monkeypatch)
    cal = EmpiricalCalibration.from_dict({"schema": 1, "method": "empirical_bins",
        "backend_id": api.backend_id,
        "source": {"dataset": "synthetic-test", "groups": ["fixture"], "split": "calibration"},
        "bins": [{"lower": 0, "upper": 1, "correct": 100, "count": 100}]})
    assert Decider(api, calibration=cal).decide(span, ["useState"]).action == "substitute"
    api.client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=reply(action="ask"))))
    assert Decider(api, calibration=cal).decide(span, ["useState"]).action == "ask"


def test_missing_key_no_dispatch(span, budget, monkeypatch):
    monkeypatch.delenv("TYPESAFE_KEY", raising=False)
    api = TypeSafeBackend(budget=budget)
    assert api.propose(span, offered(span, ["useState"]), DecisionContext()).reason == "typesafe_key_missing"
    assert not budget.ledger.exists()


@pytest.mark.parametrize("status", [301, 401, 422, 429, 500, 529])
def test_http_failure_sanitized(span, budget, monkeypatch, status, capsys):
    api = backend(budget, monkeypatch, {"error": "PRIVATE secret synthetic-test-secret"}, status=status)
    result = Decider(api).decide(span, ["useState"])
    assert result.action == "keep" and result.reason == "typesafe_http_failure"
    assert "PRIVATE" not in json.dumps(api.last_observation)
    assert "PRIVATE" not in budget.ledger.read_text() and "secret" not in budget.ledger.read_text()
    assert capsys.readouterr() == ("", "")
    assert budget._spent() > 0  # Unknown charge retains reservation, never retries.


@pytest.mark.parametrize("mutate", [
    lambda d: d.update(model="jev-latest"),
    lambda d: d["answers"]["selection"].update(choice="other"),
    lambda d: d["answers"]["selection"].update(probabilities={"o0": 0.1, "o1": 0.1}),
    lambda d: d["answers"]["selection"].update(probabilities={"o0": True, "o1": 0}),
    lambda d: d["answers"]["selection"].update(confidence=float("nan")),
    lambda d: d["answers"].update(extra={}),
    lambda d: d["answers"]["selection"].update(choice="o0"),
])
def test_reject_bad_schema(mutate):
    data = reply()
    mutate(data)
    with pytest.raises((TypeError, ValueError)):
        parse_response(data, 2)


def test_schema_failure_preserves_heard(span, budget, monkeypatch):
    api = backend(budget, monkeypatch, {"model": "PRIVATE"})
    result = Decider(api).decide(span, ["useState"])
    assert result.choice == span.heard and result.reason == "typesafe_transport_or_schema_failure"
    assert "PRIVATE" not in json.dumps(api.last_observation)


def test_transport_exception_sanitized(span, budget, monkeypatch):
    monkeypatch.setenv("TYPESAFE_KEY", "synthetic-test-secret")

    def fail(request):
        raise RuntimeError("PRIVATE synthetic-test-secret")

    api = TypeSafeBackend(budget=budget, client=httpx.Client(transport=httpx.MockTransport(fail)))
    assert Decider(api).decide(span, ["useState"]).reason == "typesafe_transport_or_schema_failure"
    assert budget._spent() > 0
    assert "PRIVATE" not in json.dumps(api.last_observation)


def test_size_limits_no_reservation(span, budget, monkeypatch):
    api = backend(budget, monkeypatch)
    ctx = DecisionContext(transcript="x" * 6001)
    assert api.propose(span, offered(span, ["useState"]), ctx).reason == "typesafe_input_or_budget_limit"
    assert not budget.ledger.exists()
    with pytest.raises(ValueError):
        build_request(span, offered(span, ["x" * 6001]), DecisionContext(), TypeSafeLimits())


def test_response_limit(span, budget, monkeypatch):
    api = backend(budget, monkeypatch, {"unexpected": "x" * 16001})
    assert Decider(api).decide(span, ["useState"]).action == "keep"


def test_budget_reservations_and_settlement(budget):
    ticket = budget.reserve(1000)
    assert budget._spent() == ticket[1]
    budget.settle(ticket, 500)
    assert budget._spent() == pytest.approx(500 * 0.042 / 1e6)
    rows = [json.loads(row) for row in budget.ledger.read_text().splitlines()]
    assert [row["status"] for row in rows] == ["reserved", "settled"]
    assert all(row["tag"] == "s3-y-jev" for row in rows)


def test_budget_cap_and_corruption(tmp_path):
    ledger = tmp_path / "spend.jsonl"
    budget = TypeSafeBudget(ledger=ledger, lock=tmp_path / "lock", budget_usd=0.00001)
    with pytest.raises(ValueError):
        budget.reserve(6000)
    ledger.write_text('{"cost_usd": NaN}')
    with pytest.raises(ValueError):
        budget.reserve(10)


@pytest.mark.parametrize("kwargs", [{"input_bytes": 6001}, {"timeout": float("nan")},
                                   {"budget_usd": 1.1}, {"max_candidates": True}])
def test_invalid_limits(kwargs):
    with pytest.raises(ValueError):
        TypeSafeLimits(**kwargs)
