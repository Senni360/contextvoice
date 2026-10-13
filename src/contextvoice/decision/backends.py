"""Cheap score proposals and lazy adapter to the training worker's JSON model."""

from __future__ import annotations

import hashlib
import importlib
from pathlib import Path

from contextvoice.types import Candidate, Span

from .calibration import strict_json
from .contracts import DecisionContext, Proposal, unit


class HeardFirstBackend:
    backend_id = "heard-first-v1"

    def propose(self, span, options, ctx) -> Proposal:
        return Proposal()


class ScoreBackend:
    """Propose by supplied candidate scores; scores are explicitly NOT probabilities."""

    backend_id = "candidate-score-v1"

    def propose(self, span, options, ctx) -> Proposal:
        if len(options) < 2:
            return Proposal(reason="no_alternatives")
        ranked = sorted(range(1, len(options)), key=lambda i: (-options[i].score, i))
        index = ranked[0]
        score = unit(options[index].score, "candidate score")
        runner = options[ranked[1]].score if len(ranked) > 1 else 0.0
        return Proposal(index=index, score=score, margin=score - runner, reason="raw_score")


class TrainingBackend:
    """Uses DecisionModel.load / extract_features / predict, without importing eagerly.

    The artifact's calibration is owned by the training worker. Its own decision
    can veto automatic substitution; this layer can impose tighter thresholds.
    """

    def __init__(self, model, extract_features, *, calibration_id: str, model_id: str):
        if not calibration_id or not model_id:
            raise ValueError("training adapter requires model and calibration identity")
        self.model = model
        self.extract_features = extract_features
        self.calibration_id = calibration_id
        self.backend_id = f"training:{model_id}"

    @classmethod
    def load(cls, path: str | Path) -> TrainingBackend:
        raw = Path(path).read_bytes()
        value = strict_json(raw.decode("utf-8"))
        # Do not silently promote an uncalibrated linear model to a probability.
        if not isinstance(value, dict) or not value.get("calibration"):
            raise ValueError("training artifact must contain fitted calibration")
        module = importlib.import_module("contextvoice.training")
        identity = hashlib.sha256(raw).hexdigest()
        return cls(
            module.DecisionModel.load(path),
            module.extract_features,
            calibration_id=identity,
            model_id=identity,
        )

    def propose(self, span: Span, options: tuple[Candidate, ...], ctx: DecisionContext) -> Proposal:
        if len(options) < 2:
            return Proposal(reason="no_alternatives")
        terms = {term.text for term in ctx.context.terms}
        eligible = [(i, c) for i, c in enumerate(options[1:], 1) if c.text in terms]
        if not eligible:
            return Proposal(reason="no_supported_context_candidate")
        result = self.model.decide(
            span, [c for _, c in eligible], ctx.context, transcript=ctx.transcript
        )
        if not isinstance(result, dict) or result.get("action") not in (
            "substitute",
            "abstain",
            "keep",
        ):
            raise ValueError("invalid trained decision")
        if result["action"] == "keep":
            if result.get("text") != span.heard:
                raise ValueError("trained keep must preserve heard")
            return Proposal(reason="trained_keep")
        scores = []
        for index, candidate in eligible:
            features = self.extract_features(
                span, candidate, ctx.context, transcript=ctx.transcript
            )
            probability = unit(self.model.predict(features), "trained probability")
            scores.append((probability, index))
        # Match DecisionModel's deterministic lexical tie break.
        scores.sort(key=lambda item: (-item[0], options[item[1]].text))
        probability, index = scores[0]
        suggested = result.get("candidate")
        if isinstance(suggested, Candidate):
            suggested = suggested.text
        if suggested != options[index].text or result.get("text") != (
            suggested if result["action"] == "substitute" else span.heard
        ):
            raise ValueError("trained decision must select the highest supported candidate")
        if unit(result.get("probability"), "trained decision probability") != probability:
            raise ValueError("trained decision/predict probability mismatch")
        runner = scores[1][0] if len(scores) > 1 else 0.0
        return Proposal(
            index=index,
            score=probability,
            margin=probability - runner,
            probability=probability,
            calibration_id=self.calibration_id,
            reason="trained_calibrated_probability",
            abstain=result["action"] == "abstain",
        )


class JevBackend:
    """Explicit skip: no supported Jev transport has been implemented or called."""

    backend_id = "jev-stub-v1"

    def propose(self, span, options, ctx) -> Proposal:
        from contextvoice.config import secret

        reason = "jev_not_implemented" if secret("JEV_API_KEY") else "jev_key_missing"
        return Proposal(reason=reason)
