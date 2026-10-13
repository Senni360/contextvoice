"""Candidate-only selection with abstention; never mutates pipeline/fusion types."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import replace

from contextvoice.types import Candidate, ContextBundle, RichTranscript, Span

from .backends import HeardFirstBackend
from .calibration import EmpiricalCalibration
from .contracts import Backend, Decision, DecisionContext, Proposal, Thresholds, unit


def offered(span: Span, candidates: Sequence[Candidate | str] | None) -> tuple[Candidate, ...]:
    if not isinstance(span, Span) or not isinstance(span.heard, str):
        raise TypeError("span must be a Span with string heard text")
    # Missing heard confidence is unknown, not invented certainty. Preserve an
    # original heard candidate below when supplied (including its score/source).
    options = [Candidate(span.heard, 0.0, "asr")]
    seen = {span.heard}
    found_heard = False
    for item in span.candidates if candidates is None else candidates:
        candidate = Candidate(item, 0.0, "context") if isinstance(item, str) else item
        if not isinstance(candidate, Candidate) or not isinstance(candidate.text, str):
            raise TypeError("candidates must contain Candidate objects or strings")
        unit(candidate.score, "candidate score")
        if candidate.text == span.heard and not found_heard:
            options[0] = candidate
            found_heard = True
        elif candidate.text not in seen and candidate.text.strip():
            options.append(candidate)
            seen.add(candidate.text)
    return tuple(options)


class Decider:
    def __init__(
        self,
        backend: Backend | None = None,
        *,
        thresholds: Thresholds | None = None,
        calibration: EmpiricalCalibration | None = None,
    ):
        self.backend = backend or HeardFirstBackend()
        self.thresholds = thresholds or Thresholds()
        self.calibration = calibration
        if calibration is not None and calibration.backend_id != self.backend.backend_id:
            raise ValueError("calibration belongs to a different backend/model")

    def decide(
        self,
        span: Span,
        candidates: Sequence[Candidate | str] | None = None,
        ctx: ContextBundle | DecisionContext | None = None,
    ) -> Decision:
        options = offered(span, candidates)
        context = (
            ctx
            if isinstance(ctx, DecisionContext)
            else DecisionContext(ctx if ctx is not None else ContextBundle())
        )
        if not isinstance(context.context, ContextBundle) or not isinstance(
            context.transcript, str
        ):
            raise TypeError("ctx must be ContextBundle or DecisionContext")
        if len(options) == 1:
            return Decision(
                span.heard, None, "keep", backend=self.backend.backend_id, reason="no_alternatives"
            )
        try:
            proposal = self.backend.propose(span, options, context)
            if not isinstance(proposal, Proposal) or type(proposal.index) is not int:
                raise ValueError("invalid proposal")
            if not 0 <= proposal.index < len(options):
                raise ValueError("proposal outside offered candidates")
            for name in ("score", "margin", "probability"):
                value = getattr(proposal, name)
                if value is not None:
                    unit(value, name)
            if proposal.probability is not None and not proposal.calibration_id:
                raise ValueError("probability without calibration provenance")
        except Exception:  # noqa: BLE001 - provider failures must preserve heard, without secrets
            # Never expose exception/prompt/provider text: it may include secrets.
            return Decision(
                span.heard, None, "keep", backend=self.backend.backend_id, reason="backend_failure"
            )
        if proposal.index == 0:
            return Decision(
                span.heard,
                proposal.probability,
                "keep",
                calibration_id=proposal.calibration_id,
                backend=self.backend.backend_id,
                reason=proposal.reason,
            )
        p, calibration_id = proposal.probability, proposal.calibration_id
        enough_data = p is not None  # trained backend owns its sample-size validation
        if self.calibration is not None and proposal.score is not None:
            item = self.calibration.lookup(proposal.score)
            if item is not None:
                p, calibration_id = item.p, self.calibration.calibration_id
                enough_data = item.count >= self.thresholds.min_calibration_count
            else:
                p, calibration_id, enough_data = None, None, False
        suggested = options[proposal.index].text
        margin_ok = self.thresholds.min_margin == 0 or (
            proposal.margin is not None and proposal.margin >= self.thresholds.min_margin
        )
        if (
            not proposal.abstain
            and self.thresholds.auto_substitute
            and p is not None
            and enough_data
            and margin_ok
            and p >= self.thresholds.substitute_p
        ):
            action, choice, reason = "substitute", suggested, "above_substitute_threshold"
        elif (p is not None and p >= self.thresholds.ask_p) or (
            p is None and self.thresholds.show_uncalibrated
        ):
            action, choice = "ask", span.heard
            reason = (
                "uncalibrated"
                if p is None
                else "insufficient_calibration_samples"
                if not enough_data
                else "ambiguous_margin"
                if not margin_ok
                else "abstained"
            )
        else:
            action, choice, reason = "keep", span.heard, "below_ask_threshold"
        return Decision(
            choice,
            p,
            action,
            suggested=suggested,
            candidate_index=proposal.index,
            raw_score=proposal.score,
            calibration_id=calibration_id,
            backend=self.backend.backend_id,
            reason=reason,
        )


def decide(
    span: Span,
    candidates: Sequence[Candidate | str] | None = None,
    ctx: ContextBundle | DecisionContext | None = None,
    *,
    backend: Backend | None = None,
    thresholds: Thresholds | None = None,
    calibration: EmpiricalCalibration | None = None,
) -> Decision:
    return Decider(backend, thresholds=thresholds, calibration=calibration).decide(
        span, candidates, ctx
    )


def apply_decisions(
    rich: RichTranscript,
    ctx: ContextBundle | None = None,
    *,
    decider: Decider | None = None,
    decisions: list[Decision] | None = None,
) -> RichTranscript:
    """Return a same-subtype transcript with safe first candidates and unchanged evidence.

    Ask/keep put the exact heard string first. Original alternatives remain for
    annotation/UI; their scores stay raw. Optional decisions collects UI metadata
    (action, suggestion, p), since shared Span has no decision fields.
    """
    if not isinstance(rich, RichTranscript):
        raise TypeError("rich must be RichTranscript")
    decider = decider or Decider()
    context = DecisionContext(
        ctx if ctx is not None else ContextBundle(), rich.base.text if rich.base is not None else ""
    )
    updated = copy.copy(rich)
    updated.spans = []
    for span in rich.spans:
        result = decider.decide(span, ctx=context)
        if decisions is not None:
            decisions.append(result)
        originals = offered(span, span.candidates)
        winner = (
            originals[result.candidate_index] if result.action == "substitute" else originals[0]
        )
        # Probability lives in Decision, never in Candidate.score (legacy/raw field).
        candidates = [winner, *(c for c in originals if c.text != winner.text)]
        updated.spans.append(replace(span, candidates=candidates))
    return updated
