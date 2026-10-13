"""Small construction helpers for app/eval callers; no global backend state."""

from __future__ import annotations

from pathlib import Path

from .backends import ScoreBackend, TrainingBackend
from .calibration import EmpiricalCalibration
from .contracts import Thresholds
from .llm_backend import LLMBackend, LLMLimits
from .policy import Decider


def heard_first(*, show_hints: bool = True) -> Decider:
    """Offer candidate-only hints while preserving heard text on every span."""
    return Decider(
        ScoreBackend(), thresholds=Thresholds(auto_substitute=False, show_uncalibrated=show_hints)
    )


def trained(path: str | Path, *, thresholds: Thresholds | None = None) -> Decider:
    """Load once. Saved model veto/abstention cannot be weakened by thresholds."""
    return Decider(TrainingBackend.load(path), thresholds=thresholds)


def llm(
    model: str,
    *,
    limits: LLMLimits | None = None,
    thresholds: Thresholds | None = None,
    calibration: EmpiricalCalibration | None = None,
) -> Decider:
    """Optional paid/local candidate-only backend; uncalibrated proposals only ask."""
    return Decider(LLMBackend(model, limits=limits), thresholds=thresholds, calibration=calibration)
