"""Per-span contracts; an unknown probability is None, never a heuristic score."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Protocol

from contextvoice.types import Candidate, ContextBundle, Span


def unit(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise TypeError(f"{name} must be a finite number in [0, 1]")
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    return float(value)


@dataclass(frozen=True)
class DecisionContext:
    context: ContextBundle = field(default_factory=ContextBundle)
    transcript: str = ""


@dataclass(frozen=True)
class Proposal:
    # Index into offered options; option 0 is always the exact heard string.
    index: int = 0
    score: float | None = None
    margin: float | None = None
    probability: float | None = None
    calibration_id: str | None = None
    reason: str = "heard_first"
    abstain: bool = False


class Backend(Protocol):
    backend_id: str

    def propose(
        self, span: Span, options: tuple[Candidate, ...], ctx: DecisionContext
    ) -> Proposal: ...


@dataclass(frozen=True)
class Decision:
    """choice is safe output text; ask preserves heard and exposes suggested separately.

    p describes correctness of suggested (or choice when there is no suggestion).
    Tuple unpacking implements the compact ``choice, p = decide(...)`` API.
    """

    choice: str
    p: float | None
    action: Literal["keep", "ask", "substitute"]
    suggested: str | None = None
    candidate_index: int = 0
    raw_score: float | None = None
    calibration_id: str | None = None
    backend: str = "heard-first"
    reason: str = "heard_first"

    @property
    def calibrated(self) -> bool:
        return self.p is not None and self.calibration_id is not None

    @property
    def text(self) -> str:
        return self.choice

    def __iter__(self):
        yield self.choice
        yield self.p


@dataclass(frozen=True)
class Thresholds:
    substitute_p: float = 0.98
    ask_p: float = 0.20
    min_margin: float = 0.05
    min_calibration_count: int = 20
    show_uncalibrated: bool = True
    auto_substitute: bool = True

    def __post_init__(self):
        for name in ("substitute_p", "ask_p", "min_margin"):
            unit(getattr(self, name), name)
        if self.ask_p > self.substitute_p:
            raise ValueError("ask_p must not exceed substitute_p")
        if type(self.min_calibration_count) is not int or self.min_calibration_count < 1:
            raise ValueError("min_calibration_count must be a positive integer")
        if type(self.show_uncalibrated) is not bool or type(self.auto_substitute) is not bool:
            raise ValueError("policy switches must be booleans")
