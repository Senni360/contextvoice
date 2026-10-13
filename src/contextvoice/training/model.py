"""Small JSON logistic model. Inference needs only the Python standard library."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from contextvoice.types import Candidate, ContextBundle, Span

from .features import FEATURE_NAMES, FEATURE_VERSION, extract_features


def sigmoid(value: float) -> float:
    return 1 / (1 + math.exp(-max(-40.0, min(40.0, value))))


def _finite(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("model numbers must be numeric")
    if not math.isfinite(value):
        raise ValueError("model numbers must be finite")
    return float(value)


@dataclass
class DecisionModel:
    means: list[float]
    scales: list[float]
    weights: list[float]
    intercept: float
    calibration_slope: float = 1.0
    calibration_intercept: float = 0.0
    threshold: float = 1.000001  # Disabled unless supported by calibration evidence.
    ambiguity_margin: float = 0.05
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("means", "scales", "weights"):
            values = getattr(self, name)
            if len(values) != len(FEATURE_NAMES):
                raise ValueError("model vector length does not match feature contract")
            setattr(self, name, [_finite(v) for v in values])
        for name in (
            "intercept",
            "calibration_slope",
            "calibration_intercept",
            "threshold",
            "ambiguity_margin",
        ):
            setattr(self, name, _finite(getattr(self, name)))
        if any(s <= 0 for s in self.scales) or self.calibration_slope < 0:
            raise ValueError("scales must be positive and calibration monotone")
        if not 0 <= self.threshold <= 1.000001 or not 0 <= self.ambiguity_margin <= 1:
            raise ValueError("invalid decision thresholds")

    def raw_logit(self, features: Mapping[str, float]) -> float:
        if set(features) != set(FEATURE_NAMES):
            raise ValueError("features must exactly match feature_names")
        return self.intercept + sum(
            w * ((_finite(features[name]) - mean) / scale)
            for name, mean, scale, w in zip(
                FEATURE_NAMES, self.means, self.scales, self.weights, strict=True
            )
        )

    def predict(self, features: Mapping[str, float]) -> float:
        """Estimated probability a proposed replacement is safe; not a softmax."""
        return sigmoid(
            self.calibration_slope * self.raw_logit(features) + self.calibration_intercept
        )

    def decide(
        self,
        span: Span,
        candidates: list[Candidate],
        ctx: ContextBundle | None,
        *,
        transcript: str = "",
    ) -> dict:
        """Abstention preserves heard text. p is for the top replacement only.

        Never interpret 1-p as a calibrated probability that heard text is right.
        Duplicate texts are deduplicated and unsupported terms cannot be inserted.
        """
        inventory = {t.text for t in ctx.terms} if ctx else set()
        best_by_text: dict[str, float] = {}
        for candidate in candidates:
            if candidate.text == span.heard or candidate.text not in inventory:
                continue
            p = self.predict(extract_features(span, candidate, ctx, transcript=transcript))
            best_by_text[candidate.text] = max(p, best_by_text.get(candidate.text, 0.0))
        ranked = sorted(best_by_text.items(), key=lambda item: (-item[1], item[0]))
        if not ranked:
            return {
                "action": "keep",
                "text": span.heard,
                "probability": None,
                "candidate": None,
                "reason": "no_supported_replacement",
            }
        text, p = ranked[0]
        reason = "below_threshold"
        if len(ranked) > 1 and p - ranked[1][1] < self.ambiguity_margin:
            reason = "ambiguous_candidates"
        elif p >= self.threshold:
            return {
                "action": "substitute",
                "text": text,
                "probability": p,
                "candidate": text,
                "reason": "calibrated_threshold",
            }
        return {
            "action": "abstain",
            "text": span.heard,
            "probability": p,
            "candidate": text,
            "reason": reason,
        }

    def to_dict(self) -> dict:
        return {
            "schema": "contextvoice.decision.logistic.v1",
            "feature_version": FEATURE_VERSION,
            "feature_names": list(FEATURE_NAMES),
            "means": self.means,
            "scales": self.scales,
            "weights": self.weights,
            "intercept": self.intercept,
            "calibration": {
                "method": "platt",
                "slope": self.calibration_slope,
                "intercept": self.calibration_intercept,
            },
            "threshold": self.threshold,
            "ambiguity_margin": self.ambiguity_margin,
            "metadata": self.metadata,
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> DecisionModel:
        value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if (
            value.get("schema") != "contextvoice.decision.logistic.v1"
            or value.get("feature_version") != FEATURE_VERSION
            or value.get("feature_names") != list(FEATURE_NAMES)
            or value.get("calibration", {}).get("method") != "platt"
        ):
            raise ValueError("unsupported model or feature contract")
        return cls(
            means=value["means"],
            scales=value["scales"],
            weights=value["weights"],
            intercept=value["intercept"],
            calibration_slope=value["calibration"]["slope"],
            calibration_intercept=value["calibration"]["intercept"],
            threshold=value["threshold"],
            ambiguity_margin=value["ambiguity_margin"],
            metadata=value.get("metadata", {}),
        )
