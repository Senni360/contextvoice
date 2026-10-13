"""Explicit empirical score calibration. A JSON file is not proof of transfer."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .contracts import unit


def strict_json(text: str):
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise ValueError("duplicate JSON key")
            out[key] = value
        return out

    def reject(_):
        raise ValueError("nonfinite JSON number")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=reject)


@dataclass(frozen=True)
class CalibrationBin:
    lower: float
    upper: float
    correct: int
    count: int

    @property
    def p(self) -> float:
        return self.correct / self.count


@dataclass(frozen=True)
class EmpiricalCalibration:
    backend_id: str
    bins: tuple[CalibrationBin, ...]
    source: dict
    calibration_id: str

    @classmethod
    def from_dict(cls, value: dict) -> EmpiricalCalibration:
        if value.get("schema") != 1 or value.get("method") != "empirical_bins":
            raise ValueError("unsupported calibration schema/method")
        backend = value.get("backend_id")
        source = value.get("source", {})
        if not isinstance(backend, str) or not backend:
            raise ValueError("calibration requires backend identity")
        if not isinstance(source, dict) or not source.get("dataset") or not source.get("groups"):
            raise ValueError("calibration requires data and independent group provenance")
        if source.get("split") not in ("dev", "calibration"):
            raise ValueError("only DEV or dedicated calibration data may fit probabilities")
        groups = source["groups"]
        if not isinstance(groups, list) or any(not isinstance(g, str) or not g for g in groups):
            raise ValueError("calibration groups must be nonempty strings")
        bins = []
        for item in value.get("bins", []):
            lower, upper = unit(item["lower"], "lower"), unit(item["upper"], "upper")
            correct, count = item["correct"], item["count"]
            if (
                lower > upper
                or type(count) is not int
                or count <= 0
                or type(correct) is not int
                or not 0 <= correct <= count
            ):
                raise ValueError("invalid empirical calibration bin")
            if bins and lower < bins[-1].upper:
                raise ValueError("calibration bins overlap or are unsorted")
            bins.append(CalibrationBin(lower, upper, correct, count))
        if not bins:
            raise ValueError("calibration requires observed samples")
        identity = hashlib.sha256(
            json.dumps(value, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        return cls(backend, tuple(bins), source, identity)

    @classmethod
    def load(cls, path: str | Path) -> EmpiricalCalibration:
        return cls.from_dict(strict_json(Path(path).read_text(encoding="utf-8")))

    def lookup(self, score: float) -> CalibrationBin | None:
        unit(score, "score")
        for index, item in enumerate(self.bins):
            # Bins are [lower, upper), except the final inclusive upper endpoint.
            if item.lower <= score < item.upper or (
                index == len(self.bins) - 1 and score == item.upper
            ):
                return item
        return None
