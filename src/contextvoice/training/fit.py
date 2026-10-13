"""Deterministic regularized CPU fitting with separately held calibration data."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .features import FEATURE_NAMES
from .model import DecisionModel, sigmoid


def require_disjoint(partitions: dict[str, list[dict]]) -> None:
    """Reject source, speaker, utterance or audio reuse across any partitions."""
    owners: dict[tuple[str, str], str] = {}
    for partition, rows in partitions.items():
        if not rows:
            raise ValueError(f"empty {partition} partition")
        for row in rows:
            if row.get("split") not in {"dev", "train", "validation", "calibration"}:
                raise ValueError("training/calibration/validation accepts development rows only")
            for field in ("source_group", "speaker", "utterance_id", "audio_sha256"):
                value = row.get(field)
                if not value and field != "audio_sha256":
                    raise ValueError(f"missing split identity: {field}")
                if value:
                    key = (field, str(value))
                    if key in owners and owners[key] != partition:
                        raise ValueError(f"{field} overlap across partitions")
                    owners[key] = partition


def _array(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    if any(set(r["features"]) != set(FEATURE_NAMES) for r in rows):
        raise ValueError("training feature contract mismatch")
    if any(type(r["label"]) not in (int, bool) or r["label"] not in (0, 1) for r in rows):
        raise ValueError("training labels must be binary")
    x = np.array([[r["features"][name] for name in FEATURE_NAMES] for r in rows], dtype=float)
    y = np.array([r["label"] for r in rows], dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite training features")
    return x, y


def _logistic(x: np.ndarray, y: np.ndarray, l2: float) -> np.ndarray:
    """Damped Newton fit; no network, sklearn or GPU dependency."""
    design = np.column_stack((np.ones(len(x)), x))
    beta = np.zeros(design.shape[1])
    prior = np.diag([1e-6, *([l2] * x.shape[1])])
    for _ in range(80):
        p = 1 / (1 + np.exp(-np.clip(design @ beta, -40, 40)))
        grad = design.T @ (p - y) + prior @ beta
        hessian = design.T @ ((p * (1 - p))[:, None] * design) + prior
        step = np.linalg.solve(hessian, grad)
        # Damping handles nearly separable tiny development sets.
        if np.max(np.abs(step)) > 2:
            step *= 2 / np.max(np.abs(step))
        beta -= step
        if np.max(np.abs(step)) < 1e-7:
            break
    return beta


def probability_metrics(rows: list[dict], model: DecisionModel) -> dict:
    labels = [r["label"] for r in rows]
    raw = [sigmoid(model.raw_logit(r["features"])) for r in rows]
    probabilities = [model.predict(r["features"]) for r in rows]
    bins = []
    for lo in (0.0, 0.2, 0.4, 0.6, 0.8):
        indices = [i for i, p in enumerate(probabilities) if lo <= p < round(lo + 0.2, 10)]
        if indices:
            bins.append(
                {
                    "lower": lo,
                    "n": len(indices),
                    "mean_probability": sum(probabilities[i] for i in indices) / len(indices),
                    "observed_safe_rate": sum(labels[i] for i in indices) / len(indices),
                }
            )
    n = max(len(rows), 1)
    return {
        "n": len(rows),
        "positive": sum(labels),
        "raw_brier": sum((p - y) ** 2 for p, y in zip(raw, labels)) / n,
        "calibrated_brier": sum((p - y) ** 2 for p, y in zip(probabilities, labels)) / n,
        "reliability_bins": bins,
    }


def span_choices(rows: list[dict], model: DecisionModel) -> list[tuple[float, int, bool]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["span_id"]].append(row)
    result = []
    for group in grouped.values():
        ranked = sorted(
            ((model.predict(r["features"]), r["candidate"], r["label"]) for r in group),
            reverse=True,
        )
        p, _, label = ranked[0]
        separated = len(ranked) == 1 or p - ranked[1][0] >= model.ambiguity_margin
        result.append((p, label, separated))
    return result


def operating_metrics(rows: list[dict], model: DecisionModel) -> dict:
    choices = span_choices(rows, model)
    accepted = [(p, label) for p, label, separated in choices if separated and p >= model.threshold]
    unsafe = sum(not label for _, label in accepted)
    n = len(accepted)
    # Wilson upper bound: zero observed false replacements is not a risk guarantee.
    z = 1.96
    rate = unsafe / n if n else 0
    upper = (
        (
            (rate + z * z / (2 * n) + z * ((rate * (1 - rate) / n + z * z / (4 * n * n)) ** 0.5))
            / (1 + z * z / n)
        )
        if n
        else None
    )
    return {
        "spans": len(choices),
        "accepted": n,
        "safe": n - unsafe,
        "unsafe": unsafe,
        "abstained": len(choices) - n,
        "precision": (n - unsafe) / n if n else None,
        "unsafe_rate_wilson_upper_95": upper,
    }


def fit_model(
    train: list[dict],
    calibration: list[dict],
    validation: list[dict],
    *,
    l2: float = 2.0,
    min_calibration_accepts: int = 5,
) -> tuple[DecisionModel, dict]:
    require_disjoint({"train": train, "calibration": calibration, "validation": validation})
    if not np.isfinite(l2) or l2 <= 0 or min_calibration_accepts < 1:
        raise ValueError("positive regularization and calibration support required")
    x, y = _array(train)
    if len(set(y)) < 2:
        raise ValueError("training needs positive and negative replacement examples")
    means = x.mean(axis=0)
    scales = x.std(axis=0)
    scales[scales < 1e-6] = 1.0
    beta = _logistic((x - means) / scales, y, l2)
    model = DecisionModel(means.tolist(), scales.tolist(), beta[1:].tolist(), float(beta[0]))
    _cx, cy = _array(calibration)
    if len(set(cy)) < 2:
        # A one-class calibration set cannot identify slope. Smoothed prevalence
        # becomes a constant estimate, and the high-support gate still applies.
        prevalence = (float(cy.sum()) + 1) / (len(cy) + 2)
        model.calibration_slope = 0.0
        model.calibration_intercept = float(np.log(prevalence / (1 - prevalence)))
    else:
        logits = np.array([model.raw_logit(r["features"]) for r in calibration])
        calibrated = _logistic(logits[:, None], cy, 1.0)
        if calibrated[1] < 0:
            prevalence = (float(cy.sum()) + 1) / (len(cy) + 2)
            calibrated = np.array([np.log(prevalence / (1 - prevalence)), 0])
        model.calibration_intercept = float(calibrated[0])
        model.calibration_slope = float(calibrated[1])
    choices = span_choices(calibration, model)
    trials = []
    for threshold in sorted({p for p, _, separated in choices if separated and p >= 0.5}):
        accepted = [label for p, label, separated in choices if separated and p >= threshold]
        if len(accepted) >= min_calibration_accepts and all(accepted):
            trials.append((len(accepted), threshold))
    if trials:
        _, model.threshold = max(trials, key=lambda item: (item[0], item[1]))
    model.metadata = {
        "training": "regularized logistic regression; CPU NumPy Newton fit",
        "l2": l2,
        "min_calibration_accepts": min_calibration_accepts,
        "threshold_policy": "maximize calibration safe accepts with zero observed unsafe accepts",
        "auto_substitution_enabled": model.threshold <= 1,
        "probability_target": "safe proposed replacement (not calibrated heard confidence)",
        "data_scope": "development only; source, speaker, utterance and known audio disjoint",
    }
    report = {
        role: {
            "probabilities": probability_metrics(rows, model),
            "operating_point": operating_metrics(rows, model),
            "sources": sorted({r["source_group"] for r in rows}),
            "speakers": sorted({r["speaker"] for r in rows}),
            "utterances": len({r["utterance_id"] for r in rows}),
        }
        for role, rows in (
            ("train", train),
            ("calibration", calibration),
            ("validation", validation),
        )
    }
    report["threshold"] = model.threshold
    report["validation_role"] = "untouched until weights/calibration/threshold frozen"
    return model, report
