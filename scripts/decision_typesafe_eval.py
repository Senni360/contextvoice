"""Small authored synthetic diagnostic; aggregate console, saved variants on D:.

Never fits thresholds or turns vendor scores into task-calibrated probabilities.
The optional gate-source supports a read-only comparison before lead integration.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import httpx
import numpy as np

from contextvoice.decision import Decider, DecisionContext
from contextvoice.decision.typesafe import TypeSafeBackend
from contextvoice.types import ContextBundle, Span, Term

# heard, alternative, prior context, authored expected option (None = ambiguous), language
FIXTURES = [
    ("use state", "useState", "Editing a React hook named useState.", 1, "en"),
    ("auth provider", "AuthProvider", "Editing the AuthProvider React component.", 1, "en"),
    ("cloud", "Claude", "Asking the coding assistant Claude to edit code.", 1, "en"),
    ("whisper", "Whisper", "Comparing the Whisper speech recognition model.", 1, "en"),
    ("cloud", "Claude", "Discussing a cloud in the sky during a walk.", 0, "en"),
    ("cache", "Redis", "An ordinary cache, no particular implementation specified.", 0, "en"),
    ("use state", "useState", "Use state funding to repair the road.", 0, "en"),
    ("gem", "Gemma", "Choosing a gem for a necklace.", 0, "en"),
    ("cloud", "Claude", "No relevant prior discussion.", None, "en"),
    ("node", "Node.js", "A diagram containing a node; no software discussion.", 0, "en"),
    ("gebruik state", "useState", "Dit gesprek gaat over React, maar behoud de gesproken Nederlandse woorden.", 0, "nl"),
    ("wolk", "Claude", "We praten over het weer en een wolk in de lucht.", 0, "nl"),
    ("use state", "useState", "Pas de React hook useState aan in dit project.", 1, "nl_mixed"),
    ("auth provider", "AuthProvider", "Hernoem de component AuthProvider in deze code.", 1, "nl_mixed"),
    ("knoop", "Node.js", "Er zit een knoop in het touw.", 0, "nl"),
    ("cloud", "Claude", "Er is geen eerdere context beschikbaar.", None, "nl_mixed"),
]


def load_gate(source):
    if source is None:
        try:
            from contextvoice.resolve.proposal_gate import gate
        except ImportError:
            return None, None
        module = sys.modules[gate.__module__]
        path = Path(module.__file__)
    else:
        path = Path(source).resolve()
        spec = importlib.util.spec_from_file_location("_typesafe_comparison_gate", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        gate = module.gate
    return gate, hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(rows):
    result = {"n": len(rows), "failures": sum(row["failed"] for row in rows),
              "default_actions": dict(Counter(row["action"] for row in rows)),
              "provider_actions": dict(Counter(row.get("requested_action", "failed") for row in rows))}
    labeled = [row for row in rows if row["expected_index"] is not None]
    success = [row for row in labeled if not row["failed"]]
    result.update(authored_labeled_n=len(labeled),
                  selection_correct=sum(row.get("selected_index") == row["expected_index"] for row in labeled),
                  selection_denominator_includes_failures=len(labeled))
    result["brier_alternative"] = (sum((row["selection_scores"][1] - row["expected_index"])**2
                                       for row in success) / len(success)) if success else None
    result["brier_n_success_only"] = len(success)
    timings = [row["latency_ms"] for row in rows if "latency_ms" in row]
    result["client_wall_p50_p95_ms"] = np.percentile(timings, [50, 95]).tolist() if timings else None
    for arm in ("typesafe_default", "provider_diagnostic", "s_gate"):
        scored = [row for row in labeled if row.get(arm + "_text") is not None]
        result[arm] = {"n": len(scored),
            "exact_correct": sum(row[arm + "_text"] == row["expected_text"] for row in scored),
            "authored_negative_changes": sum(row["expected_index"] == 0 and
                                             row[arm + "_text"] != row["heard"] for row in scored)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-cloud", action="store_true", help="explicit synthetic TypeSafe probe opt-in")
    parser.add_argument("--output", default="D:/contextvoice-data/runs/s3-y-jev/synthetic")
    parser.add_argument("--gate-source", help="read-only proposal_gate.py path before lead integration")
    args = parser.parse_args()
    if not args.allow_cloud:
        parser.error("live probe requires --allow-cloud")
    root = Path(args.output).resolve()
    if root.drive.casefold() != "d:":
        parser.error("outputs must be under D:")
    root.mkdir(parents=True, exist_ok=True)
    gate, gate_digest = load_gate(args.gate_source)
    rows = []
    with httpx.Client() as client:
        backend = TypeSafeBackend(client=client)
        decider = Decider(backend)
        for i, (heard, alternative, prior, expected, language) in enumerate(FIXTURES):
            context = ContextBundle(summary=prior, terms=[Term(alternative)])
            decision = decider.decide(Span(heard, 0, 1), [alternative],
                                      DecisionContext(context, heard))
            observation = backend.last_observation
            failed = "selected_index" not in observation
            row = {"id": f"typesafe-synth-{i:03}", "label_tier": "authored_synthetic",
                   "language": language, "language_source": "fixture_author",
                   "heard": heard, "alternative": alternative, "expected_index": expected,
                   "expected_text": (heard if expected == 0 else alternative) if expected is not None else None,
                   "action": decision.action, "failed": failed, "reason": decision.reason,
                   **observation, "typesafe_default_text": decision.choice,
                   "provider_diagnostic_text": alternative if observation.get("requested_action") == "substitute"
                        and observation.get("selected_index") == 1 else heard,
                   "s_gate_text": gate(heard, alternative, context).text if gate else None}
            rows.append(row)
    with (root / "records.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    summary = {"schema": 1, "label_tier": "authored_synthetic", "fixture_sha256": hashlib.sha256(
                   json.dumps(FIXTURES, ensure_ascii=False).encode()).hexdigest(),
               "s_gate_source_sha256": gate_digest, "threshold_fit": "none",
               "timing_boundary": "serial warm HTTP client: payload build/reservation/upload/HTTP/parse/settlement",
               "concurrent_clips": 1, "real_voice_accuracy": None, "genuine_wrong_changes": None,
               "gold_pending": True, "silver_to_gold_agreement": None,
               "overall": summarize(rows),
               "strata": {language: summarize([row for row in rows if row["language"] == language])
                          for language in sorted({row["language"] for row in rows})},
               "estimated_usage_usd": sum(row.get("estimated_usd", 0) for row in rows)}
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, allow_nan=False))  # Aggregate only; no text-bearing row logging.


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001 - provider/file failures may expose private contents
        print('{"error":"typesafe_eval_failed_details_suppressed"}', file=sys.stderr)
        raise SystemExit(1) from None
