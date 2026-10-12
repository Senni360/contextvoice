"""Fresh-output acceptance run for fixed auditors and all saved response replays."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import public_human_audit as human
import resolve_compat_replay as compat
import resolve_controls_audit as controls
import resolve_model_audit as model_audit
import resolve_model_compare as models

from contextvoice import llm

RUNS = Path("D:/contextvoice-data/runs")


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to((RUNS / "provenance-portability").resolve()):
        parser.error("output must be in the provenance-portability namespace")
    output.mkdir(parents=True, exist_ok=False)
    originals = [
        p
        for directory in (
            "fusion-acoustic",
            "resolver-controls",
            "resolver-controls/v2",
            "resolver-controls/v3",
            "resolver-models",
            "resolver-compat",
            "public-human/full-cpu2",
            "public-human/full-cache-audit-v3",
        )
        for p in (RUNS / directory).iterdir()
        if p.is_file()
    ]
    before = {str(p): human.h.file_hash(p) for p in originals}
    with patch.object(llm, "chat", side_effect=AssertionError("fresh transport forbidden")):
        with patch.object(sys, "argv", ["audit", "--audit-path", str(output / "controls.json")]):
            controls.main()
        human.audit(
            RUNS / "public-human/full-cpu2",
            RUNS / "baselines-real/public-human-cache-ready.json",
            output / "human",
        )
        saved = {r["id"]: r for r in rows(RUNS / "public-human/full-cache-audit-v3/scored.jsonl")}
        reproduced = rows(output / "human/scored.jsonl")
        assert len(saved) == len(reproduced) == 400
        for row in reproduced:
            original = saved[row["id"]]
            for variant in ("plain", "aliases"):
                for key in ("status", "text", "metrics"):
                    assert row["variants"][variant][key] == original["variants"][variant][key]
        with patch.object(models, "write_json"):
            models.audit(models.FROZEN, models.OUTPUT)
        freeze, _ = models.verify_frozen()
        count = 0
        for split in ("dev", "test"):
            cases = {
                (r["id"], r["method"]): (e, c)
                for r, e, c, _ in models.requests(split, models.FROZEN, freeze)
            }
            for row in models.read_rows(models.OUTPUT / f"{split}-rows.jsonl"):
                model_audit.replay_row(
                    row, *cases[row["id"], row["method"]], models.fixed_limits(freeze)
                )
                count += 1
            compat.validate_repair(compat.OUTPUT)
            report = compat.replay(split, output / "compat")
            prior = read(compat.OUTPUT / f"{split}-compat-report.json")
            assert {k: v for k, v in report.items() if k != "recorded_at"} == {
                k: v for k, v in prior.items() if k != "recorded_at"
            }
    assert count == 500
    assert before == {str(p): human.h.file_hash(p) for p in originals}
    report = {
        "checkout_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
        ).strip(),
        "human_rows_exact_text_and_metrics": 400,
        "model_response_replays": count,
        "compatibility_rows": 250,
        "original_artifacts_unchanged": len(originals),
        "new_calls": 0,
        "new_spend_usd": 0,
    }
    (output / "acceptance.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
