"""Summarize persisted HTTP evidence without launching a server or model."""

from __future__ import annotations

import json

import numpy as np
from warm_http_probe import RUN, digest, load_selection, write_json


def distribution(values):
    return {
        "n": len(values),
        "p50_ms": float(np.percentile(values, 50)) if values else None,
        "p95_ms": float(np.percentile(values, 95)) if values else None,
        "under_1500": sum(value < 1500 for value in values),
    }


def main():
    selection = load_selection()
    output = {
        "expected_clips_per_cohort": len(selection),
        "expected_targets_per_cohort": sum(len(set(row["target_terms"])) for row in selection),
        "runs": {},
        "source_sha256": {},
        "new_inference": False,
    }
    for engine in ("whisper", "parakeet"):
        path = RUN / f"{engine}-warm.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        supervisor_path = path.with_suffix(".supervisor.json")
        supervisor = json.loads(supervisor_path.read_text(encoding="utf-8"))
        rows = [row for row in data["records"] if row["status"] == 200]
        steady = [row for row in rows if not row["first_model_use"]]
        output["source_sha256"].update(
            {str(path): digest(path), str(supervisor_path): digest(supervisor_path)}
        )
        output["runs"][engine] = {
            "measured_revision": data["revision"],
            "status": data["status"],
            "failure_type": data.get("failure_type"),
            "successful_requests": len(rows),
            "summary": data["summary"],
            "shutdown": data["shutdown"],
            "supervisor": supervisor,
            "plain_diagnostic_comparison": data["plain_diagnostic_comparison"],
            "all_precollection": distribution([row["precollect_ms"] for row in rows]),
            "steady_http_plus_precollection": distribution(
                [row["wall_ms"] + row["precollect_ms"] for row in steady]
            ),
            "observed_base_quality": {
                key: sum(row["base_metrics"][key] for row in rows)
                for key in (
                    "target_hits",
                    "target_count",
                    "term_fa",
                    "word_errors",
                    "reference_words",
                )
            },
            "invalid_no_asr_instance": data["invalid_no_asr_instance"],
            "invalid_statuses": data["invalid_statuses"],
        }
    episode_path = RUN / "gpu-complete.json"
    output["episode"] = json.loads(episode_path.read_text(encoding="utf-8"))
    output["source_sha256"][str(episode_path)] = digest(episode_path)
    write_json(RUN / "summary.json", output)
    print(
        json.dumps(
            {
                "output": str(RUN / "summary.json"),
                "new_inference": False,
                "episode_wall_ms": output["episode"]["wall_ms"],
            }
        )
    )


if __name__ == "__main__":
    main()
