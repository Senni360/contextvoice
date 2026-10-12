"""Read-only audit of paired candidate/metric/cache evidence, no model execution."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from contextvoice.decoder._chat import strict_json
from contextvoice.decoder.controls_cache import canonical_digest, file_digest, read_stage
from contextvoice.decoder.metrics import summarize
from contextvoice.decoder.spans import _boundary_safe
from contextvoice.eval.metrics import score_text


def audit(path, cache):
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["state"] == "complete" and not report["failures"], path
    rows = report["rows"]
    assert rows and len({r["id"] for r in rows}) == len(rows)
    assert file_digest(Path(report["manifest"])) == report["manifest_sha256"]
    assert file_digest(Path(report["pairs"])) == report["pairs_sha256"]
    frozen = json.loads(Path(report["frozen"]).read_text(encoding="utf-8"))
    assert file_digest(Path(report["frozen"])) == report["frozen_sha256"]
    assert report["config"] == frozen["config"]
    if report["split"] == "test":
        assert not set(frozen["dev_ids"]) & {r["id"] for r in rows}
        assert not set(frozen["dev_audio_sha256"]) & {r["audio_sha256"] for r in rows}
    for group, subset in (
        ("all", rows),
        ("positive", [r for r in rows if r["target_terms"]]),
        ("negative", [r for r in rows if not r["target_terms"]]),
    ):
        for field, expected in report["summary"][group].items():
            assert summarize(subset, field) == expected, (path, group, field)
    verified_keys, disagreements, phone_extra_hits, no_phone_extra_hits = set(), [], 0, 0
    for row in rows:
        for stage, source in row["input_provenance"].items():
            original = Path(source["path"])
            assert file_digest(original) == source["sha256"]
            read_stage(original, stage, row["audio_sha256"])
        inventory = row["common_inventory"]
        common_sha = canonical_digest(inventory)
        allowed = {
            index: {c["text"] for c in span["candidates"]} for index, span in enumerate(inventory)
        }
        for method in ("common_no_phone_llm", "common_phone_llm"):
            selected = row[method]
            assert selected["common_inventory_sha256"] == common_sha
            assert row["app_" + method]["text"] == selected["text"]
            for decision in selected["decisions"]:
                span_id = decision["span_id"]
                candidates = {c["id"]: c for c in decision["admissible"]}
                chosen = candidates[decision["candidate_id"]]
                assert chosen["text"] == decision["text"]
                assert chosen["text"] in allowed[span_id]
                assert _boundary_safe(inventory[span_id]["heard"], chosen["text"])
                if method == "common_phone_llm" and chosen.get("distance") is not None:
                    assert 0 <= chosen["distance"] <= report["config"]["max_phone_distance"]
                    local = next(
                        r for r in selected["local_phone_audit"] if r["span_id"] == span_id
                    )
                    assert local["local_phone_evidence"] is True
            for event in selected["chat_events"]:
                key = event["key"]
                entry = strict_json((cache / (key + ".json")).read_text(encoding="utf-8"))
                assert entry["request_sha256"] == key
                assert entry["response_sha256"] == canonical_digest(entry["response"])
                assert entry["response"]["model"] == report["model"]
                assert entry["response"]["latency_ms"] == event.get(
                    "network_ms", event.get("historical_network_ms")
                )
                verified_keys.add(key)
        if row["common_no_phone_llm"]["text"] != row["common_phone_llm"]["text"]:
            scores = {
                method: score_text(
                    row["reference"], row[method]["text"], row["target_terms"], row["context_terms"]
                )
                for method in ("common_no_phone_llm", "common_phone_llm")
            }
            phone_extra_hits += max(
                0,
                scores["common_phone_llm"].target_hits - scores["common_no_phone_llm"].target_hits,
            )
            no_phone_extra_hits += max(
                0,
                scores["common_no_phone_llm"].target_hits - scores["common_phone_llm"].target_hits,
            )
            disagreements.append({"id": row["id"], **{m: asdict(s) for m, s in scores.items()}})
    return {
        "path": str(path),
        "sha256": file_digest(path),
        "rows": len(rows),
        "common_inventories_verified": len(rows),
        "acoustic_pairs_verified": len(rows),
        "chat_records_verified": len(verified_keys),
        "app_pairs_verified": len(rows),
        "phone_extra_hits_on_disagreements": phone_extra_hits,
        "no_phone_extra_hits_on_disagreements": no_phone_extra_hits,
        "disagreements": disagreements,
        "issues": [],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, action="append", required=True)
    parser.add_argument(
        "--cache", type=Path, default=Path("D:/contextvoice-data/runs/decoder-controls/chat-cache")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(Path("D:/contextvoice-data").resolve()):
        parser.error("audit artifacts must stay under D:/contextvoice-data")
    if args.output.exists():
        parser.error("refusing to overwrite audit evidence")
    results = [audit(path, args.cache) for path in args.report]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "label": "read-only cache/count/allowlist/common-inventory audit; no inference",
                "reports": results,
                "issues": [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            [{k: v for k, v in r.items() if k != "disagreements"} for r in results], indent=2
        )
    )


if __name__ == "__main__":
    main()
