"""Read-only audit of recorded decoder evidence; no inference/client imports.

Run with the shared venv and this worktree's PYTHONPATH. Only the JSON output
is written, under D:/contextvoice-data/runs/review-decoder3 by default.
"""

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter
from itertools import pairwise
from pathlib import Path

from contextvoice.eval.metrics import score_text

ROOT = Path("D:/contextvoice-data/runs/decoder-real")
REPORTS = (
    "pilot-phone-dev-final.json",
    "pilot-phone-test-final.json",
    "controls-context-test-final.json",
    "controls-phone-dev-canonical.json",
    "controls-phone-test-canonical.json",
    "trie-dev.json",
    "trie-test.json",
    "app-pilot-test.json",
    "app-controls-test.json",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(rows, field):
    scores = [
        score_text(
            r["reference"],
            r[field]["text"],
            r["target_terms"],
            sorted(set(r["context_terms"]) | set(r[field].get("supplied_context_terms", []))),
        )
        for r in rows
    ]
    return {
        "term_hits": sum(s.target_hits for s in scores),
        "term_targets": sum(s.target_count for s in scores),
        "false_terms": sum(s.term_fa for s in scores),
        "word_errors": sum(s.word_errors for s in scores),
        "reference_words": sum(s.reference_words for s in scores),
    }


def union_coverage(word, values):
    start, end = word["start"], word["end"]
    if end <= start:
        return 0.0
    selected = sorted(
        (p for p in values if start <= (p["start"] + p["end"]) / 2 < end), key=lambda p: p["start"]
    )
    covered, cursor = 0.0, start
    for p in selected:
        left, right = max(start, p["start"]), min(end, p["end"])
        covered += max(0.0, right - max(cursor, left))
        cursor = max(cursor, right)
    return covered / (end - start)


def audit(root):
    results, issues = {}, []
    frozen = read(root / "phone-frozen-canonical.json")
    frozen_bytes = digest(root / "phone-frozen-canonical.json")
    caches = {}
    sidecars, audio_paths = set(), set()
    for name in REPORTS:
        path = root / name
        raw = read(path)
        rows = raw["rows"]
        result = {
            "sha256": digest(path),
            "rows": len(rows),
            "summary": {},
            "failures": raw["failures"],
        }
        assert not raw["failures"], name
        assert len({r["id"] for r in rows}) == len(rows), name
        if raw.get("state"):
            assert raw["state"] == "complete" and raw["completed_rows"] == len(rows), name
        if raw.get("attempted"):
            assert raw["attempted"] == raw["succeeded"] == len(rows), name
        if raw.get("manifest_sha256"):
            assert digest(Path(raw["manifest"])) == raw["manifest_sha256"], name
        if raw.get("frozen_sha256"):
            assert raw["frozen_sha256"] == frozen_bytes, name
        if name.startswith("pilot-phone"):
            manifest = [
                json.loads(line)
                for line in Path(raw["manifest"]).read_text(encoding="utf-8-sig").splitlines()
                if line.strip()
            ]
            selected = [r["id"] for r in manifest if r["split"] == raw["split"]]
            assert selected == [r["id"] for r in rows], name
            if raw["split"] == "test":
                assert not set(selected) & set(frozen["dev_ids"]), name
        for field, reported in raw["summary"].items():
            calculated = metrics(rows, field)
            assert all(calculated[k] == reported[k] for k in calculated), (name, field)
            events = [e for r in rows for e in r[field].get("chat_events", [])]
            unique = {}
            for event in events:
                key = event["key"]
                if key not in caches:
                    caches[key] = read(root / "chat-cache" / f"{key}.json")
                cached = caches[key]
                latency = event.get("network_ms", event.get("historical_network_ms"))
                assert cached["model"] == "openai/gpt-4.1-mini", key
                assert math.isclose(cached["latency_ms"], latency), key
                unique[key] = latency
                assert isinstance(cached["text"], str), key
            stage_p50 = statistics.median(r[field]["latency_ms"] for r in rows)
            assert math.isclose(stage_p50, reported["median_stage_latency_ms"]), (name, field)
            historical_p50 = statistics.median(unique.values()) if unique else None
            if "historical_network_p50_ms" in reported:
                assert historical_p50 == reported["historical_network_p50_ms"], (name, field)
                assert len(events) == reported["llm_requests"], (name, field)
                assert sum(e["cache_hit"] for e in events) == reported["cached_llm_requests"]
            result["summary"][field] = {
                **calculated,
                "stage_p50_ms": stage_p50,
                "historical_client_p50_ms": historical_p50,
                "cache_hits": sum(e["cache_hit"] for e in events),
                "requests": len(events),
            }
            for row in rows:
                for decision in row[field].get("decisions", []):
                    allowed = {c["id"]: c for c in decision["admissible"]}
                    selected = allowed[decision["candidate_id"]]
                    assert selected["text"] == decision["text"], (name, field, row["id"])
                    if selected.get("distance") is not None:
                        limit = (
                            0.45
                            if field == "phone_default"
                            else raw["phone_policy"]["max_phone_distance"]
                        )
                        assert 0 <= selected["distance"] <= limit
        for row in rows:
            provenance = row.get("phone_provenance", {})
            if provenance.get("status") != "recognized":
                continue
            phone_path = Path(provenance["path"])
            actual = read(phone_path)
            assert digest(phone_path) == provenance["sha256"], phone_path
            assert actual["audio_sha256"] == row["audio_sha256"], phone_path
            assert actual["model_id"] == provenance["model_id"], phone_path
            assert actual["phones"]["engine"] == provenance["engine"], phone_path
            assert actual["device"] == "cpu", phone_path
            assert actual["model_revision"] == "1bc86aec48933fdced56df9e16bc132152d208e8"
            values = actual["phones"]["phones"]
            assert len(values) == provenance["phone_count"], phone_path
            stride = actual["config"]["frame_stride_s"]
            assert stride == 0.02, phone_path
            for p in values:
                assert 0 <= p["start"] < p["end"] <= actual["duration_s"] + 1e-8
                assert 0 <= p["prob"] <= 1
                for boundary in (p["start"], p["end"]):
                    assert math.isclose(boundary / stride, round(boundary / stride), abs_tol=1e-6)
            assert all(a["end"] <= b["start"] for a, b in pairwise(values))
            assert digest(Path(actual["audio"])) == row["audio_sha256"], phone_path
            sidecars.add(str(phone_path))
            audio_paths.add(actual["audio"])
            for label in ("default_phone_eligibility", "research_phone_eligibility"):
                for word in row[label]["words"]:
                    assert math.isclose(
                        union_coverage(word, values), word["phone_union_coverage"], abs_tol=1e-10
                    ), (name, row["id"], word["heard"])
        if name.startswith("pilot-phone"):
            result["default_statuses"] = dict(Counter(r["phone_default"]["status"] for r in rows))
            result["default_reasons"] = dict(
                Counter(w["reason"] for r in rows for w in r["default_phone_eligibility"]["words"])
            )
        if name == "trie-test.json":
            assert all(r["no_context_control"]["text"] == r["strength_0.0"]["text"] for r in rows)
        results[name] = result
    # Recompute dev objective rather than trusting the selected threshold headline.
    objective = lambda s: (s["term_hits"] - 2 * s["false_terms"], -s["word_errors"])
    best = max(frozen["grid"], key=lambda r: objective(r["summary"]))
    assert best["params"] == frozen["phone_policy"]
    best_weight = max(frozen["nbest_grid"], key=lambda r: objective(r["summary"]))
    assert best_weight["weight"] == frozen["nbest_weight"]
    path = root / "controls-four-contexts-test.json"
    four = read(path)
    assert four["source_records"] == 250 and four["replay_rows"] == 552
    assert four["distinct_utterances"] == 138
    grouped = {}
    for variant, summary in four["summary"].items():
        rows = [r for r in four["rows"] if r["variant"] == variant]
        assert len(rows) == len({r["id"] for r in rows}) == 138
        grouped[variant] = {}
        for field, reported in summary.items():
            calculated = metrics(rows, field)
            assert all(calculated[k] == reported[k] for k in calculated), (variant, field)
            grouped[variant][field] = calculated
    results[path.name] = {"sha256": digest(path), "rows": 552, "summary": grouped}
    # Validate all cached ASR audio identities, without opening an acoustic engine.
    asr_counts = {}
    for name in ("pilot-nbest.jsonl", "controls-nbest.jsonl"):
        records = [
            json.loads(line)
            for line in (root / name).read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        for row in records:
            assert row["status"] == "ok"
            assert digest(Path(row["audio_path"])) == row["audio_sha256"]
            assert len(row["transcript"]["nbest"]) >= 1
        asr_counts[name] = len(records)
    return {
        "label": "independent read-only row/hash/metric/cache/CTC audit; no fresh inference",
        "reports": results,
        "asr_records": asr_counts,
        "unique_phone_sidecars_verified": len(sidecars),
        "phone_audio_files_verified": len(audio_paths),
        "unique_chat_cache_records_verified": len(caches),
        "frozen_policy": frozen["phone_policy"],
        "frozen_nbest_weight": frozen["nbest_weight"],
        "issues": issues,
        "review_spend_usd": 0,
        "review_model_calls": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("D:/contextvoice-data/runs/review-decoder3/evidence-audit.json"),
    )
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(Path("D:/contextvoice-data").resolve()):
        parser.error("output must stay under D:/contextvoice-data")
    report = audit(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "reports"}, indent=2))


if __name__ == "__main__":
    main()
