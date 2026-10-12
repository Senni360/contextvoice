"""Bounded offline provenance audit; inputs stay read-only, output must be fresh on D:."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
RUNS = Path("D:/contextvoice-data/runs")
OUTPUT_ROOT = RUNS / "provenance-portability"
ORIGINAL = "/contextvoice-wt/resolver-controls/"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def file_hash(path):
    return digest(Path(path).read_bytes())


def source_path(original, repo=REPO):
    """Remap the known producer checkout only; reject escapes from its repo."""
    normalized = original.replace("\\", "/")
    if ORIGINAL not in normalized:
        return Path(original)
    path = (repo / normalized.split(ORIGINAL, 1)[1]).resolve()
    if not path.is_relative_to(repo.resolve()):
        raise ValueError("source path escapes checkout")
    return path


def classification(path, expected):
    raw = Path(path).read_bytes()
    if digest(raw) == expected:
        return "raw_match"
    if Path(path).suffix == ".py" and digest(raw.replace(b"\r\n", b"\n")) == expected:
        return "lf_equivalent"
    return "source_changed"


def assert_hash(path, expected):
    if file_hash(path) != expected:
        raise AssertionError(f"artifact bytes changed: {path}")


def frozen_sources():
    freeze = read(RUNS / "resolver-controls/v3/freeze.json")
    checks = [
        {
            "original": original,
            "current": str(source_path(original)),
            "expected": expected,
            "status": classification(source_path(original), expected),
        }
        for original, expected in freeze["source_hashes"].items()
    ]
    assert all(row["status"] != "source_changed" for row in checks)
    return {"counts": dict(Counter(row["status"] for row in checks)), "checks": checks}


def fusion_checks():
    base = RUNS / "fusion-acoustic"
    controls = read(base / "frozen-dev-v3.json")
    prior = read(base / "frozen-dev-v2.json")
    coding = read(base / "frozen-coding-dev-v2.json")
    numeric = read(Path(coding["numeric_freeze_path"]))
    assert_hash(coding["numeric_freeze_path"], coding["numeric_freeze_sha256"])
    for key in (
        "config",
        "selected_trial",
        "enable_acoustic_replacements",
        "development_ids",
        "development_audio_sha256",
        "development_request_sha256",
    ):
        assert controls[key] == prior[key], key
    assert datetime.fromisoformat(prior["frozen_at_utc"]) <= datetime.fromisoformat(
        controls["frozen_at_utc"]
    )
    for key in (
        "config",
        "selected_trial",
        "enable_acoustics",
        "frozen_at_utc",
        "development_ids",
        "development_audio_sha256",
        "development_request_sha256",
    ):
        assert coding[key] == numeric[key], key
    versions = {}
    for name, freeze in (("controls-v3", controls), ("coding-v2", coding)):
        checks = {
            p: classification(REPO / p, h) for p, h in freeze["implementation_sha256"].items()
        }
        assert "source_changed" not in checks.values()
        versions[name] = dict(Counter(checks.values()))
    catalog = coding["context_catalog"]
    assert_hash(catalog["source_freeze_path"], catalog["source_freeze_sha256"])
    assert datetime.fromisoformat(catalog["source_frozen_at_utc"]) < datetime.fromisoformat(
        coding["frozen_at_utc"]
    )
    for name, checksum in catalog["context_sha256"].items():
        assert_hash(Path(catalog["directory"]) / f"{name}.json", checksum)
    cohorts = {}
    for name, filename, freeze, identity, count in (
        ("controls", "controls-test-frozen-v3.json", controls, controls["provenance"], 69),
        ("coding", "coding-heldout171-frozen-v2.json", coding, coding["coding_provenance"], 171),
    ):
        report = read(base / filename)
        frozen_file = "frozen-dev-v3.json" if name == "controls" else "frozen-coding-dev-v2.json"
        assert_hash(base / frozen_file, report["frozen_sha256"])
        assert report["config"] == freeze["config"]
        assert report["provenance"]["identities"] == identity["identities"]
        snapshot = Path(report["provenance"]["snapshot"])
        for filename, key in (
            ("ready.json", "ready_sha256"),
            ("source.jsonl", "source_sha256"),
            ("manifest.jsonl", "manifest_sha256"),
        ):
            assert_hash(snapshot / filename, report["provenance"][key])
        predictions = report["predictions"]
        assert len(predictions) == count == len({r["id"] for r in predictions})
        assert len(report["no_phone_predictions"]) == count
        assert {r["id"] for r in report["no_phone_predictions"]} == {r["id"] for r in predictions}
        cohorts[name] = {"rows": count, "producer_identities_equal": True}
    return {
        "source_versions": versions,
        "numeric_policies_unchanged": True,
        "catalog_hashes": len(catalog["context_sha256"]),
        "cohorts": cohorts,
    }


def human_checks():
    """Check saved all400 identity/payloads, without loading audio or model assets."""
    base = RUNS / "public-human/full-cache-audit-v3"
    ready, report, plan = (read(base / name) for name in ("READY.json", "report.json", "plan.json"))
    assert_hash(base / "report.json", ready["report_sha256"])
    assert_hash(base / "plan.json", report["plan_sha256"])
    assert_hash(base / "scored.jsonl", report["scored_sha256"])
    assert ready["cohort_records"] == report["cohort_records"] == 400
    assert report["producer_prediction_equality"] == {"plain_equal": 400, "aliases_equal": 400}
    handoff_path = RUNS / "baselines-real/public-human-cache-ready.json"
    handoff = read(handoff_path)
    assert_hash(handoff_path, plan["audit_handoff_sha256"])
    assert_hash(handoff["source_report"], plan["audit_producer_report_sha256"])
    assert handoff["model_revision"] == plan["model_revision"]
    assert handoff["model_assets_sha256"] == plan["model_hashes"]
    for path, checksum in plan["audit_source_files_sha256"].items():
        assert_hash(path, checksum)
    assert len(handoff["records"]) == 400
    assert {r["id"] for r in handoff["records"]} == {r["id"] for r in plan["rows"]}
    (identity,) = handoff["identities"].values()

    def object_hash(value):
        return digest(
            json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
        )

    for entry in handoff["records"]:
        cached = read(entry["cache_path"])
        expected = {
            "schema": 1,
            "stage": "asr",
            "identity": identity,
            "audio_sha256": entry["audio_sha256"],
            "audio_contract": "mono_float32_16000",
            "context": None,
        }
        assert cached["schema"] == 1 and cached["key_inputs"] == expected
        assert object_hash(expected) == entry["key"]
        assert object_hash(cached["result"]) == cached["payload_sha256"]
    changes = {
        p: classification(REPO / p.replace("\\", "/"), checksum)
        for p, checksum in plan["source_hashes"].items()
    }
    return {
        "records": 400,
        "cache_payloads_verified": 400,
        "saved_report_chain_valid": True,
        "producer_source_vs_checkout": changes,
        "scope": "Recorded asset/audio hashes; model assets/audio not rehashed or decoded.",
    }


def verifier_checks(output):
    """Exercise existing readers, redirect writes and forbid transport."""
    sys.path.insert(0, str(REPO / "scripts"))
    import fusion_acoustic as acoustic
    import fusion_acoustic_cohort as cohort
    import public_human_audit as human
    import resolve_compat_replay as compat
    import resolve_controls as controls
    import resolve_model_audit as model_audit
    import resolve_model_compare as models

    from contextvoice import llm

    models.verify_frozen()
    models.validate_plan(models.FROZEN, models.OUTPUT)
    compat.validate_repair(compat.OUTPUT)
    assert (
        acoustic.implementation_hashes()
        == read(RUNS / "fusion-acoustic/frozen-dev-v3.json")["implementation_sha256"]
    )
    assert (
        cohort.fingerprint()
        == read(RUNS / "fusion-acoustic/frozen-coding-dev-v2.json")["implementation_sha256"]
    )
    freeze = read(models.FROZEN / "freeze.json")
    current = controls.source_hashes(
        models.ROOT, RUNS / "data-controls/whisper-tiny-cpu/predictions.jsonl"
    )
    current[str(models.FROZEN / "config.json")] = controls.digest(models.FROZEN / "config.json")
    assert current != freeze["source_hashes"]
    with patch.object(llm, "chat", side_effect=AssertionError("offline transport forbidden")):
        # Existing model audit writes audit.json; intercept into memory, never its input directory.
        with patch.object(models, "write_json") as writes:
            models.audit(models.FROZEN, models.OUTPUT)
        assert writes.call_count == 1
        model_count = 0
        for split in ("dev", "test"):
            cases = {
                (r["id"], r["method"]): (e, c)
                for r, e, c, _ in models.requests(split, models.FROZEN, freeze)
            }
            for row in models.read_rows(models.OUTPUT / f"{split}-rows.jsonl"):
                model_audit.replay_row(
                    row, *cases[row["id"], row["method"]], models.fixed_limits(freeze)
                )
                model_count += 1
            reproduced = compat.replay(split, output / "compat-replay")
            original = read(compat.OUTPUT / f"{split}-compat-report.json")
            assert {k: v for k, v in reproduced.items() if k != "recorded_at"} == {
                k: v for k, v in original.items() if k != "recorded_at"
            }
    assert model_count == 500
    errors = {}
    plan = read(RUNS / "public-human/full-cpu2/plan.json")
    for package in ("asr", "fusion"):
        try:
            human.component_digest(plan, package)
            errors[package] = "pass"
        except (ValueError, KeyError) as exc:
            errors[package] = f"{type(exc).__name__}: {exc}"
    return {
        "controls_original_audit_hash_gate": "fails (path keys and raw CRLF hashes)",
        "model_original_replays": model_count,
        "compat_original_replays": 500,
        "compat_rows": 250,
        "public_human_component_checks": errors,
        "new_calls": 0,
    }


def fresh_output(path):
    path = path.resolve()
    if not path.is_relative_to(OUTPUT_ROOT.resolve()) or path == OUTPUT_ROOT.resolve():
        raise ValueError(
            "output must be a new child of D:/contextvoice-data/runs/provenance-portability"
        )
    path.mkdir(parents=True, exist_ok=False)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--replay-verifiers", action="store_true", help="saved responses only; no inference"
    )
    args = parser.parse_args()
    output = fresh_output(args.output)
    protected = [
        p
        for directory in (
            "fusion-acoustic",
            "resolver-controls/v3",
            "resolver-models",
            "resolver-compat",
            "public-human/full-cache-audit-v3",
        )
        for p in (RUNS / directory).iterdir()
        if p.is_file()
    ]
    before = {str(p): file_hash(p) for p in protected}
    result = {
        "scope": "offline frozen provenance portability; no policy selection or inference",
        "checkout": str(REPO),
        "resolver_sources": frozen_sources(),
        "fusion": fusion_checks(),
        "public_human": human_checks(),
        "new_spend_usd": 0,
    }
    if args.replay_verifiers:
        result["existing_verifiers"] = verifier_checks(output)
    assert before == {str(p): file_hash(p) for p in protected}, "original artifacts changed"
    result["original_artifacts_unchanged"] = len(protected)
    (output / "audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Audit written: {output / 'audit.json'}")


if __name__ == "__main__":
    main()
