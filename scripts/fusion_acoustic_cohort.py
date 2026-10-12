"""Separate nonpilot coding DEV calibration, constrained by original controls negatives.

Never changes the original controls freeze. All model outputs are completed caches.
"""

from __future__ import annotations

import argparse
import os
import runpy
import wave
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from contextvoice.fusion import FusionConfig
from contextvoice.fusion.adapters import PhoneticsAdapter
from contextvoice.fusion.calibration import (
    acoustic_grid,
    acoustic_objective,
    byte_digest,
    load_stage,
    locked_config,
    object_digest,
    require_complete_dev,
    strict_json,
    timing_eligibility,
)
from contextvoice.types import ContextBundle, Term

_API = runpy.run_path(str(Path(__file__).with_name("fusion_acoustic.py")))


def fingerprint() -> dict:
    values = _API["implementation_hashes"]()
    values["scripts/fusion_acoustic_cohort.py"] = byte_digest(
        Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    )
    return values


def pin_catalog(directory: Path, numeric_frozen_at: str) -> dict:
    source_path = directory.parent / "freeze.json"
    raw = source_path.read_bytes()
    source = strict_json(raw)
    if datetime.fromisoformat(source["frozen_at"]) >= datetime.fromisoformat(numeric_frozen_at):
        raise ValueError("context catalog source must predate numeric DEV freeze")
    hashes = {}
    for path in sorted(directory.glob("*.json")):
        checksum = byte_digest(path.read_bytes())
        if source["asset_sha256"].get(f"contexts/{path.name}") != checksum:
            raise ValueError("context catalog differs from pre-existing source freeze")
        hashes[path.stem] = checksum
    if not hashes:
        raise ValueError("empty frozen context catalog")
    return {
        "directory": str(directory),
        "source_freeze_path": str(source_path),
        "source_freeze_sha256": byte_digest(raw),
        "source_frozen_at_utc": source["frozen_at"],
        "context_sha256": hashes,
    }


def validate_test_contexts(provenance: dict, freeze: dict) -> None:
    expected = freeze.get("context_catalog", freeze["coding_provenance"])["context_sha256"]
    if any(expected.get(key) != value for key, value in provenance["context_sha256"].items()):
        raise ValueError("TEST context vocabulary differs from fixed frozen catalog")


def release_catalog(prior: Path, catalog_dir: Path, frozen: Path, output: Path) -> dict:
    raw = prior.read_bytes()
    source = strict_json(raw)
    if (
        source.get("protocol") != "coding64-plus-original-controls46"
        or source.get("phase") != "dev"
    ):
        raise ValueError("catalog release requires original coding DEV numerical freeze")
    locked_config(source["config"])
    original_core = {
        key: value
        for key, value in source["implementation_sha256"].items()
        if key != "scripts/fusion_acoustic_cohort.py"
    }
    if original_core != _API["implementation_hashes"]():
        raise ValueError("catalog release cannot change frozen fusion core")
    catalog = pin_catalog(catalog_dir, source["frozen_at_utc"])
    validate_test_contexts(source["coding_provenance"], {**source, "context_catalog": catalog})
    updated = {
        **source,
        "context_catalog": catalog,
        "implementation_sha256": fingerprint(),
        "numeric_freeze_sha256": byte_digest(raw),
        "numeric_freeze_path": str(prior),
        "numeric_implementation_sha256": source["implementation_sha256"],
        "release_at_utc": datetime.now(UTC).isoformat(),
        "release_reason": "allow independent TEST repositories only against pre-existing catalog; numerical policy unchanged; no reselection",
    }
    _API["write_json"](frozen, updated)
    receipt = {
        "numeric_frozen_at_utc": source["frozen_at_utc"],
        "release_at_utc": updated["release_at_utc"],
        "numeric_freeze_sha256": byte_digest(raw),
        "frozen_sha256": byte_digest(frozen.read_bytes()),
        "context_catalog": catalog,
        "config_unchanged": updated["config"] == source["config"],
    }
    _API["write_json"](output, receipt)
    snapshot = output.parent / f"{output.stem}.catalog"
    snapshot.mkdir(exist_ok=False)
    for path in catalog_dir.glob("*.json"):
        (snapshot / path.name).write_bytes(path.read_bytes())
    (snapshot / "source-freeze.json").write_bytes(Path(catalog["source_freeze_path"]).read_bytes())
    return receipt


def exclusion_manifest(path: Path) -> dict:
    raw = path.read_bytes()
    rows = _API["jsonl"](raw)
    if len(rows) != 30 or len({r["id"] for r in rows}) != 30:
        raise ValueError("pilot exclusion must include all 30 unique requests")
    return {
        "path": str(path),
        "sha256": byte_digest(raw),
        "ids": [r["id"] for r in rows],
        "request_sha256": _API["request_hashes"]([{"manifest": row} for row in rows]),
    }


def reject_pilot(records: list[dict], excluded: dict) -> None:
    if set(_API["request_hashes"](records)) & set(excluded["request_sha256"]) or {
        r["id"] for r in records
    } & set(excluded["ids"]):
        raise ValueError("coding cohort overlaps ALL30 pilot written OR spoken requests")


def coding_bundle(ready_path: Path, cache: Path, phase: str, snapshot: Path) -> tuple:
    raw = ready_path.read_bytes()
    ready = strict_json(raw)
    split = "dev" if phase == "dev" else "test"
    expected = 64 if split == "dev" else (69 if phase == "controls-test" else 171)
    if (
        ready.get("status") != "complete"
        or ready.get("split") not in (None, split)
        or ready.get("clips") != expected
    ):
        raise ValueError(f"coding readiness needs complete {expected} {split} recordings")
    manifest_path = Path(ready["manifest"])
    dataset = manifest_path.parent
    manifest_raw = manifest_path.read_bytes()
    manifest_rows = _API["jsonl"](manifest_raw)
    manifest = {r["id"]: r for r in manifest_rows}
    if (
        len(manifest) != expected
        or len(manifest_rows) != expected
        or any(r["split"] != split for r in manifest_rows)
    ):
        raise ValueError("coding manifest must exactly match fixed complete cohort")
    distribution = {
        "contexts": sorted({r["context_id"] for r in manifest_rows}),
        "speakers": sorted({r.get("speaker", "") for r in manifest_rows}),
        "distinct_request_pairs": len(
            {
                tuple(" ".join(r[field].casefold().split()) for field in ("text", "spoken"))
                for r in manifest_rows
            }
        ),
    }
    selection = ready.get("selection", ready.get("selection_provenance"))
    selection_raw = None
    selection_path = dataset / "cohort-policy.json"
    if selection is None and selection_path.exists():
        selection_raw = selection_path.read_bytes()
        selection = strict_json(selection_raw)
        if selection.get("count") != expected or set(selection.get("selected_ids", [])) != set(
            manifest
        ):
            raise ValueError("cohort selection policy must exactly match manifest IDs")
    if split == "dev" and (
        not isinstance(selection, dict)
        or not isinstance(selection.get("seed"), int)
        or isinstance(selection["seed"], bool)
        or len(distribution["contexts"]) < 2
        or len(distribution["speakers"]) < 2
    ):
        raise ValueError("coding DEV needs recorded fixed seed and spread across contexts/voices")
    # Producer may export joined ASR/phone cache rows without running downstream fusion.
    source = ready.get("recordings", ready.get("source", ready.get("source_path")))
    if source is None:
        paths = [
            p
            for key, p in ready["records"].items()
            if key == "source" or key.endswith(("--fusion", "--acoustic"))
        ]
        if len(paths) != 1:
            raise ValueError("readiness requires one explicit joined ASR/phone recording source")
        source = paths[0]
    source_raw = Path(source).read_bytes()
    if ready.get("manifest_sha256", byte_digest(manifest_raw)) != byte_digest(
        manifest_raw
    ) or ready.get("source_sha256", byte_digest(source_raw)) != byte_digest(source_raw):
        raise ValueError("completed marker manifest/source checksum mismatch")
    rows = _API["jsonl"](source_raw)
    if (
        len(rows) != expected
        or {r["id"] for r in rows} != set(manifest)
        or any(r.get("status") != "ok" for r in rows)
    ):
        raise ValueError("coding cache source must exactly cover complete cohort")
    contexts, hashes, identities, records = {}, {}, {"asr": {}, "phones": {}}, []
    snapshots = {"ready.json": raw, "manifest.jsonl": manifest_raw, "source.jsonl": source_raw}
    if selection_raw is not None:
        snapshots["cohort-policy.json"] = selection_raw
    for row in rows:
        item = manifest[row["id"]]
        audio = _API["contained"](dataset, item["audio"])
        sha = byte_digest(audio.read_bytes())
        if (
            row.get("audio_sha256") != sha
            or row.get("split") != split
            or row.get("asr_context_applied") is not False
        ):
            raise ValueError(
                "coding recording must match audio/split and use independent unhinted ASR"
            )
        with wave.open(str(audio)) as handle:
            duration = handle.getnframes() / handle.getframerate()
            if handle.getframerate() != 16000 or handle.getnchannels() != 1 or duration <= 0:
                raise ValueError("coding audio must be mono 16kHz")
        context_id = item["context_id"]
        if context_id not in contexts:
            content = _API["contained"](dataset / "contexts", f"{context_id}.json").read_bytes()
            value = strict_json(content)
            contexts[context_id] = ContextBundle(
                [Term(**t) for t in value["terms"]],
                value.get("snippets", []),
                value.get("summary", ""),
            )
            hashes[context_id] = byte_digest(content)
            snapshots[f"contexts/{context_id}.json"] = content
        if row.get("context_sha256") != object_digest(asdict(contexts[context_id])):
            raise ValueError("coding project context does not match cached source")
        loaded, stage_hashes = {}, {}
        for stage in ("asr", "phones"):
            key = row["stages"][stage]["key"]
            if "cache_paths" in ready and str((cache / stage / f"{key}.json").resolve()) not in {
                str(Path(p).resolve()) for p in ready["cache_paths"][stage]
            }:
                raise ValueError("coding cache key absent from complete marker")
            loaded[stage], identity, content = load_stage(cache, stage, key, sha)
            identities[stage][object_digest(identity)] = identity
            stage_hashes[stage] = byte_digest(content)
            snapshots[f"{stage}/{key}.json"] = content
        records.append(
            {
                "id": row["id"],
                "manifest": item,
                "transcript": loaded["asr"],
                "phones": loaded["phones"],
                "audio_sha256": sha,
                "stage_sha256": stage_hashes,
                "audio_duration_s": duration,
                "condition": "noise" if row["id"].endswith("-noise") else "clean",
                "context_policy": row.get("context_policy", "ordinary"),
                "eligibility": timing_eligibility(loaded["asr"], loaded["phones"], duration),
            }
        )
    if any(len(values) != 1 for values in identities.values()):
        raise ValueError("coding cohort requires one pinned ASR and phone producer identity")
    snapshot.mkdir(parents=True, exist_ok=False)
    for name, content in snapshots.items():
        path = _API["contained"](snapshot, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return (
        records,
        contexts,
        {
            "ready_path": str(ready_path),
            "ready_sha256": byte_digest(raw),
            "manifest_sha256": byte_digest(manifest_raw),
            "source_sha256": byte_digest(source_raw),
            "context_sha256": hashes,
            "identities": identities,
            "snapshot": str(snapshot),
            "context_policies": sorted({r["context_policy"] for r in records}),
            "selection_provenance": selection,
            "distribution": distribution,
        },
    )


def namespaced(records: list[dict], contexts: dict, label: str) -> tuple:
    # Different datasets may reuse context IDs; keep their vocabularies distinct.
    return (
        [
            dict(
                r, manifest=dict(r["manifest"], context_id=f"{label}/{r['manifest']['context_id']}")
            )
            for r in records
        ],
        {f"{label}/{key}": value for key, value in contexts.items()},
    )


def constraints_pass(candidate: dict, asr: dict, aliases: dict) -> bool:
    return all(
        candidate[key] <= base[key]
        for base in (asr, aliases)
        for key in (
            "false_terms",
            "negative_false_terms",
            "negative_inserted_utterances",
            "word_errors",
        )
    )


def conditional_metrics(rows: list[dict], records: list[dict], contexts: dict) -> dict:
    hits = targets = 0
    for row, record in zip(rows, records):
        if row["id"] != record["id"]:
            raise AssertionError("conditional comparison must keep matched audio order")
        item = record["manifest"]
        vocabulary = {term.text for term in contexts[item["context_id"]].terms}
        available = [target for target in item["target_terms"] if target in vocabulary]
        metrics = _API["score_text"](
            item["text"], row["text"], available, list(vocabulary)
        ).to_dict()
        row["targets_available_in_context"] = available
        row["conditional_metrics"] = metrics
        hits += metrics["target_hits"]
        targets += metrics["target_count"]
    return {
        "target_hits": hits,
        "target_count": targets,
        "term_acc": hits / targets if targets else None,
    }


def choose(trials: list[dict], no_phone: dict) -> int | None:
    eligible = [i for i, row in enumerate(trials) if row["controls_constraints_pass"]]
    if not eligible:
        return None
    selected = min(
        eligible,
        key=lambda i: (
            -trials[i]["objective"]["utility"],
            trials[i]["objective"]["word_errors"],
            i,
        ),
    )
    objective = trials[selected]["objective"]
    return (
        selected
        if (-objective["utility"], objective["word_errors"]) <= (0, no_phone["word_errors"])
        else None
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("D:/contextvoice-data/cache/baselines"))
    parser.add_argument("--controls-ready", type=Path)
    parser.add_argument("--controls-frozen", type=Path, required=True)
    parser.add_argument("--exclude-pilot-manifest", type=Path, required=True)
    parser.add_argument(
        "--phase", choices=("dev", "test", "controls-test", "release-catalog"), required=True
    )
    parser.add_argument("--prior-frozen", type=Path)
    parser.add_argument("--context-catalog-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.output, args.frozen):
        if not path.is_absolute() or path.drive.upper() != "D:":
            parser.error("all outputs/freeze artifacts must stay on absolute D: paths")
    if args.output.exists() or (args.phase == "dev" and args.frozen.exists()):
        parser.error("output/freeze exists; choose new paths")
    if args.phase == "dev" and not args.controls_ready:
        parser.error("coding DEV needs original complete controls negative constraints")
    if args.phase == "release-catalog":
        if not args.prior_frozen or not args.context_catalog_dir:
            parser.error(
                "catalog release requires existing numeric freeze and pre-existing frozen catalog"
            )
        import json

        print(
            json.dumps(
                release_catalog(
                    args.prior_frozen, args.context_catalog_dir, args.frozen, args.output
                ),
                indent=2,
            )
        )
        return
    if not args.ready:
        parser.error("cache replay requires --ready")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    controls_raw = args.controls_frozen.read_bytes()
    controls_freeze = strict_json(controls_raw)
    if (
        controls_freeze.get("phase") != "dev"
        or locked_config(controls_freeze["config"]) != FusionConfig()
    ):
        raise ValueError("original controls freeze must retain strict conservative defaults")
    excluded = exclusion_manifest(args.exclude_pilot_manifest)
    coding, coding_ctx, provenance = coding_bundle(
        args.ready,
        args.cache,
        args.phase,
        args.output.parent / f"{args.output.stem}.coding.snapshot",
    )
    if args.phase == "controls-test":
        _API["reject_overlap"](coding, controls_freeze)
        if (
            controls_freeze["implementation_sha256"] != _API["implementation_hashes"]()
            or controls_freeze["provenance"]["identities"] != provenance["identities"]
        ):
            raise ValueError("original controls frozen policy or producer identity changed")
        adapter = PhoneticsAdapter()
        if not adapter.ipa("auth provider"):
            raise ValueError("local G2P unavailable")
        methods = {
            "asr": _API["replay"](coding, coding_ctx, None, False, adapter),
            "no_phones": _API["replay"](coding, coding_ctx, FusionConfig(), False, adapter),
            "phones": _API["replay"](
                coding,
                coding_ctx,
                locked_config(controls_freeze["config"]),
                controls_freeze["enable_acoustic_replacements"],
                adapter,
            ),
        }
        report = {
            "phase": "controls-test-diagnostic",
            "label": "recorded unhinted ASR/phones; synthetic controls; prior TEST exposure",
            "independence": "exposed controls TEST diagnostic, not blind holdout; no selection",
            "provenance": provenance,
            "frozen_sha256": byte_digest(controls_raw),
            "frozen_at_utc": controls_freeze["frozen_at_utc"],
            "config": controls_freeze["config"],
            "core_implementation_matches_original_freeze": True,
            "reader": "joined acoustics source adapted without changing frozen fusion policy",
            **_API["comparisons"](methods),
            "predictions": methods["phones"],
            "no_phone_predictions": methods["no_phones"],
            "coverage_eligibility": _API["coverage_eligibility"](coding),
            "spend_usd": 0,
            "paid_calls": 0,
        }
        _API["write_json"](args.output, report)
        import json

        print(
            json.dumps(
                {
                    "phase": report["phase"],
                    "all": report["groups"]["all"],
                    "acoustic_changed_utterances": report["acoustic_changed_utterances"],
                },
                indent=2,
            )
        )
        return
    reject_pilot(coding, excluded)
    coding, coding_ctx = namespaced(coding, coding_ctx, "coding")
    records, contexts = list(coding), dict(coding_ctx)
    coding_ids = {r["id"] for r in coding}
    control_ids, control_provenance = set(), None
    if args.phase == "dev":
        controls, controls_ctx, control_provenance = _API["source_bundle"](
            args.controls_ready,
            args.cache,
            "dev",
            args.output.parent / f"{args.output.stem}.controls.snapshot",
        )
        if control_provenance["ready_sha256"] != controls_freeze["provenance"]["ready_sha256"]:
            raise ValueError("constraints must come from original frozen controls recordings")
        controls = [r for r in controls if not r["manifest"]["target_terms"]]
        if len(controls) != 46:
            raise ValueError("coding DEV requires all original 46 negative controls")
        controls, controls_ctx = namespaced(controls, controls_ctx, "controls")
        control_ids = {r["id"] for r in controls}
        if coding_ids & control_ids:
            raise ValueError("coding/control recording IDs collide")
        records += controls
        contexts.update(controls_ctx)
        require_complete_dev(records, coding_ids | control_ids)
    adapter = PhoneticsAdapter()
    if not adapter.ipa("auth provider"):
        raise ValueError("local G2P unavailable")
    asr = _API["replay"](records, contexts, None, False, adapter)
    aliases = _API["replay"](records, contexts, FusionConfig(), False, adapter)
    no_phone = _API["summary"](aliases)
    trials = []
    if args.phase == "dev":
        asr_control = _API["summary"]([r for r in asr if r["id"] in control_ids])
        alias_control = _API["summary"]([r for r in aliases if r["id"] in control_ids])
        signatures = set()
        for config in acoustic_grid():
            predictions = _API["replay"](records, contexts, config, True, adapter)
            aggregate = _API["summary"](predictions)
            controls_summary = _API["summary"]([r for r in predictions if r["id"] in control_ids])
            signatures.add(object_digest([(r["id"], r["text"]) for r in predictions]))
            trials.append(
                {
                    "config": asdict(config),
                    "summary": aggregate,
                    "objective": acoustic_objective(aggregate, no_phone),
                    "controls_summary": controls_summary,
                    "controls_constraints_pass": constraints_pass(
                        controls_summary, asr_control, alias_control
                    ),
                }
            )
        selected = choose(trials, no_phone)
        config = acoustic_grid()[selected] if selected is not None else FusionConfig()
        freeze = {
            "schema": 1,
            "phase": "dev",
            "protocol": "coding64-plus-original-controls46",
            "frozen_at_utc": datetime.now(UTC).isoformat(),
            "config": asdict(config),
            "selected_trial": selected,
            "enable_acoustics": selected is not None,
            "selection": "DEV64+controls46; require no increased controls false terms/negative insertions/WER vs ASR and aliases; recovered targets-2*added false terms vs matched aliases then WER; original strict defaults win ties",
            "original_controls_frozen_sha256": byte_digest(controls_raw),
            "coding_provenance": provenance,
            "controls_provenance": control_provenance,
            "pilot_exclusion": excluded,
            "implementation_sha256": fingerprint(),
            "development_ids": [r["id"] for r in records],
            "development_audio_sha256": sorted({r["audio_sha256"] for r in records}),
            "development_request_sha256": _API["request_hashes"](records),
            "grid_size": len(trials),
            "distinct_grid_plain_outputs": len(signatures),
            "threshold_sensitivity_observed": len(signatures) > 1,
        }
        _API["write_json"](args.frozen, freeze)
    else:
        freeze = strict_json(args.frozen.read_bytes())
        if (
            freeze.get("protocol") != "coding64-plus-original-controls46"
            or freeze.get("phase") != "dev"
        ):
            raise ValueError("coding TEST needs separate coding DEV freeze")
        config = locked_config(freeze["config"])
        _API["reject_overlap"](records, freeze)
        if (
            freeze["implementation_sha256"] != fingerprint()
            or freeze["coding_provenance"]["identities"] != provenance["identities"]
            or freeze["coding_provenance"]["context_policies"] != provenance["context_policies"]
            or freeze["original_controls_frozen_sha256"] != byte_digest(controls_raw)
            or freeze["pilot_exclusion"] != excluded
        ):
            raise ValueError(
                "frozen policy, producer, context mode, controls or pilot exclusions changed"
            )
        validate_test_contexts(provenance, freeze)
    predictions = _API["replay"](records, contexts, config, freeze["enable_acoustics"], adapter)
    methods = {"asr": asr, "no_phones": aliases, "phones": predictions}
    conditional = {
        key: conditional_metrics(rows, records, contexts) for key, rows in methods.items()
    }
    report = {
        "phase": args.phase,
        "protocol": freeze["protocol"],
        "label": "cached actual ASR/phones; nonpilot synthetic coding; matched per-record context/vocabulary",
        "frozen_sha256": byte_digest(args.frozen.read_bytes()),
        "frozen_at_utc": freeze["frozen_at_utc"],
        "original_controls_frozen_sha256": byte_digest(controls_raw),
        "config": asdict(config),
        "provenance": provenance,
        "controls_provenance": control_provenance,
        "pilot_exclusion": excluded,
        "trials_dev_only": trials,
        **_API["comparisons"](methods),
        "coding": _API["comparisons"](
            {key: [r for r in rows if r["id"] in coding_ids] for key, rows in methods.items()}
        ),
        "controls": _API["comparisons"](
            {key: [r for r in rows if r["id"] in control_ids] for key, rows in methods.items()}
        ),
        "predictions": predictions,
        "no_phone_predictions": aliases,
        "context_matched_conditional": conditional,
        "conditional_acoustic_target_gain": conditional["phones"]["target_hits"]
        - conditional["no_phones"]["target_hits"],
        "conditional_format_target_gain": conditional["no_phones"]["target_hits"]
        - conditional["asr"]["target_hits"],
        "coverage_eligibility": _API["coverage_eligibility"](coding),
        "threshold_sensitivity_observed": freeze["threshold_sensitivity_observed"],
        "context_catalog": freeze.get("context_catalog"),
        "numeric_freeze_sha256": freeze.get("numeric_freeze_sha256"),
        "release_at_utc": freeze.get("release_at_utc"),
        "repositories_unseen_in_dev": sorted(
            set(provenance["context_sha256"]) - set(freeze["coding_provenance"]["context_sha256"])
        ),
        "spend_usd": 0,
        "paid_calls": 0,
        "independence": "pilot ALL and exposed controls TEST remain separate diagnostics; coding TEST excludes all pilot/DEV exact requests; synthetic repeated families/voices limit generalization",
    }
    _API["write_json"](args.output, report)
    import json

    print(
        json.dumps(
            {
                "phase": args.phase,
                "frozen_sha256": report["frozen_sha256"],
                "coding": report["coding"]["groups"]["all"],
                "controls": report["controls"]["groups"]["all"],
                "acoustic_changed_utterances": report["acoustic_changed_utterances"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
