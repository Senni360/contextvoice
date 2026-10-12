"""Independent full human audit: verify exact source identity, then replay aliases.

No ASR models load. Producer ASR measurements and current replay time stay separate.
The producer's scripts, datasets, contexts and caches are read-only.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import public_human_run as h

from contextvoice.eval.manifest import load_context
from contextvoice.eval.runner import PipelineInput, load_audio
from contextvoice.fusion import fuse_no_phones
from contextvoice.fusion.config import FusionConfig
from contextvoice.types import ContextBundle, Term, Transcript, WordHyp


def producer_digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def recorded_sources(plan):
    """Validate every recorded file; retain producer bytes as the identity."""
    verified = {}
    for original, expected in plan["source_hashes"].items():
        relative = original.replace("\\", "/")
        if relative in verified:
            raise ValueError("Duplicate recorded source path")
        path = (h.ROOT / relative).resolve()
        if not path.is_relative_to(h.ROOT.resolve()):
            raise ValueError("Recorded source escapes checkout")
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise ValueError(f"Recorded source missing: {relative}") from exc
        actual = hashlib.sha256(raw).hexdigest()
        lf = raw.replace(b"\r\n", b"\n")
        candidates = {actual}
        if path.suffix == ".py":
            candidates.update(
                hashlib.sha256(value).hexdigest() for value in (lf, lf.replace(b"\n", b"\r\n"))
            )
        if expected not in candidates:
            raise ValueError(f"Consumer source changed after freeze: {relative}")
        verified[relative] = {
            "producer_sha256": expected,
            "checkout_sha256": actual,
            "line_endings_only": actual != expected,
        }
    return verified


def component_digest(plan, package):
    recorded_sources(plan)
    normalized = {
        name.replace("\\", "/"): (name, checksum)
        for name, checksum in plan["source_hashes"].items()
    }
    common = [f"src/contextvoice/{name}" for name in ("types.py", "config.py", "util.py")]
    paths = common + sorted(
        name
        for name in normalized
        if name.startswith(f"src/contextvoice/{package}/") and name.endswith(".py")
    )
    if len(paths) == len(common):
        raise ValueError(f"Recorded component absent: {package}")
    entries = []
    for relative in paths:
        original, expected = normalized[relative]
        separator = "\\" if "\\" in original else "/"
        # Preserve the producer's original path spelling and recorded byte hash.
        entries.append((separator.join(relative.split("/")[2:]), expected))
    return h.digest(entries)


@contextmanager
def pinned_consumer(plan):
    """Fail if replay executes an added component or code from another checkout."""
    allowed = {(h.ROOT / name.replace("\\", "/")).resolve() for name in plan["source_hashes"]}
    root = (h.ROOT / "src/contextvoice").resolve()
    previous = sys.getprofile()
    cache = {}

    def check(frame, event, arg):
        if event == "call":
            filename = frame.f_code.co_filename
            namespace = frame.f_globals.get("__name__", "")
            namespace = namespace if isinstance(namespace, str) else ""
            key = (filename, namespace)
            if key not in cache:
                path = Path(filename).resolve()
                parts = tuple(part.casefold() for part in path.parts)
                package_path = any(
                    parts[index] in {"src", "site-packages", "dist-packages"}
                    and parts[index + 1] == "contextvoice"
                    for index in range(len(parts) - 1)
                )
                relevant = package_path or namespace == "contextvoice" or namespace.startswith(
                    "contextvoice."
                )
                cache[key] = not relevant or (path.is_relative_to(root) and path in allowed)
            if not cache[key]:
                raise ValueError(f"Replay executed unpinned source: {filename}")
        if previous is not None:
            previous(frame, event, arg)

    sys.setprofile(check)
    try:
        yield
    finally:
        sys.setprofile(previous)


def verify_payload(entry, cache, identity, audio_hash):
    expected = {
        "schema": 1,
        "stage": "asr",
        "identity": identity,
        "audio_sha256": audio_hash,
        "audio_contract": "mono_float32_16000",
        "context": None,
    }
    if cache["schema"] != 1 or cache["key_inputs"] != expected:
        raise ValueError("Cache ASR/audio/backend/context identity mismatch")
    if producer_digest(expected) != entry["key"]:
        raise ValueError("Cache key differs from exact key inputs")
    if producer_digest(cache["result"]) != cache["payload_sha256"]:
        raise ValueError("Cached transcript payload hash mismatch")
    if entry["audio_sha256"] != audio_hash:
        raise ValueError("Handoff audio hash mismatch")
    return Transcript(
        **{**cache["result"], "words": [WordHyp(**w) for w in cache["result"]["words"]]}
    )


def verify_dependencies(identity):
    for name, expected in identity["dependencies"].items():
        if version(name) != expected:
            raise ValueError(f"Producer backend dependency mismatch: {name}")


def verify_cached_source(entry, cache, identity, audio_hash, source):
    transcript = verify_payload(entry, cache, identity, audio_hash)
    if asdict(transcript) != source["base_transcript"]:
        raise ValueError("Producer prediction differs from verified cached payload")
    if source["stages"]["asr"]["key"] != entry["key"]:
        raise ValueError("Producer row uses another ASR cache identity")
    if transcript.text != source["hypothesis"]:
        raise ValueError("Producer text differs from verified cached payload")
    return transcript


def audit(frozen_run, handoff_path, run):
    if run.drive.lower() != "d:":
        raise ValueError("Artifacts must live on D:")
    run.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    plan = json.loads((frozen_run / "plan.json").read_text(encoding="utf-8"))
    source_verification = recorded_sources(plan)
    additions = {
        str(path.relative_to(h.ROOT)): h.file_hash(path)
        for package in ("asr", "fusion")
        for path in (h.ROOT / "src/contextvoice" / package).rglob("*.py")
        if path.relative_to(h.ROOT).as_posix() not in source_verification
    }
    handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
    producer = json.loads(Path(handoff["source_report"]).read_text(encoding="utf-8"))
    if (
        handoff["status"] != "complete"
        or handoff["count"] != 400
        or producer["status"] != "complete"
    ):
        raise ValueError("Producer predictions are incomplete")
    if plan["model_hashes"] != handoff["model_assets_sha256"]:
        raise ValueError("Model asset identity mismatch")
    if plan["model_revision"] != handoff["model_revision"]:
        raise ValueError("Model revision mismatch")
    expected_params = {
        "quantization": None,
        "chunk_seconds": 20.0,
        "providers": ["CPUExecutionProvider"],
        "intra_op_threads": 2,
        "inter_op_threads": 1,
        "execution_mode": "ORT_SEQUENTIAL",
        "timestamps": True,
    }
    if handoff["model_params"] != expected_params:
        raise ValueError("Backend/model configuration mismatch")
    expected_config = {
        "engine": "parakeet",
        "device": "cpu",
        "model": "nemo-parakeet-tdt-0.6b-v3",
        "cpu_threads": 2,
        "seed": 42,
        "downstream_hints": False,
        "asr_options": {},
        "fusion_options": {},
        "context_policy": "ordinary",
    }
    config = producer["metadata"]["config"]
    if any(config[key] != value for key, value in expected_config.items()):
        raise ValueError("Producer configuration mismatch")
    identities = list(handoff["identities"].values())
    if len(identities) != 1:
        raise ValueError("Mixed producer ASR identities")
    identity = identities[0]
    if identity["implementation"] != component_digest(plan, "asr"):
        raise ValueError("ASR source mismatch")
    verify_dependencies(identity)
    if producer["metadata"]["component_source_sha256"]["fusion"] != component_digest(
        plan, "fusion"
    ):
        raise ValueError("Alias consumer source differs from producer")
    # JSON arrays faithfully represent the tuple configuration field.
    if (
        json.loads(json.dumps(asdict(FusionConfig(mode="conservative"))))
        != plan["settings"]["fusion"]
    ):
        raise ValueError("Alias policy differs from frozen consumer settings")
    entries = {entry["id"]: entry for entry in handoff["records"]}
    expected_ids = {row["id"] for row in plan["rows"]}
    if (
        len(handoff["records"]) != 400
        or len(plan["rows"]) != 400
        or len(entries) != 400
        or set(entries) != expected_ids
    ):
        raise ValueError("Handoff cohort differs from frozen all400")
    source_rows, producer_aliases = {}, {}
    source_files = {}
    for dataset, path in handoff["source_recordings"].items():
        source_files[path] = h.file_hash(path)
        rows = list(map(json.loads, Path(path).read_text(encoding="utf-8").splitlines()))
        aliases_path = Path(path.replace("--plain.jsonl", "--aliases.jsonl"))
        source_files[str(aliases_path)] = h.file_hash(aliases_path)
        aliases = list(map(json.loads, aliases_path.read_text(encoding="utf-8").splitlines()))
        if len(rows) != h.COHORTS[dataset] or len(aliases) != h.COHORTS[dataset]:
            raise ValueError("Producer cohort row count mismatch")
        for row in rows:
            if row["id"] in source_rows:
                raise ValueError("Duplicate producer ID")
            source_rows[row["id"]] = row
        for row in aliases:
            if row["id"] in producer_aliases:
                raise ValueError("Duplicate producer alias ID")
            producer_aliases[row["id"]] = row
    if set(source_rows) != expected_ids or set(producer_aliases) != expected_ids:
        raise ValueError("Producer predictions omit frozen IDs")
    plan.update(
        external_cache_reused=True,
        cache_reuse_note="Exact400 identity/payload audit",
        audit_source_files_sha256=source_files,
        audit_handoff_sha256=h.file_hash(handoff_path),
        audit_producer_report_sha256=h.file_hash(handoff["source_report"]),
        audit_script_sha256=h.file_hash(__file__),
        audit_started_at=h.utc_now(),
        audit_source_verification=source_verification,
        audit_unexecuted_component_additions=additions,
    )
    h.write_json(run / "plan.json", plan)
    results, equality = [], {"plain_equal": 0, "aliases_equal": 0}
    for record in plan["rows"]:
        row_start = time.perf_counter()
        source = source_rows[record["id"]]
        alias_source = producer_aliases[record["id"]]
        if source["status"] != "ok" or alias_source["status"] != "ok":
            raise ValueError("Only complete successful producer predictions may be reused")
        if (
            source["reference"] != record["reference"]
            or source["target_terms"] != record["target_terms"]
        ):
            raise ValueError("Producer scoring reference/targets differ from frozen cohort")
        request = PipelineInput(record["id"], Path(record["audio_path"]), record["context_id"])
        context = ContextBundle(
            [Term(**t) for t in record["context"]["terms"]],
            record["context"]["snippets"],
            record["context"]["summary"],
        )
        if (
            source["audio_sha256"] != h.file_hash(request.audio_path)
            or source["audio_sha256"] != record["audio_sha256"]
        ):
            raise ValueError("Frozen/producer audio hash mismatch")
        source_root = Path(source["audio"]).parent.parent
        source_context = source_root / "contexts" / f"{source['context_id']}.json"
        if (
            source["context_id"] != request.context_id
            or asdict(load_context(source_context)) != asdict(context)
            or h.file_hash(source_context) != record["context_sha256"]
            or source["context_sha256"] != producer_digest(asdict(context))
            or alias_source["context_sha256"] != source["context_sha256"]
        ):
            raise ValueError("Exact per-record context mismatch")
        entry = entries[request.id]
        cache = json.loads(Path(entry["cache_path"]).read_text(encoding="utf-8"))
        transcript = verify_cached_source(entry, cache, identity, record["audio_sha256"], source)
        _, duration = load_audio(request.audio_path)
        metadata = h.validate_words(transcript, duration)
        prepare_s = time.perf_counter() - row_start
        aliases_start = time.perf_counter()
        with pinned_consumer(plan):
            aliases = fuse_no_phones(
                copy.deepcopy(transcript),
                copy.deepcopy(context),
                config=FusionConfig(mode="conservative"),
            )
        if transcript.text != source["hypothesis"] or aliases.plain() != alias_source["hypothesis"]:
            raise ValueError("Cached replay differs from producer text")
        aliases_s = time.perf_counter() - aliases_start
        equality["plain_equal"] += transcript.text == source["hypothesis"]
        equality["aliases_equal"] += aliases.plain() == alias_source["hypothesis"]
        result = {
            "id": record["id"],
            "dataset": record["dataset"],
            "audio_sha256": record["audio_sha256"],
            "context_sha256": record["context_sha256"],
            "model_sha256": plan["model_sha256"],
            "settings_sha256": plan["settings_sha256"],
            "source_sha256": plan["source_sha256"],
            "execution": "verified_cache_replay",
            "cache_path": entry["cache_path"],
            "cache_file_sha256": h.file_hash(entry["cache_path"]),
            "cache_key": entry["key"],
            "payload_sha256": cache["payload_sha256"],
            "source_asr_s": cache["observed_stage_wall_ms"] / 1000,
            "source_asr_created_at": cache["created_at"],
            "audio_duration_s": duration,
            "prepare_s": prepare_s,
            "asr_s": 0.0,
            "startup": "historical_unknown",
            "source_words": asdict(transcript)["words"],
            "word_metadata": metadata,
            "source_text": transcript.text,
            "record_wall_s": time.perf_counter() - row_start,
            "variants": {
                "plain": {"status": "ok", "text": transcript.text, "postprocess_s": 0.0},
                "aliases": {
                    "status": "ok",
                    "text": aliases.plain(),
                    "postprocess_s": aliases_s,
                    "rich": asdict(aliases),
                },
            },
        }
        h.append_json(run / "outputs.jsonl", result)
        results.append(result)
    elapsed = time.perf_counter() - started
    report = h.finalize(run, {"wall_s": elapsed, "timeout": False, "returncode": 0})
    report.update(
        fresh_cpu_inference=False,
        execution="verified_exact_cache_replay",
        producer_prediction_equality=equality,
        recorded_source_asr_s=sum(r["source_asr_s"] for r in results),
        recorded_source_asr_rtf=sum(r["source_asr_s"] for r in results)
        / sum(r["audio_duration_s"] for r in results),
        replay_wall_s=elapsed,
        replay_wall_rtf=report["supervisor_wall_rtf"],
        historical_startup="Not separated by producer; cannot call all400 warm.",
        partial_fresh_episode=str(frozen_run),
        identity_checks={
            "records": 400,
            "model_assets": True,
            "backend_config": True,
            "dependency_versions": True,
            "asr_source": True,
            "fusion_source_config": True,
            "audio_context": True,
            "payloads": True,
        },
    )
    for dataset in report["datasets"].values():
        for variant in dataset.values():
            variant["timing"]["asr_rtf"] = None
            variant["timing"]["asr_s"] = None
            variant["timing"]["note"] = (
                "Replay only: stage_rtf is current aliases; source ASR timing recorded separately."
            )
    report["notes"].append(
        "Original independent fresh episode stopped at209; retained, excluded from full audit latency."
    )
    h.write_json(run / "report.json", report)
    h.write_json(
        run / "READY.json",
        {
            "ready": True,
            "cohort_records": 400,
            "variant_outcomes": 800,
            "execution": "verified_exact_cache_replay",
            "report_sha256": h.file_hash(run / "report.json"),
        },
    )
    print(
        json.dumps(
            {
                "records": 400,
                "producer_prediction_equality": equality,
                "replay_wall_s": elapsed,
                "report": str(run / "report.json"),
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--frozen-run", type=Path, default=Path("D:/contextvoice-data/runs/public-human/full-cpu2")
    )
    parser.add_argument(
        "--handoff",
        type=Path,
        default=Path("D:/contextvoice-data/runs/baselines-real/public-human-cache-ready.json"),
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("D:/contextvoice-data/runs/public-human/full-cache-audit"),
    )
    args = parser.parse_args()
    if (
        Path(sys.executable).resolve()
        != Path("D:/contextvoice-data/venv/Scripts/python.exe").resolve()
    ):
        parser.error("Use shared Python for exact dependency identity")
    audit(args.frozen_run, args.handoff, args.run_dir)


if __name__ == "__main__":
    main()
