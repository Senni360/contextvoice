"""Usage: python scripts/baselines_run.py {validate,plan,run} --help."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from baselines_harness import (
    SCHEMA,
    VARIANTS,
    WER_NOTE,
    ExternalPhoneCache,
    RealStages,
    RunConfig,
    StageCache,
    UnavailableVariant,
    assert_local_source,
    d_path,
    digest,
    file_digest,
    implementation_digest,
    load_records,
    metadata,
    metric_backend,
    run_variant,
    seed_runtime,
    select_records,
    strict_json,
    summarize,
    utc_now,
    validate_variant,
    write_json,
)

PERFORMANCE_ROOT = Path("D:/contextvoice-data/runs/performance-gpu")


def has_expired(value: dict) -> bool:
    """Only a valid explicit timezone-aware expiry releases an abandoned pause."""
    try:
        deadline = datetime.fromisoformat(value["expires_at"])
        return deadline.tzinfo is not None and datetime.now(UTC) >= deadline
    except (KeyError, TypeError, AttributeError, ValueError):
        return False


def wait_for_gpu_lane(
    root: Path = PERFORMANCE_ROOT, *, sleep=time.sleep, pause_request: Path | None = None
) -> float:
    """Yield outside the GPU lock for the entire authorized performance episode."""
    started = time.perf_counter()
    announced = False
    pause_request = pause_request or root.parent / "baselines-real/gpu-pause-requested.json"
    warm_http = root.parent / "warm-http"

    def released():
        marker = root / "gpu-complete.json"
        if not marker.is_file():
            return False
        if not (root / "resident-extension-authorized.json").is_file():
            return True
        try:
            completion = json.loads(marker.read_text(encoding="utf-8"))
            return (
                isinstance(completion, dict)
                and completion.get("resident_extension_complete") is True
            )
        except (OSError, json.JSONDecodeError):
            return False

    def http_pending():
        authorization = warm_http / "gpu-authorized.json"
        if not authorization.is_file() or (warm_http / "gpu-complete.json").is_file():
            return False
        try:
            grant = json.loads(authorization.read_text(encoding="utf-8"))
            if not isinstance(grant, dict):
                return True
            return grant.get("authorized") is True and not has_expired(grant)
        except (OSError, json.JSONDecodeError):
            return True  # A grant being written must not race a model acquisition.

    def explicit_pause():
        if not pause_request.is_file():
            return False
        try:
            return not has_expired(json.loads(pause_request.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            return True

    while (
        explicit_pause()
        or ((root / "gpu-authorized.json").is_file() and not released())
        or http_pending()
    ):
        if not announced:
            print(
                json.dumps(
                    {
                        "gpu_coordination_paused": True,
                        "performance_completion": str(root / "gpu-complete.json"),
                        "warm_http_completion": str(warm_http / "gpu-complete.json"),
                    }
                ),
                flush=True,
            )
            announced = True
        sleep(1)
    return (time.perf_counter() - started) * 1000 if announced else 0.0


def parser():
    p = argparse.ArgumentParser(description="Bounded $0 ContextVoice ablation harness")
    p.add_argument("action", choices=("validate", "plan", "run"))
    p.add_argument(
        "--manifest",
        type=Path,
        action="append",
        required=True,
        help="repeat to select datasets; each is validated in full",
    )
    p.add_argument(
        "--dataset", action="append", default=[], help="optional exact manifest parent name filter"
    )
    p.add_argument("--split", action="append", default=[])
    p.add_argument(
        "--repo",
        action="append",
        default=[],
        help="exact context_id (datasets do not have a repo manifest field)",
    )
    p.add_argument("--limit", type=int, default=20, help="maximum utterances PER dataset")
    p.add_argument("--per-repo", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--engine", choices=("whisper", "parakeet"), default="whisper")
    p.add_argument("--model", help="default Whisper large-v3-turbo / Parakeet TDT v3")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument(
        "--context-policy", choices=("ordinary", "strict", "diagnostic"), default="ordinary"
    )
    p.add_argument("--experiment-label")
    p.add_argument(
        "--settings-freeze", type=Path, help="published DEV numeric-policy freeze to snapshot"
    )
    p.add_argument(
        "--pinned-producer-source", type=Path, help="own frozen native acoustic source ZIP"
    )
    p.add_argument(
        "--producer-protocol", type=Path, help="exact checked acoustic identities/source hash"
    )
    p.add_argument("--compute-type")
    p.add_argument("--beam-size", type=int, default=5)
    p.add_argument("--cpu-threads", type=int, help="bounded faster-whisper CPU threads")
    p.add_argument(
        "--warm-batch-size",
        type=int,
        default=0,
        help="1..16 rows per engine.session; record startup separately",
    )
    p.add_argument("--variant", choices=VARIANTS, action="append")
    p.add_argument(
        "--downstream-hints",
        action="store_true",
        help="apply ASR hints before aliases/fusion (Whisper only)",
    )
    p.add_argument("--phone-model", default="facebook/wav2vec2-xlsr-53-espeak-cv-ft")
    p.add_argument("--phone-backend", choices=("torch", "onnx"), default="torch")
    p.add_argument(
        "--external-phone-cache",
        type=Path,
        help="frozen acoustic-only CPU ONNX outputs; quality replay, never fresh latency",
    )
    p.add_argument("--trie-model", default="tiny.en")
    p.add_argument("--trie-strength", type=float, default=2.0)
    for stage in ("asr", "phone", "fusion"):
        p.add_argument(f"--{stage}-options", default="{}", help="bounded JSON constructor options")
    p.add_argument("--cache", type=Path, default=Path("D:/contextvoice-data/cache/baselines"))
    p.add_argument(
        "--cache-mode", choices=("readwrite", "readonly", "off", "refresh"), default="readwrite"
    )
    p.add_argument("--output", type=Path, help="new run directory on D:; refuses overwrite")
    return p


def execute(args) -> int:
    assert_local_source()
    if not 0 <= args.warm_batch_size <= 16:
        raise ValueError("warm-batch-size must be in [0,16]")
    if args.external_phone_cache and args.cache_mode == "off":
        raise ValueError("external phone replay cannot be used with cache-mode off")
    config = RunConfig(
        engine=args.engine,
        device=args.device,
        context_policy=args.context_policy,
        experiment_label=args.experiment_label,
        model=args.model
        or ("large-v3-turbo" if args.engine == "whisper" else "nemo-parakeet-tdt-0.6b-v3"),
        seed=args.seed,
        compute_type=args.compute_type,
        beam_size=args.beam_size,
        cpu_threads=args.cpu_threads,
        downstream_hints=args.downstream_hints,
        phone_model=args.phone_model,
        phone_backend=args.phone_backend,
        trie_model=args.trie_model,
        trie_strength=args.trie_strength,
        asr_options=strict_json(args.asr_options),
        phone_options=strict_json(args.phone_options),
        fusion_options=strict_json(args.fusion_options),
    )
    variants = list(dict.fromkeys(args.variant or ["plain", "hints", "aliases", "fusion"]))
    if bool(args.pinned_producer_source) != bool(args.producer_protocol):
        raise ValueError("pinned producer source and protocol must be provided together")
    if args.pinned_producer_source and (
        set(variants) - {"plain", "hints", "acoustics", "aliases", "fusion"}
        or config.cpu_threads is not None
        or config.phone_backend != "torch"
    ):
        raise ValueError(
            "pinned source supports native acoustics/current fusion; no decoder/thread overrides"
        )
    settings = None
    if args.settings_freeze:
        settings_path = d_path(args.settings_freeze)
        settings = strict_json(settings_path.read_text(encoding="utf-8"))
        if settings.get("phase") != "dev" or not settings.get("frozen_at_utc"):
            raise ValueError("settings-freeze must be a published DEV policy")
        if digest(settings["config"]) != digest(asdict(RealStages(config).fusion_config())):
            raise ValueError("requested fusion options differ from frozen DEV policy")
    datasets = []
    for manifest in args.manifest:
        if args.dataset and manifest.parent.name not in args.dataset:
            continue
        records, checksum = load_records(manifest)
        selected = select_records(
            records,
            limit=args.limit,
            seed=args.seed,
            splits=tuple(args.split),
            repos=tuple(args.repo),
            per_repo=args.per_repo,
        )
        datasets.append(
            {
                "manifest": str(manifest.resolve()),
                "manifest_sha256": checksum,
                "dataset": manifest.parent.name,
                "validated_count": len(records),
                "selected_count": len(selected),
                "selected_ids": [r.id for r in selected],
                "selection_sha256": digest([r.id for r in selected]),
                "records": selected,
            }
        )
    if not datasets:
        raise ValueError("no datasets match selection")
    names = [d["dataset"] for d in datasets]
    if len(names) != len(set(names)):
        raise ValueError("manifest parent names must be unique within a run")
    availability = {}
    for variant in variants:
        try:
            validate_variant(variant, config)
            availability[variant] = {"enabled": True}
        except UnavailableVariant as exc:
            availability[variant] = {"enabled": False, "reason": str(exc)}
    plan = {
        "schema_version": SCHEMA,
        "kind": "baseline_plan",
        "created_at": utc_now(),
        "config": asdict(config),
        "variants": availability,
        "selection": {
            "limit_per_dataset": args.limit,
            "per_repo": args.per_repo,
            "splits": args.split,
            "repos": args.repo,
            "seed": args.seed,
            "method": "sha256(seed,id) sorted; exact context_id repo filter",
        },
        "datasets": [{k: v for k, v in d.items() if k != "records"} for d in datasets],
        "wer_note": WER_NOTE,
        "settings_freeze": (
            {
                "path": str(settings_path),
                "sha256": file_digest(settings_path),
                "frozen_at_utc": settings["frozen_at_utc"],
            }
            if settings
            else None
        ),
        "max_attempts": sum(d["selected_count"] for d in datasets)
        * sum(v["enabled"] for v in availability.values()),
    }
    if args.action in {"validate", "plan"}:
        if args.output:
            destination = d_path(args.output)
            destination.mkdir(parents=True, exist_ok=False)
            write_json(destination / f"{args.action}.json", plan)
        print(json.dumps(plan, indent=2))
        return 0
    # Refuse requested LLM variants before any inference, even in mixed runs.
    if any("authorize LLM" in value.get("reason", "") for value in availability.values()):
        raise ValueError("LLM variants disabled under $0 cap; separate lead authorization required")
    enabled = [v for v in variants if availability[v]["enabled"]]
    if not enabled:
        raise ValueError("no enabled variants")
    if args.device == "cuda":
        for worker in ("asr-gpu", "phonetics-real"):
            flag = Path("D:/contextvoice-data/runs") / worker / "gpu-complete.json"
            if not flag.is_file():
                raise ValueError(f"GPU blocked until completion flag exists: {flag}")
    scorer, aggregator = metric_backend()  # Missing eval blocks before loading any models.
    output = d_path(
        args.output
        or Path("D:/contextvoice-data/runs/baselines")
        / (utc_now().replace(":", "-") + "-" + digest(plan)[:8])
    )
    cache_root = d_path(args.cache)
    output.mkdir(parents=True, exist_ok=False)
    if settings:
        settings_copy = output / "artifacts" / "dev-settings.json"
        settings_copy.parent.mkdir(parents=True, exist_ok=True)
        settings_copy.write_bytes(settings_path.read_bytes())
    if args.external_phone_cache:
        if config.phone_backend != "onnx" or config.phone_options:
            raise ValueError("external phones require --phone-backend onnx and no phone-options")
        source = d_path(args.external_phone_cache)
        artifact = output / "artifacts" / "external-phones.jsonl"
        artifact.parent.mkdir()
        artifact.write_bytes(source.read_bytes())
        cache = ExternalPhoneCache(cache_root, args.cache_mode, artifact, config.phone_model)
    else:
        cache = StageCache(cache_root, args.cache_mode)
    inference_enabled = args.cache_mode != "readonly"
    if config.device == "cuda" and inference_enabled:
        wait_for_gpu_lane()
    torch_seeded = seed_runtime(config.seed, device=config.device if inference_enabled else "cpu")
    details = metadata(config)
    details["seeds"]["torch"] = config.seed if torch_seeded else "not used: CPU or readonly replay"
    details.update(cache_root=str(cache_root), cache_mode=args.cache_mode)
    details["settings_freeze"] = plan["settings_freeze"]
    details["warm_batch_size"] = args.warm_batch_size
    details["latency_mode"] = "warm_session" if args.warm_batch_size else "ordinary_calls"
    if args.external_phone_cache:
        details["external_phone_cache"] = {
            "path": cache.source_path,
            "sha256": cache.source_sha256,
            "unique_audio": len(cache.by_audio),
            "role": "cached quality only; no fresh phone inference",
        }
    stages = RealStages(config)
    if args.pinned_producer_source:
        from baselines_pinned import PinnedProducerStages

        source = d_path(args.pinned_producer_source)
        protocol = d_path(args.producer_protocol)
        stages = PinnedProducerStages(
            config, source, protocol, output / "artifacts/pinned-producer"
        )
        details["pinned_acoustic_producer"] = {
            "archive": str(source),
            "archive_sha256": stages.archive_sha256,
            "protocol": str(protocol),
            "protocol_sha256": file_digest(protocol),
            "source_root": str(stages.source_root),
            "identities": {s: stages.identity(s) for s in ("asr", "phones")},
            "role": "exact frozen native acoustic implementation; current checkout scores output",
        }
    details["component_source_sha256"] = {
        name: implementation_digest(name)
        for name in ("asr", "phonetics", "fusion", "decoder", "resolve", "eval")
    }
    if args.pinned_producer_source:
        details["consumer_component_source_sha256"] = dict(details["component_source_sha256"])
        details["component_source_sha256"]["asr"] = stages.identity("asr")["implementation"]
        details["component_source_sha256"]["phonetics"] = stages.identity("phones")[
            "implementation"
        ]
    report = {
        "schema_version": SCHEMA,
        "kind": "baseline_run",
        "status": "running",
        "started_at": utc_now(),
        "metadata": details,
        "plan": plan,
        "results": [],
        "session_batches": [],
    }
    write_json(output / "report.json", report)
    failed = False
    try:
        for dataset in datasets:
            for variant in enabled:
                log_path = output / f"{dataset['dataset']}--{variant}.jsonl"
                with log_path.open("x", encoding="utf-8") as handle:

                    def append(row):
                        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                        handle.flush()

                    rows = []
                    size = args.warm_batch_size or (
                        16
                        if config.device == "cuda" and inference_enabled
                        else len(dataset["records"])
                    )
                    for offset in range(0, len(dataset["records"]), size):
                        batch = dataset["records"][offset : offset + size]
                        pause_ms = (
                            wait_for_gpu_lane()
                            if config.device == "cuda" and inference_enabled
                            else 0.0
                        )

                        def run_batch(batch=batch, variant=variant):
                            return run_variant(
                                batch, variant, config, stages, cache, scorer=scorer, on_row=append
                            )

                        if args.warm_batch_size and inference_enabled:
                            start = time.perf_counter()
                            with stages.warm_session(variant):
                                ready = time.perf_counter()
                                batch_rows = run_batch()
                            report["session_batches"].append(
                                {
                                    "dataset": dataset["dataset"],
                                    "variant": variant,
                                    "ids": [r.id for r in batch],
                                    "coordination_pause_ms": pause_ms,
                                    "startup_and_lock_wait_ms": (ready - start) * 1000,
                                    "wall_including_startup_cleanup_ms": (
                                        time.perf_counter() - start
                                    )
                                    * 1000,
                                    "note": "row fresh E2E excludes session startup/cleanup",
                                }
                            )
                            write_json(output / "report.json", report)
                        else:
                            batch_rows = run_batch()
                        rows.extend(batch_rows)
                summary = summarize(rows, aggregator)
                failed |= any(r["status"] == "error" for r in rows)
                report["results"].append(
                    {
                        "dataset": dataset["dataset"],
                        "variant": variant,
                        "summary": summary,
                        "records": str(log_path),
                    }
                )
                write_json(output / "report.json", report)
                print(
                    json.dumps(
                        {
                            "dataset": dataset["dataset"],
                            "variant": variant,
                            "attempted": len(rows),
                            "errors": sum(r["status"] == "error" for r in rows),
                        }
                    )
                )
    except BaseException:
        report.update(status="interrupted", finished_at=utc_now())
        write_json(output / "report.json", report)
        raise
    finally:
        stages.close()
    report.update(status="complete_with_errors" if failed else "complete", finished_at=utc_now())
    write_json(output / "report.json", report)
    print(f"Report: {output / 'report.json'}")
    return 1 if failed else 0


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    try:
        return execute(args)
    except (ValueError, OSError, ImportError) as exc:
        print(f"baseline harness: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
