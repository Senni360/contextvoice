"""Offline production/standin context coverage and immutable paired dataset views."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import unicodedata
import uuid
from dataclasses import asdict
from pathlib import Path

from contextvoice.context import CollectOptions, collect, to_dict
from contextvoice.data.synth_context import collect_standin, context_dict
from contextvoice.eval.manifest import load_context, load_manifest, safe_relative_path

WORKTREE = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def verify_fingerprints(root):
    """Require a freeze and resolve every fingerprint within its dataset root."""
    data = json.loads((root / "fingerprints.json").read_text(encoding="utf-8"))
    for relative, expected in data["files"].items():
        path = safe_relative_path(root, relative)
        if not path.is_file() or sha(path) != expected:
            raise ValueError(f"Frozen fingerprint changed: {relative}")
    return data


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def implementation():
    paths = [
        *sorted((WORKTREE / "src/contextvoice/context").glob("*.py")),
        WORKTREE / "src/contextvoice/types.py",
        WORKTREE / "src/contextvoice/data/synth_context.py",
    ]
    return {p.relative_to(WORKTREE).as_posix(): sha(p) for p in paths}


def request_key(text):
    # Exactly the baseline owner's normalized written OR spoken overlap policy.
    return re.sub(r"[^\w]+", "", unicodedata.normalize("NFKC", text).casefold())


def holdout_policy(rows, pilot_rows):
    observed = {request_key(r[k]) for r in pilot_rows for k in ("text", "spoken") if r.get(k)}
    selected, excluded = [], []
    for row in rows:
        if row["split"] == "test":
            overlap = any(request_key(row[k]) in observed for k in ("text", "spoken") if row.get(k))
            (excluded if overlap else selected).append(row["id"])
    return {
        "selected_ids": selected,
        "excluded_overlap_ids": excluded,
        "pilot_role": "ALL pilot rows are observed development/smoke",
        "policy": "full split=test; exclude normalized text OR spoken matching ANY pilot row",
        "normalization": "NFKC, casefold, remove non-word characters",
        "inference_policy": "fixed development settings required before held-out inference",
    }


def coverage(rows, contexts):
    """Targets are scoring-only; this function never creates or modifies context."""
    result = {
        "utterances": len(rows),
        "target_occurrences": sum(len(r["target_terms"]) for r in rows),
        "distinct_targets": len({t for r in rows for t in r["target_terms"]}),
    }
    for name, n in (("full", None), ("top16", 16), ("top64", 64)):
        known = {
            cid: {t.text for t in (ctx.terms if n is None else ctx.top_terms(n))}
            for cid, ctx in contexts.items()
        }
        hits = [
            (r["context_id"], t)
            for r in rows
            for t in r["target_terms"]
            if t in known[r["context_id"]]
        ]
        total = result["target_occurrences"]
        result[name] = {
            "covered_occurrences": len(hits),
            "total_occurrences": total,
            "fraction": len(hits) / total if total else None,
            "covered_distinct_strings": len({t for _, t in hits}),
            "complete_utterances": sum(
                all(t in known[r["context_id"]] for t in r["target_terms"]) for r in rows
            ),
        }
    return result


def hint_transport(contexts):
    """Inspect actual Whisper hotword truncation without loading any ASR model."""
    from contextvoice.asr.whisper import context_hints

    result = {}
    for cid, ctx in contexts.items():
        result[cid] = {}
        for n in (16, 64):
            prompt, hotwords = context_hints(ctx, n)
            selected = list(
                dict.fromkeys(t.text.strip() for t in ctx.top_terms(n) if t.text.strip())
            )
            transported = (hotwords or "").split(", ")
            result[cid][f"top{n}"] = {
                "hotword_chars": len(hotwords or ""),
                "prompt_chars": len(prompt or ""),
                "selected_terms": len(selected),
                "fully_transported_terms": [t for t in selected if t in transported],
                "truncated": ", ".join(selected) != (hotwords or ""),
            }
    return result


def collect_child(repo, backend):
    # Import cost is excluded from collection time; parent also reports process wall time.
    start = time.perf_counter()
    ctx = collect(repo=repo) if backend == "production" else collect_standin(repo)
    elapsed = (time.perf_counter() - start) * 1000
    data = to_dict(ctx) if backend == "production" else context_dict(ctx)
    return {"context": data, "collection_ms": elapsed}


def snapshot(source, pilot, repos, output, repeats=3):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    if output.exists():
        raise FileExistsError(output)
    verify_fingerprints(source)
    verify_fingerprints(pilot)
    load_manifest(source / "manifest.jsonl")
    rows = [
        json.loads(line)
        for line in (source / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    pilot_rows = [
        json.loads(line)
        for line in (pilot / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    provenance = json.loads((source / "provenance.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True)
    identities, timings, contexts, standins = [], {}, {}, {}
    for entry in sorted(provenance["repos"], key=lambda r: r["name"]):
        repo = repos / entry["name"]
        if git(repo, "rev-parse", "HEAD") != entry["commit"] or git(repo, "status", "--porcelain"):
            raise ValueError(f"Clone not clean and pinned: {entry['name']}")
        cid = f"repo-{entry['name']}"
        identities.append({**entry, "path": str(repo)})
        measurements = {"production": [], "standin": []}
        values = {}
        for iteration in range(repeats):
            order = ("production", "standin") if iteration % 2 == 0 else ("standin", "production")
            for backend in order:
                start = time.perf_counter()
                env = {
                    **os.environ,
                    "PYTHONPATH": str(WORKTREE / "src"),
                    "PYTHONDONTWRITEBYTECODE": "1",
                }
                raw = subprocess.check_output(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "_collect",
                        "--repo",
                        str(repo),
                        "--backend",
                        backend,
                    ],
                    env=env,
                    text=True,
                )
                value = json.loads(raw)
                measurements[backend].append(
                    {
                        "collection_ms": value["collection_ms"],
                        "process_wall_ms": (time.perf_counter() - start) * 1000,
                    }
                )
                if backend in values and value["context"] != values[backend]:
                    raise ValueError(f"Nondeterministic {backend} context: {cid}")
                values[backend] = value["context"]
        frozen = json.loads((source / "contexts" / f"{cid}.json").read_text(encoding="utf-8"))
        if values["standin"] != frozen:
            raise ValueError(f"Recollected standin differs from frozen context: {cid}")
        write_json(output / "contexts" / f"{cid}.json", values["production"])
        contexts[cid] = load_context(output / "contexts" / f"{cid}.json")
        standins[cid] = load_context(source / "contexts" / f"{cid}.json")
        timings[cid] = {
            backend: {
                "samples": samples,
                "median_collection_ms": statistics.median(s["collection_ms"] for s in samples),
                "median_process_wall_ms": statistics.median(s["process_wall_ms"] for s in samples),
                "term_count": len(values[backend]["terms"]),
            }
            for backend, samples in measurements.items()
        }
        print(f"{cid}: production {len(contexts[cid].terms)} terms", flush=True)
    policy = holdout_policy(rows, pilot_rows)
    groups = {
        "all": rows,
        **{split: [r for r in rows if r["split"] == split] for split in ("dev", "test")},
        "heldout_test": [r for r in rows if r["id"] in policy["selected_ids"]],
        **{cid: [r for r in rows if r["context_id"] == cid] for cid in contexts},
    }
    report = {
        "schema": 1,
        "source": str(source),
        "source_manifest_sha256": sha(source / "manifest.jsonl"),
        "source_fingerprints_sha256": sha(source / "fingerprints.json"),
        "pilot_manifest_sha256": sha(pilot / "manifest.jsonl"),
        "git_head": git(WORKTREE, "rev-parse", "HEAD"),
        "implementation_hashes": implementation(),
        "python": sys.version,
        "collector_options": asdict(CollectOptions()),
        "repos": identities,
        "timings": timings,
        "holdout_policy": policy,
        "coverage": {
            name: {"production": coverage(group, contexts), "standin": coverage(group, standins)}
            for name, group in groups.items()
        },
        "hint_transport": {
            "production": hint_transport(contexts),
            "standin": hint_transport(standins),
        },
        "missing_targets": [
            {
                "id": r["id"],
                "context_id": r["context_id"],
                "split": r["split"],
                "targets": [
                    t
                    for t in r["target_terms"]
                    if t not in {x.text for x in contexts[r["context_id"]].terms}
                ],
            }
            for r in rows
        ],
        "timing_policy": "fresh interpreter per collection; no collector cache; alternating order; imports excluded from collection_ms, included in process_wall_ms; OS/disk caches and concurrent CPU load uncontrolled",
        "interpretation": "coverage diagnostic only; synthetic targets were generated from standin; no ASR performance/accuracy conclusion",
    }
    write_json(output / "snapshot.json", report)
    write_json(
        output / "fingerprints.json",
        {
            "files": {
                p.relative_to(output).as_posix(): sha(p) for p in sorted(output.rglob("*.json"))
            }
        },
    )
    verify_fingerprints(source)
    return report


def build_view(source, snapshot_dir, output):
    """Model context comes only from an independently collected snapshot."""
    source, snapshot_dir, output = source.resolve(), snapshot_dir.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    if output.is_relative_to(source) or output.is_relative_to(snapshot_dir):
        raise ValueError("View must be separate from frozen inputs")
    verify_fingerprints(source)
    verify_fingerprints(snapshot_dir)
    report = json.loads((snapshot_dir / "snapshot.json").read_text(encoding="utf-8"))
    if sha(source / "manifest.jsonl") != report["source_manifest_sha256"]:
        raise ValueError("Snapshot/source manifest mismatch")
    if sha(source / "fingerprints.json") != report["source_fingerprints_sha256"]:
        raise ValueError("Snapshot/source frozen fingerprint mismatch")
    rows = [
        json.loads(line)
        for line in (source / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    load_manifest(source / "manifest.jsonl")
    temporary = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    temporary.mkdir(parents=True)
    bindings, links = [], {"hardlink": 0, "copy": 0}
    # On failure preserve the partial D: folder for investigation; never publish it.
    for cid in sorted({r["context_id"] for r in rows}):
        src = safe_relative_path(snapshot_dir, f"contexts/{cid}.json")
        load_context(src)
        dst = safe_relative_path(temporary, f"contexts/{cid}.json")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    for row in rows:
        src = safe_relative_path(source, row["audio"])
        dst = safe_relative_path(temporary, row["audio"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        method = "hardlink"
        try:
            os.link(src, dst)
        except OSError:
            if src.stat().st_size > 10_000_000:
                raise ValueError("Copy fallback limited to small WAVs") from None
            shutil.copyfile(src, dst)
            method = "copy"
        links[method] += 1
        if sha(src) != sha(dst):
            raise ValueError(f"Audio mismatch: {row['id']}")
        bindings.append(
            {
                "id": row["id"],
                "audio": row["audio"],
                "audio_sha256": sha(dst),
                "reference_sha256": hashlib.sha256(row["text"].encode()).hexdigest(),
                "spoken_sha256": hashlib.sha256(row["spoken"].encode()).hexdigest(),
                "split": row["split"],
                "context_id": row["context_id"],
                "context_sha256": sha(temporary / "contexts" / f"{row['context_id']}.json"),
                "original_context_sha256": sha(source / "contexts" / f"{row['context_id']}.json"),
            }
        )
    # Identical manifest bytes preserve every reference, target, source, and split.
    shutil.copyfile(source / "manifest.jsonl", temporary / "manifest.jsonl")
    context_ids = sorted({r["context_id"] for r in rows})
    write_json(
        temporary / "hint-transport.json",
        {
            "production": hint_transport(
                {cid: load_context(temporary / "contexts" / f"{cid}.json") for cid in context_ids}
            ),
            "standin": hint_transport(
                {cid: load_context(source / "contexts" / f"{cid}.json") for cid in context_ids}
            ),
        },
    )
    (temporary / "bindings.jsonl").write_text(
        "".join(json.dumps(b, sort_keys=True) + "\n" for b in bindings), encoding="utf-8"
    )
    write_json(
        temporary / "provenance.json",
        {
            "context_source": "production default collect(repo=...) only",
            "source_dataset": str(source),
            "source_manifest_sha256": sha(source / "manifest.jsonl"),
            "source_fingerprints_sha256": sha(source / "fingerprints.json"),
            "snapshot": str(snapshot_dir),
            "snapshot_sha256": sha(snapshot_dir / "snapshot.json"),
            "implementation_hashes": report["implementation_hashes"],
            "view_builder_sha256": sha(Path(__file__)),
            "collector_options": report["collector_options"],
            "repos": report["repos"],
            "audio_materialization": links,
            "immutability": "Hardlinked WAVs share bytes with original; never write either audio tree",
        },
    )
    write_json(
        temporary / "experiment-policy.json",
        {
            "context_policy": "diagnostic",
            "experiment_label": "production_context_ablation",
            "missing_targets": "expected coverage statistic; retain rows and original scoring targets",
            "model_input_policy": "repo-only collection; no reference or target-derived terms, weights, chat, or markdown",
            "eval_call": "evaluate(..., context_policy='diagnostic', experiment_label='production_context_ablation')",
            "holdout_policy": report["holdout_policy"],
            "pilot_manifest_sha256": report["pilot_manifest_sha256"],
            "asr_request": "lead/baseline owner only; identical audio IDs/settings and pilot exclusions for paired standin/production; no ASR job run by this tool",
        },
    )
    load_manifest(temporary / "manifest.jsonl")
    files = {
        p.relative_to(temporary).as_posix(): sha(p)
        for p in sorted(temporary.rglob("*"))
        if p.is_file()
    }
    write_json(
        temporary / "fingerprints.json",
        {"algorithm": "sha256", "utterances": len(rows), "files": files},
    )
    verify_fingerprints(temporary)
    verify_fingerprints(source)
    temporary.rename(output)
    return {"view": str(output), "utterances": len(rows), "audio_materialization": links}


def on_d(path):
    path = Path(path).resolve()
    if path.drive.lower() != "d:":
        raise ValueError(f"Dataset/cache/output must be on D: {path}")
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("snapshot", "view", "verify", "_collect"))
    p.add_argument(
        "--source", type=Path, default=Path("D:/contextvoice-data/datasets/synth-coding")
    )
    p.add_argument(
        "--pilot", type=Path, default=Path("D:/contextvoice-data/datasets/synth-coding-pilot")
    )
    p.add_argument("--repos", type=Path, default=Path("D:/contextvoice-data/repos"))
    p.add_argument("--snapshot", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--repo", type=Path)
    p.add_argument("--backend", choices=("production", "standin"))
    args = p.parse_args()
    if args.action == "_collect":
        print(json.dumps(collect_child(args.repo, args.backend), ensure_ascii=False))
    elif args.action == "snapshot":
        report = snapshot(
            on_d(args.source), on_d(args.pilot), on_d(args.repos), on_d(args.output), args.repeats
        )
        print(json.dumps(report["coverage"]["all"]))
    elif args.action == "view":
        print(json.dumps(build_view(on_d(args.source), on_d(args.snapshot), on_d(args.output))))
    else:
        result = verify_fingerprints(on_d(args.source))
        print(json.dumps({"verified_files": len(result["files"])}))


if __name__ == "__main__":
    main()
