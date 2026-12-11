"""Bounded VoxPopuli public-talk candidate pool; CPU only, no ASR selection.

References retain publisher original_text. Context uses only completed earlier
segments of the same speech, and is frozen before inspecting scoring targets.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from contextvoice.config_paths import default_data_root
from contextvoice.data.public import atomic_build, file_hash, write_json, write_jsonl
from contextvoice.eval.manifest import load_context, load_manifest
from contextvoice.eval.metrics import contains_term

REVISION = "db0a600a0776f910769e9dc1fdd7f218e8f78a45"
REPO = "facebook/voxpopuli"
PRIMARY = "https://github.com/facebookresearch/voxpopuli"
LICENSE_URL = PRIMARY + "#license"
ANNOTATIONS_URL = "https://dl.fbaipublicfiles.com/voxpopuli/annotations/asr/asr_en.tsv.gz"
DATA_ROOT = default_data_root()
# Extraction rules operate on prior material, never a current scoring reference.
WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:['’-][A-Za-z0-9]+)*")
COMMON_CAPITALS = frozenset(
    [
        "I",
        "We",
        "The",
        "This",
        "That",
        "It",
        "In",
        "On",
        "At",
        "As",
        "A",
        "An",
        "And",
        "But",
        "For",
        "To",
        "If",
        "Our",
        "You",
        "Your",
        "He",
        "She",
        "They",
        "My",
        "There",
        "These",
        "Those",
        "So",
        "However",
        "Mr",
        "Mrs",
        "Madam",
        "President",
        "Commissioner",
        "Parliament",
        "Commission",
        "Council",
        "European",
        "Union",
        "Europe",
        "Member",
        "States",
        "Thank",
        "Well",
        "Yes",
        "No",
        "With",
        "From",
        "Of",
        "By",
        "Let",
        "Please",
        "Also",
        "Now",
        "When",
        "What",
        "How",
        "Because",
        "Since",
        "After",
        "Before",
        "Today",
        "First",
        "Second",
        "Third",
        "One",
        "Two",
        "May",
        "June",
        "July",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "January",
        "February",
        "March",
        "April",
        "August",
        "September",
        "October",
        "November",
        "December",
    ]
)


def digest(value: dict) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def require_d(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(DATA_ROOT.resolve()):
        raise ValueError(f"All datasets, sources and run outputs must be under {DATA_ROOT}")
    return resolved


def download(
    url: str,
    path: Path,
    *,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
    max_bytes: int = 5_000_000_000,
) -> Path:
    """Bounded/resumable transfer; never return a partial download."""
    import requests

    path = require_d(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if expected_size is not None and expected_size > max_bytes:
        raise ValueError("Source exceeds download budget")
    if path.exists():
        if expected_size is not None and path.stat().st_size != expected_size:
            raise ValueError("Cached source size mismatch")
        if expected_sha256 and file_hash(path) != expected_sha256:
            raise ValueError("Cached source checksum mismatch")
        return path
    partial = path.with_suffix(".part")
    for attempt in range(6):
        offset = partial.stat().st_size if partial.exists() else 0
        separator = "&" if "?" in url else "?"
        query = "download=true" + (f"&attempt={attempt}" if attempt else "")
        try:
            with requests.get(
                url + separator + query,
                headers={"Range": f"bytes={offset}-"} if offset else {},
                stream=True,
                timeout=(20, 20),
            ) as response:
                response.raise_for_status()
                if response.status_code == 200:
                    offset = 0
                elif response.status_code != 206 or not response.headers.get(
                    "Content-Range", ""
                ).startswith(f"bytes {offset}-"):
                    raise ValueError("Invalid range response")
                with partial.open("ab" if offset else "wb") as handle:
                    for chunk in response.iter_content(1024 * 1024):
                        offset += len(chunk)
                        if offset > max_bytes:
                            raise ValueError("Download budget exceeded")
                        handle.write(chunk)
            if expected_size is not None and partial.stat().st_size != expected_size:
                raise ValueError("Incomplete source download")
            if expected_sha256 and file_hash(partial) != expected_sha256:
                raise ValueError("Source checksum mismatch")
            partial.replace(path)
            return path
        except requests.RequestException:
            if attempt == 5:
                raise
    raise RuntimeError("Source download failed")


def fetch_sources(root: Path, *, accented: bool = False) -> tuple[list[Path], Path]:
    """Two English eval shards OR first accented shard; combined cache <5GB."""
    import requests

    root = require_d(root)
    catalog = []
    for config in ("en_accented",) if accented else ("en",):
        response = requests.get(
            f"https://huggingface.co/api/datasets/{REPO}/tree/"
            f"{REVISION}/{config}?recursive=true&limit=100",
            timeout=30,
        )
        response.raise_for_status()
        catalog.extend(
            x
            for x in response.json()
            if x["type"] == "file"
            and (
                (config == "en" and any(f"/{s}/" in x["path"] for s in ("test", "validation")))
                or (config == "en_accented" and x["path"] == "en_accented/test/0000.parquet")
            )
        )
    if not catalog or sum(x["size"] for x in catalog) > 5_000_000_000:
        raise ValueError("Invalid or oversized source catalog")
    write_json(root / "source_catalog.json", {"revision": REVISION, "files": catalog})
    paths = [
        download(
            f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{x['path']}",
            root / x["path"].replace("/", "-"),
            expected_size=x["size"],
            expected_sha256=x.get("lfs", {}).get("oid"),
        )
        for x in catalog
    ]
    name = "asr_en_accented.tsv.gz" if accented else "asr_en.tsv.gz"
    annotation_url = ANNOTATIONS_URL.rsplit("/", 1)[0] + "/" + name
    annotation = download(annotation_url, root / name, max_bytes=100_000_000)
    return paths, annotation


def read_annotations(path: Path) -> dict[str, dict]:
    """Read manual parliamentary text and timing, never publisher ASR errors."""
    rows = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle, delimiter="|"):
            if not raw["original_text"].strip() or raw["speaker_id"] in {"None", "", "NA"}:
                continue
            key = raw["session_id"] + "-" + raw["id_"]
            if raw.get("is_gold_transcript", "True") != "True":
                continue
            rows[key] = {
                k: raw[k]
                for k in (
                    "id_",
                    "paragraph_id",
                    "session_id",
                    "speaker_id",
                    "original_text",
                    "split",
                )
            }
            rows[key].update(start=float(raw["start_time"]), end=float(raw["end_time"]))
    return rows


def extract_terms(material: str) -> list[str]:
    """Prior-text names, acronyms and unusual technical words; literal spelling."""
    words = list(WORD.finditer(material))
    terms = []
    for index, match in enumerate(words):
        token = match.group()
        if token in COMMON_CAPITALS or len(token) < 2 or (len(token) == 2 and not token.isupper()):
            continue
        # Single names are allowed even at sentence starts; common capitals are
        # excluded. A miner later determines actual lexical recognition errors.
        named = token[0].isupper() or bool(re.search(r"[a-z][A-Z]", token))
        technical = len(token) >= 10 and token.casefold() not in {
            "commission",
            "commissioner",
            "parliament",
            "parliamentary",
            "president",
            "presidency",
            "resolution",
            "resolutions",
            "government",
            "governments",
            "international",
            "development",
            "developments",
            "discussion",
            "discussions",
            "particularly",
            "understand",
            "understanding",
            "consideration",
            "congratulate",
            "congratulations",
            "responsibility",
            "responsibilities",
            "unfortunately",
        }
        if named or technical:
            terms.append(token)
        if named and index + 1 < len(words):
            next_word = words[index + 1]
            other = next_word.group()
            if (
                other[0].isupper()
                and other not in COMMON_CAPITALS
                and material[match.end() : next_word.start()] == " "
            ):
                terms.append(material[match.start() : next_word.end()])
    return list(dict.fromkeys(terms))


def frozen_context(current: dict, prior: list[dict]) -> tuple[dict, list[dict]]:
    completed = sorted(
        (
            r
            for r in prior
            if r["paragraph_id"] == current["paragraph_id"]
            and r["speaker_id"] == current["speaker_id"]
            and r["session_id"] == current["session_id"]
            and r["end"] <= current["start"] - 0.05
            and not re.search(r"[\[\]<>]|\ufffd|^(?:[A-Z ]{3,}:)", r["original_text"])
        ),
        key=lambda r: r["start"],
    )
    material = " ".join(r["original_text"] for r in completed)
    ctx = {
        "summary": "European Parliament public speech. Vocabulary from completed earlier speech segments.",
        "snippets": [material[-4000:]] if material else [],
        "terms": [
            {
                "text": t,
                "spoken_forms": [],
                "weight": 1.0,
                "kind": "proper_noun" if t[0].isupper() else "jargon",
                "source": "voxpopuli:strictly-prior-manual-transcript",
            }
            for t in extract_terms(material)[-200:]
        ],
    }
    return ctx, completed


def speaker_split(speaker: str) -> str:
    return (
        "dev"
        if int(hashlib.sha256(("s2-talk-v1:" + speaker).encode()).hexdigest()[:8], 16) % 2 == 0
        else "test"
    )


def prepare_candidates(metadata: list[dict], annotations: dict[str, dict]) -> list[dict]:
    """Freeze every source context before target inspection and clip selection."""
    by_talk = defaultdict(list)
    for raw in annotations.values():
        by_talk[(raw["session_id"], raw["paragraph_id"], raw["speaker_id"])].append(raw)
    prepared = []
    for index, meta in enumerate(metadata):
        raw = annotations.get(str(meta["audio_id"]))
        if (
            raw is None
            or meta.get("is_gold_transcript") is not True
            or meta.get("raw_text") != raw["original_text"]
            or str(meta.get("speaker_id")) != raw["speaker_id"]
        ):
            continue
        # Reject stage directions/speaker labels rather than score unspoken text.
        if re.search(r"[\[\]<>]|\ufffd|\([^)]*\)|^(?:[A-Z ]{3,}:)", raw["original_text"]):
            continue
        ctx, prior = frozen_context(
            raw, by_talk[(raw["session_id"], raw["paragraph_id"], raw["speaker_id"])]
        )
        text = raw["original_text"]
        # Only now inspect reference targets: literal reference variant is retained.
        targets = []
        for term in ctx["terms"]:
            for match in re.finditer(
                r"(?<!\w)" + re.escape(term["text"]) + r"(?!\w)", text, re.IGNORECASE
            ):
                literal = match.group()
                if contains_term(text, literal):
                    targets.append(literal)
        prepared.append(
            {
                "index": index,
                "metadata": meta,
                "annotation": raw,
                "context": ctx,
                "context_sha256": digest(ctx),
                "prior": prior,
                "targets": list(dict.fromkeys(targets)),
                "split": speaker_split(raw["speaker_id"]),
            }
        )
    return prepared


@atomic_build
def _build(
    root: Path,
    parquets: list[Path],
    annotations: Path,
    *,
    limit: int,
    exclude_manifest: Path | None = None,
) -> dict:
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf

    files, metadata = {}, []
    for path in parquets:
        files[str(path)] = pq.ParquetFile(path)
        columns = [c for c in files[str(path)].schema_arrow.names if c != "audio"]
        for index, row in enumerate(files[str(path)].read(columns=columns).to_pylist()):
            row.update(parquet=str(path), row_index=index)
            metadata.append(row)
    candidates = prepare_candidates(metadata, read_annotations(annotations))
    if exclude_manifest:
        excluded = {row.id for row in load_manifest(exclude_manifest)}
        candidates = [
            r
            for r in candidates
            if "vp-" + hashlib.sha256(str(r["metadata"]["audio_id"]).encode()).hexdigest()[:20]
            not in excluded
        ]
    # Broad pool with term-bearing clips prioritized, no ASR/error information.
    candidates.sort(
        key=lambda r: (
            not bool(r["targets"]),
            hashlib.sha256(str(r["metadata"]["audio_id"]).encode()).hexdigest(),
        )
    )
    wanted = {split: limit // 2 for split in ("dev", "test")}
    chosen = []
    for candidate in candidates:
        if wanted[candidate["split"]] > 0:
            chosen.append(candidate)
            wanted[candidate["split"]] -= 1
    lookup = {(r["metadata"]["parquet"], r["metadata"]["row_index"]): r for r in chosen}
    rows, records = [], []
    root.mkdir(parents=True)
    (root / "audio").mkdir()
    source_hashes = {str(p): file_hash(p) for p in parquets}
    for path, parquet in files.items():
        offset = 0
        for batch in parquet.iter_batches(batch_size=16, columns=["audio"]):
            for audio in batch.to_pylist():
                current = lookup.get((path, offset))
                offset += 1
                if current is None:
                    continue
                blob = audio["audio"]["bytes"]
                data, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
                seconds = len(data) / sr
                if sr != 16000 or not 4 <= seconds <= 20 or not np.isfinite(data).all():
                    continue
                raw, meta, ctx = current["annotation"], current["metadata"], current["context"]
                uid = "vp-" + hashlib.sha256(str(meta["audio_id"]).encode()).hexdigest()[:20]
                rel = f"audio/{uid}.wav"
                sf.write(root / rel, data.mean(axis=1), sr, subtype="PCM_16")
                write_json(root / "contexts" / f"{uid}.json", ctx)
                rows.append(
                    {
                        "id": uid,
                        "audio": rel,
                        "text": raw["original_text"],
                        "spoken": "",
                        "context_id": uid,
                        "target_terms": current["targets"],
                        "source": "voxpopuli-" + raw["session_id"] + "-" + raw["paragraph_id"],
                        "speaker": "voxpopuli-" + raw["speaker_id"],
                        "split": current["split"],
                        "duration_s": seconds,
                    }
                )
                records.append(
                    {
                        "id": uid,
                        "audio_id": meta["audio_id"],
                        "source_parquet": path,
                        "source_parquet_sha256": source_hashes[path],
                        "source_audio_sha256": hashlib.sha256(blob).hexdigest(),
                        "output_audio_sha256": file_hash(root / rel),
                        "literal_reference": raw["original_text"],
                        "normalized_reference": meta.get("normalized_text"),
                        "accent": meta.get("accent"),
                        "is_gold_transcript": meta.get("is_gold_transcript"),
                        "canonicalization": "none; original_text retained; labels rejected",
                        "annotation": raw,
                        "context_sha256": current["context_sha256"],
                        "context_prior_ids": [p["id_"] for p in current["prior"]],
                        "context_prior_end_s": max(
                            (p["end"] for p in current["prior"]), default=None
                        ),
                    }
                )
    if not rows:
        raise ValueError("No eligible real-talk clips")
    write_jsonl(root / "manifest.jsonl", rows)
    write_jsonl(root / "records.jsonl", records)
    validation = validate_pool(root)
    info = {
        "dataset": "VoxPopuli English public-talk candidate pool",
        "primary_url": PRIMARY,
        "mirror": f"https://huggingface.co/datasets/{REPO}",
        "revision": REVISION,
        "license": "CC0-1.0 (data, explicitly distinguished from code/models)",
        "license_url": LICENSE_URL,
        "attribution": "European Parliament; Changhan Wang et al., VoxPopuli (ACL 2021).",
        "real_human_audio": True,
        "synthetic_audio": False,
        "reference_status": "manual parliamentary original_text; automatic alignment/segmentation; not independently verbatim-verified",
        "context_policy": "Only completed same-speech/same-speaker manual transcript segments, 50ms guard; frozen before target selection/ASR",
        "split_policy": "Deterministic global speaker family hash, whole paragraph speech sources; independent of selection/error outcomes",
        "evidence_role": "candidate pool, not confirmed hard clips or a population benchmark",
        "asr_quality": "unmeasured; raw miner must select actual lexical misses",
        "source_shards": source_hashes,
        "source_bytes": sum(p.stat().st_size for p in parquets),
        "annotations_sha256": file_hash(annotations),
        "excluded_manifest": str(exclude_manifest) if exclude_manifest else None,
        "manifest_sha256": file_hash(root / "manifest.jsonl"),
        "context_freeze_sha256": digest({r["id"]: r["context_sha256"] for r in records}),
        **validation,
    }
    write_json(root / "provenance.json", info)
    return info


def build_talk_pool(
    root: Path,
    parquets: list[Path],
    annotations: Path,
    *,
    limit: int = 2000,
    exclude_manifest: Path | None = None,
) -> dict:
    require_d(root)
    for path in [*parquets, annotations]:
        require_d(path)
    if exclude_manifest:
        require_d(exclude_manifest)
    if isinstance(limit, bool) or not 2 <= limit <= 4000 or limit % 2:
        raise ValueError("limit must be an even integer from 2 to 4000")
    return _build(root, parquets, annotations, limit=limit, exclude_manifest=exclude_manifest)


def validate_pool(root: Path) -> dict:
    import soundfile as sf

    dataset = load_manifest(root / "manifest.jsonl")
    records = {
        record["id"]: record
        for record in (
            json.loads(line)
            for line in (root / "records.jsonl").read_text(encoding="utf-8").splitlines()
        )
    }
    if set(records) != {row.id for row in dataset}:
        raise ValueError("Manifest/record IDs differ")
    speakers, sources = defaultdict(set), defaultdict(set)
    for row in dataset:
        speakers[row.speaker].add(row.split)
        sources[row.source].add(row.split)
        info = sf.info(row.audio_path)
        if info.samplerate != 16000 or info.channels != 1 or not 4 <= info.duration <= 20:
            raise ValueError("Invalid clip audio")
        load_context(row.context_path)
        ctx = json.loads(row.context_path.read_text(encoding="utf-8"))
        record = records[row.id]
        if digest(ctx) != record["context_sha256"] or row.text != record["literal_reference"]:
            raise ValueError("Frozen context/reference changed")
        prior_end = record["context_prior_end_s"]
        if prior_end is not None and prior_end > record["annotation"]["start"] - 0.05:
            raise ValueError("Context overlaps current speech")
        if any(
            not any(
                contains_term(term["text"].casefold(), target.casefold()) for term in ctx["terms"]
            )
            for target in row.target_terms
        ):
            raise ValueError("Target absent from frozen vocabulary")
    if any(len(splits) != 1 for splits in [*speakers.values(), *sources.values()]):
        raise ValueError("Source or speaker crosses dev/test")
    return {
        "clips": len(dataset),
        "splits": dict(Counter(r.split for r in dataset)),
        "speakers": len(speakers),
        "talk_sources": len(sources),
        "target_occurrences": sum(len(r.target_terms) for r in dataset),
        "term_bearing_clips": sum(bool(r.target_terms) for r in dataset),
        "audio_seconds": sum(r.duration_s for r in dataset),
        "source_speaker_disjoint": True,
    }


def write_ready(root: Path, marker: Path, result: dict) -> None:
    marker = require_d(marker)
    validation = validate_pool(root)
    marker.parent.mkdir(parents=True, exist_ok=True)
    temp = marker.with_suffix(".part")
    write_json(
        temp,
        {
            "ready": True,
            "manifest": str(root.resolve() / "manifest.jsonl"),
            "dataset_root": str(root.resolve()),
            "spend_usd": 0,
            **result,
            **validation,
        },
    )
    temp.replace(marker)


@atomic_build
def consolidate_pools(root: Path, manifests: list[Path], *, limit: int = 2000) -> dict:
    """One bounded miner input, all covered targets first; contexts stay frozen."""
    require_d(root)
    if limit < 2 or limit % 2:
        raise ValueError("Consolidated limit must be positive and even")
    candidates, records, parent_info = [], {}, []
    for manifest in manifests:
        require_d(manifest)
        candidates.extend(load_manifest(manifest))
        parent_info.append(
            json.loads((manifest.parent / "provenance.json").read_text(encoding="utf-8"))
        )
        for line in (manifest.parent / "records.jsonl").read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record["id"] in records:
                raise ValueError("Duplicate source clip across input pools")
            records[record["id"]] = record
    ordered = sorted(
        candidates,
        key=lambda r: (not bool(r.target_terms), hashlib.sha256(r.id.encode()).hexdigest()),
    )
    quotas = {"dev": limit // 2, "test": limit // 2}
    chosen = []
    for row in ordered:
        if quotas[row.split]:
            chosen.append(row)
            quotas[row.split] -= 1
    root.mkdir(parents=True)
    (root / "audio").mkdir()
    (root / "contexts").mkdir()
    rows, kept = [], []
    for row in chosen:
        # Same D: volume: hard links avoid another audio copy, while every asset
        # is an ordinary contained dataset file. Published parents are immutable.
        os.link(row.audio_path, root / row.audio)
        shutil.copyfile(row.context_path, root / "contexts" / f"{row.context_id}.json")
        rows.append(
            {
                "id": row.id,
                "audio": row.audio,
                "text": row.text,
                "spoken": row.spoken or "",
                "context_id": row.context_id,
                "target_terms": list(row.target_terms),
                "source": row.source,
                "speaker": row.speaker,
                "split": row.split,
                "duration_s": row.duration_s,
            }
        )
        kept.append({**records[row.id], "parent_dataset": str(row.root)})
    write_jsonl(root / "manifest.jsonl", rows)
    write_jsonl(root / "records.jsonl", kept)
    result = {
        "dataset": "VoxPopuli bounded combined real-talk miner pool",
        "primary_url": PRIMARY,
        "license_url": LICENSE_URL,
        "license": "CC0-1.0",
        "real_human_audio": True,
        "synthetic_audio": False,
        "selection": "Balanced split quotas, covered-target clips first, SHA256 order; no ASR/error selection",
        "context_policy": "Byte-identical frozen contexts copied from immutable parent pools",
        "split_policy": parent_info[0]["split_policy"],
        "reference_status": parent_info[0]["reference_status"],
        "evidence_role": "candidate pool, not confirmed hard clips",
        "asr_quality": "unmeasured",
        "parents": parent_info,
        "manifest_sha256": file_hash(root / "manifest.jsonl"),
        "context_freeze_sha256": digest({r["id"]: r["context_sha256"] for r in kept}),
        **validate_pool(root),
    }
    write_json(root / "provenance.json", result)
    return result
