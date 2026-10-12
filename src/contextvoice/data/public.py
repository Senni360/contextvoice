"""Bounded public speech subsets; no model calls or GPU required.

Only upstream transcripts are references. Context construction and sampling are
recorded separately in provenance.json and records.jsonl, never manifest fields.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import shutil
import sys
import tarfile
import time
import urllib.request
import uuid
from collections import Counter, defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from typing import Any

MANIFEST_KEYS = {
    "id",
    "audio",
    "text",
    "spoken",
    "context_id",
    "target_terms",
    "source",
    "speaker",
    "split",
}
LIBRI_URL = "https://www.openslr.org/resources/12/test-clean.tar.gz"
CONTEXTASR_REPO = "MrSupW/ContextASR-Bench"
HEAR_REPO = "OPPOer/HearInContext"
AMI_REPO = "edinburghcstr/ami"
# This small, fixed project vocabulary is chosen from the documented AMI task,
# not from individual evaluation transcripts. It is a derived context, not an
# official contextual-ASR benchmark bias list.
AMI_TERMS = [
    "remote control",
    "remote",
    "interface",
    "LCD",
    "infrared",
    "prototype",
    "ergonomic",
    "ergonomics",
    "button",
    "buttons",
    "battery",
    "batteries",
    "circuit",
    "chip",
    "manufacturing",
    "plastic",
    "rubber",
    "sensor",
    "speech recognition",
    "voice recognition",
    "marketing",
    "design",
]
# The official HF IHM mirror preserves AMI's uppercase scoring transcripts.
AMI_TERMS = [term.upper() for term in AMI_TERMS]


def hf_url(repo: str, path: str, revision: str = "main") -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"


def safe_relative(path: str) -> str:
    raw = path.replace("\\", "/")
    if ".." in raw.split("/"):
        raise ValueError(f"Unsafe relative path: {path!r}")
    p = PurePosixPath(raw)
    if p.is_absolute() or not p.parts or any(x in {"..", "."} or ":" in x for x in p.parts):
        raise ValueError(f"Unsafe relative path: {path!r}")
    for part in p.parts:
        if (
            part.endswith((".", " "))
            or any(ord(c) < 32 or c in '<>"|?*' for c in part)
            or part.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL"}
            or re.fullmatch(r"(?:COM|LPT)[1-9]", part.split(".")[0], re.IGNORECASE)
        ):
            raise ValueError(f"Unsafe relative path: {path!r}")
    return p.as_posix()


def dataset_file(root: Path, relative: str) -> Path:
    path = root / safe_relative(relative)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Dataset path resolves outside its root")
    return path


def require_fresh_root(root: Path) -> None:
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError("Dataset output already exists; choose a fresh output directory")


def atomic_build(builder):
    """Publish a validated directory only; never overwrite existing artifacts."""

    @wraps(builder)
    def build(root: Path, *args, **kwargs):
        root = Path(root).resolve()
        require_fresh_root(root)
        root.parent.mkdir(parents=True, exist_ok=True)
        staging = root.with_name(root.name + ".building-" + uuid.uuid4().hex)
        try:
            result = builder(staging, *args, **kwargs)
            require_fresh_root(root)
            if root.exists():
                root.rmdir()  # Only an empty output directory is allowed.
            staging.rename(root)
            return result
        finally:
            # Resolve and check the cleanup target before any recursive deletion.
            if staging.exists() and staging.resolve().parent == root.parent:
                shutil.rmtree(staging)

    return build


def unique_keys(values: Iterable[str], label: str) -> None:
    seen = set()
    for value in values:
        key = value.casefold()  # Destinations must also be unique on Windows.
        if key in seen:
            raise ValueError(f"Duplicate {label}: {value!r}")
        seen.add(key)


def archive_identity(member: tarfile.TarInfo, seen: set[str]) -> str:
    name = "." if member.isdir() and member.name in {".", "./"} else safe_relative(member.name)
    if not member.isfile() and not member.isdir():
        raise ValueError("Archive links and special members are not supported")
    key = name.casefold()
    if key in seen:
        raise ValueError(f"Duplicate archive member: {name!r}")
    seen.add(key)
    return name


def strict_json(value: str) -> Any:
    def pairs(items):
        result = {}
        for key, item in items:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = item
        return result

    def reject_constant(value):
        raise ValueError(f"Non-finite JSON number: {value}")

    def finite_float(value):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError("Non-finite JSON number")
        return result

    return json.loads(
        value, object_pairs_hook=pairs, parse_constant=reject_constant, parse_float=finite_float
    )


def slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]", "-", value)


def download(url: str, destination: Path, *, sha256: str | None = None) -> Path:
    """Atomic, cached download with bounded retries; never logs signed URLs."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and (sha256 is None or file_hash(destination) == sha256):
        return destination
    part = destination.with_name(destination.name + ".part")
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ContextVoice-public/0.1"})
            with urllib.request.urlopen(req, timeout=60) as response, part.open("wb") as output:
                expected = response.headers.get("Content-Length")
                total = 0
                while chunk := response.read(1024 * 1024):
                    total += output.write(chunk)
            if expected is not None and total != int(expected):
                raise OSError("Incomplete download")
            if sha256 and file_hash(part) != sha256:
                raise ValueError("Source audio SHA256 mismatch")
            part.replace(destination)
            return destination
        except Exception:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
    raise AssertionError("unreachable")


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = strict_json(line)
                if not isinstance(row, dict):
                    raise ValueError("JSONL row must be an object")
                yield row


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    part.replace(path)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    part = path.with_name(path.name + ".part")
    with part.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    part.replace(path)


def context(
    terms: Iterable[str] = (),
    *,
    summary: str = "",
    snippets: Iterable[str] = (),
    source: str = "",
    kind: str = "phrase",
) -> dict[str, Any]:
    return {
        "summary": summary,
        "snippets": list(snippets),
        "terms": [
            {"text": term, "spoken_forms": [], "weight": 1.0, "kind": kind, "source": source}
            for term in dict.fromkeys(terms)
            if term.strip()
        ],
    }


def contains_term(text: str, term: str) -> bool:
    """Case-sensitive whole term match, avoiding 'chip' inside 'chips'."""
    return re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text) is not None


def manifest_row(
    uid: str,
    text: str,
    context_id: str,
    targets: Iterable[str],
    source: str,
    speaker: str,
    *,
    audio: str | None = None,
) -> dict[str, Any]:
    return {
        "id": uid,
        "audio": safe_relative(audio or f"audio/{uid}.wav"),
        "text": text,
        "spoken": "",
        "context_id": context_id,
        "target_terms": list(dict.fromkeys(t for t in targets if contains_term(text, t))),
        "source": source,
        "speaker": speaker,
        "split": "test",
    }


def convert_audio(source: Any, destination: Path) -> float:
    """Decode using libsndfile and write mono PCM16 16 kHz WAV on CPU."""
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    if destination.exists():
        raise FileExistsError("Converted audio destination already exists")
    audio, rate = sf.read(source, dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if not len(mono) or not np.isfinite(mono).all():
        raise ValueError("Empty or non-finite audio")
    if rate != 16000:
        factor = math.gcd(rate, 16000)
        mono = resample_poly(mono, 16000 // factor, rate // factor)
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + ".part")
    sf.write(part, mono, 16000, subtype="PCM_16", format="WAV")
    part.replace(destination)
    return len(mono) / 16000


def conversion_runtime() -> dict[str, str]:
    import soundfile as sf

    return {
        "python": sys.version.split()[0],
        **{name: version(name) for name in ("numpy", "scipy", "soundfile")},
        "libsndfile": sf.__libsndfile_version__,
        "algorithm": "float32 channel mean; scipy.resample_poly; libsndfile PCM16 WAV 16kHz",
    }


def converted_record(source: bytes | Path, destination: Path) -> dict[str, Any]:
    started = time.perf_counter()
    duration = convert_audio(
        io.BytesIO(source) if isinstance(source, bytes) else source, destination
    )
    elapsed = time.perf_counter() - started
    return {
        "duration_seconds": duration,
        "source_audio_sha256": (
            hashlib.sha256(source).hexdigest() if isinstance(source, bytes) else file_hash(source)
        ),
        "output_audio_sha256": file_hash(destination),
        "conversion_seconds": elapsed,
        "conversion_runtime": conversion_runtime(),
    }


def finish(
    root: Path,
    rows: list[dict[str, Any]],
    records: list[dict[str, Any]],
    provenance: dict[str, Any],
) -> dict[str, Any]:
    if not rows:
        raise ValueError("No usable clips; refusing to publish empty manifest")
    unique_keys((r["id"] for r in rows), "manifest ID/destination")
    if [r["id"] for r in rows] != [r["id"] for r in records]:
        raise ValueError("Manifest and provenance record IDs must align")
    write_jsonl(root / "records.jsonl", records)
    write_jsonl(root / "manifest.jsonl", rows)
    speakers = {r["speaker"] for r in rows}
    provenance.update(
        {
            "clips": len(rows),
            "splits": dict(Counter(r["split"] for r in rows)),
            "speakers": None if "not-provided" in speakers else len(speakers),
            "target_occurrences": sum(len(r["target_terms"]) for r in rows),
            "audio_seconds": sum(r["duration_seconds"] for r in records),
            "manifest_sha256": file_hash(root / "manifest.jsonl"),
            "records_sha256": file_hash(root / "records.jsonl"),
            "conversion_runtime": conversion_runtime(),
            "audio_format": "mono PCM16 WAV, 16000 Hz",
            "spoken_policy": "Empty: no independent spoken-form ground truth supplied upstream.",
        }
    )
    checked = validate(root)
    provenance.update(
        {
            "unique_audio": checked["unique_audio"],
            "unique_audio_seconds": checked["unique_audio_seconds"],
        }
    )
    write_json(root / "provenance.json", provenance)
    return provenance


def validate(root: Path) -> dict[str, Any]:
    """Strict architecture keys, references, context membership and actual WAV headers."""
    import soundfile as sf

    seen = set()
    rows = []
    unique_audio = {}
    seconds = 0.0
    targets = 0
    for row in read_jsonl(root / "manifest.jsonl"):
        if set(row) != MANIFEST_KEYS:
            raise ValueError("Manifest keys differ from ARCHITECTURE.md")
        for key in MANIFEST_KEYS - {"target_terms"}:
            if not isinstance(row[key], str):
                raise TypeError(f"{key} must be a string")
        if not row["id"] or row["id"] in seen or not row["text"].strip():
            raise ValueError("Duplicate/empty ID or empty reference")
        seen.add(row["id"])
        if row["split"] not in {"test", "dev", "train"}:
            raise ValueError("Invalid split")
        cid = safe_relative(row["context_id"])
        if "/" in cid:
            raise ValueError("Context ID must be a filename stem")
        ctx = strict_json(dataset_file(root, f"contexts/{cid}.json").read_text(encoding="utf-8"))
        if not isinstance(ctx, dict):
            raise TypeError("ContextBundle must be an object")
        if set(ctx) != {"summary", "snippets", "terms"}:
            raise ValueError("Invalid ContextBundle keys")
        if (
            not isinstance(ctx["summary"], str)
            or not isinstance(ctx["snippets"], list)
            or any(not isinstance(s, str) for s in ctx["snippets"])
            or not isinstance(ctx["terms"], list)
        ):
            raise ValueError("Invalid context summary/snippets")
        ctx_terms = set()
        for term in ctx["terms"]:
            if not isinstance(term, dict) or set(term) != {
                "text",
                "spoken_forms",
                "weight",
                "kind",
                "source",
            }:
                raise ValueError("Invalid Term keys")
            if (
                not isinstance(term["text"], str)
                or not term["text"].strip()
                or not isinstance(term["spoken_forms"], list)
                or any(not isinstance(s, str) for s in term["spoken_forms"])
                or not isinstance(term["weight"], (int, float))
                or isinstance(term["weight"], bool)
                or not math.isfinite(term["weight"])
                or term["weight"] < 0
                or term["kind"]
                not in {"identifier", "file", "proper_noun", "jargon", "phrase", "other"}
                or not isinstance(term["source"], str)
            ):
                raise ValueError("Invalid Term values")
            ctx_terms.add(term["text"])
        if not isinstance(row["target_terms"], list) or any(
            not isinstance(t, str)
            or not t
            or t not in ctx_terms
            or not contains_term(row["text"], t)
            for t in row["target_terms"]
        ):
            raise ValueError("Targets must occur in both context and reference")
        if len(set(row["target_terms"])) != len(row["target_terms"]):
            raise ValueError("Duplicate target terms")
        info = sf.info(dataset_file(root, row["audio"]))
        if (info.samplerate, info.channels, info.format, info.subtype) != (
            16000,
            1,
            "WAV",
            "PCM_16",
        ):
            raise ValueError("Audio must be mono PCM16 WAV at 16 kHz")
        if info.frames == 0:
            raise ValueError("Empty audio")
        seconds += info.duration
        unique_audio[row["audio"]] = info.duration
        targets += len(row["target_terms"])
        rows.append(row)
    if not seen:
        raise ValueError("Empty manifest")
    _validate_sidecars(root, rows, unique_audio)
    return {
        "clips": len(seen),
        "audio_seconds": seconds,
        "target_occurrences": targets,
        "unique_audio": len(unique_audio),
        "unique_audio_seconds": sum(unique_audio.values()),
    }


def _validate_sidecars(root: Path, rows: list[dict[str, Any]], durations: dict[str, float]) -> None:
    records_path = root / "records.jsonl"
    hashes = {}
    if records_path.exists():
        records = list(read_jsonl(records_path))
        if [r.get("id") for r in records] != [r["id"] for r in rows]:
            raise ValueError("Manifest and provenance record IDs must align")
        for row, record in zip(rows, records, strict=True):
            duration = record.get("duration_seconds")
            if (
                not isinstance(duration, (int, float))
                or isinstance(duration, bool)
                or not math.isfinite(duration)
                or abs(duration - durations[row["audio"]]) > 1 / 16000
            ):
                raise ValueError("Sidecar duration differs from audio")
            for key in (
                "source_audio_sha256",
                "source_archive_sha256",
                "source_parquet_sha256",
                "source_metadata_sha256",
                "output_audio_sha256",
            ):
                digest = record.get(key)
                if digest is not None and (
                    not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
                ):
                    raise ValueError("Invalid sidecar SHA256")
            if "output_audio_sha256" in record:
                path = row["audio"]
                if path not in hashes:
                    hashes[path] = file_hash(dataset_file(root, path))
                if record["output_audio_sha256"] != hashes[path]:
                    raise ValueError("Sidecar output hash differs from audio")
            elapsed = record.get("conversion_seconds")
            if elapsed is not None and (
                not isinstance(elapsed, (int, float))
                or isinstance(elapsed, bool)
                or not math.isfinite(elapsed)
                or elapsed < 0
            ):
                raise ValueError("Invalid conversion runtime seconds")
    provenance_path = root / "provenance.json"
    if provenance_path.exists():
        provenance = strict_json(provenance_path.read_text(encoding="utf-8"))
        if not isinstance(provenance, dict):
            raise TypeError("Provenance must be an object")
        for key, path in (
            ("manifest_sha256", root / "manifest.jsonl"),
            ("records_sha256", records_path),
        ):
            if key in provenance and (not path.exists() or provenance[key] != file_hash(path)):
                raise ValueError("Provenance hash differs from dataset file")


@atomic_build
def build_librispeech(root: Path, archive: Path, *, limit: int = 240) -> dict[str, Any]:
    """Speaker round-robin subset of original test-clean, preserving original references."""
    if limit < 1:
        raise ValueError("limit must be positive")
    archive_sha256 = file_hash(archive)
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "contexts" / "none.json", context())
    groups: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    with tarfile.open(archive, "r:gz") as tar:
        members, archive_seen = {}, set()
        for member in tar:
            name = archive_identity(member, archive_seen)
            if member.isfile():
                members[name] = member
        for name in sorted(members):
            if name.endswith(".trans.txt") and "/test-clean/" in name:
                stream = tar.extractfile(members[name])
                for line in stream.read().decode("utf-8").splitlines():
                    uid, text = line.split(" ", 1)
                    groups[uid.split("-")[0]].append((uid, text, name.rsplit("/", 1)[0]))
        selected = []
        for index in range(max(map(len, groups.values()), default=0)):
            for speaker in sorted(groups):
                if index < len(groups[speaker]):
                    selected.append(groups[speaker][index])
                if len(selected) >= limit:
                    break
            if len(selected) >= limit:
                break
        rows, records = [], []
        unique_keys((uid for uid, _, _ in selected), "source ID/destination")
        for original, text, directory in selected:
            uid = "libri-" + original
            member = members[f"{directory}/{original}.flac"]
            conversion = converted_record(tar.extractfile(member).read(), root / f"audio/{uid}.wav")
            rows.append(
                manifest_row(
                    uid, text, "none", [], "librispeech-test-clean", original.split("-")[0]
                )
            )
            records.append(
                {
                    "id": uid,
                    "upstream_id": original,
                    "archive_member": member.name,
                    "source_archive_sha256": archive_sha256,
                    **conversion,
                    "source_split": "test-clean",
                }
            )
    return finish(
        root,
        rows,
        records,
        {
            "dataset": "LibriSpeech test-clean",
            "url": "https://www.openslr.org/12/",
            "download_url": LIBRI_URL,
            "license": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "attribution": "Vassil Panayotov, Guoguo Chen, Daniel Povey, Sanjeev Khudanpur; LibriSpeech (2015).",
            "archive_sha256": archive_sha256,
            "selection": f"Sorted speaker round robin; first {limit} clips",
            "context_policy": "Empty context; WER sanity only, no target terms.",
        },
    )


def hear_adapter(row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Never populate implicit contexts from branch_word or all_group_candidates."""
    uid = "hear-" + slug(row["example_id"])
    history = row["context"]
    target = row["branch_word"]
    # C3 is explicitly supplied target context. C1/C0/U keep terms empty;
    # retain branch labels separately for benchmark-specific target recall.
    terms = [target] if row["condition"] == "C3" and contains_term(history, target) else []
    ctx = context(terms, snippets=[history] if history else [], source="HearInContext:provided-C3")
    record = manifest_row(
        uid, row["reference_text"], uid, terms, "hearincontext-test", row["speaker"]
    )
    return record, ctx


@atomic_build
def build_hearincontext(
    root: Path,
    metadata: Path,
    cache: Path,
    *,
    groups: int = 20,
    workers: int = 4,
    revision: str = "main",
) -> dict[str, Any]:
    """Keep all branches, voices and four conditions for selected English parent groups."""
    if groups < 1:
        raise ValueError("groups must be positive")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(metadata):
        if row["language"] == "en":
            grouped[row["parent_id"]].append(row)
    # Hash ordering avoids selecting only the first semantic category.
    parents = sorted(grouped, key=lambda x: hashlib.sha256(x.encode()).hexdigest())[:groups]
    chosen = [r for p in parents for r in grouped[p]]
    unique_keys(("hear-" + slug(r["example_id"]) for r in chosen), "source ID/destination")
    jobs = {}
    for row in chosen:
        path = safe_relative(row["audio"])
        if path in jobs and jobs[path] != row["audio_sha256"]:
            raise ValueError("Conflicting hashes for shared source audio")
        jobs[path] = row["audio_sha256"]
    unique_keys(jobs, "source audio path")
    destinations = {path: "audio/" + path for path in jobs}
    unique_keys(destinations.values(), "audio destination")
    root.mkdir(parents=True, exist_ok=True)

    def fetch(item: tuple[str, str]) -> tuple[str, dict[str, Any]]:
        path, digest = item
        source = download(hf_url(HEAR_REPO, path, revision), cache / path, sha256=digest)
        return path, converted_record(source, root / destinations[path])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        conversions = dict(pool.map(fetch, jobs.items()))
    rows, records = [], []
    for upstream in chosen:
        row, ctx = hear_adapter(upstream)
        source_path = safe_relative(upstream["audio"])
        row["audio"] = destinations[source_path]
        write_json(root / "contexts" / f"{row['context_id']}.json", ctx)
        rows.append(row)
        records.append(
            {
                "id": row["id"],
                "upstream": upstream,
                **conversions[source_path],
            }
        )
    return finish(
        root,
        rows,
        records,
        {
            "dataset": "HearInContext English paired subset",
            "url": f"https://huggingface.co/datasets/{HEAR_REPO}",
            "license": "Apache-2.0 (original contributions; third-party materials retain their licenses)",
            "license_url": hf_url(HEAR_REPO, "LICENSE", revision),
            "revision": revision,
            "attribution": "Yifan Gao, Yao Tian, Hongbin Suo, OPPO Mente Lab; HearInContext (2026).",
            "metadata_sha256": file_hash(metadata),
            "parent_groups": len(parents),
            "unique_audio": len(jobs),
            "selection": f"First {groups} English parent IDs sorted by SHA256; all conditions/branches/voices",
            "context_policy": "Only supplied history; terms only for explicit C3. No branch/candidate leakage into C1/C0/U.",
            "scoring": "TermAcc valid for C3 only; implicit homophone recall requires records.jsonl upstream.branch_word.",
            "synthetic_audio": True,
        },
    )


@atomic_build
def build_ami(
    root: Path, parquet: Path, *, limit: int = 160, extra_parquets: Iterable[Path] = ()
) -> dict[str, Any]:
    """Real technical meeting speech from official IHM test parquet shards."""
    import pyarrow.parquet as pq
    import soundfile as sf

    if limit < 1:
        raise ValueError("limit must be positive")
    root.mkdir(parents=True, exist_ok=True)
    write_json(
        root / "contexts" / "remote-control.json",
        context(
            AMI_TERMS,
            summary="A product design team is designing a remote control.",
            source="AMI:task-vocabulary-manually-fixed",
            kind="jargon",
        ),
    )
    rows, records, selected = [], [], []
    sources = [parquet, *extra_parquets]
    batches = (
        (source, batch)
        for source in sources
        for batch in pq.ParquetFile(source).iter_batches(batch_size=32)
    )
    for source, batch in batches:
        for upstream in batch.to_pylist():
            text = upstream["text"]
            targets = [t for t in AMI_TERMS if contains_term(text, t)]
            if not targets or not text.strip():
                continue
            audio = upstream["audio"]
            if not audio.get("bytes"):
                raise ValueError("AMI parquet must embed audio bytes")
            blob = io.BytesIO(audio["bytes"])
            info = sf.info(blob)
            if not 2.0 <= info.duration <= 25.0:
                continue
            original = str(
                upstream.get(
                    "audio_id", upstream.get("utterance_id", upstream.get("id", audio["path"]))
                )
            )
            uid = "ami-" + slug(original)
            selected.append((source, upstream, uid, targets))
            if len(selected) >= limit:
                break
        if len(selected) >= limit:
            break
    unique_keys((uid for _, _, uid, _ in selected), "source ID/destination")
    source_hashes = {str(p): file_hash(p) for p in sources}
    for source, upstream, uid, targets in selected:
        text, audio = upstream["text"], upstream["audio"]
        conversion = converted_record(audio["bytes"], root / f"audio/{uid}.wav")
        speaker = str(upstream.get("speaker_id", "unknown"))
        rows.append(manifest_row(uid, text, "remote-control", targets, "ami-ihm-test", speaker))
        fields = {k: v for k, v in upstream.items() if k != "audio"}
        records.append(
            {
                "id": uid,
                "upstream": fields,
                "source_audio_path": audio["path"],
                "source_parquet": str(source),
                "source_parquet_sha256": source_hashes[str(source)],
                **conversion,
                "source_split": "test",
            }
        )
    return finish(
        root,
        rows,
        records,
        {
            "dataset": "AMI IHM technical meeting speech subset",
            "url": "https://groups.inf.ed.ac.uk/ami/corpus/",
            "mirror": f"https://huggingface.co/datasets/{AMI_REPO}",
            "license": "CC-BY-4.0",
            "license_url": "https://groups.inf.ed.ac.uk/ami/corpus/license.shtml",
            "attribution": "AMI project consortium; Jean Carletta et al., The AMI Meeting Corpus (2005).",
            "parquet_sha256": source_hashes,
            "selection": f"First {limit} test utterances in shard order with fixed task jargon and duration 2-25s",
            "context_policy": "Manually fixed task vocabulary, not upstream bias lists; no per-utterance oracle entity extraction.",
            "reference_policy": "Unchanged upstream uppercase text; fixed vocabulary uses the same uppercase scoring form.",
        },
    )


class HashingReader:
    """Hash exactly the archive bytes consumed, including TAR read-ahead."""

    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()
        self.bytes_read = 0

    def read(self, size=-1):
        chunk = self.stream.read(size)
        self.digest.update(chunk)
        self.bytes_read += len(chunk)
        return chunk


@atomic_build
def build_contextasr(
    root: Path,
    metadata: Path,
    archive: Path | str,
    *,
    limit: int = 120,
    domains: Iterable[str] = (),
) -> dict[str, Any]:
    """Extract a bounded subset from a local TAR or stream one remote shard.

    The official repository stores audio in multi-GB TAR shards. Streaming
    stops at the limit, and never saves the entire archive or extracts paths.
    Its fine entity lists are oracle hints, explicitly marked in provenance.
    """
    if limit < 1:
        raise ValueError("limit must be positive")
    wanted = set(domains)
    source_rows = list(read_jsonl(metadata))
    # Basename fallback is required by the publisher's flattened TARs. It is
    # safe only when the entire metadata table, before domain filtering, is unique.
    source_paths = [safe_relative(r["audio"]) for r in source_rows]
    unique_keys(source_paths, "source audio path")
    unique_keys((PurePosixPath(p).name for p in source_paths), "source audio basename")
    unique_keys(("contextasr-" + slug(r["uniq_id"]) for r in source_rows), "source ID/destination")
    metadata_rows = {
        PurePosixPath(path).name: row
        for path, row in zip(source_paths, source_rows, strict=True)
        if not wanted or row["domain_label"] in wanted
    }
    root.mkdir(parents=True, exist_ok=True)
    remote = isinstance(archive, str) and archive.startswith("https://")
    archive_sha256 = None if remote else file_hash(Path(archive))
    rows, records = [], []
    with urllib.request.urlopen(archive, timeout=60) if remote else Path(archive).open("rb") as raw:
        stream = HashingReader(raw)
        with tarfile.open(fileobj=stream, mode="r|*") as tar:
            _read_contextasr(tar, root, metadata_rows, limit, rows, records)
    for record in records:
        record["source_archive_sha256"] = archive_sha256
    return finish(
        root,
        rows,
        records,
        {
            "dataset": "ContextASR-Speech English subset",
            "url": f"https://huggingface.co/datasets/{CONTEXTASR_REPO}",
            "license": "MIT (dataset card)",
            "license_url": f"https://huggingface.co/datasets/{CONTEXTASR_REPO}/blob/main/README.md",
            "attribution": "He Wang et al., ContextASR-Bench: A Massive Contextual Speech Recognition Benchmark (2025).",
            "metadata_sha256": file_hash(metadata),
            "archive": str(archive),
            "archive_sha256": archive_sha256,
            "archive_stream_sha256": stream.digest.hexdigest(),
            "archive_stream_bytes_read": stream.bytes_read,
            "archive_stream_hash_scope": "Consumed prefix including TAR read-ahead; not a full remote archive hash",
            "selection": f"First {limit} matching WAV members in shard order; domains={sorted(wanted)}",
            "context_policy": "Upstream fine-grained entity_list: oracle hints, not real user project context.",
            "synthetic_audio": True,
            "speaker_policy": "Speaker IDs not supplied upstream.",
        },
    )


def _read_contextasr(tar, root, metadata_rows, limit, rows, records):
    archive_seen, selected_basenames = set(), set()
    for member in tar:
        name = archive_identity(member, archive_seen)
        basename = PurePosixPath(name).name
        if not member.isfile() or basename not in metadata_rows:
            continue
        if basename.casefold() in selected_basenames:
            raise ValueError("Duplicate selected archive basename")
        selected_basenames.add(basename.casefold())
        upstream = metadata_rows[basename]
        if name not in {basename, safe_relative(upstream["audio"])}:
            raise ValueError("Archive path does not match source metadata or flattened layout")
        uid = "contextasr-" + slug(upstream["uniq_id"])
        terms = upstream["entity_list"]
        ctx = context(
            terms,
            summary=upstream["domain_label"],
            source="ContextASR-Bench:provided-entity-list",
            kind="proper_noun",
        )
        write_json(root / "contexts" / f"{uid}.json", ctx)
        conversion = converted_record(tar.extractfile(member).read(), root / f"audio/{uid}.wav")
        rows.append(
            manifest_row(
                uid, upstream["text"], uid, terms, "contextasr-speech-english", "not-provided"
            )
        )
        records.append(
            {
                "id": uid,
                "upstream": upstream,
                "archive_member": member.name,
                **conversion,
            }
        )
        if len(rows) >= limit:
            break
