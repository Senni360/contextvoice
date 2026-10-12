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
import tarfile
import time
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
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
    p = PurePosixPath(path.replace("\\", "/"))
    if p.is_absolute() or not p.parts or any(x in {"..", "."} or ":" in x for x in p.parts):
        raise ValueError(f"Unsafe relative path: {path!r}")
    return p.as_posix()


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
                yield json.loads(line)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    part.replace(path)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    part = path.with_name(path.name + ".part")
    with part.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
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


def finish(
    root: Path,
    rows: list[dict[str, Any]],
    records: list[dict[str, Any]],
    provenance: dict[str, Any],
) -> dict[str, Any]:
    if not rows:
        raise ValueError("No usable clips; refusing to publish empty manifest")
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
        ctx = json.loads((root / "contexts" / f"{cid}.json").read_text(encoding="utf-8"))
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
            if set(term) != {"text", "spoken_forms", "weight", "kind", "source"}:
                raise ValueError("Invalid Term keys")
            if (
                not isinstance(term["text"], str)
                or not term["text"].strip()
                or not isinstance(term["spoken_forms"], list)
                or any(not isinstance(s, str) for s in term["spoken_forms"])
                or not isinstance(term["weight"], (int, float))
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
        info = sf.info(root / safe_relative(row["audio"]))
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
    if not seen:
        raise ValueError("Empty manifest")
    return {
        "clips": len(seen),
        "audio_seconds": seconds,
        "target_occurrences": targets,
        "unique_audio": len(unique_audio),
        "unique_audio_seconds": sum(unique_audio.values()),
    }


def build_librispeech(root: Path, archive: Path, *, limit: int = 240) -> dict[str, Any]:
    """Speaker round-robin subset of original test-clean, preserving original references."""
    if limit < 1:
        raise ValueError("limit must be positive")
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "contexts" / "none.json", context())
    groups: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    with tarfile.open(archive, "r:gz") as tar:
        members = {m.name: m for m in tar if m.isfile()}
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
        for original, text, directory in selected:
            uid = "libri-" + original
            member = members[f"{directory}/{original}.flac"]
            duration = convert_audio(
                io.BytesIO(tar.extractfile(member).read()), root / f"audio/{uid}.wav"
            )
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
                    "duration_seconds": duration,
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
            "archive_sha256": file_hash(archive),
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
    root.mkdir(parents=True, exist_ok=True)
    jobs = {safe_relative(r["audio"]): r["audio_sha256"] for r in chosen}

    def fetch(item: tuple[str, str]) -> tuple[str, float]:
        path, digest = item
        source = download(hf_url(HEAR_REPO, path, revision), cache / path, sha256=digest)
        destination = "audio/" + Path(path).name
        duration = convert_audio(source, root / destination)
        return path, duration

    with ThreadPoolExecutor(max_workers=workers) as pool:
        durations = dict(pool.map(fetch, jobs.items()))
    rows, records = [], []
    for upstream in chosen:
        row, ctx = hear_adapter(upstream)
        row["audio"] = "audio/" + Path(upstream["audio"]).name
        write_json(root / "contexts" / f"{row['context_id']}.json", ctx)
        rows.append(row)
        records.append(
            {
                "id": row["id"],
                "upstream": upstream,
                "duration_seconds": durations[upstream["audio"]],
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
    rows, records = [], []
    sources = [parquet, *extra_parquets]
    batches = (
        batch for source in sources for batch in pq.ParquetFile(source).iter_batches(batch_size=32)
    )
    for batch in batches:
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
            blob.seek(0)
            original = str(
                upstream.get(
                    "audio_id", upstream.get("utterance_id", upstream.get("id", audio["path"]))
                )
            )
            uid = "ami-" + slug(original)
            duration = convert_audio(blob, root / f"audio/{uid}.wav")
            speaker = str(upstream.get("speaker_id", "unknown"))
            rows.append(manifest_row(uid, text, "remote-control", targets, "ami-ihm-test", speaker))
            fields = {k: v for k, v in upstream.items() if k != "audio"}
            records.append(
                {
                    "id": uid,
                    "upstream": fields,
                    "source_audio_path": audio["path"],
                    "duration_seconds": duration,
                    "source_split": "test",
                }
            )
            if len(rows) >= limit:
                break
        if len(rows) >= limit:
            break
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
            "parquet_sha256": {p.name: file_hash(p) for p in sources},
            "selection": f"First {limit} test utterances in shard order with fixed task jargon and duration 2-25s",
            "context_policy": "Manually fixed task vocabulary, not upstream bias lists; no per-utterance oracle entity extraction.",
            "reference_policy": "Unchanged upstream uppercase text; fixed vocabulary uses the same uppercase scoring form.",
        },
    )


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
    metadata_rows = {
        Path(r["audio"]).name: r
        for r in read_jsonl(metadata)
        if not wanted or r["domain_label"] in wanted
    }
    root.mkdir(parents=True, exist_ok=True)
    remote = isinstance(archive, str) and archive.startswith("https://")
    rows, records = [], []
    with (
        (
            urllib.request.urlopen(archive, timeout=60) if remote else Path(archive).open("rb")
        ) as stream,
        tarfile.open(fileobj=stream, mode="r|*") as tar,
    ):
        for member in tar:
            if not member.isfile() or Path(member.name).name not in metadata_rows:
                continue
            upstream = metadata_rows[Path(member.name).name]
            uid = "contextasr-" + slug(upstream["uniq_id"])
            terms = upstream["entity_list"]
            ctx = context(
                terms,
                summary=upstream["domain_label"],
                source="ContextASR-Bench:provided-entity-list",
                kind="proper_noun",
            )
            write_json(root / "contexts" / f"{uid}.json", ctx)
            duration = convert_audio(
                io.BytesIO(tar.extractfile(member).read()), root / f"audio/{uid}.wav"
            )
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
                    "duration_seconds": duration,
                }
            )
            if len(rows) >= limit:
                break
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
            "selection": f"First {limit} matching WAV members in shard order; domains={sorted(wanted)}",
            "context_policy": "Upstream fine-grained entity_list: oracle hints, not real user project context.",
            "synthetic_audio": True,
            "speaker_policy": "Speaker IDs not supplied upstream.",
        },
    )
